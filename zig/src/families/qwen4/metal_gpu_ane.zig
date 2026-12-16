//! Session handoff for the optional ANE share of a Metal prompt.
const std = @import("std");

pub fn Handoff(comptime Self: type, comptime Tensor: type) type {
    const M = Self.Metal;
    const has_ane = Self.has_ane;
    return struct {
        /// The handoff's borrowed view of the session's buffer and encoder; signal/wait swap both in place.
        const Lane = if (has_ane) struct {
            cb: M.CommandBuffer,
            enc: M.ComputeEncoder,
            fence: LaneFence,
        } else void;
        /// The share's MTLFence token, exposing the pair of encoder calls the handoff needs.
        const LaneFence = if (has_ane) struct {
            id: M.objc.Id,
            pub fn update(f: @This(), e: M.ComputeEncoder) void {
                e.updateFence(f.id);
            }
            pub fn wait(f: @This(), e: M.ComputeEncoder) void {
                e.waitForFence(f.id);
            }
        } else void;
        /// The opt-in ANE prompt share joins the session: its programs, kernels and fp16 planes.
        pub fn loadShare(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, columns: u32) !void {
            if (comptime has_ane) {
                if (g.share != null or columns == 0 or columns >= g.c.intermediate) return error.BadAneShare;
                if (!M.ane.available()) return error.NoAneShare;
                const lib = try M.Library.fromSource(g.backend.device, @embedFile("../../../kernels/metal/qwen4/ane_share.metal"), M.CompileOptions.mlx());
                errdefer lib.deinit();
                const pack = try M.Pipeline.init(g.backend.device, lib, "qwen4_ane_pack", false);
                errdefer pack.deinit();
                const merge = try M.Pipeline.init(g.backend.device, lib, "qwen4_ane_merge", false);
                errdefer merge.deinit();
                g.share = try @import("ane_share.zig").Worker(M).init(a, g.backend.device, g.backend.queue, reader, g.c, columns);
                g.ane_pipes = .{ .lib = lib, .pack = pack, .merge = merge };
            } else return error.NoAneShare;
        }
        /// x's rows go to the ANE's input plane and the pass's buffer commits; the share's programs run on it.
        pub fn shareStart(g: *Self, layer: usize, x: Tensor) !?[2]u64 {
            if (comptime has_ane) {
                const sh = g.share orelse return null;
                const cmds = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
                const pair = sh.next(layer, 1);
                const enc = try g.encoder();
                enc.setPipeline(g.ane_pipes.?.pack);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(sh.inputs[0].buffer, 0, 1);
                enc.setValue(@as(i32, 0), 2);
                enc.setValue(@as(i32, @intCast(x.rows)), 3);
                enc.setValue(@as(u32, @intCast(g.c.hidden)), 4);
                enc.dispatchThreads(M.Size.of(128, g.c.hidden, 1), M.Size.of(128, 1, 1));
                var lane = Lane{ .cb = cmds.commandBuffer().?, .enc = enc, .fence = .{ .id = sh.fence } };
                try sh.signal(&lane, pair[0], .serial);
                cmds.adopt(lane.cb, lane.enc);
                return pair;
            } else return null;
        }
        /// The merge waits on the program's output; act[i] = silu(gate)*up over ANE and GPU columns.
        pub fn shareMerge(g: *Self, pair: [2]u64, gate: Tensor, up: Tensor, y: Tensor) !void {
            if (comptime has_ane) {
                const sh = g.share orelse return error.NoAneShare;
                const cmds = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
                var lane = Lane{ .cb = cmds.commandBuffer().?, .enc = try g.encoder(), .fence = .{ .id = sh.fence } };
                sh.wait(&lane, pair[1], .serial);
                cmds.adopt(lane.cb, lane.enc);
                const enc = try g.encoder();
                enc.setPipeline(g.ane_pipes.?.merge);
                enc.setBuffer(sh.outputs[0].buffer, 0, 0);
                enc.setBuffer(gate.buffer, gate.offset, 1);
                enc.setBuffer(up.buffer, up.offset, 2);
                enc.setBuffer(y.buffer, y.offset, 3);
                enc.setValue(@as(i32, @intCast(sh.columns)), 4);
                enc.setValue(@as(i32, @intCast(y.width)), 5);
                enc.dispatchThreads(M.Size.of(@intCast(y.width), @intCast(y.rows), 1), M.Size.of(256, 1, 1));
            } else return error.NoAneShare;
        }
        /// After a pass: the handoff's committed buffers finished and its programs ran.
        pub fn shareDrain(g: *Self) !void {
            if (comptime has_ane) if (g.share) |sh| try sh.drain();
        }
    };
}
