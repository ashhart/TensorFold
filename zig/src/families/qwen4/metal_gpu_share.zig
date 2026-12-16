//! The opt-in ANE prompt share's GPU side and the tail projection it leaves, as methods of metal_gpu.zig's Gpu.
const std = @import("std");

/// The handoff's borrowed view of the session's buffer and encoder; signal/wait swap both in place.
fn Lane(comptime M: type) type {
    return struct {
        cb: M.CommandBuffer,
        enc: M.ComputeEncoder,
        fence: LaneFence(M),
    };
}
/// The share's MTLFence token, exposing the pair of encoder calls the handoff needs.
fn LaneFence(comptime M: type) type {
    return struct {
        id: M.objc.Id,
        pub fn update(f: @This(), e: M.ComputeEncoder) void {
            e.updateFence(f.id);
        }
        pub fn wait(f: @This(), e: M.ComputeEncoder) void {
            e.waitForFence(f.id);
        }
    };
}
/// The opt-in ANE prompt share joins the session: its programs, kernels and fp16 planes.
pub fn loadShare(g: anytype, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, columns: u32) !void {
    const G = @TypeOf(g.*);
    if (comptime G.has_ane) {
        const M = G.Metal;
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
/// A projection's stored rows [skip, n): the GPU computes what the share does not own.
pub fn projectTail(g: anytype, w: anytype, skip: usize, x: anytype, y: anytype) !void {
    const G = @TypeOf(g.*);
    const View = G.ProjectionKernels.View;
    const n: usize = @intCast(w.params.n);
    const k: usize = @intCast(w.params.k);
    if (skip == 0 or skip >= n or x.width != k or x.kind != .bf16 or y.rows != x.rows or y.width != n - skip) return error.Qwen4ProjectionShape;
    var p = w.params;
    p.rows = @intCast(x.rows);
    p.n = @intCast(n - skip);
    const elem: usize = if (w.params.scale_kind == .f32) 4 else 2;
    const w_row: usize = switch (w.params.format) {
        .bf16, .f16 => k * 2,
        .mlx4, .nvfp4 => k / 2,
        .mlx8, .fp8 => k,
    };
    const s_row: usize = switch (w.params.format) {
        .mlx4, .mlx8 => (k / @as(usize, @intCast(w.params.group))) * elem,
        // nvfp4 weight_scale is one fp8 byte per 16 stored elements.
        .nvfp4 => k / 16,
        else => 0,
    };
    // Only the MLX quants carry biases; every other format's buffer is the dummy.
    const b_row: usize = switch (w.params.format) {
        .mlx4, .mlx8 => s_row,
        else => 0,
    };
    try g.projection.?.encode(try g.encoder(), g.projection_body, p, try G.view(View, x), tail(View, w.weight, skip * w_row), tail(View, w.scales, skip * s_row), tail(View, w.biases, skip * b_row), try G.view(View, y));
}
fn tail(comptime V: type, b: anytype, off: usize) V {
    return .{ .buffer = b, .offset = off, .len = b.length() - off };
}
/// x's rows go to the ANE's input plane and the pass's buffer commits; the share's programs run on it.
pub fn shareStart(g: anytype, layer: usize, x: anytype) !?[2]u64 {
    const G = @TypeOf(g.*);
    if (comptime G.has_ane) {
        const M = G.Metal;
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
        var lane = Lane(M){ .cb = cmds.commandBuffer().?, .enc = enc, .fence = .{ .id = sh.fence } };
        try sh.signal(&lane, pair[0], .serial);
        cmds.adopt(lane.cb, lane.enc);
        return pair;
    } else return null;
}
/// The merge waits on the program's output; act[i] = silu(gate)*up over ANE and GPU columns.
pub fn shareMerge(g: anytype, pair: [2]u64, gate: anytype, up: anytype, y: anytype) !void {
    const G = @TypeOf(g.*);
    if (comptime G.has_ane) {
        const M = G.Metal;
        const sh = g.share orelse return error.NoAneShare;
        const cmds = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
        var lane = Lane(M){ .cb = cmds.commandBuffer().?, .enc = try g.encoder(), .fence = .{ .id = sh.fence } };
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
pub fn shareDrain(g: anytype) !void {
    if (comptime @TypeOf(g.*).has_ane) if (g.share) |sh| try sh.drain();
}
