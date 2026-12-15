//! The BF16 Clef-2 decision model processes one 64-row recurrence tile per call.
const std = @import("std");

pub const enabled = true;
pub const scratch_bytes: usize = 6 << 20;

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        const Op = enum { decay, prepare, pairs, solve, correct, finish, carry };
        pipes: [std.enums.values(Op).len]M.Pipeline = undefined,
        count: usize = 0,
        scratch: M.Buffer,

        pub fn load(device: M.Device) !Self {
            var opts = M.CompileOptions.mlx();
            opts.math_functions = .precise;
            if (comptime !@hasDecl(@import("core"), "joint_schema")) return error.Clef2IncompatibleBackbone;
            const source = @embedFile("clef_mma.metal") ++ "\n" ++ @import("core").joint_schema.exp.metal ++ "\n" ++
                @embedFile("clef_rsqrt.metal") ++ "\n" ++ @embedFile("clef_gdn.metal");
            const lib = try M.Library.fromSource(device, source, opts);
            defer lib.deinit();
            var self: Self = .{ .scratch = try device.buffer(scratch_bytes, M.ResourceOptions.private) };
            errdefer self.deinit();
            inline for (std.enums.values(Op)) |op| {
                const pipe = try M.Pipeline.init(device, lib, "clef_gdn_" ++ @tagName(op), false);
                self.pipes[self.count] = pipe;
                self.count += 1;
                if (pipe.maxThreads() < 128 or pipe.simdWidth() != 32) return error.Clef2MetalThreads;
            }
            return self;
        }

        pub fn deinit(self: *Self) void {
            self.scratch.deinit();
            for (self.pipes[0..self.count]) |pipe| pipe.deinit();
            self.* = undefined;
        }

        fn run(self: *const Self, enc: M.ComputeEncoder, op: Op, args: [2]u32, views: anytype, groups: usize, width: usize) void {
            enc.setPipeline(self.pipes[@backingInt(op)]);
            enc.setBuffer(self.scratch, 0, 0);
            enc.setBytes(std.mem.asBytes(&args), 1);
            inline for (views, 2..) |v, i| {
                if (@TypeOf(v) == M.Buffer) enc.setBuffer(v, 0, i) else enc.setBuffer(v.buffer, v.offset, i);
            }
            enc.dispatchGroups(.{ .width = groups }, .{ .width = width });
            enc.barrier();
        }

        pub fn encode(self: *const Self, enc: M.ComputeEncoder, w: anytype, state: anytype, layer: usize, x: anytype, y: anytype, record_rows: usize) !void {
            const n = x.rows;
            const start = state.base_pos;
            if (start % 64 != 0 or start >= record_rows or n != @min(64, record_rows - start) or
                (n > 1 and !state.last_only_run)) return error.Clef2DeltaTile;
            if (x.kind != .bf16 or y.kind != .bf16 or x.width != 12352 or y.width != 4096 or y.rows != n or
                !w.conv_bf16 or !w.norm.mid_bf16 or w.conv.length() < 8192 * 4 * 4 or w.norm.buffer.length() < 128 * 4 or
                w.alog.length() < 32 * 4 or w.dt.length() < 32 * 4) return error.Clef2DeltaShape;
            _ = try x.allocatedElements(x.buffer.length());
            _ = try y.allocatedElements(y.buffer.length());
            const slot = state.layout.layers[layer];
            const previous = try state.current(slot.recurrent);
            const tail = try state.current(slot.conv);
            const next = try state.rowSpan(slot.recurrent);
            const next_tail = try state.rowSpan(slot.conv);
            if (previous.len < 32 * 128 * 128 * 4 or next.len < previous.len or
                tail.len < 3 * 8192 * 2 or next_tail.len < tail.len) return error.Clef2DeltaBuffer;
            const args = [2]u32{ @intCast(n), @intCast(record_rows) };
            self.run(enc, .decay, args, .{ x, w.dt, w.alog }, 32, 64);
            self.run(enc, .prepare, args, .{ x, w.conv, tail, next_tail }, 32 * n, 32);
            self.run(enc, .pairs, args, .{}, (n * n + 3) / 4, 128);
            self.run(enc, .solve, args, .{}, 32, 128);
            self.run(enc, .correct, args, .{previous}, 32 * n, 128);
            self.run(enc, .finish, args, .{ x, w.norm.buffer, y }, 32 * n, 32);
            self.run(enc, .carry, args, .{ previous, next }, 32 * 128, 128);
        }
    };
}
