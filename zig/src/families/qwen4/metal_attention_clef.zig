//! Single-record, 8192-token BF16 Clef-2 decisions. Reuse Qwen4's checked cache,
//! index selector and per-layer views, with 128-key tiles in absolute key order.
const std = @import("std");
const Geometry = @import("cuda_attention.zig").Geometry;
const Plan = @import("attention_plan.zig").Plan;

pub const enabled = true;

pub fn check(g: Geometry) !void {
    if (g.heads != 16 or g.kv != 2 or g.index_heads != 4 or g.index_dim != 128 or
        g.rotary != 64 or g.ratio != 4 or g.top != 512) return error.Clef2AttentionShape;
}

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        const Op = enum { prep, pool, scores, sdpa };
        pipes: [std.enums.values(Op).len]M.Pipeline = undefined,
        count: usize = 0,
        record_rows: u32 = 0,

        pub fn load(device: M.Device, g: Geometry) !Self {
            try check(g);
            var opts = M.CompileOptions.mlx();
            opts.math_functions = .precise;
            if (comptime !@hasDecl(@import("core"), "joint_schema")) return error.Clef2IncompatibleBackbone;
            const source = @embedFile("clef_mma.metal") ++ "\n" ++ @embedFile("clef_rsqrt.metal") ++ "\n" ++
                @import("core").joint_schema.exp.metal ++ "\n" ++ @embedFile("clef_rope.metal") ++ @embedFile("clef_attention.metal");
            const lib = try M.Library.fromSource(device, source, opts);
            defer lib.deinit();
            var out = Self{};
            errdefer out.deinit();
            inline for (std.enums.values(Op)) |op| {
                const pipe = try M.Pipeline.init(device, lib, "clef_qsa_" ++ @tagName(op), false);
                out.pipes[out.count] = pipe;
                out.count += 1;
                if (pipe.maxThreads() < @as(usize, if (op == .pool) 128 else 256) or pipe.simdWidth() != 32)
                    return error.Clef2MetalThreads;
            }
            return out;
        }

        pub fn deinit(self: *Self) void {
            for (self.pipes[0..self.count]) |pipe| pipe.deinit();
            self.* = undefined;
        }

        fn bind(e: M.ComputeEncoder, pipe: M.Pipeline, tensors: anytype) void {
            e.setPipeline(pipe);
            inline for (tensors, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
        }

        fn dispatch(e: M.ComputeEncoder, x: usize, y: usize, threads: usize) void {
            e.dispatchGroups(M.Size.of(x, y, 1), M.Size.of(threads, 1, 1));
            e.barrier();
        }

        pub fn encode(self: *const Self, e: M.ComputeEncoder, select: M.Pipeline, plan: *const Plan, stride: usize, ids: usize, v: anytype, gated: anytype, mrope: anytype) !void {
            // The Clef serving window is 64 or smaller. All position and selection
            // metadata passed by value must fit within a 4 KiB Metal binding.
            const n = plan.rows;
            if (n > 256 or plan.live > 8192) return error.Clef2AttentionShape;
            if (mrope) |mr| {
                if (mr.pos3.len < n * 3 or mr.block_pos3.len < plan.pool_count * 3) return error.Qwen4AttentionBuffer;
            }
            const a = [_]u32{ @intCast(plan.start), @intCast(n), @intCast(stride), @intCast(ids), @intFromBool(mrope != null), @intFromBool(gated != null), self.record_rows };
            const dummy = [_]i32{0};
            bind(e, self.pipes[@backingInt(Op.prep)], .{ v[0], v[1], v[2], v[3], v[5], v[6], v[8], v[9], v[10], v[11] });
            e.setBytes(std.mem.asBytes(&a), 10);
            e.setBytes(std.mem.sliceAsBytes(if (mrope) |mr| mr.pos3[0 .. n * 3] else dummy[0..]), 11);
            dispatch(e, 22, n, 256);
            if (plan.pool_count != 0) {
                bind(e, self.pipes[@backingInt(Op.pool)], .{ v[11], v[4], v[5], v[12] });
                e.setBytes(std.mem.asBytes(&a), 4);
                e.setBytes(std.mem.sliceAsBytes(if (mrope) |mr| mr.block_pos3[0 .. plan.pool_count * 3] else dummy[0..]), 5);
                dispatch(e, plan.pool_count, 1, 128);
            }
            if (plan.needs_scores) {
                bind(e, self.pipes[@backingInt(Op.scores)], .{ v[10], v[12], v[13] });
                e.setBytes(std.mem.asBytes(&a), 3);
                dispatch(e, (plan.live / 4 + 255) / 256, n, 256);
                const shape = [_]i32{ @intCast(n), @intCast(stride) };
                e.setPipeline(select);
                e.setBuffer(v[13].buffer, v[13].offset, 0);
                e.setBytes(std.mem.asBytes(&shape), 1);
                e.setBytes(std.mem.sliceAsBytes(plan.complete[0..n]), 2);
                e.setBytes(std.mem.sliceAsBytes(plan.ends[0..n]), 3);
                e.setBuffer(v[14].buffer, v[14].offset, 4);
                dispatch(e, n, 1, 1024);
            }
            bind(e, self.pipes[@backingInt(Op.sdpa)], .{ v[6], v[8], v[9], v[14], v[0], gated orelse v[17] });
            e.setBytes(std.mem.asBytes(&a), 6);
            dispatch(e, 16, n, 256);
        }
    };
}

test "Clef-2 attention refuses mismatched projection, rotary and selection dimensions" {
    const g = Geometry{ .heads = 16, .kv = 2, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 };
    try check(g);
    try std.testing.expectEqual(@as(usize, 9856), g.projectionWidth());
    inline for (.{ "heads", "kv", "index_heads", "index_dim", "rotary", "ratio", "top" }) |name| {
        var bad = g;
        @field(bad, name) += 1;
        try std.testing.expectError(error.Clef2AttentionShape, check(bad));
    }
}
