//! Use shared Qwen-VL weights and scratch, add bias in FP32 and carry BF16 residuals.
const std = @import("std");

const inv_freq = blk: {
    @setEvalBranchQuota(50000);
    var inv: [18]f32 = undefined;
    for (&inv, 0..) |*v, i| v.* = 1 / std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 18);
    break :blk inv;
};

test "Clef Metal axial frequencies match the BF16 replay build" {
    try std.testing.expectEqual(@as(u64, 0x948ac42242acb61d), std.hash.Wyhash.hash(0, std.mem.asBytes(&inv_freq)));
}

pub fn Kernels(comptime M: type, comptime Tower: type, comptime Ref: type) type {
    return struct {
        const Self = @This();
        const Op = enum { linear, embed, norm, qkv, attention, gelu, residual };
        pipes: [std.enums.values(Op).len]M.Pipeline = undefined,
        count: usize = 0,

        pub fn load(device: M.Device, t: *const Tower) !Self {
            const c = t.c;
            if (c.depth != 27 or c.hidden != 1152 or c.heads != 16 or c.intermediate != 4304 or
                c.patch != 16 or c.temporal != 2 or c.merge != 2 or c.out_hidden != 2048 or
                c.taps().len != 0) return error.Clef2VisionGeometry;
            const src = @import("metal_clef_sources.zig");
            const lib = try M.Library.fromSource(device, src.vision, src.options(M));
            defer lib.deinit();
            var self: Self = .{};
            errdefer self.deinit();
            inline for (std.enums.values(Op)) |op| {
                const name = if (op == .linear) "clef_head" else "clef_vision_" ++ @tagName(op);
                const pipe = try M.Pipeline.init(device, lib, name, false);
                self.pipes[self.count] = pipe;
                self.count += 1;
                const threads: usize = switch (op) {
                    .norm => 256,
                    .attention => 64,
                    else => 128,
                };
                if (pipe.maxThreads() < threads or pipe.simdWidth() != 32) return error.Clef2MetalThreads;
            }
            return self;
        }

        pub fn deinit(self: *Self) void {
            for (self.pipes[0..self.count]) |pipe| pipe.deinit();
            self.count = 0;
        }

        fn bind(self: *const Self, e: M.ComputeEncoder, op: Op, refs: []const Ref) void {
            e.setPipeline(self.pipes[@backingInt(op)]);
            for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        }

        fn linear(self: *const Self, e: M.ComputeEncoder, x: Ref, w: Ref, b: Ref, y: Ref, rows: u32, n: u32, k: u32) void {
            self.bind(e, .linear, &.{ x, w, b, y });
            e.setValue([2]u32{ k, n }, 4);
            e.dispatchThreads(M.Size.of(n, rows, 1), M.Size.of(128, 1, 1));
        }

        fn norm(self: *const Self, e: M.ComputeEncoder, t: *Tower, w: Ref, b: Ref, rows: u32) void {
            self.bind(e, .norm, &.{ t.x, w, b, t.xn });
            e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
        }

        fn residual(self: *const Self, e: M.ComputeEncoder, t: *Tower, rows: u32) void {
            self.bind(e, .residual, &.{ t.x, t.xn });
            e.dispatchThreads(M.Size.of(rows * 1152, 1, 1), M.Size.of(128, 1, 1));
        }

        fn gelu(self: *const Self, e: M.ComputeEncoder, x: Ref, n: u32, exact: bool) void {
            self.bind(e, .gelu, &.{x});
            e.setValue(@as(u32, @intFromBool(exact)), 1);
            e.dispatchThreads(M.Size.of(n, 1, 1), M.Size.of(128, 1, 1));
        }

        pub fn image(self: *const Self, t: *Tower, queue: M.Queue, pixels: []const f32, gh: u32, gw: u32, out: Ref) !void {
            const p = try std.math.mul(u32, gh, gw);
            if (p == 0 or gh % 2 != 0 or gw % 2 != 0 or pixels.len != @as(usize, p) * 1536) return error.ImageGrid;
            if (p > t.max_patches) return error.ImageTooLarge;
            const pool = M.objc.Pool.push();
            defer pool.pop();
            t.tables(pixels, gh, gw);
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            self.linear(e, t.patches, t.w.patch_w, t.w.patch_b, t.xn, p, 1152, 1536);
            self.bind(e, .embed, &.{ t.xn, t.w.pos, t.taps, t.tap_w, t.x });
            e.dispatchThreads(M.Size.of(1152, p, 1), M.Size.of(128, 1, 1));
            for (t.w.blocks) |b| {
                self.norm(e, t, b.norm1_w, b.norm1_b, p);
                self.linear(e, t.xn, b.qkv_w, b.qkv_b, t.qkv, p, 3456, 1152);
                self.bind(e, .qkv, &.{ t.qkv, t.q, t.k_, t.v });
                e.setBytes(std.mem.asBytes(&inv_freq), 4);
                e.setValue(gw, 5);
                e.setValue(p, 6);
                e.dispatchThreads(M.Size.of(72, 16, p), M.Size.of(72, 1, 1));
                self.bind(e, .attention, &.{ t.q, t.k_, t.v, t.att });
                e.setValue(p, 4);
                e.setValue(1.0 / @sqrt(@as(f32, 72)), 5);
                e.dispatchGroups(M.Size.of((p + 63) / 64, 16, 1), M.Size.of(64, 1, 1));
                self.linear(e, t.att, b.proj_w, b.proj_b, t.xn, p, 1152, 1152);
                self.residual(e, t, p);
                self.norm(e, t, b.norm2_w, b.norm2_b, p);
                self.linear(e, t.xn, b.fc1_w, b.fc1_b, t.mid, p, 4304, 1152);
                self.gelu(e, t.mid, p * 4304, false);
                self.linear(e, t.mid, b.fc2_w, b.fc2_b, t.xn, p, 1152, 4304);
                self.residual(e, t, p);
            }
            self.norm(e, t, t.w.norm_w, t.w.norm_b, p);
            const rows = p / 4;
            self.linear(e, t.xn, t.w.fc1_w, t.w.fc1_b, t.att, rows, 4608, 4608);
            self.gelu(e, t.att, rows * 4608, true);
            self.linear(e, t.att, t.w.fc2_w, t.w.fc2_b, out, rows, 2048, 4608);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("Clef-2 Metal vision failed on the GPU {s}", .{msg});
                return error.TowerGpuFailure;
            }
        }
    };
}
