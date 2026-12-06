//! Grouped Tensor-Core (FP16 MMA) CUDA TFQ3 routed MoE launcher (`BM=16`, `BM=32`, and `BM=64`).
const std = @import("std");
const grouped = @import("grouped.zig");
const launch_ = @import("launch.zig");
const module = @import("module.zig");
const stream_ = @import("stream.zig");
const tfq3 = @import("tfq3.zig");

const Function = module.Function;
const Stream = stream_.Stream;

/// Grouped item height (tokens per routed expert item); all three share identical per-row MMA arithmetic.
pub const Tile = enum(u32) {
    m16 = 16,
    m32 = 32,
    m64 = 64,
};

/// Selects `BM=16` for decode/verify, `BM=32` for medium passes, and `BM=64` for full prompt chunks.
pub fn tileFor(rows: usize) Tile {
    if (rows >= 2048) return .m64;
    if (rows > 256) return .m32;
    return .m16;
}

/// Compiled grouped MMA entry points resolved from `tfq3.Kernels.mod_moe`.
pub const Kernels = struct {
    gu16: Function,
    down16: Function,
    gu32: Function,
    down32: Function,
    gu64: Function,
    down64: Function,

    pub fn resolve(mod_moe: module.Module) !Kernels {
        return .{
            .gu16 = try mod_moe.function("tf_tfq3_moe_gu_swiglu_mma16"),
            .down16 = try mod_moe.function("tf_tfq3_moe_down_mma16"),
            .gu32 = try mod_moe.function("tf_tfq3_moe_gu_swiglu_mma32"),
            .down32 = try mod_moe.function("tf_tfq3_moe_down_mma32"),
            .gu64 = try mod_moe.function("tf_tfq3_moe_gu_swiglu_mma64"),
            .down64 = try mod_moe.function("tf_tfq3_moe_down_mma64"),
        };
    }

    /// Runs FWHT-X, grouped router plan, fused gate+up MMA into `act_rot`, and down MMA into `ey`.
    pub fn run(
        self: *const Kernels,
        tk: *const tfq3.Kernels,
        router: grouped.Router,
        stream: Stream,
        l: tfq3.MoeLayer,
        x: u64,
        x_stride: usize,
        picks: u64,
        pick_stride: u32,
        plan: grouped.Plan,
        act_rot: u64,
        ey: u64,
        out_slot_stride: u32,
        rows: usize,
        e: usize,
        skip: i32,
        tile: Tile,
        lim: f32,
        act_mode: u32,
        out_f32: bool,
    ) !void {
        if (rows == 0 or pick_stride == 0 or l.dims == 0 or l.inter == 0 or l.dims % 128 != 0 or l.inter % 128 != 0)
            return error.Tfq3Shape;
        if (l.has_tfq4) return error.UnsupportedQuantization;
        const xrot = tk.xrot orelse return error.Tfq3ScratchNotReserved;
        const cap_rows: usize = tk.xrot_elems / l.dims;
        if (cap_rows == 0) return error.Tfq3ScratchNotReserved;
        const pt: usize = @backingInt(tile);
        const gu_fn = switch (tile) {
            .m16 => self.gu16,
            .m32 => self.gu32,
            .m64 => self.gu64,
        };
        const down_fn = switch (tile) {
            .m16 => self.down16,
            .m32 => self.down32,
            .m64 => self.down64,
        };
        const ey_elem: usize = if (out_f32) 4 else 2;
        const f32_flag: u32 = @intFromBool(out_f32);

        var done: usize = 0;
        while (done < rows) {
            const take: usize = @min(rows - done, cap_rows);
            const take_pairs: usize = take * @as(usize, pick_stride);
            const max_items: usize = grouped.maxItems(take_pairs, e, pt);
            const x_off = x + done * x_stride * 2;
            const p_off = picks + done * @as(usize, pick_stride) * 4;
            const ey_off = ey + done * @as(usize, out_slot_stride) * l.dims * ey_elem;
            {
                var a: launch_.Args = .{};
                a.add(x_off);
                a.add(xrot.ptr);
                a.add(l.dims);
                a.add(@as(u32, @intCast(x_stride)));
                try launch_.launch(tk.fwht_x, .{ .grid = .{ .x = l.dims >> 7, .y = @intCast(take) }, .block = .{ .x = 32 } }, stream, &a);
            }
            try router.route(stream, p_off, take_pairs, e, pt, plan);
            {
                var a: launch_.Args = .{};
                a.add(l.weights);
                a.add(l.scales);
                a.add(l.metas);
                a.add(l.tables);
                a.add(xrot.ptr);
                a.add(plan.items);
                a.add(plan.counts);
                a.add(plan.members);
                a.add(act_rot);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(pick_stride);
                a.add(skip);
                a.add(lim);
                a.add(act_mode);
                try launch_.launch(gu_fn, .{ .grid = .{ .x = l.inter / 128, .y = @intCast(max_items) }, .block = .{ .x = 256 } }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                a.add(l.weights);
                a.add(l.scales);
                a.add(l.metas);
                a.add(l.tables);
                a.add(act_rot);
                a.add(plan.items);
                a.add(plan.counts);
                a.add(plan.members);
                a.add(ey_off);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(pick_stride);
                a.add(out_slot_stride);
                a.add(skip);
                a.add(f32_flag);
                try launch_.launch(down_fn, .{ .grid = .{ .x = l.dims / 128, .y = @intCast(max_items) }, .block = .{ .x = 256 } }, stream, &a);
            }
            done += take;
        }
    }
};

test "CUDA TFQ3: MMA tileFor selects BM=16 for decode/verify, BM=32 for medium passes, and BM=64 on wide prompt chunks" {
    try std.testing.expectEqual(Tile.m16, tileFor(1));
    try std.testing.expectEqual(Tile.m16, tileFor(45));
    try std.testing.expectEqual(Tile.m16, tileFor(256));
    try std.testing.expectEqual(Tile.m32, tileFor(257));
    try std.testing.expectEqual(Tile.m32, tileFor(1024));
    try std.testing.expectEqual(Tile.m64, tileFor(2048));
    try std.testing.expectEqual(Tile.m64, tileFor(3072));
    try std.testing.expectEqual(Tile.m64, tileFor(4096));
}

test "CUDA TFQ3: MMA run refuses invalid shapes, TFQ4 hybrid layers, and unreserved scratch before touching CUDA" {
    const k: Kernels = undefined;
    var tk: tfq3.Kernels = undefined;
    tk.xrot = null;
    tk.xrot_elems = 0;
    const router: grouped.Router = undefined;
    const stream: Stream = undefined;
    const plan: grouped.Plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 };
    const base: tfq3.MoeLayer = .{ .weights = 0, .scales = 0, .metas = 0, .tables = 0, .experts = 512, .dims = 2560, .inter = 640 };

    try std.testing.expectError(error.Tfq3Shape, k.run(&tk, router, stream, base, 0, 2560, 0, 11, plan, 0, 0, 11, 0, 513, 512, .m16, 0.0, 1, true));
    try std.testing.expectError(error.Tfq3Shape, k.run(&tk, router, stream, .{ .weights = 0, .scales = 0, .metas = 0, .tables = 0, .experts = 512, .dims = 2500, .inter = 640 }, 0, 2500, 0, 11, plan, 0, 0, 11, 16, 513, 512, .m16, 0.0, 1, true));
    try std.testing.expectError(error.UnsupportedQuantization, k.run(&tk, router, stream, .{ .weights = 0, .scales = 0, .metas = 0, .tables = 0, .has_tfq4 = true, .experts = 512, .dims = 2560, .inter = 640 }, 0, 2560, 0, 11, plan, 0, 0, 11, 16, 513, 512, .m16, 0.0, 1, true));
    try std.testing.expectError(error.Tfq3ScratchNotReserved, k.run(&tk, router, stream, base, 0, 2560, 0, 11, plan, 0, 0, 11, 16, 513, 512, .m16, 0.0, 1, true));
}
