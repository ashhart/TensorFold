//! Grouped CUDA TFQ5 MoE for wide passes, by expert; its bytes equal tfq5_moe.zig's per-pair kernels' at any width.
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const grouped = @import("grouped.zig");
const moe = @import("tfq5_moe.zig");
const fmt = @import("tfq3_format.zig").tfq5;

const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// Pairs an item: the grouped kernels' kTfq5gRows, and the opt-in MMA kernels' kTfq5mRows.
pub const tile: usize = 16;
pub const mma_tile: usize = 64;
/// Passes above this many rows take the grouped kernels; narrower ones keep the per-pair kernels.
pub const max_pair_rows: usize = 64;

/// Whether a pass of `rows` rows takes the grouped kernels.
pub fn takes(rows: usize) bool {
    return rows > max_pair_rows;
}

/// fp32 scratch a routed pair needs: its gate and up sums, then its activations.
pub fn pairFloats(inter: u32) usize {
    return 3 * @as(usize, inter);
}

/// Rows a chunk can hold in `bytes` of scratch at `top_k` routed pairs a row.
pub fn chunkRows(bytes: usize, top_k: u32, inter: u32) usize {
    return bytes / (@as(usize, top_k) * pairFloats(inter) * 4);
}

pub const Grouped = struct {
    gu: Function,
    finish: Function,
    down: Function,
    gu_mma: Function,
    down_mma: Function,

    /// The grouped kernels from the loaded TFQ5 module (kernels.tfq5).
    pub fn init(mod: Module) !Grouped {
        return .{
            .gu = try mod.function("tf_tfq5_moe_gu_grouped"),
            .finish = try mod.function("tf_tfq5_moe_finish_grouped"),
            .down = try mod.function("tf_tfq5_moe_down_grouped"),
            .gu_mma = try mod.function("tf_tfq5_moe_gu_mma"),
            .down_mma = try mod.function("tf_tfq5_moe_down_mma"),
        };
    }
};

/// One pass's routed experts as launchMoe takes them; `split` is the per-pair gate/up's input split it must match.
pub const Pass = struct {
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    ey: u64,
    out_slot_stride: u32,
    rows: usize,
    top_k: u32,
    split: u32 = 1,
    mode: fmt.MoeActMode,
    param0: f32 = 0,
    param1: f32 = 0,
    in_f32: bool,
    out_f32: bool,
    /// Opt-in FP16 MMA (TF_FLASHNEXT_TFQ5_MMA): not the per-pair bytes, so a row's depend on its pass's width.
    mma: bool = false,
};

/// Runs `p` in row chunks that fit `scratch`: plan by expert, gate/up sums, finish, down.
pub fn launch(g: Grouped, router: grouped.Router, plan: grouped.Plan, s: Stream, l: moe.MoeLayer, p: Pass, scratch: u64, scratch_bytes: usize) !void {
    if (p.rows == 0 or p.top_k == 0 or p.top_k > p.pick_stride or l.dims == 0 or l.inter == 0) return error.InvalidTfq5Geometry;
    if (l.dims % 128 != 0 or l.inter % 128 != 0 or p.x_stride < l.dims or p.split == 0 or (l.dims / 128) % p.split != 0) return error.InvalidTfq5Geometry;
    if (l.experts > grouped.max_experts) return error.InvalidTfq5Geometry;
    const cap = chunkRows(scratch_bytes, p.top_k, l.inter);
    if (cap == 0) return error.Tfq5ScratchNotReserved;
    const in_elem: usize = if (p.in_f32) 4 else 2;
    const out_elem: usize = if (p.out_f32) 4 else 2;
    const flags: u32 = @as(u32, @intFromBool(p.in_f32)) | (@as(u32, @intFromBool(p.out_f32)) << 1) | 4;
    var done: usize = 0;
    while (done < p.rows) {
        const take = @min(p.rows - done, cap);
        const x = p.x + done * p.x_stride * in_elem;
        const picks = p.picks + done * @as(usize, p.pick_stride) * 4;
        const ey = p.ey + done * @as(usize, p.out_slot_stride) * l.dims * out_elem;
        const pairs = take * p.pick_stride;
        const act = scratch + cap * p.top_k * 2 * @as(usize, l.inter) * 4;
        const t = if (p.mma) mma_tile else tile;
        try router.route(s, picks, pairs, l.experts, t, plan);
        const items: u32 = @intCast(grouped.maxItems(pairs, l.experts, t));
        {
            var a: launch_.Args = .{};
            inline for (.{ l.words, l.scales, l.su_sv, l.metas, l.lut_fp16, x, plan.items, plan.counts, plan.members, scratch }) |v| a.add(v);
            inline for (.{ l.dims, l.inter, l.experts, p.top_k, p.pick_stride, @as(u32, @intCast(p.x_stride)) }) |v| a.add(v);
            if (!p.mma) a.add(p.split);
            a.add(flags);
            try launch_.launch(if (p.mma) g.gu_mma else g.gu, .{ .grid = .{ .x = (l.inter >> 7) * 2, .y = items }, .block = .{ .x = 256 } }, s, &a);
        }
        {
            var a: launch_.Args = .{};
            inline for (.{ l.su_sv, l.metas, picks, scratch, act, ey }) |v| a.add(v);
            inline for (.{ l.dims, l.inter, l.experts, p.top_k, p.pick_stride, p.out_slot_stride, @backingInt(p.mode) }) |v| a.add(v);
            inline for (.{ p.param0, p.param1 }) |v| a.add(v);
            a.add(flags);
            try launch_.launch(g.finish, .{ .grid = .{ .x = l.inter >> 7, .y = @intCast(take * p.top_k) }, .block = .{ .x = 32 } }, s, &a);
        }
        {
            var a: launch_.Args = .{};
            inline for (.{ l.words, l.scales, l.su_sv, l.metas, l.lut_fp16, act, plan.items, plan.counts, plan.members, ey }) |v| a.add(v);
            inline for (.{ l.dims, l.inter, l.experts, p.top_k, p.pick_stride, p.out_slot_stride, flags }) |v| a.add(v);
            try launch_.launch(if (p.mma) g.down_mma else g.down, .{ .grid = .{ .x = l.dims >> 7, .y = items }, .block = .{ .x = 256 } }, s, &a);
        }
        done += take;
    }
}

test "CUDA TFQ5: grouped MoE threshold and chunk rows" {
    try std.testing.expect(!takes(64) and takes(65));
    try std.testing.expectEqual(@as(usize, 1024), chunkRows(1024 * 8 * 3 * 512 * 4, 8, 512));
    try std.testing.expectEqual(@as(usize, 0), chunkRows(8 * 3 * 512 * 4 - 1, 8, 512));
    try std.testing.expectEqual(@as(usize, 256 + 32), grouped.maxItems(8 * 64, 256, tile));
    try std.testing.expect(grouped.maxItems(8 * 1024, 256, mma_tile) <= grouped.maxItems(8 * 1024, 256, tile));
}
