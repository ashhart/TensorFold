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

/// Pairs an item: the grouped kernels' kTfq5gRows.
pub const tile: usize = 16;
/// The opt-in MMA kernels' BM and its pick by pass width, shared with TFQ3's: a row's bytes are the same at each BM.
pub const Tile = @import("tfq3_moe_mma.zig").Tile;
pub const tileFor = @import("tfq3_moe_mma.zig").tileFor;
/// Passes above this many rows take the grouped kernels; narrower ones keep the per-pair kernels.
pub const max_pair_rows: usize = 64;

/// Whether a pass of `rows` rows takes the grouped kernels; with the MMA switch on every width does.
pub fn takes(rows: usize) bool {
    return rows > max_pair_rows;
}

/// The MMA tile a pass of `rows` rows takes when `mma` (TF_FLASHNEXT_TFQ5_MMA) is on, else null.
pub fn mmaTile(mma: bool, rows: usize) ?Tile {
    return if (mma) tileFor(rows) else null;
}

/// fp32 scratch a routed pair needs: its gate and up sums, then its activations.
pub fn pairFloats(inter: u32) usize {
    return 3 * @as(usize, inter);
}

/// Rows a chunk can hold in `bytes` of scratch at `top_k` routed pairs a row.
pub fn chunkRows(bytes: usize, top_k: u32, inter: u32) usize {
    return bytes / (@as(usize, top_k) * pairFloats(inter) * 4);
}

/// fp32 scratch a routed pair needs when its activations live in the caller's Pass.act: its gate and up sums.
pub fn sumFloats(inter: u32) usize {
    return 2 * @as(usize, inter);
}

/// Rows a chunk can hold when `scratch_bytes` keeps only the sums and `act` the activations.
pub fn splitRows(scratch_bytes: usize, act: Act, top_k: u32, inter: u32, act_f32: bool) usize {
    const act_elem: usize = if (act_f32) 4 else 2;
    return @min(scratch_bytes / (@as(usize, top_k) * sumFloats(inter) * 4), act.bytes / (@as(usize, top_k) * inter * act_elem));
}

/// Caller-owned activations act[pair][inter]: bf16, or fp32 when the pass sets act_f32.
pub const Act = struct { addr: u64, bytes: usize };

pub const Grouped = struct {
    gu: Function,
    finish: Function,
    down: Function,
    gu_mma: [3]Function, // BM = 16, 32, 64
    down_mma: [3]Function,

    /// The grouped kernels from the loaded TFQ5 module (kernels.tfq5).
    pub fn init(mod: Module) !Grouped {
        return .{
            .gu = try mod.function("tf_tfq5_moe_gu_grouped"),
            .finish = try mod.function("tf_tfq5_moe_finish_grouped"),
            .down = try mod.function("tf_tfq5_moe_down_grouped"),
            .gu_mma = .{ try mod.function("tf_tfq5_moe_gu_mma16"), try mod.function("tf_tfq5_moe_gu_mma32"), try mod.function("tf_tfq5_moe_gu_mma64") },
            .down_mma = .{ try mod.function("tf_tfq5_moe_down_mma16"), try mod.function("tf_tfq5_moe_down_mma32"), try mod.function("tf_tfq5_moe_down_mma64") },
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
    act_f32: bool = true,
    /// Opt-in FP16 MMA tile (TF_FLASHNEXT_TFQ5_MMA): not the per-pair bytes, but the same ones at every width and BM.
    mma: ?Tile = null,
    /// Activations in a caller buffer instead of after the sums in scratch; null keeps them in scratch.
    act: ?Act = null,
};

/// Runs `p` in row chunks that fit `scratch`: plan by expert, gate/up sums, finish, down.
pub fn launch(g: Grouped, router: grouped.Router, plan: grouped.Plan, s: Stream, l: moe.MoeLayer, p: Pass, scratch: u64, scratch_bytes: usize) !void {
    if (p.rows == 0 or p.top_k == 0 or p.top_k > p.pick_stride or l.dims == 0 or l.inter == 0) return error.InvalidTfq5Geometry;
    if (l.dims % 128 != 0 or l.inter % 128 != 0 or p.x_stride < l.dims or p.split == 0 or (l.dims / 128) % p.split != 0) return error.InvalidTfq5Geometry;
    if (l.experts > grouped.max_experts) return error.InvalidTfq5Geometry;
    if (!p.act_f32 and p.mma != null) return error.InvalidTfq5Geometry;
    const cap = if (p.act) |a| splitRows(scratch_bytes, a, p.top_k, l.inter, p.act_f32) else chunkRows(scratch_bytes, p.top_k, l.inter);
    if (cap == 0) return error.Tfq5ScratchNotReserved;
    const in_elem: usize = if (p.in_f32) 4 else 2;
    const out_elem: usize = if (p.out_f32) 4 else 2;
    const flags: u32 = @as(u32, @intFromBool(p.in_f32)) | (@as(u32, @intFromBool(p.out_f32)) << 1) | (@as(u32, @intFromBool(p.act_f32)) << 2);
    var done: usize = 0;
    while (done < p.rows) {
        const take = @min(p.rows - done, cap);
        const x = p.x + done * p.x_stride * in_elem;
        const picks = p.picks + done * @as(usize, p.pick_stride) * 4;
        const ey = p.ey + done * @as(usize, p.out_slot_stride) * l.dims * out_elem;
        const pairs = take * p.pick_stride;
        const act = if (p.act) |a| a.addr else scratch + cap * p.top_k * 2 * @as(usize, l.inter) * 4;
        const t: usize = if (p.mma) |m| @backingInt(m) else tile;
        const at: usize = if (p.mma) |m| std.math.log2(@backingInt(m)) - 4 else 0;
        try router.route(s, picks, pairs, l.experts, t, plan);
        const items: u32 = @intCast(grouped.maxItems(pairs, l.experts, t));
        {
            var a: launch_.Args = .{};
            inline for (.{ l.words, l.scales, l.su_sv, l.metas, l.lut_fp16, x, plan.items, plan.counts, plan.members, scratch }) |v| a.add(v);
            inline for (.{ l.dims, l.inter, l.experts, p.top_k, p.pick_stride, @as(u32, @intCast(p.x_stride)) }) |v| a.add(v);
            if (p.mma == null) a.add(p.split);
            a.add(flags);
            try launch_.launch(if (p.mma != null) g.gu_mma[at] else g.gu, .{ .grid = .{ .x = (l.inter >> 7) * 2, .y = items }, .block = .{ .x = 256 } }, s, &a);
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
            try launch_.launch(if (p.mma != null) g.down_mma[at] else g.down, .{ .grid = .{ .x = l.dims >> 7, .y = items }, .block = .{ .x = 256 } }, s, &a);
        }
        done += take;
    }
}

test "CUDA TFQ5: grouped MoE threshold and chunk rows" {
    try std.testing.expect(!takes(64) and takes(65));
    try std.testing.expectEqual(@as(usize, 1024), chunkRows(1024 * 8 * 3 * 512 * 4, 8, 512));
    try std.testing.expectEqual(@as(usize, 0), chunkRows(8 * 3 * 512 * 4 - 1, 8, 512));
    try std.testing.expectEqual(@as(usize, 256 + 32), grouped.maxItems(8 * 64, 256, tile));
    try std.testing.expect(grouped.maxItems(8 * 1024, 256, 64) <= grouped.maxItems(8 * 1024, 256, tile));
}

test "CUDA TFQ5: caller activations leave only the sums in scratch, chunked by the smaller room" {
    const act: Act = .{ .addr = 0, .bytes = 1024 * 8 * 512 * 2 };
    try std.testing.expectEqual(@as(usize, 1024), splitRows(1024 * 8 * sumFloats(512) * 4, act, 8, 512, false));
    try std.testing.expectEqual(@as(usize, 1024), splitRows(1024 * 8 * pairFloats(512) * 4, act, 8, 512, false));
    try std.testing.expectEqual(@as(usize, 512), splitRows(1024 * 8 * sumFloats(512) * 4, act, 8, 512, true));
    try std.testing.expectEqual(@as(usize, 0), splitRows(8 * sumFloats(512) * 4 - 1, act, 8, 512, false));
    try std.testing.expectEqual(@as(usize, 2 * 512), sumFloats(512));
}

test "CUDA TFQ5: the MMA switch takes every width, decode included, at TFQ3's tile rule" {
    try std.testing.expectEqual(@as(?Tile, null), mmaTile(false, 4096));
    try std.testing.expectEqual(@as(?Tile, .m16), mmaTile(true, 1));
    try std.testing.expectEqual(@as(?Tile, .m32), mmaTile(true, 257));
    try std.testing.expectEqual(@as(?Tile, .m64), mmaTile(true, 2048));
}
