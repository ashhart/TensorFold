//! TFQ expert launches with checked geometry and scratch bounds.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq6 = fmt.tfq6;
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const base = @import("tfq6.zig");
const moe = @import("tfq6_moe.zig");
const MoeLayer = moe.MoeLayer;
const max_batch_experts = moe.max_batch_experts;
const maxTiles = moe.maxTiles;
const pickTileBm = moe.pickTileBm;
const tilesRegionBytes = moe.tilesRegionBytes;
const tile_bm_mid = moe.tile_bm_mid;
const tile_bm_prefill = moe.tile_bm_prefill;
const ergoSplitScratchCapRows = moe.ergoSplitScratchCapRows;

pub fn launchOwnPicks(k: *const base.Kernels, stream: Stream, picks_in: u64, picks_out: u64, total: u32, first: u32, count: u32) !void {
    if (total == 0) return;
    var a: launch_.Args = .{};
    a.add(picks_in);
    a.add(picks_out);
    a.add(total);
    a.add(first);
    a.add(count);
    try launch_.launch(k.moe_own_picks, .{ .grid = .{ .x = (total + 255) / 256 }, .block = .{ .x = 256 } }, stream, &a);
}

pub fn launchBucketTokens(k: *const base.Kernels, stream: Stream, picks: u64, tiles: u64, bucket_slots: u64, rows: u32, top_k: u32, pick_stride: u32, experts: u32, tile_bm: u32, max_tiles: u32) !void {
    if (rows == 0 or top_k == 0 or experts > max_batch_experts or tile_bm == 0 or max_tiles == 0) return error.InvalidTfq6Geometry;
    var a: launch_.Args = .{};
    a.add(picks);
    a.add(tiles);
    a.add(bucket_slots);
    a.add(rows);
    a.add(top_k);
    a.add(pick_stride);
    a.add(experts);
    a.add(tile_bm);
    a.add(max_tiles);
    try launch_.launch(k.moe_bucket, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, stream, &a);
}

pub const ActivationWorkspace = struct { ptr: u64, elements: usize, fp32: bool };

pub fn launchMoe(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    ey: u64,
    out_slot_stride: u32,
    rows: usize,
    top_k: u32,
    mode: tfq6.MoeActMode,
    param0: f32,
    param1: f32,
    in_f32: bool,
    out_f32: bool,
    workspace: ?ActivationWorkspace,
) !void {
    if (rows == 0 or top_k == 0 or !l.has_gate or l.dims == 0 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or x_stride < l.dims or pick_stride < top_k or out_slot_stride < top_k) {
        return error.InvalidTfq6Geometry;
    }
    const act = workspace orelse ActivationWorkspace{
        .ptr = (k.moe_act orelse return error.Tfq6ScratchNotReserved).ptr,
        .elements = k.moe_act_floats,
        .fp32 = true,
    };
    if (act.ptr == 0) return error.Tfq6ScratchNotReserved;
    const cap_rows = act.elements / (try std.math.mul(usize, top_k, l.inter));
    if (cap_rows == 0) return error.Tfq6ScratchNotReserved;
    const many = rows >= 2 and !l.solo;
    const can_batch = (l.prefers_a8 or many) and l.experts <= max_batch_experts and k.moe_batch != null and k.moe_batch_slots >= top_k;
    if (l.prefers_a8 and !can_batch) return error.Tfq6ScratchNotReserved;
    const step_cap: usize = if (can_batch) @min(cap_rows, k.moe_batch_slots / top_k) else cap_rows;
    // x moves four elements at a time from each chunk's base (y's rows are whole multiples of 128)
    if (rows > step_cap and x_stride % 4 != 0) return error.Tfq6UnalignedChunkStride;
    const tiles_off: usize = if (can_batch) try tilesRegionBytes(k.moe_batch_slots) else 0;
    const in_elem: usize = if (in_f32) 4 else 2;
    const out_elem: usize = if (out_f32) 4 else 2;
    const flags: u32 = @as(u32, @intFromBool(in_f32)) | (@as(u32, @intFromBool(out_f32)) << 1) | (@as(u32, @intFromBool(act.fp32)) << 2);

    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, step_cap);
        const x_off = x + done * x_stride * in_elem;
        const p_off = picks + done * @as(usize, pick_stride) * 4;
        const ey_off = ey + done * @as(usize, out_slot_stride) * l.dims * out_elem;
        if (can_batch and (l.prefers_a8 or (take >= 2 and !l.solo))) {
            const batch_buf = k.moe_batch.?;
            const run_a8 = l.prefers_a8;
            const tile_bm: u32 = if (run_a8) tile_bm_prefill else pickTileBm(take, top_k, l.experts);
            const mt = try maxTiles(@intCast(take), top_k, l.experts, tile_bm);
            try launchBucketTokens(k, stream, p_off, batch_buf.ptr, batch_buf.ptr + tiles_off, @intCast(take), top_k, pick_stride, l.experts, tile_bm, mt);
            const gu_fn = if (run_a8) k.moe_gu_a8_batched else if (tile_bm == tile_bm_mid) k.moe_gu_mid_m else k.moe_gu_batched;
            const dn_fn = if (run_a8) k.moe_down_a8_batched else if (tile_bm == tile_bm_mid) k.moe_down_mid_m else k.moe_down_batched;
            {
                var a: launch_.Args = .{};
                a.add(l.words);
                a.add(l.scales);
                a.add(l.su_sv);
                a.add(l.metas);
                a.add(x_off);
                a.add(batch_buf.ptr);
                a.add(batch_buf.ptr + tiles_off);
                a.add(act.ptr);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(@as(u32, @intCast(x_stride)));
                a.add(@backingInt(mode));
                a.add(param0);
                a.add(param1);
                a.add(flags);
                try launch_.launch(gu_fn, .{ .grid = .{ .x = mt, .y = l.inter >> 7 }, .block = .{ .x = 256 } }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                a.add(l.words);
                a.add(l.scales);
                a.add(l.su_sv);
                a.add(l.metas);
                a.add(act.ptr);
                a.add(batch_buf.ptr);
                a.add(batch_buf.ptr + tiles_off);
                a.add(ey_off);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(out_slot_stride);
                a.add(flags);
                try launch_.launch(dn_fn, .{ .grid = .{ .x = mt, .y = l.dims >> 7 }, .block = .{ .x = 256 } }, stream, &a);
            }
        } else {
            const slots: u32 = @intCast(take * top_k);
            // narrow experts fill few SMs: gate and up in their own blocks, the same sums (no change to any bit)
            const act_elem: usize = if (act.fp32) 4 else 2;
            const pre_off = std.mem.alignForward(usize, @as(usize, slots) * l.inter * act_elem, 256);
            const narrow = (l.inter >> 7) * slots < 96 or (l.solo and l.split_gu);
            const half = narrow and pre_off + @as(usize, slots) * 2 * l.inter * 4 <= act.elements * act_elem;
            if (half) {
                try launchGuHalf(k, stream, l, x_off, p_off, act.ptr, act.ptr + pre_off, slots, top_k, pick_stride, x_stride, mode, param0, param1, flags);
            } else {
                var a: launch_.Args = .{};
                a.add(l.words);
                a.add(l.scales);
                a.add(l.su_sv);
                a.add(l.metas);
                a.add(x_off);
                a.add(p_off);
                a.add(act.ptr);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(pick_stride);
                a.add(@as(u32, @intCast(x_stride)));
                a.add(@backingInt(mode));
                a.add(param0);
                a.add(param1);
                a.add(flags);
                try launch_.launch(k.moe_gu, .{ .grid = .{ .x = l.inter >> 7, .y = slots }, .block = .{ .x = 256 } }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                a.add(l.words);
                a.add(l.scales);
                a.add(l.su_sv);
                a.add(l.metas);
                a.add(act.ptr);
                a.add(p_off);
                a.add(ey_off);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(pick_stride);
                a.add(out_slot_stride);
                a.add(flags);
                try launch_.launch(k.moe_down, .{ .grid = .{ .x = l.dims >> 7, .y = slots }, .block = .{ .x = 256 } }, stream, &a);
            }
        }
        done += take;
    }
}

/// One-row gate and up as two blocks a row block (tf_tfq6_moe_gu_half), then the activation (tf_tfq6_moe_gu_finish).
fn launchGuHalf(k: *const base.Kernels, stream: Stream, l: MoeLayer, x: u64, picks: u64, act: u64, pre: u64, slots: u32, top_k: u32, pick_stride: u32, x_stride: usize, mode: tfq6.MoeActMode, param0: f32, param1: f32, flags: u32) !void {
    {
        var a: launch_.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas, x, picks, pre }) |v| a.add(v);
        inline for (.{ l.dims, l.inter, l.experts, top_k, pick_stride, @as(u32, @intCast(x_stride)), flags }) |v| a.add(v);
        try launch_.launch(k.moe_gu_half, .{ .grid = .{ .x = l.inter >> 7, .y = slots, .z = 2 }, .block = .{ .x = 256 } }, stream, &a);
    }
    var a: launch_.Args = .{};
    inline for (.{ l.su_sv, l.metas, picks, pre, act }) |v| a.add(v);
    inline for (.{ l.inter, l.experts, top_k, pick_stride, @backingInt(mode) }) |v| a.add(v);
    a.add(param0);
    a.add(param1);
    a.add(flags);
    try launch_.launch(k.moe_gu_finish, .{ .grid = .{ .x = l.inter >> 7, .y = slots }, .block = .{ .x = 32 } }, stream, &a);
}

pub fn launchMoeErgo(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    expert_norm_w: u64,
    picks: u64,
    pick_stride: u32,
    weights: u64,
    weight_stride: u32,
    out: u64,
    out_stride: u32,
    rows: usize,
    top_k: u32,
    eps: f32,
    in_f32: bool,
    out_f32: bool,
    norm_w_bf16: bool,
) !void {
    if (l.prefers_a8) return error.Tfq6A8MoeUnsupported;
    if (rows == 0 or top_k == 0 or l.has_gate or l.dims == 0 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or l.dims > 8192 or x_stride < l.dims or pick_stride < top_k or weight_stride < top_k or out_stride < l.dims) {
        return error.InvalidTfq6Geometry;
    }
    const act = k.moe_act orelse return error.Tfq6ScratchNotReserved;
    const split_cap = ergoSplitScratchCapRows(try std.math.mul(usize, k.moe_act_floats, 4), l.dims, l.inter, top_k);
    if (split_cap == 0) return error.Tfq6ScratchNotReserved;
    const can_batch = rows >= 2 and l.experts <= max_batch_experts and k.moe_batch != null and k.moe_batch_slots >= top_k;
    const step_cap: usize = if (can_batch) @min(split_cap, k.moe_batch_slots / top_k) else split_cap;
    // x moves four elements at a time from each chunk's base; the finalize pass stores out one element at a time
    if (rows > step_cap and x_stride % 4 != 0) return error.Tfq6UnalignedChunkStride;
    const tiles_off: usize = if (can_batch) try tilesRegionBytes(k.moe_batch_slots) else 0;
    const in_elem: usize = if (in_f32) 4 else 2;
    const out_elem: usize = if (out_f32) 4 else 2;
    const up_flags: u32 = @as(u32, @intFromBool(in_f32));
    const dn_flags: u32 = 2;
    const fin_flags: u32 = (@as(u32, @intFromBool(out_f32)) << 1) | (@as(u32, @intFromBool(norm_w_bf16)) << 3);

    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, step_cap);
        const x_off = x + done * x_stride * in_elem;
        const p_off = picks + done * @as(usize, pick_stride) * 4;
        const w_off = weights + done * @as(usize, weight_stride) * 4;
        const out_off = out + done * @as(usize, out_stride) * out_elem;
        const ey_ptr = act.ptr + std.mem.alignForward(usize, take * @as(usize, top_k) * l.inter * 2, 256);
        if (can_batch and take >= 2) {
            const batch_buf = k.moe_batch.?;
            const tile_bm = pickTileBm(take, top_k, l.experts);
            const mt = try maxTiles(@intCast(take), top_k, l.experts, tile_bm);
            try launchBucketTokens(k, stream, p_off, batch_buf.ptr, batch_buf.ptr + tiles_off, @intCast(take), top_k, pick_stride, l.experts, tile_bm, mt);
            const up_fn = if (tile_bm == tile_bm_mid) k.moe_ergo_up_mid_m else k.moe_ergo_up_batched;
            const dn_fn = if (tile_bm == tile_bm_mid) k.moe_down_mid_m else k.moe_down_batched;
            {
                var a: launch_.Args = .{};
                a.add(l.words);
                a.add(l.scales);
                a.add(l.su_sv);
                a.add(l.metas);
                a.add(x_off);
                a.add(batch_buf.ptr);
                a.add(batch_buf.ptr + tiles_off);
                a.add(act.ptr);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(@as(u32, @intCast(x_stride)));
                a.add(up_flags);
                try launch_.launch(up_fn, .{ .grid = .{ .x = mt, .y = l.inter >> 7 }, .block = .{ .x = 256 } }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                a.add(l.words);
                a.add(l.scales);
                a.add(l.su_sv);
                a.add(l.metas);
                a.add(act.ptr);
                a.add(batch_buf.ptr);
                a.add(batch_buf.ptr + tiles_off);
                a.add(ey_ptr);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(top_k);
                a.add(dn_flags);
                try launch_.launch(dn_fn, .{ .grid = .{ .x = mt, .y = l.dims >> 7 }, .block = .{ .x = 256 } }, stream, &a);
            }
        } else {
            const slots: u32 = @intCast(take * top_k);
            {
                var a: launch_.Args = .{};
                a.add(l.words);
                a.add(l.scales);
                a.add(l.su_sv);
                a.add(l.metas);
                a.add(x_off);
                a.add(p_off);
                a.add(act.ptr);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(pick_stride);
                a.add(@as(u32, @intCast(x_stride)));
                a.add(up_flags);
                try launch_.launch(k.moe_ergo_up_relu2, .{ .grid = .{ .x = l.inter >> 7, .y = slots }, .block = .{ .x = 256 } }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                a.add(l.words);
                a.add(l.scales);
                a.add(l.su_sv);
                a.add(l.metas);
                a.add(act.ptr);
                a.add(p_off);
                a.add(ey_ptr);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(pick_stride);
                a.add(top_k);
                a.add(dn_flags);
                try launch_.launch(k.moe_down, .{ .grid = .{ .x = l.dims >> 7, .y = slots }, .block = .{ .x = 256 } }, stream, &a);
            }
        }
        {
            var a: launch_.Args = .{};
            a.add(ey_ptr);
            a.add(expert_norm_w);
            a.add(p_off);
            a.add(w_off);
            a.add(out_off);
            a.add(l.dims);
            a.add(l.experts);
            a.add(top_k);
            a.add(pick_stride);
            a.add(weight_stride);
            a.add(out_stride);
            a.add(eps);
            a.add(fin_flags);
            try launch_.launch(k.moe_ergo_finalize, .{ .grid = .{ .x = @intCast(take) }, .block = .{ .x = 256 } }, stream, &a);
        }
        done += take;
    }
}
