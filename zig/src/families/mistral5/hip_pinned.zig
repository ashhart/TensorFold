//! Zero-copy pinned coherent host staging and dual-rank overlapped D2H readbacks.
const std = @import("std");
const sampling = @import("hip_sampling.zig");

pub const max_pinned_rows: usize = 64;
pub const batch_bank_stride: usize = 256 * 1024; // 2 ping-pong banks [0..256K) and [256K..512K)

/// Non-overlapping pinned offsets inside `rk.batch_meta_host.host` (640 KiB; 0..512 KiB are ping-pong H2D banks).
pub const off_step_meta: usize = 524288; // 64 B (up to 16 x i32)
pub const off_step_ids: usize = 524352; // 256 B (up to 64 x i32)
pub const off_argmax_val: usize = 524608; // 256 B (up to 64 x f32)
pub const off_argmax_id: usize = 524864; // 256 B (up to 64 x i32)
pub const off_draft_ids: usize = 525120; // 256 B (up to 64 x i32)
pub const off_draft_conf: usize = 525376; // 256 B (up to 64 x f32)
pub const off_verify_ids: usize = 525632; // 256 B (up to 64 x i32)
pub const off_verify_meta: usize = 525888; // 64 B
pub const off_actual_rows_in: usize = 525952; // 64 B (up to 16 x i32)
pub const off_actual_rows_out: usize = 526016; // 64 B (up to 16 x i32)
pub const off_chain_out_192: usize = 526016; // 192 B coalesced: [0..64) draft_ids, [64..128) conf, [128..192) actual
pub const off_prefill_ids_256: usize = 526336; // 1024 B (up to 256 x i32)
pub const off_topk_vals: usize = 528384; // 16384 B (up to 64 x 64 x f32)
pub const off_topk_ids: usize = 544768; // 16384 B (up to 64 x 64 x i32)
pub const off_draft_mvals: usize = 561152; // 32768 B (up to 64 x 128 x f32)
pub const off_draft_mids: usize = 593920; // 32768 B (up to 64 x 128 x i32)

pub fn stageHtod(eng: anytype, rk: anytype, dst_dev: u64, host_off: usize, src: []const u8) !void {
    if (rk.batch_meta_host.host.len >= host_off + src.len) {
        const dst = rk.batch_meta_host.host[host_off .. host_off + src.len];
        @memcpy(dst, src);
        try eng.hip.htodAsync(dst_dev, dst, rk.stream);
        return;
    }
    try eng.hip.htodAsync(dst_dev, src, rk.stream);
}

pub fn stageStepMeta(eng: anytype, rk: anytype, meta: []const i32) !void {
    try stageHtod(eng, rk, rk.d_step_meta, off_step_meta, std.mem.sliceAsBytes(meta));
}

pub fn stagePrefillIds(eng: anytype, rk: anytype, ids: []const i32) !void {
    try stageHtod(eng, rk, rk.prefill_token_ids, off_step_ids, std.mem.sliceAsBytes(ids));
}

/// Copies 1..4 coherent pinned host regions (`batch_meta_host.dev`) to VRAM in 1 L2/MALL-coherent launch.
pub fn copySysToVram4(eng: anytype, rk: anytype, dsts: [4]u64, host_offs: [4]usize, bytes: [4]usize) !void {
    var max_b: usize = 0;
    for (bytes) |b| max_b = @max(max_b, b);
    if (max_b == 0) return;
    if (rk.k.w17.w32_copy_sys_to_vram != null and rk.batch_meta_host.dev != 0) {
        asm volatile ("" ::: .{ .memory = true });
        var d0 = dsts[0]; var s0: u64 = if (bytes[0] > 0) rk.batch_meta_host.dev + host_offs[0] else 0; var b0: i64 = @intCast(bytes[0]);
        var d1 = dsts[1]; var s1: u64 = if (bytes[1] > 0) rk.batch_meta_host.dev + host_offs[1] else 0; var b1: i64 = @intCast(bytes[1]);
        var d2 = dsts[2]; var s2: u64 = if (bytes[2] > 0) rk.batch_meta_host.dev + host_offs[2] else 0; var b2: i64 = @intCast(bytes[2]);
        var d3 = dsts[3]; var s3: u64 = if (bytes[3] > 0) rk.batch_meta_host.dev + host_offs[3] else 0; var b3: i64 = @intCast(bytes[3]);
        const n8 = (max_b + 7) >> 3;
        const gx: u32 = @intCast(@max(@as(usize, 1), @min((n8 + 255) >> 8, 64)));
        var args = [_]?*anyopaque{ &d0, &s0, &b0, &d1, &s1, &b1, &d2, &s2, &b2, &d3, &s3, &b3 };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w32_copy_sys_to_vram, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        return;
    }
    for (0..4) |i| {
        if (bytes[i] > 0 and dsts[i] != 0) {
            try eng.hip.htodAsync(dsts[i], rk.batch_meta_host.host[host_offs[i] .. host_offs[i] + bytes[i]], rk.stream);
        }
    }
}

/// Stages `src` in pinned memory at `host_off` and copies via `w32_copy_sys_to_vram` (0 SDMA blits).
pub fn stageSysToVram1(eng: anytype, rk: anytype, dst_dev: u64, host_off: usize, src: []const u8) !void {
    if (src.len == 0) return;
    if (rk.batch_meta_host.host.len >= host_off + src.len) {
        @memcpy(rk.batch_meta_host.host[host_off .. host_off + src.len], src);
        try copySysToVram4(eng, rk, .{ dst_dev, 0, 0, 0 }, .{ host_off, 0, 0, 0 }, .{ src.len, 0, 0, 0 });
        return;
    }
    try eng.hip.htodAsync(dst_dev, src, rk.stream);
}

/// Queues coalesced argmax `(vals, ids)` D2H on a single rank (caller already called `setDevice(rk.device_id)`).
pub fn queueArgmaxDtohRank(eng: anytype, rk: anytype, rows: usize) !void {
    std.debug.assert(rows <= max_pinned_rows);
    const bytes = rows * @sizeOf(f32);
    const stride_b = max_pinned_rows * @sizeOf(f32);
    if (rk.argmax_buf == rk.argmax_val_buf + stride_b) {
        const hboth = rk.batch_meta_host.host[off_argmax_val .. off_argmax_val + stride_b + bytes];
        try eng.hip.dtohAsync(hboth, rk.argmax_val_buf, rk.stream);
    } else {
        try eng.hip.dtohAsync(rk.batch_meta_host.host[off_argmax_val .. off_argmax_val + bytes], rk.argmax_val_buf, rk.stream);
        try eng.hip.dtohAsync(rk.batch_meta_host.host[off_argmax_id .. off_argmax_id + bytes], rk.argmax_buf, rk.stream);
    }
}

/// Queues coalesced top-k `(vals, ids)` D2H on a single rank (caller already called `setDevice(rk.device_id)`).
pub fn queueTopkDtohRank(eng: anytype, rk: anytype, row_off: usize, rows: usize) !void {
    const k: usize = sampling.gpu_topk_k;
    std.debug.assert(rows <= max_pinned_rows);
    const bytes = rows * k * @sizeOf(f32);
    const stride_b = max_pinned_rows * k * @sizeOf(f32);
    const dev_off: u64 = @intCast(row_off * k * @sizeOf(f32));
    if (row_off == 0 and rk.topk_ids_buf == rk.topk_vals_buf + stride_b) {
        const hboth = rk.batch_meta_host.host[off_topk_vals .. off_topk_vals + stride_b + bytes];
        try eng.hip.dtohAsync(hboth, rk.topk_vals_buf, rk.stream);
    } else {
        try eng.hip.dtohAsync(rk.batch_meta_host.host[off_topk_vals .. off_topk_vals + bytes], rk.topk_vals_buf + dev_off, rk.stream);
        try eng.hip.dtohAsync(rk.batch_meta_host.host[off_topk_ids .. off_topk_ids + bytes], rk.topk_ids_buf + dev_off, rk.stream);
    }
}

/// Reduces already-synced pinned per-rank argmax buffers into `out_ids[0..rows]`.
pub fn reduceSyncedArgmaxRows(eng: anytype, rows: usize, use_ranked_draft: bool, out_ids: []u32) void {
    var best_vals: [max_pinned_rows]f32 = @splat(-std.math.inf(f32));
    @memset(out_ids[0..rows], 0);
    for (eng.ranks) |*rk| {
        const vals: [*]const f32 = @ptrCast(@alignCast(rk.batch_meta_host.host.ptr + off_argmax_val));
        const ids: [*]const i32 = @ptrCast(@alignCast(rk.batch_meta_host.host.ptr + off_argmax_id));
        for (0..rows) |r| {
            const v = vals[r];
            const raw_id = ids[r];
            if (v > best_vals[r]) {
                best_vals[r] = v;
                if (use_ranked_draft and raw_id >= 0 and @as(usize, @intCast(raw_id)) < rk.host_draft_lut.len) {
                    out_ids[r] = rk.host_draft_lut[@intCast(raw_id)];
                } else {
                    out_ids[r] = @intCast(@max(raw_id, 0));
                }
            }
        }
    }
}

/// Overlaps D2H of argmax across all TP ranks in pinned memory, then syncs all ranks once.
pub fn readArgmaxRows(eng: anytype, rows: usize, use_ranked_draft: bool, out_ids: []u32) !void {
    std.debug.assert(rows <= max_pinned_rows and out_ids.len >= rows);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try queueArgmaxDtohRank(eng, rk, rows);
    }
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try eng.hip.syncStream(rk.stream);
    }
    reduceSyncedArgmaxRows(eng, rows, use_ranked_draft, out_ids);
}

/// Overlaps D2H of per-rank top-k `(vals, ids)` across all TP ranks in pinned memory, then syncs all ranks once.
pub fn readTopkRows(
    eng: anytype,
    row_off: usize,
    rows: usize,
    use_ranked_draft: bool,
    out_vals: *[2][max_pinned_rows * sampling.gpu_topk_k]f32,
    out_ids: *[2][max_pinned_rows * sampling.gpu_topk_k]i32,
) !void {
    const k: usize = sampling.gpu_topk_k;
    std.debug.assert(rows <= max_pinned_rows);
    const count = rows * k;
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try queueTopkDtohRank(eng, rk, row_off, rows);
    }
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try eng.hip.syncStream(rk.stream);
    }
    for (eng.ranks, 0..) |*rk, ri| {
        const vals: [*]const f32 = @ptrCast(@alignCast(rk.batch_meta_host.host.ptr + off_topk_vals));
        const ids: [*]const i32 = @ptrCast(@alignCast(rk.batch_meta_host.host.ptr + off_topk_ids));
        @memcpy(out_vals[ri][0..count], vals[0..count]);
        @memcpy(out_ids[ri][0..count], ids[0..count]);
        if (use_ranked_draft) {
            for (0..count) |i| {
                const lid = out_ids[ri][i];
                if (lid >= 0 and @as(usize, @intCast(lid)) < rk.host_draft_lut.len) {
                    out_ids[ri][i] = @intCast(rk.host_draft_lut[@intCast(lid)]);
                }
            }
        }
    }
}

/// Convenience wrapper for single-row distributed TopKDist (used by `forwardTokenSlot` and `forwardMtpDraft`).
pub fn readSingleTopKDist(
    eng: anytype,
    row: usize,
    use_ranked_draft: bool,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) !sampling.TopKDist {
    const k: usize = sampling.gpu_topk_k;
    var all_vals: [2][max_pinned_rows * sampling.gpu_topk_k]f32 = undefined;
    var all_ids: [2][max_pinned_rows * sampling.gpu_topk_k]i32 = undefined;
    try readTopkRows(eng, row, 1, use_ranked_draft, &all_vals, &all_ids);
    var vals: [sampling.max_merged_cands]f32 = undefined;
    var ids: [sampling.max_merged_cands]i32 = undefined;
    var cnt: usize = 0;
    for (0..eng.ranks.len) |ri| {
        @memcpy(vals[cnt .. cnt + k], all_vals[ri][0..k]);
        @memcpy(ids[cnt .. cnt + k], all_ids[ri][0..k]);
        cnt += k;
    }
    return sampling.buildTopKDist(vals[0..cnt], ids[0..cnt], temperature, top_k, top_p, min_p);
}

/// Computes a deterministic signature for an ordered slot list to skip redundant pointer uploads.
pub fn slotListSig(slots: []const usize, kind_tag: u64) u64 {
    var h: u64 = 0xcbf29ce484222325 ^ (kind_tag *% 0x9e3779b97f4a7c15) ^ @as(u64, slots.len);
    for (slots) |s| {
        h ^= @as(u64, s) + 1;
        h *%= 0x100000001b3;
    }
    return if (h == 0) 1 else h;
}
