//! Batched Multi-Stream Shared-Chain MTP Drafter (1 CB & 1x weight reads for B=2..4 concurrent streams!).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const kernels = @import("kernels.zig");
const forward = @import("forward.zig");
const layer = @import("layer.zig");
const Metal = @import("backend.zig").Metal;
const window = @import("backend.zig").window;

pub fn draftSharedBatch(m: *Metal, requests: []const be.DraftRequest) !bool {
    const B = requests.len;
    if (B < 2 or B > 4) return false;
    const model = &m.graph.model;
    const c = &model.c;
    const sc = &m.scratch;
    const H: usize = c.hidden;

    var slots: [4]u32 = undefined;
    var sync_rows_a: [4]u32 = undefined;
    var mtp_start_a: [4]u32 = undefined;
    var depths: [4]u32 = undefined;
    var total_sync: u32 = 0;
    var max_depth: u32 = 0;

    for (requests, 0..) |r, i| {
        const slot = try m.find(r.stream);
        for (slots[0..i]) |prev| if (prev == slot) return false;
        slots[i] = slot;
        const rec = &m.slots[slot];
        if (r.rows == null) {
            sync_rows_a[i] = 1;
            mtp_start_a[i] = if (r.start > 0) @as(u32, @intCast(r.start)) - 1 else 0;
        } else {
            const rows = r.rows.?;
            if (rows.len == 0 or rows.len != r.follow.len or rows.len > window) return error.NemochonkDraftArgs;
            sync_rows_a[i] = @intCast(rows.len);
            mtp_start_a[i] = @intCast(r.start);
        }
        const prefix_after = mtp_start_a[i] + sync_rows_a[i];
        const room: u32 = if (prefix_after < m.state.limits.max_ctx) m.state.limits.max_ctx - prefix_after else 0;
        depths[i] = @min(@min(r.depth, room), 4);
        if (depths[i] == 0) return false;
        if (depths[i] > max_depth) max_depth = depths[i];
        total_sync += sync_rows_a[i];
        _ = rec;
    }
    if (max_depth == 0 or total_sync > sc.rows_max or total_sync + 3 * @as(u32, @intCast(B)) > sc.rows_max + 8) return false;

    try m.flushPendingCommit();

    const sync_ids = sc.mtp_sync_ids.slice(u32, total_sync);
    const hf_dst = sc.h_final.slice(u8, @as(usize, total_sync) * H * 2);
    const mbase: usize = total_sync;
    const total_mr: usize = mbase + @as(usize, max_depth - 1) * B;
    const mr_all = sc.mtp_mrows.slice(kernels.DsaRow, total_mr);
    const h_idx = sc.mtp_tree_h_idx.slice(u32, B);

    var off: u32 = 0;
    var max_sync_pos: u32 = 0;
    var prefix_after_a: [4]u32 = undefined;
    sc.seg_first = @splat(0);
    sc.seg_rows = @splat(0);
    sc.seg_max_pos = @splat(0);

    for (requests, 0..) |r, i| {
        const slot = slots[i];
        const sr = sync_rows_a[i];
        const ms = mtp_start_a[i];
        if (r.rows == null) {
            const tok0: u32 = if (r.first) |f| switch (f) {
                .value => |v| v,
                .handle => |h| try m.readHandle(h),
            } else if (r.follow.len > 0) r.follow[0] else return error.NemochonkDraftArgs;
            sync_ids[off] = tok0;
            @memcpy(hf_dst[@as(usize, off) * H * 2 ..][0 .. H * 2], m.hLastBytes(slot));
        } else {
            const rows = r.rows.?;
            @memcpy(sync_ids[off..][0..sr], r.follow);
            const src_all = m.slot_verify_h.slice(u8, m.slots.len * window * H * 2)[@as(usize, slot) * window * H * 2 ..][0 .. window * H * 2];
            for (rows, 0..) |row_idx, j| {
                if (row_idx >= window) return error.NemochonkDraftArgs;
                @memcpy(hf_dst[@as(usize, off + @as(u32, @intCast(j))) * H * 2 ..][0 .. H * 2], src_all[@as(usize, row_idx) * H * 2 ..][0 .. H * 2]);
            }
        }
        for (0..sr) |j| {
            const pos = ms + @as(u32, @intCast(j));
            mr_all[off + j] = .{ .slot = slot, .pos = pos };
            if (pos > max_sync_pos) max_sync_pos = pos;
        }
        h_idx[i] = off + sr - 1;
        sc.seg_first[i] = off;
        sc.seg_rows[i] = sr;
        sc.seg_max_pos[i] = ms + sr - 1;
        prefix_after_a[i] = ms + sr;
        off += sr;
    }
    const max_ctx_m1 = m.state.limits.max_ctx - 1;
    var max_pos_d: [4]u32 = @splat(0);
    for (1..max_depth) |d| {
        for (0..B) |i| {
            const p = @min(prefix_after_a[i] + @as(u32, @intCast(d - 1)), max_ctx_m1);
            mr_all[mbase + (d - 1) * B + i] = .{ .slot = slots[i], .pos = p };
            if (p > max_pos_d[d]) max_pos_d[d] = p;
        }
    }

    const head = &model.head;
    const v_full = head.draft_head.N;
    const is_large = (c.hidden >= 4096);
    const v_d0: u32 = @min(@as(u32, 49152), v_full);
    const v_deep: u32 = @min(@as(u32, if (is_large) 65536 else 24576), v_full);
    const stride_k: u32 = if (head.draft_head.lbf11 != null) 6 else 4;
    const has_lut: u32 = @intFromBool(head.short_to_vocab != null);
    const lut_ref: kernels.Ref = if (head.short_to_vocab) |b| .{ .buf = b } else sc.ref("mtp_draft_ids");
    const Bu: u32 = @intCast(B);

    sc.is_tree = false;
    sc.rows = total_sync;
    sc.nseg = Bu;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        forward.encodeMtpEx(model, m.k, &m.state, sc, enc, sc.ref("mtp_sync_ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), null, total_sync, max_sync_pos);
        layer.sync(enc);
        m.k.gatherBf16Rows(enc, sc.ref("mtp_h_out"), sc.ref("mtp_tree_h_idx"), sc.ref("mtp_tree_h_in"), Bu, @intCast(H));
        layer.sync(enc);
        m.k.shortlistTop6(enc, sc.ref("mtp_tree_h_in"), head.draft_head, sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), Bu, @intCast(H), v_d0);
        layer.sync(enc);
        m.k.mtpBatchPick(enc, sc.ref("short_out_ids"), lut_ref, sc.ref("mtp_draft_ids"), sc.ref("mtp_held_gpu"), .{ .batch = Bu, .depth = 0, .stride_k = stride_k, .has_lut = has_lut });

        for (1..max_depth) |d| {
            sc.rows = Bu;
            sc.nseg = Bu;
            for (0..B) |i| {
                sc.seg_first[i] = @intCast(i);
                sc.seg_rows[i] = 1;
                sc.seg_max_pos[i] = @min(prefix_after_a[i] + @as(u32, @intCast(d - 1)), max_ctx_m1);
            }
            const h_in = if ((d & 1) == 1) sc.ref("mtp_tree_h_in") else sc.ref("mtp_h_out");
            const h_out = if ((d & 1) == 1) sc.ref("mtp_h_out") else sc.ref("mtp_tree_h_in");
            const mr_ref = sc.ref("mtp_mrows").at((mbase + (d - 1) * B) * @sizeOf(kernels.DsaRow));
            layer.sync(enc);
            forward.encodeMtpEx(model, m.k, &m.state, sc, enc, sc.ref("mtp_draft_ids"), h_in, mr_ref, h_out, null, Bu, max_pos_d[d]);
            layer.sync(enc);
            m.k.shortlistTop6(enc, h_out, head.draft_head, sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), Bu, @intCast(H), v_deep);
            layer.sync(enc);
            m.k.mtpBatchPick(enc, sc.ref("short_out_ids"), lut_ref, sc.ref("mtp_draft_ids"), sc.ref("mtp_held_gpu"), .{ .batch = Bu, .depth = @intCast(d), .stride_k = stride_k, .has_lut = has_lut });
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
    }

    const held_gpu = sc.mtp_held_gpu.slice(u32, @as(usize, max_depth) * B);
    for (0..B) |i| {
        const rec = &m.slots[slots[i]];
        rec.mtp_pos = prefix_after_a[i];
        rec.held_count = depths[i];
        rec.held_is_tree = false;
        for (0..depths[i]) |d| {
            rec.held[d] = held_gpu[d * B + i];
            rec.held_parents[d] = @as(i32, @intCast(d)) - 1;
        }
    }
    return true;
}
