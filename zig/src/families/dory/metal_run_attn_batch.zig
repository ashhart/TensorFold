//! Batched multi-segment decode attention and single-dispatch fused attention-gate encoders.
const std = @import("std");
const mtl = @import("metal");
const model = @import("metal_model.zig");
const wts = @import("metal_weights.zig");
const st = @import("metal_state.zig");
const rt = @import("metal_run_types.zig");

const B = rt.B;
const bo = rt.bo;
const eps = rt.eps;
const Enc = rt.Enc;
const Segment = rt.Segment;
const AttnOut = rt.AttnOut;
const Exl3QkvSums = rt.Exl3QkvSums;
const QkArgs = rt.QkArgs;
const SegDesc = rt.SegDesc;
const QkBatchArgs = rt.QkBatchArgs;
const VecBatchArgs = rt.VecBatchArgs;
const FusedAttnGateArgs = rt.FusedAttnGateArgs;
const max_batch_segs = rt.max_batch_segs;
const skvPlan = rt.skvPlan;

pub fn decodeVecRowPack(high_core: bool, head_dim: usize, kv_heads: usize, rows: usize, blocks: usize) u32 {
    if (head_dim != 256 or rows < 2 or blocks < 2) return 1;
    const min_tgs: usize = if (high_core) 128 else 32;
    if (rows >= 4 and blocks >= 4 and kv_heads * ((rows + 3) / 4) * blocks >= min_tgs) return 4;
    if (kv_heads * ((rows + 1) / 2) * blocks >= min_tgs) return 2;
    return 1;
}

pub fn tryFusedExl3AttnGate(
    x: Enc,
    segments: []const Segment,
    cache_idx: usize,
    full: bool,
    a: wts.Attn,
    buf: mtl.Buffer,
    off_q: usize,
    off_k: usize,
    off_v: usize,
    off_g: usize,
    sk_qkvg: u32,
    n_rows: usize,
) !bool {
    const em = x.m.exl3_m3 orelse return false;
    const c = x.m.config;
    const s = x.s;
    const e = x.e;
    const dh = c.head_dim;
    // Only fuse attn+rot_gate on pre-M5 high-core when enough rows (48..128: m=64, n=4/8 verify) saturate 16-SG TGs.
    if (!em.high_core or n_rows < 48 or n_rows > 128) return false;
    if (dh != 256 or c.heads > 16 or c.kv_heads > 4 or c.heads % c.kv_heads != 0) return false;
    if (segments.len == 0 or segments.len > 8) return false;

    var fa: FusedAttnGateArgs = .{
        .total_rows = @intCast(n_rows),
        .heads = @intCast(c.heads),
        .kv_heads = @intCast(c.kv_heads),
        .window = if (full) 0 else @intCast(c.window),
        .n_segs = @intCast(segments.len),
        .split_k = sk_qkvg,
        .plane_rows = @intCast(n_rows),
        .scale = c.factors().attn,
        .eps = eps,
        .q_f_off = @intCast(off_q / 4),
        .k_f_off = @intCast(off_k / 4),
        .v_f_off = @intCast(off_v / 4),
        .g_f_off = @intCast(off_g / 4),
    };
    var descs: [8]SegDesc = undefined;
    var max_seg_rows: usize = 0;
    var local_off: usize = 0;
    for (segments, 0..) |seg, bi| {
        if (!x.force_decode_attn and seg.rows > st.window_rows and (seg.p0 + seg.rows > 256) and x.m.prompt_attn != null) return false;
        const chunk: usize = if (full) st.fullChunk(seg.cache.capacity) else st.sliding_chunk;
        const first = (if (full) 0 else (seg.p0 + 1) -| c.window) / chunk;
        const blocks = (seg.p0 + seg.rows - 1) / chunk - first + 1;
        if (blocks != 1) return false;
        const k_off = seg.cache.keys(cache_idx);
        const v_off = seg.cache.values(cache_idx);
        const ring = seg.cache.ring(cache_idx);
        fa.row_off[bi] = @intCast(local_off);
        fa.rows[bi] = @intCast(seg.rows);
        fa.pos[bi] = @intCast(seg.p0);
        fa.ring[bi] = @intCast(ring);
        fa.chunk[bi] = @intCast(chunk);
        fa.first[bi] = @intCast(first);
        fa.v_elem_off[bi] = @intCast((v_off - k_off) / 2);
        descs[bi] = .{
            .k_ptr = seg.cache.kv.gpuAddress() + k_off,
            .v_ptr = seg.cache.kv.gpuAddress() + v_off,
            .p0 = @intCast(seg.p0),
            .rows = @intCast(seg.rows),
            .row_off = @intCast(local_off),
            .ring = @intCast(ring),
            .first = @intCast(first),
            .blocks = 1,
            .chunk = @intCast(chunk),
        };
        max_seg_rows = @max(max_seg_rows, seg.rows);
        local_off += seg.rows;
    }

    const q = a.q.exl3;
    const k = a.k.exl3;
    const v = a.v.exl3;
    const g = a.g.exl3;
    const o = a.o.exl3;
    const qd = c.qDim();
    const kvd = c.kvDim();

    const cs_off: usize = if (full) s.rows * dh * 4 else 0;
    if (segments.len > 1) {
        for (segments) |seg| e.useResource(seg.cache.kv, 3);
        const desc_bytes = std.mem.sliceAsBytes(descs[0..segments.len]);
        e.setPipeline(x.m.pipe(.exl3_rot_qk_rope_l2_batch));
        e.setBuffer(buf, off_q, 0);
        e.setBuffer(buf, off_k, 1);
        e.setBuffer(buf, off_v, 2);
        e.setBuffer(q.svh.buffer, q.svh.offset, 3);
        e.setBuffer(k.svh.buffer, k.svh.offset, 4);
        e.setBuffer(v.svh.buffer, v.svh.offset, 5);
        e.setBuffer(s.rope_cs, cs_off, 6);
        e.setBuffer(a.qs, 0, 7);
        e.setValue(QkBatchArgs{
            .heads = @intCast(c.heads),
            .kv_heads = @intCast(c.kv_heads),
            .head_dim = @intCast(dh),
            .q_stride = @intCast(qd),
            .kv_stride = @intCast(kvd),
            .n_segs = @intCast(segments.len),
            .eps = eps,
            .split_k = sk_qkvg,
            .plane_rows = @intCast(n_rows),
        }, 8);
        e.setBytes(desc_bytes, 9);
        e.setBuffer(s.qn, 0, 10);
        e.dispatchGroups(mtl.Size.of(c.heads + 2 * c.kv_heads, max_seg_rows, segments.len), mtl.Size.of(32, 1, 1));
        x.barrier();
    } else {
        const seg = segments[0];
        e.setPipeline(x.m.pipe(.exl3_rot_qk_rope_l2));
        e.setBuffer(buf, off_q, 0);
        e.setBuffer(buf, off_k, 1);
        e.setBuffer(buf, off_v, 2);
        e.setBuffer(q.svh.buffer, q.svh.offset, 3);
        e.setBuffer(k.svh.buffer, k.svh.offset, 4);
        e.setBuffer(v.svh.buffer, v.svh.offset, 5);
        e.setBuffer(s.rope_cs, cs_off, 6);
        e.setBuffer(a.qs, 0, 7);
        e.setValue(QkArgs{
            .rows = @intCast(seg.rows),
            .heads = @intCast(c.heads),
            .kv_heads = @intCast(c.kv_heads),
            .head_dim = @intCast(dh),
            .pos = @intCast(seg.p0),
            .ring = @intCast(seg.cache.ring(cache_idx)),
            .q_stride = @intCast(qd),
            .kv_stride = @intCast(kvd),
            .eps = eps,
            .row_off = 0,
            .split_k = sk_qkvg,
            .plane_rows = @intCast(n_rows),
        }, 8);
        e.setBuffer(s.qn, 0, 9);
        e.setBuffer(seg.cache.kv, seg.cache.keys(cache_idx), 10);
        e.setBuffer(seg.cache.kv, seg.cache.values(cache_idx), 11);
        e.dispatchGroups(mtl.Size.of(c.heads + 2 * c.kv_heads, seg.rows, 1), mtl.Size.of(32, 1, 1));
        x.barrier();
    }

    e.setPipeline(x.m.pipe(.exl3_attn_gate_rot));
    e.setBuffer(s.qn, 0, 0);
    e.setBuffer(buf, off_g, 1);
    e.setBuffer(g.svh.buffer, g.svh.offset, 2);
    e.setBuffer(a.sg, 0, 3);
    e.setBuffer(o.suh.buffer, o.suh.offset, 4);
    e.setBuffer(buf, 0, 5);
    e.setValue(fa, 6);
    for (0..8) |bi| {
        const seg = if (bi < segments.len) segments[bi] else segments[0];
        e.setBuffer(seg.cache.kv, seg.cache.keys(cache_idx), @intCast(7 + bi));
    }
    e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(32, c.heads, 1));
    x.barrier();
    return true;
}

pub fn attendBatched(
    x: Enc,
    segments: []const Segment,
    cache_idx: usize,
    full: bool,
    inv_buf: mtl.Buffer,
    a: wts.Attn,
    exl3_qkv_sums: ?Exl3QkvSums,
) !?AttnOut {
    if (segments.len <= 1 or segments.len > max_batch_segs) return null;
    const c = x.m.config;
    const s = x.s;
    const e = x.e;
    const qd = c.qDim();
    const kvd = c.kvDim();
    const dh = c.head_dim;
    const is_nax = x.m.device.tensorUnits();
    const high_core = if (x.m.exl3_m3) |em| em.high_core else model.isHighCoreDevice(x.m.device);
    var max_seg_rows: usize = 0;
    var total_rows: usize = 0;
    var max_blocks: usize = 1;
    var any_single_blk = false;
    var descs: [max_batch_segs]SegDesc = undefined;
    const g_ratio_b = c.heads / c.kv_heads;
    const has_skv_nax = !x.force_decode_attn and !x.m.prompt_attn_m3 and x.m.prompt_attn_split != null and x.m.prompt_attn_merge != null and
        is_nax and g_ratio_b > 0 and g_ratio_b <= 32 and (32 % g_ratio_b == 0);
    for (segments, 0..) |seg, si| {
        if (seg.rows > st.window_rows) return null;
        if (has_skv_nax and ((full and segments.len <= 8 and seg.p0 + seg.rows >= 4096) or segments.len <= 2) and
            skvPlan(full, c.window, seg.p0, seg.rows, s.part_slots) != null) return null;
        const ring = seg.cache.ring(cache_idx);
        const chunk: usize = if (full) st.fullChunk(seg.cache.capacity) else st.sliding_chunk;
        const first = (if (full) 0 else (seg.p0 + 1) -| c.window) / chunk;
        const blocks = (seg.p0 + seg.rows - 1) / chunk - first + 1;
        if (blocks > st.max_blocks) return error.DoryTooManyBlocks;
        if (blocks == 1) any_single_blk = true;
        descs[si] = .{
            .k_ptr = seg.cache.kv.gpuAddress() + seg.cache.keys(cache_idx),
            .v_ptr = seg.cache.kv.gpuAddress() + seg.cache.values(cache_idx),
            .p0 = @intCast(seg.p0),
            .rows = @intCast(seg.rows),
            .row_off = @intCast(total_rows),
            .ring = @intCast(ring),
            .first = @intCast(first),
            .blocks = @intCast(blocks),
            .chunk = @intCast(chunk),
        };
        max_seg_rows = @max(max_seg_rows, seg.rows);
        max_blocks = @max(max_blocks, blocks);
        total_rows += seg.rows;
    }
    if (max_blocks > 1 and total_rows * max_blocks > s.part_slots) return null;

    for (segments) |seg| e.useResource(seg.cache.kv, 3);
    const desc_bytes = std.mem.sliceAsBytes(descs[0..segments.len]);
    const max_m3_fuse_rows: usize = if (high_core) 16 else 4;
    const batch_fuse_gate = exl3_qkv_sums != null and dh == 256 and (qd % 128 == 0) and c.heads <= 32 and
        (if (is_nax) exl3_qkv_sums.?.sk == 1 else total_rows <= max_m3_fuse_rows);
    if (exl3_qkv_sums) |sqkv| {
        const q = a.q.exl3;
        const k = a.k.exl3;
        const v = a.v.exl3;
        const cs_off: usize = if (full) s.rows * dh * 4 else 0;
        const qkba: QkBatchArgs = .{
            .heads = @intCast(c.heads),
            .kv_heads = @intCast(c.kv_heads),
            .head_dim = @intCast(dh),
            .q_stride = @intCast(qd),
            .kv_stride = @intCast(kvd),
            .n_segs = @intCast(segments.len),
            .eps = eps,
            .split_k = sqkv.sk,
            .plane_rows = @intCast(sqkv.plane_rows),
        };
        if (batch_fuse_gate) {
            const g = a.g.exl3;
            e.setPipeline(x.m.pipe(.exl3_rot_qkvg_rope_l2_batch));
            e.setBuffer(sqkv.buf, sqkv.off_q, 0);
            e.setBuffer(sqkv.buf, sqkv.off_k, 1);
            e.setBuffer(sqkv.buf, sqkv.off_v, 2);
            e.setBuffer(sqkv.buf, sqkv.off_g, 3);
            e.setBuffer(q.svh.buffer, q.svh.offset, 4);
            e.setBuffer(k.svh.buffer, k.svh.offset, 5);
            e.setBuffer(v.svh.buffer, v.svh.offset, 6);
            e.setBuffer(g.svh.buffer, g.svh.offset, 7);
            e.setBuffer(a.sg, 0, 8);
            e.setBuffer(s.rope_cs, cs_off, 9);
            e.setBuffer(a.qs, 0, 10);
            e.setValue(qkba, 11);
            e.setBytes(desc_bytes, 12);
            e.setBuffer(s.qn, 0, 13);
            e.dispatchGroups(mtl.Size.of(c.heads + 2 * c.kv_heads + qd / 128, max_seg_rows, segments.len), mtl.Size.of(32, 1, 1));
        } else {
            e.setPipeline(x.m.pipe(.exl3_rot_qk_rope_l2_batch));
            e.setBuffer(sqkv.buf, sqkv.off_q, 0);
            e.setBuffer(sqkv.buf, sqkv.off_k, 1);
            e.setBuffer(sqkv.buf, sqkv.off_v, 2);
            e.setBuffer(q.svh.buffer, q.svh.offset, 3);
            e.setBuffer(k.svh.buffer, k.svh.offset, 4);
            e.setBuffer(v.svh.buffer, v.svh.offset, 5);
            e.setBuffer(s.rope_cs, cs_off, 6);
            e.setBuffer(a.qs, 0, 7);
            e.setValue(qkba, 8);
            e.setBytes(desc_bytes, 9);
            e.setBuffer(s.qn, 0, 10);
            e.dispatchGroups(mtl.Size.of(c.heads + 2 * c.kv_heads, max_seg_rows, segments.len), mtl.Size.of(32, 1, 1));
        }
        x.barrier();
    } else {
        var rbase: usize = 0;
        for (segments) |seg| {
            const ring = seg.cache.ring(cache_idx);
            const keys = bo(seg.cache.kv, seg.cache.keys(cache_idx));
            const values = bo(seg.cache.kv, seg.cache.values(cache_idx));
            const qn = bo(s.qn, rbase * qd * 2);
            e.setPipeline(x.m.pipe(.qk_rope_l2));
            e.setBuffer(s.q, rbase * qd * 2, 0);
            e.setBuffer(s.k, rbase * kvd * 2, 1);
            e.setBuffer(s.v, rbase * kvd * 2, 2);
            e.setBuffer(inv_buf, 0, 3);
            e.setBuffer(a.qs, 0, 4);
            e.setValue(QkArgs{
                .rows = @intCast(seg.rows),
                .heads = @intCast(c.heads),
                .kv_heads = @intCast(c.kv_heads),
                .head_dim = @intCast(dh),
                .pos = @intCast(seg.p0),
                .ring = @intCast(ring),
                .q_stride = @intCast(qd),
                .kv_stride = @intCast(kvd),
                .eps = eps,
            }, 5);
            e.setBuffer(qn.buf, qn.off, 6);
            e.setBuffer(keys.buf, keys.off, 7);
            e.setBuffer(values.buf, values.off, 8);
            e.dispatchGroups(mtl.Size.of(c.heads + c.kv_heads, seg.rows, 1), mtl.Size.of(32, 1, 1));
            rbase += seg.rows;
        }
        x.barrier();
    }

    const vba: VecBatchArgs = .{
        .heads = @intCast(c.heads),
        .groups = @intCast(c.kv_heads),
        .window = if (full) 0 else @intCast(c.window),
        .max_blocks = @intCast(max_blocks),
        .n_segs = @intCast(segments.len),
        .row_stride = @intCast(total_rows),
        .scale = c.factors().attn,
        .eps = eps,
    };
    if (is_nax and max_blocks == 1 and total_rows >= 80 and batch_fuse_gate and a.o == .exl3 and c.heads <= 32) {
        const sqkv = exl3_qkv_sums.?;
        const o = a.o.exl3;
        e.setPipeline(x.m.pipe(.decode_vec_batch_gate_l2_rot));
        e.setBuffer(s.qn, 0, 0);
        e.setValue(vba, 1);
        e.setBytes(desc_bytes, 2);
        e.setBuffer(sqkv.buf, sqkv.off_g, 3);
        e.setBuffer(o.suh.buffer, o.suh.offset, 4);
        e.setBuffer(sqkv.buf, 0, 5);
        e.dispatchGroups(mtl.Size.of(max_seg_rows, segments.len, 1), mtl.Size.of(32, c.heads, 1));
        x.barrier();
        return .rot_done;
    }
    const pack: u32 = if (is_nax)
        (if (!batch_fuse_gate and max_seg_rows > 1 and dh == 256) @as(u32, 2) else @as(u32, 1))
    else blk_pk: {
        if (dh != 256 or max_seg_rows < 2 or max_blocks < 2) break :blk_pk 1;
        const min_tgs: usize = if (high_core) 128 else 32;
        if (max_seg_rows >= 4 and max_blocks >= 4 and c.kv_heads * ((total_rows + 3) / 4) * max_blocks >= min_tgs) break :blk_pk 4;
        if (c.kv_heads * ((total_rows + 1) / 2) * max_blocks >= min_tgs) break :blk_pk 2;
        break :blk_pk 1;
    };
    const gate_in_dec = batch_fuse_gate and (is_nax or any_single_blk);
    if (gate_in_dec) {
        const sqkv = exl3_qkv_sums.?;
        e.setPipeline(switch (pack) {
            4 => x.m.pipe(.decode_vec_gqa_batch_r4_gate),
            2 => x.m.pipe(.decode_vec_gqa_batch_r2_gate),
            else => x.m.pipe(.decode_vec_gqa_batch_gate),
        });
        e.setBuffer(s.qn, 0, 0);
        e.setValue(vba, 1);
        e.setBytes(desc_bytes, 2);
        e.setBuffer(s.pm, 0, 3);
        e.setBuffer(s.pl, 0, 4);
        e.setBuffer(s.po, 0, 5);
        e.setBuffer(s.att, 0, 6);
        e.setBuffer(sqkv.buf, sqkv.off_g, 7);
        e.setBuffer(sqkv.buf, sqkv.off_q, 8);
    } else {
        e.setPipeline(switch (pack) {
            4 => x.m.pipe(.decode_vec_gqa_batch_r4),
            2 => x.m.pipe(.decode_vec_gqa_batch_r2),
            else => x.m.pipe(.decode_vec_batch),
        });
        e.setBuffer(s.qn, 0, 0);
        e.setValue(vba, 1);
        e.setBytes(desc_bytes, 2);
        e.setBuffer(s.pm, 0, 3);
        e.setBuffer(s.pl, 0, 4);
        e.setBuffer(s.po, 0, 5);
        e.setBuffer(s.att, 0, 6);
    }
    e.dispatchGroups(
        mtl.Size.of(c.kv_heads, (max_seg_rows + pack - 1) / pack, segments.len * max_blocks),
        mtl.Size.of(32, c.heads / c.kv_heads, 1),
    );
    x.barrier();

    if (max_blocks > 1) {
        if (is_nax and batch_fuse_gate and a.o == .exl3 and c.heads <= 32) {
            const sqkv = exl3_qkv_sums.?;
            const o = a.o.exl3;
            e.setPipeline(x.m.pipe(.exl3_merge_batch_gate_l2_rot));
            e.setBuffer(s.pm, 0, 0);
            e.setBuffer(s.pl, 0, 1);
            e.setBuffer(s.po, 0, 2);
            e.setValue(vba, 3);
            e.setBytes(desc_bytes, 4);
            e.setBuffer(s.att, 0, 5);
            e.setBuffer(sqkv.buf, sqkv.off_g, 6);
            e.setBuffer(sqkv.buf, sqkv.off_q, 7);
            e.setBuffer(o.suh.buffer, o.suh.offset, 8);
            e.setBuffer(sqkv.buf, 0, 9);
            e.dispatchGroups(mtl.Size.of(max_seg_rows, segments.len, 1), mtl.Size.of(32, c.heads, 1));
            x.barrier();
            return .rot_done;
        }
        if (batch_fuse_gate) {
            const sqkv = exl3_qkv_sums.?;
            e.setPipeline(x.m.pipe(.merge_vec_batch_gate));
            e.setBuffer(s.pm, 0, 0);
            e.setBuffer(s.pl, 0, 1);
            e.setBuffer(s.po, 0, 2);
            e.setValue(vba, 3);
            e.setBytes(desc_bytes, 4);
            e.setBuffer(s.att, 0, 5);
            e.setBuffer(sqkv.buf, sqkv.off_g, 6);
            e.setBuffer(sqkv.buf, sqkv.off_q, 7);
        } else {
            e.setPipeline(x.m.pipe(.merge_vec_batch));
            e.setBuffer(s.pm, 0, 0);
            e.setBuffer(s.pl, 0, 1);
            e.setBuffer(s.po, 0, 2);
            e.setValue(vba, 3);
            e.setBytes(desc_bytes, 4);
            e.setBuffer(s.att, 0, 5);
        }
        e.dispatchGroups(mtl.Size.of(c.heads, max_seg_rows, segments.len), mtl.Size.of(32, 1, 1));
        x.barrier();
    }
    return if (batch_fuse_gate) .gated_done else .raw;
}
