//! Prompt attention, Split-KV, and per-segment decode attention encoders for Dory Metal.
const std = @import("std");
const mtl = @import("metal");
const model = @import("metal_model.zig");
const wts = @import("metal_weights.zig");
const st = @import("metal_state.zig");
const rt = @import("metal_run_types.zig");
const attn_batch = @import("metal_run_attn_batch.zig");

const B = rt.B;
const bo = rt.bo;
const eps = rt.eps;
const Enc = rt.Enc;
const Segment = rt.Segment;
const AttnOut = rt.AttnOut;
const SkvPlan = rt.SkvPlan;
const FusedPaMerge = rt.FusedPaMerge;
const Exl3QkvSums = rt.Exl3QkvSums;
const QkArgs = rt.QkArgs;
const VecArgs = rt.VecArgs;
const PaMergeGateArgs = rt.PaMergeGateArgs;
const PromptSplitArgs = rt.PromptSplitArgs;
const skvPlan = rt.skvPlan;

pub fn encodePromptAttn(
    x: Enc,
    qn: B,
    keys: B,
    values: B,
    att: B,
    rows: usize,
    p0: usize,
    full: bool,
    live_exl3_end: usize,
    skv_plan_opt: ?SkvPlan,
    fused_merge: ?FusedPaMerge,
) void {
    const e = x.e;
    const c = x.m.config;
    const s = x.s;
    const dh = c.head_dim;
    if (x.m.prompt_attn_m3) {
        const high_core = if (x.m.exl3_m3) |em| em.high_core else model.isHighCoreDevice(x.m.device);
        const use_gqa4 = (!high_core or (p0 + rows >= 16384)) and full and (p0 + rows > 1536) and x.m.prompt_attn_gqa4 != null;
        const gx: usize = if (use_gqa4) c.kv_heads else c.heads;
        const gy: usize = if (use_gqa4) (rows + 7) / 8 else (rows + 15) / 16;
        const pa_thr: usize = if (use_gqa4) 512 else 256;
        const base_tgs = gy * gx;
        const target_tgs: usize = if (high_core) 256 else 128;
        if (x.m.prompt_attn_split) |pa_sp_arr| if (pa_sp_arr[@intFromBool(full)]) |pa_sp| if (x.m.prompt_attn_merge) |pa_mg| if (s.exl3) |ex_buf| {
            const lo: usize = if (full) 0 else p0 -| (c.window - 1);
            const last_pos: usize = p0 + rows - 1;
            const raw_first = lo / 1024;
            const raw_splits = last_pos / 1024 - raw_first + 1;
            if (raw_splits >= 2 and (base_tgs < target_tgs or raw_splits >= 4)) {
                const tail_off = std.mem.alignForward(usize, live_exl3_end, 256);
                const avail = if (ex_buf.length() > tail_off) ex_buf.length() - tail_off else 0;
                const per_split = c.heads * rows * (2 + dh) * 4 + 512;
                const max_fit = avail / @max(per_split, 1);
                const cap_fit = @min(max_fit, @as(usize, 32));
                if (cap_fit >= 2) {
                    const stride: usize = if (raw_splits <= cap_fit) 1 else (raw_splits + cap_fit - 1) / cap_fit;
                    const kv_chunk: usize = 1024 * stride;
                    const first_split = lo / kv_chunk;
                    const n_splits = last_pos / kv_chunk - first_split + 1;
                    if (n_splits >= 2) {
                        const pm_sz = std.mem.alignForward(usize, c.heads * rows * n_splits * 4, 256);
                        const pm_off = tail_off;
                        const pl_off = pm_off + pm_sz;
                        const po_off = pl_off + pm_sz;
                        const po_sz = c.heads * rows * n_splits * dh * 4;
                        if (po_off + po_sz <= ex_buf.length()) {
                            const sa: PromptSplitArgs = .{
                                .r = @intCast(rows),
                                .p0 = @intCast(p0),
                                .first_split = @intCast(first_split),
                                .n_splits = @intCast(n_splits),
                                .kv_chunk = @intCast(kv_chunk),
                            };
                            e.setPipeline(if (use_gqa4) x.m.prompt_attn_gqa4_split.? else pa_sp);
                            e.setBuffer(qn.buf, qn.off, 0);
                            e.setBuffer(keys.buf, keys.off, 1);
                            e.setBuffer(values.buf, values.off, 2);
                            e.setBuffer(ex_buf, pm_off, 3);
                            e.setBuffer(ex_buf, pl_off, 4);
                            e.setBuffer(ex_buf, po_off, 5);
                            e.setValue(sa, 6);
                            e.dispatchGroups(mtl.Size.of(gx, gy, n_splits), mtl.Size.of(pa_thr, 1, 1));
                            x.barrier();
                            e.setPipeline(pa_mg);
                            e.setBuffer(ex_buf, pm_off, 0);
                            e.setBuffer(ex_buf, pl_off, 1);
                            e.setBuffer(ex_buf, po_off, 2);
                            e.setValue(sa, 3);
                            e.setBuffer(att.buf, att.off, 4);
                            e.dispatchGroups(mtl.Size.of(c.heads, rows, 1), mtl.Size.of(32, 1, 1));
                            x.barrier();
                            return;
                        }
                    }
                }
            }
        };
        e.setPipeline(if (use_gqa4) x.m.prompt_attn_gqa4.? else x.m.prompt_attn.?[@intFromBool(full)]);
        e.setBuffer(qn.buf, qn.off, 0);
        e.setBuffer(keys.buf, keys.off, 1);
        e.setBuffer(values.buf, values.off, 2);
        e.setBuffer(att.buf, att.off, 3);
        e.setValue([2]i32{ @intCast(rows), @intCast(p0) }, 4);
        e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(pa_thr, 1, 1));
        x.barrier();
        return;
    }
    const g_ratio = c.heads / c.kv_heads;
    const use_gqa_pa = x.m.device.tensorUnits() and g_ratio > 0 and g_ratio <= 32 and (32 % g_ratio == 0);
    if (skv_plan_opt) |plan| {
        if (use_gqa_pa) if (x.m.prompt_attn_split) |pa_sp_arr| if (pa_sp_arr[@intFromBool(full)]) |p_split| if (x.m.prompt_attn_merge) |p_merge| {
            const kv_blocks = plan.kv_blocks;
            const n_splits = plan.n_splits;
            const tok_tile = 2 * (32 / g_ratio);
            e.setPipeline(p_split);
            e.setBuffer(qn.buf, qn.off, 0);
            e.setBuffer(keys.buf, keys.off, 1);
            e.setBuffer(values.buf, values.off, 2);
            e.setBuffer(s.pm, 0, 3);
            e.setBuffer(s.pl, 0, 4);
            e.setBuffer(s.po, 0, 5);
            e.setValue([4]i32{ @intCast(rows), @intCast(p0), @intCast(n_splits), @intCast(kv_blocks) }, 6);
            e.dispatchGroups(mtl.Size.of((rows + tok_tile - 1) / tok_tile, c.kv_heads, n_splits), mtl.Size.of(2 * (dh / 64) * 32, 1, 1));
            x.barrier();
            if (fused_merge) |fm| if (x.m.prompt_attn_merge_gate_rot) |p_mgr| {
                e.setPipeline(p_mgr);
                e.setBuffer(s.pm, 0, 0);
                e.setBuffer(s.pl, 0, 1);
                e.setBuffer(s.po, 0, 2);
                e.setBuffer(fm.sig_buf, fm.sig_off, 3);
                e.setBuffer(fm.o_suh.buffer, fm.o_suh.offset, 4);
                e.setValue(PaMergeGateArgs{ .rows = @intCast(rows), .n_splits = @intCast(n_splits), .eps = eps }, 5);
                e.setBuffer(fm.rot_buf, fm.rot_off, 6);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, c.heads, 1));
                x.barrier();
                return;
            };
            e.setPipeline(p_merge);
            e.setBuffer(s.pm, 0, 0);
            e.setBuffer(s.pl, 0, 1);
            e.setBuffer(s.po, 0, 2);
            e.setBuffer(att.buf, att.off, 3);
            e.setValue([2]i32{ @intCast(rows), @intCast(n_splits) }, 4);
            e.dispatchGroups(mtl.Size.of(c.heads, rows, 1), mtl.Size.of(32, 1, 1));
            x.barrier();
            return;
        };
    }
    e.setPipeline(x.m.prompt_attn.?[@intFromBool(full)]);
    e.setBuffer(qn.buf, qn.off, 0);
    e.setBuffer(keys.buf, keys.off, 1);
    e.setBuffer(values.buf, values.off, 2);
    e.setBuffer(att.buf, att.off, 3);
    e.setValue([2]i32{ @intCast(rows), @intCast(p0) }, 4);
    if (use_gqa_pa) {
        const tok_tile = 2 * (32 / g_ratio);
        e.dispatchGroups(mtl.Size.of((rows + tok_tile - 1) / tok_tile, c.kv_heads, 1), mtl.Size.of(2 * (dh / 64) * 32, 1, 1));
    } else {
        e.dispatchGroups(mtl.Size.of((rows + 31) / 32, c.heads, 1), mtl.Size.of(dh / 64 * 32, 1, 1));
    }
    x.barrier();
}

pub fn attendSegments(
    x: Enc,
    segments: []const Segment,
    cache_idx: usize,
    full: bool,
    inv_buf: mtl.Buffer,
    a: wts.Attn,
    exl3_qkv_sums: ?Exl3QkvSums,
) !AttnOut {
    if (try attn_batch.attendBatched(x, segments, cache_idx, full, inv_buf, a, exl3_qkv_sums)) |out| {
        return out;
    }
    const c = x.m.config;
    const s = x.s;
    const e = x.e;
    const qd = c.qDim();
    const kvd = c.kvDim();
    const dh = c.head_dim;
    const is_nax = x.m.device.tensorUnits();
    const high_core = if (x.m.exl3_m3) |em| em.high_core else model.isHighCoreDevice(x.m.device);
    const g_ratio_l = c.heads / c.kv_heads;
    const use_gqa_pa_l = !x.m.prompt_attn_m3 and is_nax and g_ratio_l > 0 and g_ratio_l <= 32 and (32 % g_ratio_l == 0);
    const loop_fuse_gate = blk_fg: {
        if (exl3_qkv_sums == null or dh != 256 or (qd % 128 != 0) or c.heads > 32) break :blk_fg false;
        if (is_nax) {
            if (exl3_qkv_sums.?.sk != 1) break :blk_fg false;
            for (segments) |seg| {
                if (!x.force_decode_attn and use_gqa_pa_l and
                    x.m.prompt_attn_split != null and x.m.prompt_attn_merge_gate_rot != null and
                    a.o == .exl3 and skvPlan(full, c.window, seg.p0, seg.rows, s.part_slots) != null) continue;
                const use_pa = !x.force_decode_attn and x.m.prompt_attn != null and
                    ((x.m.prompt_attn_m3 and seg.rows > st.window_rows and seg.p0 + seg.rows > 256) or
                        (!x.m.prompt_attn_m3 and (seg.rows > 256 or (seg.p0 >= 256 and seg.rows >= 32))));
                if (use_pa) break :blk_fg false;
            }
            break :blk_fg true;
        }
        var total_seg_rows: usize = 0;
        for (segments) |seg| {
            total_seg_rows += seg.rows;
            const use_pa = !x.force_decode_attn and x.m.prompt_attn != null and
                seg.rows > st.window_rows and seg.p0 + seg.rows > 256;
            if (use_pa) break :blk_fg false;
        }
        const max_fuse_rows: usize = if (high_core) 16 else 4;
        break :blk_fg total_seg_rows <= max_fuse_rows;
    };
    const fuse_merge_rot = blk_fmr: {
        if (!is_nax or !loop_fuse_gate or a.o != .exl3 or c.heads > 32) break :blk_fmr false;
        var any_multi = false;
        for (segments) |seg| {
            if (!x.force_decode_attn and use_gqa_pa_l and x.m.prompt_attn_split != null and
                x.m.prompt_attn_merge_gate_rot != null and skvPlan(full, c.window, seg.p0, seg.rows, s.part_slots) != null)
            {
                any_multi = true;
                break;
            }
            const chunk: usize = if (full) st.fullChunk(seg.cache.capacity) else st.sliding_chunk;
            const first = (if (full) 0 else (seg.p0 + 1) -| c.window) / chunk;
            const blocks = (seg.p0 + seg.rows - 1) / chunk - first + 1;
            if (blocks > 1) any_multi = true;
        }
        break :blk_fmr any_multi;
    };
    var base: usize = 0;
    for (segments) |seg| {
        const ring = seg.cache.ring(cache_idx);
        const keys = bo(seg.cache.kv, seg.cache.keys(cache_idx));
        const values = bo(seg.cache.kv, seg.cache.values(cache_idx));
        const qn = bo(s.qn, base * qd * 2);
        const att = bo(s.att, base * qd * 2);

        if (exl3_qkv_sums) |sqkv| {
            const q = a.q.exl3;
            const k = a.k.exl3;
            const v = a.v.exl3;
            const cs_off: usize = if (full) s.rows * dh * 4 else 0;
            const qka: QkArgs = .{
                .rows = @intCast(seg.rows),
                .heads = @intCast(c.heads),
                .kv_heads = @intCast(c.kv_heads),
                .head_dim = @intCast(dh),
                .pos = @intCast(seg.p0),
                .ring = @intCast(ring),
                .q_stride = @intCast(qd),
                .kv_stride = @intCast(kvd),
                .eps = eps,
                .row_off = @intCast(base),
                .split_k = sqkv.sk,
                .plane_rows = @intCast(sqkv.plane_rows),
            };
            if (loop_fuse_gate) {
                const g = a.g.exl3;
                e.setPipeline(x.m.pipe(.exl3_rot_qkvg_rope_l2));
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
                e.setValue(qka, 11);
                e.setBuffer(qn.buf, qn.off, 12);
                e.setBuffer(keys.buf, keys.off, 13);
                e.setBuffer(values.buf, values.off, 14);
                e.dispatchGroups(mtl.Size.of(c.heads + 2 * c.kv_heads + qd / 128, seg.rows, 1), mtl.Size.of(32, 1, 1));
            } else {
                e.setPipeline(x.m.pipe(.exl3_rot_qk_rope_l2));
                e.setBuffer(sqkv.buf, sqkv.off_q, 0);
                e.setBuffer(sqkv.buf, sqkv.off_k, 1);
                e.setBuffer(sqkv.buf, sqkv.off_v, 2);
                e.setBuffer(q.svh.buffer, q.svh.offset, 3);
                e.setBuffer(k.svh.buffer, k.svh.offset, 4);
                e.setBuffer(v.svh.buffer, v.svh.offset, 5);
                e.setBuffer(s.rope_cs, cs_off, 6);
                e.setBuffer(a.qs, 0, 7);
                e.setValue(qka, 8);
                e.setBuffer(qn.buf, qn.off, 9);
                e.setBuffer(keys.buf, keys.off, 10);
                e.setBuffer(values.buf, values.off, 11);
                e.dispatchGroups(mtl.Size.of(c.heads + 2 * c.kv_heads, seg.rows, 1), mtl.Size.of(32, 1, 1));
            }
        } else {
            e.setPipeline(x.m.pipe(.qk_rope_l2));
            e.setBuffer(s.q, base * qd * 2, 0);
            e.setBuffer(s.k, base * kvd * 2, 1);
            e.setBuffer(s.v, base * kvd * 2, 2);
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
        }
        x.barrier();

        const skv_plan = if (!x.force_decode_attn and use_gqa_pa_l and
            x.m.prompt_attn_split != null and x.m.prompt_attn_merge != null)
            skvPlan(full, c.window, seg.p0, seg.rows, s.part_slots)
        else
            null;
        const use_prompt_attn = !x.force_decode_attn and x.m.prompt_attn != null and
            ((x.m.prompt_attn_m3 and seg.rows > st.window_rows and seg.p0 + seg.rows > 256) or
                (!x.m.prompt_attn_m3 and (seg.rows > 256 or (seg.p0 >= 256 and seg.rows >= 32) or skv_plan != null)));
        if (use_prompt_attn) {
            const live_end: usize = if (exl3_qkv_sums) |sq| sq.live_end else 0;
            const fused_pa: ?FusedPaMerge = if (fuse_merge_rot and x.m.prompt_attn_merge_gate_rot != null) blk_fpa: {
                const sqkv = exl3_qkv_sums.?;
                break :blk_fpa .{
                    .sig_buf = sqkv.buf,
                    .sig_off = sqkv.off_g + base * qd * 4,
                    .o_suh = a.o.exl3.suh,
                    .rot_buf = sqkv.buf,
                    .rot_off = base * qd * 2,
                };
            } else null;
            encodePromptAttn(x, qn, keys, values, att, seg.rows, seg.p0, full, live_end, skv_plan, fused_pa);
        } else {
            const chunk: usize = if (full) st.fullChunk(seg.cache.capacity) else st.sliding_chunk;
            const first_all = (if (full) 0 else (seg.p0 + 1) -| c.window) / chunk;
            const blocks_all = (seg.p0 + seg.rows - 1) / chunk - first_all + 1;
            const step_rows: usize = if (blocks_all == 1) seg.rows else @max(@as(usize, 1), @min(s.part_rows, s.part_slots / @max(blocks_all, @as(usize, 1))));
            var r: usize = 0;
            while (r < seg.rows) : (r += step_rows) {
                const nr = @min(step_rows, seg.rows - r);
                const start = seg.p0 + r;
                const first = (if (full) 0 else (start + 1) -| c.window) / chunk;
                const blocks = (start + nr - 1) / chunk - first + 1;
                if (blocks > st.max_blocks or (blocks > 1 and nr * blocks > s.part_slots)) return error.DoryTooManyBlocks;
                const va = VecArgs{
                    .rows = @intCast(nr),
                    .pos = @intCast(start),
                    .heads = @intCast(c.heads),
                    .groups = @intCast(c.kv_heads),
                    .ring = @intCast(ring),
                    .window = if (full) 0 else @intCast(c.window),
                    .blocks = @intCast(blocks),
                    .chunk = @intCast(chunk),
                    .first = @intCast(first),
                    .scale = c.factors().attn,
                    .eps = eps,
                };
                if (is_nax) {
                    if (loop_fuse_gate) {
                        const sqkv = exl3_qkv_sums.?;
                        e.setPipeline(x.m.pipe(.decode_vec_gqa_gate));
                        e.setBuffer(qn.buf, qn.off + r * qd * 2, 0);
                        e.setBuffer(keys.buf, keys.off, 1);
                        e.setBuffer(values.buf, values.off, 2);
                        e.setValue(va, 3);
                        e.setBuffer(s.pm, 0, 4);
                        e.setBuffer(s.pl, 0, 5);
                        e.setBuffer(s.po, 0, 6);
                        e.setBuffer(att.buf, att.off + r * qd * 2, 7);
                        e.setBuffer(sqkv.buf, sqkv.off_g + (base + r) * qd * 4, 8);
                        e.setBuffer(sqkv.buf, sqkv.off_q + (base + r) * c.heads * 4, 9);
                        e.dispatchGroups(mtl.Size.of(c.kv_heads, nr, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
                    } else {
                        const use_gqa_r2 = nr > 1 and c.head_dim == 256;
                        const use_gqa = !use_gqa_r2 and (nr == 1 or c.head_dim == 256);
                        if (use_gqa_r2) {
                            e.setPipeline(x.m.pipe(.decode_vec_gqa_r2));
                        } else if (use_gqa) {
                            e.setPipeline(x.m.pipe(.decode_vec_gqa));
                        } else {
                            e.setPipeline(x.m.pipe(.decode_vec));
                        }
                        e.setBuffer(qn.buf, qn.off + r * qd * 2, 0);
                        e.setBuffer(keys.buf, keys.off, 1);
                        e.setBuffer(values.buf, values.off, 2);
                        e.setValue(va, 3);
                        e.setBuffer(s.pm, 0, 4);
                        e.setBuffer(s.pl, 0, 5);
                        e.setBuffer(s.po, 0, 6);
                        e.setBuffer(att.buf, att.off + r * qd * 2, 7);
                        if (use_gqa_r2) {
                            e.dispatchGroups(mtl.Size.of(c.kv_heads, (nr + 1) / 2, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
                        } else if (use_gqa) {
                            e.dispatchGroups(mtl.Size.of(c.kv_heads, nr, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
                        } else {
                            e.dispatchGroups(mtl.Size.of(c.heads, nr, blocks), mtl.Size.of(32, 1, 1));
                        }
                    }
                } else {
                    const use_gqa = nr == 1 or c.head_dim == 256;
                    const pack = if (use_gqa) attn_batch.decodeVecRowPack(high_core, c.head_dim, c.kv_heads, nr, blocks) else 1;
                    const gate_in_dec = loop_fuse_gate and blocks == 1;
                    if (use_gqa) {
                        e.setPipeline(if (gate_in_dec) switch (pack) {
                            4 => x.m.pipe(.decode_vec_gqa_r4_gate),
                            2 => x.m.pipe(.decode_vec_gqa_r2_gate),
                            else => x.m.pipe(.decode_vec_gqa_gate),
                        } else switch (pack) {
                            4 => x.m.pipe(.decode_vec_gqa_r4),
                            2 => x.m.pipe(.decode_vec_gqa_r2),
                            else => x.m.pipe(.decode_vec_gqa),
                        });
                    } else {
                        e.setPipeline(x.m.pipe(.decode_vec));
                    }
                    e.setBuffer(qn.buf, qn.off + r * qd * 2, 0);
                    e.setBuffer(keys.buf, keys.off, 1);
                    e.setBuffer(values.buf, values.off, 2);
                    e.setValue(va, 3);
                    e.setBuffer(s.pm, 0, 4);
                    e.setBuffer(s.pl, 0, 5);
                    e.setBuffer(s.po, 0, 6);
                    e.setBuffer(att.buf, att.off + r * qd * 2, 7);
                    if (gate_in_dec) {
                        const sqkv = exl3_qkv_sums.?;
                        e.setBuffer(sqkv.buf, sqkv.off_g + (base + r) * qd * 4, 8);
                        e.setBuffer(sqkv.buf, sqkv.off_q + (base + r) * c.heads * 4, 9);
                    }
                    if (use_gqa) {
                        e.dispatchGroups(mtl.Size.of(c.kv_heads, (nr + pack - 1) / pack, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
                    } else {
                        e.dispatchGroups(mtl.Size.of(c.heads, nr, blocks), mtl.Size.of(32, 1, 1));
                    }
                }
                x.barrier();

                if (fuse_merge_rot) {
                    const sqkv = exl3_qkv_sums.?;
                    const o = a.o.exl3;
                    e.setPipeline(x.m.pipe(.exl3_merge_gate_l2_rot));
                    e.setBuffer(s.pm, 0, 0);
                    e.setBuffer(s.pl, 0, 1);
                    e.setBuffer(s.po, 0, 2);
                    e.setValue(va, 3);
                    e.setBuffer(att.buf, att.off + r * qd * 2, 4);
                    e.setBuffer(sqkv.buf, sqkv.off_g + (base + r) * qd * 4, 5);
                    e.setBuffer(sqkv.buf, sqkv.off_q + (base + r) * c.heads * 4, 6);
                    e.setBuffer(o.suh.buffer, o.suh.offset, 7);
                    e.setBuffer(sqkv.buf, (base + r) * qd * 2, 8);
                    e.dispatchGroups(mtl.Size.of(nr, 1, 1), mtl.Size.of(32, c.heads, 1));
                    x.barrier();
                } else if (blocks > 1) {
                    if (loop_fuse_gate) {
                        const sqkv = exl3_qkv_sums.?;
                        e.setPipeline(x.m.pipe(.merge_vec_gate));
                        e.setBuffer(s.pm, 0, 0);
                        e.setBuffer(s.pl, 0, 1);
                        e.setBuffer(s.po, 0, 2);
                        e.setValue(va, 3);
                        e.setBuffer(att.buf, att.off + r * qd * 2, 4);
                        e.setBuffer(sqkv.buf, sqkv.off_g + (base + r) * qd * 4, 5);
                        e.setBuffer(sqkv.buf, sqkv.off_q + (base + r) * c.heads * 4, 6);
                    } else {
                        e.setPipeline(x.m.pipe(.merge_vec));
                        e.setBuffer(s.pm, 0, 0);
                        e.setBuffer(s.pl, 0, 1);
                        e.setBuffer(s.po, 0, 2);
                        e.setValue(va, 3);
                        e.setBuffer(att.buf, att.off + r * qd * 2, 4);
                    }
                    e.dispatchGroups(mtl.Size.of(c.heads, nr, 1), mtl.Size.of(32, 1, 1));
                    x.barrier();
                }
            }
        }
        base += seg.rows;
    }
    return if (fuse_merge_rot) .rot_done else if (loop_fuse_gate) .gated_done else .raw;
}
