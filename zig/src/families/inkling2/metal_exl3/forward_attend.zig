//! Inkling 2 Mini per-visit attention preparation, relative-bias table and attention dispatch.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const state = @import("state.zig");
const conv = @import("forward_conv.zig");
const model_file = @import("model.zig");
const pfc = @import("prefill_conv_fast.zig");
const df2_tree = @import("../dflash2_tree.zig");
const attention_tree = @import("attention_tree.zig");
const tree_ops = @import("tree_ops.zig");

const Model = model_file.Model;
const Ref = state.Ref;
const Segment = conv.Segment;
const Meta = conv.Meta;

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

fn a(x_: Ref) attention.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}

fn encodeDeqWoIfReady(m: *const Model, e: mtl.ComputeEncoder, w: *const model_file.LayerWeights, layer: usize, rows: usize) bool {
    const sc = m.weights.attn_scales[layer][5] orelse return false;
    const fp = &(m.fp8 orelse return false);
    if (!fp.use_nax) return false;
    const pf = &(fp.prefill orelse return false);
    return pf.encodeDeqChecked(e, w.attn.wo, sc, rows);
}

/// One stream's rows of a visit's attention.
const Attend = struct {
    cache: *state.Cache,
    base: usize,
    rows: usize,
    rr: ap.Rows,
    layer: ap.Layer,
    meta: attention.RowMeta,
    kv: attention.Cache,
};

const SlotBatch = struct { base: usize, rr: ap.Rows, meta: attention.RowMeta, len: usize };

fn slotBatch(batch: []const Attend, s: *state.Scratch, out_slots: *[ap.max_slots]attention.Slot) SlotBatch {
    var batch_rows: usize = 0;
    var last_pos: u32 = 0;
    for (batch, 0..) |it, k| {
        batch_rows += it.rows;
        last_pos = @max(last_pos, it.rr.last_pos);
        out_slots[k] = .{ .kv = it.kv, .ring = it.layer.ring, .chunk = it.layer.chunk, .last_pos = it.rr.last_pos, .rows = @intCast(it.rows) };
    }
    const b = batch[0].base;
    return .{
        .base = b,
        .rr = .{ .rows = @intCast(batch_rows), .heads = 24, .kv_heads = 8, .last_pos = last_pos, .streams = @intCast(batch.len) },
        .meta = .{ .pos = a(at(s.pos, s.posOff() + b * 4)), .seg_of = a(at(s.seg_of, s.segOfOff() + b * 4)), .segs = a(at(s.segs, s.segsOff())) },
        .len = batch.len,
    };
}

/// Every stream's attention a step at a time: multi-stream decode batches up to 8 slots per launch.
pub fn attendSegments(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment, meta: ?Ref) !bool {
    const w = &m.weights.layers[v.layer];
    const prep = ap.Prep{ .qk_clip = m.config.text.qk_clip, .rel_clip = m.config.text.rel_clip, .floor = @floatFromInt(m.config.text.log_floor), .alpha = m.config.text.log_alpha, .eps = m.config.text.eps };
    var items: [state.max_segments]Attend = undefined;
    var base: usize = 0;
    var max_last_pos: u32 = 0;
    for (segments, items[0..segments.len], 0..) |seg, *it, si| {
        const cache = seg.cache;
        const slot = conv.segSlot(v, seg);
        const layer0 = cache.attentionLayer(&m.weight_plan, slot, seg.rows);
        const last_pos: u32 = if (seg.tree) |tr| @intCast(conv.segPos(seg) + tr.max_depth) else @intCast(conv.segPos(seg) + seg.rows - 1);
        max_last_pos = @max(max_last_pos, last_pos);
        it.* = .{
            .cache = cache,
            .base = base,
            .rows = seg.rows,
            .rr = .{ .rows = @intCast(seg.rows), .heads = 24, .kv_heads = 8, .last_pos = last_pos, .streams = 1 },
            .layer = .{ .window = layer0.window, .ring = @intCast(cache.ring(slot)), .chunk = layer0.chunk, .tau = layer0.tau },
            .meta = if (meta) |mref| .{
                .pos = a(.{ .buf = mref.buf, .off = mref.off + @offsetOf(Meta, "pos") }),
                .seg_of = a(.{ .buf = mref.buf, .off = mref.off + @offsetOf(Meta, "seg_of") }),
                .segs = a(.{ .buf = mref.buf, .off = mref.off + @offsetOf(Meta, "seg") }),
            } else .{ .pos = a(at(s.pos, s.posOff() + base * 4)), .seg_of = a(at(s.seg_of, s.segOfOff() + base * 4)), .segs = a(at(s.segs, s.segsOff() + si * @sizeOf(ap.Seg))) },
            .kv = .{ .k = a(cache.keys(slot)), .v = a(cache.values(slot)) },
        };
        base += seg.rows;
    }
    const total = base;
    const all = items[0..segments.len];
    const all_rr = ap.Rows{ .rows = @intCast(total), .heads = 24, .kv_heads = 8, .last_pos = max_last_pos, .streams = @intCast(all.len) };
    const is_static_kv = w.attn.k_conv == .static and w.attn.v_conv == .static;
    const single_wide = all.len == 1 and base > state.window_rows and all[0].cache.pending == null;
    const stride = s.attn_stride;
    const slots_cap = @as(usize, s.rows) * 24 * stride * ap.subs;
    const use_otf_rel = all.len == 1 and !conv.hasTree(segments) and m.attention.prompt_nax != null and total > state.batch_rows;
    if (m.fuse_rel_prep and !use_otf_rel) {
        if (s.rel_tab_bytes < total * 24 * ap.extent * 2) return error.Inkling2ScratchRows;
        attention.relTableFromRaw(
            &m.attention,
            e,
            all_rr,
            all[0].layer.tau,
            prep,
            all[0].meta.pos,
            a(at(s.rel_raw, 0)),
            a(r(w.attn.rel_scale)),
            a(r(w.attn.rel_projection)),
            a(at(s.rel_tab, 0)),
        );
    }
    if (conv.hasTree(segments)) {
        var targets: [state.max_segments]ap.KvTarget = undefined;
        var kv_bufs: [state.max_segments][2]mtl.Buffer = undefined;
        for (all, targets[0..all.len], kv_bufs[0..all.len]) |it, *tgt, *kb| {
            tgt.* = .{ .kc = it.kv.k.buf.gpuAddress() + it.kv.k.off, .vc = it.kv.v.buf.gpuAddress() + it.kv.v.off, .row0 = @intCast(it.base), .ring = it.layer.ring };
            kb.* = .{ it.kv.k.buf, it.kv.v.buf };
        }
        const t_segs = a(at(s.tree_segs, 0));
        const t_pos = attention_tree.Ref{ .buf = all[0].meta.pos.buf, .off = all[0].meta.pos.off };
        const segs_ref = conv.convSegsRef(s, meta, v.cache_slot, 0);
        if (is_static_kv and m.fuse_kv_conv_prep and !conv.ordered(segments)) {
            attention_tree.staticKvConvPrepTree(&m.attention.tree, e, all_rr, all[0].layer.tau, !m.fuse_rel_prep, prep, .{ .buf = segs_ref.buf, .off = segs_ref.off }, .{ .{ .buf = r(w.attn.k_conv.static).buf, .off = r(w.attn.k_conv.static).off }, .{ .buf = r(w.attn.v_conv.static).buf, .off = r(w.attn.v_conv.static).off } }, .{ .buf = s.q_raw, .off = 0 }, .{ .buf = s.rel_raw, .off = 0 }, .{ .{ .buf = r(w.attn.q_scale).buf, .off = r(w.attn.q_scale).off }, .{ .buf = r(w.attn.rel_scale).buf, .off = r(w.attn.rel_scale).off } }, t_pos, .{ .buf = t_segs.buf, .off = t_segs.off }, .{ .buf = s.q_prep, .off = 0 }, .{ .buf = s.rel_prep, .off = 0 }, targets[0..all.len], kv_bufs[0..all.len]);
        } else {
            switch (w.attn.k_conv) {
                .static => |k_w| conv.stageStaticTree(m, e, segs_ref, at(s.tree_segs, 0), r(k_w), r(w.attn.v_conv.static), segments, state.kv_width, 2),
                .dynamic => |k_dyn| {
                    conv.stageSegments(m, e, segs_ref, segments, state.kv_width, 2);
                    const v_dyn = w.attn.v_conv.dynamic;
                    tree_ops.convDynamicTree(&m.tree_ops, e, conv.convDynSegsRef(s, meta, v.cache_slot, 0), r(k_dyn.static_w), r(k_dyn.projection), conv.convDynSegsRef(s, meta, v.cache_slot, 1), r(v_dyn.static_w), r(v_dyn.projection), at(s.tree_segs, 0), @intCast(segments.len), @intCast(total), state.kv_width);
                    e.barrier();
                },
            }
            attention_tree.prepTree(&m.attention.tree, e, all_rr, all[0].layer.tau, m.fuse_rel_prep, prep, t_pos, .{ .buf = t_segs.buf, .off = t_segs.off }, targets[0..all.len], kv_bufs[0..all.len], .{ .{ .buf = s.q_raw, .off = 0 }, .{ .buf = s.k_conv, .off = 0 }, .{ .buf = s.v_conv, .off = 0 }, .{ .buf = s.rel_raw, .off = 0 } }, .{ .{ .buf = r(w.attn.q_scale).buf, .off = r(w.attn.q_scale).off }, .{ .buf = r(w.attn.rel_scale).buf, .off = r(w.attn.rel_scale).off } }, .{ .buf = s.q_prep, .off = 0 }, .{ .buf = s.rel_prep, .off = 0 });
        }
        e.barrier();
        if (!m.fuse_rel_prep) {
            if (s.rel_tab_bytes < total * 24 * ap.extent * 2) return error.Inkling2ScratchRows;
            attention.relTable(&m.attention, e, all_rr, a(at(s.rel_prep, 0)), a(r(w.attn.rel_projection)), a(at(s.rel_tab, 0)));
            e.barrier();
        }
        const tree_direct = if (m.attention.gqa3_v2d) |*v2d| (if (total <= 64)
            try v2d.encodeTree(e, @intCast(total), 24, 8, all[0].layer.window, all[0].layer.chunk, stride, 0, s.tree_segs.slice(df2_tree.TreeSeg, all.len), t_segs, targets[0..all.len], kv_bufs[0..all.len], a(at(s.q_prep, 0)), a(at(s.rel_tab, 0)), a(at(s.part_o, 0)), a(at(s.part_ml, 0)), a(at(s.sink, 0)), a(at(s.gate, 0)), a(at(s.att, 0)))
        else blk: {
            try attention_tree.partialsTreeGqa(&m.attention.tree, e, @intCast(total), 24, 8, all[0].layer.window, all[0].layer.chunk, stride, 0, s.tree_segs.slice(df2_tree.TreeSeg, all.len), .{ .buf = t_segs.buf, .off = t_segs.off }, targets[0..all.len], kv_bufs[0..all.len], .{ .buf = s.q_prep, .off = 0 }, .{ .buf = s.rel_tab, .off = 0 }, .{ .buf = s.part_o, .off = 0 }, .{ .buf = s.part_ml, .off = 0 });
            break :blk false;
        }) else blk: {
            try attention_tree.partialsTreeGqa(&m.attention.tree, e, @intCast(total), 24, 8, all[0].layer.window, all[0].layer.chunk, stride, 0, s.tree_segs.slice(df2_tree.TreeSeg, all.len), .{ .buf = t_segs.buf, .off = t_segs.off }, targets[0..all.len], kv_bufs[0..all.len], .{ .buf = s.q_prep, .off = 0 }, .{ .buf = s.rel_tab, .off = 0 }, .{ .buf = s.part_o, .off = 0 }, .{ .buf = s.part_ml, .off = 0 });
            break :blk false;
        };
        e.barrier();
        if (tree_direct) return false;
        const m_merge = attention.RowMeta{ .pos = all[0].meta.pos, .seg_of = all[0].meta.seg_of, .segs = all[0].meta.segs };
        const merge_layer = if (all[0].layer.window == 0) ap.Layer{ .window = 0, .ring = all[0].layer.ring, .chunk = 0, .tau = true } else all[0].layer;
        try attention.merge(&m.attention, e, all_rr, merge_layer, stride, if (all.len == 1) slots_cap else 0, m_merge, a(at(s.part_o, 0)), a(at(s.part_ml, 0)), a(at(s.sink, 0)), a(at(s.gate, 0)), a(at(s.att, 0)));
        e.barrier();
        return false;
    }
    const use_kv_fuse = ap.canFuseKvConvPrep(m.fuse_kv_conv_prep, is_static_kv, segments.len, total, state.window_rows, conv.ordered(segments));
    var commit_kv_after_prep = false;
    if (m.prefill_conv_fast_on and single_wide and is_static_kv) {
        const it = all[0];
        const b = it.base;
        const p = &m.prefill_conv_fast.?;
        const kc_ref = at(it.kv.k.buf, it.kv.k.off);
        const vc_ref = at(it.kv.v.buf, it.kv.v.off);
        pfc.convDirectStaticKvPrep(p, e, it.cache.history(v.cache_slot, 0), it.cache.history(v.cache_slot, 1), at(s.k_raw, b * state.kv_width * 2), at(s.v_raw, b * state.kv_width * 2), r(w.attn.k_conv.static), r(w.attn.v_conv.static), at(s.q_raw, b * state.query_width * 2), at(s.rel_raw, b * state.rel_width * 2), r(w.attn.q_scale), r(w.attn.rel_scale), .{ .buf = it.meta.pos.buf, .off = it.meta.pos.off }, at(s.q_prep, b * state.query_width * 2), at(s.rel_prep, b * state.rel_width * 2), kc_ref, vc_ref, kc_ref, vc_ref, .{
            .rows = @intCast(it.rows),
            .heads = it.rr.heads,
            .kv_heads = it.rr.kv_heads,
            .ring = it.layer.ring,
            .global = @intFromBool(it.layer.tau),
            .write_rel = @intFromBool(!m.fuse_rel_prep or use_otf_rel),
            .p0 = 0,
            .persist_lo = 0,
            .swa_stride = 0,
            .use_swa = 0,
            .qk_clip = prep.qk_clip,
            .rel_clip = prep.rel_clip,
            .floor_pos = prep.floor,
            .alpha = prep.alpha,
            .eps = prep.eps,
        });
        commit_kv_after_prep = true;
    } else if (use_kv_fuse) {
        var targets: [state.max_segments]ap.KvTarget = undefined;
        for (all, targets[0..all.len]) |it, *tgt| {
            tgt.* = .{
                .kc = it.kv.k.buf.gpuAddress() + it.kv.k.off,
                .vc = it.kv.v.buf.gpuAddress() + it.kv.v.off,
                .row0 = @intCast(it.base),
                .ring = it.layer.ring,
            };
        }
        const segs_ref = conv.convSegsRef(s, meta, v.cache_slot, 0);
        attention.staticKvConvPrep(
            &m.attention,
            e,
            all_rr,
            all[0].layer.tau,
            !m.fuse_rel_prep or use_otf_rel,
            prep,
            a(segs_ref),
            .{ a(r(w.attn.k_conv.static)), a(r(w.attn.v_conv.static)) },
            a(at(s.q_raw, 0)),
            a(at(s.rel_raw, 0)),
            .{ a(r(w.attn.q_scale)), a(r(w.attn.rel_scale)) },
            all[0].meta.pos,
            a(at(s.q_prep, 0)),
            a(at(s.rel_prep, 0)),
            targets[0..all.len],
        );
    } else {
        const scratch_stage = segments.len == 1 and segments[0].cache.pending == null;
        if (segments.len > 1 or base <= state.window_rows) {
            const segs_ref = conv.convSegsRef(s, meta, v.cache_slot, 0);
            switch (w.attn.k_conv) {
                .static => |k_w| conv.stageStaticSegments(m, e, segs_ref, r(k_w), r(w.attn.v_conv.static), segments, state.kv_width, 2),
                .dynamic => |k_dyn| {
                    conv.stageSegments(m, e, segs_ref, segments, state.kv_width, 2);
                    const v_dyn = w.attn.v_conv.dynamic;
                    if (m.decode_cb_batch and base <= 64) {
                        glue.convDynamicSegsKv(&m.glue, e, conv.convDynSegsRef(s, meta, v.cache_slot, 0), r(k_dyn.static_w), r(k_dyn.projection), conv.convDynSegsRef(s, meta, v.cache_slot, 1), r(v_dyn.static_w), r(v_dyn.projection), @intCast(segments.len), @intCast(base), state.kv_width);
                    } else {
                        glue.convDynamicSegs(&m.glue, e, conv.convDynSegsRef(s, meta, v.cache_slot, 0), r(k_dyn.static_w), r(k_dyn.projection), @intCast(segments.len), @intCast(base), state.kv_width);
                        glue.convDynamicSegs(&m.glue, e, conv.convDynSegsRef(s, meta, v.cache_slot, 1), r(v_dyn.static_w), r(v_dyn.projection), @intCast(segments.len), @intCast(base), state.kv_width);
                    }
                    e.barrier();
                },
            }
        } else {
            for (all) |it| conv.stageConvKv(m, e, s, it.cache, v, it.base, it.rows, scratch_stage);
            e.barrier();
            for (all) |it| for ([_]bool{ true, false }) |key| conv.convInputForAttention(m, e, s, it.cache, v, it.base, it.rows, scratch_stage, key);
            if (m.prefill_conv_fast_on and single_wide) conv.commitConvHistKv(m, e, s, all[0].cache, v, all[0].base, all[0].rows);
            e.barrier();
        }
        if (all.len == 1) {
            const it = all[0];
            const b = it.base;
            attention.prep(&m.attention, e, it.rr, it.layer, prep, it.meta, .{ a(at(s.q_raw, b * state.query_width * 2)), a(at(s.k_conv, b * state.kv_width * 2)), a(at(s.v_conv, b * state.kv_width * 2)), a(at(s.rel_raw, b * state.rel_width * 2)) }, .{ a(r(w.attn.q_scale)), a(r(w.attn.rel_scale)) }, a(at(s.q_prep, b * state.query_width * 2)), a(at(s.rel_prep, b * state.rel_width * 2)), it.kv);
        } else if (m.attention.attn_gqa3 and all.len <= ap.max_batched_segments) {
            var caches: [ap.max_batched_segments]attention.BatchedCache = undefined;
            for (all, segments, caches[0..all.len]) |it, seg, *bc| {
                bc.* = .{ .k = it.kv.k, .v = it.kv.v, .row0 = @intCast(it.base), .n = @intCast(it.rows), .p0 = @intCast(conv.segPos(seg)), .ring = it.layer.ring };
            }
            const raw_refs = [4]attention.Ref{ a(at(s.q_raw, 0)), a(at(s.k_conv, 0)), a(at(s.v_conv, 0)), a(at(s.rel_raw, 0)) };
            try attention.prepBatched(&m.attention, e, all_rr, all[0].layer.tau, m.fuse_rel_prep, prep, a(at(s.pos, s.posOff())), caches[0..all.len], raw_refs, .{ a(r(w.attn.q_scale)), a(r(w.attn.rel_scale)) }, a(at(s.q_prep, 0)), a(at(s.rel_prep, 0)));
        } else {
            var bi: usize = 0;
            while (bi < all.len) : (bi += ap.max_slots) {
                var slot_items: [ap.max_slots]attention.Slot = undefined;
                const sb = slotBatch(all[bi..@min(bi + ap.max_slots, all.len)], s, &slot_items);
                const b = sb.base;
                attention.prepSlots(&m.attention, e, sb.rr, all[0].layer.tau, prep, sb.meta, .{ a(at(s.q_raw, b * state.query_width * 2)), a(at(s.k_conv, b * state.kv_width * 2)), a(at(s.v_conv, b * state.kv_width * 2)), a(at(s.rel_raw, b * state.rel_width * 2)) }, .{ a(r(w.attn.q_scale)), a(r(w.attn.rel_scale)) }, a(at(s.q_prep, b * state.query_width * 2)), a(at(s.rel_prep, b * state.rel_width * 2)), slot_items[0..sb.len]);
            }
        }
    }
    e.barrier();
    if (!m.fuse_rel_prep and !use_otf_rel) {
        if (s.rel_tab_bytes < total * 24 * ap.extent * 2) return error.Inkling2ScratchRows;
        attention.relTable(&m.attention, e, all_rr, a(at(s.rel_prep, 0)), a(r(w.attn.rel_projection)), a(at(s.rel_tab, 0)));
        e.barrier();
    }
    if (all.len == 1) {
        const it = all[0];
        const b = it.base;
        const slots = slots_cap;
        if (commit_kv_after_prep) conv.commitConvHistKv(m, e, s, it.cache, v, b, it.rows);
        if (use_otf_rel) {
            const pn = &m.attention.prompt_nax.?;
            const q_ref = a(at(s.q_prep, b * state.query_width * 2));
            const rel_prep_ref = a(at(s.rel_prep, b * state.rel_width * 2));
            const rel_proj_ref = a(r(w.attn.rel_projection));
            const part_o_ref = a(at(s.part_o, b * 24 * @as(usize, stride) * ap.head_dim * 4));
            const part_ml_ref = a(at(s.part_ml, b * 24 * @as(usize, stride) * 8));
            const sink_ref = a(at(s.sink, b * 24 * 2));
            const gate_ref = a(at(s.gate, b * state.query_width * 2));
            const att_ref = a(at(s.att, b * state.query_width * 2));
            const deq_wo_done = encodeDeqWoIfReady(m, e, w, v.layer, total);
            if (it.layer.window > 0) {
                pn.encodeSlidingOtf(e, it.rr, it.layer, it.meta, q_ref, it.kv, rel_prep_ref, rel_proj_ref, sink_ref, gate_ref, att_ref);
            } else {
                const need = ap.slotsFor(it.layer, @as(usize, it.rr.last_pos) + 1);
                if (need > stride) return error.Inkling2Partials;
                if (need == 1) {
                    pn.encodeGlobalDirectOtf(e, it.rr, it.layer, stride, it.meta, q_ref, it.kv, rel_prep_ref, rel_proj_ref, sink_ref, gate_ref, att_ref, part_o_ref);
                } else {
                    pn.encodeGlobalChunkOtf(e, it.rr, it.layer, stride, need, it.meta, q_ref, it.kv, rel_prep_ref, rel_proj_ref, part_o_ref, part_ml_ref);
                    e.barrier();
                    e.setPipeline(m.attention.merge);
                    for ([_]attention.Ref{ part_o_ref, part_ml_ref, sink_ref, gate_ref, it.meta.pos, att_ref }, 0..) |ref, slot_idx| e.setBuffer(ref.buf, ref.off, slot_idx);
                    e.setValue(ap.MergeArgs{ .heads = it.rr.heads, .window = 0, .chunk = it.layer.chunk, .c0 = 0, .chunks = stride, .subs = 1, .chunk_max = 0 }, 6);
                    e.dispatchGroups(mtl.Size.of(it.rr.rows * it.rr.heads, 1, 1), mtl.Size.of(ap.merge_threads, 1, 1));
                }
            }
            e.barrier();
            return deq_wo_done;
        }
        try attention.attend(&m.attention, e, it.rr, it.layer, stride, slots, it.meta, a(at(s.q_prep, b * state.query_width * 2)), it.kv, a(at(s.rel_tab, b * 24 * ap.extent * 2)), a(at(s.part_o, b * 24 * @as(usize, stride) * ap.head_dim * 4)), a(at(s.part_ml, b * 24 * @as(usize, stride) * 8)), a(at(s.sink, b * 24 * 2)), a(at(s.gate, b * state.query_width * 2)), a(at(s.att, b * state.query_width * 2)));
        const deq_wo_done = encodeDeqWoIfReady(m, e, w, v.layer, total);
        e.barrier();
        return deq_wo_done;
    }
    var batched_done = false;
    if (m.attention.attn_gqa3 and all.len <= ap.max_batched_segments) {
        var specs: [ap.max_batched_segments]ap.BatchedSegSpec = undefined;
        var caches: [ap.max_batched_segments]attention.BatchedCache = undefined;
        for (all, segments, 0..) |it, seg, si| {
            const p0: u32 = @intCast(conv.segPos(seg));
            specs[si] = .{ .rows = @intCast(it.rows), .pos0 = p0, .last_pos = it.rr.last_pos, .layer = it.layer };
            caches[si] = .{ .k = it.kv.k, .v = it.kv.v, .row0 = @intCast(it.base), .n = @intCast(it.rows), .p0 = @intCast(p0), .ring = it.layer.ring };
        }
        if (ap.planBatched(specs[0..all.len], 24, 8, stride, 0)) |batch| {
            if (try attention.attendBatchedDirect(&m.attention, e, batch, 24, 8, stride, a(at(s.pos, s.posOff())), caches[0..all.len], a(at(s.q_prep, 0)), a(at(s.rel_tab, 0)), a(at(s.sink, 0)), a(at(s.gate, 0)), a(at(s.att, 0)))) {
                e.barrier();
                return false;
            }
            try attention.partialsBatched(&m.attention, e, batch, 24, 8, stride, a(at(s.pos, s.posOff())), caches[0..all.len], a(at(s.q_prep, 0)), a(at(s.rel_tab, 0)), a(at(s.part_o, 0)), a(at(s.part_ml, 0)));
            batched_done = true;
        }
    }
    if (!batched_done) {
        var bi: usize = 0;
        while (bi < all.len) : (bi += ap.max_slots) {
            var slot_items: [ap.max_slots]attention.Slot = undefined;
            const sb = slotBatch(all[bi..@min(bi + ap.max_slots, all.len)], s, &slot_items);
            const b = sb.base;
            try attention.partialsSlots(&m.attention, e, sb.rr, all[0].layer.window, stride, sb.meta, a(at(s.q_prep, b * state.query_width * 2)), a(at(s.rel_tab, b * 24 * ap.extent * 2)), a(at(s.part_o, b * 24 * @as(usize, stride) * ap.head_dim * 4)), a(at(s.part_ml, b * 24 * @as(usize, stride) * 8)), slot_items[0..sb.len]);
        }
    }
    e.barrier();
    var same_chunk = true;
    for (all[1..]) |it| if (it.layer.window != all[0].layer.window or (it.layer.window > 0 and it.layer.chunk != all[0].layer.chunk)) {
        same_chunk = false;
        break;
    };
    if (same_chunk) {
        const m_merge = attention.RowMeta{ .pos = a(at(s.pos, s.posOff())), .seg_of = a(at(s.seg_of, s.segOfOff())), .segs = a(at(s.segs, s.segsOff())) };
        const merge_layer = if (all[0].layer.window == 0) ap.Layer{ .window = 0, .ring = all[0].layer.ring, .chunk = 0, .tau = true } else all[0].layer;
        try attention.merge(&m.attention, e, all_rr, merge_layer, stride, 0, m_merge, a(at(s.part_o, 0)), a(at(s.part_ml, 0)), a(at(s.sink, 0)), a(at(s.gate, 0)), a(at(s.att, 0)));
    } else {
        for (all) |it| {
            const b = it.base;
            var rr_dec = it.rr;
            rr_dec.streams = @intCast(all.len);
            try attention.merge(&m.attention, e, rr_dec, it.layer, stride, 0, it.meta, a(at(s.part_o, b * 24 * @as(usize, stride) * ap.head_dim * 4)), a(at(s.part_ml, b * 24 * @as(usize, stride) * 8)), a(at(s.sink, b * 24 * 2)), a(at(s.gate, b * state.query_width * 2)), a(at(s.att, b * state.query_width * 2)));
        }
    }
    e.barrier();
    return false;
}
