//! Inkling 2 Mini per-visit layer execution and shared dense/norm/runtime encoders.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const forward_attend = @import("forward_attend.zig");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const exl3x = @import("experts_exl3.zig");
const loop = @import("loop.zig");
const dense_fuse = @import("dense_fuse.zig");
const dense_units = @import("dense_units.zig");
const mv = @import("../../../core/metal_mv.zig");
const mv_mma = @import("../../../core/metal_mv_mma.zig");
const state = @import("state.zig");
const conv = @import("forward_conv.zig");
const model_file = @import("model.zig");
const fp8_matmul = @import("fp8_matmul.zig");
const small_fuse = @import("small_fuse.zig");
const prefill_one_tg = @import("prefill_one_tg.zig");
const decode_loop_w8 = @import("decode_loop_w8.zig");
const decode_aux_w9 = @import("decode_aux_w9.zig");
const decode_tree_conv_w10 = @import("decode_tree_conv_w10.zig");
const decode_gnr_w10 = @import("decode_gnr_w10.zig");
const decode_prep_w10 = @import("decode_prep_w10.zig");

pub const Model = model_file.Model;
pub const Ref = state.Ref;
pub const stage_prof = @import("stage_prof.zig");
pub const Stages = stage_prof.Stages;
pub const Stage = @import("stage_prof.zig").Stage;
pub const Segment = conv.Segment;
pub const Meta = conv.Meta;
pub const declareConvResources = conv.declareConvResources;
pub const prepareConvTables = conv.prepareConvTables;
pub const commitHistories = conv.commitHistories;
pub const hasTree = conv.hasTree;
pub const populateTreeSegs = conv.populateTreeSegs;
pub const commitTreeHistories = conv.commitTreeHistories;
pub const commitTreeKv = conv.commitTreeKv;

const RArgs = extern struct { count: u32, boundary: u32 = 0 };
const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 };

pub fn df(x_: Ref) dense_fuse.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}

pub fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}

pub fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

pub fn row(buf: mtl.Buffer, i: usize, row_bytes: usize) Ref {
    return at(buf, i * row_bytes);
}

pub fn x(x_: Ref) experts.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}

pub fn xv(x_: Ref) exl3x.View {
    return .{ .buffer = x_.buf, .offset = x_.off };
}

pub fn l(x_: Ref) loop.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}

pub fn arRow(s: *state.Scratch, role: usize, rows: usize, i: usize, gated: bool) Ref {
    return at(if (gated) s.gated else s.ar, (role * rows + i) * state.hidden * 4);
}

pub fn messageRow(s: *state.Scratch, core: usize, role: usize, i: usize) Ref {
    return at(s.messages, ((i * state.message_entries + core * 4 + role) * state.hidden) * 4);
}

pub fn runtime(m: *const Model, e: mtl.ComputeEncoder, op: model_file.RuntimeOp, refs: []const Ref, count: usize, boundary: usize) void {
    e.setPipeline(m.runtime[@backingInt(op)]);
    for (refs, 0..) |r_, i| e.setBuffer(r_.buf, r_.off, i);
    e.setValue(RArgs{ .count = @intCast(count), .boundary = @intCast(boundary) }, refs.len);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn copyBf16(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .copy_bf16, &.{ from, to }, count, 0);
}

pub fn captureTap(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, rows: usize, channel: usize) void {
    std.debug.assert(channel < state.feature_taps);
    runtime(m, e, .capture_tap, &.{ from, to }, rows * state.hidden, channel);
}

pub fn widen(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .widen, &.{ from, to }, count, 0);
}

pub fn norm(m: *const Model, e: mtl.ComputeEncoder, input: Ref, weight: ck.Tensor, out: Ref, rows: usize) void {
    e.setPipeline(m.norm);
    e.setBuffer(input.buf, input.off, 0);
    e.setBuffer(weight.buffer, weight.offset, 1);
    e.setValue(NormArgs{ .rows = @intCast(rows), .width = state.hidden, .eps = 1e-6 }, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Every projection uses the shared BF16 matvec's FP32 reduction and one BF16 store (tensor units across all widths).
pub fn dense(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const k = weight.shape[weight.rank - 1];
    const n = weight.shape[weight.rank - 2];
    if (m.dense_units) |*du| if (k % 128 == 0) {
        dense_units.encode(du, e, input, .{ .buf = weight.buffer, .off = weight.offset }, out, .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k) }) catch unreachable;
        return;
    };
    if (rows > 32 and k >= 32) {
        mv_mma.encode(&m.dense_mma, e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, .{ .k = @intCast(k), .n = @intCast(n), .rows = @intCast(rows), .out = .bf16 }) catch unreachable;
        return;
    }
    mv.encode(&m.dense, e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, .{ .k = @intCast(k), .n = @intCast(n), .rows = @intCast(rows), .w = .bf16, .out = .bf16 }) catch unreachable;
}

/// The attention-residual mix of `rows` rows.
pub fn arMix(m: *const Model, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources: u32, n_queries: u32, rows: u32, bf16: bool) void {
    if (m.decode_prep_w10) |*pw10| if (decode_prep_w10.canArMix(rows, n_queries)) return pw10.encodeArMix(e, blocks, partial, queries, out, sources, n_queries, rows, bf16);
    if (m.decode_aux_w9) |*aw9| if (decode_aux_w9.Pipelines.canArMix(rows, n_queries)) return aw9.encodeArMix(e, blocks, partial, queries, out, sources, n_queries, rows, bf16);
    if (m.one_tg) |*ot| if (rows > state.batch_rows) return prefill_one_tg.ar(ot, e, blocks, partial, queries, out, sources, n_queries, rows, bf16);
    if (bf16) glue.arRowsBf16(&m.glue, e, blocks, partial, queries, out, sources, n_queries, rows) else glue.arRows(&m.glue, e, blocks, partial, queries, out, sources, n_queries, rows);
}

/// One row because M2's AR ABI is [sources,H] -> [queries,H]. Batch composition never mixes rows.
pub fn residual(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, queries: ck.Tensor, sources: usize, rows: usize) void {
    arMix(m, e, at(s.blocks, 0), at(s.partial, 0), r(queries), at(s.mlp_ar, 0), @intCast(sources), 1, @intCast(rows), false);
}

/// Ends with a barrier: the cross-pass messages and the restored p are written.
pub fn bankAndReset(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, rows: usize) !void {
    const otf = loop.useOtf(&m.loop, @intCast(rows));
    const need = if (otf) rows * state.message_entries * 2 * 4 else rows * state.message_entries * state.hidden * 4;
    if (s.messages_bytes < need) return error.Inkling2ScratchRows;
    e.setPipeline(m.runtime[@backingInt(model_file.RuntimeOp.bank_and_reset)]);
    e.setBuffer(s.blocks, 0, 0);
    e.setBuffer(s.p, 0, 1);
    e.setBuffer(s.prelude, 0, 2);
    e.setBuffer(s.bank0, 0, 3);
    e.setBuffer(s.bank1, 0, 4);
    e.setValue(RArgs{ .count = @intCast(rows), .boundary = 2 }, 5);
    e.dispatchThreads(mtl.Size.of(state.hidden / 4, rows, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    if (otf) {
        loop.crossPassMessageWeights(&m.loop, e, l(at(s.bank0, 0)), l(at(s.bank1, 0)), l(r(m.weights.cross_queries)), l(r(m.weights.cross_kv_queries)), l(at(s.messages, 0)), @intCast(rows));
    } else {
        loop.crossPassMessageAttention(&m.loop, e, l(at(s.bank0, 0)), l(at(s.bank1, 0)), l(r(m.weights.cross_queries)), l(r(m.weights.cross_kv_queries)), l(at(s.messages, 0)), @intCast(rows));
    }
    // The prelude p is restored before messages finish; one trailing barrier exposes both.
    e.barrier();
}

/// Pre-dequantizes fused proj5 FP8 weights into scratch concurrently when eligible; returns true if launched.
pub fn encodeDeqProj5IfReady(m: *const Model, e: mtl.ComputeEncoder, w: *const model_file.LayerWeights, layer: usize, rows: usize) bool {
    const sc = m.weights.attn_scales[layer];
    if (sc[0] == null) return false;
    const fp = &(m.fp8 orelse return false);
    if (!fp.use_nax) return false;
    const pf = &(fp.prefill orelse return false);
    return pf.encodeDeqProj5Checked(e, w.attn.wq, w.attn.wk, w.attn.wv, w.attn.wr, w.attn.gate, .{ sc[0].?, sc[1].?, sc[2].?, sc[3].?, sc[4].? }, rows);
}

/// Ends with a barrier: the norms are written. Returns true when proj5 FP8 dequant already ran concurrently.
pub fn prepareAttentionInputs(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, rows: usize) bool {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    const gated = v.hasMessages();
    if (m.decode_prep_w10) |*pw10| if (rows <= decode_prep_w10.max_rows) {
        if (!gated) {
            if (v.layer == 0) {
                pw10.encodeNormBf16(e, at(s.p, 0), r(w.attn.q_norm), at(s.q_norm, 0), @intCast(rows));
            } else {
                const q = m.weights.attn_queries[v.layer - 1];
                pw10.encodeArBf16Norm(e, at(s.blocks, 0), at(s.p, 0), r(q), .{ r(w.attn.q_norm), r(w.attn.k_norm), r(w.attn.v_norm) }, .{ at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0) }, lp.attn_sources, @intCast(lp.attn_queries), @intCast(rows));
            }
            e.barrier();
            return false;
        } else if (m.decode_loop_w8 != null and rows <= decode_loop_w8.max_rows) {
            const controllers = w.controllers.?;
            const core = v.layer - 6;
            const nws = [3]Ref{ r(w.attn.q_norm), r(w.attn.k_norm), r(w.attn.v_norm) };
            const outs = [3]Ref{ at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0) };
            var items: [3]decode_loop_w8.RoleItem = undefined;
            for (&items, 0..) |*it, role| {
                const c = controllers[role];
                const source_role = if (lp.kind == .local) 0 else role;
                it.* = .{ .h = lw8Ref(arRow(s, source_role, rows, 0, false)), .m = lw8Ref(messageRow(s, core, role, 0)), .down = lw8Ref(r(c.down)), .forget = lw8Ref(r(c.forget)), .gain = lw8Ref(r(c.gain)), .gated = lw8Ref(arRow(s, role, rows, 0, true)), .norm_w = lw8Ref(nws[role]), .out = lw8Ref(outs[role]) };
            }
            const q = m.weights.attn_queries[v.layer - 1];
            if (rows <= 4) {
                pw10.encodeArMix(e, at(s.blocks, 0), at(s.p, 0), r(q), at(s.ar, 0), lp.attn_sources, @intCast(lp.attn_queries), @intCast(rows), true);
                e.barrier();
                m.decode_loop_w8.?.encodeLoopRoles(&m.loop, e, &items, @intCast(rows), state.message_entries * state.hidden);
            } else {
                pw10.encodeArMixGates(&m.loop, e, at(s.blocks, 0), at(s.p, 0), r(q), at(s.ar, 0), messageRow(s, core, 0, 0), messageRow(s, core, 1, 0), messageRow(s, core, 2, 0), lp.attn_sources, @intCast(lp.attn_queries), @intCast(rows), state.message_entries * state.hidden);
                e.barrier();
                m.decode_loop_w8.?.encodeLoopAfterGates(&m.loop, e, &items, @intCast(rows), state.message_entries * state.hidden);
            }
            e.barrier();
            return false;
        }
    };
    if (v.layer > 0 and !gated and m.one_tg != null and rows > state.batch_rows) {
        const q = m.weights.attn_queries[v.layer - 1];
        const qn = r(w.attn.q_norm);
        const qo = at(s.q_norm, 0);
        if (lp.kind == .local) {
            prefill_one_tg.arBf16Norm(&m.one_tg.?, e, at(s.blocks, 0), at(s.p, 0), r(q), .{ qn, qn, qn }, .{ qo, qo, qo }, lp.attn_sources, 1, @intCast(rows));
        } else {
            prefill_one_tg.arBf16Norm(&m.one_tg.?, e, at(s.blocks, 0), at(s.p, 0), r(q), .{ qn, r(w.attn.k_norm), r(w.attn.v_norm) }, .{ qo, at(s.k_norm, 0), at(s.v_norm, 0) }, lp.attn_sources, @intCast(lp.attn_queries), @intCast(rows));
        }
        const deq_done = encodeDeqProj5IfReady(m, e, w, v.layer, rows);
        e.barrier();
        return deq_done;
    }
    if (m.fuse_ungated_norm and !gated) {
        if (v.layer == 0) {
            glue.normBf16(&m.glue, e, at(s.p, 0), r(w.attn.q_norm), at(s.q_norm, 0), @intCast(rows));
        } else {
            const q = m.weights.attn_queries[v.layer - 1];
            glue.arBf16NormReg(&m.glue, e, at(s.blocks, 0), at(s.p, 0), r(q), .{ r(w.attn.q_norm), r(w.attn.k_norm), r(w.attn.v_norm) }, .{ at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0) }, lp.attn_sources, @intCast(lp.attn_queries), @intCast(rows));
        }
        const deq_done = encodeDeqProj5IfReady(m, e, w, v.layer, rows);
        e.barrier();
        return deq_done;
    }
    if (v.layer == 0) {
        widen(m, e, at(s.p, 0), at(s.ar, 0), rows * state.hidden);
    } else {
        const q = m.weights.attn_queries[v.layer - 1];
        arMix(m, e, at(s.blocks, 0), at(s.p, 0), r(q), at(s.ar, 0), lp.attn_sources, @intCast(lp.attn_queries), @intCast(rows), true);
    }
    e.barrier();
    if (gated) {
        const controllers = w.controllers.?;
        const core = v.layer - 6;
        var roles: [3]loop.Gate = undefined;
        for (&roles, 0..) |*g, role| {
            const c = controllers[role];
            const source_role = if (lp.kind == .local) 0 else role;
            g.* = .{ .h = l(arRow(s, source_role, rows, 0, false)), .m = l(messageRow(s, core, role, 0)), .down = l(r(c.down)), .forget = l(r(c.forget)), .gain = l(r(c.gain)), .out = l(arRow(s, role, rows, 0, true)) };
        }
        if (m.decode_loop_w8 != null and rows <= decode_loop_w8.max_rows) {
            const nws = [3]Ref{ r(w.attn.q_norm), r(w.attn.k_norm), r(w.attn.v_norm) };
            const outs = [3]Ref{ at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0) };
            var items: [3]decode_loop_w8.RoleItem = undefined;
            for (&items, roles, nws, outs) |*it, g, nw, o| it.* = .{ .h = .{ .buf = g.h.buf, .off = g.h.off }, .m = .{ .buf = g.m.buf, .off = g.m.off }, .down = .{ .buf = g.down.buf, .off = g.down.off }, .forget = .{ .buf = g.forget.buf, .off = g.forget.off }, .gain = .{ .buf = g.gain.buf, .off = g.gain.off }, .gated = .{ .buf = g.out.buf, .off = g.out.off }, .norm_w = lw8Ref(nw), .out = lw8Ref(o) };
            m.decode_loop_w8.?.encodeLoopRoles(&m.loop, e, &items, @intCast(rows), state.message_entries * state.hidden);
            e.barrier();
            return false;
        }
        if (loop.useOtf(&m.loop, @intCast(rows))) {
            if (m.one_tg) |*ot| {
                loop.gatesEachNormPrefillOtf(&m.loop, ot, e, &roles, l(at(s.bank0, 0)), l(at(s.bank1, 0)), l(at(s.messages, 0)), @intCast(core * 4), .{ r(w.attn.q_norm), r(w.attn.k_norm), r(w.attn.v_norm) }, .{ at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0) }, @intCast(rows));
                const deq_done = encodeDeqProj5IfReady(m, e, w, v.layer, rows);
                e.barrier();
                return deq_done;
            }
            loop.gatesEachOtf(&m.loop, e, &roles, l(at(s.bank0, 0)), l(at(s.bank1, 0)), l(at(s.messages, 0)), @intCast(core * 4), @intCast(rows));
            e.barrier();
            norm(m, e, arRow(s, 0, rows, 0, true), w.attn.q_norm, at(s.q_norm, 0), rows);
            norm(m, e, arRow(s, 1, rows, 0, true), w.attn.k_norm, at(s.k_norm, 0), rows);
            norm(m, e, arRow(s, 2, rows, 0, true), w.attn.v_norm, at(s.v_norm, 0), rows);
            const deq_done = encodeDeqProj5IfReady(m, e, w, v.layer, rows);
            e.barrier();
            return deq_done;
        }
        if (m.one_tg != null and rows > state.batch_rows and loop.canPrefillNormFuse(&m.loop)) {
            loop.gatesEachNormPrefill(&m.loop, &m.one_tg.?, e, &roles, .{ r(w.attn.q_norm), r(w.attn.k_norm), r(w.attn.v_norm) }, .{ at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0) }, @intCast(rows), state.message_entries * state.hidden);
            const deq_done = encodeDeqProj5IfReady(m, e, w, v.layer, rows);
            e.barrier();
            return deq_done;
        }
        loop.gatesEach(&m.loop, e, &roles, @intCast(rows), state.message_entries * state.hidden);
        e.barrier();
    }
    // An ungated local visit has exactly one AR result and one norm result; Q/K/V alias.
    if (!gated and lp.kind == .local) {
        const x0 = arRow(s, 0, rows, 0, false);
        const nw0 = r(w.attn.q_norm);
        const o0 = at(s.q_norm, 0);
        if (m.one_tg != null and rows > state.batch_rows) {
            prefill_one_tg.normF32(&m.one_tg.?, e, .{ x0, x0, x0 }, .{ nw0, nw0, nw0 }, .{ o0, o0, o0 }, 1, @intCast(rows));
        } else norm(m, e, x0, w.attn.q_norm, o0, rows);
    } else if (m.one_tg != null and rows > state.batch_rows) {
        prefill_one_tg.normF32(&m.one_tg.?, e, .{ arRow(s, 0, rows, 0, gated), arRow(s, 1, rows, 0, gated), arRow(s, 2, rows, 0, gated) }, .{ r(w.attn.q_norm), r(w.attn.k_norm), r(w.attn.v_norm) }, .{ at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0) }, 3, @intCast(rows));
    } else {
        norm(m, e, arRow(s, 0, rows, 0, gated), w.attn.q_norm, at(s.q_norm, 0), rows);
        norm(m, e, arRow(s, 1, rows, 0, gated), w.attn.k_norm, at(s.k_norm, 0), rows);
        norm(m, e, arRow(s, 2, rows, 0, gated), w.attn.v_norm, at(s.v_norm, 0), rows);
    }
    const deq_done = encodeDeqProj5IfReady(m, e, w, v.layer, rows);
    e.barrier();
    return deq_done;
}

/// Embedding lookup and RMSNorm over `rows` token ids, dispatching NVFP4/EXL3, Block-FP8, or BF16 embed tables.
pub fn embedNorm(m: *const Model, e: mtl.ComputeEncoder, ids: Ref, out: Ref, rows: u32) void {
    if (m.embedQuant()) |q| return glue.embedNormQuant(&m.glue, e, ids, r(m.weights.embed), q, r(m.weights.embed_norm), out, rows);
    glue.embedNormMaybeFp8(&m.glue, e, ids, r(m.weights.embed), m.embedScale(), r(m.weights.embed_norm), out, rows);
}

/// Logits and argmax over `rows` normed hidden rows: native Block-FP8 or BF16 unembed.
pub fn logitsArgmax(m: *const Model, e: mtl.ComputeEncoder, hidden_rows: Ref, logits: Ref, argmax_vals: Ref, argmax_part_ids: Ref, argmax_out: Ref, rows: u32, keep_logits: bool) void {
    if (m.weights.unembed_scale) |sc| {
        m.fp8.?.logits(&m.glue, e, hidden_rows, m.weights.unembed, sc, logits, argmax_vals, argmax_part_ids, argmax_out, rows, m.config.text.unpadded_vocab, keep_logits, true);
        return;
    }
    glue.logitsArgmax(&m.glue, e, hidden_rows, r(m.weights.unembed), logits, argmax_vals, argmax_part_ids, argmax_out, rows, m.config.text.unpadded_vocab, keep_logits);
}

/// The attention output projection: native Block-FP8 when stored as F8_E4M3, else BF16.
pub fn outProj(m: *const Model, e: mtl.ComputeEncoder, layer: usize, input: Ref, out: Ref, rows: usize) void {
    outProjWithDeq(m, e, layer, input, out, rows, false);
}

/// Attention output projection skipping wo FP8 dequant when `deq_done` already populated `w_bf16` before a barrier.
pub fn outProjWithDeq(m: *const Model, e: mtl.ComputeEncoder, layer: usize, input: Ref, out: Ref, rows: usize, deq_done: bool) void {
    if (m.weights.attn_scales[layer][5]) |sc| {
        const fp = &m.fp8.?;
        if (deq_done) {
            fp.prefill.?.encodeGemmChecked(e, input, m.weights.layers[layer].attn.wo, sc, out, rows);
            return;
        }
        fp.project(e, input, m.weights.layers[layer].attn.wo, sc, out, rows);
        return;
    }
    dense(m, e, m.weights.layers[layer].attn.wo, input, out, rows);
}

/// Runs wo, attention static conv and partial; returns true when deferred into attnPartialArNorm.
pub fn attnOutAndPartial(m: *const Model, st: *Stages, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment, meta: ?Ref, rows: usize, defer_partial_ar_norm: bool) bool {
    return attnOutAndPartialWithDeq(m, st, e, s, v, segments, meta, rows, defer_partial_ar_norm, false);
}

pub fn attnOutAndPartialWithDeq(m: *const Model, st: *Stages, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment, meta: ?Ref, rows: usize, defer_partial_ar_norm: bool, deq_wo_done: bool) bool {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    const boundary: usize = if (lp.boundary) lp.blocks_in + 1 else 0;
    const any_tree = conv.hasTree(segments);
    const fuse_partial = m.fuse_flags.mlp_post or (any_tree and m.tree_conv_fuse_w10 != null) or !defer_partial_ar_norm;
    if (fuse_partial and !conv.ordered(segments) and rows <= state.batch_rows and (segments.len > 1 or rows <= state.window_rows)) {
        if (m.fp8) |*fp| if (fp.use_nax) if (m.weights.attn_scales[v.layer][5]) |sc| {
            if (st.split) conv.declareConvResources(e, s, segments);
            fp.woConvPartial(
                e,
                at(s.att, 0),
                w.attn.wo,
                sc,
                conv.convSegsRef(s, meta, v.cache_slot, 1),
                at(s.tree_segs, 0),
                r(w.attn_conv),
                at(s.p, 0),
                at(s.blocks, 0),
                at(s.partial, 0),
                s.attn_dense.gpuAddress(),
                rows,
                segments.len,
                boundary,
                any_tree,
            );
            e.barrier();
            return false;
        };
    }
    outProjWithDeq(m, e, v.layer, at(s.att, 0), at(s.attn_dense, 0), rows, deq_wo_done);
    e.barrier();
    if (m.fuse_flags.mlp_post or (any_tree and m.tree_conv_fuse_w10 != null) or (m.prefill_conv_fast_on and segments.len == 1 and rows > state.window_rows and segments[0].cache.pending == null)) {
        conv.postConvAttnPartial(m, e, s, segments, meta, v.cache_slot, at(s.attn_dense, 0), w.attn_conv, at(s.p, 0), at(s.blocks, 0), at(s.partial, 0), boundary);
        return false;
    }
    conv.postConv(m, e, s, segments, meta, v.cache_slot, 2, at(s.attn_dense, 0), w.attn_conv, at(s.attn_conv, 0));
    if (defer_partial_ar_norm) return true;
    runtime(m, e, .attention_partial, &.{ at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.partial, 0) }, rows * state.hidden, boundary);
    e.barrier();
    return false;
}

/// A visit's six attention projections of `rows` rows, from the three normed inputs.
pub fn projections(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, w: *const model_file.LayerWeights, knorm: Ref, vnorm: Ref, rows: usize) !void {
    return projectionsWithDeq(m, e, s, w, knorm, vnorm, rows, false);
}

/// Six attention projections skipping FP8 proj5 dequant when `deq_done` already populated `w_bf16` before a barrier.
pub fn projectionsWithDeq(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, w: *const model_file.LayerWeights, knorm: Ref, vnorm: Ref, rows: usize, deq_done: bool) !void {
    const layer = (@intFromPtr(w) - @intFromPtr(&m.weights.layers[0])) / @sizeOf(model_file.LayerWeights);
    if (m.weights.attn_scales[layer][0] != null) {
        const fp = &m.fp8.?;
        const sc = m.weights.attn_scales[layer];
        if (fp.use_nax) {
            const in = fp8_matmul.Proj6Inputs{
                .xq = at(s.q_norm, 0),
                .xk = knorm,
                .xv = vnorm,
                .wq = w.attn.wq,
                .wk = w.attn.wk,
                .wv = w.attn.wv,
                .wr = w.attn.wr,
                .wg = w.attn.gate,
                .ws = w.attn.sink,
                .sq = sc[0].?,
                .sk = sc[1].?,
                .sv = sc[2].?,
                .sr = sc[3].?,
                .sg = sc[4].?,
                .yq = at(s.q_raw, 0),
                .yk = at(s.k_raw, 0),
                .yv = at(s.v_raw, 0),
                .yr = at(s.rel_raw, 0),
                .yg = at(s.gate, 0),
                .ys = at(s.sink, 0),
            };
            if (deq_done) {
                fp.prefill.?.encodeProj6GemmChecked(e, in, rows);
                return;
            }
            fp.project6(e, in, rows);
            return;
        }
        fp.project(e, at(s.q_norm, 0), w.attn.wq, sc[0].?, at(s.q_raw, 0), rows);
        fp.project(e, knorm, w.attn.wk, sc[1].?, at(s.k_raw, 0), rows);
        fp.project(e, vnorm, w.attn.wv, sc[2].?, at(s.v_raw, 0), rows);
        fp.project(e, at(s.q_norm, 0), w.attn.wr, sc[3].?, at(s.rel_raw, 0), rows);
        fp.project(e, at(s.q_norm, 0), w.attn.gate, sc[4].?, at(s.gate, 0), rows);
        dense(m, e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
        return;
    }
    if (m.dense_units) |*du| {
        dense_units.encode6(du, e, .{
            .xq = at(s.q_norm, 0),
            .xk = knorm,
            .xv = vnorm,
            .wq = r(w.attn.wq),
            .wk = r(w.attn.wk),
            .wv = r(w.attn.wv),
            .wr = r(w.attn.wr),
            .ws = r(w.attn.sink),
            .wg = r(w.attn.gate),
            .yq = at(s.q_raw, 0),
            .yk = at(s.k_raw, 0),
            .yv = at(s.v_raw, 0),
            .yr = at(s.rel_raw, 0),
            .ys = at(s.sink, 0),
            .yg = at(s.gate, 0),
        }, .{
            .rows = @intCast(rows),
            .k = state.hidden,
            .nq = @intCast(w.attn.wq.shape[0]),
            .nk = @intCast(w.attn.wk.shape[0]),
            .nv = @intCast(w.attn.wv.shape[0]),
            .nr = @intCast(w.attn.wr.shape[0]),
            .ns = @intCast(w.attn.sink.shape[0]),
            .ng = @intCast(w.attn.gate.shape[0]),
        }) catch unreachable;
    } else if (rows <= 32) {
        try dense_fuse.encode6(
            &m.dense_fuse,
            e,
            df(at(s.q_norm, 0)),
            df(knorm),
            df(vnorm),
            .{ .w = df(r(w.attn.wq)), .y = df(at(s.q_raw, 0)), .n = state.query_width },
            .{ .w = df(r(w.attn.wk)), .y = df(at(s.k_raw, 0)), .n = state.kv_width },
            .{ .w = df(r(w.attn.wv)), .y = df(at(s.v_raw, 0)), .n = state.kv_width },
            .{ .w = df(r(w.attn.wr)), .y = df(at(s.rel_raw, 0)), .n = state.rel_width },
            .{ .w = df(r(w.attn.sink)), .y = df(at(s.sink, 0)), .n = 24 },
            .{ .w = df(r(w.attn.gate)), .y = df(at(s.gate, 0)), .n = state.query_width },
            @intCast(rows),
            state.hidden,
        );
    } else {
        dense(m, e, w.attn.wq, at(s.q_norm, 0), at(s.q_raw, 0), rows);
        dense(m, e, w.attn.wk, knorm, at(s.k_raw, 0), rows);
        dense(m, e, w.attn.wv, vnorm, at(s.v_raw, 0), rows);
        dense(m, e, w.attn.wr, at(s.q_norm, 0), at(s.rel_raw, 0), rows);
        dense(m, e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
        dense(m, e, w.attn.gate, at(s.q_norm, 0), at(s.gate, 0), rows);
    }
}

pub fn lw8Ref(x_ref: Ref) decode_loop_w8.Ref {
    return .{ .buf = x_ref.buf, .off = x_ref.off };
}

pub fn gnrRot(m: *const Model, layer: usize, rows: usize) ?decode_aux_w9.RotInputs {
    const xs = &(m.exl3 orelse return null);
    const sr = xs.sharedRotRow(layer, @intCast(rows)) orelse return null;
    return .{
        .su_g = .{ .buf = sr.su_g.buffer, .off = sr.su_g.offset },
        .su_u = .{ .buf = sr.su_u.buffer, .off = sr.su_u.offset },
        .rot_g = .{ .buf = sr.rot_g.buffer, .off = sr.rot_g.offset },
        .rot_u = .{ .buf = sr.rot_u.buffer, .off = sr.rot_u.offset },
        .signs = sr.signs,
    };
}

pub const routed = @import("forward_layers_routed.zig");
const visit_mod = @import("forward_layers_visit.zig");
pub const visit = visit_mod.visit;
