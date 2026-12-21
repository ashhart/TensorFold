//! Non-looped Inkling 2 Small EXL3 forward encoded on Metal for prompt chunks, verify windows and decode.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const exl3_proj = @import("core").exl3_projection;
const layer_plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const dense_mma = @import("dense.zig");
const dense_units = @import("../metal_exl3/dense_units.zig");
const small_ops = @import("small_ops.zig");
const small_q8_dense = @import("small_q8_dense.zig");
const state = @import("small_state.zig");
const model_file = @import("small_model.zig");
const Model = model_file.Model;

pub const Ref = state.Ref;
pub const ImageRows = @import("forward.zig").ImageRows;
pub const Segment = struct { cache: *state.Cache, rows: usize };
pub const Options = struct {
    all: bool = false,
    ids: ?Ref = null,
    flight: ?*mtl.CommandBuffer = null,
    taps: ?state.Ref = null,
    images: []const ImageRows = &.{},
};

pub const FinalPlan = struct { work_rows: usize, logits_rows: usize, logits_row: usize, capture_rows: usize };

pub fn finalPlan(rows: usize, all: bool, taps: bool) FinalPlan {
    std.debug.assert(rows > 0);
    return .{
        .work_rows = if (all or taps) rows else 1,
        .logits_rows = if (all) rows else 1,
        .logits_row = if (!all and taps) rows - 1 else 0,
        .capture_rows = if (taps) rows else 0,
    };
}

/// DSpark tap channel for a non-looped Small layer index (layers 5,11,17,23,29,35,41 -> 0..6; final -> 7).
pub fn tapChannel(layer: u32) ?usize {
    return switch (layer) {
        5 => 0,
        11 => 1,
        17 => 2,
        23 => 3,
        29 => 4,
        35 => 5,
        41 => 6,
        else => null,
    };
}

const RArgs = extern struct { count: u32, boundary: u32 = 0 };
const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 };
pub const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
pub const DenseStep = struct { variant: usize, rows: usize };

pub fn denseStep(left: usize) DenseStep {
    std.debug.assert(left > 0);
    const take = @min(left, 32);
    const variant: usize = if (take <= 1) 0 else if (take <= 2) 1 else if (take <= 4) 2 else if (take <= 8) 3 else if (take <= 16) 4 else 5;
    return .{ .variant = variant, .rows = take };
}

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}
fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}
fn row(buf: mtl.Buffer, i: usize, row_bytes: usize) Ref {
    return at(buf, i * row_bytes);
}
fn a(x_: Ref) attention.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
fn view(x_: Ref) exl3_proj.View {
    return .{ .buffer = x_.buf, .offset = x_.off };
}
fn arRow(s: *state.Scratch, role: usize, rows: usize, i: usize) Ref {
    return at(s.ar, (role * rows + i) * state.hidden * 4);
}
fn arBatch(rows: usize) small_ops.ARRows {
    return .{ .rows = @intCast(rows), .blocks_stride = state.block_slots * state.hidden, .partial_stride = state.hidden, .out_stride = state.hidden };
}

fn runtime(m: *const Model, e: mtl.ComputeEncoder, op: model_file.RuntimeOp, refs: []const Ref, count: usize) void {
    e.setPipeline(m.pipes.runtime[@backingInt(op)]);
    for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
    e.setValue(RArgs{ .count = @intCast(count), .boundary = 0 }, refs.len);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

fn copyBf16(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .copy_bf16, &.{ from, to }, count);
}
fn widen(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .widen, &.{ from, to }, count);
}

fn norm(m: *const Model, e: mtl.ComputeEncoder, input: Ref, weight: ck.Tensor, out: Ref, rows: usize) void {
    e.setPipeline(m.pipes.norm);
    e.setBuffer(input.buf, input.off, 0);
    e.setBuffer(weight.buffer, weight.offset, 1);
    e.setValue(NormArgs{ .rows = @intCast(rows), .width = state.hidden, .eps = 1e-6 }, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn dense(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const n = weight.shape[weight.rank - 2];
    denseCols(m, e, weight, input, out, rows, n);
}

pub fn denseCols(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize, n: usize) void {
    const k = weight.shape[weight.rank - 1];
    if (m.pipes.nax) |*nax| if (k % 128 == 0) {
        dense_units.encode(&nax.dense, e, input, r(weight), out, .{
            .rows = @intCast(rows),
            .n = @intCast(n),
            .k = @intCast(k),
            .ldy = @intCast(n),
        }) catch unreachable;
        return;
    };
    var base: usize = 0;
    while (base < rows) {
        const step = denseStep(rows - base);
        e.setPipeline(if (dense_mma.multiIndex(step.variant, m.pipes.matvec_outputs)) |multi| m.pipes.dense_multi[multi] else m.pipes.dense[step.variant]);
        e.setBuffer(input.buf, input.off + base * k * 2, 0);
        e.setBuffer(weight.buffer, weight.offset, 1);
        e.setValue(DenseArgs{ .rows = @intCast(step.rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n) }, 2);
        e.setBuffer(out.buf, out.off + base * n * 2, 3);
        e.dispatchGroups(mtl.Size.of(dense_mma.groups(n, step.rows, m.pipes.matvec_outputs), 1, 1), mtl.Size.of(256, 1, 1));
        base += step.rows;
    }
}

fn project(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    if (m.pipes.nax) |*nax| {
        const k = weight.shape[weight.rank - 1];
        if (k % 128 == 0) {
            const n: u32 = @intCast(weight.shape[weight.rank - 2]);
            if (rows >= 128) {
                nax.encodeDensePrefill(e, input, r(weight), out, @intCast(rows), n, @intCast(k));
            } else {
                dense_units.encode(&nax.dense, e, input, r(weight), out, .{ .rows = @intCast(rows), .n = n, .k = @intCast(k), .ldy = n }) catch unreachable;
            }
            return;
        }
    }
    if (m.pipes.dense_mma) |mma| {
        const n: u32 = @intCast(weight.shape[weight.rank - 2]);
        const call = dense_mma.Call{ .rows = @intCast(rows), .n = n, .k = @intCast(weight.shape[weight.rank - 1]), .ldy = n };
        if (dense_mma.Mma.serves(call)) return mma.launch(e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call);
    }
    dense(m, e, weight, input, out, rows);
}

fn prepareAttentionInputs(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, layer_idx: u32, rows: usize) void {
    const lp = m.weight_plan.at(layer_idx);
    const w = &m.weights.layers[layer_idx];
    if (layer_idx == 0) {
        if (m.pipes.nax != null) {
            norm(m, e, at(s.partial, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
            return;
        }
        widen(m, e, at(s.p, 0), at(s.ar, 0), rows * state.hidden);
        e.barrier();
        norm(m, e, arRow(s, 0, rows, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
        return;
    }
    const q = m.weights.attn_queries[layer_idx - 1];
    if (m.pipes.nax) |*nax| {
        const q0 = at(q.buffer, q.offset);
        nax.encodeArNorm(e, at(s.blocks, 0), at(s.partial, 0), q0, r(w.attn.q_norm), at(s.q_norm, 0), lp.attn_sources, @intCast(rows));
        if (lp.kind == .global) {
            const q1 = at(q.buffer, q.offset + state.hidden * 4);
            const q2 = at(q.buffer, q.offset + 2 * state.hidden * 4);
            nax.encodeArNorm(e, at(s.blocks, 0), at(s.partial, 0), q1, r(w.attn.k_norm), at(s.k_norm, 0), lp.attn_sources, @intCast(rows));
            nax.encodeArNorm(e, at(s.blocks, 0), at(s.partial, 0), q2, r(w.attn.v_norm), at(s.v_norm, 0), lp.attn_sources, @intCast(rows));
        }
        return;
    }
    for (0..lp.attn_queries) |role| {
        const query = at(q.buffer, q.offset + role * state.hidden * 4);
        small_ops.ar(&m.pipes.small, e, at(s.blocks, 0), at(s.partial, 0), query, arRow(s, role, rows, 0), lp.attn_sources, 1, arBatch(rows));
    }
    e.barrier();
    if (lp.kind == .local) {
        norm(m, e, arRow(s, 0, rows, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
    } else {
        norm(m, e, arRow(s, 0, rows, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
        norm(m, e, arRow(s, 1, rows, 0), w.attn.k_norm, at(s.k_norm, 0), rows);
        norm(m, e, arRow(s, 2, rows, 0), w.attn.v_norm, at(s.v_norm, 0), rows);
    }
}

fn staticPostConvStage(m: *const Model, e: mtl.ComputeEncoder, cache: *state.Cache, slot: usize, conv_state: usize, raw: Ref, base: usize, rows: usize) void {
    const channels = state.convWidth(conv_state);
    const taps = cache.staged(slot, conv_state, 0);
    copyBf16(m, e, cache.history(slot, conv_state), taps, 3 * channels);
    copyBf16(m, e, at(raw.buf, raw.off + base * channels * 2), cache.staged(slot, conv_state, 3), rows * channels);
}

fn staticPostConvRun(m: *const Model, e: mtl.ComputeEncoder, cache: *state.Cache, slot: usize, conv_state: usize, weight: ck.Tensor, out: Ref, base: usize, rows: usize) void {
    const channels = state.convWidth(conv_state);
    const taps = cache.staged(slot, conv_state, 0);
    glue.convStatic(&m.pipes.glue, e, taps, r(weight), at(out.buf, out.off + base * channels * 2), @intCast(rows), @intCast(channels));
}

fn convStageKV(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize) void {
    inline for (.{ true, false }) |key| {
        const projected = if (key) at(s.k_raw, base * state.kv_width * 2) else at(s.v_raw, base * state.kv_width * 2);
        const cs: usize = if (key) 0 else 1;
        copyBf16(m, e, cache.history(v.cache_slot, cs), cache.staged(v.cache_slot, cs, 0), 3 * state.kv_width);
        copyBf16(m, e, projected, cache.staged(v.cache_slot, cs, 3), rows * state.kv_width);
    }
}

fn convRunKV(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize) void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    inline for (.{ true, false }) |key| {
        const raw = if (key) at(s.k_conv, base * state.kv_width * 2) else at(s.v_conv, base * state.kv_width * 2);
        const normalized = if (lp.kind == .global) (if (key) at(s.k_norm, 0) else at(s.v_norm, 0)) else at(s.q_norm, 0);
        const taps = cache.staged(v.cache_slot, if (key) 0 else 1, 0);
        switch (if (key) w.attn.k_conv else w.attn.v_conv) {
            .static => |weight| glue.convStatic(&m.pipes.glue, e, taps, r(weight), raw, @intCast(rows), state.kv_width),
            .dynamic => |d| small_ops.convDynamic(&m.pipes.small, e, taps, at(normalized.buf, normalized.off + base * state.hidden * 2), r(d.static_w), r(d.projection), raw, @intCast(rows), state.kv_width),
        }
    }
}

fn attendSegments(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment) !void {
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        const rows = seg.rows;
        const cache = seg.cache;
        const layer0 = cache.attentionLayer(&m.weight_plan, v.cache_slot, rows);
        const start = cache.len;
        const total_pos = start + rows;
        const use_gqa2 = m.pipes.nax != null and rows <= state.window_rows;
        const use_nax_prompt = m.pipes.attention.units and m.pipes.nax != null and rows > state.window_rows;
        const use_prompt_nax_otf = use_nax_prompt and rows >= 64;
        const chunk: u32 = if (use_prompt_nax_otf)
            (if (layer0.window > 0) ap.tile_keys else if (total_pos <= 65536) 1024 else if (total_pos <= 262144) 4096 else layer0.chunk)
        else if (use_nax_prompt)
            (if (layer0.window > 0) ap.tile_keys else small_ops.plan.globalDecodeChunk(total_pos, layer0.chunk).chunk)
        else
            layer0.chunk;
        const layer = ap.Layer{ .window = layer0.window, .ring = @intCast(cache.ring(v.cache_slot)), .chunk = chunk, .tau = layer0.tau };
        const stride = ap.slotsFor(layer, total_pos);
        if (stride > state.max_attention_stride) return error.Inkling2Partials;
        const attn_stride: u32 = if (m.pipes.nax != null) stride else state.max_attention_stride;
        const rr = ap.Rows{ .rows = @intCast(rows), .heads = state.heads, .kv_heads = state.kv_heads, .last_pos = @intCast(total_pos - 1), .streams = 1, .prompt = if (m.pipes.nax != null) (use_nax_prompt or rows > ap.split_rows) else false };
        const prep = ap.Prep{ .qk_clip = m.config.text.qk_clip, .rel_clip = m.config.text.rel_clip, .floor = @floatFromInt(m.config.text.log_floor), .alpha = m.config.text.log_alpha, .eps = m.config.text.eps };
        const meta = attention.RowMeta{
            .pos = a(at(s.pos, base * 4)),
            .seg_of = a(at(s.seg_of, base * 4)),
            .segs = a(at(s.segs, si * @sizeOf(ap.Seg))),
        };
        const kv = attention.Cache{ .k = a(cache.keys(v.cache_slot)), .v = a(cache.values(v.cache_slot)) };
        const w = &m.weights.layers[v.layer];
        if (m.pipes.nax) |*nax| {
            const lp = m.weight_plan.at(v.layer);
            inline for (.{ true, false }) |key| {
                const cs: usize = if (key) 0 else 1;
                const raw = if (key) at(s.k_raw, base * state.kv_width * 2) else at(s.v_raw, base * state.kv_width * 2);
                const out = if (key) at(s.k_conv, base * state.kv_width * 2) else at(s.v_conv, base * state.kv_width * 2);
                const normalized = if (lp.kind == .global) (if (key) at(s.k_norm, 0) else at(s.v_norm, 0)) else at(s.q_norm, 0);
                switch (if (key) w.attn.k_conv else w.attn.v_conv) {
                    .static => |weight| nax.encodeConvStaticFused(e, cache.history(v.cache_slot, cs), raw, r(weight), out, cache.staged(v.cache_slot, cs, 0), @intCast(rows), state.kv_width),
                    .dynamic => |d| nax.encodeConvDynamicFused(e, cache.history(v.cache_slot, cs), raw, at(normalized.buf, normalized.off + base * state.hidden * 2), r(d.static_w), r(d.projection), out, cache.staged(v.cache_slot, cs, 0), @intCast(rows), state.kv_width),
                }
            }
            e.barrier();
        } else {
            convStageKV(m, e, s, cache, v, base, rows);
            e.barrier();
            convRunKV(m, e, s, cache, v, base, rows);
            e.barrier();
        }
        attention.prep(&m.pipes.attention, e, rr, layer, prep, meta, .{ a(at(s.q_raw, base * state.query_width * 2)), a(at(s.k_conv, base * state.kv_width * 2)), a(at(s.v_conv, base * state.kv_width * 2)), a(at(s.rel_raw, base * state.rel_width * 2)) }, .{ a(r(w.attn.q_scale)), a(r(w.attn.rel_scale)) }, a(at(s.q_prep, base * state.query_width * 2)), a(at(s.rel_prep, base * state.rel_width * 2)), kv);
        e.barrier();
        const po = at(s.part_o, base * state.heads * state.max_attention_stride * ap.head_dim * 4);
        const pml = at(s.part_ml, base * state.heads * state.max_attention_stride * 8);
        if (use_gqa2) {
            const nax = &m.pipes.nax.?;
            var sub: usize = 0;
            while (sub < rows) {
                const cur = start + sub;
                const tier = if (layer0.window > 0) small_ops.plan.DecodeChunk{ .chunk = ap.tile_keys, .limit = std.math.maxInt(usize) } else small_ops.plan.globalDecodeChunk(cur + 1, layer0.chunk);
                const take = @min(rows - sub, tier.limit - cur);
                const sb = base + sub;
                const sl = ap.Layer{ .window = layer0.window, .ring = layer.ring, .chunk = tier.chunk, .tau = layer0.tau };
                const ss = ap.slotsFor(sl, cur + take);
                if (ss > state.max_attention_stride) return error.Inkling2Partials;
                const sr = ap.Rows{ .rows = @intCast(take), .heads = state.heads, .kv_heads = state.kv_heads, .last_pos = @intCast(cur + take - 1), .streams = 1, .prompt = false };
                const spo = at(po.buf, po.off + sub * state.heads * state.max_attention_stride * ap.head_dim * 4);
                const spml = at(pml.buf, pml.off + sub * state.heads * state.max_attention_stride * 8);
                const sm = attention.RowMeta{ .pos = a(at(s.pos, sb * 4)), .seg_of = a(at(s.seg_of, sb * 4)), .segs = meta.segs };
                nax.encodeAttnGqa2(e, sr, sl, ss, at(s.q_prep, sb * state.query_width * 2), cache.keys(v.cache_slot), cache.values(v.cache_slot), at(s.rel_prep, sb * state.rel_width * 2), r(w.attn.rel_projection), at(s.segs, si * @sizeOf(ap.Seg)), spo, spml, at(s.pos, sb * 4), at(s.seg_of, sb * 4));
                e.barrier();
                attention.mergeRaw(&m.pipes.attention, e, sr, sl, ss, 1, sm, a(spo), a(spml), a(at(s.sink, sb * state.heads * 2)), a(at(s.gate, sb * state.query_width * 2)), a(at(s.att, sb * state.query_width * 2)));
                sub += take;
            }
        } else if (use_prompt_nax_otf) {
            const nax = &m.pipes.nax.?;
            const need_merge = nax.encodePromptNaxOtf(e, rr, layer, stride, at(s.pos, base * 4), at(s.seg_of, base * 4), at(s.segs, si * @sizeOf(ap.Seg)), at(s.q_prep, base * state.query_width * 2), cache.keys(v.cache_slot), cache.values(v.cache_slot), at(s.rel_prep, base * state.rel_width * 2), r(w.attn.rel_projection), po, pml, at(s.sink, base * state.heads * 2), at(s.gate, base * state.query_width * 2), at(s.att, base * state.query_width * 2));
            if (need_merge) {
                e.barrier();
                attention.mergeRaw(&m.pipes.attention, e, rr, layer, stride, 1, meta, a(po), a(pml), a(at(s.sink, base * state.heads * 2)), a(at(s.gate, base * state.query_width * 2)), a(at(s.att, base * state.query_width * 2)));
            }
        } else {
            const slots: usize = if (m.pipes.nax == null or use_nax_prompt) 0 else seg.rows * state.heads * state.max_attention_stride;
            try attention.attend(&m.pipes.attention, e, rr, layer, attn_stride, slots, meta, a(at(s.q_prep, base * state.query_width * 2)), kv, a(at(s.rel_prep, base * state.rel_width * 2)), a(r(w.attn.rel_projection)), a(po), a(pml), a(at(s.sink, base * state.heads * 2)), a(at(s.gate, base * state.query_width * 2)), a(at(s.att, base * state.query_width * 2)));
        }
        e.barrier();
        base += rows;
    }
}

fn routedExperts(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, layer_idx: usize, rows: usize) !void {
    const exp = &m.weights.layers[layer_idx].experts;
    if (exp.shard_ids.len > 0) e.useResources(exp.shard_ids, mtl.ResourceUsage.read);
    const total_rows = rows * state.experts_per_token;
    const w13 = exl3_proj.Experts{
        .descriptors = .{ .buffer = exp.w13_descs, .offset = 0 },
        .count = exp.count,
        .k = state.hidden,
        .n = 2 * state.intermediate,
    };
    const w2 = exl3_proj.Experts{
        .descriptors = .{ .buffer = exp.w2_descs, .offset = 0 },
        .count = exp.count,
        .k = state.intermediate,
        .n = state.hidden,
    };
    if (m.pipes.nax) |*nax| if (exl3_proj.descriptorsAligned4(w13) and exl3_proj.descriptorsAligned4(w2)) {
        try nax.encodeRouted(&m.pipes.exl3, e, s, w13, w2, rows);
        return;
    };
    try exl3_proj.encodeIndexed(&m.pipes.exl3, e, w13, view(at(s.mlp_normed, 0)), view(at(s.gu_raw, 0)), view(at(s.exl3_scratch, 0)), .{
        .count = total_rows,
        .x_stride = state.hidden,
        .y_stride = 2 * state.intermediate,
        .output = .bf16,
        .routes = .{ .ids = view(at(s.route_ids, 0)), .repeat = state.experts_per_token },
    });
    e.barrier();
    glue.swiglu(&m.pipes.glue, e, at(s.gu_raw, 0), at(s.gu, 0), @intCast(total_rows), state.intermediate);
    e.barrier();
    try exl3_proj.encodeIndexed(&m.pipes.exl3, e, w2, view(at(s.gu, 0)), view(at(s.down, 0)), view(at(s.exl3_scratch, 0)), .{
        .count = total_rows,
        .x_stride = state.intermediate,
        .y_stride = state.hidden,
        .output = .bf16,
        .routes = .{ .ids = view(at(s.route_ids, 0)), .repeat = 1 },
    });
    e.barrier();
    glue.expertCombine(&m.pipes.glue, e, at(s.down, 0), at(s.route_weights, 0), at(s.mlp_out, 0), @intCast(rows), state.hidden);
}

fn qref(ref: Ref) small_q8_dense.Ref {
    return .{ .buf = ref.buf, .off = ref.off };
}

fn visit(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment, rows: usize, taps: ?state.Ref) !void {
    const lp = m.weight_plan.at(v.layer);
    if (taps) |to| {
        if (tapChannel(v.layer)) |ch| small_ops.captureTap(&m.pipes.small, e, at(s.p, 0), to, rows, ch);
    }
    const w = &m.weights.layers[v.layer];
    if (m.pipes.nax == null) {
        widen(m, e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
        e.barrier();
    }
    prepareAttentionInputs(m, e, s, v.layer, rows);
    e.barrier();
    const knorm = if (lp.kind == .global) at(s.k_norm, 0) else at(s.q_norm, 0);
    const vnorm = if (lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    if (m.q8_dense) |*q8| {
        q8.encodeDense6(e, v.layer, qref(at(s.q_norm, 0)), qref(knorm), qref(vnorm), qref(at(s.q_raw, 0)), qref(at(s.k_raw, 0)), qref(at(s.v_raw, 0)), qref(at(s.rel_raw, 0)), qref(at(s.sink, 0)), qref(at(s.gate, 0)), qref(at(s.exl3_scratch, 0)), @intCast(rows));
    } else if (m.pipes.nax) |*nax| {
        if (rows >= 128) {
            const r32: u32 = @intCast(rows);
            nax.encodeDensePrefill(e, at(s.q_norm, 0), r(w.attn.wq), at(s.q_raw, 0), r32, state.query_width, state.hidden);
            nax.encodeDensePrefill(e, knorm, r(w.attn.wk), at(s.k_raw, 0), r32, state.kv_width, state.hidden);
            nax.encodeDensePrefill(e, vnorm, r(w.attn.wv), at(s.v_raw, 0), r32, state.kv_width, state.hidden);
            nax.encodeDensePrefill(e, at(s.q_norm, 0), r(w.attn.wr), at(s.rel_raw, 0), r32, state.rel_width, state.hidden);
            nax.encodeDensePrefill(e, at(s.q_norm, 0), r(w.attn.sink), at(s.sink, 0), r32, state.heads, state.hidden);
            nax.encodeDensePrefill(e, at(s.q_norm, 0), r(w.attn.gate), at(s.gate, 0), r32, state.query_width, state.hidden);
        } else {
            try dense_units.encode6(&nax.dense, e, .{ .xq = at(s.q_norm, 0), .xk = knorm, .xv = vnorm, .wq = r(w.attn.wq), .wk = r(w.attn.wk), .wv = r(w.attn.wv), .wr = r(w.attn.wr), .ws = r(w.attn.sink), .wg = r(w.attn.gate), .yq = at(s.q_raw, 0), .yk = at(s.k_raw, 0), .yv = at(s.v_raw, 0), .yr = at(s.rel_raw, 0), .ys = at(s.sink, 0), .yg = at(s.gate, 0) }, .{ .rows = @intCast(rows), .k = state.hidden, .nq = state.query_width, .nk = state.kv_width, .nv = state.kv_width, .nr = state.rel_width, .ns = state.heads, .ng = state.query_width });
        }
    } else {
        project(m, e, w.attn.wq, at(s.q_norm, 0), at(s.q_raw, 0), rows);
        project(m, e, w.attn.wk, knorm, at(s.k_raw, 0), rows);
        project(m, e, w.attn.wv, vnorm, at(s.v_raw, 0), rows);
        project(m, e, w.attn.wr, at(s.q_norm, 0), at(s.rel_raw, 0), rows);
        project(m, e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
        project(m, e, w.attn.gate, at(s.q_norm, 0), at(s.gate, 0), rows);
    }
    e.barrier();
    try attendSegments(m, e, s, v, segments);
    if (m.q8_dense) |*q8| {
        q8.encodeWo(e, v.layer, qref(at(s.att, 0)), qref(at(s.attn_dense, 0)), qref(at(s.exl3_scratch, 0)), @intCast(rows));
    } else {
        project(m, e, w.attn.wo, at(s.att, 0), at(s.attn_dense, 0), rows);
    }
    e.barrier();
    var base: usize = 0;
    if (m.pipes.nax) |*nax| {
        for (segments) |seg| {
            nax.encodeConvStaticFused(e, seg.cache.history(v.cache_slot, 2), at(s.attn_dense, base * state.hidden * 2), r(w.attn_conv), at(s.attn_conv, base * state.hidden * 2), seg.cache.staged(v.cache_slot, 2, 0), @intCast(seg.rows), state.hidden);
            base += seg.rows;
        }
        e.barrier();
    } else {
        for (segments) |seg| {
            staticPostConvStage(m, e, seg.cache, v.cache_slot, 2, at(s.attn_dense, 0), base, seg.rows);
            base += seg.rows;
        }
        e.barrier();
        base = 0;
        for (segments) |seg| {
            staticPostConvRun(m, e, seg.cache, v.cache_slot, 2, w.attn_conv, at(s.attn_conv, 0), base, seg.rows);
            base += seg.rows;
        }
        e.barrier();
    }
    small_ops.attentionPartial(&m.pipes.small, e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.partial, 0), rows, if (lp.boundary) lp.blocks_in + 1 else 0);
    e.barrier();
    if (m.pipes.nax) |*nax| {
        nax.encodeArNorm(e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), r(w.mlp_norm), at(s.mlp_normed, 0), lp.mlp_sources, @intCast(rows));
    } else {
        small_ops.ar(&m.pipes.small, e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), lp.mlp_sources, 1, arBatch(rows));
        e.barrier();
        norm(m, e, at(s.mlp_ar, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
    }
    e.barrier();
    if (m.pipes.nax) |*nax| {
        nax.encodeRouter(e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.ar, 0), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
    } else {
        small_ops.router(&m.pipes.small, e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
    }
    e.barrier();
    try routedExperts(m, e, s, v.layer, rows);
    e.barrier();
    base = 0;
    if (m.pipes.nax) |*nax| {
        for (segments) |seg| {
            nax.encodeConvStaticFused(e, seg.cache.history(v.cache_slot, 3), at(s.mlp_out, base * state.hidden * 2), r(w.mlp_conv), at(s.mlp_conv, base * state.hidden * 2), seg.cache.staged(v.cache_slot, 3, 0), @intCast(seg.rows), state.hidden);
            base += seg.rows;
        }
        e.barrier();
    } else {
        for (segments) |seg| {
            staticPostConvStage(m, e, seg.cache, v.cache_slot, 3, at(s.mlp_out, 0), base, seg.rows);
            base += seg.rows;
        }
        e.barrier();
        base = 0;
        for (segments) |seg| {
            staticPostConvRun(m, e, seg.cache, v.cache_slot, 3, w.mlp_conv, at(s.mlp_conv, 0), base, seg.rows);
            base += seg.rows;
        }
        e.barrier();
    }
    if (m.pipes.nax) |*nax| {
        nax.encodeMlpPartialWiden(e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0), rows * state.hidden);
    } else {
        runtime(m, e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, rows * state.hidden);
    }
    e.barrier();
}

fn commitFullHistories(m: *const Model, e: mtl.ComputeEncoder, segments: []const Segment) void {
    for (segments) |seg| for (0..seg.cache.slots) |slot| for (0..state.conv_states) |cs| {
        copyBf16(m, e, seg.cache.staged(slot, cs, seg.rows), seg.cache.history(slot, cs), 3 * state.convWidth(cs));
    };
}

pub fn run(m: *const Model, s: *state.Scratch, cache: *state.Cache, ids: []const u32, options: Options) !void {
    return runShared(m, s, &.{.{ .cache = cache, .rows = ids.len }}, ids, options);
}

pub fn runShared(m: *const Model, s: *state.Scratch, segments: []const Segment, ids: []const u32, options: Options) !void {
    const rows = ids.len;
    if (rows == 0 or rows > s.rows or segments.len == 0 or segments.len > state.max_segments or (!options.all and segments.len != 1) or (options.all and s.rows > state.batch_rows and rows > 1)) return error.Inkling2RowsExceeded;
    var total: usize = 0;
    for (segments) |seg| {
        if (seg.rows == 0 or seg.rows > seg.cache.max_chunk_rows or seg.cache.len + seg.rows > seg.cache.capacity) return error.Inkling2ContextFull;
        if (seg.rows > state.window_rows and seg.cache.pending != null) return error.Inkling2CacheTransaction;
        if (seg.cache.pending) |pending| if (pending != seg.rows) return error.Inkling2CacheTransaction;
        total = std.math.add(usize, total, seg.rows) catch return error.Inkling2Segments;
    }
    if (total != rows) return error.Inkling2Segments;
    if (options.ids == null) {
        for (ids) |id| if (id >= m.config.text.vocab) return error.Inkling2Token;
        @memcpy(s.ids.slice(u32, rows), ids);
    }
    if (options.images.len > 0) {
        if (options.ids != null) return error.Inkling2ImageRows;
        for (options.images) |im| {
            const end = std.math.add(usize, im.row, im.rows) catch return error.Inkling2ImageRows;
            if (im.rows == 0 or end > rows or im.off > im.buf.length() or im.rows * state.hidden * 2 > im.buf.length() - im.off) return error.Inkling2ImageRows;
            for (ids[im.row..end]) |id| if (id != m.config.image_token) return error.Inkling2ImageRows;
        }
    }
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        for (0..seg.rows) |i| {
            s.pos.slice(i32, rows)[base + i] = @intCast(seg.cache.len + i);
            s.seg_of.slice(i32, rows)[base + i] = 0;
        }
        s.segs.slice(ap.Seg, state.max_segments)[si] = .{ .row0 = 0, .n = @intCast(seg.rows), .p0 = @intCast(seg.cache.len), .off = 0 };
        base += seg.rows;
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const trace = options.flight == null;
    if (trace) m.queue.roundBegin(if (rows <= 8) "small_decode" else if (rows >= 256) "small_prompt" else "small_batch");
    defer if (trace) m.queue.roundEnd();
    const cb = m.queue.commandBuffer();
    const e = cb.compute(if (m.pipes.nax != null) .concurrent else .serial);
    small_ops.embedNorm(&m.pipes.small, e, options.ids orelse at(s.ids, 0), r(m.weights.embed), r(m.weights.embed_norm), at(s.p, 0), @intCast(rows));
    e.barrier();
    if (options.images.len > 0) {
        for (options.images) |im| copyBf16(m, e, at(im.buf, im.off), at(s.p, im.row * state.hidden * 2), im.rows * state.hidden);
        e.barrier();
    }
    if (m.pipes.nax != null) {
        widen(m, e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
        e.barrier();
    }
    for (m.weight_plan.visits[0..m.weight_plan.n_visits]) |*v| try visit(m, e, s, v, segments, rows, options.taps);
    if (m.pipes.nax == null) {
        widen(m, e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
        e.barrier();
    }
    const final = finalPlan(rows, options.all, options.taps != null);
    const first: usize = if (final.work_rows == rows) 0 else rows - 1;
    if (m.pipes.nax) |*nax| {
        nax.encodeArNorm(e, at(s.blocks, first * state.block_slots * state.hidden * 2), row(s.partial, first, state.hidden * 4), r(m.weights.output_query), r(m.weights.norm), at(s.mlp_normed, 0), m.weight_plan.final_sources, @intCast(final.work_rows));
    } else {
        small_ops.ar(&m.pipes.small, e, at(s.blocks, first * state.block_slots * state.hidden * 2), row(s.partial, first, state.hidden * 4), r(m.weights.output_query), at(s.mlp_ar, 0), m.weight_plan.final_sources, 1, arBatch(final.work_rows));
        e.barrier();
        norm(m, e, at(s.mlp_ar, 0), m.weights.norm, at(s.mlp_normed, 0), final.work_rows);
    }
    e.barrier();
    if (options.taps) |to| small_ops.captureTap(&m.pipes.small, e, at(s.mlp_normed, 0), to, final.capture_rows, state.feature_taps - 1);
    const logits = if (options.all) at(s.logits_all, 0) else at(segments[0].cache.logits, 0);
    if (m.q8_dense) |*q8| {
        q8.encodeLogits(e, qref(at(s.mlp_normed, final.logits_row * state.hidden * 2)), qref(logits), @intCast(final.logits_rows), m.config.text.unpadded_vocab);
    } else if (m.pipes.nax) |*nax| {
        nax.encodeLogits(e, at(s.mlp_normed, final.logits_row * state.hidden * 2), r(m.weights.unembed), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
    } else {
        small_ops.logits(&m.pipes.small, e, at(s.mlp_normed, final.logits_row * state.hidden * 2), r(m.weights.unembed), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
    }
    commitFullHistories(m, e, segments);
    e.end();
    cb.commit();
    if (options.flight) |flight| {
        flight.* = cb.retain();
        return;
    }
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_small forward: {s}", .{msg});
        return error.GpuFailed;
    }
}
