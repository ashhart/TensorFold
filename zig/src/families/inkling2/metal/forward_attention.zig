//! Current attention and convolution routes, staged for independent launches between producer barriers.
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const tree = @import("tree.zig");
const conv = @import("forward_conv.zig");
const state = @import("state.zig");
const Model = @import("model.zig").Model;
const Ref = state.Ref;
const copyBf16 = @import("forward_dispatch.zig").copyBf16;
fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}
fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}
fn a(x: Ref) attention.Ref {
    return .{ .buf = x.buf, .off = x.off };
}

pub fn fusedConv(segments: anytype, meta: anytype) bool {
    _ = segments;
    for (meta) |m| if (m.is_tree) return false;
    return true;
}

pub fn postConv(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: anytype, meta: anytype, slot: usize, cs: usize, raw: Ref, weight: ck.Tensor, out: Ref) void {
    if (fusedConv(segments, meta)) return conv.postConv(m, e, s, segments, slot, cs, raw, weight, out);
    var base: usize = 0;
    for (segments, meta) |seg, sm| {
        staticPostConv(m, e, s, seg.cache, slot, cs, raw, weight, out, base, seg.rows, sm.is_tree);
        base += seg.rows;
    }
    e.barrier();
}

/// A segment wider than a window stages in the scratch, a narrower one in its cache (`runShared` keeps it alone).
pub fn staged(s: *const state.Scratch, cache: *const state.Cache, rows: usize, slot: usize, cs: usize, rows_before: usize) Ref {
    return if (rows > state.window_rows) s.staged(slot, cs, rows_before) else cache.staged(slot, cs, rows_before);
}

fn stageConvInput(m: *const Model, e: mtl.ComputeEncoder, s: *const state.Scratch, cache: *state.Cache, slot: usize, conv_state: usize, raw: Ref, base: usize, rows: usize) Ref {
    const channels = state.convWidth(conv_state);
    const taps = staged(s, cache, rows, slot, conv_state, 0);
    copyBf16(m, e, cache.history(slot, conv_state), taps, 3 * channels);
    copyBf16(m, e, at(raw.buf, raw.off + base * channels * 2), staged(s, cache, rows, slot, conv_state, 3), rows * channels);
    return taps;
}

pub fn staticPostConv(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, slot: usize, conv_state: usize, raw: Ref, weight: ck.Tensor, out: Ref, base: usize, rows: usize, is_tree: bool) void {
    const channels = state.convWidth(conv_state);
    const taps = stageConvInput(m, e, s, cache, slot, conv_state, raw, base, rows);
    e.barrier();
    if (is_tree) {
        tree.convStatic(&m.tree, e, taps, r(weight), at(s.conv_src, base * 4 * 4), at(out.buf, out.off + base * channels * 2), @intCast(rows), @intCast(channels));
    } else {
        glue.convStaticDirect(&m.glue, e, cache.history(slot, conv_state), at(raw.buf, raw.off + base * channels * 2), r(weight), at(out.buf, out.off + base * channels * 2), @intCast(rows), @intCast(channels));
    }
}
pub fn convInputsForAttention(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize, is_tree: bool) void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    const k_taps = stageConvInput(m, e, s, cache, v.cache_slot, 0, at(s.k_raw, 0), base, rows);
    const v_taps = stageConvInput(m, e, s, cache, v.cache_slot, 1, at(s.v_raw, 0), base, rows);
    e.barrier();
    const k_out = at(s.k_conv, base * state.kv_width * 2);
    const v_out = at(s.v_conv, base * state.kv_width * 2);
    const k_in = at(s.k_norm, base * state.hidden * 2);
    const v_norm = if (v.hasMessages() or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    const v_in = at(v_norm.buf, v_norm.off + base * state.hidden * 2);
    if (is_tree) {
        const src = at(s.conv_src, base * 4 * 4);
        switch (w.attn.k_conv) {
            .static => |kw| tree.convStatic(&m.tree, e, k_taps, r(kw), src, k_out, @intCast(rows), state.kv_width),
            .dynamic => |kd| tree.convDynamic(&m.tree, e, k_taps, k_in, r(kd.static_w), r(kd.projection), src, k_out, @intCast(rows), state.kv_width),
        }
        switch (w.attn.v_conv) {
            .static => |vw| tree.convStatic(&m.tree, e, v_taps, r(vw), src, v_out, @intCast(rows), state.kv_width),
            .dynamic => |vd| tree.convDynamic(&m.tree, e, v_taps, v_in, r(vd.static_w), r(vd.projection), src, v_out, @intCast(rows), state.kv_width),
        }
        return;
    }
    switch (w.attn.k_conv) {
        .static => |kw| glue.convStaticDirect(&m.glue, e, cache.history(v.cache_slot, 0), at(s.k_raw, base * state.kv_width * 2), r(kw), k_out, @intCast(rows), state.kv_width),
        .dynamic => |kd| glue.convDynamicDirect(&m.glue, e, cache.history(v.cache_slot, 0), at(s.k_raw, base * state.kv_width * 2), k_in, r(kd.static_w), r(kd.projection), k_out, @intCast(rows), state.kv_width),
    }
    switch (w.attn.v_conv) {
        .static => |vw| glue.convStaticDirect(&m.glue, e, cache.history(v.cache_slot, 1), at(s.v_raw, base * state.kv_width * 2), r(vw), v_out, @intCast(rows), state.kv_width),
        .dynamic => |vd| glue.convDynamicDirect(&m.glue, e, cache.history(v.cache_slot, 1), at(s.v_raw, base * state.kv_width * 2), v_in, r(vd.static_w), r(vd.projection), v_out, @intCast(rows), state.kv_width),
    }
}

/// Only a lone global prompt can reach this path, so every binding starts at the first row.
noinline fn widePrompt(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, pipe: mtl.Pipeline, launch: attention.depth.Plan, rows: ap.Rows, layer: ap.Layer, cfg: ap.Prep, meta: attention.RowMeta, kv: attention.Cache, proj: attention.Ref, scales: [2]attention.Ref) void {
    const q = a(at(s.q_prep, 0));
    const rel = a(at(s.rel_prep, 0));
    attention.prep(&m.attention, e, rows, layer, cfg, meta, .{ a(at(s.q_raw, 0)), a(at(s.k_conv, 0)), a(at(s.v_conv, 0)), a(at(s.rel_raw, 0)) }, scales, q, rel, kv);
    e.barrier();
    @import("explain.zig").reportWidePrompt(launch, rows.rows);
    const pipes = .{ .depth_raw = pipe, .depth_fold = m.attention.depth_fold, .merge = m.attention.merge };
    attention.encodeDepth(&pipes, e, rows, layer, launch, meta, q, kv, rel, proj, a(at(s.part_o, 0)), a(at(s.part_ml, 0)), a(at(s.sink, 0)), a(at(s.gate, 0)), a(at(s.att, 0)));
    e.barrier();
}

pub fn attendEach(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: anytype, seg_meta: anytype, specs: []const ap.BatchedSegSpec, prep_cfg: ap.Prep, proj_ref: attention.Ref, scale_refs: [2]attention.Ref, meta_override: ?attention.RowMeta, decode: bool, original: bool, prompt: ?*const @import("forward.zig").Prompt) !void {
    var launches: [state.max_segments]ap.Launch = undefined;
    var depths: [state.max_segments]bool = @splat(false); // segments main's depth kernel serves whole
    var tree_launches: [state.max_segments]ap.TreeLaunch = undefined;
    var layers: [state.max_segments]ap.Layer = undefined;
    var rrs: [state.max_segments]ap.Rows = undefined;
    var strides: [state.max_segments]usize = undefined;
    var metas: [state.max_segments]attention.RowMeta = undefined;
    var kvs: [state.max_segments]attention.Cache = undefined;
    var bases: [state.max_segments]usize = undefined;
    var starts: [state.max_segments]u32 = undefined;
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        const rows = seg.rows;
        const cache = seg.cache;
        const layer0 = cache.attentionLayer(&m.weight_plan, v.cache_slot, rows);
        bases[si] = base;
        starts[si] = @intCast(cache.len);
        layers[si] = layer0;
        rrs[si] = .{ .rows = @intCast(rows), .heads = 24, .kv_heads = 8, .last_pos = specs[si].last_pos, .streams = 1 };
        metas[si] = meta_override orelse attention.RowMeta{
            .pos = a(at(s.pos, base * 4)),
            .seg_of = a(at(s.seg_of, base * 4)),
            .segs = a(at(s.segs, 0)),
            .prompt_segs = a(at(s.segs, si * @sizeOf(ap.Seg))),
        };
        kvs[si] = .{ .k = a(cache.keys(v.cache_slot)), .v = a(cache.values(v.cache_slot)) };
        if (prompt != null and m.attention.units and m.experts.units != null and !seg_meta[si].is_tree) {
            if (layer0.window > 0) {
                layers[si].chunk = ap.tile_keys;
                rrs[si].prompt = true;
            } else if (prompt.?.wide_raw) |pipe| {
                const req = attention.depth.Request{ .decode = decode, .pending_rows = cache.pending, .original = original, .segments = segments.len };
                const stride = ap.slotsFor(layer0, @as(usize, specs[si].last_pos) + 1);
                if (attention.depth.selectPrompt(req, true, true, rrs[si], layer0, stride, state.max_attention_stride)) |launch| {
                    return widePrompt(m, e, s, pipe, launch, rrs[si], layer0, prep_cfg, metas[si], kvs[si], proj_ref, scale_refs);
                }
            }
        }
        base += rows;
    }
    for (seg_meta, 0..) |sm, si| {
        const b = bases[si];
        const raw_refs = [4]attention.Ref{ a(at(s.q_raw, b * state.query_width * 2)), a(at(s.k_conv, b * state.kv_width * 2)), a(at(s.v_conv, b * state.kv_width * 2)), a(at(s.rel_raw, b * state.rel_width * 2)) };
        const q_ref = a(at(s.q_prep, b * state.query_width * 2));
        const rel_ref = a(at(s.rel_prep, b * state.rel_width * 2));
        if (sm.is_tree) {
            attention.prepTree(&m.attention, e, rrs[si], layers[si], prep_cfg, metas[si], raw_refs, scale_refs, q_ref, rel_ref, kvs[si]);
        } else {
            strides[si] = ap.slotsFor(layers[si], @as(usize, specs[si].last_pos) + 1);
            if (strides[si] > state.max_attention_stride) return error.Inkling2Partials;
            attention.prep(&m.attention, e, rrs[si], layers[si], prep_cfg, metas[si], raw_refs, scale_refs, q_ref, rel_ref, kvs[si]);
        }
    }
    e.barrier();
    var ran_prefix = false;
    for (seg_meta, 0..) |sm, si| {
        if (!sm.is_tree) continue;
        const b = bases[si];
        tree_launches[si] = try ap.attendTree(rrs[si], layers[si], state.max_attention_stride, starts[si]);
        @import("explain.zig").reportTree(tree_launches[si], rrs[si].rows); // main's TF_EXPLAIN line, as attendTree reports
        if (attention.treePrefix(&m.attention, e, tree_launches[si], rrs[si], layers[si], metas[si], a(at(s.q_prep, b * state.query_width * 2)), kvs[si], a(at(s.rel_prep, b * state.rel_width * 2)), proj_ref, a(at(s.part_o, b * 24 * state.max_attention_stride * ap.head_dim * 4)), a(at(s.part_ml, b * 24 * state.max_attention_stride * 8)), a(at(s.tree_tail_o, b * 2 * 24 * ap.head_dim * 4)), a(at(s.tree_tail_ml, b * 24 * 16)))) {
            ran_prefix = true;
        }
    }
    if (ran_prefix) e.barrier();
    for (seg_meta, 0..) |sm, si| {
        const b = bases[si];
        const q_ref = a(at(s.q_prep, b * state.query_width * 2));
        const rel_ref = a(at(s.rel_prep, b * state.rel_width * 2));
        const po_ref = a(at(s.part_o, b * 24 * state.max_attention_stride * ap.head_dim * 4));
        const pml_ref = a(at(s.part_ml, b * 24 * state.max_attention_stride * 8));
        if (sm.is_tree) {
            attention.treePartials(&m.attention, e, tree_launches[si], rrs[si], layers[si], metas[si], a(at(s.tree_paths, b * state.window_rows * 4)), a(at(s.tree_tail_o, b * 2 * 24 * ap.head_dim * 4)), a(at(s.tree_tail_ml, b * 24 * 16)), q_ref, kvs[si], rel_ref, proj_ref, po_ref, pml_ref);
        } else {
            const sink_ref = a(at(s.sink, b * 24 * 2));
            const gate_ref = a(at(s.gate, b * state.query_width * 2));
            const att_ref = a(at(s.att, b * state.query_width * 2));
            // main's depth path, as attendSegments takes it: raw states, fold and merge in one call, so no merge below
            depths[si] = attention.attendDepth(&m.attention, e, .{ .decode = decode, .pending_rows = segments[si].cache.pending, .original = original, .segments = segments.len }, rrs[si], layers[si], @intCast(strides[si]), s.depthStride(segments[si].cache.capacity), metas[si], q_ref, kvs[si], rel_ref, proj_ref, po_ref, pml_ref, sink_ref, gate_ref, att_ref);
            if (!depths[si]) launches[si] = try attention.partialsReusable(&m.attention, e, rrs[si], layers[si], @intCast(strides[si]), 0, metas[si], q_ref, kvs[si], rel_ref, proj_ref, po_ref, pml_ref, m.relbias_min, segments.len, false, decode, a(at(s.rel_bias, 0)));
        }
    }
    e.barrier();
    for (seg_meta, 0..) |sm, si| {
        if (depths[si]) continue;
        const b = bases[si];
        const partials_rh = if (sm.is_tree) tree_launches[si].partials_rh else launches[si].partials_rh;
        const subs = if (sm.is_tree) @as(u32, 1) else launches[si].subs;
        attention.mergeRaw(&m.attention, e, rrs[si], layers[si], partials_rh, subs, metas[si], a(at(s.part_o, b * 24 * state.max_attention_stride * ap.head_dim * 4)), a(at(s.part_ml, b * 24 * state.max_attention_stride * 8)), a(at(s.sink, b * 24 * 2)), a(at(s.gate, b * state.query_width * 2)), a(at(s.att, b * state.query_width * 2)));
    }
    e.barrier();
}
