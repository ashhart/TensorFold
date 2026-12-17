//! A layer's CSA2 attention for one launch's rows, in model.py's order: q and window KV, compressor, indexer, output.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const scratch = @import("scratch.zig");
const pipelines = @import("pipelines.zig");
const indexer = @import("indexer.zig");
const segs_ = @import("segs.zig");
const each = @import("attn_segs.zig");
const kv = @import("kv.zig");

const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const Meta = scratch.Meta;
const g = pipelines.glue;
const cp = pipelines.compress;
const f = pipelines.fused;
const attn = pipelines.attn;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;

/// hn and hq [rows][hidden] to aout [rows][hidden]: q, window key, compressor and indexer in barrier-separated waves.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    _ = try encodeWithPost(x, e, w, null, null);
}

/// Same as `encode`, optionally fusing `wo_b` postnorm and hiding `mix_a` finish behind `wq_b`.
pub fn encodeWithPost(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, post: ?pipelines.exl3.PostNorm, mix_a: ?f.Mix) !bool {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const l = w.layer;
    const D = c.head_dim;
    const pos = x.meta(Meta.pos);
    const table = x.table(l);
    const ratio = c.compressRatio(l);
    const kv_src = ratio > 0 and c.isKvSource(l);
    const ix_src = ratio > 0 and c.isIndexSource(l);
    var buf: [pipelines.max_rows]Ctx = undefined;
    const segs = x.parts(&buf);
    // rows of several slots: each slot-bound stage is one dispatch over the layer's slot table
    const tab: ?Ref = if (segs_.many(x)) try segs_.table(x, l) else null;
    // every reader of hq and hn: wq_a, wkv, the compressor's linears, the index weights
    if (w.x3) |*m| {
        if (batchable(x) and (!kv_src or (m.m.comp_wkv != null and (ratio == 1 or m.m.comp_wgate != null)))) {
            var wave: [4]ctx_.Ctx.Wave = undefined;
            var wn: usize = 0;
            wave[wn] = .{ .m = m.m.wq_a, .in = s.hq, .out = s.qa };
            wn += 1;
            wave[wn] = .{ .m = m.m.wkv, .in = s.hq, .out = s.kv };
            wn += 1;
            if (kv_src) {
                const cw = m.m.comp_wkv.?;
                if (ratio == 1) {
                    wave[wn] = .{ .m = cw, .in = s.hn, .out = s.lat };
                    wn += 1;
                } else {
                    wave[wn] = .{ .m = cw, .in = s.hn, .out = s.cf, .f32_out = true };
                    wn += 1;
                    wave[wn] = .{ .m = m.m.comp_wgate.?, .in = s.hn, .out = s.cg, .f32_out = true };
                    wn += 1;
                }
            }
            try x.x3ProjWaveBatch(e, wave[0..wn], false);
            if (ix_src) try g.mv(gp, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false);
            e.barrier();
        } else {
            // Launch ix_wp first so it overlaps with x3Wave's Wave 1 (x3Wave ends with a barrier).
            if (ix_src) try g.mv(gp, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false);
            var wave: [4]pipelines.exl3.WaveItem = undefined;
            var wn: usize = 0;
            wave[wn] = .{ .m = m.m.wq_a, .in = s.hq, .out = s.qa };
            wn += 1;
            wave[wn] = .{ .m = m.m.wkv, .in = s.hq, .out = s.kv };
            wn += 1;
            if (kv_src) {
                const cw = m.m.comp_wkv orelse return error.MissingProjection;
                if (ratio == 1) {
                    wave[wn] = .{ .m = cw, .in = s.hn, .out = s.lat };
                    wn += 1;
                } else {
                    wave[wn] = .{ .m = cw, .in = s.hn, .out = s.cf, .f32_out = true };
                    wn += 1;
                    wave[wn] = .{ .m = m.m.comp_wgate orelse return error.MissingProjection, .in = s.hn, .out = s.cg, .f32_out = true };
                    wn += 1;
                }
            }
            try x.x3Wave(e, wave[0..wn]);
        }
    } else {
        try x.linWave(e, s.hq, w, .wq_a, s.qa);
        try x.linWave(e, s.hq, w, .wkv, s.kv);
        if (kv_src) try compressIn(x, e, w, ratio);
        if (ix_src) try g.mv(gp, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false);
        e.barrier();
    }
    // q_norm (optionally fused with wq_b/ix_wq_b rotate_in); the window key into the ring; the ratio-2 pool
    var normq_plan: ?pipelines.exl3.NormqPlan = null;
    if (w.x3) |*m| {
        if (x.p.x3) |*xp| {
            if (xp.fast_decode == null and xp.fast != null and xp.nax != null) {
                const ix_m = if (ix_src) (m.m.ix_wq_b orelse return error.MissingProjection) else null;
                normq_plan = try pipelines.exl3.tryNormqRotInNoBarrier(&xp.fast.?, &xp.nax_map, e, s.qa, w.q_norm, s.qr, s.qrq, m.m.wq_b, ix_m, R, c.eps, s.x3);
            }
        }
    }
    if (normq_plan == null) {
        try f.normq(&x.p.fused, e, cv(f.Ref, s.qa), cv(f.Ref, w.q_norm), cv(f.Ref, s.qr), cv(f.Ref, s.qrq), R, c.q_lora, c.eps);
    }
    if (tab) |t| try each.kv(x, e, w, t) else for (segs) |*px| {
        const region = &px.slot.regions[l];
        const k: f.Kv = .{
            .kv = cv(f.Ref, px.row(s.kv, D * 2)),
            .w = cv(f.Ref, w.kv_norm),
            .kvn = cv(f.Ref, px.row(s.kvn, D * 2)),
            .kvr = cv(f.Ref, px.row(s.kvr, D * 2)),
            .kvq = cv(f.Ref, px.row(s.kvq, D * 2)),
            .ring = .{ .buf = region.window },
            .pos = cv(f.Ref, px.meta(Meta.pos)),
            .table = cv(f.Ref, table),
            .dest = cv(f.Ref, px.metaRow(Meta.wdest, 2)),
            .reps = 2,
        };
        try f.kv(&x.p.fused, e, k, px.rows, D, c.eps);
    }
    if (kv_src and ratio != 1) {
        if (tab) |t| each.pool(x, e, t) else pool(x, e, w, segs);
    }
    e.barrier();
    // wq_b and the index queries' wq_b on the q latent; the compressed latent's norm; deferred attention hc mixFinish
    var rope_done = false;
    if (normq_plan) |np| {
        if (mix_a) |ma| f.mixFinish(&x.p.fused, e, ma, R);
        if (kv_src) g.rmsnorm(gp, e, s.lat, w.comp_norm.?, s.latn, R, D, c.eps);
        const xp = &x.p.x3.?;
        const ro: pipelines.exl3.RopeOut = .{
            .pos = pos,
            .table = table,
            .head_dim = D,
            .ix_head_dim = c.index_dim,
            .positions = @intCast(x.tables.positions),
        };
        rope_done = try pipelines.exl3.finishNormqWqbNax(&xp.fast.?, &xp.nax.?, e, np, s.q, s.qrope, if (ix_src) s.ixq else null, if (ix_src) s.ixqr else null, ro, R, s.x3);
    } else if (w.x3 != null and ix_src and !batchable(x)) {
        // Overlap compressed latent norm + mixFinish with wq_b Wave 1 (x3Wave ends with a barrier).
        if (mix_a) |ma| f.mixFinish(&x.p.fused, e, ma, R);
        if (kv_src) g.rmsnorm(gp, e, s.lat, w.comp_norm.?, s.latn, R, D, c.eps);
        const m = &w.x3.?;
        const wave = [_]pipelines.exl3.WaveItem{
            .{ .m = m.m.wq_b, .in = s.qrq, .out = s.q },
            .{ .m = m.m.ix_wq_b orelse return error.MissingProjection, .in = s.qrq, .out = s.ixq },
        };
        try x.x3Wave(e, &wave);
    } else if (w.x3 != null and !batchable(x)) {
        if (mix_a) |ma| f.mixFinish(&x.p.fused, e, ma, R);
        if (kv_src) g.rmsnorm(gp, e, s.lat, w.comp_norm.?, s.latn, R, D, c.eps);
        try x.lin(e, s.qrq, w, .wq_b, s.q);
    } else {
        if (mix_a) |ma| f.mixFinish(&x.p.fused, e, ma, R);
        try x.linWave(e, s.qrq, w, .wq_b, s.q);
        if (ix_src) try x.linWave(e, s.qrq, w, .ix_wq_b, s.ixq);
        if (kv_src) g.rmsnorm(gp, e, s.lat, w.comp_norm.?, s.latn, R, D, c.eps);
        e.barrier();
    }
    // RoPE on each head's last 64 dims, the index queries' RoPE; the latent's index key and its RoPE
    if (!rope_done) {
        try g.rope(gp, e, s.q, s.qrope, pos, table, R, c.heads, D, @intCast(x.tables.positions));
        if (ix_src) try g.rope(gp, e, s.ixq, s.ixqr, pos, table, R, c.index_heads, c.index_dim, @intCast(x.tables.positions));
    }
    const cpos = x.byRatio(Meta.cpos, if (ratio > 0) ratio else 1);
    if (kv_src) {
        try g.rope(gp, e, s.latn, s.latr, cpos, table, R, 1, D, @intCast(x.tables.positions));
        if (w.x3) |*m| if (m.m.ix_wk) |ix_wk_m| {
            // Overlap ix_wk (3-stage EXL3 proj) with fp4pack(ixqr) and fp4rt(latr) once RoPE finishes.
            e.barrier();
            if (ix_src) {
                const qdim = c.index_heads * c.index_dim;
                cp.fp4pack(&x.p.compress, e, s.ixqr, s.ixqc, s.ixqs, R, .{ .blocks = qdim / 32, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 });
            }
            if (tab) |t| each.roundTrip(x, e, ratio, t) else for (segs) |*px| {
                cp.fp4rt(&x.p.compress, e, px.row(s.latr, D * 2), kv.poolRef(&px.slot.regions[l]), px.byRatio(Meta.dest, ratio), px.rows, D);
            }
            try x.x3Proj(e, ix_wk_m, s.latn, s.ik, false);
            g.rmsnorm(gp, e, s.ik, w.ix_k_norm.?, s.ikn, R, c.index_dim, c.eps);
            e.barrier();
            try g.rope(gp, e, s.ikn, s.ikr, cpos, table, R, 1, c.index_dim, @intCast(x.tables.positions));
            e.barrier();
            if (tab) |t| each.pack(x, e, ratio, t) else for (segs) |*px| {
                const keys = kv.keysRef(&px.slot.regions[l]);
                const p: cp.Pack = .{ .blocks = c.index_dim / 32, .in_stride = c.index_dim, .code_row = 68, .scale_row = 68, .scale_off = c.index_dim / 2, .dest = px.byRatio(Meta.dest, ratio) };
                cp.fp4pack(&x.p.compress, e, px.row(s.ikr, c.index_dim * 2), keys, keys, px.rows, p);
            }
            e.barrier();
        } else {
            try g.mv(gp, e, s.latn, w.ix_wk orelse return error.MissingProjection, s.ik, R, D, c.index_dim, false);
            e.barrier();
            if (ix_src) {
                const qdim = c.index_heads * c.index_dim;
                cp.fp4pack(&x.p.compress, e, s.ixqr, s.ixqc, s.ixqs, R, .{ .blocks = qdim / 32, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 });
            }
            g.rmsnorm(gp, e, s.ik, w.ix_k_norm.?, s.ikn, R, c.index_dim, c.eps);
            if (tab) |t| each.roundTrip(x, e, ratio, t) else for (segs) |*px| {
                cp.fp4rt(&x.p.compress, e, px.row(s.latr, D * 2), kv.poolRef(&px.slot.regions[l]), px.byRatio(Meta.dest, ratio), px.rows, D);
            }
            e.barrier();
            try g.rope(gp, e, s.ikn, s.ikr, cpos, table, R, 1, c.index_dim, @intCast(x.tables.positions));
            e.barrier();
            if (tab) |t| each.pack(x, e, ratio, t) else for (segs) |*px| {
                const keys = kv.keysRef(&px.slot.regions[l]);
                const p: cp.Pack = .{ .blocks = c.index_dim / 32, .in_stride = c.index_dim, .code_row = 68, .scale_row = 68, .scale_off = c.index_dim / 2, .dest = px.byRatio(Meta.dest, ratio) };
                cp.fp4pack(&x.p.compress, e, px.row(s.ikr, c.index_dim * 2), keys, keys, px.rows, p);
            }
            e.barrier();
        } else {
            try g.mv(gp, e, s.latn, w.ix_wk.?, s.ik, R, D, c.index_dim, false);
            e.barrier();
            if (ix_src) {
                const qdim = c.index_heads * c.index_dim;
                cp.fp4pack(&x.p.compress, e, s.ixqr, s.ixqc, s.ixqs, R, .{ .blocks = qdim / 32, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 });
            }
            g.rmsnorm(gp, e, s.ik, w.ix_k_norm.?, s.ikn, R, c.index_dim, c.eps);
            if (tab) |t| each.roundTrip(x, e, ratio, t) else for (segs) |*px| {
                cp.fp4rt(&x.p.compress, e, px.row(s.latr, D * 2), kv.poolRef(&px.slot.regions[l]), px.byRatio(Meta.dest, ratio), px.rows, D);
            }
            e.barrier();
            try g.rope(gp, e, s.ikn, s.ikr, cpos, table, R, 1, c.index_dim, @intCast(x.tables.positions));
            e.barrier();
            if (tab) |t| each.pack(x, e, ratio, t) else for (segs) |*px| {
                const keys = kv.keysRef(&px.slot.regions[l]);
                const p: cp.Pack = .{ .blocks = c.index_dim / 32, .in_stride = c.index_dim, .code_row = 68, .scale_row = 68, .scale_off = c.index_dim / 2, .dest = px.byRatio(Meta.dest, ratio) };
                cp.fp4pack(&x.p.compress, e, px.row(s.ikr, c.index_dim * 2), keys, keys, px.rows, p);
            }
            e.barrier();
        }
    } else {
        if (!rope_done) e.barrier();
        if (ix_src) {
            const qdim = c.index_heads * c.index_dim;
            cp.fp4pack(&x.p.compress, e, s.ixqr, s.ixqc, s.ixqs, R, .{ .blocks = qdim / 32, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 });
            e.barrier();
        }
    }
    if (ix_src) try indexer.select(x, e, w, ratio, tab);
    // sparse attention over the window and the selected compressed rows, each slot's rows over its own state
    if (tab) |t| try each.attend(x, e, w, ratio, t) else for (segs, 0..) |*px, si| {
        const region = &px.slot.regions[l];
        const src = px.slot.source(c, l);
        const b: attn.Bind = .{
            .q = cv(attn.Ref, px.row(s.qrope, c.heads * D * 2)),
            .w = .{ .buf = region.window },
            .c = cv(attn.Ref, if (src) |r| kv.poolRef(r) else whole(region.window)),
            .i = cv(attn.Ref, px.row(s.sel, attn.max_selected * 4)),
            .m = cv(attn.Ref, px.metaRow(if (ratio > 0) Meta.attn_comp else Meta.attn_swa, 8)),
            .sk = cv(attn.Ref, w.sink),
            .cs = cv(attn.Ref, table),
            .o = cv(attn.Ref, px.row(s.o, c.heads * D * 2)),
        };
        const call: attn.Call = .{ .rows = px.rows, .heads = c.heads, .out = .bf16 };
        if (x.p.attn.sgmm_pipes) |*sp| {
            const max_keys: u32 = if (ratio == 0) 0 else @max(px.keys(ratio), 1);
            if (si > 0 and attn.sgmm.splitsOf(px.rows, max_keys) > 1) e.barrier();
            try attn.sgmm.encodeDecode(sp, e, attn.sgmmBind(b), cv(attn.sgmm.Ref, s.sgmm_parts), attn.sgmmCall(call), max_keys);
        } else if (ratio == 0) {
            try attn.encodeDecodeSwa(&x.p.attn, e, b, call);
        } else {
            try attn.encodeDecodeComp(&x.p.attn, e, b, call, px.keys(ratio));
        }
    }
    e.barrier();
    return outputWithPost(x, e, w, post);
}

/// Whether the opt-in fast decode is loaded: only then may a wave be batched, else every item keeps its barrier.
fn batchable(x: *const Ctx) bool {
    return if (x.p.x3) |*q| q.fast_decode != null else false;
}

/// One optional dense projection: its EXL3 group when present, else its dense bf16/f16 fallback.
fn halfProj(x: *const Ctx, e: mtl.ComputeEncoder, x3: ?weights.X3Matrix, w: ?Ref, in: Ref, out: Ref, k: u32, n: u32, f32_out: bool) !void {
    if (x3) |v| return x.x3ProjWave(e, v, in, out, f32_out);
    return g.mv(&x.p.glue, e, in, w orelse return error.MissingProjection, out, x.rows, k, n, f32_out);
}

/// The KV source's compressor linears on hn (bf16 in the release): a bf16 latent at ratio 1, fp32 kv and gate above.
fn compressIn(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32) !void {
    const c = x.c;
    const s = x.s;
    const x3kv: ?weights.X3Matrix = if (w.x3) |*m| m.m.comp_wkv else null;
    const x3gate: ?weights.X3Matrix = if (w.x3) |*m| m.m.comp_wgate else null;
    if (ratio == 1) return halfProj(x, e, x3kv, w.comp_wkv, s.hn, s.lat, c.hidden, c.head_dim, false);
    try halfProj(x, e, x3kv, w.comp_wkv, s.hn, s.cf, c.hidden, c.head_dim, true);
    return halfProj(x, e, x3gate, w.comp_wgate, s.hn, s.cg, c.hidden, c.head_dim, true);
}

/// The ratio-2 pool of each slot's rows over its carry into the latent, and the inputs kept to undo a draft row.
fn pool(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, segs: []const Ctx) void {
    const s = x.s;
    const gp = &x.p.glue;
    const D = x.c.head_dim;
    for (segs) |*px| {
        const region = &px.slot.regions[w.layer];
        const cf = px.row(s.cf, D * 4);
        const cg = px.row(s.cg, D * 4);
        cp.pool2(&x.p.compress, e, cf, cg, whole(region.carry.?), px.meta(Meta.pos), px.row(s.lat, D * 2), px.rows, D);
        // the inputs kept per row, so a rejected draft row's carry can be undone (kv.rewindCarry)
        if (region.inputs) |b| {
            g.scatter(gp, e, cf, whole(b), px.meta(Meta.iota), px.rows, D * 4, 1);
            g.scatter(gp, e, cg, plus(whole(b), pipelines.max_rows * D * 4), px.meta(Meta.iota), px.rows, D * 4, 1);
        }
    }
}

/// o [rows][heads][512]: act_quant per group, wo_a group by group (block-diagonal), act_quant, then wo_b.
pub fn output(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    _ = try outputWithPost(x, e, w, null);
}

/// Same as `output`, optionally fusing `wo_b` rotate_out with `post`; returns true when `post` was fused.
pub fn outputWithPost(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, post: ?pipelines.exl3.PostNorm) !bool {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    if (w.x3) |*m| {
        if (x.p.x3) |*xp| {
            if (xp.fast_decode == null and xp.fast != null and xp.nax != null) {
                pipelines.experts.use(e, w.backing());
                const res = try pipelines.exl3.tryFusedOutputNax(&xp.fast.?, &xp.nax.?, &xp.nax_map, e, s.o, m.m.wo_a[0..G], m.m.wo_b, s.aout, post, R, s.x3);
                if (res.ran) return res.post_done;
            }
        }
    }
    try f.actq(&x.p.fused, e, cv(f.Ref, s.o), cv(f.Ref, s.oq), g.Strides{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    e.barrier();
    if (w.x3) |*m| {
        if (batchable(x) and G <= 8) {
            var wave: [8]ctx_.Ctx.Wave = undefined;
            for (m.m.wo_a[0..G], 0..) |o, gi| wave[gi] = .{ .m = o orelse return error.MissingProjection, .in = plus(s.oq, gi * R * kg * 2), .out = plus(s.oa, gi * R * ol * 2) };
            try x.x3ProjWaveBatch(e, wave[0..G], false);
            e.barrier();
        } else {
            // Batch all wo_a groups concurrently in 3 waves instead of 8 sequential launches (ends with barrier).
            var wave: [pipelines.exl3.max_groups]pipelines.exl3.WaveItem = undefined;
            for (m.m.wo_a[0..G], 0..) |o, gi| {
                wave[gi] = .{ .m = o orelse return error.MissingProjection, .in = plus(s.oq, gi * R * kg * 2), .out = plus(s.oa, gi * R * ol * 2) };
            }
            try x.x3Wave(e, wave[0..G]);
        }
    } else {
        // wo_a's groups in one dispatch: group gi's input, weight rows, scales and output a fixed stride on
        const wg: weights.Fp8 = .{ .w = w.wo_a.w, .s = w.wo_a.s, .k = kg, .n = ol };
        try x.projBatch(e, s.oq, wg, s.oa, false, .{ .n = G, .xs = R * kg * 2, .ws = ol * kg, .ss = ol / 32 * (kg / 32), .ys = R * ol * 2 });
        e.barrier();
    }
    try f.actq(&x.p.fused, e, cv(f.Ref, s.oa), cv(f.Ref, s.ob), g.Strides{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    e.barrier();
    try x.lin(e, s.ob, w, .wo_b, s.aout);
    return false;
}
