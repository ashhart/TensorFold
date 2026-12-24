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
    return encodeWithFin(x, e, w, null);
}

/// `encode` with an optional pending attention hc mix finish that rides concurrently in the q_norm/kv wave.
pub fn encodeWithFin(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, fin: ?f.Mix) !void {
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
    var batched = false;
    if (batchable(x)) {
        if (w.x3) |*xm| {
            if (!kv_src or (xm.m.comp_wkv != null and (ratio == 1 or xm.m.comp_wgate != null))) {
                var wave: [4]ctx_.Ctx.Wave = undefined;
                var wn: usize = 0;
                wave[wn] = .{ .m = xm.m.wq_a, .in = s.hq, .out = s.qa };
                wn += 1;
                wave[wn] = .{ .m = xm.m.wkv, .in = s.hq, .out = s.kv };
                wn += 1;
                if (kv_src) {
                    const cw = xm.m.comp_wkv.?;
                    if (ratio == 1) {
                        wave[wn] = .{ .m = cw, .in = s.hn, .out = s.lat };
                        wn += 1;
                    } else {
                        wave[wn] = .{ .m = cw, .in = s.hn, .out = s.cf, .f32_out = true };
                        wn += 1;
                        wave[wn] = .{ .m = xm.m.comp_wgate.?, .in = s.hn, .out = s.cg, .f32_out = true };
                        wn += 1;
                    }
                }
                try x.x3ProjWaveBatch(e, wave[0..wn], false);
                batched = true;
            }
        }
    }
    if (!batched) {
        if (x.p.fp8_dec != null and w.x3 == null) {
            try x.projDual(e, s.hq, ctx_.fp8Of(w, .wq_a) orelse return error.MissingProjection, s.qa, ctx_.fp8Of(w, .wkv) orelse return error.MissingProjection, s.kv);
        } else {
            try x.linWave(e, s.hq, w, .wq_a, s.qa);
            try x.linWave(e, s.hq, w, .wkv, s.kv);
        }
        if (kv_src) try compressIn(x, e, w, ratio);
    }
    if (ix_src) {
        if (x.p.decode_turbo) |*dt| if (c.hidden % 8 == 0 and R <= pipelines.max_rows) {
            pipelines.decode_turbo.bf16Mv(dt, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false);
        } else try g.mv(gp, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false) else try g.mv(gp, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false);
    }
    e.barrier();
    // q_norm; the window key (kv_norm, RoPE, act_quant) into both mirror slots of the ring; the ratio-2 pool
    if (x.p.decode_fused != null and c.q_lora <= 1280 and c.q_lora % 32 == 0 and D == 512 and (tab != null or segs.len == 1)) {
        if (tab) |t| each.normqKv(x, e, w, t) else {
            const px = &segs[0];
            const nk: pipelines.decode_fused.NormKv = .{
                .qa = s.qa,
                .qw = w.q_norm,
                .qr = s.qr,
                .qrq = s.qrq,
                .kv = px.row(s.kv, D * 2),
                .kvw = w.kv_norm,
                .kvn = px.row(s.kvn, D * 2),
                .kvr = px.row(s.kvr, D * 2),
                .kvq = px.row(s.kvq, D * 2),
                .win = .{ .buf = px.slot.regions[l].window },
                .pos = px.meta(Meta.pos),
                .table = table,
                .dest = px.metaRow(Meta.wdest, 2),
                .reps = 2,
            };
            pipelines.decode_fused.normqKv(&x.p.decode_fused.?, e, nk, R, c.q_lora, D, c.eps);
        }
    } else {
        try f.normq(&x.p.fused, e, cv(f.Ref, s.qa), cv(f.Ref, w.q_norm), cv(f.Ref, s.qr), cv(f.Ref, s.qrq), R, c.q_lora, c.eps);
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
    }
    if (kv_src and ratio != 1) {
        if (tab) |t| each.pool(x, e, t) else pool(x, e, w, segs);
    }
    e.barrier();
    if (fin) |m| f.mixFinish(&x.p.fused, e, m, R);
    // wq_b (+ ix_wq_b) by `proj`, then RoPE: the fused FP8 kernels' trees change with the row count (#11182)
    const cpos = x.byRatio(Meta.cpos, if (ratio > 0) ratio else 1);
    if (ix_src and x.p.fp8_dec != null and w.x3 == null) {
        try x.projDual(e, s.qrq, ctx_.fp8Of(w, .wq_b) orelse return error.MissingProjection, s.q, ctx_.fp8Of(w, .ix_wq_b) orelse return error.MissingProjection, s.ixq);
    } else {
        try x.linWave(e, s.qrq, w, .wq_b, s.q);
        if (ix_src) try x.linWave(e, s.qrq, w, .ix_wq_b, s.ixq);
    }
    if (kv_src) g.rmsnorm(gp, e, s.lat, w.comp_norm.?, s.latn, R, D, c.eps);
    e.barrier();
    try g.rope(gp, e, s.q, s.qrope, pos, table, R, c.heads, D, @intCast(x.tables.positions));
    if (ix_src) try g.rope(gp, e, s.ixq, s.ixqr, pos, table, R, c.index_heads, c.index_dim, @intCast(x.tables.positions));
    if (kv_src) {
        const wk: ?weights.X3Matrix = if (w.x3) |*m| m.m.ix_wk else null;
        if (wk) |v| try x.x3Proj(e, v, s.latn, s.ik, false) else {
            const iwk = w.ix_wk orelse return error.MissingProjection;
            if (x.p.decode_turbo != null and D % 8 == 0 and R <= pipelines.max_rows) pipelines.decode_turbo.bf16Mv(&x.p.decode_turbo.?, e, s.latn, iwk, s.ik, R, D, c.index_dim, false) else try g.mv(gp, e, s.latn, iwk, s.ik, R, D, c.index_dim, false);
        }
        try g.rope(gp, e, s.latn, s.latr, cpos, table, R, 1, D, @intCast(x.tables.positions));
    }
    e.barrier();
    if (ix_src) {
        const qdim = c.index_heads * c.index_dim;
        cp.fp4pack(&x.p.compress, e, s.ixqr, s.ixqc, s.ixqs, R, .{ .blocks = qdim / 32, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 });
    }
    if (kv_src) {
        g.rmsnorm(gp, e, s.ik, w.ix_k_norm.?, s.ikn, R, c.index_dim, c.eps);
        if (tab) |t| each.roundTrip(x, e, ratio, t) else for (segs) |*px| {
            cp.fp4rt(&x.p.compress, e, px.row(s.latr, D * 2), kv.poolRef(&px.slot.regions[l]), px.byRatio(Meta.dest, ratio), px.rows, D);
        }
        e.barrier();
        try g.rope(gp, e, s.ikn, s.ikr, cpos, table, R, 1, c.index_dim, @intCast(x.tables.positions));
        e.barrier();
        if (tab != null and each.pack(x, e, l, ratio, tab.?)) {} else for (segs) |*px| {
            const reg = &px.slot.regions[l];
            const keys = kv.keysRef(reg);
            if (reg.key_bytes == kv.index_key_bf16_bytes) {
                cp.copyBf16(px.slot.exactKeys() orelse return error.MissingExactKeys, e, px.row(s.ikr, c.index_dim * 2), keys, px.byRatio(Meta.dest, ratio), px.rows, c.index_dim);
            } else {
                const p: cp.Pack = .{ .blocks = c.index_dim / 32, .in_stride = c.index_dim, .code_row = 68, .scale_row = 68, .scale_off = c.index_dim / 2, .dest = px.byRatio(Meta.dest, ratio) };
                cp.fp4pack(&x.p.compress, e, px.row(s.ikr, c.index_dim * 2), keys, keys, px.rows, p);
            }
        }
    }
    if (ix_src or kv_src) e.barrier();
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
        if (x.p.attn.decodeNax()) |np| {
            const max_keys: u32 = if (ratio == 0) 0 else px.keys(ratio);
            if (attn.nax.eligible(call.heads)) {
                if (si > 0 and attn.nax.decodeSplits(px.rows, max_keys) > 1) e.barrier();
                try attn.nax.encodeDecode(np, e, attn.naxBind(b), attn.naxCall(call), max_keys);
            } else if (ratio == 0) try attn.encodeDecodeSwa(&x.p.attn, e, b, call) else try attn.encodeDecodeComp(&x.p.attn, e, b, call, max_keys);
        } else if (x.p.attn.sgmm_pipes) |*sp| {
            const max_keys: u32 = if (ratio == 0) 0 else px.keys(ratio);
            if (si > 0 and attn.sgmm.splitsOf(px.rows, max_keys) > 1) e.barrier();
            try attn.sgmm.encodeDecode(sp, e, attn.sgmmBind(b), cv(attn.sgmm.Ref, s.sgmm_parts), attn.sgmmCall(call), max_keys);
        } else if (ratio == 0) {
            try attn.encodeDecodeSwa(&x.p.attn, e, b, call);
        } else {
            try attn.encodeDecodeComp(&x.p.attn, e, b, call, px.keys(ratio));
        }
    }
    e.barrier();
    try output(x, e, w);
}

/// Whether the opt-in fast decode is loaded: only then may a wave be batched, else every item keeps its barrier.
fn batchable(x: *const Ctx) bool {
    return if (x.p.x3) |*q| q.fast_decode != null else false;
}

/// One optional dense projection: its EXL3 group when present, else its dense bf16/f16 fallback.
fn halfProj(x: *const Ctx, e: mtl.ComputeEncoder, x3: ?weights.X3Matrix, w: ?Ref, in: Ref, out: Ref, k: u32, n: u32, f32_out: bool) !void {
    if (x3) |v| return x.x3ProjWave(e, v, in, out, f32_out);
    const wr = w orelse return error.MissingProjection;
    if (x.p.decode_turbo) |*dt| if (k % 8 == 0 and x.rows <= pipelines.max_rows) {
        pipelines.decode_turbo.bf16Mv(dt, e, in, wr, out, x.rows, k, n, f32_out);
        return;
    };
    return g.mv(&x.p.glue, e, in, wr, out, x.rows, k, n, f32_out);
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
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    try f.actq(&x.p.fused, e, cv(f.Ref, s.o), cv(f.Ref, s.oq), g.Strides{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    e.barrier();
    if (w.x3) |*m| {
        // an EXL3 pack holds each group of wo_a as its own matrix: one launch a group, its input and output R rows on
        if (batchable(x) and G <= 8) {
            var wave: [8]ctx_.Ctx.Wave = undefined;
            for (m.m.wo_a[0..G], 0..) |o, gi| wave[gi] = .{ .m = o orelse return error.MissingProjection, .in = plus(s.oq, gi * R * kg * 2), .out = plus(s.oa, gi * R * ol * 2) };
            try x.x3ProjWaveBatch(e, wave[0..G], false);
        } else for (m.m.wo_a[0..G], 0..) |o, gi| try x.x3ProjWave(e, o orelse return error.MissingProjection, plus(s.oq, gi * R * kg * 2), plus(s.oa, gi * R * ol * 2), false);
    } else {
        // wo_a's groups in one dispatch: group gi's input, weight rows, scales and output a fixed stride on
        const wg: weights.Fp8 = .{ .w = w.wo_a.w, .s = w.wo_a.s, .k = kg, .n = ol };
        try x.projBatch(e, s.oq, wg, s.oa, false, .{ .n = G, .xs = R * kg * 2, .ws = ol * kg, .ss = ol / 32 * (kg / 32), .ys = R * ol * 2 });
    }
    e.barrier();
    try f.actq(&x.p.fused, e, cv(f.Ref, s.oa), cv(f.Ref, s.ob), g.Strides{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    e.barrier();
    try x.linWave(e, s.ob, w, .wo_b, s.aout);
}
