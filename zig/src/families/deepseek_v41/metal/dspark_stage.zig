//! The DSpark drafter's encoders: the main rows into the key rings, a draft block's stages, and its head.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const dw = @import("dspark_weights.zig");
const plan_ = @import("dspark_plan.zig");
const pipelines = @import("pipelines.zig");
const layer = @import("layer.zig");
const layer_attn = @import("attn.zig");
const moe = @import("moe.zig");
const forward = @import("forward.zig");
const mkv = @import("markov.zig");

const Config = @import("dsv41").config.Config;
const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const g = pipelines.glue;
const cl = @import("calls.zig");
const attn = pipelines.attn;
const plus = ctx_.plus;

/// Per-slot confidence-guided wide/narrow block state.
pub const Adaptive = struct {
    wide: []bool,
    conf_tail: []f32,
    last_n: []u32,

    pub fn init(a: std.mem.Allocator, slots: u32) !Adaptive {
        const wide = try a.alloc(bool, slots);
        errdefer a.free(wide);
        @memset(wide, false);
        const conf_tail = try a.alloc(f32, slots);
        errdefer a.free(conf_tail);
        @memset(conf_tail, 0);
        const last_n = try a.alloc(u32, slots);
        @memset(last_n, 0);
        return .{ .wide = wide, .conf_tail = conf_tail, .last_n = last_n };
    }

    pub fn deinit(ad: *Adaptive, a: std.mem.Allocator) void {
        a.free(ad.wide);
        a.free(ad.conf_tail);
        a.free(ad.last_n);
    }

    pub fn reset(ad: *Adaptive, slot: u32) void {
        if (slot >= ad.wide.len) return;
        ad.wide[slot] = false;
        ad.conf_tail[slot] = 0;
        ad.last_n[slot] = 0;
    }

    pub fn note(ad: *Adaptive, slot: u32, rows: u32, narrow: u32, block: u32) void {
        if (slot >= ad.wide.len) return;
        if (narrow == 0 or narrow >= block) {
            ad.wide[slot] = rows > narrow;
            return;
        }
        if (rows > narrow) {
            ad.wide[slot] = !(ad.last_n[slot] >= block and ad.conf_tail[slot] < 0.10);
        } else {
            ad.wide[slot] = rows == narrow and ad.conf_tail[slot] >= 0.50;
        }
    }

    pub fn record(ad: *Adaptive, slot: u32, n: u32, narrow: u32, block: u32, conf: []const f32) void {
        if (slot >= ad.conf_tail.len) return;
        ad.last_n[slot] = n;
        if (narrow == 0 or narrow >= block) {
            ad.conf_tail[slot] = 0;
            return;
        }
        var p: f32 = 1.0;
        for (0..@min(n, narrow)) |i| p *= conf[i];
        ad.conf_tail[slot] = p;
    }

    pub fn blockOf(ad: *const Adaptive, slot: u32, narrow: u32, block: u32) u32 {
        if (narrow == 0 or narrow >= block) return block;
        return if (slot < ad.wide.len and ad.wide[slot]) block else narrow;
    }
};

/// Concurrent ingest scratch sized for up to `max(16, window)` rows across all stages plus a 4-slot ring plan.
pub const IngestBuf = struct {
    buf: mtl.Buffer,
    plan_buf: mtl.Buffer,
    cap: u32,
    stages: u32,
    quant: Ref,
    h: Ref,
    hn: Ref,
    hq: Ref,
    kv: Ref,
    kvn: Ref,
    kvr: Ref,
    kvq: Ref,
    kv_stride: usize,

    pub const ring_slots = 4;

    pub fn init(device: mtl.Device, c: *const Config) !IngestBuf {
        const cap: u32 = @max(pipelines.max_rows, c.window);
        const stages: u32 = @max(1, c.mtp_layers);
        const taps_k: usize = @as(usize, @intCast(c.dspark_targets.len)) * c.hidden;
        const H: usize = c.hidden;
        const D: usize = c.head_dim;
        const kv_stride = std.mem.alignForward(usize, @as(usize, cap) * D * 2, 256);

        var off: usize = 0;
        const take = struct {
            fn next(o: *usize, len: usize) usize {
                const at = std.mem.alignForward(usize, o.*, 256);
                o.* = at + @max(len, 256);
                return at;
            }
        }.next;

        const q_off = take(&off, @as(usize, cap) * taps_k * 2);
        const h_off = take(&off, @as(usize, cap) * H * 2);
        const hn_off = take(&off, @as(usize, cap) * H * 2);
        const hq_off = take(&off, @as(usize, cap) * H * 2);
        const kv_off = take(&off, @as(usize, stages) * kv_stride);
        const kvn_off = take(&off, @as(usize, stages) * kv_stride);
        const kvr_off = take(&off, @as(usize, stages) * kv_stride);
        const kvq_off = take(&off, @as(usize, stages) * kv_stride);

        const buf = try device.buffer(off, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        @memset(buf.contents()[0..off], 0);

        const plan_bytes = ring_slots * 2 * @as(usize, cap) * 4;
        const plan_buf = try device.buffer(plan_bytes, mtl.ResourceOptions.shared);
        errdefer plan_buf.deinit();
        @memset(plan_buf.contents()[0..plan_bytes], 0);

        return .{
            .buf = buf,
            .plan_buf = plan_buf,
            .cap = cap,
            .stages = stages,
            .quant = .{ .buf = buf, .off = q_off },
            .h = .{ .buf = buf, .off = h_off },
            .hn = .{ .buf = buf, .off = hn_off },
            .hq = .{ .buf = buf, .off = hq_off },
            .kv = .{ .buf = buf, .off = kv_off },
            .kvn = .{ .buf = buf, .off = kvn_off },
            .kvr = .{ .buf = buf, .off = kvr_off },
            .kvq = .{ .buf = buf, .off = kvq_off },
            .kv_stride = kv_stride,
        };
    }

    pub fn deinit(ib: *IngestBuf) void {
        ib.plan_buf.deinit();
        ib.buf.deinit();
    }

    pub fn stageRef(ib: *const IngestBuf, base: Ref, stage_idx: usize) Ref {
        return plus(base, stage_idx * ib.kv_stride);
    }

    /// Write `n` ingest positions and destination ring rows into ring slot `ring_idx` (disjoint from queued CBs).
    pub fn writePlan(ib: *const IngestBuf, c: *const Config, ring_idx: u32, slot: u32, start: u64, n: u32) !struct { pos: Ref, dest: Ref } {
        if (n == 0 or n > ib.cap) return error.BadRows;
        const stride_ints: usize = 2 * @as(usize, ib.cap);
        const base_ints: usize = @as(usize, ring_idx % ring_slots) * stride_ints;
        const all = ib.plan_buf.slice(i32, ring_slots * stride_ints);
        const ipos = all[base_ints..][0..ib.cap];
        const idest = all[base_ints + ib.cap ..][0..ib.cap];
        for (0..n) |r| {
            ipos[r] = @intCast(start + r);
            idest[r] = @intCast(plan_.ringRow(c, slot, start + r));
        }
        return .{
            .pos = .{ .buf = ib.plan_buf, .off = base_ints * 4 },
            .dest = .{ .buf = ib.plan_buf, .off = (base_ints + ib.cap) * 4 },
        };
    }
};

/// A key of rows (a block's or main rows): wkv, kv_norm, RoPE, act_quant of `hq` [rows][hidden], into pool rows `dest`.
pub fn keys(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, hq: Ref, ring: mtl.Buffer, pos: Ref, dest: Ref) !void {
    try x.lin(e, hq, w, .wkv, x.s.kv);
    e.barrier();
    try keyStore(x, e, w, ring, pos, dest);
}

/// The key's second half: kv_norm, RoPE and act_quant of s.kv into the ring's pool rows `dest`.
fn keyStore(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ring: mtl.Buffer, pos: Ref, dest: Ref) !void {
    const s = x.s;
    const f = pipelines.fused;
    const cv = ctx_.cv;
    const k: f.Kv = .{ .kv = cv(f.Ref, s.kv), .w = cv(f.Ref, w.kv_norm), .kvn = cv(f.Ref, s.kvn), .kvr = cv(f.Ref, s.kvr), .kvq = cv(f.Ref, s.kvq), .ring = .{ .buf = ring }, .pos = cv(f.Ref, pos), .table = cv(f.Ref, x.table(w.layer)), .dest = cv(f.Ref, dest), .reps = 1 };
    try cl.key(x.p, e, k, x.rows, x.c.head_dim, x.c.eps);
}

/// The main rows' shared part: act_quant (into `quant`), main_proj, main_norm and act_quant again, into s.hq.
pub fn mainRows(x: *const Ctx, e: mtl.ComputeEncoder, d: *const dw.Weights, taps: Ref, quant: Ref) !void {
    const c = x.c;
    const s = x.s;
    try cl.actqRows(x.p, e, taps, quant, x.rows, d.mainProjK());
    if (d.main_proj_x3) |m| {
        try x.x3Proj(e, m, quant, s.h, false);
    } else {
        try projMain(x, e, quant, d.main_proj, s.h);
    }
    try cl.normq(x.p, e, s.h, d.main_norm, s.hn, s.hq, x.rows, c.hidden, c.eps);
}

/// Main rows into every stage's ring: `mainRows`, then each stage's key of the result.
pub fn ingest(x: *const Ctx, e: mtl.ComputeEncoder, d: *const dw.Weights, taps: Ref, quant: Ref, rings: []const mtl.Buffer, pos: Ref, dest: Ref) !void {
    try mainRows(x, e, d, taps, quant);
    for (d.stages, rings) |*w, ring| try keys(x, e, w, x.s.hq, ring, pos, dest);
}

/// Dense FP8 projection for ingest: decode kernels up to 16 rows, bit-equal prompt MMA above 16 rows.
fn projIngest(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref) !void {
    if (w.mxfp8) return x.proj(e, in, w, out, false);
    if (x.rows > pipelines.max_rows) {
        const m = pipelines.fp8_mma;
        return m.encode(&x.p.mma, e, ctx_.cv(m.Ref, in), ctx_.cv(m.Ref, w.w), ctx_.cv(m.Ref, w.s), ctx_.cv(m.Ref, out), .{ .k = w.k, .n = w.n, .rows = x.rows, .out = .bf16 });
    }
    return x.proj(e, in, w, out, false);
}

const Nax32Args = extern struct { K: u32, N: u32, R: u32, xs: i64, ws: i64, ss: i64, ys: i64 };

fn fitsNax32(w: weights.Fp8, rows: u32) bool {
    return rows >= 1 and rows <= pipelines.max_rows and w.k >= 32 and w.k % 32 == 0 and w.n >= 32 and w.n % 32 == 0;
}

fn encodeNax32(nax32: *const [2][2]mtl.Pipeline, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, rows: u32, f32_out: bool) void {
    const mi: usize = if (rows > 8) 1 else 0;
    const oi: usize = if (f32_out) 0 else 1;
    const args = Nax32Args{ .K = w.k, .N = w.n, .R = rows, .xs = 0, .ws = 0, .ss = 0, .ys = 0 };
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(w.w.buf, w.w.off, 1);
    e.setBuffer(w.s.buf, w.s.off, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.setValue(args, 4);
    e.setPipeline(nax32[mi][oi]);
    e.dispatchGroups(mtl.Size.of(w.n / 32, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Wide-K main_proj (K=15360): NAX32 when fp8_dec is active, else bit-equal fp8_tile at 1..16 rows.
fn projMain(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref) !void {
    if (w.mxfp8) return x.proj(e, in, w, out, false);
    if (x.p.fp8_dec != null and x.rows <= pipelines.max_rows) return x.proj(e, in, w, out, false);
    if (x.rows <= pipelines.max_rows and pipelines.fp8.splitOf(w.k) == 1) {
        const t = pipelines.fp8_tile;
        const tc: t.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .out = .bf16 };
        if (t.fits(tc)) return t.encode(&x.p.tile, e, ctx_.cv(t.Ref, in), ctx_.cv(t.Ref, w.w), ctx_.cv(t.Ref, w.s), ctx_.cv(t.Ref, out), tc, .{});
    }
    return projIngest(x, e, in, w, out);
}

/// A stage's wkv for ingest: its EXL3 trellis, else the FP8 projection above (EXL3 encodes trail a barrier).
fn projIngestLayer(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: ctx_.Lin, out: Ref) !void {
    if (w.x3) |*m| {
        const mat = ctx_.exl3Of(m, f) orelse return error.MissingProjection;
        return x.x3Proj(e, mat, in, out, false);
    }
    return projIngest(x, e, in, ctx_.fp8Of(w, f) orelse return error.MissingProjection, out);
}

/// Concurrent batched ingest (1..window rows): mainRows, parallel stages' wkv, then parallel stages' keyStore.
pub fn ingestConcurrent(x: *const Ctx, e: mtl.ComputeEncoder, d: *const dw.Weights, ib: *const IngestBuf, taps: Ref, rings: []const mtl.Buffer, pos: Ref, dest: Ref) !void {
    const c = x.c;
    const f = pipelines.fused;
    const cv = ctx_.cv;
    try cl.actqRows(x.p, e, taps, ib.quant, x.rows, d.mainProjK());
    e.barrier();
    if (d.main_proj_x3) |m| {
        try x.x3Proj(e, m, ib.quant, ib.h, false);
    } else {
        try projMain(x, e, ib.quant, d.main_proj, ib.h);
    }
    e.barrier();
    try cl.normq(x.p, e, ib.h, d.main_norm, ib.hn, ib.hq, x.rows, c.hidden, c.eps);
    e.barrier();
    for (d.stages, 0..) |*w, i| {
        try projIngestLayer(x, e, ib.hq, w, .wkv, ib.stageRef(ib.kv, i));
    }
    e.barrier();
    for (d.stages, rings, 0..) |*w, ring, i| {
        if (x.p.decode_fused != null and c.head_dim == 512) {
            pipelines.decode_fused.kvOnly(&x.p.decode_fused.?, e, ib.stageRef(ib.kv, i), w.kv_norm, ib.stageRef(ib.kvn, i), ib.stageRef(ib.kvr, i), ib.stageRef(ib.kvq, i), .{ .buf = ring }, pos, x.table(w.layer), dest, 1, x.rows, c.head_dim, c.eps);
        } else {
            const k: f.Kv = .{
                .kv = cv(f.Ref, ib.stageRef(ib.kv, i)),
                .w = cv(f.Ref, w.kv_norm),
                .kvn = cv(f.Ref, ib.stageRef(ib.kvn, i)),
                .kvr = cv(f.Ref, ib.stageRef(ib.kvr, i)),
                .kvq = cv(f.Ref, ib.stageRef(ib.kvq, i)),
                .ring = .{ .buf = ring },
                .pos = cv(f.Ref, pos),
                .table = cv(f.Ref, x.table(w.layer)),
                .dest = cv(f.Ref, dest),
                .reps = 1,
            };
            try cl.key(x.p, e, k, x.rows, c.head_dim, c.eps);
        }
    }
}

/// Encode one concurrent ingest command buffer: optional GPU blit undo settle+save, then `ingestConcurrent`.
pub fn encodeIngestCb(cb: mtl.CommandBuffer, x: *const Ctx, d: *const dw.Weights, ib: *const IngestBuf, undo: anytype, gpu_undo: bool, slot: u32, end: u64, start: u64, taps: Ref, rings: []const mtl.Buffer, pos: Ref, dest: Ref) !void {
    if (gpu_undo) {
        undo.encodeSettleAndSave(cb, slot, end, start, x.rows);
    } else {
        undo.settle(slot, end);
        undo.save(slot, start, x.rows);
    }
    const e = cb.compute(.concurrent);
    ingestConcurrent(x, e, d, ib, taps, rings, pos, dest) catch |err| {
        e.end();
        return err;
    };
    e.end();
}

/// A draft launch's rows: positions, key destinations, CSA2 meta/sel, and compact DSpark ask records.
pub const Rows = struct {
    pos: Ref,
    dest: Ref,
    meta: Ref,
    sel: Ref,
    asks: Ref,
    n_asks: u32,
    block: u32,
};

/// A stage's attention: q and the block's keys, then bidirectional DSpark block attention (or decode fallback).
fn attention(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ring: mtl.Buffer, rows: Rows, fin: ?pipelines.fused.Mix) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const D = c.head_dim;
    const table = x.table(w.layer);
    // wq_a and the key's wkv both read hq; fuse via projDual when fp8_dec is active
    if (x.p.fp8_dec != null and w.x3 == null and !w.wq_b.mxfp8) {
        try x.projDual(e, s.hq, ctx_.fp8Of(w, .wq_a) orelse return error.MissingProjection, s.qa, ctx_.fp8Of(w, .wkv) orelse return error.MissingProjection, s.kv);
    } else {
        try x.lin(e, s.hq, w, .wq_a, s.qa);
        try x.lin(e, s.hq, w, .wkv, s.kv);
    }
    e.barrier();
    if (x.p.decode_fused != null and c.q_lora <= 1280 and c.q_lora % 32 == 0 and D == 512) {
        const nk: pipelines.decode_fused.NormKv = .{
            .qa = s.qa,
            .qw = w.q_norm,
            .qr = s.qr,
            .qrq = s.qrq,
            .kv = s.kv,
            .kvw = w.kv_norm,
            .kvn = s.kvn,
            .kvr = s.kvr,
            .kvq = s.kvq,
            .win = .{ .buf = ring },
            .pos = rows.pos,
            .table = table,
            .dest = rows.dest,
            .reps = 1,
        };
        pipelines.decode_fused.normqKv(&x.p.decode_fused.?, e, nk, R, c.q_lora, D, c.eps);
    } else {
        try cl.normq(x.p, e, s.qa, w.q_norm, s.qr, s.qrq, R, c.q_lora, c.eps);
        try keyStore(x, e, w, ring, rows.pos, rows.dest);
    }
    e.barrier();
    if (fin) |m| pipelines.fused.mixFinish(&x.p.fused, e, m, R);
    if (x.p.decode_fused != null and w.x3 == null and !w.wq_b.mxfp8 and R <= pipelines.max_rows and c.q_lora % 32 == 0 and (c.heads * D) % 32 == 0 and D >= 64) {
        const wb = ctx_.fp8Of(w, .wq_b) orelse return error.MissingProjection;
        pipelines.decode_fused.wqbRope(&x.p.decode_fused.?, e, s.qrq, wb.w, wb.s, s.q, s.qrope, rows.pos, table, wb.k, wb.n, R, D, @intCast(x.tables.positions));
        e.barrier();
    } else {
        if (x.p.fp8_dec) |*dp| {
            if (w.x3 == null and !w.wq_b.mxfp8) {
                const wb = ctx_.fp8Of(w, .wq_b) orelse return error.MissingProjection;
                if (dp.nax32 != null and fitsNax32(wb, R)) encodeNax32(&dp.nax32.?, e, s.qrq, wb, s.q, R, false) else try x.lin(e, s.qrq, w, .wq_b, s.q);
            } else try x.lin(e, s.qrq, w, .wq_b, s.q);
        } else try x.lin(e, s.qrq, w, .wq_b, s.q);
        e.barrier();
        try g.rope(gp, e, s.q, s.qrope, rows.pos, table, R, c.heads, D, @intCast(x.tables.positions));
        e.barrier();
    }
    if (x.p.attn.dspark != null) {
        try attn.encodeDspark(&x.p.attn, e, ctx_.cv(attn.Ref, s.qrope), .{ .buf = ring }, ctx_.cv(attn.Ref, rows.asks), ctx_.cv(attn.Ref, w.sink), ctx_.cv(attn.Ref, table), ctx_.cv(attn.Ref, s.o), rows.n_asks, rows.block, c.heads, c.window);
    } else {
        const b: attn.Bind = .{
            .q = ctx_.cv(attn.Ref, s.qrope),
            .w = .{ .buf = ring },
            .c = .{ .buf = ring },
            .i = ctx_.cv(attn.Ref, rows.sel),
            .m = ctx_.cv(attn.Ref, rows.meta),
            .sk = ctx_.cv(attn.Ref, w.sink),
            .cs = ctx_.cv(attn.Ref, table),
            .o = ctx_.cv(attn.Ref, s.o),
        };
        try attn.encodeDecode(&x.p.attn, e, b, .{ .rows = R, .heads = c.heads, .out = .bf16 });
    }
    e.barrier();
    try layer_attn.output(x, e, w);
}

/// The route's shape of a stage: the drafter's own experts, picks, and fused gate+route+plan kernel.
pub fn shape(x: *const Ctx) !moe.Shape {
    return .{
        .experts = x.c.dspark_experts,
        .topk = x.c.dspark_topk,
        .route = x.p.route_dspark orelse return error.NoDspark,
        .plan = x.p.gate_plan_dspark,
    };
}

/// One stage as layer.encode runs a layer, with the draft attention and the drafter's MoE.
pub fn stage(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, io: layer.Io, ring: mtl.Buffer, rows: Rows) !void {
    return stageStep(x, e, w, io, ring, rows, false, null);
}

/// DSpark stage supporting cross-stage prenorm fusion (`pre_done`: h/hn/hq ready; `next`: fold next prenorm).
pub fn stageStep(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, io: layer.Io, ring: mtl.Buffer, rows: Rows, pre_done: bool, next: ?moe.NextPre) !void {
    const s = x.s;
    if (pre_done) {
        const ma = layer.mixPart(x, e, io.x, w.hc_attn, s.mix_a);
        try attention(x, e, w, ring, rows, ma);
    } else {
        const ma = try layer.mixNorm(x, e, io.x, w.hc_attn, s.mix_a, io.pre, w.attn_norm, .{ s.h, s.hn, s.hq });
        e.barrier();
        if (x.p.decode_fused != null) {
            try attention(x, e, w, ring, rows, ma);
        } else {
            layer.mixFin(x, e, ma);
            try attention(x, e, w, ring, rows, null);
        }
    }
    e.barrier();
    try layer.ffnWith(x, e, w, io, try shape(x), next);
}

/// The block's token ids into all four streams of streams[0] (the shared embedding), the pre mix one-hot.
pub fn embed(x: *const Ctx, e: mtl.ComputeEncoder, top: *const weights.Top, b: *const forward.Bufs) !void {
    try g.embed(&x.p.glue, e, top.embed, b.ids, b.streams[0], b.pres[0], x.rows, x.c.hidden, x.c.vocab);
}

/// The last stage's streams collapsed (hf, the confidence head's input), the drafter's norm, its FP8 or the bf16 head.
pub fn head(x: *const Ctx, e: mtl.ComputeEncoder, top: *const weights.Top, d: *const dw.Weights, b: *const forward.Bufs) !void {
    const c = x.c;
    const gp = &x.p.glue;
    const last = d.stages.len % 2;
    if (x.p.decode_fused != null and c.hidden <= 5120 and c.hidden % 32 == 0) {
        pipelines.decode_fused.hcpreRmsnorm(&x.p.decode_fused.?, e, b.streams[last], b.pres[last], d.norm, b.hf, b.hfn, x.rows, c.hidden, c.eps);
        e.barrier();
    } else {
        cl.hcpre(x.p, e, b.streams[last], b.pres[last], b.hf, x.rows, c.hidden);
        e.barrier();
        g.rmsnorm(gp, e, b.hf, d.norm, b.hfn, x.rows, c.hidden, c.eps);
        e.barrier();
    }
    return headProj(x, e, top, d, b);
}

/// The drafter's LM head projection when the final stage's combpostPrenorm already wrote `b.hf` and `b.hfn`.
pub fn headProj(x: *const Ctx, e: mtl.ComputeEncoder, top: *const weights.Top, d: *const dw.Weights, b: *const forward.Bufs) !void {
    const c = x.c;
    const gp = &x.p.glue;
    if (d.head) |h| {
        if (x.p.fp8_dec != null) return x.proj(e, b.hfn, h.fp8, b.logits, true);
        if (x.rows >= 9) {
            const m = pipelines.fp8_mma;
            return m.encode(&x.p.mma, e, ctx_.cv(m.Ref, b.hfn), ctx_.cv(m.Ref, h.fp8.w), ctx_.cv(m.Ref, h.fp8.s), ctx_.cv(m.Ref, b.logits), .{ .k = h.fp8.k, .n = h.fp8.n, .rows = x.rows, .out = .f32 });
        }
        return x.proj(e, b.hfn, h.fp8, b.logits, true);
    }
    // an EXL3 pack's head is the target's shared trellis group; its `top.head` is a stub, never read
    if (top.head_x3) |m| return x.x3Proj(e, m, b.hfn, b.logits, true);
    if (c.format == .exl3) return error.MissingProjection;
    if (top.head_lbf11) |hl| {
        if (x.p.lbf11 != null and x.p.decode_turbo != null and hl.k % 256 == 0 and hl.n > 4096) {
            pipelines.decode_turbo.lbf11Head(&x.p.decode_turbo.?, e, b.hfn, hl, b.logits, x.rows);
            return;
        }
        if (x.p.lbf11) |*lb| if (x.rows <= pipelines.max_rows) {
            lb.encode(e, b.hfn.buf, b.hfn.off, hl, b.logits.buf, b.logits.off, x.rows, c.hidden, c.vocab, 0, 0, 1, true, false);
            return;
        };
    }
    try g.mv(gp, e, b.hfn, top.head, b.logits, x.rows, c.hidden, c.vocab, true);
}

/// Encode one GPU Markov launch of `asks` x `n` rows (up to `markov.max_rows`) at row offset `row0`.
pub fn encodeMarkov(e: mtl.ComputeEncoder, m: *const mkv.Chain, b: *const forward.Bufs, c: *const Config, row0: usize, asks: u32, n: u32, use_topk: bool) void {
    const lg = ctx_.cv(mkv.Ref, plus(b.logits, row0 * c.vocab * 4));
    const hf = ctx_.cv(mkv.Ref, plus(b.hf, row0 * c.hidden * 2));
    const ids = ctx_.cv(mkv.Ref, plus(b.ids, row0 * 4));
    if (use_topk and m.topk > 0) mkv.encodeTopK(&m.p, e, &m.t, &m.o, lg, hf, ids, c.vocab, c.hidden, asks, n, m.topk) else mkv.encode(&m.p, e, &m.t, &m.o, lg, hf, ids, c.vocab, c.hidden, asks, n);
}
