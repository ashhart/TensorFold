//! `ernie5_5-layer-dsa`: a DSA block on 2,304 tokens, unsplit and on two ranks (bit for bit), against float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5").hca_cuda;
const idx = @import("ernie5_5").index_cuda;
const synth = @import("ernie5_5").synth;
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("ernie5_5_layer_dsa_ref.zig");
const stages = @import("ernie5_5_layer_dsa_stages.zig");
const util = @import("ernie5_5_layer_util.zig");
const family = @import("ernie5_5_layer_dsa_family.zig");
const fam = @import("ernie5_5");

const c = core.contract.spec;
const T = ref.T;
const hidden = ref.hidden;
const q_lora = ref.q_lora;
const kv_lora = ref.kv_lora;
const nope = ref.nope;
const rope = ref.rope;
const vd = ref.vd;
const heads = ref.heads;
const qh = ref.qh;
const row = ref.row;
const ix_heads = ref.ix_heads;
const ix_dim = ref.ix_dim;
/// Keys a chunk of the sparse tiles (common/mla.cuh), and the chunks a full list takes.
const chunk = 512;
const nch = (ref.list + chunk - 1) / chunk;
/// A rank's heads at world 2, and VHA's rank.
const rh = heads / 2;
const vr = synth.vha_rank;

/// The kernels the block runs, on the rig's stream.
const Device = struct {
    r: *rig_.Rig,
    lane: *const cuda.qmmf.Lane,
    norms: *const cuda.norms.Norms,
    mla: *const cuda.mla.Mla,
    qk: *const cuda.qk_rows.QkRows,
    si: *const cuda.sparse_index.SparseIndex,
    topk: *const cuda.topk_rows.TopkRows,
    index: *const idx.Index,
    hca: *const ernie.Hca,
    part: u64,

    fn mm(x: Device, in: u64, ldx: usize, w: cuda.qmmf.Weight, y: u64, out: cuda.qmmf.Out) !void {
        try x.lane.matmulOut(x.r.s, in, ldx, T, w, y, out, x.part);
    }
};

/// The indexer's lists into tok, cnt: keys, q (turned unless `turn_q` is off), fp32 weights, scores, top 2,048, window.
fn indexer(x: Device, dd: anytype, ww: anytype, turn_q: bool, tok: u64, cnt: u64) !void {
    const s = x.r.s;
    try x.mm(dd.h, hidden, ww.ix_k, dd.ixk_raw, .bf16);
    try x.index.keys(s, dd.ixk_raw, dd.k_w, dd.k_b, dd.ixk, dd.pos0, dd.inv, .{ .rows = T });
    try x.mm(dd.qrn, q_lora, ww.ix_q, dd.qi_raw, .bf16);
    const shape: cuda.qk_rows.Shape = if (turn_q) .{ .inv = dd.inv, .rot = rope } else .{};
    const src: cuda.qk_rows.Src = .{ .q = dd.qi_raw, .q_ld = ix_heads * ix_dim, .q_hs = ix_dim, .k = 0, .k_ld = 0, .k_hs = 0 };
    try x.qk.rowsFrom(s, src, .{ .h = ix_heads, .hk = 0, .dim = ix_dim }, shape, dd.posv, null, .{ .q = dd.qi, .k = 0, .v = 0 }, T);
    try x.mm(dd.h, hidden, ww.ix_w, dd.wts, .f32);
    try x.si.runScores(s, dd.qi, dd.ixk, dd.wts, dd.icnt, dd.scores, .{ .rows = T, .n = T, .h = ix_heads, .hk = 1, .ks = ix_dim, .ld = T, .scale = ref.ix_scale });
    try x.topk.run(s, dd.scores, dd.icnt, dd.picks, dd.picked, .{ .rows = T, .ld = T, .k = ref.topk });
    try x.index.merge(s, dd.picks, dd.picked, dd.pos0, tok, cnt, .{ .rows = T, .k = ref.topk, .w = ref.list }, .{}, 0);
}

/// Rank r of the split run: heads 32 r .. of q_b, kv_b and the sinks, columns 8,192 r .. of the gate, o_proj's half r.
const Rank = struct {
    q_b: cuda.qmmf.Weight,
    gate: cuda.qmmf.Weight,
    q: u64,
    qa: u64,
    ol: u64,
    o: u64,
    ov: u64,
    g: u64,
    y: u64,
    parts: cuda.mla.Partials,
};

/// A rank's work rows, as the family's split takes them.
fn rankBufs(r: Rank) fam.forward.DsaRankBufs {
    return .{ .q = r.q, .qa = r.qa, .ol = r.ol, .o = r.o, .ov = r.ov, .g = r.g, .y = r.y, .parts = r.parts };
}

/// vLLM-ERNIE's split at world 2, the family's on the unsplit pass's shared rows; `no_reduce`: the planted control.
fn splitPass(k: fam.forward.Kernels, x: fam.forward.SplitKernels, s: cuda.Stream, cfg: *const fam.config.Config, w: *const fam.weights.Dsa, b: fam.forward.DsaBufs, rk: []const Rank, sb: fam.forward.SplitBufs, out: u64, no_reduce: bool) !void {
    for (rk, 0..) |r, i| try fam.forward.dsaRankFront(k, x, s, cfg, w, b, rankBufs(r), sb, i, T);
    if (!no_reduce) try fam.forward.sumZ(k, s, sb, T * vd * vr);
    for (rk, 0..) |r, i| try fam.forward.dsaRankBack(k, x, s, cfg, w, b, rankBufs(r), sb, .{ .sum = if (no_reduce) sb.zparts + i * T * vd * vr * 4 else sb.zsum }, i, T);
    try fam.forward.addRanks(k, s, cfg, sb, out, T);
    try s.synchronize();
}

/// Device i32 values, copied into an aligned slice.
fn i32s(a: std.mem.Allocator, bytes: []const u8) ![]i32 {
    const out = try a.alloc(i32, bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

/// Row lists [T][list] and counts: rows whose list differs, at or past `from` and before it.
fn listsDiffer(a: []const i32, ac: []const i32, b: []const i32, bc: []const i32, from: usize) [2]usize {
    var n: [2]usize = .{ 0, 0 };
    for (0..T) |r| {
        const la = a[r * ref.list ..][0..@intCast(ac[r])];
        const lb = b[r * ref.list ..][0..@intCast(bc[r])];
        if (!std.mem.eql(i32, la, lb)) n[@intFromBool(r >= from)] += 1;
    }
    return n;
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var rig: rig_.Rig = .{ .gpu = gpu, .s = s };
    defer rig.deinit();
    var lane = try cuda.qmmf.Lane.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer lane.unload();
    var norms = try cuda.norms.Norms.load(gpu.d);
    defer norms.unload();
    var mla = try cuda.mla.Mla.load(gpu.d);
    defer mla.unload();
    var qk = try cuda.qk_rows.QkRows.load(gpu.d);
    defer qk.unload();
    var si = try cuda.sparse_index.SparseIndex.load(gpu.d);
    defer si.unload();
    var tk = try cuda.topk_rows.TopkRows.load(gpu.d);
    defer tk.unload();
    var ix = try idx.Index.load(gpu.d);
    defer ix.unload();
    var hk = try ernie.Hca.load(gpu.d);
    defer hk.unload();

    const w = try ref.Weights.make(a);
    var prng = std.Random.DefaultPrng.init(0x4c32_4453);
    const h = try a.alloc(u16, T * hidden);
    // unit variance, as mHC pre's normed rows
    for (h) |*v| v.* = c.toBf16((prng.random().float(f32) * 2 - 1) * std.math.sqrt(3.0));
    const inv = cuda.mla.ropeFreqs(ref.theta);
    var posv: [T]i32 = undefined;
    var icnt: [T]i32 = undefined;
    for (&posv, &icnt, 0..) |*p, *n, t| {
        p.* = @intCast(t);
        n.* = @intCast(if (t + 1 > ref.window) t + 1 - ref.window else 0); // the rows before the window
    }
    const pos0 = [_]i32{0};

    // weights on the device
    const q_a = try w.q_a.upload(&rig, a, 0, q_lora, 0, hidden);
    const kv_a = try w.kv_a.upload(&rig, a, 0, row, 0, hidden);
    const q_b = try w.q_b.upload(&rig, a, 0, heads * qh, 0, q_lora);
    const gate_w = try w.gate.upload(&rig, a, 0, heads * vd, 0, q_lora);
    const ix_q = try w.ix_q.upload(&rig, a, 0, ix_heads * ix_dim, 0, q_lora);
    var wo: [2]cuda.qmmf.Weight = undefined; // rank r's inputs: heads 32 r .. 32 r + 31
    for (&wo, 0..) |*x, part| x.* = try w.o.upload(&rig, a, 0, hidden, part * rh * vd, rh * vd);
    const ix_k = try util.bf16Weight(&rig, a, w.ix_k, ix_dim, hidden);
    const ix_w = try util.bf16Weight(&rig, a, w.ix_w, ix_heads, hidden);
    // a rank's q_b and gate keep the unsplit weight's K slices (half the rows would take 2, not 1), as loadStitchedCut
    var rk: [2]Rank = undefined;
    for (&rk, 0..) |*r, i| {
        r.q_b = try cuda.qmmf.pinned(try w.q_b.upload(&rig, a, i * rh * qh, rh * qh, 0, q_lora), cuda.qmmf.slices(q_b));
        r.gate = try cuda.qmmf.pinned(try w.gate.upload(&rig, a, i * rh * vd, rh * vd, 0, q_lora), cuda.qmmf.slices(gate_w));
    }
    const f32s = struct {
        fn of(al: std.mem.Allocator, xs: []const u16) ![]f32 {
            const out = try al.alloc(f32, xs.len);
            for (out, xs) |*o, v| o.* = c.fromBf16(v);
            return out;
        }
    };
    const d = .{
        .h = try rig.input(std.mem.sliceAsBytes(h)),
        .qn_w = try rig.input(std.mem.sliceAsBytes(try f32s.of(a, w.q_norm))),
        .kvn_w = try rig.input(std.mem.sliceAsBytes(try f32s.of(a, w.kv_norm))),
        .k_w = try rig.input(std.mem.sliceAsBytes(w.k_w)),
        .k_b = try rig.input(std.mem.sliceAsBytes(w.k_b)),
        .wk = try rig.input(std.mem.sliceAsBytes(w.wk)),
        .wv = try rig.input(std.mem.sliceAsBytes(w.wv)),
        .sinks = try rig.input(std.mem.sliceAsBytes(w.sinks)),
        .u = try rig.input(std.mem.sliceAsBytes(w.u)),
        .v = try rig.input(std.mem.sliceAsBytes(w.v)),
        .inv = try rig.input(std.mem.sliceAsBytes(&inv)),
        .pos0 = try rig.input(std.mem.sliceAsBytes(&pos0)),
        .posv = try rig.input(std.mem.sliceAsBytes(&posv)),
        .icnt = try rig.input(std.mem.sliceAsBytes(&icnt)),
        .qr = try rig.scratch(T * q_lora * 2),
        .qrn = try rig.scratch(T * q_lora * 2),
        .kv = try rig.scratch(T * row * 2),
        .kvc = try rig.scratch(T * kv_lora * 2),
        .kvn = try rig.scratch(T * kv_lora * 2),
        .cache = try rig.scratch(T * row * 2),
        .q = try rig.scratch(T * heads * qh * 2),
        .qa = try rig.scratch(T * heads * row * 2),
        .ixk_raw = try rig.scratch(T * ix_dim * 2),
        .ixk = try rig.scratch(T * ix_dim * 2),
        .qi_raw = try rig.scratch(T * ix_heads * ix_dim * 2),
        .qi = try rig.scratch(T * ix_heads * ix_dim * 2),
        .wts = try rig.scratch(T * ix_heads * 4),
        .scores = try rig.scratch(T * T * 4),
        .picks = try rig.scratch(T * ref.topk * 4),
        .picked = try rig.scratch(T * 4),
        .tok = try rig.scratch(T * ref.list * 4),
        .cnt = try rig.scratch(T * 4),
        .ol = try rig.scratch(T * heads * kv_lora * 2),
        .o = try rig.scratch(T * heads * vd * 2),
        .ov = try rig.scratch(T * heads * vd * 2),
        .g = try rig.scratch(T * heads * vd * 2),
        .y = try rig.scratch(T * heads * vd * 2),
        .halves = try rig.scratch(2 * T * hidden * 4),
        .out = try rig.output(T * hidden * 2),
    };
    const n_part = nch * T * heads;
    const parts: cuda.mla.Partials = .{ .po = try rig.scratch(n_part * kv_lora * 4), .pm = try rig.scratch(n_part * 4), .pl = try rig.scratch(n_part * 4) };
    // the split run's buffers, apart from the unsplit run's and all 0xff (an element it does not write reads as NaN)
    const n_rank = nch * T * rh;
    for (&rk) |*r| {
        r.q = try rig.output(T * rh * qh * 2);
        r.qa = try rig.output(T * rh * row * 2);
        r.ol = try rig.output(T * rh * kv_lora * 2);
        inline for (.{ "o", "ov", "g", "y" }) |f| @field(r, f) = try rig.output(T * rh * vd * 2);
        r.parts = .{ .po = try rig.scratch(n_rank * kv_lora * 4), .pm = try rig.scratch(n_rank * 4), .pl = try rig.scratch(n_rank * 4) };
    }
    const sb: fam.forward.SplitBufs = .{ .zparts = try rig.output(2 * T * vd * vr * 4), .zsum = try rig.output(T * vd * vr * 4), .halves = try rig.output(2 * T * hidden * 4) };
    const split_out = try rig.output(T * hidden * 2);
    var most: usize = 0;
    for ([_]cuda.qmmf.Weight{ q_a, kv_a, q_b, gate_w, ix_q, wo[0], ix_k, ix_w, rk[0].q_b, rk[0].gate }) |x| most = @max(most, lane.partBytes(T, x));
    const dev: Device = .{ .r = &rig, .lane = &lane, .norms = &norms, .mla = &mla, .qk = &qk, .si = &si, .topk = &tk, .index = &ix, .hca = &hk, .part = if (most == 0) 0 else try rig.scratch(most) };
    const ww = .{ .q_a = q_a, .kv_a = kv_a, .q_b = q_b, .gate = gate_w, .ix_q = ix_q, .ix_k = ix_k, .ix_w = ix_w, .o = wo };

    // the unsplit pass twice, the family's forward (ernie5_5/forward.zig) from position 0: the same bytes, all finite
    var problem: fam.config.Problem = .{};
    const cfg = try fam.config.parse(a, fam.load.config_edit.release_json, &problem);
    const fw: fam.weights.Dsa = .{ .q_a = q_a, .kv_a = kv_a, .q_b = q_b, .gate = gate_w, .ix_q = ix_q, .wo = wo, .ix_k = ix_k, .ix_w = ix_w, .q_b_ranks = .{ rk[0].q_b, rk[1].q_b }, .gate_ranks = .{ rk[0].gate, rk[1].gate }, .q_norm = d.qn_w, .kv_norm = d.kvn_w, .sinks = d.sinks, .k_w = d.k_w, .k_b = d.k_b, .u = d.u, .v = d.v, .wk = d.wk, .wv = d.wv };
    const k: fam.forward.Kernels = .{ .d = gpu.d, .lane = &lane, .norms = &norms, .mla = &mla, .hca = &hk, .part = dev.part };
    const kx: fam.forward.DsaKernels = .{ .qk = &qk, .si = &si, .topk = &tk, .index = &ix };
    const bufs: fam.forward.DsaBufs = .{ .cache = d.cache, .ixk = d.ixk, .pos = d.posv, .icnt = d.icnt, .inv = d.inv, .qr = d.qr, .qrn = d.qrn, .kv = d.kv, .kvc = d.kvc, .kvn = d.kvn, .q = d.q, .qa = d.qa, .ixk_raw = d.ixk_raw, .qi_raw = d.qi_raw, .qi = d.qi, .wts = d.wts, .scores = d.scores, .picks = d.picks, .picked = d.picked, .tok = d.tok, .cnt = d.cnt, .ol = d.ol, .o = d.o, .ov = d.ov, .g = d.g, .y = d.y, .halves = d.halves, .parts = parts };
    try fam.forward.dsaAttention(k, kx, rig.s, &cfg, &fw, T, bufs, d.h, d.out, 0, T);
    const first = try a.dupe(u8, try rig.bytes(d.out, T * hidden * 2));
    try fam.forward.dsaAttention(k, kx, rig.s, &cfg, &fw, T, bufs, d.h, d.out, 0, T);
    try check.expect(std.mem.eql(u8, first, try rig.bytes(d.out, T * hidden * 2)), "ernie5_5-layer-dsa: two passes differ", .{});
    // the scores and top-k of all T rows in one launch, not score_rows at a time: the same bytes
    var whole = bufs;
    whole.score_rows = 0;
    try fam.forward.dsaAttention(k, kx, rig.s, &cfg, &fw, T, whole, d.h, d.out, 0, T);
    try check.expect(std.mem.eql(u8, first, try rig.bytes(d.out, T * hidden * 2)), "ernie5_5-layer-dsa: one scores launch differs from score_rows at a time", .{});
    const out = std.mem.bytesAsSlice(u16, first);
    var nonfinite: usize = 0;
    for (out) |v| nonfinite += @intFromBool(!std.math.isFinite(ref.bf(v)));
    for ([_]struct { []const u8, u64, usize, usize }{
        .{ "q_c", d.qrn, q_lora, T * q_lora },          .{ "cache", d.cache, row, T * row },                   .{ "qa", d.qa, row, T * heads * row },
        .{ "indexer keys", d.ixk, ix_dim, T * ix_dim }, .{ "indexer q", d.qi, ix_dim, T * ix_heads * ix_dim }, .{ "latent out", d.ol, kv_lora, T * heads * kv_lora },
        .{ "attention", d.o, vd, T * heads * vd },      .{ "y", d.y, vd, T * heads * vd },
    }) |x| {
        const st = util.rowRms(std.mem.bytesAsSlice(u16, try a.dupe(u8, try rig.bytes(x[1], x[3] * 2))), x[2]);
        std.debug.print("rows' RMS {s}: min {e:.3} mean {e:.3} max {e:.3}\n", .{ x[0], st[0], st[1], st[2] });
    }
    const m = util.rowRms(out, hidden);
    std.debug.print("rows' RMS out: min {e:.3} mean {e:.3} max {e:.3}; {d} non-finite of {d}\n", .{ m[0], m[1], m[2], nonfinite, out.len });
    try check.expect(nonfinite == 0, "ernie5_5-layer-dsa: {d} non-finite outputs", .{nonfinite});
    const tok = try i32s(a, try rig.bytes(d.tok, T * ref.list * 4));
    const cnt = try i32s(a, try rig.bytes(d.cnt, T * 4));
    // the indexer's rows in the halves two ranks pick (indexRows), into the same fresh 0xff picks: the same lists
    var ib = bufs;
    inline for (.{ .{ "picks", ref.topk }, .{ "picked", 1 }, .{ "tok", ref.list }, .{ "cnt", 1 } }) |f| @field(ib, f[0]) = try rig.output(T * f[1] * 4);
    for (0..2) |r| try fam.forward.dsaShared(k, kx, rig.s, &cfg, &fw, T, ib, d.h, 0, T, fam.forward.indexRows(T, r, fam.model.window_rows));
    try fam.forward.dsaLists(kx, rig.s, ib, T);
    const halves = listsDiffer(tok, cnt, try i32s(a, try rig.bytes(ib.tok, T * ref.list * 4)), try i32s(a, try rig.bytes(ib.cnt, T * 4)), 0);
    std.debug.print("the indexer's rows in two halves of {d}: lists differ in {d} of {d} rows\n", .{ (T + 1) / 2, halves[1], T });
    try check.expect(halves[1] == 0, "ernie5_5-layer-dsa: the indexer's rows in halves differ in {d} rows' lists", .{halves[1]});

    // the split run on two virtual ranks against the unsplit run, by stage, then its planted control
    var same_sk = true;
    for (rk) |r| same_sk = same_sk and cuda.qmmf.slices(r.q_b) == cuda.qmmf.slices(q_b) and cuda.qmmf.slices(r.gate) == cuda.qmmf.slices(gate_w);
    try check.expect(same_sk, "ernie5_5-layer-dsa: a rank's q_b or gate slices K unlike the unsplit weight", .{});
    try splitPass(k, try fam.forward.splitKernels(&hk), rig.s, &cfg, &fw, bufs, &rk, sb, split_out, false);
    var stage_diff: usize = 0;
    inline for (.{
        .{ "q", "q", qh },    .{ "qa", "qa", row }, .{ "latent out", "ol", kv_lora }, .{ "attention", "o", vd },
        .{ "VHA", "ov", vd }, .{ "gate", "g", vd }, .{ "y", "y", vd },
    }) |stg| {
        const full = try a.dupe(u8, try rig.bytes(@field(d, stg[1]), T * heads * stg[2] * 2));
        var n: usize = 0;
        for (rk, 0..) |r, i| n += util.diffCols(full, try rig.bytes(@field(r, stg[1]), T * rh * stg[2] * 2), T, heads * stg[2], rh * stg[2], i);
        std.debug.print("split {s}: {d} of {d} bf16 differ from the unsplit run\n", .{ stg[0], n, T * heads * stg[2] });
        stage_diff += n;
    }
    const out_diff = util.diffCols(first, try rig.bytes(split_out, T * hidden * 2), T, hidden, hidden, 0);
    std.debug.print("split out: {d} of {d} bf16 differ from the unsplit run\n", .{ out_diff, T * hidden });
    try check.expect(out_diff == 0 and stage_diff == 0, "ernie5_5-layer-dsa: the split run differs: out {d}, stages {d}", .{ out_diff, stage_diff });
    try splitPass(k, try fam.forward.splitKernels(&hk), rig.s, &cfg, &fw, bufs, &rk, sb, split_out, true);
    const ctl = util.diffCols(first, try rig.bytes(split_out, T * hidden * 2), T, hidden, hidden, 0);
    std.debug.print("control, each rank's outputs from its own z (no all-reduce): {d} of {d} bf16 outputs differ\n", .{ ctl, T * hidden });
    try check.expect(ctl > 0, "ernie5_5-layer-dsa: the control (no all-reduce of z) matched the unsplit run", .{});

    // each rank finishing its own half of the rows from its own picks alone, then a rank on the other's rows
    const rows_out = try rig.output(T * hidden * 2);
    for (0..2) |r| {
        var rb = ib;
        inline for (.{ .{ "picks", ref.topk }, .{ "picked", 1 }, .{ "tok", ref.list }, .{ "cnt", 1 } }) |f| @field(rb, f[0]) = try rig.output(T * f[1] * 4);
        try fam.forward.dsaShared(k, kx, rig.s, &cfg, &fw, T, rb, d.h, 0, T, fam.forward.indexRows(T, r, fam.model.window_rows));
        const p = try fam.hca_rows.plan(T, fam.hca_cuda.hca.window, r);
        try fam.dsa_local.finish(k, kx, try fam.forward.splitKernels(&hk), rig.s, &cfg, &fw, rb, rankBufs(rk[r]), sb, rows_out, p);
    }
    const rows_diff = util.diffCols(first, try rig.bytes(rows_out, T * hidden * 2), T, hidden, hidden, 0);
    std.debug.print("rows split: {d} of {d} bf16 differ from the unsplit run\n", .{ rows_diff, T * hidden });
    try check.expect(rows_diff == 0, "ernie5_5-layer-dsa: the rows' split differs: {d}", .{rows_diff});
    var wrong = try fam.hca_rows.plan(T, fam.hca_cuda.hca.window, 1);
    wrong.first = 0;
    try fam.dsa_local.finish(k, kx, try fam.forward.splitKernels(&hk), rig.s, &cfg, &fw, ib, rankBufs(rk[1]), sb, rows_out, wrong);
    const wrong_diff = util.diffCols(first, try rig.bytes(rows_out, T * hidden * 2), T, hidden, hidden, 0);
    try check.expect(wrong_diff > 0, "ernie5_5-layer-dsa: the control (the other rank's rows) matched the unsplit run", .{});

    // float64 at the chosen rows: the outputs, and each row's list against float64's choice
    const want = try ref.reference(a, &w, h);
    var same: usize = 0;
    var worst: f64 = 0;
    var sum: f64 = 0;
    var lists_same: usize = 0;
    var picks_off: usize = 0;
    for (ref.rows, 0..) |r, j| {
        const wr = want.out[j * hidden ..][0..hidden];
        var sq: f64 = 0;
        for (wr) |v| sq += v * v;
        const rr = @sqrt(sq / hidden);
        for (out[r * hidden ..][0..hidden], wr) |g, v| {
            same += @intFromBool(c.toBf16(@floatCast(v)) == g);
            const e = @abs(ref.bf(g) - v) / rr;
            worst = @max(worst, e);
            sum += e;
        }
        const got = tok[r * ref.list ..][0..@intCast(cnt[r])];
        const exp_ = want.lists[j * ref.list ..][0..want.counts[j]];
        var eq = got.len == exp_.len;
        for (got, 0..) |t, i| {
            const tu: u32 = @intCast(t);
            const hit = for (exp_) |e| {
                if (e == tu) break true;
            } else false;
            picks_off += @intFromBool(!hit);
            if (eq and exp_[i] != tu) eq = false;
        }
        lists_same += @intFromBool(eq);
    }
    const total = ref.rows.len * hidden;
    std.debug.print("float64 at {d} rows: {d} of {d} rows' key lists equal; {d} listed keys not in float64's choice\n", .{ ref.rows.len, lists_same, ref.rows.len, picks_off });
    try stages.run(a, &w, &rig, d, h, tok, cnt);

    // the indexer's control: q's rope dims left unturned must change the lists of rows that choose (2176 on)
    const ctok = try rig.scratch(T * ref.list * 4);
    const ccnt = try rig.scratch(T * 4);
    try indexer(dev, d, ww, false, ctok, ccnt);
    const kt = try i32s(a, try rig.bytes(ctok, T * ref.list * 4));
    const kc = try i32s(a, try rig.bytes(ccnt, T * 4));
    const moved = listsDiffer(tok, cnt, kt, kc, ref.topk + ref.window);
    std.debug.print("control, the indexer's q unturned: lists differ in {d} of {d} choosing rows, {d} of the rest\n", .{ moved[1], T - ref.topk - ref.window, moved[0] });
    try check.expect(moved[1] > 0 and moved[0] == 0, "ernie5_5-layer-dsa: the indexer control moved {d} choosing rows, {d} others", .{ moved[1], moved[0] });

    check.pass("ernie5_5-layer-dsa: {d} tokens, two passes byte-identical, all finite; the indexer's rows in two halves the same lists; split on two virtual ranks byte-identical in out and seven stages, its control (no all-reduce of z) off in {d} outputs; the indexer's control (q unturned) moves {d} of {d} choosing rows' lists; against float64 at the vendor's roundings at {d} rows, {d} of {d} bf16 outputs equal, |error| / row RMS mean {e:.3} max {e:.3}, {d} of {d} rows' key lists equal", .{ T, ctl, moved[1], T - ref.topk - ref.window, ref.rows.len, same, total, sum / @as(f64, @floatFromInt(total)), worst, lists_same, ref.rows.len });

    // the forward again on fresh state: whole, in chunks across the window's edge and the first choosing row, by row
    const cuts = try family.compare(&rig, a, k, kx, &fw, .{ .h = d.h, .posv = d.posv, .icnt = d.icnt, .inv = d.inv, .rows = T }, first);
    std.debug.print("the forward on fresh state against the pass: {d}, {d} and {d} of {d} bf16 outputs differ whole, in chunks and row by row\n", .{ cuts[0], cuts[1], cuts[2], T * hidden });
    try check.expect(cuts[0] == 0 and cuts[1] == 0 and cuts[2] == 0, "ernie5_5-layer-dsa: the forward in chunks or rows differs from the pass", .{});
}
