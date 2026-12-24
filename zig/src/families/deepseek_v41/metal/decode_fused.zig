//! DeepSeek V4.1 M5+ fused decode: postnorm, combpost+prenorm, hcpre+norm, normq+kv, argmax, DSpark wqb+rope.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fold = @import("fold.zig");
const glue = @import("glue.zig");

pub const Ref = glue.Ref;
const NormArgs = extern struct { dim: u32, rows: u32, eps: f32 };
const CombPreArgs = extern struct { dim: u32, rows: u32, topk: u32, per_group: u32, eps: f32 };
const NormKvArgs = extern struct { qdim: u32, kdim: u32, rows: u32, reps: u32, eps: f32 };
const WqbArgs = extern struct { K: u32, N: u32, R: u32, hd: u32, positions: u32 };

pub fn available(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub const Pipelines = struct {
    postnorm: mtl.Pipeline,
    combpost_prenorm: mtl.Pipeline,
    hcpre_rmsnorm: mtl.Pipeline,
    normq_kv: mtl.Pipeline,
    normq_kv_segs: mtl.Pipeline,
    kv_only: mtl.Pipeline,
    greedy_argmax: mtl.Pipeline,
    /// the DSpark drafter's single-output wq_b+RoPE: GEMV at 1..3 rows, NAX32 at 4..8 and 9..16
    wqb_gemv: [3]mtl.Pipeline,
    wqb_nax32: [2]mtl.Pipeline,

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!available(device)) return null;
        const lib = try mtl.Library.fromSource(device, sources.dsv41.decode_fused, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        var built: [12]mtl.Pipeline = undefined;
        var nb: usize = 0;
        errdefer for (built[0..nb]) |x| x.deinit();
        const mk = struct {
            fn f(d: mtl.Device, l: mtl.Library, name: []const u8, b: *[12]mtl.Pipeline, n: *usize) !mtl.Pipeline {
                const pipe = try mtl.Pipeline.init(d, l, name, false);
                b[n.*] = pipe;
                n.* += 1;
                return pipe;
            }
        }.f;
        p.postnorm = try mk(device, lib, "tf_dsv41_postnorm_turbo", &built, &nb);
        p.combpost_prenorm = try mk(device, lib, "tf_dsv41_combpost_prenorm_turbo", &built, &nb);
        p.hcpre_rmsnorm = try mk(device, lib, "tf_dsv41_hcpre_rmsnorm_turbo", &built, &nb);
        p.normq_kv = try mk(device, lib, "tf_dsv41_normq_kv_turbo", &built, &nb);
        p.normq_kv_segs = try mk(device, lib, "tf_dsv41_normq_kv_segs_turbo", &built, &nb);
        p.kv_only = try mk(device, lib, "tf_dsv41_kv_turbo", &built, &nb);
        p.greedy_argmax = try mk(device, lib, "tf_dsv41_greedy_argmax", &built, &nb);
        const wqb_g = [3][]const u8{ "tf_dsv41_fp8_wqb_r1", "tf_dsv41_fp8_wqb_r2", "tf_dsv41_fp8_wqb_r3" };
        for (&p.wqb_gemv, wqb_g) |*q, name| q.* = try mk(device, lib, name, &built, &nb);
        p.wqb_nax32[0] = try mk(device, lib, "tf_dsv41_fp8_wqb_nax32_r8", &built, &nb);
        p.wqb_nax32[1] = try mk(device, lib, "tf_dsv41_fp8_wqb_nax32_r16", &built, &nb);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.postnorm.deinit();
        p.combpost_prenorm.deinit();
        p.hcpre_rmsnorm.deinit();
        p.normq_kv.deinit();
        p.normq_kv_segs.deinit();
        p.kv_only.deinit();
        p.greedy_argmax.deinit();
        for (p.wqb_gemv) |q| q.deinit();
        for (p.wqb_nax32) |q| q.deinit();
    }
};

pub fn postnorm(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, br: Ref, po: Ref, cb: Ref, x1: Ref, rows: u32, dim: u32, eps: f32) void {
    e.setPipeline(p.postnorm);
    for ([_]Ref{ x, pre, w, h, hn, hq, br, po, cb, x1 }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(NormArgs{ .dim = dim, .rows = rows, .eps = eps }, 10);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn combpostPrenorm(p: *const Pipelines, e: mtl.ComputeEncoder, r: fold.Routed, sh: Ref, b: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, npre: Ref, nw: Ref, h: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32) void {
    e.setPipeline(p.combpost_prenorm);
    for ([_]Ref{
        .{ .buf = r.out.buf, .off = r.out.off },
        .{ .buf = r.where.buf, .off = r.where.off },
        .{ .buf = r.weights.buf, .off = r.weights.off },
        sh,
        b,
        res,
        post,
        comb,
        y,
        .{ .buf = r.sum.buf, .off = r.sum.off },
        npre,
        nw,
        h,
        hn,
        hq,
    }, 0..) |rf, i| e.setBuffer(rf.buf, rf.off, i);
    e.setValue(CombPreArgs{ .dim = dim, .rows = rows, .topk = r.topk, .per_group = r.per_group, .eps = eps }, 15);
    e.setBuffer(r.ids.buf, r.ids.off, 16);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn hcpreRmsnorm(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, hf: Ref, hfn: Ref, rows: u32, dim: u32, eps: f32) void {
    e.setPipeline(p.hcpre_rmsnorm);
    for ([_]Ref{ x, pre, w, hf, hfn }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(NormArgs{ .dim = dim, .rows = rows, .eps = eps }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub const NormKv = struct {
    qa: Ref,
    qw: Ref,
    qr: Ref,
    qrq: Ref,
    kv: Ref,
    kvw: Ref,
    kvn: Ref,
    kvr: Ref,
    kvq: Ref,
    win: Ref,
    pos: Ref,
    table: Ref,
    dest: Ref,
    reps: u32,
};

pub fn normqKv(p: *const Pipelines, e: mtl.ComputeEncoder, nk: NormKv, rows: u32, qdim: u32, kdim: u32, eps: f32) void {
    e.setPipeline(p.normq_kv);
    for ([_]Ref{ nk.qa, nk.qw, nk.qr, nk.qrq, nk.kv, nk.kvw, nk.kvn, nk.kvr, nk.kvq, nk.win, nk.pos, nk.table, nk.dest }, 0..) |r, i| {
        e.setBuffer(r.buf, r.off, i);
    }
    e.setValue(NormKvArgs{ .qdim = qdim, .kdim = kdim, .rows = rows, .reps = nk.reps, .eps = eps }, 13);
    e.dispatchGroups(mtl.Size.of(2, rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn normqKvSegs(p: *const Pipelines, e: mtl.ComputeEncoder, nk: NormKv, tab: Ref, rslots: Ref, rows: u32, qdim: u32, kdim: u32, eps: f32) void {
    e.setPipeline(p.normq_kv_segs);
    for ([_]Ref{ nk.qa, nk.qw, nk.qr, nk.qrq, nk.kv, nk.kvw, nk.kvn, nk.kvr, nk.kvq }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setBuffer(nk.pos.buf, nk.pos.off, 10);
    e.setBuffer(nk.table.buf, nk.table.off, 11);
    e.setBuffer(nk.dest.buf, nk.dest.off, 12);
    e.setValue(NormKvArgs{ .qdim = qdim, .kdim = kdim, .rows = rows, .reps = nk.reps, .eps = eps }, 13);
    e.setBuffer(tab.buf, tab.off, 14);
    e.setBuffer(rslots.buf, rslots.off, 15);
    e.dispatchGroups(mtl.Size.of(2, rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn kvOnly(p: *const Pipelines, e: mtl.ComputeEncoder, kv: Ref, kvw: Ref, kvn: Ref, kvr: Ref, kvq: Ref, win: Ref, pos: Ref, table: Ref, dest: Ref, reps: u32, rows: u32, kdim: u32, eps: f32) void {
    e.setPipeline(p.kv_only);
    for ([_]Ref{ kv, kvw, kvn, kvr, kvq, win, pos, table, dest }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(NormKvArgs{ .qdim = 0, .kdim = kdim, .rows = rows, .reps = reps, .eps = eps }, 9);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn greedyArgmax(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, out: Ref, rows: u32, vocab: u32) void {
    e.setPipeline(p.greedy_argmax);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setBuffer(out.buf, out.off, 1);
    e.setValue(vocab, 2);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

/// The drafter's wq_b and its RoPE for 1..16 rows: q [rows][n] bf16, and qr with its heads' last 64 dims rotated.
pub fn wqbRope(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, yr: Ref, pos: Ref, table: Ref, k: u32, n: u32, rows: u32, hd: u32, positions: u32) void {
    std.debug.assert(rows >= 1 and rows <= 16);
    for ([_]Ref{ x, w, s, y, yr, pos, table }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(WqbArgs{ .K = k, .N = n, .R = rows, .hd = hd, .positions = positions }, 7);
    if (rows <= 3) {
        e.setPipeline(p.wqb_gemv[rows - 1]);
        e.dispatchGroups(mtl.Size.of(n / 16, 1, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(p.wqb_nax32[if (rows <= 8) 0 else 1]);
        e.dispatchGroups(mtl.Size.of(n / 32, 1, 1), mtl.Size.of(256, 1, 1));
    }
}

test "decode_fused wqbRope binds what the single-output wq_b kernels declare" {
    const src = sources.dsv41.decode_fused;
    try std.testing.expect(std.mem.indexOf(u8, src, "struct TfDfWqbArgs { uint K, N, R, hd, positions; };") != null);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, src, "constant TfDfWqbArgs& a [[buffer(7)]]"));
    try std.testing.expectEqual(@sizeOf(WqbArgs), 5 * @sizeOf(u32));
    try std.testing.expectEqual(@as(usize, 5), std.mem.count(u8, src, "[[host_name(\"tf_dsv41_fp8_wqb_"));
    try std.testing.expect(std.mem.indexOf(u8, src, "woa") == null);
}
