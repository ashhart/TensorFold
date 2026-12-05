//! `ernie5_5-layer-moe`'s float64 side: the shapes, the weights on the host, and the feed-forward half at chosen rows.
const std = @import("std");
const core = @import("core");
const synth = @import("ernie5_5_synth");
const mhc_ = @import("ernie5_5_mhc_cuda");
const moe_ = @import("ernie5_5_moe_cuda");
const l1 = @import("ernie5_5_layer_hca_ref.zig");
const l2 = @import("ernie5_5_layer_dsa_ref.zig");

const mh = mhc_.mhc;
const rt = moe_.route;
const aref = core.act_ref;
pub const Fp8 = l1.Fp8;
pub const bf = l1.bf;
pub const bfr = l1.bfr;
pub const proj = l2.proj;
pub const normRows = l2.normRows;

/// Tokens 0 .. 259 of unit-variance streams: 2,600 picks, which spread over both ranks' experts.
pub const T = 260;
pub const hidden = mh.width;
pub const wide = mh.wide;
pub const streams = mh.streams;
/// The released config's moe_latent_size, moe_intermediate_size (routed and shared), experts and picks a row.
pub const latent = 2048;
pub const inter = 2048;
pub const experts = rt.experts;
pub const topk = rt.topk;
/// A rank's experts at world 2 (expert parallel): rank r owns [own r, own (r + 1)).
pub const own = experts / 2;
pub const pairs = T * topk;
/// The released config's rms_norm_eps, SiTU's betas, and mHC's hc_eps and hc_sinkhorn_iters.
pub const eps: f32 = 1e-6;
pub const beta: f32 = 4;
pub const lin: f32 = 25;
pub const params: mh.Params = .{ .rms_eps = 1e-6, .hc_eps = 1e-6, .norm_eps = 1e-6, .iters = 20 };
/// Layer 1: the first MoE layer (first_k_dense_replace 1); its feed-forward side's mHC is `mlp_hyper_connection`.
const pre = "model.layers.1.";
const moe = pre ++ "block_sparse_moe.";

/// Rows in float64: the first and last, and a spread between.
pub const rows = [_]usize{ 0, 1, 2, 3, 31, 64, 99, 127, 128, 129, 160, 191, 200, 255, 258, 259 };

/// The layer's feed-forward weights on the host, as the checkpoint would hold them (the routed experts by name).
pub const Weights = struct {
    fnw: []f32, // mapping_proj [16384, 24] as the kernels take it, [24][16384]
    scale: [3]f32, // alpha_pre, alpha_post, alpha_res
    base: [mh.mixes]f32,
    hc_norm: []u16, // post_attention_layernorm: the mlp side's mHC norm
    router: []u16, // gate.weight then gate.weight_1, [2 x 512, 4096]
    bias: []f32,
    rscale: []f32, // routed_scaling_factor_param
    fc1: Fp8,
    fc2: Fp8,
    latent_norm: []u16,
    s_gate: Fp8, // shared_experts.w1
    s_up: Fp8, // shared_experts.w3
    s_down: Fp8, // shared_experts.w2

    pub fn make(a: std.mem.Allocator) !Weights {
        const hc = pre ++ "mlp_hyper_connection.";
        const map = try l1.f32Of(a, hc ++ "mapping_proj.weight", &.{ wide, mh.mixes });
        const fnw = try a.alloc(f32, mh.mixes * wide);
        for (0..wide) |i| for (0..mh.mixes) |m| {
            fnw[m * wide + i] = map[i * mh.mixes + m];
        };
        var scale: [3]f32 = undefined;
        inline for (.{ "pre", "post", "res" }, 0..) |n, i| scale[i] = (try l1.f32Of(a, hc ++ "alpha_" ++ n, &.{1}))[0];
        const g0 = try l1.bf16Of(a, moe ++ "gate.weight", &.{ experts, hidden });
        const g1 = try l1.bf16Of(a, moe ++ "gate.weight_1", &.{ experts, hidden });
        return .{
            .fnw = fnw,
            .scale = scale,
            .base = (try l1.f32Of(a, hc ++ "bias", &.{mh.mixes}))[0..mh.mixes].*,
            .hc_norm = try l1.bf16Of(a, pre ++ "post_attention_layernorm.weight", &.{hidden}),
            .router = try std.mem.concat(a, u16, &.{ g0, g1 }),
            .bias = try l1.f32Of(a, moe ++ "e_score_correction_bias", &.{experts}),
            .rscale = try l1.f32Of(a, moe ++ "gate.routed_scaling_factor_param", &.{experts}),
            .fc1 = try Fp8.make(a, moe ++ "fc1_latent_proj.weight", "_scale_inv", latent, hidden),
            .fc2 = try Fp8.make(a, moe ++ "fc2_latent_proj.weight", "_scale_inv", hidden, latent),
            .latent_norm = try l1.bf16Of(a, moe ++ "latent_norm.weight", &.{latent}),
            .s_gate = try Fp8.make(a, moe ++ "shared_experts.w1.weight", "_scale_inv", inter, hidden),
            .s_up = try Fp8.make(a, moe ++ "shared_experts.w3.weight", "_scale_inv", inter, hidden),
            .s_down = try Fp8.make(a, moe ++ "shared_experts.w2.weight", "_scale_inv", hidden, inter),
        };
    }
};

/// A routed expert's matrices: gate (w1) and up (w3) [inter][latent], down (w2) [latent][inter].
pub const Mat = enum { w1, w3, w2 };
/// Bytes of one matrix's E2M1 codes and of its E8M0 scales (inter == latent: every matrix the same).
pub const mat_codes = inter * latent / 2;
pub const mat_scales = inter * latent / 32;

/// Expert e's matrix m as stored: E2M1 codes two a byte (low nibble first), an E8M0 scale a 32-input group.
pub fn expertFill(e: usize, m: Mat, codes: []u8, scales: []u8) !void {
    const n: u64 = if (m == .w2) latent else inter;
    const k: u64 = if (m == .w2) inter else latent;
    var nb: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&nb, moe ++ "experts.{d}.{s}.weight", .{ e, @tagName(m) });
    try synth.fill(name, .i8, &.{ n, k / 2 }, 0, codes);
    var sb: [176]u8 = undefined;
    try synth.fill(try std.fmt.bufPrint(&sb, "{s}_scale_inv", .{name}), .f8_e8m0, &.{ n, k / 32 }, 0, scales);
}

fn e2m1(q: u8) f64 {
    const mag = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    return if (q & 8 != 0) -mag[q & 7] else mag[q & 7];
}

/// x dotted with a stored MXFP4 row (codes [k/2], scales [k/32]), in float64.
fn mxDot(codes: []const u8, scales: []const u8, x: []const f64) f64 {
    var acc: f64 = 0;
    for (scales, 0..) |s, g| {
        const sc = std.math.ldexp(@as(f64, 1), @as(i32, s) - 127);
        for (codes[g * 16 ..][0..16], 0..) |b, j| {
            acc += sc * (e2m1(b & 15) * x[g * 32 + 2 * j] + e2m1(b >> 4) * x[g * 32 + 2 * j + 1]);
        }
    }
    return acc;
}

/// One expert's three matrices on the host, filled by name when asked for (w1, w3, w2).
pub const Expert = struct {
    codes: [3][]u8,
    scales: [3][]u8,
    act: []f64,
    y: []f64,

    pub fn init(a: std.mem.Allocator) !Expert {
        var x: Expert = .{ .codes = undefined, .scales = undefined, .act = try a.alloc(f64, inter), .y = try a.alloc(f64, latent) };
        for (&x.codes, &x.scales) |*cd, *sc| {
            cd.* = try a.alloc(u8, mat_codes);
            sc.* = try a.alloc(u8, mat_scales);
        }
        return x;
    }

    /// Expert e's three matrices, filled by name.
    pub fn load(x: *Expert, e: usize) !void {
        for ([3]Mat{ .w1, .w3, .w2 }, 0..) |m, i| try expertFill(e, m, x.codes[i], x.scales[i]);
    }

    /// act = the up on latent row v: gate and up rounded to bf16, SiTU rounded to bf16 (experts.cuh's situ).
    pub fn up(x: *const Expert, v: []const f64, act: []f64) void {
        for (act, 0..) |*o, j| {
            const g = bfr(mxDot(x.codes[0][j * latent / 2 ..][0 .. latent / 2], x.scales[0][j * latent / 32 ..][0 .. latent / 32], v));
            const u = bfr(mxDot(x.codes[1][j * latent / 2 ..][0 .. latent / 2], x.scales[1][j * latent / 32 ..][0 .. latent / 32], v));
            o.* = bfr(aref.situ(g, u, beta, lin));
        }
    }

    /// x.y = the down of act, unrounded (the fp32 down).
    pub fn down(x: *Expert, act: []const f64) void {
        for (x.y, 0..) |*o, d| o.* = mxDot(x.codes[2][d * inter / 2 ..][0 .. inter / 2], x.scales[2][d * inter / 32 ..][0 .. inter / 32], act);
    }

    /// out = the picks' weighted sum of their experts on latent row v, rounded to bf16 once (the MoE's bf16 output).
    pub fn routed(x: *Expert, ids: []const u32, wts: []const f64, v: []const f64, out: []f64) !void {
        @memset(out, 0);
        for (ids, wts) |e, w| {
            try x.load(e);
            x.up(v, x.act);
            x.down(x.act);
            for (out, x.y) |*o, y| o.* += w * y;
        }
        for (out) |*o| o.* = bfr(o.*);
    }
};

/// The shared expert on n rows of h: gate and up (bf16), SiTU (bf16), the down (bf16).
pub fn shared(a: std.mem.Allocator, w: *const Weights, h: []const f64, n: usize) ![]f64 {
    const g = try proj(a, h, n, hidden, w.s_gate, true);
    const u = try proj(a, h, n, hidden, w.s_up, true);
    for (g, u) |*x, y| x.* = bfr(aref.situ(x.*, y, beta, lin));
    return proj(a, g, n, inter, w.s_down, true);
}

/// A row's float64 route from fp32 logits, ids ascending; how far the last pick ranks above the best unpicked.
pub fn route(w: *const Weights, l: []const f32, ids: []u32, wts: []f64) f64 {
    rt.route(l, w.bias, w.rscale, ids, wts);
    var low = std.math.inf(f64);
    var high = -std.math.inf(f64);
    for (0..experts) |e| {
        const v = rt.rank(l, w.bias, e);
        if (std.mem.indexOfScalar(u32, ids, @intCast(e)) != null) low = @min(low, v) else high = @max(high, v);
    }
    return low - high;
}

/// Row x's 4 streams (bf16) as float64.
pub fn streamsOf(x: []const u16, r: usize, out: *[wide]f64) void {
    for (out, x[r * wide ..][0..wide]) |*o, v| o.* = bf(v);
}

/// mHC pre's h as the kernel and vLLM-ERNIE's fused norm round it: bf16(bf16(c) rn w), rn from the unrounded c.
pub fn preH(x: *const [wide]f64, w: *const Weights, nw: *const [hidden]f64, t: *[wide]f64, out: []f64) void {
    var m: [mh.mixes]f64 = undefined;
    mh.mixRow(x, w.fnw, params, mh.exact, t, &m);
    var pw: [streams]f64 = undefined;
    for (&pw, 0..) |*p, k| p.* = mh.sigmoid(m[k] * w.scale[0] + w.base[k]) + params.hc_eps;
    const cc = t[0..hidden];
    var ss: f64 = 0;
    for (cc, 0..) |*o, h| {
        o.* = 0;
        for (pw, 0..) |p, s| o.* += p * x[s * hidden + h];
        ss += o.* * o.*;
    }
    const rn = 1 / @sqrt(ss / hidden + params.norm_eps);
    for (out, cc, nw) |*o, v, g| o.* = bfr(bfr(v) * rn * g);
}

/// The norm weight as float64.
pub fn normF64(w: *const Weights) [hidden]f64 {
    var out: [hidden]f64 = undefined;
    for (&out, w.hc_norm) |*o, v| o.* = bf(v);
    return out;
}

/// The layer's half in float64 at `rows`: the 4 streams out [rows.len][wide], each row's picks and margin.
pub const Ref = struct { out: []f64, ids: []u32, margin: []f64 };

/// From the streams x: mHC pre (h bf16, post and comb fp32), the router on fp32 logits, the latent MoE, mHC post.
pub fn reference(a: std.mem.Allocator, w: *const Weights, x: []const u16) !Ref {
    const n = rows.len;
    const t = try a.alloc(f64, wide);
    const xr = try a.alloc(f64, n * wide);
    const h = try a.alloc(f64, n * hidden);
    const pw = try a.alloc([streams]f32, n);
    const cm = try a.alloc([streams * streams]f32, n);
    const nw = normF64(w);
    var row: mh.Row = undefined;
    for (rows, 0..) |r, j| {
        const xs = xr[j * wide ..][0..wide];
        streamsOf(x, r, xs);
        mh.pre(xs, w.fnw, &w.scale, &w.base, &nw, params, mh.exact, t[0..wide], &row);
        preH(xs, w, &nw, t[0..wide], h[j * hidden ..][0..hidden]);
        for (&pw[j], row.post) |*o, v| o.* = @floatCast(v);
        for (&cm[j], row.comb) |*o, v| o.* = @floatCast(v);
    }
    // the router on fp32 logits, fc1 and the routed experts' sum
    const lg64 = try l2.projBf(a, h, n, hidden, w.router, 2 * experts, false);
    const lg = try a.alloc(f32, lg64.len);
    for (lg, lg64) |*o, v| o.* = @floatCast(v);
    const ids = try a.alloc(u32, n * topk);
    const margin = try a.alloc(f64, n);
    var wts: [topk]f64 = undefined;
    const lat = try proj(a, h, n, hidden, w.fc1, true);
    const routed = try a.alloc(f64, n * latent);
    var ex = try Expert.init(a);
    for (0..n) |j| {
        const id = ids[j * topk ..][0..topk];
        margin[j] = route(w, lg[j * 2 * experts ..][0 .. 2 * experts], id, &wts);
        try ex.routed(id, &wts, lat[j * latent ..][0..latent], routed[j * latent ..][0..latent]);
    }
    // the latent norm and fc2, the shared expert added, mHC post
    normRows(routed, latent, latent, w.latent_norm);
    const f2 = try proj(a, routed, n, latent, w.fc2, true);
    const sh = try shared(a, w, h, n);
    for (f2, sh) |*f, s| f.* = bfr(f.* + s);
    const out = try a.alloc(f64, n * wide);
    for (0..n) |j| {
        const o = out[j * wide ..][0..wide];
        mh.post(f2[j * hidden ..][0..hidden], xr[j * wide ..][0..wide], &pw[j], &cm[j], mh.exact, o);
        for (o) |*v| v.* = bfr(v.*);
    }
    return .{ .out = out, .ids = ids, .margin = margin };
}
