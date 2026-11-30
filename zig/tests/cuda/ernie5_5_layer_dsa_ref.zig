//! `ernie5_5-layer-dsa`'s float64 side: the shapes, the weights on the host, and the block at chosen rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5_hca_cuda");
const idx = @import("ernie5_5_index_cuda");
const l1 = @import("ernie5_5_layer_hca_ref.zig");

const c = core.contract.spec;
const hh = ernie.hca;
pub const Fp8 = l1.Fp8;
pub const bf = l1.bf;
pub const bfr = l1.bfr;

/// Tokens 0 .. 2303: from row 2176 on, more than index_topk rows come before a row's window, so the indexer chooses.
pub const T = 2304;
pub const hidden = 4096;
pub const q_lora = 1024;
pub const kv_lora = cuda.mla.latent_width;
pub const nope = cuda.mla.glm_nope;
pub const rope = cuda.mla.rope_width;
pub const vd = cuda.mla.wide_v;
pub const heads = 64;
/// A q head (nope then rope) and a latent cache row (kv_lora then the turned k_pe).
pub const qh = nope + rope;
pub const row = kv_lora + rope;
pub const ix_heads = 64;
pub const ix_dim = idx.key.head_dim;
pub const topk = idx.window.topk;
pub const window = idx.window.window;
pub const list = topk + window;
pub const eps: f32 = 1e-6;
/// The released config's rope_theta: the DSA layers' plain RoPE (YaRN is the HCA layers').
pub const theta = 8e6;
/// The indexer's weights_scale, head_dim^-0.5 n_head^-0.5 (vLLM-ERNIE), and the attention's, qk_head_dim^-0.5.
pub const ix_scale64: f64 = 1 / @sqrt(@as(f64, ix_dim * ix_heads));
pub const ix_scale: f32 = @floatCast(ix_scale64);
pub const scale: f32 = 1.0 / 16.0;
const pre = "model.layers.7.self_attn.";
const ix = pre ++ "core_attention.indexer.";

/// The rows taken in float64: the first, the window's edge (128 is the first row with a key before its window), a few
/// in between, and the indexer's first choosing rows (2176 on) to the last.
pub const rows = [_]usize{ 0, 1, 63, 127, 128, 129, 130, 255, 1000, 2047, 2048, 2175, 2176, 2177, 2178, 2179, 2208, 2239, 2240, 2271, 2290, 2301, 2302, 2303 };

/// The layer's weights on the host, as the checkpoint would hold them; kv_b also as vLLM's MLA uses it.
pub const Weights = struct {
    q_a: Fp8,
    q_b: Fp8,
    kv_a: Fp8,
    o: Fp8, // o_proj [4096, 64 x 256]
    gate: Fp8, // gate_proj [64 x 256, 1024]
    ix_q: Fp8, // the indexer's wq_b [64 x 128, 1024]
    q_norm: []u16,
    kv_norm: []u16,
    ix_k: []u16, // the indexer's wk [128, 4096]
    ix_w: []u16, // its weights_proj [64, 4096]
    k_w: []u16,
    k_b: []u16,
    sinks: []f32,
    u: []u16,
    v: []u16,
    /// kv_b dequantized and rounded to bf16, split by head: wk [64][192][512] and wv [64][256][512].
    wk: []u16,
    wv: []u16,

    pub fn make(a: std.mem.Allocator) !Weights {
        const kv_b = try Fp8.make(a, pre ++ "kv_b_proj.weight", "_scale_inv", heads * (nope + vd), kv_lora);
        const wk = try a.alloc(u16, heads * nope * kv_lora);
        const wv = try a.alloc(u16, heads * vd * kv_lora);
        for (0..heads) |h| for (0..nope + vd) |n| for (0..kv_lora) |k| {
            const x = c.toBf16(@floatCast(kv_b.at(h * (nope + vd) + n, k)));
            if (n < nope) wk[(h * nope + n) * kv_lora + k] = x else wv[(h * vd + n - nope) * kv_lora + k] = x;
        };
        const sb = try l1.bf16Of(a, pre ++ "core_attention.softmax_offset", &.{heads});
        const sinks = try a.alloc(f32, heads);
        for (sinks, sb) |*s, b| s.* = c.fromBf16(b);
        return .{
            .q_a = try Fp8.make(a, pre ++ "q_a_proj.weight", "_scale_inv", q_lora, hidden),
            .q_b = try Fp8.make(a, pre ++ "q_b_proj.weight", "_scale_inv", heads * qh, q_lora),
            .kv_a = try Fp8.make(a, pre ++ "kv_a_proj_with_mqa.weight", "_scale_inv", row, hidden),
            .o = try Fp8.make(a, pre ++ "o_proj.weight", "_scale_inv", hidden, heads * vd),
            .gate = try Fp8.make(a, pre ++ "gate_proj.weight", "_scale_inv", heads * vd, q_lora),
            .ix_q = try Fp8.make(a, ix ++ "wq_b.weight", "_scale_inv", ix_heads * ix_dim, q_lora),
            .q_norm = try l1.bf16Of(a, pre ++ "q_a_layernorm.weight", &.{q_lora}),
            .kv_norm = try l1.bf16Of(a, pre ++ "kv_a_layernorm.weight", &.{kv_lora}),
            .ix_k = try l1.bf16Of(a, ix ++ "wk.weight", &.{ ix_dim, hidden }),
            .ix_w = try l1.bf16Of(a, ix ++ "weights_proj.weight", &.{ ix_heads, hidden }),
            .k_w = try l1.bf16Of(a, ix ++ "k_norm.weight", &.{ix_dim}),
            .k_b = try l1.bf16Of(a, ix ++ "k_norm.bias", &.{ix_dim}),
            .sinks = sinks,
            .u = try l1.bf16Of(a, pre ++ "vha_postmix_U", &.{ heads, hh.vha_rank }),
            .v = try l1.bf16Of(a, pre ++ "vha_postmix_V", &.{ heads, hh.vha_rank }),
            .wk = wk,
            .wv = wv,
        };
    }
};

/// n rows of x (k wide) times m's rows, each sum in float64, rounded to bf16 when `round`.
pub fn proj(a: std.mem.Allocator, x: []const f64, n: usize, k: usize, m: Fp8, round: bool) ![]f64 {
    const y = try a.alloc(f64, n * m.rows);
    const wr = try a.alloc(f64, k);
    for (0..m.rows) |o| {
        for (wr, 0..) |*v, i| v.* = m.at(o, i);
        for (0..n) |r| {
            var acc: f64 = 0;
            for (x[r * k ..][0..k], wr) |xv, wv| acc += xv * wv;
            y[r * m.rows + o] = if (round) bfr(acc) else acc;
        }
    }
    return y;
}

/// As proj, for a bf16 weight [out, k].
pub fn projBf(a: std.mem.Allocator, x: []const f64, n: usize, k: usize, w: []const u16, out: usize, round: bool) ![]f64 {
    const y = try a.alloc(f64, n * out);
    const wr = try a.alloc(f64, k);
    for (0..out) |o| {
        for (wr, w[o * k ..][0..k]) |*v, b| v.* = bf(b);
        for (0..n) |r| {
            var acc: f64 = 0;
            for (x[r * k ..][0..k], wr) |xv, wv| acc += xv * wv;
            y[r * out + o] = if (round) bfr(acc) else acc;
        }
    }
    return y;
}

/// RMSNorm of the first `width` of each `stride`-wide row times w, rounded to bf16.
pub fn normRows(x: []f64, stride: usize, width: usize, w: []const u16) void {
    for (0..x.len / stride) |r| {
        const v = x[r * stride ..][0..width];
        var sq: f64 = 0;
        for (v) |e| sq += e * e;
        const rs = 1 / @sqrt(sq / @as(f64, @floatFromInt(width)) + eps);
        for (v, w) |*e, g| e.* = bfr(e.* * rs * bf(g));
    }
}

/// cos and sin of the fp32 angle inv p, as every kernel and vLLM's cache form it.
fn cs(inv: f32, p: usize) [2]f64 {
    const t = idx.key.angle(inv, @intCast(p));
    return .{ @cos(t), @sin(t) };
}

/// GPT-J's pairs (2i, 2i + 1) of x's 64 dims turned at position p (the MLA's q_pe and k_pe).
pub fn gptj(x: []f64, inv: *const [rope / 2]f32, p: usize) void {
    for (0..rope / 2) |i| {
        const k = cs(inv[i], p);
        const x0 = x[2 * i];
        const x1 = x[2 * i + 1];
        x[2 * i] = x0 * k[0] - x1 * k[1];
        x[2 * i + 1] = x1 * k[0] + x0 * k[1];
    }
}

/// NeoX's halves of x's first 64 dims (i with i + 32) turned at position p (the indexer's q and k).
pub fn neox(x: []f64, inv: *const [rope / 2]f32, p: usize) void {
    for (0..rope / 2) |i| {
        const k = cs(inv[i], p);
        const x0 = x[i];
        const x1 = x[i + rope / 2];
        x[i] = x0 * k[0] - x1 * k[1];
        x[i + rope / 2] = x1 * k[0] + x0 * k[1];
    }
}

/// A latent cache row from its bf16 kv_a row at position p, in place: the 512 normed (bf16), the 64 turned (bf16).
pub fn latentRow(v: []f64, w: []const u16, inv: *const [rope / 2]f32, p: usize) void {
    normRows(v[0..row], row, kv_lora, w);
    const pe = v[kv_lora..row];
    gptj(pe, inv, p);
    for (pe) |*e| e.* = bfr(e.*);
}

/// An indexer key from its bf16 projection, in place: LayerNorm with w and b, NeoX on 64 dims, rounded once.
pub fn indexKey(x: *[ix_dim]f64, w: []const u16, b: []const u16, inv: *const [rope / 2]f32, p: usize) void {
    const nm = idx.key.norm(x, idx.key.exact);
    for (x, w, b) |*e, g, bb| e.* = (e.* - nm.mean) * nm.rstd * bf(g) + bf(bb);
    neox(x[0..rope], inv, p);
    for (x) |*e| e.* = bfr(e.*);
}

/// Row r's indexer scores over rows 0 .. r - window into out: the heads' sum of w_h relu(q_h . k), times the scale.
pub fn scoreRow(out: []f64, q: []const f64, wts: []const f64, keys: []const f64, r: usize) usize {
    const n = if (r + 1 > window) r + 1 - window else 0;
    for (0..n) |s| {
        var acc: f64 = 0;
        for (0..ix_heads) |hi| {
            var d: f64 = 0;
            for (q[hi * ix_dim ..][0..ix_dim], keys[s * ix_dim ..][0..ix_dim]) |x, y| d += x * y;
            acc += wts[hi] * @max(d, 0);
        }
        out[s] = acc * ix_scale64;
    }
    return n;
}

/// Row r's keys as the device lists them: the top min(topk, n) of its n scores (ties to the lower row) in row order,
/// then its window; their count.
pub fn keysOf(a: std.mem.Allocator, r: usize, score: []const f64, out: []u32) !usize {
    const n = score.len;
    const order = try a.alloc(u32, n);
    defer a.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const by = struct {
        fn less(s: []const f64, x: u32, y: u32) bool {
            return s[x] > s[y] or (s[x] == s[y] and x < y);
        }
    };
    std.mem.sort(u32, order, score, by.less);
    const k = @min(topk, n);
    @memcpy(out[0..k], order[0..k]);
    std.mem.sort(u32, out[0..k], {}, std.sort.asc(u32));
    const ws = if (r + 1 > window) r + 1 - window else 0;
    for (ws..r + 1, k..) |p, i| out[i] = @intCast(p);
    return k + r + 1 - ws;
}

/// Head hi's absorbed q from its turned q head: q_nope through wk (bf16), then its 64 rope dims as they are.
pub fn absorb(w: *const Weights, hi: usize, q: []const f64, qa: []f64) void {
    for (0..kv_lora) |l| {
        var acc: f64 = 0;
        for (0..nope) |k| acc += q[k] * bf(w.wk[(hi * nope + k) * kv_lora + l]);
        qa[l] = bfr(acc);
    }
    @memcpy(qa[kv_lora..row], q[nope..qh]);
}

/// A head's attention over its listed latent rows with its sink in the softmax: the latent output, bf16; sc a key's.
pub fn attendHead(qa: []const f64, cache: []const f64, keys: []const u32, sink: f64, sc: []f64, ol: []f64) void {
    var m = sink;
    for (keys, 0..) |s, i| {
        var d: f64 = 0;
        for (qa[0..row], cache[s * row ..][0..row]) |x, y| d += x * y;
        sc[i] = d * scale;
        m = @max(m, sc[i]);
    }
    var l = @exp(sink - m);
    @memset(ol[0..kv_lora], 0);
    for (keys, 0..) |s, i| {
        const e = @exp(sc[i] - m);
        l += e;
        for (ol[0..kv_lora], cache[s * row ..][0..kv_lora]) |*o, v| o.* += e * v;
    }
    for (ol[0..kv_lora]) |*o| o.* = bfr(o.* / l);
}

/// Head hi's latent output through wv: its vd outputs, bf16.
pub fn expand(w: *const Weights, hi: usize, ol: []const f64, out: []f64) void {
    for (0..vd) |n| {
        var acc: f64 = 0;
        for (ol[0..kv_lora], w.wv[(hi * vd + n) * kv_lora ..][0..kv_lora]) |o, b| acc += o * bf(b);
        out[n] = bfr(acc);
    }
}

/// One row's attention as the vendor's MLA runs it, absorbed: q [64][256] in, the heads' outputs [64][256] out.
pub fn attendRow(w: *const Weights, q: []const f64, cache: []const f64, keys: []const u32, sc: []f64, out: []f64) void {
    var qa: [row]f64 = undefined;
    var ol: [kv_lora]f64 = undefined;
    for (0..heads) |hi| {
        absorb(w, hi, q[hi * qh ..][0..qh], &qa);
        attendHead(&qa, cache, keys, w.sinks[hi], sc, &ol);
        expand(w, hi, &ol, out[hi * vd ..][0..vd]);
    }
}

/// VHA on one row's 64 heads of vd dims, in place (bf16 each).
pub fn vhaRow(w: *const Weights, o: []f64) void {
    var u: [hh.vha_heads * hh.vha_rank]f64 = undefined;
    var vv: [hh.vha_heads * hh.vha_rank]f64 = undefined;
    for (&u, w.u) |*x, b| x.* = bf(b);
    for (&vv, w.v) |*x, b| x.* = bf(b);
    var col: [heads]f64 = undefined;
    var mixed: [heads]f64 = undefined;
    var t: [heads]f64 = undefined;
    for (0..vd) |d| {
        for (&col, 0..) |*x, hi| x.* = o[hi * vd + d];
        hh.vha(&col, &u, &vv, hh.exact, &t, &mixed);
        for (mixed, 0..) |x, hi| o[hi * vd + d] = bfr(x);
    }
}

/// The block in float64 at `rows`: its outputs [rows.len][hidden], each row's key list and count.
pub const Ref = struct { out: []f64, lists: []u32, counts: []usize };

pub fn reference(a: std.mem.Allocator, w: *const Weights, h: []const u16) !Ref {
    const inv = cuda.mla.ropeFreqs(theta);
    const hf = try a.alloc(f64, h.len);
    for (hf, h) |*o, v| o.* = bf(v);
    // every row's latent cache entry and indexer key
    const cache = try proj(a, hf, T, hidden, w.kv_a, true);
    for (0..T) |t| latentRow(cache[t * row ..][0..row], w.kv_norm, &inv, t);
    const keys = try projBf(a, hf, T, hidden, w.ix_k, ix_dim, true);
    for (0..T) |t| indexKey(keys[t * ix_dim ..][0..ix_dim], w.k_w, w.k_b, &inv, t);
    // the chosen rows: q_c, q with its rope dims turned, the indexer's q and weights
    const n = rows.len;
    const hr = try a.alloc(f64, n * hidden);
    for (rows, 0..) |r, j| @memcpy(hr[j * hidden ..][0..hidden], hf[r * hidden ..][0..hidden]);
    const qc = try proj(a, hr, n, hidden, w.q_a, true);
    normRows(qc, q_lora, q_lora, w.q_norm);
    const q = try proj(a, qc, n, q_lora, w.q_b, true);
    const qi = try proj(a, qc, n, q_lora, w.ix_q, true);
    for (rows, 0..) |r, j| {
        for (0..heads) |hi| {
            const pe = q[(j * heads + hi) * qh + nope ..][0..rope];
            gptj(pe, &inv, r);
            for (pe) |*e| e.* = bfr(e.*);
        }
        for (0..ix_heads) |hi| {
            const x = qi[(j * ix_heads + hi) * ix_dim ..][0..ix_dim];
            neox(x[0..rope], &inv, r);
            for (x) |*e| e.* = bfr(e.*);
        }
    }
    const wts = try projBf(a, hr, n, hidden, w.ix_w, ix_heads, false);
    // each row's keys, attention and VHA
    const lists = try a.alloc(u32, n * list);
    const counts = try a.alloc(usize, n);
    const score = try a.alloc(f64, T);
    const sc = try a.alloc(f64, list);
    const o = try a.alloc(f64, n * heads * vd);
    for (rows, 0..) |r, j| {
        const m = scoreRow(score, qi[j * ix_heads * ix_dim ..][0 .. ix_heads * ix_dim], wts[j * ix_heads ..][0..ix_heads], keys, r);
        counts[j] = try keysOf(a, r, score[0..m], lists[j * list ..][0..list]);
        const out = o[j * heads * vd ..][0 .. heads * vd];
        attendRow(w, q[j * heads * qh ..][0 .. heads * qh], cache, lists[j * list ..][0..counts[j]], sc, out);
        vhaRow(w, out);
    }
    // the output gate and o_proj
    const g = try proj(a, qc, n, q_lora, w.gate, true);
    for (o, g) |*ov, gv| ov.* = bfr(ov.* * bfr(1 / (1 + @exp(-gv))));
    return .{ .out = try proj(a, o, n, heads * vd, w.o, true), .lists = lists, .counts = counts };
}
