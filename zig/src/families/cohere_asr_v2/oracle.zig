//! The parity oracle: the reference's modules in its own layouts, additive masks and no cache; shares only scalars.
const std = @import("std");
const cfg = @import("config.zig");
const ops = @import("ops.zig");
const wts = @import("weights.zig");
const Config = cfg.Config;
const r16 = ops.r16;

/// torch.finfo(torch.bfloat16).min, which the reference's masks add.
const mask_min: f32 = -3.3895313892515355e38;

/// A [c, t, w] channels-first map (the reference's (batch=1, channels, frames, mels)).
const Map = struct { c: usize, t: usize, w: usize, x: []f32 };

fn conv2d(a: std.mem.Allocator, in: Map, oc: usize, groups: usize, k: usize, stride: usize, pad: usize, wt: wts.Linear) !Map {
    const ot = (in.t + 2 * pad - k) / stride + 1;
    const ow = (in.w + 2 * pad - k) / stride + 1;
    const out: Map = .{ .c = oc, .t = ot, .w = ow, .x = try a.alloc(f32, oc * ot * ow) };
    const ig = in.c / groups;
    for (0..oc) |o| for (0..ot) |y| for (0..ow) |xx| {
        var acc: f64 = 0;
        const g = o / (oc / groups);
        for (0..ig) |ci| for (0..k) |ky| for (0..k) |kx| {
            const iy = @as(isize, @intCast(y * stride + ky)) - @as(isize, @intCast(pad));
            const ix = @as(isize, @intCast(xx * stride + kx)) - @as(isize, @intCast(pad));
            if (iy < 0 or ix < 0 or iy >= in.t or ix >= in.w) continue;
            const v = in.x[((g * ig + ci) * in.t + @as(usize, @intCast(iy))) * in.w + @as(usize, @intCast(ix))];
            acc += @as(f64, v) * @as(f64, wt.w[((o * ig + ci) * k + ky) * k + kx]);
        };
        if (wt.b) |b| acc += b[o];
        out.x[(o * ot + y) * ow + xx] = r16(acc);
    };
    return out;
}

const Layer = union(enum) { conv: struct { w: wts.Linear, groups: usize, k: usize, stride: usize }, act };

/// CohereAsrV2EncoderSubsamplingConv2D.forward with an attention mask of `valid` ones.
fn subsampler(a: std.mem.Allocator, e: cfg.Encoder, sub: wts.Subsampler, mel: []const f32, frames: usize, valid: usize) ![]f32 {
    var layers: std.ArrayList(Layer) = .empty;
    defer layers.deinit(a);
    try layers.append(a, .{ .conv = .{ .w = sub.conv0, .groups = 1, .k = e.sub_kernel, .stride = e.sub_stride } });
    try layers.append(a, .act);
    for (0..e.sub_layers - 1) |i| {
        try layers.append(a, .{ .conv = .{ .w = sub.dw[i], .groups = e.sub_channels, .k = e.sub_kernel, .stride = e.sub_stride } });
        try layers.append(a, .{ .conv = .{ .w = sub.pw[i], .groups = 1, .k = 1, .stride = 1 } });
        try layers.append(a, .act);
    }
    var h: Map = .{ .c = 1, .t = frames, .w = e.mels, .x = try a.alloc(f32, frames * e.mels) };
    for (0..frames) |t| for (0..e.mels) |m| {
        h.x[t * e.mels + m] = mel[t * e.mels + m] * @as(f32, if (t < valid) 1 else 0);
    };
    var len = valid;
    for (layers.items) |l| switch (l) {
        .act => for (h.x) |*v| {
            v.* = ops.silu(v.*);
        },
        .conv => |cv| {
            const pad = (cv.k - 1) / 2;
            const next = try conv2d(a, h, e.sub_channels, cv.groups, cv.k, cv.stride, pad, cv.w);
            a.free(h.x);
            h = next;
            if (cv.stride != 1) len = (len + 2 * pad - cv.k) / cv.stride + 1;
            for (0..h.c) |c| for (0..h.t) |t| for (0..h.w) |m| {
                h.x[(c * h.t + t) * h.w + m] *= @as(f32, if (t < len) 1 else 0);
            };
        },
    };
    defer a.free(h.x);
    const flat = try a.alloc(f32, h.t * h.c * h.w);
    defer a.free(flat);
    for (0..h.t) |t| for (0..h.c) |c| for (0..h.w) |m| {
        flat[t * h.c * h.w + c * h.w + m] = h.x[(c * h.t + t) * h.w + m];
    };
    const out = try a.alloc(f32, h.t * e.hidden);
    ops.linear(.bf16, out, flat, sub.linear.w, sub.linear.b, h.t, e.hidden, h.c * h.w);
    return out;
}

/// cos, sin [n, dim] of positions pos0..: emb = cat(freqs, freqs), freqs = position x inv_freq in fp32.
fn rotary(a: std.mem.Allocator, dim: usize, theta: f64, pos0: usize, n: usize) ![2][]f32 {
    const cos = try a.alloc(f32, n * dim);
    const sin = try a.alloc(f32, n * dim);
    for (0..n) |i| for (0..dim) |j| {
        const idx = j % (dim / 2);
        const exponent = @as(f32, @floatFromInt(2 * idx)) / @as(f32, @floatFromInt(dim));
        const inv = 1.0 / @as(f32, @floatCast(std.math.pow(f64, @as(f32, @floatCast(theta)), exponent)));
        const f = @as(f32, @floatFromInt(pos0 + i)) * inv;
        cos[i * dim + j] = r16(@cos(@as(f64, f)));
        sin[i * dim + j] = r16(@sin(@as(f64, f)));
    };
    return .{ cos, sin };
}

/// [heads][n][dim] from rows [n, heads * dim] (view then transpose(1, 2)).
fn heads(a: std.mem.Allocator, x: []const f32, n: usize, nh: usize, dim: usize) ![]f32 {
    const out = try a.alloc(f32, x.len);
    for (0..nh) |h| for (0..n) |i| for (0..dim) |d| {
        out[(h * n + i) * dim + d] = x[(i * nh + h) * dim + d];
    };
    return out;
}

/// apply_rotary_pos_emb on [heads][n][dim] in place.
fn applyRope(a: std.mem.Allocator, x: []f32, n: usize, nh: usize, dim: usize, cos: []const f32, sin: []const f32) !void {
    const half = try a.alloc(f32, dim);
    defer a.free(half);
    for (0..nh) |h| for (0..n) |i| {
        const row = x[(h * n + i) * dim ..][0..dim];
        for (0..dim / 2) |d| {
            half[d] = -row[dim / 2 + d];
            half[dim / 2 + d] = row[d];
        }
        for (row, 0..) |*v, d| v.* = ops.add(.bf16, ops.mul(.bf16, v.*, cos[i * dim + d]), ops.mul(.bf16, half[d], sin[i * dim + d]));
    };
}

/// eager_attention_forward: q [nh][nq][dim], k/v [kvh][nk][dim] repeated, additive mask; out [nq, nh * dim].
fn eager(a: std.mem.Allocator, q: []const f32, k: []const f32, v: []const f32, nh: usize, kvh: usize, nq: usize, nk: usize, dim: usize, mask: ?[]const f32) ![]f32 {
    const rep = nh / kvh;
    const kk = try a.alloc(f32, nh * nk * dim);
    defer a.free(kk);
    const vv = try a.alloc(f32, nh * nk * dim);
    defer a.free(vv);
    for (0..kvh) |g| for (0..rep) |r| {
        @memcpy(kk[(g * rep + r) * nk * dim ..][0 .. nk * dim], k[g * nk * dim ..][0 .. nk * dim]);
        @memcpy(vv[(g * rep + r) * nk * dim ..][0 .. nk * dim], v[g * nk * dim ..][0 .. nk * dim]);
    };
    const scaling = std.math.pow(f64, @floatFromInt(dim), -0.5);
    const w = try a.alloc(f32, nk);
    defer a.free(w);
    const out = try a.alloc(f32, nq * nh * dim);
    for (0..nh) |h| for (0..nq) |i| {
        for (0..nk) |j| {
            var dot: f64 = 0;
            for (0..dim) |d| dot += @as(f64, q[(h * nq + i) * dim + d]) * @as(f64, kk[(h * nk + j) * dim + d]);
            w[j] = ops.scale(.bf16, r16(dot), scaling);
            if (mask) |m| w[j] = ops.add(.bf16, w[j], m[i * nk + j]);
        }
        var top: f64 = -std.math.inf(f64);
        for (w) |s| top = @max(top, s);
        var den: f64 = 0;
        for (w) |s| den += @exp(@as(f64, s) - top);
        for (w) |*s| s.* = r16(@exp(@as(f64, s.*) - top) / den);
        for (0..dim) |d| {
            var acc: f64 = 0;
            for (0..nk) |j| acc += @as(f64, w[j]) * @as(f64, vv[(h * nk + j) * dim + d]);
            out[(i * nh + h) * dim + d] = r16(acc);
        }
    };
    return out;
}

fn swiglu(a: std.mem.Allocator, f: wts.Ffn, x: []const f32, n: usize, h: usize, inter: usize) ![]f32 {
    const g = try a.alloc(f32, n * inter);
    defer a.free(g);
    const u = try a.alloc(f32, n * inter);
    defer a.free(u);
    ops.linear(.bf16, g, x, f.gate.w, f.gate.b, n, inter, h);
    ops.linear(.bf16, u, x, f.up.w, f.up.b, n, inter, h);
    for (g, u) |*p, q| p.* = ops.mul(.bf16, ops.silu(p.*), q);
    const out = try a.alloc(f32, n * h);
    ops.linear(.bf16, out, g, f.down.w, f.down.b, n, h, inter);
    return out;
}

fn norm(a: std.mem.Allocator, x: []const f32, w: []const f32, rows: usize, n: usize, eps: f64) ![]f32 {
    const out = try a.alloc(f32, x.len);
    ops.rmsNorm(out, x, w, rows, n, eps);
    return out;
}

/// q/k/v of one attention: [heads][n][dim] after the per-head norms.
fn qkv(a: std.mem.Allocator, at: wts.Attention, x: []const f32, kv_in: []const f32, n: usize, nk: usize, in_w: usize, nh: usize, kvh: usize, dim: usize, eps: f64) ![3][]f32 {
    const q = try a.alloc(f32, n * nh * dim);
    defer a.free(q);
    const k = try a.alloc(f32, nk * kvh * dim);
    defer a.free(k);
    const v = try a.alloc(f32, nk * kvh * dim);
    defer a.free(v);
    ops.linear(.bf16, q, x, at.q.w, at.q.b, n, nh * dim, in_w);
    ops.linear(.bf16, k, kv_in, at.k.w, at.k.b, nk, kvh * dim, in_w);
    ops.linear(.bf16, v, kv_in, at.v.w, at.v.b, nk, kvh * dim, in_w);
    const qn = try norm(a, q, at.q_norm, n * nh, dim, eps);
    defer a.free(qn);
    const kn = try norm(a, k, at.k_norm, nk * kvh, dim, eps);
    defer a.free(kn);
    return .{ try heads(a, qn, n, nh, dim), try heads(a, kn, nk, kvh, dim), try heads(a, v, nk, kvh, dim) };
}

/// Every mask row: keys from `valid` on (or past the query's position, `causal`) take bf16's lowest value.
fn maskOf(a: std.mem.Allocator, nq: usize, nk: usize, valid: usize, causal: bool) ![]f32 {
    const m = try a.alloc(f32, nq * nk);
    for (0..nq) |i| for (0..nk) |j| {
        m[i * nk + j] = if (j >= valid or (causal and j > i)) mask_min else 0;
    };
    return m;
}

fn add(x: []f32, y: []const f32, c: f64) void {
    for (x, y) |*p, q| p.* = ops.add(.bf16, p.*, if (c == 1.0) q else ops.scale(.bf16, q, c));
}

/// CohereAsrV2Encoder.forward; returns the out_norm rows and the hidden state after block `tap`.
pub fn encoder(a: std.mem.Allocator, c: Config, w: *const wts.Weights, mel: []const f32, frames: usize, valid: usize, tap: usize) ![2][]f32 {
    const e = c.encoder;
    var x = try subsampler(a, e, w.sub, mel, frames, valid);
    const t = x.len / e.hidden;
    const out_valid = e.frames(valid);
    const rope = try rotary(a, e.head_dim, e.rope_theta, 0, t);
    defer for (rope) |r| a.free(r);
    const mask = try maskOf(a, t, t, out_valid, false);
    defer a.free(mask);
    var tapped: ?[]f32 = null;
    for (w.encoder, 0..) |l, li| {
        const n1 = try norm(a, x, l.norm_ff1, t, e.hidden, e.eps);
        const f1 = try swiglu(a, l.ff1, n1, t, e.hidden, e.inter);
        add(x, f1, 0.5);
        a.free(n1);
        a.free(f1);
        const n2 = try norm(a, x, l.norm_att, t, e.hidden, e.eps);
        const at: wts.Attention = .{ .q = l.q, .k = l.k, .v = l.v, .o = l.o, .q_norm = l.q_norm, .k_norm = l.k_norm };
        const p = try qkv(a, at, n2, n2, t, t, e.hidden, e.heads, e.heads, e.head_dim, e.eps);
        try applyRope(a, p[0], t, e.heads, e.head_dim, rope[0], rope[1]);
        try applyRope(a, p[1], t, e.heads, e.head_dim, rope[0], rope[1]);
        const o = try eager(a, p[0], p[1], p[2], e.heads, e.heads, t, t, e.head_dim, mask);
        for (p) |m| a.free(m);
        const proj = try a.alloc(f32, t * e.hidden);
        ops.linear(.bf16, proj, o, l.o.w, l.o.b, t, e.hidden, e.attnWidth());
        add(x, proj, 1.0);
        for ([_][]f32{ n2, o, proj }) |m| a.free(m);
        const n3 = try norm(a, x, l.norm_conv, t, e.hidden, e.eps);
        const cv = try convModule(a, e, l, n3, t, out_valid);
        add(x, cv, 1.0);
        a.free(n3);
        a.free(cv);
        const n4 = try norm(a, x, l.norm_ff2, t, e.hidden, e.eps);
        const f2 = try swiglu(a, l.ff2, n4, t, e.hidden, e.inter);
        add(x, f2, 0.5);
        a.free(n4);
        a.free(f2);
        if (li == tap) tapped = try a.dupe(f32, x);
    }
    const out = try norm(a, x, w.out_norm, t, e.hidden, e.eps);
    a.free(x);
    x = out;
    return .{ x, tapped orelse return error.NoTap };
}

/// CohereAsrV2EncoderConvolutionModule.forward over (channels, frames).
fn convModule(a: std.mem.Allocator, e: cfg.Encoder, l: wts.EncoderLayer, x: []const f32, t: usize, valid: usize) ![]f32 {
    const h = e.hidden;
    const k = e.conv_kernel;
    const pw = try a.alloc(f32, 2 * h * t);
    defer a.free(pw);
    for (0..2 * h) |o| for (0..t) |i| {
        var acc: f64 = 0;
        for (0..h) |ci| acc += @as(f64, x[i * h + ci]) * @as(f64, l.pw1.w[o * h + ci]);
        if (l.pw1.b) |b| acc += b[o];
        pw[o * t + i] = r16(acc);
    };
    const g = try a.alloc(f32, h * t);
    defer a.free(g);
    for (0..h) |ch| for (0..t) |i| {
        g[ch * t + i] = if (i >= valid) 0 else ops.glu(pw[ch * t + i], pw[(h + ch) * t + i]);
    };
    const y = try a.alloc(f32, h * t);
    defer a.free(y);
    const eps: f64 = @as(f32, 1e-5);
    for (0..h) |ch| for (0..t) |i| {
        var acc: f64 = 0;
        for (0..k) |j| {
            const at = @as(isize, @intCast(i + j)) - @as(isize, @intCast(k / 2));
            if (at < 0 or at >= t) continue;
            acc += @as(f64, g[ch * t + @as(usize, @intCast(at))]) * @as(f64, l.dw.w[ch * k + j]);
        }
        if (l.dw.b) |b| acc += b[ch];
        const conv = r16(acc);
        const bn = r16((@as(f64, conv) - l.bn.mean[ch]) / @sqrt(@as(f64, l.bn.variance[ch]) + eps) * l.bn.weight[ch] + l.bn.bias[ch]);
        y[ch * t + i] = ops.silu(bn);
    };
    const out = try a.alloc(f32, t * h);
    for (0..h) |o| for (0..t) |i| {
        var acc: f64 = 0;
        for (0..h) |ci| acc += @as(f64, y[ci * t + i]) * @as(f64, l.pw2.w[o * h + ci]);
        if (l.pw2.b) |b| acc += b[o];
        out[i * h + o] = r16(acc);
    };
    return out;
}

/// CohereAsrV2ForConditionalGeneration.forward's logits [ids.len, vocab] from encoder rows, without a cache.
pub fn logits(a: std.mem.Allocator, c: Config, w: *const wts.Weights, enc: []const f32, frames: usize, valid: usize, ids: []const u32) ![]f32 {
    const d = c.decoder;
    const n = ids.len;
    const kv_in = try a.alloc(f32, frames * d.hidden);
    defer a.free(kv_in);
    ops.linear(.bf16, kv_in, enc, w.projector, null, frames, d.hidden, c.encoder.hidden);
    const x = try a.alloc(f32, n * d.hidden);
    defer a.free(x);
    for (ids, 0..) |id, i| @memcpy(x[i * d.hidden ..][0..d.hidden], w.embed[id * d.hidden ..][0..d.hidden]);
    const rope = try rotary(a, d.head_dim, d.rope_theta, 0, n);
    defer for (rope) |r| a.free(r);
    const causal = try maskOf(a, n, n, n, true);
    defer a.free(causal);
    const cross_mask = try maskOf(a, n, frames, valid, false);
    defer a.free(cross_mask);
    for (w.decoder) |l| {
        const n1 = try norm(a, x, l.input_norm, n, d.hidden, d.eps);
        const p = try qkv(a, l.self_attn, n1, n1, n, n, d.hidden, d.heads, d.kv_heads, d.head_dim, d.eps);
        try applyRope(a, p[0], n, d.heads, d.head_dim, rope[0], rope[1]);
        try applyRope(a, p[1], n, d.kv_heads, d.head_dim, rope[0], rope[1]);
        const o = try eager(a, p[0], p[1], p[2], d.heads, d.kv_heads, n, n, d.head_dim, causal);
        for (p) |m| a.free(m);
        try project(a, x, o, l.self_attn.o, n, d.hidden, d.qWidth());
        a.free(n1);
        const n2 = try norm(a, x, l.post_attn_norm, n, d.hidden, d.eps);
        const q = try qkv(a, l.cross, n2, kv_in, n, frames, d.hidden, d.heads, d.heads, d.head_dim, d.eps);
        const co = try eager(a, q[0], q[1], q[2], d.heads, d.heads, n, frames, d.head_dim, cross_mask);
        for (q) |m| a.free(m);
        try project(a, x, co, l.cross.o, n, d.hidden, d.qWidth());
        a.free(n2);
        const n3 = try norm(a, x, l.final_norm, n, d.hidden, d.eps);
        const m = try swiglu(a, l.mlp, n3, n, d.hidden, d.inter);
        add(x, m, 1.0);
        a.free(n3);
        a.free(m);
    }
    const fin = try norm(a, x, w.norm, n, d.hidden, d.eps);
    defer a.free(fin);
    const out = try a.alloc(f32, n * d.vocab);
    ops.linear(.bf16, out, fin, w.head, null, n, d.vocab, d.hidden);
    return out;
}

/// o_proj of `o` (freed here) added to the residual `x`.
fn project(a: std.mem.Allocator, x: []f32, o: []f32, lin: wts.Linear, n: usize, h: usize, width: usize) !void {
    defer a.free(o);
    const proj = try a.alloc(f32, n * h);
    defer a.free(proj);
    ops.linear(.bf16, proj, o, lin.w, lin.b, n, h, width);
    add(x, proj, 1.0);
}

/// Conv1d over channels-first x [ic][n] into [oc][n], 'same' padding of dilation * (k / 2), fp32 stores.
fn conv1dCf(a: std.mem.Allocator, x: []const f32, ic: usize, n: usize, wt: wts.Linear, oc: usize, k: usize, dil: usize) ![]f32 {
    const out = try a.alloc(f32, oc * n);
    for (0..oc) |o| for (0..n) |i| {
        var acc: f64 = 0;
        for (0..ic) |ci| for (0..k) |j| {
            const at = @as(isize, @intCast(i + j * dil)) - @as(isize, @intCast(dil * (k / 2)));
            if (at < 0 or at >= n) continue;
            acc += @as(f64, x[ci * n + @as(usize, @intCast(at))]) * @as(f64, wt.w[(o * ic + ci) * k + j]);
        };
        if (wt.b) |b| acc += b[o];
        out[o * n + i] = ops.r32(acc);
    };
    return out;
}

/// CohereAsrV2AlignmentHead.forward's word boundary logits [mel_frames, 2], channels-first throughout.
pub fn boundary(a: std.mem.Allocator, c: Config, w: *const wts.Weights, tap: []const f32, frames: usize, mel: []const f32, mel_frames: usize, valid: usize) ![]f32 {
    const al = c.alignment;
    const aw = al.hidden;
    const f = c.encoder.sub_factor;
    const n = mel_frames;
    const proj = try a.alloc(f32, frames * aw);
    defer a.free(proj);
    ops.linear(.f32, proj, tap, w.alignment.enc_proj.w, w.alignment.enc_proj.b, frames, aw, c.encoder.hidden);
    // [frames, f, aw] flattened to [frames * f, aw], padded with zero rows to n, cut to n, then transposed
    const spread = try a.alloc(f32, @max(frames * f, n) * aw);
    defer a.free(spread);
    @memset(spread, 0);
    for (0..frames) |t| for (0..f) |s| for (0..aw) |ch| {
        spread[(t * f + s) * aw + ch] = ops.add(.f32, proj[t * aw + ch], w.alignment.subframe[s * aw + ch]);
    };
    const mel_cf = try a.alloc(f32, c.encoder.mels * n);
    defer a.free(mel_cf);
    for (0..n) |i| for (0..c.encoder.mels) |m| {
        mel_cf[m * n + i] = mel[i * c.encoder.mels + m];
    };
    const melp = try conv1dCf(a, mel_cf, c.encoder.mels, n, w.alignment.mel_proj, aw, 5, 1);
    defer a.free(melp);
    const h = try a.alloc(f32, aw * n);
    defer a.free(h);
    for (0..aw) |ch| for (0..n) |i| {
        h[ch * n + i] = ops.add(.f32, spread[i * aw + ch], melp[ch * n + i]);
    };
    const normed = try a.alloc(f32, aw * n);
    defer a.free(normed);
    for (w.alignment.blocks[0..al.blocks], al.dilations[0..al.blocks]) |b, dil| {
        // MaskedGroupNorm, one group: torch.masked mean and biased var over the unmasked entries
        var sum: f64 = 0;
        for (0..aw) |ch| for (0..valid) |i| {
            sum += h[ch * n + i];
        };
        const cnt: f64 = @floatFromInt(aw * valid);
        var sq: f64 = 0;
        for (0..aw) |ch| for (0..valid) |i| {
            sq += (h[ch * n + i] - sum / cnt) * (h[ch * n + i] - sum / cnt);
        };
        const mean = ops.r32(sum / cnt);
        const std_ = ops.r32(@sqrt(@as(f64, ops.r32(@as(f64, ops.r32(sq / cnt)) + @as(f32, 1e-5)))));
        for (0..aw) |ch| for (0..n) |i| {
            const z = ops.r32(@as(f64, ops.r32(@as(f64, h[ch * n + i]) - mean)) / std_);
            const y = ops.add(.f32, ops.mul(.f32, z, b.norm_w[ch]), b.norm_b[ch]);
            normed[ch * n + i] = y * @as(f32, if (i < valid) 1 else 0);
        };
        const conv = try conv1dCf(a, normed, aw, n, b.conv, aw, al.kernel, dil);
        defer a.free(conv);
        for (conv) |*v| v.* = ops.gelu32(v.*);
        const pw = try conv1dCf(a, conv, aw, n, b.pointwise, aw, 1, 1);
        defer a.free(pw);
        for (h, pw) |*p, q| p.* = ops.add(.f32, p.*, q);
    }
    const cls = try conv1dCf(a, h, aw, n, w.alignment.classifier, 2, 1, 1);
    defer a.free(cls);
    const out = try a.alloc(f32, n * 2);
    for (0..n) |i| for (0..2) |o| {
        out[i * 2 + o] = cls[o * n + i] * @as(f32, if (i < valid) 1 else 0);
    };
    return out;
}
