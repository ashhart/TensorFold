//! The Conformer encoder: masked conv subsampler, Macaron blocks (rotary attention, depthwise conv), output norm.
const std = @import("std");
const cfg = @import("config.zig");
const ops = @import("ops.zig");
const wts = @import("weights.zig");
const Config = cfg.Config;
const Weights = wts.Weights;

pub const Output = struct {
    /// [frames, hidden] after out_norm.
    hidden: []f32,
    frames: usize,
    /// Encoder frames covering the valid mel frames: the keys the decoder's cross-attention sees.
    valid: usize,
    /// Block outputs before out_norm, one per requested tap (the alignment heads read two).
    taps: [2]?[]f32 = .{ null, null },

    pub fn deinit(o: Output, a: std.mem.Allocator) void {
        a.free(o.hidden);
        for (o.taps) |t| if (t) |x| a.free(x);
    }
};

/// The reference's _get_subsampling_output_length: floor((n + add_pad) / stride + 1) per layer in fp32.
pub fn maskLength(e: cfg.Encoder, n: usize) usize {
    const add_pad: f32 = @floatFromInt(@as(i64, (e.sub_kernel - 1) / 2 * 2) - @as(i64, e.sub_kernel));
    var x: f32 = @floatFromInt(n);
    for (0..e.sub_layers) |_| x = @floor((x + add_pad) / @as(f32, @floatFromInt(e.sub_stride)) + 1.0);
    return @intFromFloat(@max(x, 0));
}

/// Encodes mel [frames, mels] whose first `valid` frames are real; keeps the pre-norm outputs of up to two `taps`.
pub fn encode(a: std.mem.Allocator, c: Config, w: *const Weights, mel: []const f32, frames: usize, valid: usize, taps: []const u32) !Output {
    const e = c.encoder;
    if (frames == 0 or valid == 0 or valid > frames) return error.NoAudio;
    if (mel.len != frames * e.mels) return error.BadMelShape;
    if (taps.len > 2) return error.TooManyTaps;
    const t = e.frames(frames);
    if (t == 0) return error.NoAudio;
    const x = try subsample(a, e, &w.sub, mel, frames, valid);
    errdefer a.free(x);
    var out: Output = .{ .hidden = x, .frames = t, .valid = maskLength(e, valid) };
    errdefer for (out.taps) |tp| if (tp) |m| a.free(m);
    const rope = try ops.Rope.init(a, e.head_dim, e.rope_theta);
    defer rope.deinit(a);
    var s = try Scratch.init(a, e, t);
    defer s.deinit(a);
    for (0..t) |i| rope.at(i, s.cos[i * e.head_dim ..][0..e.head_dim], s.sin[i * e.head_dim ..][0..e.head_dim]);
    for (w.encoder, 0..) |*l, li| {
        try block(a, e, l, x, &s, rope, t, out.valid);
        for (taps, 0..) |tap, k| if (tap == li) {
            out.taps[k] = try a.dupe(f32, x);
        };
    }
    ops.rmsNorm(s.normed, x, w.out_norm, t, e.hidden, e.eps);
    @memcpy(x, s.normed);
    return out;
}

const Scratch = struct {
    normed: []f32,
    tmp: []f32,
    wide: []f32,
    wide2: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn: []f32,
    cos: []f32,
    sin: []f32,

    const fields = .{ "normed", "tmp", "wide", "wide2", "q", "k", "v", "attn", "cos", "sin" };

    fn init(a: std.mem.Allocator, e: cfg.Encoder, t: usize) !Scratch {
        const h = e.hidden;
        const aw = e.attnWidth();
        const wide = @max(e.inter, 2 * h);
        var s: Scratch = undefined;
        inline for (fields) |f| @field(s, f) = &.{};
        errdefer s.deinit(a);
        inline for (.{ .{ "normed", h }, .{ "tmp", h }, .{ "wide", wide }, .{ "wide2", wide }, .{ "q", aw }, .{ "k", aw }, .{ "v", aw }, .{ "attn", aw }, .{ "cos", e.head_dim }, .{ "sin", e.head_dim } }) |f| {
            @field(s, f[0]) = try a.alloc(f32, t * f[1]);
        }
        return s;
    }

    fn deinit(s: *Scratch, a: std.mem.Allocator) void {
        inline for (fields) |f| a.free(@field(s, f));
    }
};

/// down(silu(gate(x)) * up(x)) into `out`.
fn ffn(f: wts.Ffn, out: []f32, x: []const f32, s: *Scratch, rows: usize, h: usize, inter: usize) void {
    ops.linear(.bf16, s.wide, x, f.gate.w, f.gate.b, rows, inter, h);
    ops.linear(.bf16, s.wide2, x, f.up.w, f.up.b, rows, inter, h);
    for (s.wide[0 .. rows * inter], s.wide2[0 .. rows * inter]) |*g, u| g.* = ops.mul(.bf16, ops.silu(g.*), u);
    ops.linear(.bf16, out, s.wide, f.down.w, f.down.b, rows, h, inter);
}

fn block(a: std.mem.Allocator, e: cfg.Encoder, l: *const wts.EncoderLayer, x: []f32, s: *Scratch, rope: ops.Rope, t: usize, valid: usize) !void {
    const h = e.hidden;
    ops.rmsNorm(s.normed, x, l.norm_ff1, t, h, e.eps);
    ffn(l.ff1, s.tmp, s.normed, s, t, h, e.inter);
    ops.residual(x, s.tmp[0 .. t * h], 0.5);
    ops.rmsNorm(s.normed, x, l.norm_att, t, h, e.eps);
    try selfAttention(a, e, l, s, rope, t, valid);
    ops.residual(x, s.tmp[0 .. t * h], 1.0);
    ops.rmsNorm(s.normed, x, l.norm_conv, t, h, e.eps);
    convModule(e, l, s, t, valid);
    ops.residual(x, s.tmp[0 .. t * h], 1.0);
    ops.rmsNorm(s.normed, x, l.norm_ff2, t, h, e.eps);
    ffn(l.ff2, s.tmp, s.normed, s, t, h, e.inter);
    ops.residual(x, s.tmp[0 .. t * h], 0.5);
}

/// Per-head q/k RMSNorm before rotary, bidirectional over the valid frames, o_proj with its bias, into s.tmp.
fn selfAttention(a: std.mem.Allocator, e: cfg.Encoder, l: *const wts.EncoderLayer, s: *Scratch, rope: ops.Rope, t: usize, valid: usize) !void {
    const h = e.hidden;
    const aw = e.attnWidth();
    const hd = e.head_dim;
    ops.linear(.bf16, s.q, s.normed, l.q.w, l.q.b, t, aw, h);
    ops.linear(.bf16, s.k, s.normed, l.k.w, l.k.b, t, aw, h);
    ops.linear(.bf16, s.v, s.normed, l.v.w, l.v.b, t, aw, h);
    ops.rmsNorm(s.attn, s.q, l.q_norm, t * e.heads, hd, e.eps);
    @memcpy(s.q, s.attn);
    ops.rmsNorm(s.attn, s.k, l.k_norm, t * e.heads, hd, e.eps);
    @memcpy(s.k, s.attn);
    for (0..t) |i| for (0..e.heads) |head| {
        const cos = s.cos[i * hd ..][0..hd];
        const sin = s.sin[i * hd ..][0..hd];
        rope.apply(s.q[(i * e.heads + head) * hd ..][0..hd], cos, sin);
        rope.apply(s.k[(i * e.heads + head) * hd ..][0..hd], cos, sin);
    };
    try ops.attention(a, s.attn, s.q, s.k, s.v, t, t, e.heads, e.heads, hd, .{ .prefix = valid });
    ops.linear(.bf16, s.tmp, s.attn, l.o.w, l.o.b, t, h, aw);
}

/// pointwise (2h) -> GLU -> padded frames zeroed -> depthwise 'same' conv -> BatchNorm (eval) -> SiLU -> pointwise.
fn convModule(e: cfg.Encoder, l: *const wts.EncoderLayer, s: *Scratch, t: usize, valid: usize) void {
    const h = e.hidden;
    const k = e.conv_kernel;
    const pad = (k - 1) / 2;
    ops.linear(.bf16, s.wide, s.normed, l.pw1.w, l.pw1.b, t, 2 * h, h);
    const g = s.wide2[0 .. t * h];
    for (0..t) |i| for (0..h) |ch| {
        g[i * h + ch] = if (i < valid) ops.glu(s.wide[i * 2 * h + ch], s.wide[i * 2 * h + h + ch]) else 0;
    };
    const eps: f64 = @as(f32, @floatCast(cfg.batch_norm_eps));
    for (0..t) |i| for (0..h) |ch| {
        var acc: f64 = 0;
        for (0..k) |tap| {
            if (i + tap < pad or i + tap - pad >= t) continue;
            acc += @as(f64, l.dw.w[ch * k + tap]) * @as(f64, g[(i + tap - pad) * h + ch]);
        }
        if (l.dw.b) |b| acc += b[ch];
        const y: f64 = ops.r16(acc);
        const bn = l.bn;
        const z = (y - bn.mean[ch]) / @sqrt(@as(f64, bn.variance[ch]) + eps) * bn.weight[ch] + bn.bias[ch];
        s.normed[i * h + ch] = ops.silu(ops.r16(z));
    };
    ops.linear(.bf16, s.tmp, s.normed, l.pw2.w, l.pw2.b, t, h, h);
}

/// Conv2d over [rows, cols, ic] channels-last, weight [oc, ic / groups, k, k], each output one bf16 store.
fn conv2d(a: std.mem.Allocator, x: []const f32, rows: usize, cols: usize, ic: usize, oc: usize, groups: usize, k: usize, stride: usize, pad: usize, w: wts.Linear) !struct { y: []f32, rows: usize, cols: usize } {
    const or_ = (rows + 2 * pad - k) / stride + 1;
    const ocols = (cols + 2 * pad - k) / stride + 1;
    const y = try a.alloc(f32, or_ * ocols * oc);
    const ig = ic / groups;
    const og = oc / groups;
    for (0..or_) |r| for (0..ocols) |col| for (0..oc) |o| {
        const g = o / og;
        var acc: f64 = 0;
        for (0..ig) |ci| for (0..k) |kr| for (0..k) |kc| {
            const rr = r * stride + kr;
            const cc = col * stride + kc;
            if (rr < pad or rr - pad >= rows or cc < pad or cc - pad >= cols) continue;
            const xv = x[((rr - pad) * cols + (cc - pad)) * ic + g * ig + ci];
            acc += @as(f64, xv) * @as(f64, w.w[((o * ig + ci) * k + kr) * k + kc]);
        };
        if (w.b) |b| acc += b[o];
        y[(r * ocols + col) * oc + o] = ops.r16(acc);
    };
    return .{ .y = y, .rows = or_, .cols = ocols };
}

/// Rows from `len` on times zero, as the reference multiplies by its length mask after each Conv2d.
fn maskRows(x: []f32, len: usize, row: usize) void {
    if (len * row >= x.len) return;
    for (x[len * row ..]) |*v| v.* *= 0;
}

fn subsample(a: std.mem.Allocator, e: cfg.Encoder, sub: *const wts.Subsampler, mel: []const f32, frames: usize, valid: usize) ![]f32 {
    const ch = e.sub_channels;
    const in = try a.dupe(f32, mel);
    defer a.free(in);
    maskRows(in, valid, e.mels);
    var len = valid;
    var cur = try conv2d(a, in, frames, e.mels, 1, ch, 1, e.sub_kernel, e.sub_stride, e.subPad(), sub.conv0);
    defer a.free(cur.y);
    len = e.convOut(len);
    maskRows(cur.y, len, cur.cols * ch);
    for (cur.y) |*v| v.* = ops.silu(v.*);
    for (0..e.sub_layers - 1) |i| {
        const dw = try conv2d(a, cur.y, cur.rows, cur.cols, ch, ch, ch, e.sub_kernel, e.sub_stride, e.subPad(), sub.dw[i]);
        a.free(cur.y);
        cur = dw;
        len = e.convOut(len);
        maskRows(cur.y, len, cur.cols * ch);
        const pw = try a.alloc(f32, cur.y.len);
        ops.linear(.bf16, pw, cur.y, sub.pw[i].w, sub.pw[i].b, cur.rows * cur.cols, ch, ch);
        a.free(cur.y);
        cur.y = pw;
        maskRows(cur.y, len, cur.cols * ch);
        for (cur.y) |*v| v.* = ops.silu(v.*);
    }
    // (rows, cols, ch) -> (rows, ch * cols): the reference's transpose(1, 2).reshape over (batch, ch, rows, cols)
    const flat = try a.alloc(f32, cur.rows * ch * cur.cols);
    defer a.free(flat);
    for (0..cur.rows) |r| for (0..ch) |c| for (0..cur.cols) |col| {
        flat[(r * ch + c) * cur.cols + col] = cur.y[(r * cur.cols + col) * ch + c];
    };
    const out = try a.alloc(f32, cur.rows * e.hidden);
    ops.linear(.bf16, out, flat, sub.linear.w, sub.linear.b, cur.rows, e.hidden, ch * cur.cols);
    return out;
}

test "maskLength is the conv length for odd kernels, down to zero" {
    const e = (cfg.Encoder){ .hidden = 8, .layers = 1, .heads = 2, .head_dim = 4, .inter = 8, .eps = 1e-6, .rope_theta = 1e4, .attention_bias = false, .mlp_bias = true, .conv_bias = true, .conv_kernel = 3, .sub_factor = 8, .sub_layers = 3, .sub_channels = 2, .sub_kernel = 3, .sub_stride = 2, .mels = 16 };
    for (0..300) |n| try std.testing.expectEqual(e.frames(n), maskLength(e, n));
    try std.testing.expectEqual(@as(usize, 1), e.frames(1));
    try std.testing.expectEqual(@as(usize, 13), e.frames(100));
}
