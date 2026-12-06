//! Parakeet's FastConformer encoder, host f32 reference: subsampling, attention, convolution.
const std = @import("std");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const Config = cfg.Config;
const Weights = wts.Weights;
const Layer = wts.Layer;

pub fn outputLength(frames: usize) usize {
    return frames / 8 + @intFromBool(frames % 8 != 0);
}

pub const Encoder = struct {
    gpa: std.mem.Allocator,
    c: Config,
    w: *const Weights,

    pub fn init(gpa: std.mem.Allocator, c: Config, w: *const Weights) Encoder {
        return .{ .gpa = gpa, .c = c, .w = w };
    }

    /// The encoder rows of mel [frames][mels]; rows past outputLength(valid) are zero.
    pub fn encode(self: *Encoder, mel: []const f32, frames: usize, valid: usize) ![]f32 {
        const c = self.c;
        const d = c.encoder.d;
        if (frames == 0 or valid == 0 or valid > frames) return error.AudioTooShort;
        const elems = std.math.mul(usize, frames, c.encoder.mels) catch return error.SequenceTooLong;
        if (mel.len < elems) return error.BadMelShape;
        const t = outputLength(frames);
        const vout = outputLength(valid);
        if (t > c.encoder.max_positions) return error.SequenceTooLong;
        const input = try self.gpa.alloc(f32, elems);
        defer self.gpa.free(input);
        @memcpy(input, mel[0..elems]);
        for (valid..frames) |row| @memset(input[row * c.encoder.mels ..][0..c.encoder.mels], 0);
        var x = try self.subsample(input, frames, t);
        errdefer self.gpa.free(x);
        const pos = try positions(self.gpa, d, t);
        defer self.gpa.free(pos);
        const normed = try self.gpa.alloc(f32, t * d);
        defer self.gpa.free(normed);
        const tmp = try self.gpa.alloc(f32, t * d);
        defer self.gpa.free(tmp);
        for (self.w.layers) |*l| {
            try layerForward(self.gpa, c, l, x, normed, tmp, pos, t, vout);
        }
        for (vout..t) |row| @memset(x[row * d ..][0..d], 0);
        return x;
    }

    fn subsample(self: *Encoder, mel: []const f32, frames: usize, t: usize) ![]f32 {
        const c = self.c.encoder;
        const s = &self.w.sub;
        const h = try conv2d(self.gpa, mel, frames, c.mels, 1, c.channels, 1, 3, 2, 1, s.conv0_w, s.conv0_b);
        defer self.gpa.free(h);
        var w = c.mels / 2;
        var hh = (frames + 1) / 2;
        std.debug.assert(h.len == hh * w * c.channels);
        relu(h);
        const h1 = try conv2d(self.gpa, h, hh, w, c.channels, c.channels, c.channels, 3, 2, 1, s.conv2_w, s.conv2_b);
        defer self.gpa.free(h1);
        hh = (hh + 1) / 2;
        w = (w + 1) / 2;
        const h2 = try conv2d(self.gpa, h1, hh, w, c.channels, c.channels, 1, 1, 1, 0, s.conv3_w, s.conv3_b);
        defer self.gpa.free(h2);
        relu(h2);
        const h3 = try conv2d(self.gpa, h2, hh, w, c.channels, c.channels, c.channels, 3, 2, 1, s.conv5_w, s.conv5_b);
        defer self.gpa.free(h3);
        hh = (hh + 1) / 2;
        w = (w + 1) / 2;
        const h4 = try conv2d(self.gpa, h3, hh, w, c.channels, c.channels, 1, 1, 1, 0, s.conv6_w, s.conv6_b);
        defer self.gpa.free(h4);
        relu(h4);
        std.debug.assert(hh == t);
        const flat = try self.gpa.alloc(f32, t * c.channels * w);
        defer self.gpa.free(flat);
        for (0..t) |row| for (0..c.channels) |ch| for (0..w) |col| {
            flat[row * c.channels * w + ch * w + col] = h4[row * w * c.channels + col * c.channels + ch];
        };
        const out = try self.gpa.alloc(f32, t * c.d);
        errdefer self.gpa.free(out);
        linear(out, flat, s.linear_w, s.linear_b, t, c.d, c.channels * w);
        return out;
    }
};

fn layerForward(gpa: std.mem.Allocator, c: Config, l: *const Layer, x: []f32, normed: []f32, tmp: []f32, pos: []const f32, t: usize, valid: usize) !void {
    const d = c.encoder.d;
    const ffn = c.encoder.ffn;
    layerNorm(normed, x, l.norm_ff1.weight, l.norm_ff1.bias, t, d, 1e-5);
    {
        const wide = try gpa.alloc(f32, t * ffn);
        defer gpa.free(wide);
        linear(wide, normed, l.ff1_in, null, t, ffn, d);
        silu(wide);
        linear(tmp, wide, l.ff1_out, null, t, d, ffn);
        addScaled(x, tmp, 0.5);
    }
    layerNorm(normed, x, l.norm_att.weight, l.norm_att.bias, t, d, 1e-5);
    try attention(gpa, c, l, normed, tmp, pos, t, valid);
    addScaled(x, tmp, 1.0);
    layerNorm(normed, x, l.norm_conv.weight, l.norm_conv.bias, t, d, 1e-5);
    try convModule(gpa, c, l, normed, tmp, t, valid);
    addScaled(x, tmp, 1.0);
    layerNorm(normed, x, l.norm_ff2.weight, l.norm_ff2.bias, t, d, 1e-5);
    {
        const wide = try gpa.alloc(f32, t * ffn);
        defer gpa.free(wide);
        linear(wide, normed, l.ff2_in, null, t, ffn, d);
        silu(wide);
        linear(tmp, wide, l.ff2_out, null, t, d, ffn);
        addScaled(x, tmp, 0.5);
    }
    layerNorm(tmp, x, l.norm_out.weight, l.norm_out.bias, t, d, 1e-5);
    @memcpy(x, tmp);
}

fn attention(gpa: std.mem.Allocator, c: Config, l: *const Layer, x: []const f32, out: []f32, pos: []const f32, t: usize, valid: usize) !void {
    const d = c.encoder.d;
    const h = c.encoder.heads;
    const dim = c.encoder.headDim();
    const p = 2 * t - 1;
    const q = try gpa.alloc(f32, t * d);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, t * d);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, t * d);
    defer gpa.free(v);
    linear(q, x, l.q, null, t, d, d);
    linear(k, x, l.k, null, t, d, d);
    linear(v, x, l.v, null, t, d, d);
    const rk = try gpa.alloc(f32, p * d);
    defer gpa.free(rk);
    linear(rk, pos, l.rel_k, null, p, d, d);
    const raw = try gpa.alloc(f32, t * p);
    defer gpa.free(raw);
    const bd = try gpa.alloc(f32, t * p);
    defer gpa.free(bd);
    const scores = try gpa.alloc(f64, t);
    defer gpa.free(scores);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(dim)));
    const acc = try gpa.alloc(f32, d);
    defer gpa.free(acc);
    for (0..h) |head| {
        for (0..t) |i| for (0..p) |j| {
            var s: f64 = 0;
            for (0..dim) |e| {
                const qv = @as(f64, q[i * d + head * dim + e]) + @as(f64, l.bias_v[head * dim + e]);
                s += qv * @as(f64, rk[j * d + head * dim + e]);
            }
            raw[i * p + j] = @floatCast(s);
        };
        relShift(bd, raw, t);
        for (0..t) |i| {
            var max: f64 = -std.math.inf(f64);
            for (0..t) |j| {
                var s = -std.math.inf(f64);
                if (j < valid) {
                    var dot: f64 = 0;
                    for (0..dim) |e| {
                        const qv = @as(f64, q[i * d + head * dim + e]) + @as(f64, l.bias_u[head * dim + e]);
                        dot += qv * @as(f64, k[j * d + head * dim + e]);
                    }
                    s = dot * scale + @as(f64, bd[i * p + j]) * scale;
                }
                scores[j] = s;
                max = @max(max, s);
            }
            var sum: f64 = 0;
            for (scores) |*s| {
                s.* = @exp(s.* - max);
                sum += s.*;
            }
            @memset(acc, 0);
            for (0..t) |j| {
                const a: f32 = @floatCast(scores[j] / sum);
                for (0..dim) |e| acc[e] += a * v[j * d + head * dim + e];
            }
            @memcpy(out[i * d + head * dim ..][0..dim], acc[0..dim]);
        }
    }
    const projected = try gpa.alloc(f32, t * d);
    defer gpa.free(projected);
    linear(projected, out, l.o, null, t, d, d);
    @memcpy(out, projected);
}

fn convModule(gpa: std.mem.Allocator, c: Config, l: *const Layer, x: []const f32, out: []f32, t: usize, valid: usize) !void {
    const d = c.encoder.d;
    const k = c.encoder.conv_kernel;
    const pw = try gpa.alloc(f32, t * 2 * d);
    defer gpa.free(pw);
    linear(pw, x, l.conv_pw1, null, t, 2 * d, d);
    const glu = try gpa.alloc(f32, t * d);
    defer gpa.free(glu);
    for (0..t) |i| for (0..d) |ch| {
        const a = pw[i * 2 * d + ch];
        const b = pw[i * 2 * d + d + ch];
        glu[i * d + ch] = a * sigmoid(b);
    };
    for (valid..t) |i| @memset(glu[i * d ..][0..d], 0);
    const conv = try gpa.alloc(f32, t * d);
    defer gpa.free(conv);
    const pad = k / 2;
    for (0..t) |i| for (0..d) |ch| {
        var s: f64 = 0;
        for (0..k) |tap| {
            const row = @as(isize, @intCast(i)) + @as(isize, @intCast(tap)) - @as(isize, @intCast(pad));
            if (row < 0 or row >= @as(isize, @intCast(t))) continue;
            s += @as(f64, l.conv_dw[ch * k + tap]) * @as(f64, glu[@as(usize, @intCast(row)) * d + ch]);
        }
        conv[i * d + ch] = @floatCast(s);
    };
    for (0..t * d) |i| {
        const ch = i % d;
        const v = (@as(f64, conv[i]) - @as(f64, l.bn.mean[ch])) / @sqrt(@as(f64, l.bn.variance[ch]) + 1e-5);
        conv[i] = @floatCast(v * @as(f64, l.bn.weight[ch]) + @as(f64, l.bn.bias[ch]));
    }
    silu(conv);
    linear(out, conv, l.conv_pw2, null, t, d, d);
}

/// The Transformer-XL relative shift: pad(1, 0) / view / drop first row, [t][2t-1] -> [t][t].
pub fn relShift(out: []f32, raw: []const f32, t: usize) void {
    const p = 2 * t - 1;
    for (0..t) |i| for (0..p) |j| {
        const f = i * p + j;
        const r = 1 + f / t;
        const c = f % t;
        const idx = r * t + c;
        const t2 = idx / (2 * t);
        const k2 = idx % (2 * t);
        out[i * p + j] = if (k2 == 0) 0 else raw[t2 * p + (k2 - 1)];
    };
}

/// Interleaved sin/cos relative positions, (t-1) down to -(t-1): [2t-1][d].
pub fn positions(gpa: std.mem.Allocator, d: usize, t: usize) ![]f32 {
    const p = 2 * t - 1;
    const out = try gpa.alloc(f32, p * d);
    errdefer gpa.free(out);
    for (0..p) |j| {
        const pos = @as(f64, @floatFromInt(t - 1)) - @as(f64, @floatFromInt(j));
        for (0..d / 2) |i| {
            const inv = std.math.pow(f64, 10000.0, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(d)));
            out[j * d + 2 * i] = @floatCast(@sin(pos * inv));
            out[j * d + 2 * i + 1] = @floatCast(@cos(pos * inv));
        }
    }
    return out;
}

pub fn linear(y: []f32, x: []const f32, w: []const f32, b: ?[]const f32, rows: usize, n: usize, k: usize) void {
    for (0..rows) |r| for (0..n) |o| {
        var s: f64 = 0;
        const xr = x[r * k ..][0..k];
        const wr = w[o * k ..][0..k];
        for (xr, wr) |a, c| s += @as(f64, a) * @as(f64, c);
        if (b) |bias| s += @as(f64, bias[o]);
        y[r * n + o] = @floatCast(s);
    };
}

pub fn layerNorm(y: []f32, x: []const f32, weight: []const f32, bias: []const f32, rows: usize, width: usize, eps: f32) void {
    for (0..rows) |r| {
        const xr = x[r * width ..][0..width];
        var mean: f64 = 0;
        for (xr) |v| mean += v;
        mean /= @as(f64, @floatFromInt(width));
        var variance: f64 = 0;
        for (xr) |v| {
            const d = @as(f64, v) - mean;
            variance += d * d;
        }
        variance /= @as(f64, @floatFromInt(width));
        const inv = 1.0 / @sqrt(variance + @as(f64, eps));
        for (xr, 0..) |v, i| y[r * width + i] = @floatCast((@as(f64, v) - mean) * inv * @as(f64, weight[i]) + @as(f64, bias[i]));
    }
}

fn addScaled(x: []f32, y: []const f32, scale: f32) void {
    for (x, y) |*a, b| a.* += scale * b;
}

fn relu(x: []f32) void {
    for (x) |*v| v.* = @max(v.*, 0);
}

fn silu(x: []f32) void {
    for (x) |*v| v.* = v.* * sigmoid(v.*);
}

pub fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn conv2d(gpa: std.mem.Allocator, input: []const f32, ih: usize, iw: usize, ic: usize, oc: usize, groups: usize, k: usize, stride: usize, pad: usize, weight: []const f32, bias: []const f32) ![]f32 {
    if (ic % groups != 0 or oc % groups != 0) return error.BadGeometry;
    const oh = (ih + 2 * pad - k) / stride + 1;
    const ow = (iw + 2 * pad - k) / stride + 1;
    const out = try gpa.alloc(f32, oh * ow * oc);
    const ig = ic / groups;
    const og = oc / groups;
    for (0..oh) |y| for (0..ow) |x| for (0..oc) |o| {
        const g = o / og;
        var s: f64 = 0;
        for (0..ig) |c| for (0..k) |kh| for (0..k) |kw| {
            const yy = @as(isize, @intCast(y * stride + kh)) - @as(isize, @intCast(pad));
            const xx = @as(isize, @intCast(x * stride + kw)) - @as(isize, @intCast(pad));
            if (yy < 0 or yy >= @as(isize, @intCast(ih)) or xx < 0 or xx >= @as(isize, @intCast(iw))) continue;
            const iv = input[(@as(usize, @intCast(yy)) * iw + @as(usize, @intCast(xx))) * ic + g * ig + c];
            const wv = weight[((o * ig + c) * k + kh) * k + kw];
            s += @as(f64, iv) * @as(f64, wv);
        };
        out[(y * ow + x) * oc + o] = @floatCast(s + @as(f64, bias[o]));
    };
    return out;
}

test "encoder: relative shift has the reference's band" {
    const t = 3;
    const p = 2 * t - 1;
    var raw: [t * p]f32 = undefined;
    for (&raw, 0..) |*v, i| v.* = @floatFromInt(i);
    var out: [t * p]f32 = undefined;
    relShift(&out, &raw, t);
    const want = [_]f32{ 2, 3, 4, 0, 5, 6, 7, 8, 9, 0, 10, 11, 12, 13, 14 };
    try std.testing.expectEqualSlices(f32, &want, &out);
}

test "encoder: positions are interleaved sin and cos" {
    const a = std.testing.allocator;
    const p = try positions(a, 4, 2);
    defer a.free(p);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(1.0))), p[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(1.0))), p[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), p[1 * 4], 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 1), p[1 * 4 + 1], 1e-7);
}
