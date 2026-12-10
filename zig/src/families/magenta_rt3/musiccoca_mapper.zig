//! Pure-Zig MusicCoCa text-to-audio flow mapper (mapper.tflite: 1-step 8-layer DiT with FiLM, RoPE, sink attn).
const std = @import("std");

pub const dim: usize = 768;
const cond_dim: usize = 1024;
const t_emb_dim: usize = 128;
const n_tokens: usize = 12;
const d_model: usize = 256;
const n_layers: usize = 8;
const n_heads: usize = 8;
const head_dim: usize = 64;
const attn_dim: usize = n_heads * head_dim; // 512
const ffn_dim: usize = 1024;

// Minimal read-only FlatBuffer helpers for TFLite Model schema.
fn u16At(b: []const u8, o: usize) u16 {
    return std.mem.readInt(u16, b[o..][0..2], .little);
}
fn u32At(b: []const u8, o: usize) u32 {
    return std.mem.readInt(u32, b[o..][0..4], .little);
}
fn i32At(b: []const u8, o: usize) i32 {
    return std.mem.readInt(i32, b[o..][0..4], .little);
}

fn fieldOff(b: []const u8, tbl: usize, idx: usize) ?usize {
    const vt_rel = i32At(b, tbl);
    const vt: usize = @intCast(@as(i64, @intCast(tbl)) - vt_rel);
    const vlen = u16At(b, vt);
    const off = 4 + idx * 2;
    if (off >= vlen) return null;
    const rel = u16At(b, vt + off);
    return if (rel == 0) null else tbl + rel;
}

const VecInfo = struct { base: usize, len: usize };

fn vecAt(b: []const u8, pos: usize) VecInfo {
    const p = pos + u32At(b, pos);
    return .{ .base = p + 4, .len = u32At(b, p) };
}

fn tblElem(b: []const u8, v: VecInfo, i: usize) usize {
    const at = v.base + i * 4;
    return at + u32At(b, at);
}

fn tensorF32(b: []const u8, bufs: VecInfo, tensors: VecInfo, ti: usize, expected_len: usize) ![]const f32 {
    const t = tblElem(b, tensors, ti);
    const bi_pos = fieldOff(b, t, 2) orelse return error.MissingBuffer;
    const bi = u32At(b, bi_pos);
    const buf_tbl = tblElem(b, bufs, bi);
    const dpos = fieldOff(b, buf_tbl, 0) orelse return error.EmptyBuffer;
    const dv = vecAt(b, dpos);
    if (dv.len != expected_len * 4) return error.WrongTensorSize;
    const raw = b[dv.base..][0..dv.len];
    return std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(raw)));
}

pub const Mapper = struct {
    gpa: std.mem.Allocator,
    raw: []align(4) u8,
    time_feat: []const f32, // [128]
    w_in: []const f32, // [3072, 768] (FC: x @ W^T + b)
    b_in: []const f32, // [3072]
    w_out: []const f32, // [768, 3072] (FC: x @ W^T + b)
    b_out: []const f32, // [768]
    step_scale: f32, // -1.0
    inv_freq: []const f32, // [32]
    // Stacked 8-layer weights from sg[2].
    attn_norm: []const f32, // [8, 256]
    attn_film_w: []const f32, // [8, 1024, 512]
    attn_film_b: []const f32, // [8, 512]
    qkv_w: []const f32, // [8, 256, 1536]
    k_sink: []const f32, // [8, 8, 64]
    v_sink: []const f32, // [8, 8, 64]
    o_w: []const f32, // [8, 256, 512] (adj_y=1: ctx @ o_w^T)
    ffn_norm: []const f32, // [8, 256]
    ffn_film_w: []const f32, // [8, 1024, 512]
    ffn_film_b: []const f32, // [8, 512]
    ffn_w1: []const f32, // [8, 256, 1024]
    ffn_b1: []const f32, // [8, 1024]
    ffn_w2: []const f32, // [8, 1024, 256]
    ffn_b2: []const f32, // [8, 256]

    /// Load mapper.tflite from `path` without any external runtime dependencies.
    pub fn loadFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Mapper {
        const tmp = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 * 1024 * 1024));
        defer gpa.free(tmp);
        const aligned = try gpa.alignedAlloc(u8, .@"4", tmp.len);
        errdefer gpa.free(aligned);
        @memcpy(aligned, tmp);
        return parse(gpa, aligned);
    }

    fn parse(gpa: std.mem.Allocator, b: []align(4) u8) !Mapper {
        const root = u32At(b, 0);
        const bufs = vecAt(b, fieldOff(b, root, 4) orelse return error.InvalidTflite);
        const sgs = vecAt(b, fieldOff(b, root, 2) orelse return error.InvalidTflite);
        if (sgs.len < 3) return error.InvalidTflite;
        const sg0 = tblElem(b, sgs, 0);
        const t0 = vecAt(b, fieldOff(b, sg0, 0) orelse return error.InvalidTflite);
        const sg2 = tblElem(b, sgs, 2);
        const t2 = vecAt(b, fieldOff(b, sg2, 0) orelse return error.InvalidTflite);
        const sc = try tensorF32(b, bufs, t0, 28, 1);
        return .{
            .gpa = gpa,
            .raw = b,
            .time_feat = try tensorF32(b, bufs, t0, 23, t_emb_dim),
            .w_in = try tensorF32(b, bufs, t0, 6, n_tokens * d_model * dim),
            .b_in = try tensorF32(b, bufs, t0, 4, n_tokens * d_model),
            .w_out = try tensorF32(b, bufs, t0, 5, dim * n_tokens * d_model),
            .b_out = try tensorF32(b, bufs, t0, 3, dim),
            .step_scale = sc[0],
            .inv_freq = try tensorF32(b, bufs, t2, 29, head_dim / 2),
            .attn_norm = try tensorF32(b, bufs, t2, 20, n_layers * d_model),
            .attn_film_w = try tensorF32(b, bufs, t2, 21, n_layers * cond_dim * (2 * d_model)),
            .attn_film_b = try tensorF32(b, bufs, t2, 22, n_layers * (2 * d_model)),
            .qkv_w = try tensorF32(b, bufs, t2, 19, n_layers * d_model * (3 * attn_dim)),
            .k_sink = try tensorF32(b, bufs, t2, 18, n_layers * attn_dim),
            .v_sink = try tensorF32(b, bufs, t2, 17, n_layers * attn_dim),
            .o_w = try tensorF32(b, bufs, t2, 16, n_layers * d_model * attn_dim),
            .ffn_norm = try tensorF32(b, bufs, t2, 9, n_layers * d_model),
            .ffn_film_w = try tensorF32(b, bufs, t2, 14, n_layers * cond_dim * (2 * d_model)),
            .ffn_film_b = try tensorF32(b, bufs, t2, 15, n_layers * (2 * d_model)),
            .ffn_w1 = try tensorF32(b, bufs, t2, 12, n_layers * d_model * ffn_dim),
            .ffn_b1 = try tensorF32(b, bufs, t2, 13, n_layers * ffn_dim),
            .ffn_w2 = try tensorF32(b, bufs, t2, 10, n_layers * ffn_dim * d_model),
            .ffn_b2 = try tensorF32(b, bufs, t2, 11, n_layers * d_model),
        };
    }

    pub fn deinit(self: *Mapper) void {
        self.gpa.free(self.raw);
    }

    /// Generate deterministic unit-normal Gaussian noise [768] from `seed` via Box-Muller.
    pub fn sampleNoise(seed: u64) [dim]f32 {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var out: [dim]f32 = undefined;
        var i: usize = 0;
        while (i < dim) : (i += 2) {
            const unif1 = @max(r.float(f64), 1e-12);
            const unif2 = r.float(f64);
            const rad = @sqrt(-2.0 * @log(unif1));
            const ang = 2.0 * std.math.pi * unif2;
            out[i] = @floatCast(rad * @cos(ang));
            out[i + 1] = @floatCast(rad * @sin(ang));
        }
        return out;
    }

    fn fcRow(x: []const f32, w: []const f32, bias: []const f32, out: []f32) void {
        const k = x.len;
        for (out, 0..) |*dst, o| {
            var acc: f32 = bias[o];
            const row = w[o * k ..][0..k];
            for (0..k) |i| acc = @mulAdd(f32, x[i], row[i], acc);
            dst.* = acc;
        }
    }

    fn matmulNT(x: []const f32, w: []const f32, bias: ?[]const f32, out: []f32) void {
        // x [K], w [K, N] -> out [N]
        const n = out.len;
        if (bias) |b| @memcpy(out, b) else @memset(out, 0);
        for (x, 0..) |xv, i| {
            const row = w[i * n ..][0..n];
            for (0..n) |j| out[j] = @mulAdd(f32, xv, row[j], out[j]);
        }
    }

    fn rmsNormFilm(x: *const [n_tokens][d_model]f32, gamma: []const f32, cond: *const [cond_dim]f32, fw: []const f32, fb: []const f32, out: *[n_tokens][d_model]f32) void {
        var ab: [2 * d_model]f32 = undefined;
        matmulNT(cond, fw, fb, &ab);
        for (0..n_tokens) |t| {
            var ss: f32 = 0;
            for (0..d_model) |j| ss = @mulAdd(f32, x[t][j], x[t][j], ss);
            const inv = 1.0 / @sqrt(ss * (1.0 / @as(f32, d_model)) + 1e-6);
            for (0..d_model) |j| {
                const xn = x[t][j] * inv * gamma[j];
                out[t][j] = xn * (ab[j] + 1.0) + ab[d_model + j];
            }
        }
    }

    fn geluApprox(x: f32) f32 {
        const c: f32 = 0.7978845608028654; // sqrt(2 / pi)
        return 0.5 * x * (1.0 + std.math.tanh(c * (x + 0.044715 * x * x * x)));
    }

    /// Map a raw (unnormalized) 768-d MusicCoCa text embedding into the audio-style manifold.
    pub fn mapWithNoise(self: *const Mapper, raw_text_emb: [dim]f32, noise: [dim]f32) [dim]f32 {
        var cond: [cond_dim]f32 = undefined;
        @memcpy(cond[0..t_emb_dim], self.time_feat);
        @memcpy(cond[t_emb_dim .. 2 * t_emb_dim], self.time_feat);
        @memcpy(cond[2 * t_emb_dim ..], &raw_text_emb);

        var flat_x: [n_tokens * d_model]f32 = undefined;
        fcRow(&noise, self.w_in, self.b_in, &flat_x);
        var x: [n_tokens][d_model]f32 = undefined;
        for (0..n_tokens) |t| @memcpy(&x[t], flat_x[t * d_model ..][0..d_model]);

        // Precompute RoPE cos/sin for positions 0..11.
        var cos_t: [n_tokens][head_dim / 2]f32 = undefined;
        var sin_t: [n_tokens][head_dim / 2]f32 = undefined;
        for (0..n_tokens) |t| {
            const pf: f32 = @floatFromInt(t);
            for (0..head_dim / 2) |i| {
                const ang = pf * self.inv_freq[i];
                cos_t[t][i] = @cos(ang);
                sin_t[t][i] = @sin(ang);
            }
        }

        var xm: [n_tokens][d_model]f32 = undefined;
        var q: [n_tokens][n_heads][head_dim]f32 = undefined;
        var k: [n_tokens][n_heads][head_dim]f32 = undefined;
        var v: [n_tokens][n_heads][head_dim]f32 = undefined;
        var ctx: [n_tokens][attn_dim]f32 = undefined;
        var ffn_mid: [ffn_dim]f32 = undefined;
        var ffn_out: [d_model]f32 = undefined;

        for (0..n_layers) |l| {
            rmsNormFilm(
                &x,
                self.attn_norm[l * d_model ..][0..d_model],
                &cond,
                self.attn_film_w[l * cond_dim * 2 * d_model ..][0 .. cond_dim * 2 * d_model],
                self.attn_film_b[l * 2 * d_model ..][0 .. 2 * d_model],
                &xm,
            );
            const qw = self.qkv_w[l * d_model * 3 * attn_dim ..][0 .. d_model * 3 * attn_dim];
            for (0..n_tokens) |t| {
                var qkv_row: [3 * attn_dim]f32 = undefined;
                matmulNT(&xm[t], qw, null, &qkv_row);
                for (0..n_heads) |h| {
                    for (0..head_dim / 2) |i| {
                        const c = cos_t[t][i];
                        const s = sin_t[t][i];
                        const q0 = qkv_row[h * head_dim + i];
                        const q1 = qkv_row[h * head_dim + head_dim / 2 + i];
                        q[t][h][i] = q0 * c - q1 * s;
                        q[t][h][head_dim / 2 + i] = q1 * c + q0 * s;
                        const k0 = qkv_row[attn_dim + h * head_dim + i];
                        const k1 = qkv_row[attn_dim + h * head_dim + head_dim / 2 + i];
                        k[t][h][i] = k0 * c - k1 * s;
                        k[t][h][head_dim / 2 + i] = k1 * c + k0 * s;
                    }
                    @memcpy(&v[t][h], qkv_row[2 * attn_dim + h * head_dim ..][0..head_dim]);
                }
            }
            const ks_l = self.k_sink[l * attn_dim ..][0..attn_dim];
            const vs_l = self.v_sink[l * attn_dim ..][0..attn_dim];
            for (0..n_tokens) |tq| {
                for (0..n_heads) |h| {
                    const hoff = h * head_dim;
                    var logits: [n_tokens + 1]f32 = undefined;
                    var sdot: f32 = 0;
                    for (0..head_dim) |j| sdot = @mulAdd(f32, ks_l[hoff + j], q[tq][h][j], sdot);
                    logits[0] = 30.0 * std.math.tanh(sdot * (1.0 / 30.0));
                    var mx = logits[0];
                    for (0..n_tokens) |tk| {
                        var dot: f32 = 0;
                        for (0..head_dim) |j| dot = @mulAdd(f32, q[tq][h][j] * 0.125, k[tk][h][j], dot);
                        const sc = 30.0 * std.math.tanh(dot * (1.0 / 30.0));
                        logits[tk + 1] = sc;
                        if (sc > mx) mx = sc;
                    }
                    var denom: f32 = 0;
                    for (&logits) |*lv| {
                        lv.* = @exp(lv.* - mx);
                        denom += lv.*;
                    }
                    const inv_d = 1.0 / denom;
                    const p0 = logits[0] * inv_d;
                    for (0..head_dim) |j| ctx[tq][hoff + j] = p0 * vs_l[hoff + j];
                    for (0..n_tokens) |tk| {
                        const pk = logits[tk + 1] * inv_d;
                        for (0..head_dim) |j| ctx[tq][hoff + j] = @mulAdd(f32, pk, v[tk][h][j], ctx[tq][hoff + j]);
                    }
                }
            }
            const ow = self.o_w[l * d_model * attn_dim ..][0 .. d_model * attn_dim];
            for (0..n_tokens) |t| {
                for (0..d_model) |o| {
                    var acc: f32 = 0;
                    const row = ow[o * attn_dim ..][0..attn_dim];
                    for (0..attn_dim) |j| acc = @mulAdd(f32, ctx[t][j], row[j], acc);
                    x[t][o] += acc;
                }
            }
            rmsNormFilm(
                &x,
                self.ffn_norm[l * d_model ..][0..d_model],
                &cond,
                self.ffn_film_w[l * cond_dim * 2 * d_model ..][0 .. cond_dim * 2 * d_model],
                self.ffn_film_b[l * 2 * d_model ..][0 .. 2 * d_model],
                &xm,
            );
            const w1 = self.ffn_w1[l * d_model * ffn_dim ..][0 .. d_model * ffn_dim];
            const b1 = self.ffn_b1[l * ffn_dim ..][0..ffn_dim];
            const w2 = self.ffn_w2[l * ffn_dim * d_model ..][0 .. ffn_dim * d_model];
            const b2 = self.ffn_b2[l * d_model ..][0..d_model];
            for (0..n_tokens) |t| {
                matmulNT(&xm[t], w1, b1, &ffn_mid);
                for (&ffn_mid) |*m| m.* = geluApprox(m.*);
                matmulNT(&ffn_mid, w2, b2, &ffn_out);
                for (0..d_model) |j| x[t][j] += ffn_out[j];
            }
        }

        for (0..n_tokens) |t| @memcpy(flat_x[t * d_model ..][0..d_model], &x[t]);
        var pred: [dim]f32 = undefined;
        fcRow(&flat_x, self.w_out, self.b_out, &pred);
        var out: [dim]f32 = undefined;
        for (0..dim) |j| out[j] = noise[j] + (noise[j] - pred[j]) * self.step_scale;
        return out;
    }

    pub fn map(self: *const Mapper, raw_text_emb: [dim]f32, seed: u64) [dim]f32 {
        return self.mapWithNoise(raw_text_emb, sampleNoise(seed));
    }
};

test "MusicCoCa mapper noise generator is deterministic with unit variance" {
    const a = Mapper.sampleNoise(42);
    const b = Mapper.sampleNoise(42);
    try std.testing.expectEqualSlices(f32, &a, &b);
    var sum: f64 = 0;
    var sum2: f64 = 0;
    for (a) |v| {
        sum += v;
        sum2 += @as(f64, v) * @as(f64, v);
    }
    const mean = sum / dim;
    const variance = sum2 / dim - mean * mean;
    try std.testing.expect(@abs(mean) < 0.15);
    try std.testing.expect(variance > 0.7 and variance < 1.3);
}
