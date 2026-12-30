//! CPU kernel/plan parity (shared serial GEMM): verifies custom HIP vs CUDA vision ops; live BLAS runs on device.
const std = @import("std");
const Allocator = std.mem.Allocator;
const VisionConfig = @import("vision_config.zig").VisionConfig;
const vplan = @import("vision_plan.zig");
const media = @import("media.zig");

extern "c" fn erfcf(f32) f32;
extern "c" fn expf(f32) f32;

fn f32Of(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
fn rbf(x: f32) f32 {
    return f32Of(vplan.bf16Bits(x));
}
fn geluErf(x: f32) f32 {
    return (0.5 * x) * erfcf(-(x * 0.70710678118654752));
}

fn warpReduce32(init: [32]f32) f32 {
    var lanes = init;
    var m: usize = 16;
    while (m > 0) : (m >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = lanes[l] + lanes[l ^ m];
        lanes = next;
    }
    return lanes[0];
}

fn warpTreeDot(xr: []const f32, wr: []const u16) f32 {
    var lanes: [32]f32 = @splat(0.0);
    for (0..xr.len) |i| lanes[i & 31] += xr[i] * f32Of(wr[i]);
    return warpReduce32(lanes);
}

fn dot96Warp(qs: *const [96]f32, kr: []const u16) f32 {
    var lanes: [32]f32 = undefined;
    for (0..32) |ln| {
        lanes[ln] = (qs[ln] * f32Of(kr[ln]) + qs[ln + 32] * f32Of(kr[ln + 32])) + qs[ln + 64] * f32Of(kr[ln + 64]);
    }
    return warpReduce32(lanes);
}

fn blockSum(vals: []const f32) f32 {
    var threads: [256]f32 = @splat(0.0);
    for (vals, 0..) |v, i| threads[i & 255] += v;
    var s: f32 = 0.0;
    for (0..8) |w| {
        const wsum = warpReduce32(threads[w * 32 ..][0..32].*);
        s = if (w == 0) wsum else s + wsum;
    }
    return s;
}

fn gemm(comptime Out: type, x: []const u16, w: []const u16, out: []Out, rows: usize, n: usize, k: usize) void {
    for (0..rows) |r| {
        const xr = x[r * k ..][0..k];
        for (0..n) |c| {
            const wr = w[c * k ..][0..k];
            var acc: f32 = 0.0;
            for (0..k) |i| acc += f32Of(xr[i]) * f32Of(wr[i]);
            out[r * n + c] = if (Out == u16) vplan.bf16Bits(acc) else acc;
        }
    }
}

fn layerNormCore(xr: []const f32, w: []const u16, b: []const u16, eps: f32, tmp: []f32, out_bf: ?[]u16, out_f32: ?[]f32) void {
    const d = xr.len;
    const mean = blockSum(xr) / @as(f32, @floatFromInt(d));
    for (0..d) |i| tmp[i] = (xr[i] - mean) * (xr[i] - mean);
    const inv = 1.0 / @sqrt(blockSum(tmp[0..d]) / @as(f32, @floatFromInt(d)) + eps);
    for (0..d) |i| {
        const val = (xr[i] - mean) * inv * f32Of(w[i]) + f32Of(b[i]);
        if (out_bf) |o| o[i] = vplan.bf16Bits(val);
        if (out_f32) |o| o[i] = val;
    }
}

fn layerNormBf16(x: []const u16, w: []const u16, b: []const u16, out: []u16, rows: usize, d: usize, eps: f32, tmp: []f32, row_f32: []f32) void {
    for (0..rows) |r| {
        for (0..d) |i| row_f32[i] = f32Of(x[r * d + i]);
        layerNormCore(row_f32[0..d], w, b, eps, tmp, out[r * d ..][0..d], null);
    }
}
fn layerNormF32(x: []const f32, w: []const u16, b: []const u16, out: []u16, rows: usize, d: usize, eps: f32, tmp: []f32) void {
    for (0..rows) |r| layerNormCore(x[r * d ..][0..d], w, b, eps, tmp, out[r * d ..][0..d], null);
}
fn rmsNormWeightless(x: []const u16, out: []u16, rows: usize, d: usize, eps: f32, tmp: []f32) void {
    for (0..rows) |r| {
        const xr = x[r * d ..][0..d];
        for (0..d) |i| tmp[i] = f32Of(xr[i]) * f32Of(xr[i]);
        const inv = 1.0 / @sqrt(blockSum(tmp[0..d]) / @as(f32, @floatFromInt(d)) + eps);
        for (0..d) |i| out[r * d + i] = vplan.bf16Bits(f32Of(xr[i]) * inv);
    }
}
fn biasResAdd(res: []u16, upd: []const u16, bias: []const u16, rows: usize, d: usize) void {
    for (0..rows) |r| for (0..d) |c| {
        res[r * d + c] = vplan.bf16Bits((f32Of(res[r * d + c]) + f32Of(upd[r * d + c])) + f32Of(bias[c]));
    };
}
fn biasGelu(y: []u16, bias: []const u16, rows: usize, d: usize) void {
    for (0..rows) |r| for (0..d) |c| {
        y[r * d + c] = vplan.bf16Bits(geluErf(f32Of(y[r * d + c]) + f32Of(bias[c])));
    };
}
fn packQkv(q: []const u16, k: []const u16, v: []const u16, qkv: []u16, rows: usize, dim: usize) void {
    for (0..rows) |r| {
        @memcpy(qkv[r * 3 * dim ..][0..dim], q[r * dim ..][0..dim]);
        @memcpy(qkv[r * 3 * dim + dim ..][0..dim], k[r * dim ..][0..dim]);
        @memcpy(qkv[r * 3 * dim + 2 * dim ..][0..dim], v[r * dim ..][0..dim]);
    }
}

/// Independent host reference of CUDA `tf_mg_vis_attn` (vision.cu:242-330): separate Q/K/V, per-row seg_bounds.
fn cudaAttention96Ref(q_buf: []const u16, k_buf: []const u16, v_buf: []const u16, seg_bounds: []const [2]u32, rows: usize, heads: usize, scale: f32, out: []u16) void {
    const dim = 96;
    const stride = heads * dim;
    for (0..heads) |h| for (0..rows) |r| {
        const sb = seg_bounds[r];
        const qr = q_buf[r * stride + h * dim ..][0..dim];
        var qs: [dim]f32 = undefined;
        for (0..dim) |d| qs[d] = f32Of(qr[d]) * scale;
        var m: f32 = -std.math.inf(f32);
        var l: f32 = 0.0;
        var acc: [dim]f32 = @splat(0.0);
        for (sb[0]..sb[1]) |k_idx| {
            const kr = k_buf[k_idx * stride + h * dim ..][0..dim];
            const vr = v_buf[k_idx * stride + h * dim ..][0..dim];
            const score = dot96Warp(&qs, kr);
            const m_new = if (std.math.isNan(m) or std.math.isNan(score)) std.math.nan(f32) else if (score > m) score else m;
            const alpha: f32 = if (m == -std.math.inf(f32)) 0.0 else expf(m - m_new);
            const p: f32 = expf(score - m_new);
            l = l * alpha + p;
            for (0..dim) |d| acc[d] = acc[d] * alpha + p * f32Of(vr[d]);
            m = m_new;
        }
        const inv_l: f32 = if (std.math.isNan(l)) std.math.nan(f32) else if (l > 0.0) 1.0 / l else 0.0;
        const dst = out[r * stride + h * dim ..][0..dim];
        for (0..dim) |d| dst[d] = vplan.bf16Bits(acc[d] * inv_l);
    };
}

const HipAttnMode = struct { old_bf16_probs: bool = false, old_neg_inf_clamp: bool = false };

/// Exact host model of HIP `tf_mgv_attention96` (vision.hip:239-324): packed QKV, span table.
fn hipAttention96Model(qkv: []const u16, spans: []const [2]u32, heads: usize, scale: f32, mode: HipAttnMode, out: []u16) void {
    const dim = 96;
    const stride = 3 * heads * dim;
    for (spans) |sp| {
        const start: usize = sp[0];
        const len: usize = sp[1];
        for (0..heads) |h| for (0..len) |r| {
            var qs: [dim]f32 = undefined;
            const qr = qkv[(start + r) * stride + h * dim ..][0..dim];
            for (0..dim) |d| qs[d] = f32Of(qr[d]) * scale;
            var m: f32 = -std.math.inf(f32);
            var l: f32 = 0.0;
            var acc: [dim]f32 = @splat(0.0);
            for (0..len) |k| {
                const kr = qkv[(start + k) * stride + (heads + h) * dim ..][0..dim];
                const vr = qkv[(start + k) * stride + (2 * heads + h) * dim ..][0..dim];
                const score = dot96Warp(&qs, kr);
                const m_new = if (std.math.isNan(m) or std.math.isNan(score)) std.math.nan(f32) else if (score > m) score else m;
                const alpha: f32 = if (mode.old_neg_inf_clamp and std.math.isNan(m_new)) std.math.nan(f32) else if (m == -std.math.inf(f32)) 0.0 else expf(m - m_new);
                const p_f32: f32 = if (mode.old_neg_inf_clamp) (if (std.math.isNan(m_new)) std.math.nan(f32) else if (score == -std.math.inf(f32)) 0.0 else expf(score - m_new)) else expf(score - m_new);
                const p_v = if (mode.old_bf16_probs) rbf(p_f32) else p_f32;
                l = l * alpha + p_f32;
                for (0..dim) |d| acc[d] = acc[d] * alpha + p_v * f32Of(vr[d]);
                m = m_new;
            }
            const inv_l: f32 = if (mode.old_neg_inf_clamp) (if (l > 0.0) 1.0 / l else std.math.nan(f32)) else (if (std.math.isNan(l)) std.math.nan(f32) else if (l > 0.0) 1.0 / l else 0.0);
            const dst = out[(start + r) * heads * dim + h * dim ..][0..dim];
            for (0..dim) |d| dst[d] = vplan.bf16Bits(acc[d] * inv_l);
        };
    }
}

const LayerWeights = struct {
    norm1_w: []u16,
    norm1_b: []u16,
    qkv_w: []u16,
    qkv_b: []u16,
    proj_w: []u16,
    proj_b: []u16,
    norm2_w: []u16,
    norm2_b: []u16,
    fc1_w: []u16,
    fc1_b: []u16,
    fc2_w: []u16,
    fc2_b: []u16,
};

const TowerWeights = struct {
    patch_w: []u16,
    pos_emb: []u16,
    ln_pre_w: []u16,
    ln_pre_b: []u16,
    ln_post_w: []u16,
    ln_post_b: []u16,
    ad1_w: []u16,
    ad2_w: []u16,
    proj_w: []u16,
    layers: []LayerWeights,

    fn randBf16(a: Allocator, rng: std.Random, n: usize, lo: f32, hi: f32) ![]u16 {
        const out = try a.alloc(u16, n);
        for (out) |*v| v.* = vplan.bf16Bits(lo + rng.float(f32) * (hi - lo));
        return out;
    }

    fn initRandom(a: Allocator, c: *const VisionConfig, seed: u64) !TowerWeights {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const D: usize = c.hidden_size;
        const F: usize = c.intermediate_size;
        const P: usize = c.projector_hidden_size;
        const layers = try a.alloc(LayerWeights, c.num_hidden_layers);
        for (layers) |*l| l.* = .{
            .norm1_w = try randBf16(a, rng, D, 0.7, 1.3),
            .norm1_b = try randBf16(a, rng, D, -0.15, 0.15),
            .qkv_w = try randBf16(a, rng, 3 * D * D, -0.25, 0.25),
            .qkv_b = try randBf16(a, rng, 3 * D, -0.2, 0.2),
            .proj_w = try randBf16(a, rng, D * D, -0.25, 0.25),
            .proj_b = try randBf16(a, rng, D, -0.15, 0.15),
            .norm2_w = try randBf16(a, rng, D, 0.7, 1.3),
            .norm2_b = try randBf16(a, rng, D, -0.15, 0.15),
            .fc1_w = try randBf16(a, rng, F * D, -0.25, 0.25),
            .fc1_b = try randBf16(a, rng, F, -0.2, 0.2),
            .fc2_w = try randBf16(a, rng, D * F, -0.25, 0.25),
            .fc2_b = try randBf16(a, rng, D, -0.15, 0.15),
        };
        return .{
            .patch_w = try randBf16(a, rng, D * c.patchInputDim(), -0.1, 0.1),
            .pos_emb = try randBf16(a, rng, @as(usize, c.pos_emb_height) * c.pos_emb_width * D, -0.2, 0.2),
            .ln_pre_w = try randBf16(a, rng, D, 0.7, 1.3),
            .ln_pre_b = try randBf16(a, rng, D, -0.1, 0.1),
            .ln_post_w = try randBf16(a, rng, D, 0.7, 1.3),
            .ln_post_b = try randBf16(a, rng, D, -0.1, 0.1),
            .ad1_w = try randBf16(a, rng, P * 4 * D, -0.15, 0.15),
            .ad2_w = try randBf16(a, rng, P * P, -0.15, 0.15),
            .proj_w = try randBf16(a, rng, @as(usize, c.text_hidden_size) * P, -0.15, 0.15),
            .layers = layers,
        };
    }
};

fn runTail(a: Allocator, c: *const VisionConfig, w: *const TowerWeights, merged: []const u16, T: usize, tmp: []f32, out: []u16) !void {
    const P: usize = c.projector_hidden_size;
    const ad1 = try a.alloc(u16, T * P);
    const ad2 = try a.alloc(u16, T * P);
    const proj_out = try a.alloc(u16, T * c.text_hidden_size);
    gemm(u16, merged, w.ad1_w, ad1, T, P, 4 * @as(usize, c.hidden_size));
    for (ad1) |*e| e.* = vplan.bf16Bits(geluErf(f32Of(e.*)));
    gemm(u16, ad1, w.ad2_w, ad2, T, P, P);
    for (ad2) |*e| e.* = vplan.bf16Bits(geluErf(f32Of(e.*)));
    gemm(u16, ad2, w.proj_w, proj_out, T, c.text_hidden_size, P);
    rmsNormWeightless(proj_out, out, T, c.text_hidden_size, c.perception_norm_eps, tmp);
}

/// Exact host model of the complete CUDA vision tower (cuda_vision.zig + vision.cu).
fn runCudaTower(a: Allocator, c: *const VisionConfig, w: *const TowerWeights, pixels: []const f32, gh: u32, gw: u32, out: []u16) !void {
    const N: usize = @as(usize, gh) * gw;
    const K: usize = c.patchInputDim();
    const D: usize = c.hidden_size;
    const F: usize = c.intermediate_size;
    const H: usize = c.num_attention_heads;
    const hd: usize = c.headDim();
    const half = hd / 2;
    const T = (gh / 2) * (gw / 2);
    const perm = try a.alloc(u32, N);
    const inv_perm = try a.alloc(u32, N);
    const win_bounds = try a.alloc([2]u32, N);
    const full_bounds = try a.alloc([2]u32, N);
    @memset(full_bounds, .{ 0, @intCast(N) });
    var idx: u32 = 0;
    var wr: u32 = 0;
    while (wr < gh) : (wr += c.pos_emb_height) {
        var wc: u32 = 0;
        while (wc < gw) : (wc += c.pos_emb_width) {
            const start = idx;
            for (wr..@min(wr + c.pos_emb_height, gh)) |r| for (wc..@min(wc + c.pos_emb_width, gw)) |col| {
                const orig: u32 = @intCast(r * gw + col);
                perm[idx] = orig;
                inv_perm[orig] = idx;
                idx += 1;
            };
            for (start..idx) |p| win_bounds[p] = .{ start, idx };
        }
    }
    const cos_tbl = try a.alloc(f32, N * half);
    const sin_tbl = try a.alloc(f32, N * half);
    const quarter = half / 2;
    var inv_freq: [24]f64 = undefined;
    for (0..quarter) |j| inv_freq[j] = 1.0 / std.math.pow(f64, @as(f64, c.rope_theta), @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half)));
    for (0..N) |p| {
        const h_id: f64 = @floatFromInt((perm[p] / gw) + 1);
        const w_id: f64 = @floatFromInt((perm[p] % gw) + 1);
        for (0..quarter) |j| {
            cos_tbl[p * half + j] = @floatCast(@cos(w_id * inv_freq[j]));
            sin_tbl[p * half + j] = @floatCast(@sin(w_id * inv_freq[j]));
            cos_tbl[p * half + quarter + j] = @floatCast(@cos(h_id * inv_freq[j]));
            sin_tbl[p * half + quarter + j] = @floatCast(@sin(h_id * inv_freq[j]));
        }
    }
    const x_a = try a.alloc(u16, N * D);
    const x_b = try a.alloc(u16, N * D);
    const q = try a.alloc(u16, N * D);
    const k = try a.alloc(u16, N * D);
    const v = try a.alloc(u16, N * D);
    const mlp = try a.alloc(u16, @max(N * F, T * 4 * D));
    const tmp = try a.alloc(f32, @max(D, c.text_hidden_size));
    const row_f32 = try a.alloc(f32, D);
    const gh_eff: u32 = if (c.use_ij_pos_encoding) gh else gw;
    const gw_eff: u32 = if (c.use_ij_pos_encoding) gw else gh;
    const ph: i32 = @intCast(c.pos_emb_height);
    const pw: i32 = @intCast(c.pos_emb_width);
    for (0..N) |r| {
        const h_pos = (@as(f32, @floatFromInt(r / gw_eff)) + 0.5) * (@as(f32, @floatFromInt(c.pos_emb_height)) / @as(f32, @floatFromInt(gh_eff))) - 0.5;
        const w_pos = (@as(f32, @floatFromInt(r % gw_eff)) + 0.5) * (@as(f32, @floatFromInt(c.pos_emb_width)) / @as(f32, @floatFromInt(gw_eff))) - 0.5;
        const hf: i32 = @intFromFloat(@floor(h_pos));
        const wf: i32 = @intFromFloat(@floor(w_pos));
        const hr = h_pos - @as(f32, @floatFromInt(hf));
        const wrf = w_pos - @as(f32, @floatFromInt(wf));
        const rows_c = [2]usize{ @intCast(std.math.clamp(hf, 0, ph - 1)), @intCast(std.math.clamp(hf + 1, 0, ph - 1)) };
        const cols_c = [2]usize{ @intCast(std.math.clamp(wf, 0, pw - 1)), @intCast(std.math.clamp(wf + 1, 0, pw - 1)) };
        const taps = [4]struct { usize, f32 }{
            .{ rows_c[0] * c.pos_emb_width + cols_c[0], if (hf >= 0 and hf < ph and wf >= 0 and wf < pw) (1 - hr) * (1 - wrf) else 0 },
            .{ rows_c[0] * c.pos_emb_width + cols_c[1], if (hf >= 0 and hf < ph and wf + 1 >= 0 and wf + 1 < pw) (1 - hr) * wrf else 0 },
            .{ rows_c[1] * c.pos_emb_width + cols_c[0], if (hf + 1 >= 0 and hf + 1 < ph and wf >= 0 and wf < pw) hr * (1 - wrf) else 0 },
            .{ rows_c[1] * c.pos_emb_width + cols_c[1], if (hf + 1 >= 0 and hf + 1 < ph and wf + 1 >= 0 and wf + 1 < pw) hr * wrf else 0 },
        };
        for (0..D) |d| {
            const acc = warpTreeDot(pixels[r * K ..][0..K], w.patch_w[d * K ..][0..K]);
            var pv: f32 = taps[0][1] * f32Of(w.pos_emb[taps[0][0] * D + d]);
            for (taps[1..]) |tp| pv += tp[1] * f32Of(w.pos_emb[tp[0] * D + d]);
            x_a[r * D + d] = vplan.bf16Bits(acc + pv);
        }
    }
    layerNormBf16(x_a, w.ln_pre_w, w.ln_pre_b, x_b, N, D, c.layer_norm_eps, tmp, row_f32);
    for (0..N) |r| @memcpy(x_a[r * D ..][0..D], x_b[perm[r] * D ..][0..D]);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    for (w.layers, 0..) |l, li| {
        layerNormBf16(x_a, l.norm1_w, l.norm1_b, x_b, N, D, c.layer_norm_eps, tmp, row_f32);
        gemm(u16, x_b, l.qkv_w[0 .. D * D], q, N, D, D);
        gemm(u16, x_b, l.qkv_w[D * D .. 2 * D * D], k, N, D, D);
        gemm(u16, x_b, l.qkv_w[2 * D * D ..], v, N, D, D);
        for (0..N) |r| for (0..D) |d| {
            q[r * D + d] = vplan.bf16Bits(f32Of(q[r * D + d]) + f32Of(l.qkv_b[d]));
            k[r * D + d] = vplan.bf16Bits(f32Of(k[r * D + d]) + f32Of(l.qkv_b[D + d]));
            v[r * D + d] = vplan.bf16Bits(f32Of(v[r * D + d]) + f32Of(l.qkv_b[2 * D + d]));
        };
        for (0..N) |r| for (0..H) |h| for (0..half) |d| {
            const lo = r * D + h * hd + d;
            const hi = lo + half;
            for ([_][]u16{ q, k }) |buf| {
                const a0 = f32Of(buf[lo]);
                const a1 = f32Of(buf[hi]);
                buf[lo] = vplan.bf16Bits(a0 * cos_tbl[r * half + d] - a1 * sin_tbl[r * half + d]);
                buf[hi] = vplan.bf16Bits(a1 * cos_tbl[r * half + d] + a0 * sin_tbl[r * half + d]);
            }
        };
        cudaAttention96Ref(q, k, v, if (c.is_full_layer[li]) full_bounds else win_bounds, N, H, scale, x_b);
        gemm(u16, x_b, l.proj_w, q, N, D, D);
        biasResAdd(x_a, q, l.proj_b, N, D);
        layerNormBf16(x_a, l.norm2_w, l.norm2_b, x_b, N, D, c.layer_norm_eps, tmp, row_f32);
        gemm(u16, x_b, l.fc1_w, mlp, N, F, D);
        biasGelu(mlp, l.fc1_b, N, F);
        gemm(u16, mlp, l.fc2_w, q, N, D, F);
        biasResAdd(x_a, q, l.fc2_b, N, D);
    }

    for (0..N) |r| @memcpy(x_b[r * D ..][0..D], x_a[inv_perm[r] * D ..][0..D]);
    layerNormBf16(x_b, w.ln_post_w, w.ln_post_b, x_a, N, D, c.layer_norm_eps, tmp, row_f32);
    const ow = gw / 2;
    for (0..T) |y| {
        const sr = [4]usize{ (y / ow * 2) * gw + (y % ow) * 2, (y / ow * 2) * gw + (y % ow) * 2 + 1, (y / ow * 2 + 1) * gw + (y % ow) * 2, (y / ow * 2 + 1) * gw + (y % ow) * 2 + 1 };
        for (0..D) |d| for (0..4) |s| {
            mlp[y * 4 * D + d * 4 + s] = x_a[sr[s] * D + d];
        };
    }
    try runTail(a, c, w, mlp[0 .. T * 4 * D], T, tmp, out);
}

const HipMode = struct { old_qkv_f32: bool = false, old_bf16_probs: bool = false, old_f32_residual: bool = false };

/// Exact host model of the HIP vision tower (vision_plan.Plan.init + hip_vision.zig + vision.hip).
fn runHipTower(a: Allocator, c: *const VisionConfig, w: *const TowerWeights, pixels: []const f32, gh: u32, gw: u32, mode: HipMode, out: []u16) !void {
    var p = try vplan.Plan.init(a, c, gh, gw);
    defer p.deinit(a);
    const N: usize = @as(usize, gh) * gw;
    const K: usize = c.patchInputDim();
    const D: usize = c.hidden_size;
    const F: usize = c.intermediate_size;
    const H: usize = c.num_attention_heads;
    const hd: usize = c.headDim();
    const half = hd / 2;
    const T = (gh / 2) * (gw / 2);

    const h_bf = try a.alloc(u16, N * D);
    const h_f32 = try a.alloc(f32, N * D);
    const norm = try a.alloc(u16, N * D);
    const att = try a.alloc(u16, N * D);
    const qkv = try a.alloc(u16, N * 3 * D);
    const qkv_f32 = try a.alloc(f32, N * 3 * D);
    const upd_f32 = try a.alloc(f32, N * D);
    const mlp = try a.alloc(u16, @max(N * F, T * 4 * D));
    const tmp = try a.alloc(f32, @max(D, c.text_hidden_size));
    const row_f32 = try a.alloc(f32, D);

    for (0..N) |r| {
        const orig: usize = p.perm[r];
        for (0..D) |d| {
            const acc = warpTreeDot(pixels[orig * K ..][0..K], w.patch_w[d * K ..][0..K]);
            var pv: f32 = p.tap_w[r * 4] * f32Of(w.pos_emb[@as(usize, @intCast(p.tap_idx[r * 4])) * D + d]);
            for (1..4) |ti| pv += p.tap_w[r * 4 + ti] * f32Of(w.pos_emb[@as(usize, @intCast(p.tap_idx[r * 4 + ti])) * D + d]);
            norm[r * D + d] = vplan.bf16Bits(acc + pv);
        }
    }
    if (mode.old_f32_residual) {
        for (0..N) |r| {
            for (0..D) |i| row_f32[i] = f32Of(norm[r * D + i]);
            layerNormCore(row_f32, w.ln_pre_w, w.ln_pre_b, c.layer_norm_eps, tmp, null, h_f32[r * D ..][0..D]);
        }
    } else layerNormBf16(norm, w.ln_pre_w, w.ln_pre_b, h_bf, N, D, c.layer_norm_eps, tmp, row_f32);

    const win_spans = try a.alloc([2]u32, p.windows.len);
    for (p.windows, win_spans) |win, *sp| sp.* = .{ win.start, win.len };
    const whole = [_][2]u32{.{ 0, @intCast(N) }};
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    for (w.layers, 0..) |l, li| {
        if (mode.old_f32_residual) layerNormF32(h_f32, l.norm1_w, l.norm1_b, norm, N, D, c.layer_norm_eps, tmp) else layerNormBf16(h_bf, l.norm1_w, l.norm1_b, norm, N, D, c.layer_norm_eps, tmp, row_f32);
        if (mode.old_qkv_f32) gemm(f32, norm, l.qkv_w, qkv_f32, N, 3 * D, D) else gemm(u16, norm, l.qkv_w, qkv, N, 3 * D, D);
        for (0..N) |r| {
            const row = qkv[r * 3 * D ..][0 .. 3 * D];
            const row_in = qkv_f32[r * 3 * D ..][0 .. 3 * D];
            for (0..2 * H) |qh| for (0..half) |i| {
                const lo = qh * hd + i;
                const hi = lo + half;
                const x = rbf((if (mode.old_qkv_f32) row_in[lo] else f32Of(row[lo])) + f32Of(l.qkv_b[lo]));
                const y = rbf((if (mode.old_qkv_f32) row_in[hi] else f32Of(row[hi])) + f32Of(l.qkv_b[hi]));
                row[lo] = vplan.bf16Bits(x * p.cos[r * half + i] - y * p.sin[r * half + i]);
                row[hi] = vplan.bf16Bits(y * p.cos[r * half + i] + x * p.sin[r * half + i]);
            };
            for (2 * D..3 * D) |e| row[e] = vplan.bf16Bits((if (mode.old_qkv_f32) row_in[e] else f32Of(row[e])) + f32Of(l.qkv_b[e]));
        }
        hipAttention96Model(qkv, if (c.is_full_layer[li]) &whole else win_spans, H, scale, .{ .old_bf16_probs = mode.old_bf16_probs }, att);
        if (mode.old_f32_residual) {
            gemm(f32, att, l.proj_w, upd_f32, N, D, D);
            for (0..N) |r| for (0..D) |d| {
                h_f32[r * D + d] += upd_f32[r * D + d] + f32Of(l.proj_b[d]);
            };
            layerNormF32(h_f32, l.norm2_w, l.norm2_b, norm, N, D, c.layer_norm_eps, tmp);
        } else {
            gemm(u16, att, l.proj_w, norm, N, D, D);
            biasResAdd(h_bf, norm, l.proj_b, N, D);
            layerNormBf16(h_bf, l.norm2_w, l.norm2_b, norm, N, D, c.layer_norm_eps, tmp, row_f32);
        }
        gemm(u16, norm, l.fc1_w, mlp, N, F, D);
        biasGelu(mlp, l.fc1_b, N, F);
        if (mode.old_f32_residual) {
            gemm(f32, mlp, l.fc2_w, upd_f32, N, D, F);
            for (0..N) |r| for (0..D) |d| {
                h_f32[r * D + d] += upd_f32[r * D + d] + f32Of(l.fc2_b[d]);
            };
        } else {
            gemm(u16, mlp, l.fc2_w, norm, N, D, F);
            biasResAdd(h_bf, norm, l.fc2_b, N, D);
        }
    }

    if (mode.old_f32_residual) layerNormF32(h_f32, w.ln_post_w, w.ln_post_b, norm, N, D, c.layer_norm_eps, tmp) else layerNormBf16(h_bf, w.ln_post_w, w.ln_post_b, norm, N, D, c.layer_norm_eps, tmp, row_f32);
    for (0..T) |o| for (0..D) |d| for (0..4) |qi| {
        mlp[o * 4 * D + d * 4 + qi] = norm[@as(usize, p.merge_src[o * 4 + qi]) * D + d];
    };
    try runTail(a, c, w, mlp[0 .. T * 4 * D], T, tmp, out);
}

test "Round-3 witness 1: QKV projection rounds to BF16 before bias add (0x3f80 vs old 0x3f81)" {
    const v_gemm: f32 = 1.0 + 0x1p-8;
    const bias: u16 = vplan.bf16Bits(0x1p-8);
    try std.testing.expectEqual(@as(u16, 0x3f80), vplan.bf16Bits(f32Of(vplan.bf16Bits(v_gemm)) + f32Of(bias)));
    try std.testing.expectEqual(@as(u16, 0x3f81), vplan.bf16Bits(v_gemm + f32Of(bias)));
}

test "Round-3 witness 2: attention keeps FP32 probabilities before V multiply (0x391c vs old 0x0000)" {
    const scale: f32 = 1.0 / @sqrt(@as(f32, 96));
    var q: [2 * 96]u16 = @splat(0);
    var k: [2 * 96]u16 = @splat(0);
    var v: [2 * 96]u16 = @splat(0);
    q[0] = vplan.bf16Bits(16.0);
    k[0] = vplan.bf16Bits(57.0);
    v[96] = 0x7c3e;
    var qkv: [2 * 3 * 96]u16 = undefined;
    packQkv(&q, &k, &v, &qkv, 2, 96);
    var cuda_out: [2 * 96]u16 = undefined;
    var hip_out: [2 * 96]u16 = undefined;
    var old_out: [2 * 96]u16 = undefined;
    cudaAttention96Ref(&q, &k, &v, &.{ .{ 0, 2 }, .{ 0, 2 } }, 2, 1, scale, &cuda_out);
    hipAttention96Model(&qkv, &.{.{ 0, 2 }}, 1, scale, .{}, &hip_out);
    hipAttention96Model(&qkv, &.{.{ 0, 2 }}, 1, scale, .{ .old_bf16_probs = true }, &old_out);
    try std.testing.expectEqual(@as(u16, 0x391c), cuda_out[0]);
    try std.testing.expectEqualSlices(u16, &cuda_out, &hip_out);
    try std.testing.expectEqual(@as(u16, 0x0000), old_out[0]);
}

test "Round-3 witness 3: BF16 residual between layers matches CUDA (0x3f80 vs old FP32 residual 0x3f81)" {
    const b: u16 = vplan.bf16Bits(0x1p-9);
    const upd0: u16 = vplan.bf16Bits(0x1p-9);
    const upd1: u16 = vplan.bf16Bits(0x1p-8);
    var h_bf: u16 = vplan.bf16Bits(1.0);
    h_bf = vplan.bf16Bits((f32Of(h_bf) + f32Of(upd0)) + f32Of(b));
    h_bf = vplan.bf16Bits((f32Of(h_bf) + f32Of(upd1)) + 0.0);
    try std.testing.expectEqual(@as(u16, 0x3f80), h_bf);
    try std.testing.expectEqual(@as(u16, 0x3f81), vplan.bf16Bits((1.0 + f32Of(upd0) + f32Of(b)) + f32Of(upd1)));
}

test "Round-4 witness 4: finite BF16 Q/K -inf overflow on key 0 matches CUDA NaN (NaN vs old HIP 0x3f80)" {
    const scale: f32 = 1.0 / @sqrt(@as(f32, 96));
    const q_big: u16 = vplan.bf16Bits(0x1p70);
    const k_neg: u16 = vplan.bf16Bits(-0x1p70);
    const one: u16 = vplan.bf16Bits(1.0);
    try std.testing.expect(std.math.isFinite(f32Of(q_big)) and std.math.isFinite(f32Of(k_neg)) and std.math.isFinite(f32Of(q_big) * scale));
    try std.testing.expectEqual(-std.math.inf(f32), (f32Of(q_big) * scale) * f32Of(k_neg));

    const bounds = [_][2]u32{ .{ 0, 4 }, .{ 0, 4 }, .{ 0, 4 }, .{ 0, 4 } };
    const spans = [_][2]u32{.{ 0, 4 }};
    var q: [4 * 96]u16 = @splat(0);
    var k: [4 * 96]u16 = @splat(0);
    var v: [4 * 96]u16 = @splat(one);
    var qkv: [4 * 3 * 96]u16 = undefined;
    q[0] = q_big;
    k[0] = k_neg;
    packQkv(&q, &k, &v, &qkv, 4, 96);

    var cuda_out: [4 * 96]u16 = undefined;
    var hip_out: [4 * 96]u16 = undefined;
    var old_out: [4 * 96]u16 = undefined;
    cudaAttention96Ref(&q, &k, &v, &bounds, 4, 1, scale, &cuda_out);
    hipAttention96Model(&qkv, &spans, 1, scale, .{}, &hip_out);
    hipAttention96Model(&qkv, &spans, 1, scale, .{ .old_neg_inf_clamp = true }, &old_out);
    for (cuda_out[0..96], hip_out[0..96], old_out[0..96]) |cw, hw, ow| {
        try std.testing.expect(std.math.isNan(f32Of(cw)));
        try std.testing.expect(std.math.isNan(f32Of(hw)));
        try std.testing.expectEqual(one, ow);
    }
    try std.testing.expectEqualSlices(u16, &cuda_out, &hip_out);

    // Key 0 finite (score 0) followed by key 1 -inf overflow: expf(-inf - 0) == 0, so both output 1.0.
    k[0] = 0;
    k[96] = k_neg;
    packQkv(&q, &k, &v, &qkv, 4, 96);
    cudaAttention96Ref(&q, &k, &v, &bounds, 4, 1, scale, &cuda_out);
    hipAttention96Model(&qkv, &spans, 1, scale, .{}, &hip_out);
    for (cuda_out[0..96]) |cw| try std.testing.expectEqual(one, cw);
    try std.testing.expectEqualSlices(u16, &cuda_out, &hip_out);
}

test "Full vision tower (shared CPU GEMM): HIP custom ops match CUDA bit-for-bit across square/rect/window/full" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var cfg: VisionConfig = .{ .hidden_size = 192, .intermediate_size = 384, .num_hidden_layers = 4, .num_attention_heads = 2, .pos_emb_height = 2, .pos_emb_width = 2, .out_hidden_size = 768, .projector_hidden_size = 256, .text_hidden_size = 320, .is_full_layer = @splat(false) };
    cfg.is_full_layer[1] = true;
    cfg.is_full_layer[3] = true;
    const weights = try TowerWeights.initRandom(a, &cfg, 0x51a0_c0da);
    const cases = [_]struct { w: u32, h: u32, use_ij: bool }{ .{ .w = 56, .h = 56, .use_ij = true }, .{ .w = 56, .h = 56, .use_ij = false }, .{ .w = 56, .h = 28, .use_ij = true }, .{ .w = 56, .h = 28, .use_ij = false } };

    for (cases, 0..) |tc, ci| {
        cfg.use_ij_pos_encoding = tc.use_ij;
        const rgb = try a.alloc(u8, tc.w * tc.h * 3);
        for (rgb, 0..) |*px, i| px.* = @intCast((i * 41 + ci * 19 + 7) % 256);
        const prep = try media.prepareRgbImage(a, &cfg, .{ .pixels = rgb, .width = tc.w, .height = tc.h }, 0, 64);
        const T: usize = prep.tokens;
        const cuda_out = try a.alloc(u16, T * cfg.text_hidden_size);
        const hip_out = try a.alloc(u16, T * cfg.text_hidden_size);
        try runCudaTower(a, &cfg, &weights, prep.pixels, prep.gh, prep.gw, cuda_out);
        try runHipTower(a, &cfg, &weights, prep.pixels, prep.gh, prep.gw, .{}, hip_out);
        try std.testing.expectEqualSlices(u16, cuda_out, hip_out);
        if (ci == 0) {
            const old_out = try a.alloc(u16, T * cfg.text_hidden_size);
            for ([_]HipMode{ .{ .old_qkv_f32 = true }, .{ .old_f32_residual = true }, .{ .old_bf16_probs = true } }) |m| {
                try runHipTower(a, &cfg, &weights, prep.pixels, prep.gh, prep.gw, m, old_out);
                try std.testing.expect(!std.mem.eql(u16, cuda_out, old_out));
            }
        }
    }
}
