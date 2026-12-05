//! ABI, flags, launch geometry and bit-exact FP32/BF16 reference models for Inkling 2 Mini small-kernel fusions.
const std = @import("std");

pub const hidden: u32 = 2304;
pub const rank: u32 = 64;
pub const experts: u32 = 128;
pub const topk: u32 = 8;
pub const max_rows: u32 = 64;
pub const max_group_pairs: u32 = 512;
pub const exl3_active_words: u32 = 4;
pub const exl3_down_arg: u32 = 136;
pub const exl3_meta_words: u32 = 140;
pub const eps: f32 = 1e-6;
pub const ar_scale: f32 = @bitCast(@as(u32, 0x3caaaaab));

pub const Flags = struct {
    mlp_post: bool = false,

    pub fn any(f: Flags) bool {
        return f.mlp_post;
    }
    pub fn wantsPostLib(f: Flags) bool {
        return f.mlp_post;
    }
};

pub const PostConvSegsArgs = extern struct { raw_base: u64, width: u32, n_segs: u32, boundary: u32, pad: u32 = 0 };
pub const PostConvStaticArgs = extern struct { rows: u32, channels: u32, boundary: u32 };
pub const ArNormArgs = extern struct { sources: u32, queries: u32, rows: u32 };
pub const LoopArgs = extern struct { rows: u32, stride: u32, roles: u32, scratch_stride: u32 };
pub const post_symbols = [_][:0]const u8{
    "tf_ink2_stage_conv_mlp_partial",
    "tf_ink2_stage_conv_attn_partial",
    "tf_ink2_conv_static_mlp_partial",
    "tf_ink2_conv_static_attn_partial",
};

pub fn bf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn rsqrtF32(x: f32) f32 {
    return @as(f32, 1.0) / @sqrt(x);
}

fn sigmoidF32(x: f32) f32 {
    const e: f32 = @exp(-@abs(x));
    return if (x < 0.0) e / (1.0 + e) else @as(f32, 1.0) / (1.0 + e);
}

fn orderKey(v_in: f32) u32 {
    const v: f32 = if (v_in == 0.0) 0.0 else v_in;
    const b: u32 = @bitCast(v);
    return if ((b & 0x8000_0000) != 0) ~b else (b | 0x8000_0000);
}

fn simdSum32(vals: [32]f32) f32 {
    var s: [32]f32 = vals;
    var step: usize = 16;
    while (step >= 1) : (step >>= 1) {
        for (0..step) |i| s[i] = s[i] + s[i + step];
    }
    return s[0];
}

// Simulates sp_norm on one FP32 row of width 2304 with 256 threads and explicit fma.
pub fn spNormRowRef(x: []const f32, nw: []const u16, out: []u16) void {
    std.debug.assert(x.len == hidden and nw.len == hidden and out.len == hidden);
    var part: [8]f32 = undefined;
    for (0..8) |sg| {
        var lanes: [32]f32 = undefined;
        for (0..32) |lane| {
            const t = sg * 32 + lane;
            var sum: f32 = 0.0;
            for (0..9) |k| {
                const v = x[t + k * 256];
                sum = @mulAdd(f32, v, v, sum);
            }
            lanes[lane] = sum;
        }
        part[sg] = simdSum32(lanes);
    }
    var total: f32 = 0.0;
    for (0..8) |s| total += part[s];
    const inv = rsqrtF32(total / @as(f32, 2304.0) + eps);
    for (0..hidden) |d| out[d] = bf16Bits(bf16ToF32(nw[d]) * (x[d] * inv));
}

pub fn stageConvStaticStep(hist: []u16, raw: []const u16, weight: []const u16, staged: []u16, out: []u16, rows: usize, width: usize, commit: bool) void {
    const norm = @sqrt(@as(f32, 5.0));
    for (0..width) |c| {
        var t0 = hist[c];
        var t1 = hist[width + c];
        var t2 = hist[2 * width + c];
        staged[c] = t0;
        staged[width + c] = t1;
        staged[2 * width + c] = t2;
        const w0 = bf16ToF32(weight[c * 4 + 0]);
        const w1 = bf16ToF32(weight[c * 4 + 1]);
        const w2 = bf16ToF32(weight[c * 4 + 2]);
        const w3 = bf16ToF32(weight[c * 4 + 3]);
        for (0..rows) |r| {
            const t3 = raw[r * width + c];
            staged[(3 + r) * width + c] = t3;
            var sum = bf16ToF32(t3);
            sum += w0 * bf16ToF32(t0);
            sum += w1 * bf16ToF32(t1);
            sum += w2 * bf16ToF32(t2);
            sum += w3 * bf16ToF32(t3);
            out[r * width + c] = bf16Bits(sum / norm);
            t0 = t1;
            t1 = t2;
            t2 = t3;
        }
        if (commit) {
            hist[c] = t0;
            hist[width + c] = t1;
            hist[2 * width + c] = t2;
        }
    }
}

pub fn fusedStageConvMlpPartial(hist: []u16, raw: []const u16, weight: []const u16, staged: []u16, partial: []const f32, p_out: []u16, row0: usize, rows: usize, width: usize, commit: bool) void {
    const norm = @sqrt(@as(f32, 5.0));
    for (0..width) |c| {
        var t0 = hist[c];
        var t1 = hist[width + c];
        var t2 = hist[2 * width + c];
        staged[c] = t0;
        staged[width + c] = t1;
        staged[2 * width + c] = t2;
        const w0 = bf16ToF32(weight[c * 4 + 0]);
        const w1 = bf16ToF32(weight[c * 4 + 1]);
        const w2 = bf16ToF32(weight[c * 4 + 2]);
        const w3 = bf16ToF32(weight[c * 4 + 3]);
        for (0..rows) |r| {
            const t3 = raw[r * width + c];
            staged[(3 + r) * width + c] = t3;
            var sum = bf16ToF32(t3);
            sum += w0 * bf16ToF32(t0);
            sum += w1 * bf16ToF32(t1);
            sum += w2 * bf16ToF32(t2);
            sum += w3 * bf16ToF32(t3);
            const conv_bf = bf16Bits(sum / norm);
            const idx = (row0 + r) * width + c;
            p_out[idx] = bf16Bits(partial[idx] + bf16ToF32(conv_bf));
            t0 = t1;
            t1 = t2;
            t2 = t3;
        }
        if (commit) {
            hist[c] = t0;
            hist[width + c] = t1;
            hist[2 * width + c] = t2;
        }
    }
}

pub fn fusedStageConvAttnPartial(hist: []u16, raw: []const u16, weight: []const u16, staged: []u16, p_in: []const u16, blocks: []u16, partial: []f32, row0: usize, rows: usize, width: usize, boundary: u32, commit: bool) void {
    const norm = @sqrt(@as(f32, 5.0));
    for (0..width) |c| {
        var t0 = hist[c];
        var t1 = hist[width + c];
        var t2 = hist[2 * width + c];
        staged[c] = t0;
        staged[width + c] = t1;
        staged[2 * width + c] = t2;
        const w0 = bf16ToF32(weight[c * 4 + 0]);
        const w1 = bf16ToF32(weight[c * 4 + 1]);
        const w2 = bf16ToF32(weight[c * 4 + 2]);
        const w3 = bf16ToF32(weight[c * 4 + 3]);
        for (0..rows) |r| {
            const t3 = raw[r * width + c];
            staged[(3 + r) * width + c] = t3;
            var sum = bf16ToF32(t3);
            sum += w0 * bf16ToF32(t0);
            sum += w1 * bf16ToF32(t1);
            sum += w2 * bf16ToF32(t2);
            sum += w3 * bf16ToF32(t3);
            const conv_bf = bf16Bits(sum / norm);
            const gr = row0 + r;
            const idx = gr * width + c;
            const pv = p_in[idx];
            partial[idx] = if (boundary != 0) bf16ToF32(conv_bf) else bf16ToF32(pv) + bf16ToF32(conv_bf);
            if (boundary != 0) blocks[(gr * 4 + (boundary - 1)) * width + c] = pv;
            t0 = t1;
            t1 = t2;
            t2 = t3;
        }
        if (commit) {
            hist[c] = t0;
            hist[width + c] = t1;
            hist[2 * width + c] = t2;
        }
    }
}

pub fn arRowRef(blocks: []const u16, partial_f32: ?[]const f32, partial_bf16: ?[]const u16, query: []const f32, sources: usize, out: []f32) void {
    var means: [5]f32 = undefined;
    var weights: [5]f32 = undefined;
    for (0..sources) |s| {
        var red: [8]f32 = undefined;
        for (0..8) |sg| {
            var lanes: [32]f32 = undefined;
            for (0..32) |lane| {
                const t = sg * 32 + lane;
                var ss: f32 = 0.0;
                for (0..9) |k| {
                    const d = t + k * 256;
                    const x = if (s + 1 == sources) (if (partial_f32) |pf| pf[d] else bf16ToF32(partial_bf16.?[d])) else bf16ToF32(blocks[s * hidden + d]);
                    ss += x * x;
                }
                lanes[lane] = ss;
            }
            red[sg] = simdSum32(lanes);
        }
        var ss: f32 = 0.0;
        for (0..8) |j| ss += red[j];
        means[s] = rsqrtF32(ss / @as(f32, 2304.0) + eps);
    }
    var peak: f32 = -std.math.inf(f32);
    for (0..sources) |s| {
        var red: [8]f32 = undefined;
        for (0..8) |sg| {
            var lanes: [32]f32 = undefined;
            for (0..32) |lane| {
                const t = sg * 32 + lane;
                var dot: f32 = 0.0;
                for (0..9) |k| {
                    const d = t + k * 256;
                    const x = if (s + 1 == sources) (if (partial_f32) |pf| pf[d] else bf16ToF32(partial_bf16.?[d])) else bf16ToF32(blocks[s * hidden + d]);
                    dot += query[d] * (x * means[s]);
                }
                lanes[lane] = dot;
            }
            red[sg] = simdSum32(lanes);
        }
        var dot: f32 = 0.0;
        for (0..8) |j| dot += red[j];
        weights[s] = dot * ar_scale;
        peak = @max(peak, weights[s]);
    }
    var den: f32 = 0.0;
    for (0..sources) |s| {
        weights[s] = @exp(weights[s] - peak);
        den += weights[s];
    }
    for (0..sources) |s| weights[s] = weights[s] / den;
    for (0..hidden) |d| {
        var acc: f32 = 0.0;
        for (0..sources) |s| {
            const x = if (s + 1 == sources) (if (partial_f32) |pf| pf[d] else bf16ToF32(partial_bf16.?[d])) else bf16ToF32(blocks[s * hidden + d]);
            acc += weights[s] * (x * means[s]);
        }
        out[d] = acc;
    }
}

pub fn fusedArNormRow(blocks: []const u16, partial_f32: ?[]const f32, partial_bf16: ?[]const u16, query: []const f32, nw: []const u16, sources: usize, out: []u16) void {
    var ar_tmp: [hidden]f32 = undefined;
    arRowRef(blocks, partial_f32, partial_bf16, query, sources, &ar_tmp);
    spNormRowRef(&ar_tmp, nw, out);
}

pub fn blendRowRef(h: []const f32, m: []const f32, zeta: []const u16, forget: []const u16, gain: []const u16, out: []f32) void {
    for (0..hidden) |d| {
        var fdot: f32 = 0.0;
        var gdot: f32 = 0.0;
        for (0..rank) |r| {
            const z = bf16ToF32(zeta[r]);
            fdot += bf16ToF32(forget[d * rank + r]) * z;
            gdot += bf16ToF32(gain[d * rank + r]) * z;
        }
        const f = std.math.tanh(fdot);
        const g = std.math.tanh(gdot);
        const keep: f32 = @as(f32, 1.0) - f;
        out[d] = (keep * h[d]) + (g * m[d]);
    }
}

pub fn fusedBlendNormRow(h: []const f32, m: []const f32, zeta: []const u16, forget: []const u16, gain: []const u16, nw: []const u16, out: []u16) void {
    var z_tg: [rank]f32 = undefined;
    for (0..rank) |r| z_tg[r] = bf16ToF32(zeta[r]);
    var vals: [hidden]f32 = undefined;
    var part: [8]f32 = undefined;
    for (0..8) |sg| {
        var lanes: [32]f32 = undefined;
        for (0..32) |lane| {
            const t = sg * 32 + lane;
            var sum: f32 = 0.0;
            var k0: usize = 0;
            while (k0 < 9) : (k0 += 3) {
                var fd = [3]f32{ 0, 0, 0 };
                var gd = [3]f32{ 0, 0, 0 };
                const ds = [3]usize{ t + k0 * 256, t + (k0 + 1) * 256, t + (k0 + 2) * 256 };
                var r: usize = 0;
                while (r < rank) : (r += 4) {
                    inline for (0..3) |b| {
                        inline for (0..4) |u| {
                            fd[b] += bf16ToF32(forget[ds[b] * rank + r + u]) * z_tg[r + u];
                            gd[b] += bf16ToF32(gain[ds[b] * rank + r + u]) * z_tg[r + u];
                        }
                    }
                }
                inline for (0..3) |b| {
                    const keep: f32 = @as(f32, 1.0) - std.math.tanh(fd[b]);
                    const v = (keep * h[ds[b]]) + (std.math.tanh(gd[b]) * m[ds[b]]);
                    vals[ds[b]] = v;
                    sum = @mulAdd(f32, v, v, sum);
                }
            }
            lanes[lane] = sum;
        }
        part[sg] = simdSum32(lanes);
    }
    var total: f32 = 0.0;
    for (0..8) |s| total += part[s];
    const inv = rsqrtF32(total / @as(f32, 2304.0) + eps);
    for (0..hidden) |d| out[d] = bf16Bits(bf16ToF32(nw[d]) * (vals[d] * inv));
}

fn routerDot4(a0: f32, a1: f32, a2: f32, a3: f32, b0: f32, b1: f32, b2: f32, b3: f32) f32 {
    return ((a0 * b0) + (a1 * b1)) + ((a2 * b2) + (a3 * b3));
}

pub fn routerScoreRow(x: []const u16, weight: []const u16, scores: *[experts]f32) void {
    for (0..experts) |e| {
        var lanes: [32]f32 = undefined;
        for (0..32) |lane| {
            var acc: f32 = 0.0;
            var i: usize = 8 * lane;
            while (i < hidden) : (i += 256) {
                const d0 = routerDot4(bf16ToF32(weight[e * hidden + i]), bf16ToF32(weight[e * hidden + i + 1]), bf16ToF32(weight[e * hidden + i + 2]), bf16ToF32(weight[e * hidden + i + 3]), bf16ToF32(x[i]), bf16ToF32(x[i + 1]), bf16ToF32(x[i + 2]), bf16ToF32(x[i + 3]));
                const d1 = routerDot4(bf16ToF32(weight[e * hidden + i + 4]), bf16ToF32(weight[e * hidden + i + 5]), bf16ToF32(weight[e * hidden + i + 6]), bf16ToF32(weight[e * hidden + i + 7]), bf16ToF32(x[i + 4]), bf16ToF32(x[i + 5]), bf16ToF32(x[i + 6]), bf16ToF32(x[i + 7]));
                acc += d0 + d1;
            }
            lanes[lane] = acc;
        }
        scores[e] = sigmoidF32(simdSum32(lanes));
    }
}

pub fn routerPickRow(scores: *const [experts]f32, bias: []const f32, ids: []u32, weights: []f32, use_bitmask_nan: bool) void {
    var has_nan = false;
    var key: [experts]f32 = undefined;
    for (0..experts) |e| {
        key[e] = scores[e] + bias[e];
        if (std.math.isNan(key[e])) has_nan = true;
    }
    var picked: [topk]u32 = undefined;
    var chosen: [topk]f32 = undefined;
    if (!has_nan) {
        var okey: [experts]u32 = undefined;
        for (0..experts) |e| okey[e] = orderKey(key[e]);
        var taken: [experts]bool = @splat(false);
        for (0..topk) |r| {
            var best_k: u32 = 0;
            var best_e: u32 = std.math.maxInt(u32);
            for (0..experts) |e| {
                if (!taken[e] and (okey[e] > best_k or (okey[e] == best_k and e < best_e))) {
                    best_k = okey[e];
                    best_e = @intCast(e);
                }
            }
            taken[best_e] = true;
            picked[r] = best_e;
            chosen[r] = scores[best_e];
        }
    } else if (use_bitmask_nan) {
        var used = [_]u32{ 0, 0, 0, 0 };
        for (0..topk) |j| {
            var best: usize = experts;
            for (0..experts) |e| if (((used[e >> 5] >> @intCast(e & 31)) & 1) == 0) {
                const ke = scores[e] + bias[e];
                const kb: f32 = if (best == experts) 0.0 else scores[best] + bias[best];
                if (best == experts or ke > kb) best = e;
            };
            used[best >> 5] |= @as(u32, 1) << @intCast(best & 31);
            picked[j] = @intCast(best);
            chosen[j] = scores[best];
        }
    } else {
        var used: [experts]bool = @splat(false);
        for (0..topk) |j| {
            var best: usize = experts;
            for (0..experts) |e| if (!used[e]) {
                const ke = scores[e] + bias[e];
                const kb: f32 = if (best == experts) 0.0 else scores[best] + bias[best];
                if (best == experts or ke > kb) best = e;
            };
            used[best] = true;
            picked[j] = @intCast(best);
            chosen[j] = scores[best];
        }
    }
    for (1..topk) |j| {
        const id = picked[j];
        const sc = chosen[j];
        var k = j;
        while (k > 0 and picked[k - 1] > id) : (k -= 1) {
            picked[k] = picked[k - 1];
            chosen[k] = chosen[k - 1];
        }
        picked[k] = id;
        chosen[k] = sc;
    }
    var den: f32 = 1e-20;
    for (0..topk) |j| den += chosen[j];
    for (0..topk) |j| {
        ids[j] = picked[j];
        weights[j] = (chosen[j] / den) * @as(f32, 8.0);
    }
}

pub fn groupCompactRef(ids: []const u32, counts: []u32, members: []u32, meta: []u32, cap: u32, gu_tiles: u32, down_tiles: u32) void {
    @memset(counts, 0);
    for (0..experts) |e| {
        var n: u32 = 0;
        for (ids, 0..) |id, p| {
            if (id == e) {
                if (n < cap) members[e * cap + n] = @intCast(p);
                n += 1;
            }
        }
        counts[e] = @min(n, cap);
    }
    var nactive: u32 = 0;
    for (0..experts) |e| {
        if (counts[e] != 0) {
            meta[exl3_active_words + nactive] = @intCast(e);
            nactive += 1;
        }
    }
    meta[0] = gu_tiles;
    meta[1] = nactive;
    meta[2] = 1;
    meta[exl3_down_arg] = down_tiles;
    meta[exl3_down_arg + 1] = nactive;
    meta[exl3_down_arg + 2] = 1;
}
