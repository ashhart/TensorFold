//! FP64 formulas for Muse Glimmer's HIP image-tower launches, and each output's derived error allowance.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const sums = core.contract.rows;

/// fp32's and bf16's unit roundoff, and the smallest steps each store can take near zero.
const u = 0x1p-24;
const ub = 0x1p-8;
const floor_f32 = 0x1p-149;
const floor_bf16 = 0x1p-133;

/// How a formula's sums run: exact in float64 (`exact`), or in an accumulator and order as gate 4 replays them.
pub const Sum = struct {
    acc: c.Accum = .none,
    order: g.Order = .sequential,
    pub const exact: Sum = .{};
};

fn total(values: []const f64, s: Sum) f64 {
    if (s.acc != .none) return sums.sumIn(s.acc, s.order, values);
    var t: f64 = 0;
    for (values) |v| t += v;
    return t;
}

pub fn b16(x: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

fn gamma(n: usize) f64 {
    return c.gamma(@floatFromInt(n), u);
}

/// The allowance once `work` of fp32 error is stored as `out`: the store's own rounding of the value and the work.
fn stored(out: c.Elem, want: f64, work: f64) f64 {
    return switch (out) {
        .f32 => work + u * (@abs(want) + work) + floor_f32,
        else => work + ub * (@abs(want) + work) + floor_bf16,
    };
}

/// out[r, d] = sum_{i < k} pixels[r, i] * w[d, i]; fp32 products and sum allowed.
pub fn patchProj(pixels: []const f64, wv: []const f64, rows: usize, k: usize, d: usize, want: []f64, allow: ?[]f64, s: Sum, scratch: []f64) void {
    for (0..rows) |r| {
        const px = pixels[r * k ..][0..k];
        for (0..d) |col| {
            const wr = wv[col * k ..][0..k];
            var mag: f64 = 0;
            for (scratch[0..k], px, wr) |*t, a, b| {
                t.* = a * b;
                mag += @abs(t.*);
            }
            const at = r * d + col;
            want[at] = total(scratch[0..k], s);
            if (allow) |a| a[at] = stored(.f32, want[at], 2 * gamma(k + 1) * mag);
        }
    }
}

/// o = x + p, p the four taps' table rows weighed; fp32 taps, fp32 add and one bf16 store allowed.
pub fn posAdd(x: []const f64, table: []const f64, idx: []const i32, wt: []const f64, d: usize, want: []f64, allow: ?[]f64, s: Sum) void {
    var terms: [4]f64 = undefined;
    for (want, 0..) |*w, i| {
        const r = i / d;
        const col = i % d;
        var mag: f64 = 0;
        for (&terms, 0..) |*t, j| {
            t.* = table[@as(usize, @intCast(idx[r * 4 + j])) * d + col] * wt[r * 4 + j];
            mag += @abs(t.*);
        }
        const p = total(&terms, s);
        w.* = x[i] + p;
        if (allow) |a| {
            const ep = 2 * gamma(4) * mag;
            const work = ep + 2 * u * (@abs(x[i]) + @abs(p));
            a[i] = stored(.bf16, w.*, work);
        }
    }
}

/// y = (x - mean) rstd w + b over rows of d, two passes; the fp32 mean, variance and rstd errors carried to outputs.
pub fn layerNorm(x: []const f64, wv: []const f64, bv: []const f64, d: usize, eps: f32, out: c.Elem, want: []f64, allow: ?[]f64, s: Sum, scratch: []f64) void {
    const rows = x.len / d;
    const n: f64 = @floatFromInt(d);
    for (0..rows) |r| {
        const row = x[r * d ..][0..d];
        var abs_sum: f64 = 0;
        for (row) |v| abs_sum += @abs(v);
        const mean = total(row, s) / n;
        var dev_abs: f64 = 0;
        var dev_most: f64 = 0;
        for (scratch[0..d], row) |*t, v| {
            t.* = (v - mean) * (v - mean);
            dev_abs += @abs(v - mean);
            dev_most = @max(dev_most, @abs(v - mean));
        }
        const variance = total(scratch[0..d], s) / n;
        const rstd = 1 / @sqrt(variance + @as(f64, eps));
        const dmean = gamma(d) * abs_sum / n + u * @abs(mean);
        const e = dmean + u * dev_most;
        const dvar = gamma(d + 3) * variance + 2 * e * dev_abs / n + e * e;
        const rel_rstd = 0.5 * dvar / (variance + @as(f64, eps)) + 3 * u;
        for (row, 0..) |v, i| {
            const at = r * d + i;
            const z = (v - mean) * rstd;
            want[at] = z * wv[i] + bv[i];
            if (allow) |a| {
                const dz = rstd * (dmean + u * @abs(v - mean)) + @abs(z) * (rel_rstd + u);
                const work = 2 * (@abs(wv[i]) * dz + 2 * u * (@abs(z * wv[i]) + @abs(bv[i])));
                a[at] = stored(out, want[at], work);
            }
        }
    }
}

/// The fp32 sum a + b, then bf16: the kernel's rounding points before its rotation, modelled exactly.
pub fn sumBf16(a: f64, b: f64) f64 {
    const s32: f32 = @as(f32, @floatCast(a)) + @as(f32, @floatCast(b));
    return b16(s32);
}

/// qkv [rows, 3 heads dim] bf16: q and k heads rotate_half by fp32 cos and sin [rows, dim / 2], v bias-added.
pub fn qkvRope(acc: []const f64, bias: []const f64, cs: []const f64, sn: []const f64, heads: usize, dim: usize, want: []f64, allow: ?[]f64) void {
    const width = 3 * heads * dim;
    const half = dim / 2;
    const rows = acc.len / width;
    for (0..rows) |r| {
        for (0..width) |e| {
            const at = r * width + e;
            if (e >= 2 * heads * dim) {
                want[at] = sumBf16(acc[at], bias[e]);
                if (allow) |a| a[at] = floor_bf16;
                continue;
            }
            const i = e % dim;
            const lo = e - i + i % half;
            const hi = lo + half;
            const x = sumBf16(acc[r * width + lo], bias[lo]);
            const y = sumBf16(acc[r * width + hi], bias[hi]);
            const cv = cs[r * half + i % half];
            const sv = sn[r * half + i % half];
            const p1, const p2 = if (i < half) .{ x * cv, -y * sv } else .{ y * cv, x * sv };
            want[at] = p1 + p2;
            if (allow) |a| a[at] = stored(.bf16, want[at], 3 * u * (@abs(p1) + @abs(p2)));
        }
    }
}

/// bf16((h + upd) + b): two fp32 adds in CUDA order, then the bf16 store.
pub fn residual(h: []const f64, upd: []const f64, bias: []const f64, n: usize, want: []f64, allow: ?[]f64) void {
    for (want, 0..) |*w, i| {
        const sum = h[i] + upd[i];
        w.* = sum + bias[i % n];
        if (allow) |a| a[i] = stored(.bf16, w.*, u * (@abs(sum) + @abs(w.*)));
    }
}

extern "c" fn erfc(f64) f64;

/// gelu_erf(x) = 0.5 * x * erfc(-x / sqrt 2), and the fp32 kernel's error at x: scaled arg, erfcf, products.
pub fn geluAt(x: f64) struct { f64, f64 } {
    const arg = x / @sqrt(@as(f64, 2));
    const ec = erfc(-arg);
    const y = 0.5 * x * ec;
    if (!std.math.isFinite(y)) return .{ y, 0 };
    const derfc = 8 * u * ec + 2.0 / @sqrt(std.math.pi) * @exp(-arg * arg) * 2 * u * @abs(arg);
    const work = 2 * (0.5 * @abs(x) * (derfc + 2 * u * ec) + 2 * u * @abs(y));
    return .{ y, work };
}

/// y = bf16(gelu(x)) on values already as the kernel evaluates them (bf16 inputs, or unrounded f32(y) + f32(b)).
pub fn gelu(x: []const f64, want: []f64, allow: ?[]f64) void {
    for (x, want, 0..) |v, *w, i| {
        const y, const work = geluAt(v);
        w.* = y;
        if (allow) |a| a[i] = stored(.bf16, y, work);
    }
}

/// y = bf16(gelu(f32(y_bf16) + f32(b_bf16))), matching CUDA's BF16-before-bias rounding boundary.
pub fn biasGelu(y_in: []const f64, bias: []const f64, n: usize, want: []f64, allow: ?[]f64) void {
    for (y_in, want, 0..) |yv, *w, i| {
        const sum_f32: f32 = @as(f32, @floatCast(yv)) + @as(f32, @floatCast(bias[i % n]));
        const y, const work = geluAt(sum_f32);
        w.* = y;
        if (allow) |a| a[i] = stored(.bf16, y, work);
    }
}

/// y [rows, 4 ch] = x[src[4 o + q], ch] at column 4 ch + q: a gather, exact.
pub fn merge(x: []const f64, src: []const u32, ch: usize, want: []f64) void {
    for (want, 0..) |*w, i| {
        const o = i / (4 * ch);
        const e = i % (4 * ch);
        w.* = x[@as(usize, src[o * 4 + e % 4]) * ch + e / 4];
    }
}

/// y = x rsqrt(mean(x^2) + eps) over rows of d; fp32 squares' sum, mean, sqrt, divide and product allowed.
pub fn rms(x: []const f64, d: usize, eps: f32, want: []f64, allow: ?[]f64, s: Sum, scratch: []f64) void {
    const rows = x.len / d;
    for (0..rows) |r| {
        const row = x[r * d ..][0..d];
        for (scratch[0..d], row) |*t, v| t.* = v * v;
        const rstd = 1 / @sqrt(total(scratch[0..d], s) / @as(f64, @floatFromInt(d)) + @as(f64, eps));
        for (row, 0..) |v, i| {
            const at = r * d + i;
            want[at] = v * rstd;
            if (allow) |a| a[at] = stored(.bf16, want[at], 2 * @abs(want[at]) * (0.5 * gamma(d) + 6 * u));
        }
    }
}

/// The span table the attention case launches over `rows`: lengths cycle through ragged and one-row spans.
pub const span_cycle = [_]u32{ 1, 2, 37, 129, 64, 200, 3, 128, 255, 65, 300 };

/// `rows` split into the cycle's spans in order, the last one cut short; returns how many.
pub fn windowSpans(rows: usize, out: []u32) usize {
    var at: usize = 0;
    var n: usize = 0;
    while (at < rows) : (n += 1) {
        const len = @min(span_cycle[n % span_cycle.len], rows - at);
        out[2 * n] = @intCast(at);
        out[2 * n + 1] = @intCast(len);
        at += len;
    }
    return n;
}

/// Per-span softmax(q k^T scale) v of qkv [rows, 3 heads 96]; fp32 scores, probabilities and sums, bf16 store.
pub fn attention(qkv: []const f64, spans: []const u32, heads: usize, scale: f32, want: []f64, allow: ?[]f64, s: Sum, scratch: []f64) void {
    const dim = 96;
    const stride = 3 * heads * dim;
    const sc: f64 = scale;
    const count = spans.len / 2;
    for (0..count) |z| {
        const start: usize = spans[2 * z];
        const len: usize = spans[2 * z + 1];
        const score = scratch[0..len];
        const weight = scratch[len..][0..len];
        const rel = scratch[2 * len ..][0..len];
        const terms = scratch[3 * len ..][0..@max(len, dim)];
        const tiles: f64 = @floatFromInt((len + 15) / 16);
        for (0..heads) |h| {
            for (0..len) |qi| {
                const q = qkv[(start + qi) * stride + h * dim ..][0..dim];
                var most = -std.math.inf(f64);
                for (score, rel, 0..) |*sj, *rj, j| {
                    const k = qkv[(start + j) * stride + (heads + h) * dim ..][0..dim];
                    var mag: f64 = 0;
                    for (terms[0..dim], q, k) |*t, a, b| {
                        t.* = a * b;
                        mag += @abs(t.*);
                    }
                    sj.* = sc * total(terms[0..dim], s);
                    if (!std.math.isNan(sj.*)) most = @max(most, sj.*);
                    rj.* = if (std.math.isFinite(sj.*)) @abs(sc) * gamma(dim + 1) * mag + 3 * u * @abs(sj.*) else 0;
                }
                var rel_most: f64 = 0;
                for (weight, score, rel) |*wj, sj, *rj| {
                    wj.* = @exp(sj - most);
                    if (std.math.isFinite(sj)) {
                        rj.* += u * @abs(sj - most) + 4 * u;
                        rel_most = @max(rel_most, rj.*);
                    }
                }
                const l = total(weight, s);
                const extra = gamma(len + 1) + 2 * tiles * u;
                for (0..dim) |d| {
                    var spread: f64 = 0;
                    for (terms[0..len], weight, rel, 0..) |*t, wj, rj, j| {
                        const v = qkv[(start + j) * stride + (2 * heads + h) * dim + d];
                        t.* = wj * v;
                        spread += wj / l * @abs(v) * (rj + extra);
                    }
                    const at = (start + qi) * heads * dim + h * dim + d;
                    want[at] = total(terms[0..len], s) / l;
                    if (allow) |a| {
                        const fp32 = 2 * (spread + @abs(want[at]) * (rel_most + extra + u));
                        a[at] = stored(.bf16, want[at], fp32);
                    }
                }
            }
        }
    }
}

/// Float64 values the attention scratch needs for its longest span.
pub fn attentionScratch(longest: usize) usize {
    return 4 * @max(longest, 96);
}

fn fillPairLoss(out: []f64, target: f64) void {
    const n = out.len;
    if (n == 1) {
        out[0] = b16(target);
        return;
    }
    const m = n / 2;
    var lb = c.toBf16(@floatCast(target * @as(f64, @floatFromInt(m)) / @as(f64, @floatFromInt(n))));
    if ((lb & 1) != 0 and lb > 0) lb -= 1;
    var best_l = c.fromBf16(lb);
    var best_r = b16(target - best_l);
    var rb0 = c.toBf16(@floatCast(target - best_l));
    for (0..5) |dr| {
        const cand = c.fromBf16(rb0 + @as(u16, @intCast(dr)));
        if (b16(best_l + cand) == target) best_r = cand;
    }
    for ([_]i32{ 0, 2, -2 }) |dl| {
        if (dl < 0 and lb < 2) continue;
        const lc = c.fromBf16(@intCast(@as(i32, lb) + dl));
        rb0 = c.toBf16(@floatCast(target - lc));
        for (0..6) |dr| {
            const rc_bits = rb0 + @as(u16, @intCast(dr));
            const rc = c.fromBf16(rc_bits);
            if (b16(lc + rc) == target and ((rc_bits & 1) == 0 or n == 2) and lc + rc > best_l + best_r) {
                best_l = lc;
                best_r = rc;
            }
        }
    }
    fillPairLoss(out[0..m], best_l);
    fillPairLoss(out[m..], best_r);
}

/// Gate 4 patch_proj stress: col 0 overflows fp16 in all orders; col 1 defeats pairwise bf16; col 2 defeats strided.
pub fn fillPatchProjStress(pixels: []f64, wv: []f64, k: usize, d: usize) void {
    @memset(pixels, 1);
    @memset(wv, 0);
    for (0..d) |col| {
        const wr = wv[col * k ..][0..k];
        if (col == 0) {
            wr[0] = 32768;
            if (k > 1) wr[1] = 32768;
            if (k > 32) wr[32] = 32768;
        } else if (col == 1) {
            fillPairLoss(wr, @floatFromInt(k));
        } else if (col == 2) {
            for (wr, 0..) |*v, i| {
                const l = i % 32;
                const j = i / 32;
                if (j == 0 and l % 2 == 1) {
                    const t: u5 = @intCast(@ctz(l + 1));
                    v.* = b16(1.0 + std.math.ldexp(@as(f64, 1.0), @as(i32, t) - 8));
                } else if (j >= 1) {
                    const shift: u5 = @intCast(@bitSizeOf(usize) - 1 - @clz(j));
                    const p2: usize = @min(@as(usize, 1) << shift, 32);
                    v.* = b16(1.0 + @as(f64, @floatFromInt(p2)) / 256.0);
                } else v.* = 1.0;
            }
        }
    }
}

/// Gate 4 pos_add stress: column 0 overflows fp16 (32768+32768), column 1 cancels 256+0.5-256 in bf16.
pub fn fillPosAddStress(x: []f64, tbl: []f64, idx: []i32, w: []f64, rows: usize, n: usize) void {
    @memset(x, 0);
    @memset(tbl, 0);
    @memset(w, 1);
    for (0..rows) |r| {
        for (0..4) |j| idx[r * 4 + j] = @intCast(j);
        if (n >= 2) x[r * n + 1] = -0.5;
    }
    tbl[0] = 32768;
    tbl[n] = 32768;
    if (n >= 2) {
        tbl[1] = 256;
        tbl[n + 1] = 0.5;
        tbl[2 * n + 1] = -256;
    }
}

/// Gate 4 layer-norm stress rows: row 0 overflows fp16 variance; row 1 defeats pairwise bf16; row 2 defeats strided.
pub fn fillLayerNormStress(x: []f64, rows: usize, d: usize) void {
    for (0..rows) |r| {
        const row = x[r * d ..][0..d];
        if (r == 0 or r >= 3) {
            for (row, 0..) |*v, i| v.* = if (i < d / 2) 128.0 else -128.0;
        } else if (r == 1) {
            fillPairLoss(row, @floatFromInt(d));
            if (d >= 2) {
                row[0] = 5.0;
                row[1] = -3.0;
            }
        } else {
            for (row, 0..) |*v, i| {
                const l = i % 32;
                const j = i / 32;
                if (j == 0 and l % 2 == 1) {
                    const t: u5 = @intCast(@ctz(l + 1));
                    v.* = b16(1.0 + std.math.ldexp(@as(f64, 1.0), @as(i32, t) - 8));
                } else if (j >= 1) {
                    const shift: u5 = @intCast(@bitSizeOf(usize) - 1 - @clz(j));
                    const p2: usize = @min(@as(usize, 1) << shift, 32);
                    v.* = b16(1.0 + @as(f64, @floatFromInt(p2)) / 256.0);
                } else v.* = 1.0;
            }
        }
    }
}

/// Gate 4 attention stress: q.k overflows fp16 and cancels 65536 in bf16 (swallowing 120) across all three orders.
pub fn fillAttentionStress(qkv: []f64, rows: usize, heads: usize) void {
    @memset(qkv, 0);
    const dim = 96;
    const stride = 3 * heads * dim;
    for (0..rows) |r| for (0..heads) |h| {
        const q = qkv[r * stride + h * dim ..][0..dim];
        q[0] = 256;
        q[1] = 256;
        q[48] = 256;
        q[49] = 256;
        for (2..32) |d| q[d] = 2;
        if (r % 2 == 0) {
            const k = qkv[r * stride + (heads + h) * dim ..][0..dim];
            k[0] = 128;
            k[1] = 128;
            k[48] = -128;
            k[49] = -128;
            for (2..32) |d| k[d] = 2;
        } else {
            const v = qkv[r * stride + (2 * heads + h) * dim ..][0..dim];
            @memset(v, 1);
        }
    };
}

/// The first index where two bf16 decodes differ, a NaN matching any NaN; null when they agree.
pub fn firstMismatch(got: []const u16, want: []const u16) ?usize {
    for (got, want, 0..) |a, b, i| {
        const both_nan = std.math.isNan(c.fromBf16(a)) and std.math.isNan(c.fromBf16(b));
        if (a != b and !both_nan) return i;
    }
    return null;
}

test "MG vision ref: a one-row span returns its value row, a span of equal scores their mean, spans never mix" {
    const heads = 1;
    const rows = 4;
    var qkv: [rows * 3 * 96]f64 = @splat(0);
    for (0..rows) |r| for (0..96) |d| {
        qkv[r * 288 + 192 + d] = @floatFromInt(r * 10 + d % 3);
    };
    qkv[0 * 288 + 96] = std.math.nan(f64); // row 0's key: span 0 is row 0 alone
    const spans = [_]u32{ 0, 1, 1, 3 };
    var want: [rows * 96]f64 = undefined;
    var allow: [rows * 96]f64 = undefined;
    var scratch: [4 * 96]f64 = undefined;
    attention(&qkv, &spans, heads, 0.1, &want, &allow, .exact, &scratch);
    for (want[0..96]) |v| try std.testing.expect(std.math.isNan(v));
    for (1..rows) |r| for (0..96) |d| {
        try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(20 + d % 3)), want[r * 96 + d], 1e-12);
        try std.testing.expect(std.math.isFinite(allow[r * 96 + d]) and allow[r * 96 + d] > 0);
    };
    attention(&qkv, spans[2..], heads, 0.1, &want, &allow, .exact, &scratch);
    try std.testing.expectEqual(@as(f64, 20), want[96]);
}

test "MG vision ref: two keys weigh their values by the softmax of their scores" {
    var qkv: [2 * 288]f64 = @splat(0);
    qkv[0] = 1; // q of row 0
    qkv[96] = 2; // k of row 0
    qkv[288 + 96] = -1; // k of row 1
    qkv[192] = 3;
    qkv[288 + 192] = 5;
    const spans = [_]u32{ 0, 2 };
    var want: [2 * 96]f64 = undefined;
    var scratch: [4 * 96]f64 = undefined;
    attention(&qkv, &spans, 1, 0.5, &want, null, .exact, &scratch);
    const e1 = @exp(@as(f64, 1));
    const e2 = @exp(@as(f64, -0.5));
    try std.testing.expectApproxEqRel((3 * e1 + 5 * e2) / (e1 + e2), want[0], 1e-14);
}

test "MG vision ref: the span table covers the rows once with one-row, ragged and multi-tile spans" {
    var spans: [2 * 64]u32 = undefined;
    const n = windowSpans(1300, &spans);
    var at: u32 = 0;
    var one = false;
    var multi = false;
    for (0..n) |i| {
        try std.testing.expectEqual(at, spans[2 * i]);
        at += spans[2 * i + 1];
        one = one or spans[2 * i + 1] == 1;
        multi = multi or (spans[2 * i + 1] > 128 and spans[2 * i + 1] % 64 != 0);
    }
    try std.testing.expectEqual(@as(u32, 1300), at);
    try std.testing.expect(one and multi);
}

test "MG vision ref: layer norm, RMS, GELU and rotation on closed forms" {
    var scratch: [4]f64 = undefined;
    const x = [_]f64{ 1, 2, 3, 4 };
    const ones = [_]f64{ 1, 1, 1, 1 };
    const zeros = [_]f64{ 0, 0, 0, 0 };
    var want: [4]f64 = undefined;
    var allow: [4]f64 = undefined;
    layerNorm(&x, &ones, &zeros, 4, 0, .f32, &want, &allow, .exact, &scratch);
    try std.testing.expectApproxEqRel(-1.5 / @sqrt(@as(f64, 1.25)), want[0], 1e-14);
    for (allow) |a| try std.testing.expect(a > 0 and a < 1e-4);
    rms(x[2..], 2, 0, want[0..2], allow[0..2], .exact, &scratch);
    try std.testing.expectApproxEqRel(3 / @sqrt(@as(f64, 12.5)), want[0], 1e-14);
    try std.testing.expectEqual(@as(f64, 0), geluAt(0)[0]);
    try std.testing.expect(std.math.isNan(geluAt(-std.math.inf(f64))[0]));
    try std.testing.expectApproxEqRel(@as(f64, 8), geluAt(8)[0], 1e-14);
    // one head of width 4: (x0, x1, y0, y1) by cos 0 and sin 1 gives (-y0, -y1, x0, x1)
    const acc = [_]f64{ 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0 };
    const bias: [12]f64 = @splat(0);
    const cs = [_]f64{ 0, 0 };
    const sn = [_]f64{ 1, 1 };
    var rot: [12]f64 = undefined;
    qkvRope(&acc, &bias, &cs, &sn, 1, 4, &rot, null);
    try std.testing.expectEqualSlices(f64, &.{ -3, -4, 1, 2 }, rot[0..4]);
}

test "MG vision ref: the merge gathers channel-major and decodes compare NaN to NaN only" {
    const x = [_]f64{ 0, 1, 10, 11, 20, 21, 30, 31 };
    const src = [_]u32{ 3, 2, 1, 0 };
    var want: [8]f64 = undefined;
    merge(&x, &src, 2, &want);
    try std.testing.expectEqualSlices(f64, &.{ 30, 20, 10, 0, 31, 21, 11, 1 }, &want);
    try std.testing.expectEqual(@as(?usize, null), firstMismatch(&.{ 0x3f80, 0x7fc0 }, &.{ 0x3f80, 0xffc1 }));
    try std.testing.expectEqual(@as(?usize, 1), firstMismatch(&.{ 0x3f80, 0x3f81 }, &.{ 0x3f80, 0x3f80 }));
}

extern "c" fn erff(f32) f32;
extern "c" fn erfcf(f32) f32;

test "MG vision ref: GELU negative tail at x=-6 preserves 0xb1cb via erfcf(-z) and rejects 0x8000" {
    const x: f32 = -6.0;
    const z: f32 = x * 0.70710678118654752;
    const old_f32: f32 = (x * 0.5) * (1.0 + erff(z));
    const cuda_f32: f32 = (0.5 * x) * erfcf(-z);
    try std.testing.expectEqual(@as(u16, 0x8000), c.toBf16(old_f32));
    try std.testing.expectEqual(@as(u16, 0xb1cb), c.toBf16(cuda_f32));
    const want, const work = geluAt(x);
    const allow = stored(.bf16, want, work);
    try std.testing.expect(@abs(c.fromBf16(c.toBf16(cuda_f32)) - want) <= allow);
    try std.testing.expect(@abs(c.fromBf16(c.toBf16(old_f32)) - want) > allow);
}

test "MG vision ref: bias-GELU rounds projection before bias and applies GELU to unrounded sum" {
    const proj_f32: f32 = 1.0 + 0x1p-9; // rounds to 1.0 in BF16 before bias
    const bias_bf16: f32 = 0x1p-8; // 0.00390625, exact BF16
    const y_bf16 = c.fromBf16(c.toBf16(proj_f32));
    var want: [1]f64 = undefined;
    var allow: [1]f64 = undefined;
    biasGelu(&.{y_bf16}, &.{bias_bf16}, 1, &want, &allow);
    const cuda_sum: f32 = @as(f32, @floatCast(y_bf16)) + bias_bf16;
    const cuda_out = c.toBf16((0.5 * cuda_sum) * erfcf(-(cuda_sum * 0.70710678118654752)));
    try std.testing.expectEqual(@as(u16, 0x3f58), cuda_out);
    try std.testing.expect(@abs(c.fromBf16(cuda_out) - want[0]) <= allow[0]);
    // Rounding after BF16 bias (1.0 + 2^-8 -> 1.0) gives 0x3f57; rounding after FP32 proj+bias gives 0x3f5a.
    const round_after_bf16: f32 = @floatCast(c.fromBf16(c.toBf16(cuda_sum)));
    const old_bf16_out = c.toBf16((0.5 * round_after_bf16) * erfcf(-(round_after_bf16 * 0.70710678118654752)));
    const round_after_f32: f32 = @floatCast(c.fromBf16(c.toBf16(proj_f32 + bias_bf16)));
    const old_f32_out = c.toBf16((0.5 * round_after_f32) * erfcf(-(round_after_f32 * 0.70710678118654752)));
    try std.testing.expectEqual(@as(u16, 0x3f57), old_bf16_out);
    try std.testing.expectEqual(@as(u16, 0x3f5a), old_f32_out);
    try std.testing.expect(old_bf16_out != cuda_out and old_f32_out != cuda_out);
}
