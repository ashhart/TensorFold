//! Outward-rounded residual certificates and f32 dot-product rounding slack for proxy lm_head screening.
const std = @import("std");

/// Unit roundoff of the f32 accumulators the exact and proxy logits use.
pub const f32_unit: f64 = 0x1p-24;
pub const f64_unit: f64 = 0x1p-53;

/// Each f32 product that underflows adds at most half of this on top of the relative error.
pub const underflow_quantum: f64 = 0x1p-149;
pub const f32_max: f64 = std.math.floatMax(f32);

/// Per-row metadata: `residual >= ‖w - ŵ‖₂` and `norm >= ‖w‖₂`, both +inf when the row is invalid.
pub const Row = struct { residual: f32, norm: f32 };

pub fn up(v: f64) f64 {
    return std.math.nextAfter(f64, v, std.math.inf(f64));
}

pub fn down(v: f64) f64 {
    return std.math.nextAfter(f64, v, -std.math.inf(f64));
}

pub fn bf16(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

/// Round-to-nearest-even f32 to BF16; NaN stays a quiet NaN.
pub fn toBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

/// The smallest f32 at or above `v`; +inf past the f32 range or for NaN.
pub fn toF32Up(v: f64) f32 {
    if (std.math.isNan(v) or v > f32_max) return std.math.inf(f32);
    var r: f32 = @floatCast(v);
    if (@as(f64, r) < v) r = std.math.nextAfter(f32, r, std.math.inf(f32));
    return r;
}

/// Higham's gamma_n = n·u / (1 - n·u), rounded up; +inf (never prunes) once n·u reaches 1/2.
pub fn gamma(n: usize, unit: f64) f64 {
    if (n == 0) return 0;
    const nu = up(@as(f64, @floatFromInt(n)) * unit);
    if (!(nu < 0.5)) return std.math.inf(f64);
    return up(nu / down(1.0 - nu));
}

/// Upper bound of a true sum of `n` nonnegative terms from its f64 recursive sum `s`: s / (1 - g) <= s·(1 + 2g).
fn inflate(s: f64, n: usize) f64 {
    const g = gamma(n, f64_unit);
    return up(s * up(1.0 + up(2.0 * g)));
}

/// Outward-rounded ‖x‖₂ in f64; null when any element is not finite.
pub fn normUp(x: []const f32) ?f64 {
    var s: f64 = 0;
    for (x) |v| {
        if (!std.math.isFinite(v)) return null;
        const d: f64 = v;
        s += d * d;
    }
    return up(@sqrt(inflate(s, x.len + 1)));
}

/// Outward-rounded ‖w‖₂ of a BF16 row; null when any element is not finite.
pub fn rowNormUp(w: []const u16) ?f64 {
    var s: f64 = 0;
    for (w) |word| {
        const v = bf16(word);
        if (!std.math.isFinite(v)) return null;
        const d: f64 = v;
        s += d * d;
    }
    return up(@sqrt(inflate(s, w.len + 1)));
}

/// Outward-rounded ‖w - ŵ‖₂; each f64 difference may round, so the slack covers n + 3 operations.
pub fn residualUp(w: []const u16, proxy: []const f32) ?f64 {
    std.debug.assert(w.len == proxy.len);
    var s: f64 = 0;
    for (w, proxy) |word, q| {
        const v = bf16(word);
        if (!std.math.isFinite(v) or !std.math.isFinite(q)) return null;
        const d = @as(f64, v) - @as(f64, q);
        s += d * d;
    }
    return up(@sqrt(inflate(s, w.len + 3)));
}

pub fn certifyRow(w: []const u16, proxy: []const f32) Row {
    const invalid = Row{ .residual = std.math.inf(f32), .norm = std.math.inf(f32) };
    const r = residualUp(w, proxy) orelse return invalid;
    const n = rowNormUp(w) orelse return invalid;
    return .{ .residual = toF32Up(r), .norm = toF32Up(n) };
}

/// Certifies `vocab = residual.len` rows of `dim` columns; returns how many rows are invalid.
pub fn certify(
    w: []const u16,
    proxy: []const f32,
    dim: usize,
    residual: []f32,
    norm: []f32,
) error{BadShape}!usize {
    const cells = std.math.mul(usize, residual.len, dim) catch return error.BadShape;
    if (w.len != cells or proxy.len != cells or norm.len != residual.len) return error.BadShape;
    var invalid: usize = 0;
    for (residual, norm, 0..) |*r, *n, i| {
        const row = certifyRow(w[i * dim ..][0..dim], proxy[i * dim ..][0..dim]);
        r.* = row.residual;
        n.* = row.norm;
        if (!std.math.isFinite(row.residual) or !std.math.isFinite(row.norm)) invalid += 1;
    }
    return invalid;
}

/// Bound on |fl32(⟨x, v⟩) - ⟨x, v⟩| for any f32 summation order, FMA or not, with gradual underflow.
pub fn dotSlack(n: usize, x_norm: f64, v_norm: f64) f64 {
    const relative = up(gamma(n, f32_unit) * up(x_norm * v_norm));
    return up(relative + up(@as(f64, @floatFromInt(n)) * underflow_quantum));
}

/// True when no f32 product or partial sum of ⟨x, v⟩ can overflow, so `dotSlack` applies.
pub fn fitsF32(n: usize, x_norm: f64, v_norm: f64) bool {
    const g = gamma(n, f32_unit);
    const peak = up(up(up(x_norm * v_norm) * up(1.0 + g)) + up(@as(f64, @floatFromInt(n)) * underflow_quantum));
    return peak <= f32_max;
}

/// Exact lm_head logit: f32 products of `x` and BF16 weights summed in index order.
pub fn exactLogit(x: []const f32, w: []const u16) f32 {
    std.debug.assert(x.len == w.len);
    var acc: f32 = 0;
    for (x, w) |a, word| acc += a * bf16(word);
    return acc;
}

/// Proxy score in the contract's accumulator: f32 products and f32 sums (any order satisfies the slack).
pub fn proxyScore(x: []const f32, proxy: []const f32) f32 {
    std.debug.assert(x.len == proxy.len);
    var acc: f32 = 0;
    for (x, proxy) |a, q| acc += a * q;
    return acc;
}

test "outward helpers round away from the value they bound" {
    const t = std.testing;
    try t.expect(up(1.0) > 1.0 and down(1.0) < 1.0);
    try t.expectEqual(@as(f32, 1.0), toF32Up(1.0));
    try t.expect(@as(f64, toF32Up(1.0 + 0x1p-40)) > 1.0 + 0x1p-40);
    try t.expect(std.math.isPositiveInf(toF32Up(f32_max * 2)));
    try t.expect(std.math.isPositiveInf(toF32Up(std.math.nan(f64))));
    try t.expectEqual(@as(f64, 0), gamma(0, f32_unit));
    try t.expect(gamma(3, f32_unit) >= 3 * f32_unit);
    try t.expect(std.math.isPositiveInf(gamma(1 << 23, f32_unit)));
    try t.expectEqual(@as(u16, 0x3f80), toBf16(1.0 + 0x1p-8));
    try t.expectEqual(@as(u16, 0x3f82), toBf16(1.0 + 3 * 0x1p-8));
    try t.expectEqual(@as(u16, 0x7f80), toBf16(std.math.floatMax(f32)));
}
