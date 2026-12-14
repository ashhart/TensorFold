//! Unmerged runtime LoRA on FP32 rows: y += s·B(A·x), fused multiply-adds in one fixed order, never merged into W.
const std = @import("std");
const ov = @import("runtime_lora_overlay.zig");

/// The widest adapter rank a runtime registry serves.
pub const max_rank = 512;

/// The largest alpha a runtime registry serves.
pub const max_alpha: f64 = 1 << 16;

/// The FP32 unit roundoff the error bound is stated in.
pub const unit: f64 = 0x1p-24;

/// Half the least positive FP32 subnormal: the most one rounding can lose to gradual underflow.
pub const eta: f64 = 0x1p-150;

pub const Error = error{
    InvalidRank,
    InvalidAlpha,
    InvalidScale,
    InvalidShape,
    NonFiniteAdapter,
    NonFiniteActivation,
    NonFiniteDelta,
    InvalidBatchStride,
    InvalidBatchStorage,
    BoundDomain,
};

/// Served bounds: rank 1..min(max_rank, n, k), k + rank + 1 in gamma's domain, alpha in [0, max_alpha], finite factors.
pub fn admit(o: *const ov.Overlay, alpha: f64) Error!void {
    if (o.n == 0 or o.k == 0 or o.module.len == 0) return error.InvalidShape;
    if (o.rank == 0 or o.rank > max_rank or o.rank > o.n or o.rank > o.k) return error.InvalidRank;
    if (gamma(o.k +| o.rank +| 1) == null) return error.BoundDomain; // a served shape always has a finite bound
    if (!std.math.isFinite(alpha) or alpha < 0 or alpha > max_alpha) return error.InvalidAlpha;
    if (o.scale != alpha / @as(f64, @floatFromInt(o.rank))) return error.InvalidScale;
    if (!std.math.isFinite(@as(f32, @floatCast(o.scale)))) return error.InvalidScale;
    const a_len = std.math.mul(usize, o.rank, o.k) catch return error.InvalidShape;
    const b_len = std.math.mul(usize, o.n, o.rank) catch return error.InvalidShape;
    if (o.a.len != a_len or o.b.len != b_len) return error.InvalidShape;
    for (o.a) |v| if (!std.math.isFinite(v)) return error.NonFiniteAdapter;
    for (o.b) |v| if (!std.math.isFinite(v)) return error.NonFiniteAdapter;
}

/// The FP32 scale the contract multiplies by: the overlay's alpha / rank rounded once.
pub fn scaleOf(o: *const ov.Overlay) f32 {
    return @floatCast(o.scale);
}

/// Floats `applyF32` needs in `work` for `rows` rows: the latent row, then every row's new outputs.
pub fn workFloats(o: *const ov.Overlay, rows: usize) Error!usize {
    const out = std.math.mul(usize, rows, o.n) catch return error.InvalidBatchStorage;
    return std.math.add(usize, o.rank, out) catch error.InvalidBatchStorage;
}

fn span(rows: usize, stride: usize, width: usize) Error!usize {
    const last = std.math.mul(usize, rows - 1, stride) catch return error.InvalidBatchStorage;
    return std.math.add(usize, last, width) catch error.InvalidBatchStorage;
}

/// FMA sums in index order, y[c] = fma(s, d[c], y[c]) unless d[c] or s is 0; all rows checked before any write.
pub fn applyF32(o: *const ov.Overlay, x: []const f32, x_stride: usize, y: []f32, y_stride: usize, rows: usize, work: []f32) Error!void {
    if (rows == 0) return;
    if (x_stride < o.k or y_stride < o.n) return error.InvalidBatchStride;
    if (x.len < try span(rows, x_stride, o.k) or y.len < try span(rows, y_stride, o.n)) return error.InvalidBatchStorage;
    if (work.len < try workFloats(o, rows)) return error.InvalidBatchStorage;
    for (0..rows) |row| for (x[row * x_stride ..][0..o.k]) |v| if (!std.math.isFinite(v)) return error.NonFiniteActivation;
    const s = scaleOf(o);
    const latent = work[0..o.rank];
    const fresh = work[o.rank..][0 .. rows * o.n];
    for (0..rows) |row| {
        const input = x[row * x_stride ..][0..o.k];
        for (latent, 0..) |*l, j| {
            var acc: f32 = 0;
            for (input, o.a[j * o.k ..][0..o.k]) |v, f| acc = @mulAdd(f32, v, f, acc);
            l.* = acc;
        }
        const out = fresh[row * o.n ..][0..o.n];
        for (out, y[row * y_stride ..][0..o.n], 0..) |*next, prior, c| {
            var acc: f32 = 0;
            for (latent, o.b[c * o.rank ..][0..o.rank]) |l, f| acc = @mulAdd(f32, l, f, acc);
            next.* = if (acc == 0 or s == 0) prior else @mulAdd(f32, s, acc, prior);
            if (!std.math.isFinite(next.*)) return error.NonFiniteDelta;
        }
    }
    for (0..rows) |row| @memcpy(y[row * y_stride ..][0..o.n], fresh[row * o.n ..][0..o.n]);
}

/// gamma(m) = m·u / (1 - m·u), the relative error of m nested FP32 roundings; null where m·u >= 1 leaves none.
pub fn gamma(m: usize) ?f64 {
    if (m >= 1 << 24) return null; // m·u = m / 2^24: the denominator is positive only below 2^24
    const mu = @as(f64, @floatFromInt(m)) * unit;
    return mu / (1 - mu);
}

/// |applyF32 - exact| for output c, or null past gamma's domain: each rounding is x(1 + d) + e, |d| <= u, |e| <= eta.
pub fn bound(o: *const ov.Overlay, input: []const f32, y0: f32, c: usize) ?f64 {
    const g = gamma(o.k +| o.rank +| 1) orelse return null; // a term passes at most k + rank + 1 roundings
    const s = @abs(@as(f64, scaleOf(o)));
    var terms: f64 = 0;
    var b_sum: f64 = 0;
    for (0..o.rank) |j| {
        var row: f64 = 0;
        for (input[0..o.k], o.a[j * o.k ..][0..o.k]) |v, f| row += @abs(@as(f64, v) * f);
        const b = @abs(@as(f64, o.b[c * o.rank + j]));
        terms += b * row;
        b_sum += b;
    }
    const k: f64 = @floatFromInt(o.k);
    const r: f64 = @floatFromInt(o.rank);
    const lost = eta * (1 + s * (r + k * b_sum)); // the scale-add, each B step, and each A step carried by its |B|
    return g * (@abs(@as(f64, y0)) + s * terms) + (1 + g) * lost; // later roundings grow an e by at most 1 + g
}
