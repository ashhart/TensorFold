//! Device vision comparator: 0-bit-diff HIP packed/bf16 equality, bounded 50-layer rocBLAS-vs-cuBLASLt parity.
const std = @import("std");
const vplan = @import("vision_plan.zig");

pub const Metrics = struct {
    tokens: usize,
    width: usize,
    exact_bf16_diffs: usize,
    max_bf16_ulp: u32,
    max_abs_diff: f32,
    mean_abs_diff: f64,
    max_rel_l2: f64,
    mean_rel_l2: f64,
    overall_cos: f64,
    min_row_cos: f64,
    max_ref_abs: f32,
    nonfinite_a: usize,
    nonfinite_b: usize,
};

/// Bounded 50-layer rocBLAS-vs-cuBLASLt parity defaults with stated margins over non-outlier gfx1201 vs CUDA outputs.
pub const Limits = struct {
    /// Overall tensor cosine similarity floor across all image tokens (margin: 0.007 below 0.9971).
    min_overall_cos: f64 = 0.990,
    /// Mean per-token-row relative L2 distance ceiling (margin: 1.28x measured 0.0624).
    max_mean_rel_l2: f64 = 0.08,
    /// Worst-case per-token-row relative L2 distance ceiling (margin: 1.24x measured 0.2251).
    max_rel_l2: f64 = 0.28,
    /// Mean element-wise absolute difference ceiling (margin: 1.30x measured 0.0462).
    max_mean_abs_diff: f64 = 0.06,
    /// Maximum element-wise absolute difference ceiling (margin: 1.38x measured 3.250).
    max_abs_diff: f32 = 4.5,
    /// Maximum signed-magnitude BF16 ULP distance (+-1.5 zero-crossing span; +176 ULPs over 32464).
    max_bf16_ulp: u32 = 32640,
    /// Worst-case per-token-row cosine similarity floor (margin: 0.025 below measured 0.9747).
    min_row_cos: f64 = 0.95,

    /// Strict 0-diff / 0-ULP bounds for HIP-internal .@"packed" vs .bf16 storage equivalence.
    pub const exact: Limits = .{
        .min_overall_cos = 1.0,
        .max_mean_rel_l2 = 0.0,
        .max_rel_l2 = 0.0,
        .max_mean_abs_diff = 0.0,
        .max_abs_diff = 0.0,
        .max_bf16_ulp = 0,
        .min_row_cos = 1.0,
    };
};

pub const Error = error{ ShapeMismatch, NonFinite, StorageMismatch, ParityExceeded };

fn bf16Ordered(bits: u16) i32 {
    const u: i32 = bits;
    return if ((bits & 0x8000) != 0) 0x8000 - u else u;
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    // Normalize -0.0 and +0.0 to equal.
    const na: u16 = if ((a & 0x7fff) == 0) 0 else a;
    const nb: u16 = if ((b & 0x7fff) == 0) 0 else b;
    const d = bf16Ordered(na) - bf16Ordered(nb);
    return @intCast(if (d < 0) -d else d);
}

/// Compares two [tokens, width] F32 row tensors (decoded verbatim from BF16 device outputs).
pub fn compareF32Rows(a: []const f32, b: []const f32, tokens: usize, width: usize) Error!Metrics {
    const expected = std.math.mul(usize, tokens, width) catch return error.ShapeMismatch;
    if (tokens == 0 or width == 0 or a.len != expected or b.len != expected) return error.ShapeMismatch;
    var exact_diffs: usize = 0;
    var max_ulp: u32 = 0;
    var max_abs: f32 = 0;
    var sum_abs: f64 = 0;
    var max_rel_l2: f64 = 0;
    var sum_rel_l2: f64 = 0;
    var min_row_cos: f64 = 1.0;
    var total_dot: f64 = 0;
    var total_na: f64 = 0;
    var total_nb: f64 = 0;
    var max_ref: f32 = 0;
    var nf_a: usize = 0;
    var nf_b: usize = 0;

    for (0..tokens) |r| {
        const ra = a[r * width ..][0..width];
        const rb = b[r * width ..][0..width];
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        var dd: f64 = 0;
        for (ra, rb) |va, vb| {
            const fa = std.math.isFinite(va);
            const fb = std.math.isFinite(vb);
            if (!fa) nf_a += 1;
            if (!fb) nf_b += 1;
            if (!fa or !fb) continue;
            const ba = vplan.bf16Bits(va);
            const bb = vplan.bf16Bits(vb);
            if (ba != bb) exact_diffs += 1;
            max_ulp = @max(max_ulp, bf16UlpDiff(ba, bb));
            const ad: f32 = @abs(va - vb);
            max_abs = @max(max_abs, ad);
            sum_abs += ad;
            max_ref = @max(max_ref, @abs(vb));
            const da: f64 = va;
            const db: f64 = vb;
            const diff = da - db;
            dot += da * db;
            na += da * da;
            nb += db * db;
            dd += diff * diff;
        }
        total_dot += dot;
        total_na += na;
        total_nb += nb;
        const rel = if (nb > 0) @sqrt(dd / nb) else @sqrt(dd);
        max_rel_l2 = @max(max_rel_l2, rel);
        sum_rel_l2 += rel;
        const denom = @sqrt(na * nb);
        const rcos: f64 = if (denom > 0) dot / denom else if (dd == 0) 1.0 else 0.0;
        min_row_cos = @min(min_row_cos, rcos);
    }
    if (nf_a != 0 or nf_b != 0) return error.NonFinite;
    const total_denom = @sqrt(total_na * total_nb);
    const overall_cos: f64 = if (total_denom > 0) total_dot / total_denom else if (max_abs == 0) 1.0 else 0.0;
    return .{
        .tokens = tokens,
        .width = width,
        .exact_bf16_diffs = exact_diffs,
        .max_bf16_ulp = max_ulp,
        .max_abs_diff = max_abs,
        .mean_abs_diff = sum_abs / @as(f64, @floatFromInt(expected)),
        .max_rel_l2 = max_rel_l2,
        .mean_rel_l2 = sum_rel_l2 / @as(f64, @floatFromInt(tokens)),
        .overall_cos = overall_cos,
        .min_row_cos = min_row_cos,
        .max_ref_abs = max_ref,
        .nonfinite_a = nf_a,
        .nonfinite_b = nf_b,
    };
}

/// Enforces 0-bit-diff exact equality between HIP-internal .@"packed" and .bf16 storage outputs.
pub fn checkExactBf16(a: []const f32, b: []const f32) Error!void {
    if (a.len == 0 or a.len != b.len) return error.ShapeMismatch;
    for (a, b) |va, vb| {
        if (!std.math.isFinite(va) or !std.math.isFinite(vb)) return error.NonFinite;
        if (@as(u32, @bitCast(va)) != @as(u32, @bitCast(vb))) return error.StorageMismatch;
    }
}

/// Enforces finite bounds (0-ULP via Limits.exact, or cross-vendor rocBLAS vs cuBLASLt bounds).
pub fn checkBounds(m: Metrics, lim: Limits) Error!void {
    if (m.nonfinite_a != 0 or m.nonfinite_b != 0) return error.NonFinite;
    if (!std.math.isFinite(m.overall_cos) or !std.math.isFinite(m.mean_rel_l2) or
        !std.math.isFinite(m.max_rel_l2) or !std.math.isFinite(m.mean_abs_diff) or
        !std.math.isFinite(m.max_abs_diff) or !std.math.isFinite(m.min_row_cos)) return error.NonFinite;
    if (!std.math.isFinite(lim.min_overall_cos) or !std.math.isFinite(lim.max_mean_rel_l2) or
        !std.math.isFinite(lim.max_rel_l2) or !std.math.isFinite(lim.max_mean_abs_diff) or
        !std.math.isFinite(lim.max_abs_diff) or !std.math.isFinite(lim.min_row_cos)) return error.NonFinite;
    if (m.overall_cos < lim.min_overall_cos or m.mean_rel_l2 > lim.max_mean_rel_l2 or
        m.max_rel_l2 > lim.max_rel_l2 or m.mean_abs_diff > lim.max_mean_abs_diff or
        m.max_abs_diff > lim.max_abs_diff or m.max_bf16_ulp > lim.max_bf16_ulp or
        m.min_row_cos < lim.min_row_cos)
    {
        return error.ParityExceeded;
    }
}

/// Hex-encoded SHA-256 of raw device output bytes for reproducible cross-host logs.
pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn printReport(label: []const u8, m: Metrics) void {
    std.debug.print(
        "{s}: [{d}, {d}] bf16_diffs={d}/{d} max_ulp={d} max_abs={e:.3} (max_ref={d:.3}) mean_abs={e:.3} max_rel_l2={e:.3} mean_rel_l2={e:.3} cos={d:.6} min_row_cos={d:.6}\n",
        .{ label, m.tokens, m.width, m.exact_bf16_diffs, m.tokens * m.width, m.max_bf16_ulp, m.max_abs_diff, m.max_ref_abs, m.mean_abs_diff, m.max_rel_l2, m.mean_rel_l2, m.overall_cos, m.min_row_cos },
    );
}

test "hip_vision_compare: exact, 1-ULP, tightened default bounds, NaN/Inf limits and shape negative controls" {
    const ref = [_]f32{ 1.0, -2.0, 0.5, 4.0, -0.25, 3.0, 1.5, -1.0 };
    const same = ref;
    const m0 = try compareF32Rows(&same, &ref, 2, 4);
    try std.testing.expectEqual(@as(usize, 0), m0.exact_bf16_diffs);
    try std.testing.expectEqual(@as(u32, 0), m0.max_bf16_ulp);
    try std.testing.expectEqual(@as(f32, 0), m0.max_abs_diff);
    try std.testing.expectEqual(@as(f64, 0), m0.max_rel_l2);
    try std.testing.expect(m0.min_row_cos > 0.999999);
    try checkExactBf16(&same, &ref);
    try checkBounds(m0, Limits.exact);
    try checkBounds(m0, .{});

    // 1 BF16 ULP perturbation on element 0 (1.0 -> 1.0078125): passes tightened cross-vendor bounds, fails exact.
    var one_ulp = ref;
    one_ulp[0] = @bitCast(@as(u32, vplan.bf16Bits(1.0) + 1) << 16);
    const m1 = try compareF32Rows(&one_ulp, &ref, 2, 4);
    try std.testing.expectEqual(@as(usize, 1), m1.exact_bf16_diffs);
    try std.testing.expectEqual(@as(u32, 1), m1.max_bf16_ulp);
    try checkBounds(m1, .{});
    try std.testing.expectError(error.ParityExceeded, checkBounds(m1, Limits.exact));
    try std.testing.expectError(error.ParityExceeded, checkBounds(m1, .{ .max_bf16_ulp = 0 }));
    try std.testing.expectError(error.StorageMismatch, checkExactBf16(&one_ulp, &ref));

    // Negative control: tightened max_abs_diff (4.5) rejects an 8.0 spike independently and under defaults.
    const big_ref = [_]f32{ 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0 };
    var big_spike = big_ref;
    big_spike[0] = 1008.0;
    const mabs = try compareF32Rows(&big_spike, &big_ref, 2, 4);
    try std.testing.expect(mabs.overall_cos > 0.999 and mabs.max_rel_l2 < 0.02 and mabs.max_bf16_ulp < 16);
    try std.testing.expectError(error.ParityExceeded, checkBounds(mabs, .{}));
    try std.testing.expectError(error.ParityExceeded, checkBounds(mabs, .{ .max_mean_abs_diff = 2.0 }));

    // Negative control: max_mean_abs_diff (0.06) rejects uniform 0.125 drift even when cos/L2/max_abs pass.
    var mean_drift = [_]f32{ 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0 };
    const mean_ref = mean_drift;
    for (&mean_drift) |*v| v.* += 0.125;
    const mmean = try compareF32Rows(&mean_drift, &mean_ref, 2, 4);
    try std.testing.expect(mmean.overall_cos > 0.9999 and mmean.max_rel_l2 < 0.02 and mmean.max_abs_diff < 1.0);
    try std.testing.expectError(error.ParityExceeded, checkBounds(mmean, .{}));

    // Negative control: tightened max_bf16_ulp (32640 = +-1.5 sign span) rejects +-1.5078 sign-crossing independently.
    const ulp_ref = [_]f32{ 1.5, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0 };
    var ulp_bad = ulp_ref;
    ulp_bad[0] = -1.5078125;
    const mulp = try compareF32Rows(&ulp_bad, &ulp_ref, 2, 4);
    try std.testing.expectEqual(@as(u32, 32641), mulp.max_bf16_ulp);
    try std.testing.expectError(error.ParityExceeded, checkBounds(mulp, .{}));
    try std.testing.expectError(error.ParityExceeded, checkBounds(mulp, .{ .max_mean_abs_diff = 1.0 }));

    // Negative control: degraded row (min_row_cos ~ 0.87, max_rel_l2 ~ 0.50) fails tightened 0.95 / 0.28 defaults.
    var row_deg = [_]f32{ 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
    const row_ref = row_deg;
    row_deg[0] = 0.875;
    row_deg[1] = 0.5;
    const mrow = try compareF32Rows(&row_deg, &row_ref, 2, 4);
    try std.testing.expect(mrow.min_row_cos > 0.80 and mrow.min_row_cos < 0.95);
    try std.testing.expect(mrow.max_rel_l2 > 0.28 and mrow.max_rel_l2 < 0.90);
    try std.testing.expectError(error.ParityExceeded, checkBounds(mrow, .{}));
    try std.testing.expectError(error.ParityExceeded, checkBounds(mrow, .{ .min_overall_cos = 0.90, .max_mean_rel_l2 = 0.50, .max_mean_abs_diff = 1.0, .max_rel_l2 = 0.90 }));
    try std.testing.expectError(error.ParityExceeded, checkBounds(mrow, .{ .min_overall_cos = 0.90, .max_mean_rel_l2 = 0.50, .max_mean_abs_diff = 1.0, .min_row_cos = 0.60 }));

    // Negative control: tightened max_mean_rel_l2 (0.08) rejects 10% scale drift independently (passed old 0.15).
    var scaled_bad = ref;
    for (&scaled_bad) |*v| v.* = v.* * 0.90;
    const ms = try compareF32Rows(&scaled_bad, &ref, 2, 4);
    try std.testing.expect(ms.mean_rel_l2 > 0.08 and ms.mean_rel_l2 < 0.15);
    try std.testing.expectError(error.ParityExceeded, checkBounds(ms, .{}));
    try std.testing.expectError(error.ParityExceeded, checkBounds(ms, .{ .max_mean_abs_diff = 1.0 }));

    // Negative control: non-finite Limits (+inf or NaN) fail closed instead of disabling bounds.
    try std.testing.expectError(error.NonFinite, checkBounds(m0, .{ .max_abs_diff = std.math.inf(f32) }));
    try std.testing.expectError(error.NonFinite, checkBounds(m0, .{ .max_mean_abs_diff = std.math.inf(f64) }));
    try std.testing.expectError(error.NonFinite, checkBounds(m0, .{ .min_overall_cos = std.math.nan(f64) }));

    // Negative controls: NaN, Inf, and shape mismatches fail closed.
    var with_nan = ref;
    with_nan[3] = std.math.nan(f32);
    try std.testing.expectError(error.NonFinite, compareF32Rows(&with_nan, &ref, 2, 4));
    try std.testing.expectError(error.NonFinite, checkExactBf16(&with_nan, &ref));

    var with_inf = ref;
    with_inf[5] = std.math.inf(f32);
    try std.testing.expectError(error.NonFinite, compareF32Rows(&ref, &with_inf, 2, 4));
    try std.testing.expectError(error.ShapeMismatch, compareF32Rows(ref[0..4], &ref, 2, 4));
    try std.testing.expectError(error.ShapeMismatch, compareF32Rows(&same, &ref, 2, 3));
}
