//! TFQ sym-int8 QSA block selection: per-block symmetric INT8 keys, a proved logit envelope, certified or exact.
const std = @import("std");

/// The scheme's public name in contract records and reports.
pub const name = "sym-int8";
/// Codes are symmetric: zero point 0, range [-127, 127]; -128 is never produced.
pub const qmax: i32 = 127;

/// Keys are `keys` rows of `dim` floats, split into blocks of `block` consecutive rows (the last may be short).
pub const Layout = struct {
    keys: usize,
    dim: usize,
    block: usize,

    /// Ceiling of keys / block without an overflowing add; callers run check() first, so block is nonzero.
    pub fn blocks(l: Layout) usize {
        return l.keys / l.block + @intFromBool(l.keys % l.block != 0);
    }

    pub fn rowsOf(l: Layout, b: usize) usize {
        return @min(l.block, l.keys - b * l.block);
    }

    fn check(l: Layout) !void {
        if (l.keys == 0 or l.dim == 0 or l.block == 0) return error.EmptyLayout;
        _ = try std.math.mul(usize, l.keys, l.dim);
    }
};

pub fn up(x: f64) f64 {
    return std.math.nextAfter(f64, x, std.math.inf(f64));
}

pub fn down(x: f64) f64 {
    return std.math.nextAfter(f64, x, -std.math.inf(f64));
}

/// A block's fp32 scale: its largest |key| over 127, rounded once to f32 (0 for an all-zero block).
pub fn scaleOf(keys: []const f32) !f32 {
    var absmax: f32 = 0;
    for (keys) |k| {
        if (!std.math.isFinite(k)) return error.NonFiniteKey;
        absmax = @max(absmax, @abs(k));
    }
    return absmax / 127.0;
}

/// clamp(round-half-even(k / scale), -127, 127) with the quotient in f64; a zero scale gives 0.
pub fn code(k: f32, scale: f32) i8 {
    if (scale == 0) return 0;
    // f32 over f32 cannot land within 2^-33 of a half without being one, so f64 ties are the real quotient's ties.
    const x = @as(f64, k) / @as(f64, scale);
    var r = @round(x);
    if (@abs(x - @trunc(x)) == 0.5) r = 2 * @round(x / 2);
    return @intFromFloat(std.math.clamp(r, -@as(f64, qmax), @as(f64, qmax)));
}

/// A proved bound on |k - scale * code(k, scale)| over a block whose largest |key| is `absmax`.
pub fn errorBound(scale: f32, absmax: f32) f64 {
    if (absmax == 0) return 0;
    // A normal scale is absmax/127 within 2^-24, so |k/scale| < 127.5 and rounding is off by at most scale/2.
    if (scale >= std.math.floatMin(f32)) return @as(f64, scale) * 0.5;
    // Subnormal or flushed scales: |k| <= absmax and |scale * code| <= 127 * scale.
    return up(@as(f64, absmax) + 127.0 * @as(f64, scale));
}

pub const Quantized = struct {
    layout: Layout,
    codes: []i8,
    scales: []f32,
    /// Per block: errorBound of its scale and largest |key|.
    bounds: []f64,

    pub fn deinit(q: *Quantized, a: std.mem.Allocator) void {
        a.free(q.codes);
        a.free(q.scales);
        a.free(q.bounds);
        q.* = undefined;
    }
};

pub fn quantize(a: std.mem.Allocator, l: Layout, keys: []const f32) !Quantized {
    try l.check();
    const codes = try a.alloc(i8, l.keys * l.dim);
    errdefer a.free(codes);
    const scales = try a.alloc(f32, l.blocks());
    errdefer a.free(scales);
    const bounds = try a.alloc(f64, l.blocks());
    errdefer a.free(bounds);
    try quantizeInto(l, keys, codes, scales, bounds);
    return .{ .layout = l, .codes = codes, .scales = scales, .bounds = bounds };
}

pub fn quantizeInto(l: Layout, keys: []const f32, codes: []i8, scales: []f32, bounds: []f64) !void {
    try l.check();
    if (keys.len != l.keys * l.dim or codes.len != keys.len or scales.len != l.blocks() or bounds.len != l.blocks()) return error.LayoutMismatch;
    for (0..l.blocks()) |b| {
        const from = b * l.block * l.dim;
        const span = keys[from..][0 .. l.rowsOf(b) * l.dim];
        const s = try scaleOf(span);
        var absmax: f32 = 0;
        for (span, codes[from..][0..span.len]) |k, *c| {
            absmax = @max(absmax, @abs(k));
            c.* = code(k, s);
        }
        scales[b] = s;
        bounds[b] = errorBound(s, absmax);
    }
}

/// Bounds on one key's exact real logit softmax_scale * (q . k), from its codes alone.
pub const Interval = struct { lo: f64, hi: f64 };

/// gamma(n) = n u / (1 - n u), rounded up: the relative bound on an n-term f64 sum of exact products.
fn gamma(n: usize) f64 {
    const nu = @as(f64, @floatFromInt(n)) * std.math.floatEps(f64) / 2;
    return up(nu / down(1 - nu));
}

/// Each key's logit interval: the dequantized dot's f64 rounding, then the scale's error envelope ||q||_1 * bound.
pub fn logitBounds(qz: *const Quantized, query: []const f32, softmax_scale: f32, out: []Interval) !void {
    const l = qz.layout;
    if (query.len != l.dim or out.len != l.keys) return error.LayoutMismatch;
    if (!(softmax_scale > 0) or !std.math.isFinite(softmax_scale)) return error.BadSoftmaxScale;
    var norm1: f64 = 0;
    for (query) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteQuery;
        norm1 = up(norm1 + @abs(@as(f64, x)));
    }
    const g = gamma(l.dim);
    const t: f64 = softmax_scale;
    for (out, 0..) |*iv, j| {
        const b = j / l.block;
        const s: f64 = qz.scales[b];
        const envelope = up(norm1 * qz.bounds[b]);
        var dot: f64 = 0;
        var mag: f64 = 0;
        for (query, qz.codes[j * l.dim ..][0..l.dim]) |x, c| {
            const p = @as(f64, x) * @as(f64, @floatFromInt(c));
            dot += p;
            mag = up(mag + @abs(p));
        }
        const slack = up(g * mag);
        const hi = up(up(s * up(dot + slack)) + envelope);
        const lo = down(down(s * down(dot - slack)) - envelope);
        iv.* = .{ .lo = down(t * lo), .hi = up(t * hi) };
    }
}

/// Each block's largest logit upper bound.
pub fn blockUpper(l: Layout, logits: []const Interval, out: []f64) !void {
    if (logits.len != l.keys or out.len != l.blocks()) return error.LayoutMismatch;
    for (out, 0..) |*u, b| {
        u.* = -std.math.inf(f64);
        for (logits[b * l.block ..][0..l.rowsOf(b)]) |iv| u.* = @max(u.*, iv.hi);
    }
}

/// The reference pick: the `budget` blocks of largest upper bound, ties to the lower block, in `mask`.
pub fn select(upper: []const f64, budget: usize, mask: []bool) void {
    @memset(mask, false);
    for (0..@min(budget, upper.len)) |_| {
        var best: ?usize = null;
        for (upper, mask, 0..) |u, taken, b| {
            if (taken) continue;
            if (best == null or u > upper[best.?]) best = b;
        }
        mask[best.?] = true;
    }
}

pub const Fallback = enum { all_blocks_selected, nothing_selected, bound_above_threshold, bound_not_finite };

/// Sparse: attend the selected blocks; their dropped softmax mass is at most `dropped`. Full: exact attention.
pub const Decision = union(enum) {
    sparse: struct { dropped: f64 },
    full: Fallback,

    pub fn exact(d: Decision) bool {
        return d == .full;
    }
};

pub fn expUp(x: f64) f64 {
    return up(up(@exp(x)));
}

pub fn expDown(x: f64) f64 {
    return @max(0, down(down(@exp(x))));
}

/// Bound the exact softmax mass of unselected keys by N / (N + Z): N bounds it from above, Z the kept mass from below.
pub fn droppedBound(l: Layout, logits: []const Interval, mask: []const bool) !?f64 {
    if (logits.len != l.keys or mask.len != l.blocks()) return error.LayoutMismatch;
    var m = -std.math.inf(f64);
    for (logits, 0..) |iv, j| if (mask[j / l.block]) {
        m = @max(m, iv.lo);
    };
    if (m == -std.math.inf(f64)) return null;
    var kept: f64 = 0;
    var dropped: f64 = 0;
    for (logits, 0..) |iv, j| {
        if (mask[j / l.block]) kept = down(kept + expDown(down(iv.lo - m))) else dropped = up(dropped + expUp(up(iv.hi - m)));
    }
    return up(dropped / down(dropped + kept));
}

/// Certify `mask` (any selection, a kernel's included) against `threshold` on the dropped mass, else fall back.
pub fn certify(l: Layout, logits: []const Interval, mask: []const bool, threshold: f64) !Decision {
    var all = true;
    for (mask) |taken| all = all and taken;
    if (all) return .{ .full = .all_blocks_selected };
    const bound = try droppedBound(l, logits, mask) orelse return .{ .full = .nothing_selected };
    if (!std.math.isFinite(bound)) return .{ .full = .bound_not_finite };
    if (!(bound <= threshold)) return .{ .full = .bound_above_threshold };
    return .{ .sparse = .{ .dropped = bound } };
}

/// The attention output moves by at most 2 * dropped * vmax per channel when |v| <= vmax.
pub fn outputBound(dropped: f64, vmax: f64) f64 {
    return up(up(2 * dropped) * vmax);
}

pub const g16 = @import("sym_int8_qsa_g16.zig");

test {
    _ = @import("sym_int8_qsa_test.zig");
    _ = g16;
}
