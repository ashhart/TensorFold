//! Certified per-row INT8 proxy quantization and upward-rounded Cauchy-Schwarz L2 error bounds.
const std = @import("std");

/// IEEE-754 binary32 unit roundoff (2^-24).
pub const u32_roundoff: f64 = 0x1.0p-24;

/// IEEE-754 binary64 unit roundoff (2^-53).
pub const u64_roundoff: f64 = 0x1.0p-53;

/// Maximum supported hidden dimension so 1 - dim * u32_roundoff stays strictly positive.
pub const max_dim: usize = 1 << 22;

pub const BuildError = error{
    EmptyVocab,
    EmptyDimension,
    DimensionTooLarge,
    ShapeMismatch,
    NonFiniteWeight,
    OutOfMemory,
};

/// Precomputed per-row symmetric INT8 weights paired with mathematically sound L2 residual and rounding radii.
pub const RowBounds = struct {
    vocab: usize,
    dim: usize,
    /// Row-major symmetric INT8 quantized proxy weights of length vocab * dim.
    q_weights: []i8,
    /// Per-row positive symmetric quantization scale (0 when row is zero or subnormal-only).
    scales: []f32,
    /// Upward-rounded exact L2 residual norm ||W_exact[v] - W_approx[v]||_2 in f64.
    err_norm: []f64,
    /// Upward-rounded exact L2 weight norm ||W_exact[v]||_2 in f64.
    weight_norm: []f64,
    /// Upward-rounded combined Cauchy-Schwarz + IEEE-754 dot-product rounding radius in f64.
    total_radius: []f64,
    /// Upward-rounded total_radius in f32 (guaranteed >= total_radius) for compact device storage.
    total_radius_f32: []f32,

    pub fn deinit(b: *RowBounds, allocator: std.mem.Allocator) void {
        allocator.free(b.q_weights);
        allocator.free(b.scales);
        allocator.free(b.err_norm);
        allocator.free(b.weight_norm);
        allocator.free(b.total_radius);
        allocator.free(b.total_radius_f32);
        b.* = undefined;
    }

    pub fn qRow(b: *const RowBounds, row: usize) []const i8 {
        return b.q_weights[row * b.dim ..][0..b.dim];
    }
};

/// Step one IEEE-754 f64 ULP toward +inf (identity on +inf/NaN).
pub inline fn nextUpF64(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    return std.math.nextAfter(f64, x, std.math.inf(f64));
}

/// Step one IEEE-754 f64 ULP toward -inf (identity on -inf/NaN).
pub inline fn nextDownF64(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    return std.math.nextAfter(f64, x, -std.math.inf(f64));
}

/// Directed-upward f64 addition guaranteed >= the exact real sum of finite operands.
pub inline fn addUpF64(a: f64, b: f64) f64 {
    if (!std.math.isFinite(a) or !std.math.isFinite(b)) return std.math.inf(f64);
    const s = a + b;
    if (!std.math.isFinite(s)) return std.math.inf(f64);
    if (a == 0.0 or b == 0.0) return s;
    return nextUpF64(s);
}

/// Directed-upward f64 multiplication guaranteed >= the exact real product of finite operands.
pub inline fn mulUpF64(a: f64, b: f64) f64 {
    if (!std.math.isFinite(a) or !std.math.isFinite(b)) return std.math.inf(f64);
    if (a == 0.0 or b == 0.0) return 0.0;
    const p = a * b;
    if (!std.math.isFinite(p)) return std.math.inf(f64);
    return nextUpF64(p);
}

/// Directed-upward f64 division for non-negative numerator and positive denominator.
pub inline fn divUpF64(num: f64, den: f64) f64 {
    if (!std.math.isFinite(num) or !std.math.isFinite(den) or den <= 0.0) return std.math.inf(f64);
    if (num == 0.0) return 0.0;
    const q = num / den;
    if (!std.math.isFinite(q)) return std.math.inf(f64);
    return nextUpF64(q);
}

/// Round a non-negative f64 strictly upward into f32 so @as(f64, result) >= x.
pub fn roundUpF32(x: f64) f32 {
    if (!std.math.isFinite(x)) return std.math.inf(f32);
    if (x <= 0.0) return 0.0;
    const f: f32 = @floatCast(x);
    if (!std.math.isFinite(f)) return std.math.inf(f32);
    return if (@as(f64, f) < x) std.math.nextAfter(f32, f, std.math.inf(f32)) else f;
}

/// Upward-rounded Higham gamma_n = (n * u) / (1 - n * u) for binary32 inner products.
pub fn gamma32(dim: usize) f64 {
    std.debug.assert(dim <= max_dim);
    const nu = mulUpF64(@floatFromInt(dim), u32_roundoff);
    const den = nextDownF64(1.0 - nu);
    return divUpF64(nu, den);
}

/// Upward-rounded Higham gamma_n = (n * u) / (1 - n * u) for binary64 inner products.
pub fn gamma64(n: usize) f64 {
    std.debug.assert(n <= max_dim + 16);
    const nu = mulUpF64(@floatFromInt(n), u64_roundoff);
    const den = nextDownF64(1.0 - nu);
    return divUpF64(nu, den);
}

/// Conservative additive subnormal underflow slack for a dim-element binary32 inner product.
pub fn subnormalSlack(dim: usize) f64 {
    return mulUpF64(@floatFromInt(dim), @as(f64, std.math.floatMin(f32)));
}

/// Overflow- and underflow-safe upward-rounded L2 norm of a finite f32 vector (returns +inf if non-finite).
pub fn l2NormUpF64(vals: []const f32) f64 {
    var max_abs: f64 = 0.0;
    for (vals) |v| {
        if (!std.math.isFinite(v)) return std.math.inf(f64);
        max_abs = @max(max_abs, @as(f64, @abs(v)));
    }
    if (max_abs == 0.0) return 0.0;
    var sum_sq: f64 = 0.0;
    for (vals) |v| {
        const a: f64 = @abs(v);
        if (a == 0.0) continue;
        const scaled = divUpF64(a, max_abs);
        sum_sq = addUpF64(sum_sq, mulUpF64(scaled, scaled));
    }
    const root = nextUpF64(@sqrt(sum_sq));
    return mulUpF64(max_abs, root);
}

/// Upward-rounded L2 norm of an arbitrary sequence of non-negative f64 magnitudes given their maximum.
fn normUpFromScaled(sum_sq: f64, max_abs: f64) f64 {
    if (max_abs == 0.0) return 0.0;
    const root = nextUpF64(@sqrt(sum_sq));
    return mulUpF64(max_abs, root);
}

/// Stage-1 compact INT8 proxy dot product evaluated in f64 for minimal Stage-1 rounding noise.
pub fn dotApproxF64(q_row: []const i8, scale: f32, x: []const f32) f64 {
    if (scale == 0.0) return 0.0;
    var acc: f64 = 0.0;
    for (q_row, x) |q, xv| {
        acc += @as(f64, @floatFromInt(q)) * @as(f64, xv);
    }
    return @as(f64, scale) * acc;
}

/// Canonical exact binary32 dot product used as Stage-2 ground truth.
pub fn exactDotF32(row: []const f32, x: []const f32) f32 {
    var acc: f32 = 0.0;
    for (row, x) |w, xv| {
        acc += w * xv;
    }
    return acc;
}

/// True when an intermediate f32 product or partial sum could exceed floatMax(f32).
pub fn mayOverflowF32(
    weight_norm_up: f64,
    x_norm_up: f64,
    one_plus_g32: f64,
    subnormal_slack: f64,
) bool {
    if (!std.math.isFinite(weight_norm_up) or !std.math.isFinite(x_norm_up) or
        !std.math.isFinite(one_plus_g32) or !std.math.isFinite(subnormal_slack))
    {
        return true;
    }
    const peak = addUpF64(mulUpF64(mulUpF64(weight_norm_up, x_norm_up), one_plus_g32), subnormal_slack);
    return !(peak <= @as(f64, std.math.floatMax(f32)));
}

/// Certified upper bound ub >= exactDotF32(W_exact[v], x), returning +inf if f32 may overflow.
pub fn upperBoundF64(
    s_approx: f64,
    total_radius: f64,
    weight_norm_up: f64,
    x_norm_up: f64,
    one_plus_g32: f64,
    subnormal_slack: f64,
) f64 {
    if (!std.math.isFinite(s_approx) or !std.math.isFinite(total_radius) or !std.math.isFinite(x_norm_up)) {
        return std.math.inf(f64);
    }
    if (mayOverflowF32(weight_norm_up, x_norm_up, one_plus_g32, subnormal_slack)) {
        return std.math.inf(f64);
    }
    const margin = addUpF64(mulUpF64(total_radius, x_norm_up), subnormal_slack);
    return addUpF64(s_approx, margin);
}

/// Build symmetric per-row INT8 proxies and certified upward-rounded L2 bounds for a [vocab, dim] weight matrix.
pub fn buildRowBounds(
    allocator: std.mem.Allocator,
    exact_weights: []const f32,
    vocab: usize,
    dim: usize,
) BuildError!RowBounds {
    if (vocab == 0) return error.EmptyVocab;
    if (dim == 0) return error.EmptyDimension;
    if (dim > max_dim) return error.DimensionTooLarge;
    const total = std.math.mul(usize, vocab, dim) catch return error.ShapeMismatch;
    if (exact_weights.len != total) return error.ShapeMismatch;

    const q_weights = try allocator.alloc(i8, total);
    errdefer allocator.free(q_weights);
    const scales = try allocator.alloc(f32, vocab);
    errdefer allocator.free(scales);
    const err_norm = try allocator.alloc(f64, vocab);
    errdefer allocator.free(err_norm);
    const weight_norm = try allocator.alloc(f64, vocab);
    errdefer allocator.free(weight_norm);
    const total_radius = try allocator.alloc(f64, vocab);
    errdefer allocator.free(total_radius);
    const total_radius_f32 = try allocator.alloc(f32, vocab);
    errdefer allocator.free(total_radius_f32);

    const g32 = gamma32(dim);
    const g64 = gamma64(dim + 4);

    for (0..vocab) |v| {
        const w_row = exact_weights[v * dim ..][0..dim];
        const q_row = q_weights[v * dim ..][0..dim];

        var amax: f64 = 0.0;
        for (w_row) |w| {
            if (!std.math.isFinite(w)) return error.NonFiniteWeight;
            amax = @max(amax, @as(f64, @abs(w)));
        }

        const scale: f32 = if (amax > 0.0) @floatCast(amax / 127.0) else 0.0;
        const use_scale = scale > 0.0 and std.math.isFinite(scale);
        scales[v] = if (use_scale) scale else 0.0;
        const scale64: f64 = @as(f64, scales[v]);

        var max_r: f64 = 0.0;
        var max_wq: f64 = 0.0;
        if (use_scale) {
            const inv_scale: f64 = 1.0 / scale64;
            for (w_row, q_row) |w, *q| {
                const w64: f64 = @as(f64, w);
                const scaled = @round(w64 * inv_scale);
                const clamped = std.math.clamp(scaled, -127.0, 127.0);
                const qi: i8 = @intFromFloat(clamped);
                q.* = qi;
                const w_hat: f64 = scale64 * @as(f64, @floatFromInt(qi));
                max_wq = @max(max_wq, @abs(w_hat));
                if (w64 != w_hat) {
                    max_r = @max(max_r, nextUpF64(@abs(w64 - w_hat)));
                }
            }
        } else {
            @memset(q_row, 0);
            max_r = amax;
        }

        var sum_r_sq: f64 = 0.0;
        var sum_w_sq: f64 = 0.0;
        var sum_wq_sq: f64 = 0.0;
        for (w_row, q_row) |w, q| {
            const w64: f64 = @as(f64, w);
            const wa = @abs(w64);
            if (wa > 0.0 and amax > 0.0) {
                const sw = divUpF64(wa, amax);
                sum_w_sq = addUpF64(sum_w_sq, mulUpF64(sw, sw));
            }
            const w_hat: f64 = scale64 * @as(f64, @floatFromInt(q));
            const wqa = @abs(w_hat);
            if (wqa > 0.0 and max_wq > 0.0) {
                const swq = divUpF64(wqa, max_wq);
                sum_wq_sq = addUpF64(sum_wq_sq, mulUpF64(swq, swq));
            }
            if (w64 != w_hat and max_r > 0.0) {
                const ra = nextUpF64(@abs(w64 - w_hat));
                const sr = divUpF64(ra, max_r);
                sum_r_sq = addUpF64(sum_r_sq, mulUpF64(sr, sr));
            }
        }

        const e_up = normUpFromScaled(sum_r_sq, max_r);
        const w_up = normUpFromScaled(sum_w_sq, amax);
        const wq_up = normUpFromScaled(sum_wq_sq, max_wq);
        const slack_r = addUpF64(mulUpF64(g32, w_up), mulUpF64(g64, wq_up));
        const r_up = addUpF64(e_up, slack_r);

        err_norm[v] = e_up;
        weight_norm[v] = w_up;
        total_radius[v] = r_up;
        total_radius_f32[v] = roundUpF32(r_up);
    }

    return .{
        .vocab = vocab,
        .dim = dim,
        .q_weights = q_weights,
        .scales = scales,
        .err_norm = err_norm,
        .weight_norm = weight_norm,
        .total_radius = total_radius,
        .total_radius_f32 = total_radius_f32,
    };
}
