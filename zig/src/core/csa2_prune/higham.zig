const std = @import("std");
const Allocator = std.mem.Allocator;
const inf = std.math.inf(f64);
const u: f64 = 0x1p-24;

pub fn up(x: f64) f64 {
    return std.math.nextAfter(f64, x, inf);
}

/// The formula is evaluated in strict FP64; D*u and 1-D*u are exact for D < 2^24.
pub fn gammaD(dimensions: usize) f64 {
    @setFloatMode(.strict);
    if (dimensions >= 1 << 24) return inf;
    const du = @as(f64, @floatFromInt(dimensions)) * u;
    return du / (1 - du);
}

/// Owns geometry only; a finalized page's corresponding keys must stay immutable until deinit.
pub const SubPageSummary = struct {
    storage: []f64,
    center: []const f64,
    max_abs_k: []const f64,
    radius_up: f64,
    rows: usize,
    finalized: bool,
    finite: bool,

    pub fn init(a: Allocator, keys: []const f32, dimensions: usize, finalized: bool) !SubPageSummary {
        @setFloatMode(.strict);
        if (dimensions == 0 or keys.len == 0 or keys.len % dimensions != 0) return error.InvalidShape;
        const size = std.math.mul(usize, dimensions, 2) catch return error.InvalidShape;
        const storage = try a.alloc(f64, size);
        const center = storage[0..dimensions];
        const max_abs = storage[dimensions..];
        var result: SubPageSummary = .{
            .storage = storage,
            .center = center,
            .max_abs_k = max_abs,
            .radius_up = inf,
            .rows = keys.len / dimensions,
            .finalized = finalized,
            .finite = false,
        };
        @memset(storage, 0);
        for (keys) |key| if (!std.math.isFinite(key)) return result;
        result.finite = true;
        for (center, max_abs, 0..) |*c, *m, d| {
            var lo: f64 = keys[d];
            var hi = lo;
            var row: usize = 0;
            while (row < result.rows) : (row += 1) {
                const key: f64 = keys[row * dimensions + d];
                lo = @min(lo, key);
                hi = @max(hi, key);
            }
            c.* = up((lo + hi) * 0.5);
            m.* = @max(@abs(lo), @abs(hi));
        }
        var radius: f64 = 0;
        for (0..result.rows) |row| {
            var squared: f64 = 0;
            for (center, 0..) |c, d| {
                const delta = up(@abs(@as(f64, keys[row * dimensions + d]) - c));
                squared = up(squared + up(delta * delta));
            }
            radius = @max(radius, up(@sqrt(squared)));
        }
        result.radius_up = radius;
        return result;
    }

    pub fn deinit(self: *SubPageSummary, a: Allocator) void {
        a.free(self.storage);
        self.* = undefined;
    }
};

/// Bounds the strict FP32 dot, including gradual underflow; unsafe overflow regimes return +inf.
pub fn upperScoreBound(query: []const f32, page: SubPageSummary) f32 {
    @setFloatMode(.strict);
    if (!page.finalized or !page.finite or query.len != page.center.len) return std.math.inf(f32);
    const gamma = up(gammaD(query.len));
    if (!std.math.isFinite(gamma)) return std.math.inf(f32);
    var center_dot: f64 = 0;
    var norm_squared: f64 = 0;
    var abs_sum: f64 = 0;
    for (query, page.center, page.max_abs_k) |value, c, max_abs| {
        if (!std.math.isFinite(value)) return std.math.inf(f32);
        const q: f64 = value;
        center_dot = up(center_dot + up(q * c));
        norm_squared = up(norm_squared + up(q * q));
        abs_sum = up(abs_sum + up(@abs(q) * max_abs));
    }
    const d: f64 = @floatFromInt(query.len);
    // Each of at most 2D roundings contributes at most one min-subnormal, amplified by 1/(1-Du).
    const underflow = up(up(2 * d * 0x1p-149) / (1 - d * u));
    const error_up = up(up(gamma * abs_sum) + underflow);
    // This also bounds every partial absolute sum, preventing intermediate FP32 overflow.
    if (up(abs_sum + error_up) >= std.math.floatMax(f32)) return std.math.inf(f32);
    const spread = up(up(@sqrt(norm_squared)) * page.radius_up);
    const bound = up(up(center_dot + spread) + error_up);
    if (!std.math.isFinite(bound)) return std.math.inf(f32);
    const rounded: f32 = @floatCast(bound);
    return std.math.nextAfter(f32, rounded, std.math.inf(f32));
}

pub fn canPrune(query: []const f32, page: SubPageSummary, kth_score: f32) bool {
    if (!page.finalized or !page.finite or !std.math.isFinite(kth_score)) return false;
    return upperScoreBound(query, page) < kth_score;
}
