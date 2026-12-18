const std = @import("std");
const verifier = @import("verifier.zig");

pub fn Row(comptime F: type) type {
    return struct {
        coarse: []const i16,
        scale: F,
        residual_l1: F,
        residual_l2: F,
    };
}

fn up(comptime F: type, x: F) F {
    return std.math.nextAfter(F, x, std.math.inf(F));
}

/// Envelopes bound real residual norms relative to decoded F(coarse[i])*scale, rounded once to F.
pub fn upperBound(comptime F: type, h: []const F, row: Row(F)) F {
    @setFloatMode(.strict);
    comptime std.debug.assert(F == f32 or F == f64);
    const inf = std.math.inf(F);
    if (row.coarse.len != h.len or !std.math.isFinite(row.scale) or
        !std.math.isFinite(row.residual_l1) or !std.math.isFinite(row.residual_l2) or
        row.residual_l1 < 0 or row.residual_l2 < 0) return inf;
    var coarse_upper: F = 0;
    var absolute: F = 0;
    var max_h: F = 0;
    var squares: F = 0;
    for (h, row.coarse) |value, msb| {
        if (!std.math.isFinite(value)) return inf;
        const weight = @as(F, @floatFromInt(msb)) * row.scale;
        const product = weight * value;
        if (!std.math.isFinite(weight) or !std.math.isFinite(product)) return inf;
        coarse_upper = up(F, coarse_upper + up(F, product));
        absolute = up(F, absolute + up(F, @abs(product)));
        max_h = @max(max_h, @abs(value));
        squares = up(F, squares + up(F, value * value));
    }
    const l1 = up(F, max_h * row.residual_l1);
    const l2 = up(F, up(F, @sqrt(squares)) * row.residual_l2);
    const envelope = @min(l1, l2);
    if (!std.math.isFinite(envelope) or !std.math.isFinite(coarse_upper)) return inf;
    const m = up(F, @as(F, @floatFromInt(h.len)) * 2);
    const mu = up(F, m * (std.math.floatEps(F) / 2));
    if (!(mu < 1)) return inf;
    const denominator = std.math.nextAfter(F, 1 - mu, -inf);
    const gamma = up(F, mu / denominator);
    const roundoff = up(F, gamma * up(F, absolute + envelope));
    const tiny = std.math.floatTrueMin(F);
    const underflow = up(F, up(F, m * tiny) / denominator);
    const result = up(F, up(F, coarse_upper + envelope) + up(F, roundoff + underflow));
    return if (std.math.isFinite(result)) result else inf;
}

pub const Scoring = struct {
    temperature: f64 = 0,
    seed: u64 = 0,
    position: u64 = 0,
};

pub fn Candidate(comptime F: type) type {
    return struct {
        token: usize,
        logit: F,
        score: verifier.Score,
    };
}

pub fn Selection(comptime F: type) type {
    return struct {
        candidates: []Candidate(F),
        evaluated: usize,
        pruned: usize,

        pub fn deinit(self: @This(), allocator: std.mem.Allocator) void {
            allocator.free(self.candidates);
        }
    };
}

fn precedes(comptime F: type, a: Candidate(F), b: Candidate(F), temperature: f64) bool {
    const order = verifier.compare(a.score, b.score, temperature);
    return order == .gt or (order == .eq and a.token < b.token);
}

fn belowFloor(bound: f64, floor: verifier.Score, scoring: Scoring, token: usize) bool {
    if (!std.math.isFinite(bound) or !std.math.isFinite(floor.logit)) return false;
    const candidate = verifier.score(bound, scoring.temperature, scoring.seed, scoring.position, token);
    return verifier.compare(candidate, floor, scoring.temperature) == .lt;
}

/// Fine must return the serial F multiply-then-add dot of weights satisfying each row's residual envelopes.
pub fn select(
    comptime F: type,
    allocator: std.mem.Allocator,
    h: []const F,
    rows: []const Row(F),
    k: usize,
    scoring: Scoring,
    context: *anyopaque,
    fine: *const fn (*anyopaque, usize) F,
) !Selection(F) {
    try verifier.validate(.{ .temperature = scoring.temperature });
    if (k == 0 or k > rows.len) return error.InvalidTopK;
    for (rows) |row| if (row.coarse.len != h.len) return error.InvalidShape;
    const candidates = try allocator.alloc(Candidate(F), k);
    errdefer allocator.free(candidates);
    var used: usize = 0;
    var evaluated: usize = 0;
    var pruned: usize = 0;
    for (rows, 0..) |row, token| {
        const upper = upperBound(F, h, row);
        if (used == k and belowFloor(upper, candidates[k - 1].score, scoring, token)) {
            pruned += 1;
            continue;
        }
        const logit = fine(context, token);
        evaluated += 1;
        if (!std.math.isFinite(logit)) return error.NonFiniteLogit;
        const candidate = Candidate(F){
            .token = token,
            .logit = logit,
            .score = verifier.score(logit, scoring.temperature, scoring.seed, scoring.position, token),
        };
        var at: usize = 0;
        while (at < used and !precedes(F, candidate, candidates[at], scoring.temperature)) : (at += 1) {}
        if (at < k) {
            var end = @min(used, k - 1);
            while (end > at) : (end -= 1) candidates[end] = candidates[end - 1];
            candidates[at] = candidate;
            used = @min(k, used + 1);
        }
    }
    return .{ .candidates = candidates, .evaluated = evaluated, .pruned = pruned };
}
