const std = @import("std");
const philox = @import("philox.zig");

pub const Config = struct {
    temperature: f64 = 1,
    top_k: usize = 0,
    top_p: f64 = 1,
};

pub fn validate(config: Config) !void {
    if (!std.math.isFinite(config.temperature) or config.temperature < 0 or
        !std.math.isFinite(config.top_p) or config.top_p < 0 or config.top_p > 1)
        return error.InvalidConfig;
}

pub const Score = struct { logit: f64, noise: f64 };

pub fn score(logit: f64, temperature: f64, seed: u64, position: u64, token: usize) Score {
    return .{ .logit = logit, .noise = if (temperature == 0) 0 else philox.gumbel(seed, position, @intCast(token)) };
}

fn lattice(x: f64) i4352 {
    const raw: u64 = @bitCast(x);
    const exponent: u11 = @truncate(raw >> 52);
    const fraction = raw & 0x000fffffffffffff;
    const significand = if (exponent == 0) fraction else fraction | 0x0010000000000000;
    const value = @as(i4352, significand) << @intCast(if (exponent == 0) 0 else exponent - 1);
    return if (raw >> 63 == 0) value else -value;
}

/// Directed binary128 intervals decide ordinary pairs; ambiguous pairs compare the exact dyadic integers.
pub fn compare(a: Score, b: Score, temperature: f64) std.math.Order {
    @setFloatMode(.strict);
    if (temperature == 0 or a.noise == b.noise) return std.math.order(a.logit, b.logit);
    if (a.logit == b.logit) return std.math.order(a.noise, b.noise);
    const inf = std.math.inf(f128);
    const delta = @as(f128, a.logit) - @as(f128, b.logit);
    const noise_delta = @as(f128, b.noise) - @as(f128, a.noise);
    const lower = std.math.nextAfter(f128, @as(f128, temperature) * std.math.nextAfter(f128, noise_delta, -inf), -inf);
    const upper = std.math.nextAfter(f128, @as(f128, temperature) * std.math.nextAfter(f128, noise_delta, inf), inf);
    if (std.math.nextAfter(f128, delta, -inf) > upper) return .gt;
    if (std.math.nextAfter(f128, delta, inf) < lower) return .lt;
    const exact_delta = (lattice(a.logit) - lattice(b.logit)) << 1074;
    const exact_threshold = lattice(temperature) * (lattice(b.noise) - lattice(a.noise));
    return std.math.order(exact_delta, exact_threshold);
}

const RankContext = struct {
    logits: []const f64,

    fn less(self: RankContext, a: usize, b: usize) bool {
        return self.logits[a] > self.logits[b] or (self.logits[a] == self.logits[b] and a < b);
    }
};

/// IDs are slice indices; top-k precedes nucleus filtering and the nucleus always includes its boundary token.
pub fn draw(allocator: std.mem.Allocator, logits: []const f64, config: Config, seed: u64, position: u64) !usize {
    @setFloatMode(.strict);
    try validate(config);
    if (logits.len == 0) return error.EmptyVocabulary;
    for (logits) |z| if (!std.math.isFinite(z)) return error.NonFiniteLogit;
    var greedy: usize = 0;
    for (logits, 0..) |z, id| if (z > logits[greedy]) {
        greedy = id;
    };
    if (config.temperature == 0) return greedy;
    const ids = try allocator.alloc(usize, logits.len);
    defer allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    std.mem.sort(usize, ids, RankContext{ .logits = logits }, RankContext.less);
    var count = if (config.top_k == 0) ids.len else @min(ids.len, config.top_k);
    if (config.top_p < 1) {
        var total: f64 = 0;
        for (ids[0..count]) |id| total += mass(logits[id], logits[ids[0]], config.temperature);
        const threshold = config.top_p * total;
        var cumulative: f64 = 0;
        for (ids[0..count], 0..) |id, i| {
            cumulative += mass(logits[id], logits[ids[0]], config.temperature);
            if (cumulative >= threshold) {
                count = i + 1;
                break;
            }
        }
    }
    var best = ids[0];
    var floor = score(logits[best], config.temperature, seed, position, best);
    for (ids[1..count]) |id| {
        const candidate = score(logits[id], config.temperature, seed, position, id);
        const order = compare(candidate, floor, config.temperature);
        if (order == .gt or (order == .eq and id < best)) {
            best = id;
            floor = candidate;
        }
    }
    return best;
}

fn mass(z: f64, maximum: f64, temperature: f64) f64 {
    @setFloatMode(.strict);
    const delta = (@as(f128, z) - @as(f128, maximum)) / @as(f128, temperature);
    return philox.expNegative(@floatCast(delta));
}

pub const Verification = struct {
    accepted: usize,
    tokens: []usize,

    pub fn deinit(self: Verification, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
    }
};

/// Row i is target(prefix ++ draft[0..i]); callers commit only returned tokens and discard later draft state.
pub fn verifyDraftSequence(
    allocator: std.mem.Allocator,
    draft: []const usize,
    target_rows: []const []const f64,
    config: Config,
    seed: u64,
    start_position: u64,
) !Verification {
    try validate(config);
    if (draft.len == std.math.maxInt(usize) or target_rows.len != draft.len + 1) return error.InvalidRows;
    if (draft.len > std.math.maxInt(u64) - start_position) return error.PositionOverflow;
    var tokens: std.ArrayList(usize) = .empty;
    errdefer tokens.deinit(allocator);
    for (target_rows, 0..) |row, i| {
        const token = try draw(allocator, row, config, seed, start_position + @as(u64, @intCast(i)));
        try tokens.append(allocator, token);
        if (i == draft.len or token != draft[i]) {
            return .{ .accepted = i, .tokens = try tokens.toOwnedSlice(allocator) };
        }
    }
    unreachable;
}
