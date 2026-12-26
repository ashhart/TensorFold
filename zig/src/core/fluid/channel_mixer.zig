//! One channel mixer for dense and expert layers: the route, expert groups, gated activations and shared expert.
const std = @import("std");
const bf16_round = @import("bf16_round");

pub const max_experts = 4096;
pub const max_groups = 32;

pub const Error = error{ UnsupportedRoute, UnsupportedActivation, BadShape };

/// The NaN every store here writes. A backend may write another, so test its output for a NaN, not for these bits.
pub const canonical_nan: f32 = @bitCast(@as(u32, 0x7fc00000));

/// A backend's transcendental functions; the mixer fixes the operations and roundings around them.
pub const Math = struct {
    exp: *const fn (f32) f32,
    tanh: *const fn (f32) f32,
};

/// The host's functions: the CUDA kernels' exponential, which no linked math library can change, and Zig's tanh.
pub const host: Math = .{ .exp = portableExp, .tanh = hostTanh };

fn hostTanh(x: f32) f32 {
    return std.math.tanh(x);
}

/// e^x op for op as the CUDA kernels' tf_exp: x = j ln2 + f, a degree-7 polynomial in f, then 2^j in two factors.
pub fn portableExp(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    if (x > 104) return std.math.inf(f32);
    if (x < -104) return 0;
    const j = @mulAdd(f32, x, 0x1.715476p+0, 0x1.8p+23) - 0x1.8p+23;
    const high = @mulAdd(f32, j, -0x1.62e4p-1, x);
    const f = @mulAdd(f32, j, -0x1.7f7d1cp-20, high);
    var p: f32 = 0x1.a01a02p-13;
    for ([_]f32{ 0x1.6c16c2p-10, 0x1.111112p-7, 0x1.555556p-5, 0x1.555556p-3, 0.5, 1, 1 }) |c| p = @mulAdd(f32, p, f, c);
    const i: i32 = @intFromFloat(j);
    const a: f32 = if (i > 0) 0x1p127 else 0x1p-123;
    const b: f32 = @bitCast(@as(u32, @intCast(if (i > 0) i << 23 else (i + 250) << 23)));
    return p * a * b;
}

/// Where values round: nowhere, or to bf16 wherever the kernels hold a bf16 value.
pub const Steps = enum {
    fp32,
    bf16,

    /// v as this precision stores it, ties to even; every NaN becomes `canonical_nan`.
    pub fn store(s: Steps, v: f32) f32 {
        if (std.math.isNan(v)) return canonical_nan;
        return if (s == .bf16) bf16_round.round32(v) else v;
    }
};

/// The gated activation between an expert's gate and up products and its down product.
pub const Act = union(enum) {
    /// silu(min(gate, limit)) * clamp(up, -limit, limit); a limit of 0 clamps nothing.
    swiglu: struct { limit: f32 = 0 },
    /// gelu(gate) * up with the tanh GELU, every operation rounded.
    geglu,

    /// Refuses a limit that is negative, not finite, or not itself a stored value.
    pub fn check(a: Act, s: Steps) Error!void {
        const limit = switch (a) {
            .swiglu => |c| c.limit,
            .geglu => return,
        };
        if (!std.math.isFinite(limit) or limit < 0 or s.store(limit) != limit) return error.UnsupportedActivation;
    }

    /// One element from its gate and up sums. A NaN in either is a NaN out, clamped or not.
    pub fn apply(a: Act, s: Steps, m: Math, gate: f32, up: f32) f32 {
        var g = s.store(gate);
        var u = s.store(up);
        switch (a) {
            .swiglu => |c| {
                if (c.limit > 0) {
                    // An ordered compare is false for a NaN and leaves it; min and max would return the bound.
                    if (g > c.limit) g = c.limit;
                    if (u > c.limit) u = c.limit;
                    if (u < -c.limit) u = -c.limit;
                }
                return s.store(s.store(g / (1 + m.exp(-g))) * u);
            },
            .geglu => {
                const cube = s.store(g * g * g);
                const inner = s.store(g + s.store(s.store(0.044715) * cube));
                const t = s.store(m.tanh(s.store(s.store(0.7978845608028654) * inner)));
                return s.store(s.store(s.store(0.5 * g) * s.store(1 + t)) * u);
            },
        }
    }
};

/// How a row's router logits become picks and weights: moe_sigmoid's Route, with the softmax route beside it.
pub const Route = struct {
    experts: usize,
    topk: usize,
    weigh: Weigh = .softmax,
    /// Rank sigmoid(logit) + bias, else logit + bias.
    score: bool = false,
    /// Sigmoid from y = 1 / (1 + e^|x|): y below zero, else 1 - y. Without it, 1 / (1 + e^-x).
    mirror: bool = false,
    scale: f32 = 1,
    /// Only the `keep` groups of experts with the largest sums of two best ranks may be picked.
    groups: usize = 1,
    keep: usize = 1,
    shared: Shared = .none,
    /// The stored weights' rounding.
    steps: Steps = .fp32,

    pub const Weigh = union(enum) {
        /// e^(l - l of the first pick), over the picks' total.
        softmax,
        /// sigmoid(l), over the picks' total plus eps when `normalize` is set.
        sigmoid: struct { normalize: bool = false, eps: f32 = 0 },
    };

    /// The shared expert's slot follows the picks, at weight 1 or gated by a logit that follows the experts'.
    pub const Shared = enum { none, unit, gated };

    pub fn slots(r: Route) usize {
        return r.topk + @intFromBool(r.shared != .none);
    }

    pub fn logitsPerRow(r: Route) usize {
        return r.experts + @intFromBool(r.shared == .gated);
    }

    pub fn check(r: Route) Error!void {
        const bad = error.UnsupportedRoute;
        if (r.experts == 0 or r.experts > max_experts or r.topk == 0) return bad;
        if (r.groups == 0 or r.groups > max_groups or r.experts % r.groups != 0) return bad;
        const each = r.experts / r.groups;
        if (r.keep == 0 or r.keep > r.groups or (r.groups > 1 and each < 2) or r.topk > r.keep * each) return bad;
        const eps: f32 = switch (r.weigh) {
            .softmax => 0,
            .sigmoid => |w| w.eps,
        };
        if (!std.math.isFinite(r.scale) or !std.math.isFinite(eps) or eps < 0) return bad;
    }

    /// Refuses a batch whose logits or bias do not fit the route, or whose pairs do not fit a u32.
    fn fits(r: Route, rows: usize, logits: []const f32, bias: ?[]const f32) Error!void {
        try r.check();
        if (logits.len != rows * r.logitsPerRow() or rows > std.math.maxInt(u32) / r.slots()) return error.BadShape;
        if (bias) |b| if (b.len != r.experts) return error.BadShape;
    }

    fn sigmoid(r: Route, m: Math, x: f32) f32 {
        if (!r.mirror) return 1 / (1 + m.exp(-x));
        const y = 1 / (1 + m.exp(@abs(x)));
        return if (x < 0) y else 1 - y;
    }

    fn rank(r: Route, m: Math, logits: []const f32, bias: ?[]const f32, e: usize) f32 {
        const v = if (r.score) r.sigmoid(m, logits[e]) else logits[e];
        return if (bias) |b| v + b[e] else v;
    }

    /// The groups a row may pick from; equal sums go to the lower group.
    fn kept(r: Route, m: Math, logits: []const f32, bias: ?[]const f32) [max_groups]bool {
        if (r.groups == 1) return @splat(true);
        const each = r.experts / r.groups;
        var ids: [max_groups]u32 = undefined;
        var sums: [max_groups]f32 = undefined;
        for (0..r.groups) |g| {
            var pair: [2]u32 = undefined;
            var best: [2]f32 = undefined;
            for (0..each) |k| insert(&pair, &best, k, @intCast(k), r.rank(m, logits, bias, g * each + k));
            insert(ids[0..r.keep], sums[0..r.keep], g, @intCast(g), best[0] + best[1]);
        }
        var open: [max_groups]bool = @splat(false);
        for (ids[0..r.keep]) |g| open[g] = true;
        return open;
    }

    /// One row's picks, best first, and weights, from its logits alone. A NaN rank makes every pick's weight NaN.
    pub fn row(r: Route, m: Math, logits: []const f32, bias: ?[]const f32, picks: []u32, weights: []f32) void {
        const open = r.kept(m, logits, bias);
        const each = r.experts / r.groups;
        const ids = picks[0..r.topk];
        const ws = weights[0..r.topk];
        var seen: usize = 0;
        var nan = false;
        for (0..r.experts) |e| {
            const v = r.rank(m, logits, bias, e);
            nan = nan or std.math.isNan(v);
            if (!open[e / each]) continue;
            insert(ids, ws, seen, @intCast(e), v);
            seen += 1;
        }
        var total: f32 = 0;
        for (ids, ws) |e, *w| {
            w.* = switch (r.weigh) {
                .softmax => m.exp(logits[e] - logits[ids[0]]),
                .sigmoid => r.sigmoid(m, logits[e]),
            };
            total += w.*;
        }
        for (ws) |*w| {
            const v = switch (r.weigh) {
                .softmax => w.* / total,
                .sigmoid => |s| if (s.normalize) w.* / (total + s.eps) else w.*,
            };
            w.* = if (nan) canonical_nan else r.steps.store(v * r.scale);
        }
        if (r.shared == .none) return;
        picks[r.topk] = @intCast(r.experts);
        weights[r.topk] = if (r.shared == .unit) 1 else r.steps.store(r.sigmoid(m, r.steps.store(logits[r.experts])));
    }
};

/// Ranks strictly better: the larger number, or any number against a NaN. -0 and +0 are equal.
fn above(a: f32, b: f32) bool {
    return a > b or (std.math.isNan(b) and !std.math.isNan(a));
}

/// Offers candidate number `seen` to a best-first list. Ids arrive ascending, so a tie keeps the lower first.
fn insert(ids: []u32, ranks: []f32, seen: usize, id: u32, v: f32) void {
    var at = @min(seen, ids.len);
    while (at > 0 and above(v, ranks[at - 1])) : (at -= 1) {
        if (at == ids.len) continue;
        ids[at] = ids[at - 1];
        ranks[at] = ranks[at - 1];
    }
    if (at == ids.len) return;
    ids[at] = id;
    ranks[at] = v;
}

/// A batch's routed pairs grouped by expert. Pair p is slot p % slots of row p / slots.
pub const Plan = struct {
    groups: []const Group,
    pairs: []const u32,

    /// pairs[start..][0..count] are the ones that picked `expert`.
    pub const Group = struct { expert: u32, start: u32, count: u32 };

    /// A stable counting sort of picks below `ids`: groups ascend by expert, and pairs ascend inside a group.
    pub fn init(arena: std.mem.Allocator, picks: []const u32, ids: usize) !Plan {
        const next = try arena.alloc(u32, ids + 1);
        @memset(next, 0);
        for (picks) |e| next[e + 1] += 1;
        var groups: std.ArrayList(Group) = .empty;
        for (0..ids) |e| {
            const count = next[e + 1];
            next[e + 1] += next[e];
            if (count > 0) try groups.append(arena, .{ .expert = @intCast(e), .start = next[e], .count = count });
        }
        const pairs = try arena.alloc(u32, picks.len);
        for (picks, 0..) |e, p| {
            pairs[next[e]] = @intCast(p);
            next[e] += 1;
        }
        return .{ .groups = groups.items, .pairs = pairs };
    }
};

/// Advice for an expert store: what the next layer's router picks for the rows this layer is given.
pub const Prefetch = struct {
    route: Route,
    logits: []const f32,
    bias: ?[]const f32 = null,
    context: *anyopaque,
    /// Ids most picked first, ties by id, without the shared expert or a NaN row's picks. Valid during the call.
    hint: *const fn (context: *anyopaque, ids: []const u32) void,

    fn send(p: Prefetch, arena: std.mem.Allocator, m: Math, rows: usize) !void {
        const each = p.route.logitsPerRow();
        const picks = try arena.alloc(u32, p.route.slots());
        const weights = try arena.alloc(f32, p.route.slots());
        const counts = try arena.alloc(u32, p.route.experts);
        @memset(counts, 0);
        for (0..rows) |i| {
            p.route.row(m, p.logits[i * each ..][0..each], p.bias, picks, weights);
            if (std.math.isNan(weights[0])) continue;
            for (picks[0..p.route.topk]) |e| counts[e] += 1;
        }
        var ids: std.ArrayList(u32) = .empty;
        for (counts, 0..) |n, e| if (n > 0) try ids.append(arena, @intCast(e));
        std.mem.sort(u32, ids.items, @as([]const u32, counts), morePicked);
        if (ids.items.len > 0) p.hint(p.context, ids.items);
    }

    fn morePicked(counts: []const u32, a: u32, b: u32) bool {
        return if (counts[a] != counts[b]) counts[a] > counts[b] else a < b;
    }
};

/// One layer, dense when it has no route. Rows of x and out are `width` long, gate and up products `hidden`.
pub const ChannelMixer = struct {
    width: usize,
    hidden: usize,
    act: Act = .{ .swiglu = .{} },
    steps: Steps = .bf16,
    math: Math = host,
    route: ?Route = null,

    /// Rows of x, and for a routed layer the router's logits for each and its bias.
    pub const Batch = struct {
        x: []const f32,
        logits: []const f32 = &.{},
        bias: ?[]const f32 = null,
        next: ?Prefetch = null,
    };

    /// The row count, once everything fits and before any expert opens.
    fn check(c: ChannelMixer, in: Batch, out: usize) Error!usize {
        try c.act.check(c.steps);
        if (c.width == 0 or c.hidden == 0 or in.x.len == 0) return error.BadShape;
        if (in.x.len % c.width != 0 or out != in.x.len) return error.BadShape;
        const rows = in.x.len / c.width;
        if (c.route) |r| {
            try r.fits(rows, in.logits, in.bias);
        } else if (in.logits.len != 0 or in.bias != null) return error.BadShape;
        if (in.next) |next| try next.route.fits(rows, next.logits, next.bias);
        return rows;
    }

    /// Each row of out has the same bits alone and in any batch: its route, expert calls and sum see no other row.
    pub fn mix(c: ChannelMixer, gpa: std.mem.Allocator, experts: anytype, in: Batch, out: []f32) !void {
        const rows = try c.check(in, out.len);
        var scratch = std.heap.ArenaAllocator.init(gpa);
        defer scratch.deinit();
        const arena = scratch.allocator();
        if (in.next) |next| try next.send(arena, c.math, rows);
        const both = try arena.alloc(f32, 2 * c.hidden);
        const r = c.route orelse {
            const view = try experts.open(0);
            for (0..rows) |i| c.expertRow(view, in.x[i * c.width ..][0..c.width], both, out[i * c.width ..][0..c.width]);
            // Stored as it comes: a sum from +0 would turn a -0 into +0.
            for (out) |*v| v.* = c.steps.store(v.*);
            return;
        };
        const slots = r.slots();
        const each = r.logitsPerRow();
        const picks = try arena.alloc(u32, rows * slots);
        const weights = try arena.alloc(f32, rows * slots);
        for (0..rows) |i| {
            r.row(c.math, in.logits[i * each ..][0..each], in.bias, picks[i * slots ..][0..slots], weights[i * slots ..][0..slots]);
        }
        const plan = try Plan.init(arena, picks, r.experts + 1);
        const y = try arena.alloc(f32, picks.len * c.width);
        for (plan.groups) |g| {
            const view = try experts.open(g.expert);
            for (plan.pairs[g.start..][0..g.count]) |p| {
                c.expertRow(view, in.x[p / slots * c.width ..][0..c.width], both, y[p * c.width ..][0..c.width]);
            }
        }
        for (out, 0..) |*v, n| {
            const first = n / c.width * slots;
            var sum: f32 = 0;
            // In slot order, the shared expert last, whatever order the groups ran in.
            for (first..first + slots) |p| sum = @mulAdd(f32, weights[p], y[p * c.width + n % c.width], sum);
            v.* = c.steps.store(sum);
        }
    }

    /// One expert on one row; `both` holds its gate sums, then its up sums.
    fn expertRow(c: ChannelMixer, view: anytype, x: []const f32, both: []f32, y: []f32) void {
        const gate = both[0..c.hidden];
        const up = both[c.hidden..];
        view.gateUp(x, gate, up);
        for (gate, up) |*g, u| g.* = c.act.apply(c.steps, c.math, g.*, u);
        view.down(gate, y);
    }
};

/// One fused multiply-add chain from +0, k ascending.
pub fn dot(w: []const f32, x: []const f32) f32 {
    var sum: f32 = 0;
    for (w, x) |a, b| sum = @mulAdd(f32, a, b, sum);
    return sum;
}

/// The operator `mix` takes, over fp32 matrices [experts, outputs, inputs]. No call carries the row count.
pub const Reference = struct {
    width: usize,
    hidden: usize,
    gate: []const f32,
    up: []const f32,
    out: []const f32,

    /// Expert `id` alone; `mix` opens each expert its batch picked once.
    pub fn open(w: Reference, id: u32) Error!Reference {
        const n = w.width * w.hidden;
        const at = id * n;
        if (@min(w.gate.len, w.up.len, w.out.len) < at + n) return error.BadShape;
        return .{ .width = w.width, .hidden = w.hidden, .gate = w.gate[at..][0..n], .up = w.up[at..][0..n], .out = w.out[at..][0..n] };
    }

    pub fn gateUp(w: Reference, x: []const f32, gate: []f32, up: []f32) void {
        for (gate, up, 0..) |*g, *u, i| {
            g.* = dot(w.gate[i * w.width ..][0..w.width], x);
            u.* = dot(w.up[i * w.width ..][0..w.width], x);
        }
    }

    pub fn down(w: Reference, a: []const f32, y: []f32) void {
        for (y, 0..) |*v, i| v.* = dot(w.out[i * w.hidden ..][0..w.hidden], a);
    }
};

test {
    _ = @import("channel_mixer_test.zig");
}
