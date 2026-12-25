//! Exact KV-page skipping on the host: page_skip_attention.metal's rule beside the dense split it must equal.
const std = @import("std");
const bf = @import("bf16_round");

const inf = std.math.inf(f32);
const lanes = 32;
const max_dim = 256;

/// Keys a page: the dense split's chunk, so a page left unread is one partial the merge goes without.
pub const page_keys = 256;

pub const Order = enum { pairs, halves, forward, backward };

/// What Metal leaves to the device: the order simd_sum adds its lanes in, and exp's error in ulps, either way.
pub const Machine = struct {
    order: Order = .pairs,
    exp_ulps: u32 = 0,
    seed: u32 = 0,

    fn sum(m: Machine, lane: [lanes]f32) f32 {
        var x = lane;
        var n: usize = lanes;
        switch (m.order) {
            .pairs => while (n > 1) {
                n /= 2;
                for (0..n) |i| x[i] = x[2 * i] + x[2 * i + 1];
            },
            .halves => while (n > 1) {
                n /= 2;
                for (0..n) |i| x[i] += x[i + n];
            },
            .forward => for (1..lanes) |i| {
                x[0] += x[i];
            },
            .backward => for (1..lanes) |i| {
                x[lanes - 1] += x[lanes - 1 - i];
            },
        }
        return if (m.order == .backward) x[lanes - 1] else x[0];
    }

    fn exp(m: Machine, x: f32) f32 {
        const y: f32 = @floatCast(@exp(@as(f64, x)));
        if (m.exp_ulps == 0 or !(y >= 0x1p-100) or y == inf) return y;
        const step = ((@as(u32, @bitCast(x)) *% 2654435761 +% m.seed) >> 7) % (2 * m.exp_ulps + 1);
        return @bitCast(@as(u32, @bitCast(y)) + step - m.exp_ulps);
    }

    /// A dot product as every kernel here sums it: 32 lanes of fused steps, then the lanes added.
    pub fn dot(m: Machine, x: []const u16, y: []const u16) f32 {
        var lane: [lanes]f32 = @splat(0);
        for (x, y, 0..) |a, b, i| lane[i % lanes] = @mulAdd(f32, bf.value(a), bf.value(b), lane[i % lanes]);
        return m.sum(lane);
    }
};

/// One row and KV head of a call: `group` query heads over shared keys, apart from every other row and KV head.
pub const Pair = struct {
    dim: usize,
    group: usize = 1,
    scale: f32,
    /// bf16 words: queries [group][dim], then keys and values [keys][dim].
    q: []const u16,
    k: []const u16,
    v: []const u16,
    /// A byte a key, 0 where the row does not see it.
    mask: []const u8,

    pub fn pages(p: Pair) usize {
        return (p.mask.len + page_keys - 1) / page_keys;
    }

    /// fp32 words of a page's partials: each query head's outputs, largest score and total weight.
    pub fn width(p: Pair) usize {
        return p.group * (p.dim + 2);
    }

    fn vector(p: Pair, words: []const u16, i: usize) []const u16 {
        return words[i * p.dim ..][0..p.dim];
    }

    fn partial(p: Pair, part: []const f32, page: usize, g: usize) []const f32 {
        return part[page * p.width() + g * (p.dim + 2) ..][0 .. p.dim + 2];
    }
};

/// The kernel's TF_OUT.
pub const Out = enum {
    bf16,
    f32,

    pub fn store(o: Out, x: f32) f32 {
        return if (o == .bf16) bf.round32(x) else x;
    }
};

pub fn same(x: f32, y: f32) bool {
    return @as(u32, @bitCast(x)) == @as(u32, @bitCast(y));
}

/// tf_shared_lane_attention_split on one page: an online softmax a query head, in key order.
pub fn split(m: Machine, p: Pair, page: usize, part: []f32) void {
    const last = @min(p.mask.len, (page + 1) * page_keys);
    for (0..p.group) |g| {
        const out = part[page * p.width() + g * (p.dim + 2) ..][0 .. p.dim + 2];
        @memset(out, 0);
        var maximum: f32 = -inf;
        var total: f32 = 0;
        for (page * page_keys..last) |key| {
            if (p.mask[key] == 0) continue;
            const score = m.dot(p.vector(p.q, g), p.vector(p.k, key)) * p.scale;
            const next = @max(maximum, score);
            const old: f32 = if (maximum == -inf) 0 else m.exp(maximum - next);
            const weight = m.exp(score - next);
            total = @mulAdd(f32, total, old, weight);
            for (out[0..p.dim], p.vector(p.v, key)) |*o, v| o.* = @mulAdd(f32, o.*, old, weight * bf.value(v));
            maximum = next;
        }
        out[p.dim] = maximum;
        out[p.dim + 1] = total;
    }
}

/// tf_shared_lane_attention_merge for one query head: partials rescaled to the largest score, added in page order.
pub fn merge(m: Machine, p: Pair, part: []const f32, g: usize, out: []f32) void {
    var maximum: f32 = -inf;
    for (0..p.pages()) |page| maximum = @max(maximum, p.partial(part, page, g)[p.dim]);
    @memset(out, 0);
    var total: f32 = 0;
    for (0..p.pages()) |page| {
        const s = p.partial(part, page, g);
        if (s[p.dim] == -inf) continue;
        const w = m.exp(s[p.dim] - maximum);
        total = @mulAdd(f32, s[p.dim + 1], w, total);
        for (out, s[0..p.dim]) |*o, v| o.* = @mulAdd(f32, v, w, o.*);
    }
    for (out) |*o| o.* = if (total == 0) 0 else o.* / total;
}

/// The dense path: every page read, [group][dim] outputs stored as `to`.
pub fn dense(a: std.mem.Allocator, m: Machine, p: Pair, to: Out, out: []f32) !void {
    const part = try a.alloc(f32, p.pages() * p.width());
    defer a.free(part);
    for (0..p.pages()) |page| split(m, p, page, part);
    for (0..p.group) |g| merge(m, p, part, g, out[g * p.dim ..][0..p.dim]);
    for (out) |*o| o.* = to.store(o.*);
}

/// tf_page_envelope: a sealed page's upper bounds for one KV head, 16 bytes beside a bf16 centroid row.
pub const Envelope = extern struct { radius: f32, key_norm: f32, value_max: f32, rows: u32 };

/// The pages sealed so far, from the first: a record and a centroid row each.
pub const Sealed = struct { envelopes: []const Envelope, centroids: []const u16 };

/// A norm's upper bound from its computed root: 41 roundings of 2^-23 under the root move it by under 2^-18.
fn up(root: f32) f32 {
    return @mulAdd(f32, root, 1 + 0x1p-18, 0x1p-50);
}

/// tf_page_skip_seal: a full page's bf16 mean key into `centroid`, then its bounds measured against that row.
pub fn seal(m: Machine, p: Pair, page: usize, centroid: []u16) Envelope {
    const from = page * page_keys;
    var key_bits: u16 = 0;
    var value_bits: u16 = 0;
    for (centroid, 0..) |*c, d| {
        var mean: f32 = 0;
        for (from..from + page_keys) |key| {
            const k = p.k[key * p.dim + d];
            mean = @mulAdd(f32, bf.value(k), 0x1p-8, mean);
            key_bits = @max(key_bits, k & 0x7fff);
            value_bits = @max(value_bits, p.v[key * p.dim + d] & 0x7fff);
        }
        c.* = bf.bits(mean);
    }
    var far: f32 = 0;
    var longest: f32 = 0;
    for (from..from + page_keys) |key| {
        var away: [lanes]f32 = @splat(0);
        var size: [lanes]f32 = @splat(0);
        for (p.vector(p.k, key), centroid, 0..) |k, c, d| {
            const gap = bf.value(k) - bf.value(c);
            away[d % lanes] = @mulAdd(f32, gap, gap, away[d % lanes]);
            size[d % lanes] = @mulAdd(f32, bf.value(k), bf.value(k), size[d % lanes]);
        }
        far = @max(far, m.sum(away));
        longest = @max(longest, m.sum(size));
    }
    const bounded = key_bits < 0x7f80 and value_bits < 0x7f80 and far < 0x1p80 and longest < 0x1p80;
    return .{
        .radius = up(@sqrt(far)),
        .key_norm = up(@sqrt(longest)),
        .value_max = if (value_bits == 0) 0 else @max(bf.value(value_bits), 0x1p-100),
        .rows = if (bounded) page_keys else 0,
    };
}

/// tf_page_skip_bound: no score query head `g` gives a key of the page exceeds it; -inf when the row sees none.
pub fn bound(m: Machine, p: Pair, s: Sealed, page: usize, g: usize) f32 {
    if (std.mem.allEqual(u8, p.mask[page * page_keys ..][0..page_keys], 0)) return -inf;
    const env = s.envelopes[page];
    const q = p.vector(p.q, g);
    const norm = up(@sqrt(m.dot(q, q)));
    if (!(p.scale > 0 and p.scale < 0x1p20) or env.rows != page_keys or !(norm < 0x1p40)) return inf;
    const spread = norm * @mulAdd(f32, env.key_norm, 0x1p-16, env.radius) * (1 + 0x1p-20);
    const score = (m.dot(q, p.vector(s.centroids, page)) + spread) * p.scale;
    return @mulAdd(f32, @abs(score), 0x1p-20, score) + 0x1p-40;
}

/// What becomes of a page: unread, read in the first or second pass, or without a visible key.
pub const Mark = enum { left, first, near, blind };

/// What the certified merge works from: the read pages' partials and the unread pages' bounds and envelopes.
pub const Read = struct { part: []const f32, bounds: []const f32, marks: []const Mark, envelopes: []const Envelope };

/// A planted weakening of the certificate, for the tests to show that they would notice it.
pub const Fault = enum { none, quarter_ulp_alone, light_mass, weight_left_out, low_not_widened, high_not_widened };

/// tf_page_skip_merge for one query head: false when an output's bits are not certain; `out` is not yet stored.
pub fn certify(comptime fault: Fault, m: Machine, p: Pair, r: Read, g: usize, to: Out, out: []f32) bool {
    var maximum: f32 = -inf;
    var beyond: f32 = -inf;
    var unread: usize = 0;
    for (r.marks, 0..) |mark, page| switch (mark) {
        .left => {
            beyond = @max(beyond, r.bounds[page * p.group + g]);
            unread += 1;
        },
        .first, .near => maximum = @max(maximum, p.partial(r.part, page, g)[p.dim]),
        .blind => {},
    };
    var low_all: [max_dim]f32 = @splat(0);
    var high_all: [max_dim]f32 = @splat(0);
    const low = low_all[0..p.dim];
    const high = high_all[0..p.dim];
    var total_low: f32 = 0;
    var total_high: f32 = 0;
    for (r.marks, 0..) |mark, page| switch (mark) {
        .left => {
            // 256 keys at the bound's weight, 2^-12 above exp's error and 2^-10 above the page's own roundings
            const w = @mulAdd(f32, m.exp(r.bounds[page * p.group + g] - maximum), 1 + 0x1p-12, 0x1p-120);
            const page_weight: f32 = if (fault == .light_mass) 200 else 256.25;
            const mass = w * page_weight;
            const most = r.envelopes[page].value_max;
            const down: f32 = if (fault == .low_not_widened) 0 else -most;
            const over: f32 = if (fault == .high_not_widened) 0 else most;
            if (fault != .weight_left_out) total_high = @mulAdd(f32, mass, 1, total_high);
            for (low, high) |*l, *h| {
                l.* = @mulAdd(f32, mass, down, l.*);
                h.* = @mulAdd(f32, mass, over, h.*);
            }
        },
        .first, .near => {
            const s = p.partial(r.part, page, g);
            if (s[p.dim] == -inf) continue;
            const w = m.exp(s[p.dim] - maximum);
            total_low = @mulAdd(f32, s[p.dim + 1], w, total_low);
            total_high = @mulAdd(f32, s[p.dim + 1], w, total_high);
            for (low, high, s[0..p.dim]) |*l, *h, v| {
                l.* = @mulAdd(f32, v, w, l.*);
                h.* = @mulAdd(f32, v, w, h.*);
            }
        },
        .blind => {},
    };
    // the weights are the dense ones only while no unread page can hold a larger score
    var sure = beyond <= maximum;
    const settled = same(total_low, total_high);
    for (out, low, high) |*o, l, h| {
        var least = l / (if (l > 0) total_high else total_low);
        var most = h / (if (h > 0) total_low else total_high);
        if (!settled or !same(l, h)) {
            least = @mulAdd(f32, @abs(least), -0x1p-21, least);
            most = @mulAdd(f32, @abs(most), 0x1p-21, most);
        }
        // what is unread moves the output by under a quarter of its bf16 step, and across no rounding boundary
        const size = @min(@abs(least), @abs(most));
        const power: f32 = @bitCast(@as(u32, @bitCast(size)) & 0x7f80_0000);
        const finite = std.math.isFinite(least) and std.math.isFinite(most);
        sure = sure and finite and size >= 0x1p-100 and most - least < power * 0x1p-9;
        if (fault != .quarter_ulp_alone) sure = sure and to.store(least) == to.store(most);
        const whole: f32 = if (total_low == 0) 0 else l / total_low;
        o.* = if (unread == 0) whole else least;
    }
    return unread == 0 or sure;
}

/// Pages left unread, read (the refused heads' last pass included) or blind, and query heads refused.
pub const Tally = struct { unread: usize = 0, read: usize = 0, blind: usize = 0, refused: usize = 0 };

/// The skip's passes in order; a refused query head ends on the dense merge over every page.
pub fn attend(comptime fault: Fault, a: std.mem.Allocator, m: Machine, p: Pair, s: Sealed, reach: f32, to: Out, out: []f32) !Tally {
    const part = try a.alloc(f32, p.pages() * p.width());
    defer a.free(part);
    const bounds = try a.alloc(f32, p.pages() * p.group);
    defer a.free(bounds);
    const marks = try a.alloc(Mark, p.pages());
    defer a.free(marks);
    @memset(part, std.math.nan(f32)); // a partial used before its page is read shows as a NaN
    choose(m, p, s, reach, part, bounds, marks);
    var tally: Tally = .{};
    const r: Read = .{ .part = part, .bounds = bounds, .marks = marks, .envelopes = s.envelopes };
    const refused = try a.alloc(bool, p.group);
    defer a.free(refused);
    for (refused, 0..) |*no, g| {
        no.* = !certify(fault, m, p, r, g, to, out[g * p.dim ..][0..p.dim]);
        tally.refused += @intFromBool(no.*);
    }
    for (marks, 0..) |mark, page| {
        const again = tally.refused > 0 and (mark == .left or mark == .blind);
        if (again) split(m, p, page, part);
        if (mark == .blind) tally.blind += 1 else if (mark == .left and !again) tally.unread += 1 else tally.read += 1;
    }
    for (refused, 0..) |no, g| if (no) merge(m, p, part, g, out[g * p.dim ..][0..p.dim]);
    for (out) |*o| o.* = to.store(o.*);
    return tally;
}

/// The bounds, then both reading passes: what cannot be bounded and each best bound, then all within `reach`.
fn choose(m: Machine, p: Pair, s: Sealed, reach: f32, part: []f32, bounds: []f32, marks: []Mark) void {
    var opening = marks.len;
    for (marks, 0..) |*mark, page| {
        const at = bounds[page * p.group ..][0..p.group];
        for (at, 0..) |*b, g| b.* = if (page < s.envelopes.len) bound(m, p, s, page, g) else inf;
        mark.* = if (at[0] == -inf) .blind else .left;
        if (mark.* == .left) opening = @min(opening, page);
    }
    for (0..p.group) |g| {
        var best: f32 = -inf;
        for (marks, 0..) |mark, page| {
            const b = bounds[page * p.group + g];
            if (mark != .blind and b < inf) best = @max(best, b);
        }
        for (marks, 0..) |*mark, page| {
            const b = bounds[page * p.group + g];
            if (mark.* != .blind and (page == opening or !(b < inf) or b == best)) mark.* = .first;
        }
    }
    for (marks, 0..) |mark, page| if (mark == .first) split(m, p, page, part);
    for (0..p.group) |g| {
        var found: f32 = -inf;
        for (marks, 0..) |mark, page| {
            if (mark == .first) found = @max(found, p.partial(part, page, g)[p.dim]);
        }
        for (marks, 0..) |*mark, page| {
            if (mark.* == .left and !(bounds[page * p.group + g] < found - reach)) mark.* = .near;
        }
    }
    for (marks, 0..) |mark, page| if (mark == .near) split(m, p, page, part);
}

test {
    _ = @import("page_skip_test.zig");
}
