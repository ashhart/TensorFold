//! A shared round's DSpark depths chosen together: the m best marginal gains, scanned against cost by total rows.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Costs = @import("costs.zig").Costs;

extern "c" fn pow(x: f64, y: f64) f64;

pub const eps = 1e-12;
pub const fair = 0.5; // TF_DSV41_DEPTH_FAIR (mode 2's alpha)
pub const host_ms = 3.0; // TF_DSV41_DEPTH_HOST_MS (mode 2)
pub const tpr0 = 2.0; // a slot's tokens a round before its first commit

/// CPython's sum() of floats (3.12+): Neumaier's compensated sum, the compensation added at the end.
pub const PySum = struct {
    sum: f64 = 0.0,
    c: f64 = 0.0,

    pub fn add(p: *PySum, x: f64) void {
        const t = p.sum + x;
        p.c += if (@abs(p.sum) >= @abs(x)) (p.sum - t) + x else (x - t) + p.sum;
        p.sum = t;
    }

    pub fn total(p: PySum) f64 {
        return if (p.c != 0.0 and std.math.isFinite(p.c)) p.sum + p.c else p.sum;
    }
};

/// Each slot's weight (mode 2): (mean tpr / tpr_s) ^ alpha, scaled so sum w_s tpr_s = sum tpr_s. Writes `out`.
pub fn weights(tpr: []const ?f64, alpha: f64, out: []f64) void {
    if (tpr.len == 0 or alpha <= 0.0) {
        @memset(out, 1.0);
        return;
    }
    var total: PySum = .{};
    for (tpr) |x| total.add(@max(x orelse tpr0, eps));
    const mean = total.total() / @as(f64, @floatFromInt(tpr.len));
    var dot: PySum = .{};
    for (tpr, out) |x, *w| {
        const t = @max(x orelse tpr0, eps);
        w.* = pow(mean / t, alpha);
        dot.add(w.* * t);
    }
    const z = total.total() / dot.total();
    for (out) |*w| w.* *= z;
}

/// Marginal expected tokens of drafts least+1 .. top: q_1 ... q_{j+1} for j = least .. top - 1, into `out`.
pub fn gains(qs: []const f64, least: usize, top: usize, out: *std.ArrayList(f64), gpa: Allocator) !void {
    var run: f64 = 1.0;
    for (0..top) |j| {
        run *= qs[j];
        if (j >= least) try out.append(gpa, run);
    }
}

pub const Slot = struct { qs: []const f64, least: usize, top: usize, weight: f64 = 1.0 };

const Cand = struct { neg: f64, slot: u32, pos: u32 };

fn before(_: void, a: Cand, b: Cand) bool {
    if (a.neg != b.neg) return a.neg < b.neg;
    if (a.slot != b.slot) return a.slot < b.slot;
    return a.pos < b.pos;
}

/// Each slot's k into `ks` and the objective sum w E - rate C(R) without constants. `shared`: the round's other rows.
pub fn allocate(gpa: Allocator, slots: []const Slot, shared: u64, costs: Costs, rate: f64, max_rows: u64, ks: []usize) !f64 {
    var base: u64 = shared;
    for (slots, ks) |s, *k| {
        k.* = @min(s.least, s.top);
        base += 1 + k.*;
    }
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(gpa);
    var g: std.ArrayList(f64) = .empty;
    defer g.deinit(gpa);
    for (slots, ks, 0..) |s, lo, i| {
        g.clearRetainingCapacity();
        try gains(s.qs, lo, @max(lo, s.top), &g, gpa);
        for (g.items, 0..) |x, j| try cands.append(gpa, .{ .neg = -x * s.weight, .slot = @intCast(i), .pos = @intCast(lo + j) });
    }
    std.mem.sort(Cand, cands.items, {}, before);
    const room = if (max_rows > base) max_rows - base else 0;
    var best_m: usize = 0;
    var best = -rate * costs.rowsMs(@intCast(base));
    var acc: f64 = 0.0;
    for (0..@min(room, cands.items.len)) |i| {
        acc += -cands.items[i].neg;
        const v = acc - rate * costs.rowsMs(@intCast(base + i + 1));
        if (v > best + eps) {
            best_m = i + 1;
            best = v;
        }
    }
    for (cands.items[0..best_m]) |c| ks[c.slot] += 1;
    return best;
}

fn bucketRows(r: u64) u64 {
    for ([_]u64{ 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64 }) |b| {
        if (b >= r) return b;
    }
    return r;
}

/// Work-conserving bucket-aware fractional throughput joint allocator (TF_DSV41_FORESPARK=1).
pub fn allocateForeSpark(gpa: Allocator, slots: []const Slot, shared: u64, costs: Costs, fixed_ms: f64, max_rows: u64, bucket_blend: f64, ks: []usize) !f64 {
    // Callers supply all-DSpark rounds: other windows' expected output is not modeled here.
    std.debug.assert(shared == 0);
    var base: u64 = shared;
    var base_tok: f64 = 0.0;
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(gpa);
    var g: std.ArrayList(f64) = .empty;
    defer g.deinit(gpa);
    for (slots, ks, 0..) |s, *k, i| {
        const lo = @min(s.least, s.top);
        k.* = lo;
        base += 1 + lo;
        var surv: f64 = 1.0;
        base_tok += 1.0;
        for (0..lo) |j| {
            surv *= s.qs[j];
            base_tok += surv;
        }
        g.clearRetainingCapacity();
        try gains(s.qs, lo, @max(lo, s.top), &g, gpa);
        for (g.items, 0..) |x, j| try cands.append(gpa, .{ .neg = -x * s.weight, .slot = @intCast(i), .pos = @intCast(lo + j) });
    }
    std.mem.sort(Cand, cands.items, {}, before);
    const room = if (max_rows > base) max_rows - base else 0;
    const effMs = struct {
        fn of(c: Costs, r: u64, blend: f64) f64 {
            const cont = c.rowsMs(@intCast(r));
            if (blend <= 0.0) return cont;
            const bkt = c.rowsMs(@intCast(bucketRows(r)));
            return (1.0 - blend) * cont + blend * bkt;
        }
    }.of;
    var best_m: usize = 0;
    var best_tps: f64 = base_tok / (effMs(costs, base, bucket_blend) + fixed_ms);
    var acc_tok: f64 = base_tok;
    for (0..@min(room, cands.items.len)) |i| {
        acc_tok += -cands.items[i].neg;
        const r = base + i + 1;
        const tps = acc_tok / (effMs(costs, r, bucket_blend) + fixed_ms);
        if (tps > best_tps + eps) {
            best_m = i + 1;
            best_tps = tps;
        }
    }
    for (cands.items[0..best_m]) |c| ks[c.slot] += 1;
    return best_tps;
}

/// Expand an allocation only when expected tokens / full round ms improves 1%; scans all row counts (nonconvex).
pub fn expand(gpa: Allocator, slots: []const Slot, shared: u64, costs: Costs, fixed_ms: f64, max_rows: u64, priced_rows: ?u64, ks: []usize) !usize {
    var rows: u64 = shared;
    var tokens: f64 = 0;
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(gpa);
    for (slots, ks, 0..) |s, k, i| {
        rows += 1 + k;
        var survival: f64 = 1;
        tokens += 1;
        for (s.qs[0..s.top], 0..) |q, j| {
            survival *= q;
            if (j < k) tokens += survival else try cands.append(gpa, .{ .neg = -survival, .slot = @intCast(i), .pos = @intCast(j) });
        }
    }
    if (rows >= max_rows or cands.items.len == 0) return 0;
    std.mem.sort(Cand, cands.items, {}, before);
    const baseline = tokens / (costs.rowsMs(@intCast(priced_rows orelse rows)) + fixed_ms);
    var best = baseline;
    var count: usize = 0;
    for (cands.items[0..@min(cands.items.len, max_rows - rows)], 0..) |c, i| {
        tokens -= c.neg;
        const ratio = tokens / (costs.rowsMs(@intCast(priced_rows orelse (rows + i + 1))) + fixed_ms);
        if (ratio > best + eps) {
            best = ratio;
            count = i + 1;
        }
    }
    if (best < baseline * 1.01) return 0;
    for (cands.items[0..count]) |c| ks[c.slot] += 1;
    return count;
}

test "expansion maximizes full round throughput under every depth floor and row cap" {
    const gpa = std.testing.allocator;
    // Nonconvex row prices: scanning past an expensive row can still win.
    var verify = [_]f64{ 20, 22, 27, 27, 28, 33, 33, 34, 36, 40, 41, 42 };
    const c: Costs = .{ .verify = &verify, .draft = 4 };
    const qs = [_][5]f64{ .{ 0.95, 0.9, 0.85, 0.8, 0.75 }, .{ 0.9, 0.8, 0.7, 0.6, 0.5 } };
    const slots = [_]Slot{ .{ .qs = &qs[0], .least = 1, .top = 5 }, .{ .qs = &qs[1], .least = 1, .top = 5 } };
    for (1..6) |a| for (1..6) |b| for (4..13) |cap| {
        var ks = [_]usize{ a, b };
        var es: [2][6]f64 = undefined;
        for (qs, &es) |q, *e| {
            e[0] = 1;
            var survival: f64 = 1;
            for (q, e[1..], 0..) |v, *out, j| {
                survival *= v;
                out.* = e[j] + survival;
            }
        }
        const baseline = (es[0][a] + es[1][b]) / (c.rowsMs(@intCast(2 + a + b)) + 8);
        var best = baseline;
        for (a..6) |x| for (b..6) |y| {
            if (2 + x + y > cap) continue;
            best = @max(best, (es[0][x] + es[1][y]) / (c.rowsMs(@intCast(2 + x + y)) + 8));
        };
        const added = try expand(gpa, &slots, 0, c, 8, cap, null, &ks);
        const got = (es[0][ks[0]] + es[1][ks[1]]) / (c.rowsMs(@intCast(2 + ks[0] + ks[1])) + 8);
        try std.testing.expect(ks[0] >= a and ks[1] >= b);
        if (best < baseline * 1.01) {
            try std.testing.expectEqual(@as(usize, 0), added);
            try std.testing.expectEqual(baseline, got);
        } else try std.testing.expectApproxEqAbs(best, got, 1e-12);
    };
}

/// allocate's objective of given depths (the brute-force check).
pub fn objective(gpa: Allocator, slots: []const Slot, ks: []const usize, shared: u64, costs: Costs, rate: f64) !f64 {
    var total: f64 = 0.0;
    var rows: u64 = shared;
    var g: std.ArrayList(f64) = .empty;
    defer g.deinit(gpa);
    for (slots, ks) |s, k| {
        g.clearRetainingCapacity();
        try gains(s.qs, s.least, k, &g, gpa);
        var sum: f64 = 0.0;
        for (g.items) |x| sum += x;
        total += s.weight * sum;
        rows += 1 + k;
    }
    return total - rate * costs.rowsMs(@intCast(rows));
}

test "allocate equals brute force over every allocation" {
    const gpa = std.testing.allocator;
    var verify: [64]f64 = undefined;
    for (&verify, 0..) |*v, r| v.* = 21.0 + 4.0 * @as(f64, @floatFromInt(r)) + (if (r >= 8) @as(f64, 3.0) else 0.0);
    const costs: Costs = .{ .verify = &verify, .draft = 3.5 };
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    for (0..200) |_| {
        var qbuf: [3][5]f64 = undefined;
        var slots: [3]Slot = undefined;
        for (&slots, &qbuf) |*s, *q| {
            for (q) |*x| x.* = rnd.float(f64);
            s.* = .{ .qs = q, .least = rnd.uintLessThan(usize, 2), .top = 1 + rnd.uintLessThan(usize, 5), .weight = 0.5 + rnd.float(f64) };
        }
        const rate = 0.02 + 0.08 * rnd.float(f64);
        var ks: [3]usize = undefined;
        const got = try allocate(gpa, &slots, 1, costs, rate, 64, &ks);
        var best = -std.math.inf(f64);
        var try_k: [3]usize = undefined;
        for (slots[0].least..slots[0].top + 1) |a| for (slots[1].least..slots[1].top + 1) |b| for (slots[2].least..slots[2].top + 1) |c| {
            try_k = .{ a, b, c };
            best = @max(best, try objective(gpa, &slots, &try_k, 1, costs, rate));
        };
        try std.testing.expectApproxEqAbs(best, try objective(gpa, &slots, &ks, 1, costs, rate), 1e-9);
        try std.testing.expectApproxEqAbs(got, best, 1e-9);
    }
}

test "allocateForeSpark drops low-confidence slots and maximizes bucket-aware fractional throughput" {
    const gpa = std.testing.allocator;
    var verify = [_]f64{ 22, 26, 29, 33, 37, 42, 43, 47, 57, 58, 61, 66, 68, 74, 74, 75 };
    const c: Costs = .{ .verify = &verify, .draft = 4.0, .slot = 0.2 };
    const hi = [_]f64{ 0.95, 0.95, 0.95, 0.95, 0.95 };
    const lo = [_]f64{ 0.05, 0.05, 0.05, 0.05, 0.05 };
    const slots = [_]Slot{
        .{ .qs = &hi, .least = 0, .top = 5 },
        .{ .qs = &lo, .least = 0, .top = 5 },
    };
    var ks = [_]usize{ 0, 0 };
    _ = try allocateForeSpark(gpa, &slots, 0, c, 4.2, 16, 0.35, &ks);
    try std.testing.expect(ks[0] >= 4);
    try std.testing.expectEqual(@as(usize, 0), ks[1]);
}

test "all-DSpark allocation equals an exact rational oracle across floors, caps and bucket blends" {
    const gpa = std.testing.allocator;
    const prices = [_]u64{ 16, 18, 20, 22, 24, 26, 28, 30, 31, 32, 34, 48, 50, 52, 54, 56 };
    var verify: [prices.len]f64 = undefined;
    for (prices, &verify) |p, *v| v.* = @floatFromInt(p);
    const costs: Costs = .{ .verify = &verify, .draft = 4 };
    const Fixture = struct { numerators: [3]u64, least: [3]usize };
    const fixtures = [_]Fixture{
        .{ .numerators = .{ 7, 6, 5 }, .least = .{ 0, 0, 0 } },
        .{ .numerators = .{ 5, 7, 6 }, .least = .{ 1, 0, 1 } },
        .{ .numerators = .{ 6, 5, 7 }, .least = .{ 1, 1, 1 } },
    };
    for (fixtures) |f| {
        var qs: [3][3]f64 = undefined;
        var slots: [3]Slot = undefined;
        var tokens: [3][4]u64 = undefined;
        var base: usize = slots.len;
        for (&slots, &qs, &tokens, f.numerators, f.least) |*s, *q, *e, n, least| {
            @memset(q, @as(f64, @floatFromInt(n)) / 8);
            s.* = .{ .qs = q, .least = least, .top = 3 };
            // E(k) in units of 1/512 for q = n/8, evaluated entirely with integers.
            e.* = .{ 512, 512 + n * 64, 512 + n * 64 + n * n * 8, 512 + n * 64 + n * n * 8 + n * n * n };
            base += least;
        }
        for (base..13) |cap| for (0..3) |blend_twice| {
            var want: [3]usize = undefined;
            var best_tokens: u64 = 0;
            var best_ms: u64 = 1;
            var optima: usize = 0;
            for (f.least[0]..4) |a| for (f.least[1]..4) |b| for (f.least[2]..4) |c| {
                const rows = 3 + a + b + c;
                if (rows > cap) continue;
                // Rows <= 8 have their own bucket; 9..12 share 12, independent of bucketRows().
                const bucket = if (rows <= 8) rows else 12;
                const total = tokens[0][a] + tokens[1][b] + tokens[2][c];
                const ms = (2 - blend_twice) * prices[rows - 1] + blend_twice * prices[bucket - 1] + 8;
                if (total * best_ms > best_tokens * ms) {
                    best_tokens = total;
                    best_ms = ms;
                    want = .{ a, b, c };
                    optima = 1;
                } else if (total * best_ms == best_tokens * ms) optima += 1;
            };
            try std.testing.expectEqual(@as(usize, 1), optima);
            const blend = @as(f64, @floatFromInt(blend_twice)) / 2;
            var ks: [3]usize = undefined;
            const got = try allocateForeSpark(gpa, &slots, 0, costs, costs.draft, cap, blend, &ks);
            try std.testing.expectEqualSlices(usize, &want, &ks);
            // Token sums are exact multiples of 1/512, costs of 1/2; only the final division rounds.
            const expected = (@as(f64, @floatFromInt(best_tokens)) / 512) / (@as(f64, @floatFromInt(best_ms)) / 2);
            try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(got)));
            var replay: [3]usize = undefined;
            const again = try allocateForeSpark(gpa, &slots, 0, costs, costs.draft, cap, blend, &replay);
            try std.testing.expectEqualSlices(usize, &want, &replay);
            try std.testing.expectEqual(@as(u64, @bitCast(got)), @as(u64, @bitCast(again)));
        };
    }
}
