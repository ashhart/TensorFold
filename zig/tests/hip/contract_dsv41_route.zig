//! DeepSeek-V4.1's MoE route under the kernel contract on HIP: Metal's shapes, rows, rule and controls (route.hip).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const dsv41 = hip.launches.dsv41;
const Route = dsv41.Route;

const base = "dsv41 route ";

/// Each width's kernel, then its controls: tie high, bias in the weight (shapes), NaN wins (nonfinite), write (repeat).
pub const registrations = [_]struct { v: Route, fault: c_int, name: []const u8 }{
    .{ .v = .backbone, .fault = 0, .name = base ++ "backbone tf_dsv41_route_select_backbone" },
    .{ .v = .drafter, .fault = 0, .name = base ++ "drafter tf_dsv41_route_select_drafter" },
    .{ .v = .backbone, .fault = 1, .name = base ++ "backbone control: a higher id wins a tie" },
    .{ .v = .drafter, .fault = 1, .name = base ++ "drafter control: a higher id wins a tie" },
    .{ .v = .backbone, .fault = 2, .name = base ++ "backbone control: a NaN key wins" },
    .{ .v = .drafter, .fault = 2, .name = base ++ "drafter control: a NaN key wins" },
    .{ .v = .backbone, .fault = 3, .name = base ++ "backbone control: the bias in the weight" },
    .{ .v = .drafter, .fault = 3, .name = base ++ "drafter control: the bias in the weight" },
    .{ .v = .backbone, .fault = 4, .name = base ++ "backbone control: a write past k" },
    .{ .v = .drafter, .fault = 4, .name = base ++ "drafter control: a write past k" },
};

const scale: f32 = 1.5; // the reference's routed_scaling_factor
/// The planted tie's logit: softplus's linear tail, so its score is an exact square root of an exact square.
const tie_logit: f32 = 40.5;
const eps: f32 = 1e-20;
/// The stress picks' scores: roots of exact squares (the logit is the square, above softplus's linear tail).
const stress_scores = [_]f64{ 32768, 9, 8, 7, 6, 5 };

fn depth(sh: c.Shape) usize {
    return sh.k + 8;
}

pub fn spec(v: Route, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = .f32,
        .nan = .{ .stated = "a NaN logit or bias is never picked; a +inf logit is picked at a NaN weight and its row's other weights 0" },
        .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{} },
        .served = if (v == .backbone) &.{
            .{ .rows = 4, .n = 384, .k = 6 },
            .{ .rows = 1, .n = 384, .k = 6 },
            .{ .rows = 8, .n = 384, .k = 6 },
            .{ .rows = 8192, .n = 384, .k = 6 },
        } else &.{
            .{ .rows = 4, .n = 128, .k = 3 },
            .{ .rows = 1, .n = 128, .k = 3 },
            .{ .rows = 8, .n = 128, .k = 3 },
            .{ .rows = 8192, .n = 128, .k = 3 },
        },
        .sums = .{ .exact = true, .why = "the stress picks' scores are roots of exact squares, so their sum is exact in any fp32 order" },
    };
}

fn softplus64(z: f64) f64 {
    if (std.math.isNan(z)) return z;
    const e = @exp(@min(z, 20.0));
    if (z > 20.0) return z;
    if (z < -10.0) return e - 0.5 * e * e;
    return @log(1.0 + e);
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    v: Route,
    fault: c_int,
    name: []const u8,
    e: usize,
    k: usize,
    shape: c.Shape = undefined,
    logits: []f32 = &.{},
    bias: []f32 = &.{},
    bias_vl: []f32 = &.{},
    image: []u8 = &.{},
    previous: []u8 = &.{},
    picked: []u8 = &.{},
    runs: usize = 0,
    x: u64 = 0,
    bias_d: u64 = 0,
    bias_vl_d: u64 = 0,
    image_d: u64 = 0,
    picks: u64 = 0,
    weights: u64 = 0,
    msg: [240]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, v: Route, fault: c_int, name: []const u8) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .v = v, .fault = fault, .name = name, .e = v.experts(), .k = v.picks() };
    }

    pub fn deinit(t: *Case) void {
        t.free();
        t.rig.deinit();
    }

    fn free(t: *Case) void {
        const a = t.rig.a;
        a.free(t.logits);
        a.free(t.bias);
        a.free(t.bias_vl);
        a.free(t.image);
        a.free(t.previous);
        a.free(t.picked);
        t.logits = &.{};
        t.bias = &.{};
        t.bias_vl = &.{};
        t.image = &.{};
        t.previous = &.{};
        t.picked = &.{};
    }

    pub fn kernel(t: *Case) g.Kernel {
        const control: ?g.Gate = switch (t.fault) {
            1, 3 => .shapes,
            2 => .nonfinite,
            4 => .repeat,
            else => null,
        };
        return .{ .spec = spec(t.v, t.name), .ctx = t, .vt = &vt, .control = control };
    }

    const vt = g.hooks(Case);

    /// The two experts whose (logit, bias) the random fill makes exactly equal on every fourth row: a planted tie.
    fn tiePair(t: *const Case) [2]usize {
        return .{ 11, if (t.e == 384) 322 else 100 };
    }

    /// Metal's rows: random logits and biases, image rows taking bias_vl, a planted tie; stress or non-finite plants.
    pub fn prepare(t: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n != t.e or shape.k != t.k or !dsv41.routeFits(t.v, shape.rows, shape.k)) return false;
        t.free();
        t.rig.reset();
        t.shape = shape;
        t.runs = 0;
        const a = t.rig.a;
        const rows = shape.rows;
        t.logits = try a.alloc(f32, rows * t.e);
        t.bias = try a.alloc(f32, t.e);
        t.bias_vl = try a.alloc(f32, t.e);
        t.image = try a.alloc(u8, rows);
        t.previous = try a.alloc(u8, t.count() * 4);
        t.picked = try a.alloc(u8, t.count() * 4);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (t.bias) |*v| v.* = rng.float(f32) - 0.5;
        for (t.bias_vl) |*v| v.* = rng.float(f32) - 0.5;
        const tie = t.tiePair();
        for (tie) |i| {
            t.bias[i] = 0.25;
            t.bias_vl[i] = 0.25;
        }
        for (t.logits) |*v| v.* = rng.float(f32) * 12 - 6;
        for (0..rows) |r| {
            t.image[r] = @intCast(r % 2);
            if (r % 4 == 1) for (tie) |i| {
                t.logits[r * t.e + i] = tie_logit; // above every random logit, so the two are its first two picks
            };
        }
        switch (fill) {
            .stress => {
                // The k picks' logits are exact squares; everything else sits far below, and the bias is zero.
                @memset(t.logits, -80.0);
                @memset(t.bias, 0);
                @memset(t.bias_vl, 0);
                for (0..rows) |r| for (0..t.k) |j| {
                    const s = stress_scores[j];
                    t.logits[r * t.e + j] = @floatCast(s * s);
                };
            },
            .nonfinite => {
                const nan = std.math.nan(f32);
                const inf = std.math.inf(f32);
                const plus: usize = if (t.e == 384) 100 else 60;
                const minus: usize = if (t.e == 384) 200 else 120;
                const at = [_][2]usize{ .{ 0, 7 }, .{ 1, plus }, .{ 2, minus }, .{ 3, 3 }, .{ 3, 4 } };
                const put = [_]f32{ nan, inf, -inf, inf, -inf };
                for (at, put) |p, v| if (p[0] < rows) {
                    t.logits[p[0] * t.e + p[1]] = v;
                };
                t.bias[13] = nan;
                t.bias_vl[17] = nan;
            },
            .random => {},
        }
        t.x = try t.rig.input(std.mem.sliceAsBytes(t.logits));
        t.bias_d = try t.rig.input(std.mem.sliceAsBytes(t.bias));
        t.bias_vl_d = try t.rig.input(std.mem.sliceAsBytes(t.bias_vl));
        t.image_d = try t.rig.input(t.image);
        t.picks = try t.rig.scratch(t.count() * 4);
        t.weights = try t.rig.output(t.count() * 4);
        return true;
    }

    pub fn run(t: *Case) !void {
        const sh = t.shape;
        try dsv41.route(t.l, t.v, t.x, t.bias_d, t.bias_vl_d, t.image_d, t.picks, t.weights, sh.rows, t.k, scale, eps, t.fault, t.rig.s.handle);
        try t.rig.s.synchronize();
        @memcpy(t.picked, try t.rig.bytes(t.picks, t.count() * 4));
        if (t.runs > 0 and !std.mem.eql(u8, t.previous, t.picked)) return error.RoutePicksNotRepeatable;
        @memcpy(t.previous, t.picked);
        t.runs += 1;
    }

    pub fn count(t: *Case) usize {
        return t.shape.rows * t.k;
    }

    fn pickAt(t: *const Case, i: usize) i32 {
        return std.mem.readInt(i32, t.picked[i * 4 ..][0..4], .little);
    }

    fn rowScores(t: *Case, r: usize, s: *[384]f64, key: *[384]f64) void {
        const bias = if (t.image[r] != 0) t.bias_vl else t.bias;
        for (0..t.e) |i| {
            s[i] = @sqrt(softplus64(t.logits[r * t.e + i]));
            key[i] = s[i] + bias[i];
        }
    }

    /// The k picks in fp64 (NaN keys never win, ties to the lower id), and their unbiased scores' sum in pick order.
    fn select(t: *Case, key: *const [384]f64, s: *const [384]f64, chosen: *[6]usize, total: *f64) void {
        var used: [384]bool = @splat(false);
        total.* = 0;
        for (0..t.k) |kk| {
            var best: usize = t.e; // none
            for (0..t.e) |i| {
                if (used[i] or key[i] != key[i]) continue;
                if (best == t.e or key[i] > key[best] or (key[i] == key[best] and i < best)) best = i;
            }
            chosen[kk] = best;
            if (best != t.e) {
                used[best] = true;
                total.* += s[best];
            }
        }
    }

    pub fn reference(t: *Case, want: []f64, mag: []f64) !void {
        var s: [384]f64 = undefined;
        var key: [384]f64 = undefined;
        var chosen: [6]usize = undefined;
        for (0..t.shape.rows) |r| {
            t.rowScores(r, &s, &key);
            var total: f64 = 0;
            t.select(&key, &s, &chosen, &total);
            for (0..t.k) |kk| {
                const i = chosen[kk];
                const w = if (i == t.e) 0 else (s[i] / (total + 1e-20)) * scale;
                want[r * t.k + kk] = w;
                mag[r * t.k + kk] = @abs(w);
            }
        }
    }

    /// Gate 4: the picks as fp64 gives them, the sum in the accumulator and order, then the kernel's fp32 weight chain.
    pub fn simulate(t: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        var s: [384]f64 = undefined;
        var key: [384]f64 = undefined;
        var chosen: [6]usize = undefined;
        var terms: [6]f64 = undefined;
        for (0..t.shape.rows) |r| {
            t.rowScores(r, &s, &key);
            var total: f64 = 0;
            t.select(&key, &s, &chosen, &total);
            var nt: usize = 0;
            for (chosen[0..t.k]) |i| if (i != t.e) {
                terms[nt] = s[i];
                nt += 1;
            };
            const sum = contract.rows.sumIn(acc, order, terms[0..nt]);
            for (0..t.k) |kk| {
                const i = chosen[kk];
                out[r * t.k + kk] = if (i == t.e) 0 else blk: {
                    const num: f32 = @floatCast(s[i]);
                    const den: f32 = @floatCast(sum + 1e-20);
                    break :blk @as(f64, num / den * scale);
                };
            }
        }
    }

    pub fn check(t: *Case, at: g.Gate) !?[]const u8 {
        const n = t.count();
        const weights = try t.rig.bytes(t.weights, n * 4);
        var s: [384]f64 = undefined;
        var key: [384]f64 = undefined;
        if (at == .nonfinite) {
            for (0..t.shape.rows) |r| {
                t.rowScores(r, &s, &key);
                for (0..t.k) |kk| {
                    const pick = t.pickAt(r * t.k + kk);
                    if (pick < 0 or pick >= t.e) continue;
                    if (key[@intCast(pick)] != key[@intCast(pick)])
                        return try std.fmt.bufPrint(&t.msg, "row {d} pick {d} took expert {d} at a NaN key: a NaN is never picked", .{ r, kk, pick });
                }
            }
            const buf = try t.rig.a.alloc(f64, 2 * n);
            defer t.rig.a.free(buf);
            const want = buf[0..n];
            const mag = buf[n..];
            try t.reference(want, mag);
            var nf: usize = 0;
            var differ: usize = 0;
            var first: usize = n;
            for (want, 0..) |w, i| {
                if (c.classOf(w) != .finite) nf += 1;
                if (c.classOf(c.read(.f32, weights, i)) != c.classOf(w)) {
                    differ += 1;
                    if (first == n) first = i;
                }
            }
            if (nf == 0 or nf == n) return try std.fmt.bufPrint(&t.msg, "the plants make {d} of {d} reference weights non-finite: no proof", .{ nf, n });
            if (differ > 0) return try std.fmt.bufPrint(&t.msg, "weight {d} is {t} where float64 gives {t}", .{ first, c.classOf(c.read(.f32, weights, first)), c.classOf(want[first]) });
            return null;
        }
        var chosen: [6]usize = undefined;
        for (0..t.shape.rows) |r| {
            t.rowScores(r, &s, &key);
            var used: [384]bool = @splat(false);
            for (0..t.k) |kk| {
                const pick = t.pickAt(r * t.k + kk);
                if (pick < 0) return try std.fmt.bufPrint(&t.msg, "row {d} pick {d} took nothing, but every expert is a candidate", .{ r, kk });
                const p: usize = @intCast(pick);
                if (p >= t.e) return try std.fmt.bufPrint(&t.msg, "row {d} pick {d} is expert {d} of {d}", .{ r, kk, p, t.e });
                if (used[p]) return try std.fmt.bufPrint(&t.msg, "row {d} pick {d} repeats expert {d}", .{ r, kk, p });
                used[p] = true;
                // The best remaining key in fp64: the pick must reach it within the fp32 arithmetic's slack.
                var bestk: f64 = -std.math.inf(f64);
                var bestid: usize = t.e;
                for (0..t.e) |j| {
                    if (used[j] or key[j] != key[j]) continue;
                    if (key[j] > bestk or (key[j] == bestk and j < bestid)) {
                        bestk = key[j];
                        bestid = j;
                    }
                }
                const slack = 1e-5 + 1e-6 * @abs(bestk);
                if (bestid != t.e and key[p] < bestk - slack) return try std.fmt.bufPrint(&t.msg, "row {d} pick {d} took expert {d} at key {d:.6} while expert {d} remains at {d:.6}", .{ r, kk, p, key[p], bestid, bestk });
                for (0..p) |j| {
                    if (used[j] or key[j] != key[p]) continue;
                    return try std.fmt.bufPrint(&t.msg, "row {d} pick {d} took expert {d} while expert {d} ties it at key {d:.6}", .{ r, kk, p, j, key[p] });
                }
            }
            // The weights against the fp64 formula over the kernel's own picks.
            var total: f64 = 0;
            for (0..t.k) |kk| {
                const pick = t.pickAt(r * t.k + kk);
                chosen[kk] = if (pick < 0) t.e else @intCast(pick);
                if (chosen[kk] != t.e) total += s[chosen[kk]];
            }
            for (0..t.k) |kk| {
                const i = r * t.k + kk;
                const bias = if (chosen[kk] == t.e) 0 else if (t.image[r] != 0) t.bias_vl[chosen[kk]] else t.bias[chosen[kk]];
                const want = if (chosen[kk] == t.e) 0 else (s[chosen[kk]] / (total + 1e-20)) * scale;
                const got = c.read(.f32, weights, i);
                if (c.classOf(got) != c.classOf(want)) return try std.fmt.bufPrint(&t.msg, "row {d} pick {d}: weight class {t} where the fp64 formula gives {t}", .{ r, kk, c.classOf(got), c.classOf(want) });
                if (@abs(got - want) > c.bound(spec(t.v, t.name), t.shape, want, @abs(want)))
                    return try std.fmt.bufPrint(&t.msg, "row {d} pick {d}: weight {e:.6} where the fp64 formula from its own picks gives {e:.6} (its bias {e:.6} is in the key only)", .{ r, kk, got, want, bias });
            }
        }
        return null;
    }
};
