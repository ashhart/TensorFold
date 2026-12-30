//! DeepSeek-V4.1's MoE route under the contract: the top-k of sqrt(softplus(logit)) + bias, weights scaled by 1.5.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
const sources = @import("kernel_sources");

/// A registration: the variant, its planted fault, `plan`: gate_plan (1024t, 256t or turbo) on given logits (k 0).
pub const Plan = enum { none, g1024, g256, turbo };
pub const Variant = struct { kind: Kind = .backbone, ctl: u8 = 0, plan: Plan = .none };

pub const Kind = enum { backbone, drafter };

fn expertsOf(v: Kind) usize {
    return if (v == .backbone) 384 else 128;
}

fn picksOf(v: Kind) usize {
    return if (v == .backbone) 6 else 3;
}

const scale: f32 = 1.5; // the reference's routed_scaling_factor
/// The planted tie's logit: softplus's linear tail, so its score is an exact square root of an exact square.
const tie_logit: f32 = 40.5;
const eps: f32 = 1e-20;

pub fn experts(v: Kind) usize {
    return expertsOf(v);
}

pub fn picks(v: Kind) usize {
    return picksOf(v);
}

fn depth(sh: c.Shape) usize {
    return sh.k + 8;
}

pub fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = .f32,
        .nan = .{ .stated = "a NaN logit or bias is never picked; a +inf logit is picked at a NaN weight and its row's other weights 0" },
        .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{} },
        .served = if ((v.plan == .g256 or v.plan == .turbo) and v.kind == .drafter) &.{
            .{ .rows = 4, .n = 128, .k = 3 },
            .{ .rows = 1, .n = 128, .k = 3 },
            .{ .rows = 8, .n = 128, .k = 3 },
            .{ .rows = 16, .n = 128, .k = 3 },
            .{ .rows = 64, .n = 128, .k = 3 },
        } else if (v.plan == .g256 or v.plan == .turbo) &.{
            .{ .rows = 4, .n = 384, .k = 6 },
            .{ .rows = 1, .n = 384, .k = 6 },
            .{ .rows = 2, .n = 384, .k = 6 },
            .{ .rows = 6, .n = 384, .k = 6 },
            .{ .rows = 16, .n = 384, .k = 6 },
            .{ .rows = 24, .n = 384, .k = 6 },
            .{ .rows = 64, .n = 384, .k = 6 },
        } else if (v.plan == .g1024 and v.kind == .drafter) &.{
            .{ .rows = 4, .n = 128, .k = 3 },
            .{ .rows = 1, .n = 128, .k = 3 },
            .{ .rows = 8, .n = 128, .k = 3 },
            .{ .rows = 16, .n = 128, .k = 3 },
        } else if (v.plan == .g1024) &.{
            .{ .rows = 4, .n = 384, .k = 6 },
            .{ .rows = 1, .n = 384, .k = 6 },
            .{ .rows = 6, .n = 384, .k = 6 },
            .{ .rows = 16, .n = 384, .k = 6 },
        } else if (v.kind == .backbone) &.{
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

const Args = extern struct { rows: i32, topk: i32, scale: f32, eps: f32 };

/// The stress picks' scores: roots of exact squares (the logit is the square, above softplus's linear tail).
const stress_scores = [_]f64{ 32768, 9, 8, 7, 6, 5 };

pub const Route = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    v: Variant,
    name: []const u8,
    e: usize,
    k: usize,
    shape: c.Shape = undefined,
    logits: []f32 = &.{},
    bias: []f32 = &.{},
    bias_vl: []f32 = &.{},
    image: []u8 = &.{},
    previous: []u8 = &.{},
    runs: usize = 0,
    x: rig_.Ref = undefined,
    bias_r: rig_.Ref = undefined,
    bias_vl_r: rig_.Ref = undefined,
    image_r: rig_.Ref = undefined,
    picks: rig_.Ref = undefined,
    weights: rig_.Ref = undefined,
    plan: [4]rig_.Ref = undefined,
    sync: rig_.Ref = undefined,
    msg: [240]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Route {
        const e = experts(v.kind);
        const k = picks(v.kind);
        const tail = if (v.plan == .turbo) "#define TF_ROUTE_GIVEN_LOGITS 1\n" ++ sources.dsv41.route_turbo else "";
        const src = try std.fmt.allocPrint(a, "#define TF_DSV41_E {d}\n#define TF_DSV41_TOPK {d}\n#define TF_CTL {d}\n{s}\n{s}", .{ e, k, v.ctl, sources.dsv41.route, tail });
        defer a.free(src);
        const fn_name = switch (v.plan) {
            .none => "tf_dsv41_route_select",
            .g1024 => "tf_dsv41_route_gate_plan",
            .g256 => "tf_dsv41_route_gate_plan_256",
            .turbo => "tf_dsv41_route_gate_plan_turbo",
        };
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .pipe = try rig_.pipeline(device, src, fn_name),
            .v = v,
            .name = name,
            .e = e,
            .k = k,
        };
    }

    pub fn deinit(t: *Route) void {
        t.a.free(t.logits);
        t.a.free(t.bias);
        t.a.free(t.bias_vl);
        t.a.free(t.image);
        t.a.free(t.previous);
        t.rig.deinit();
        t.pipe.deinit();
    }

    pub fn kernel(t: *Route) g.Kernel {
        const control: ?g.Gate = switch (t.v.ctl) {
            1, 3 => .shapes,
            2 => .nonfinite,
            4 => .repeat,
            else => null,
        };
        return .{ .spec = spec(t.v, t.name), .ctx = t, .vt = &vt, .control = control };
    }

    const vt = g.hooks(Route);

    /// The two experts whose (logit, bias) the random fill makes exactly equal on every fourth row: a planted tie.
    fn tiePair(t: *const Route) [2]usize {
        return .{ 11, if (t.e == 384) 322 else 100 };
    }

    pub fn prepare(t: *Route, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n != t.e or shape.k != t.k) return false;
        t.rig.reset();
        t.shape = shape;
        t.runs = 0;
        t.a.free(t.logits);
        t.logits = &.{};
        t.a.free(t.bias);
        t.bias = &.{};
        t.a.free(t.bias_vl);
        t.bias_vl = &.{};
        t.a.free(t.image);
        t.image = &.{};
        t.a.free(t.previous);
        t.previous = &.{};
        const rows = shape.rows;
        t.logits = try t.a.alloc(f32, rows * t.e);
        t.bias = try t.a.alloc(f32, t.e);
        t.bias_vl = try t.a.alloc(f32, t.e);
        t.image = try t.a.alloc(u8, rows);
        t.previous = try t.a.alloc(u8, t.count() * 4);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (t.bias) |*v| v.* = rng.float(f32) - 0.5;
        for (t.bias_vl) |*v| v.* = rng.float(f32) - 0.5;
        const tie = t.tiePair();
        t.bias[tie[0]] = 0.25;
        t.bias[tie[1]] = 0.25;
        t.bias_vl[tie[0]] = 0.25;
        t.bias_vl[tie[1]] = 0.25;
        for (t.logits) |*v| v.* = rng.float(f32) * 12 - 6;
        for (0..rows) |r| {
            t.image[r] = @intCast(r % 2);
            if (r % 4 == 1) {
                t.logits[r * t.e + tie[0]] = tie_logit; // above every random logit, so the two are its first two picks
                t.logits[r * t.e + tie[1]] = tie_logit;
            }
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
                const values = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
                const plus = if (t.e == 384) @as(usize, 100) else 60;
                const minus = if (t.e == 384) @as(usize, 200) else 120;
                t.logits[0 * t.e + 7] = values[0];
                t.logits[1 * t.e + plus] = values[1];
                t.logits[2 * t.e + minus] = values[2];
                t.logits[3 * t.e + 3] = values[1];
                t.logits[3 * t.e + 4] = values[2];
                t.bias[13] = values[0];
                t.bias_vl[17] = values[0];
            },
            .random => {},
        }
        t.x = try t.rig.input(std.mem.sliceAsBytes(t.logits));
        t.bias_r = try t.rig.input(std.mem.sliceAsBytes(t.bias));
        t.bias_vl_r = try t.rig.input(std.mem.sliceAsBytes(t.bias_vl));
        t.image_r = try t.rig.input(t.image);
        t.picks = try t.rig.scratch(t.count() * 4);
        t.weights = try t.rig.output(t.count() * 4);
        if (t.v.plan != .none) {
            for (&t.plan, [4]usize{ 12 * t.count(), 4, 4 * t.count(), 4 * t.count() }) |*r, n| r.* = try t.rig.scratch(n);
            const zero: [16]u8 = @splat(0);
            t.sync = try t.rig.input(&zero); // the count of groups done: zero again after every launch
        }
        return true;
    }

    pub fn run(t: *Route) !void {
        const p = t.rig.begin();
        p.e.setPipeline(t.pipe);
        p.e.setBuffer(t.x.buf, t.x.off, 0);
        p.e.setBuffer(t.bias_r.buf, t.bias_r.off, 1);
        p.e.setBuffer(t.bias_vl_r.buf, t.bias_vl_r.off, 2);
        p.e.setBuffer(t.image_r.buf, t.image_r.off, 3);
        p.e.setValue(Args{
            .rows = @intCast(t.shape.rows),
            .topk = @intCast(t.k),
            .scale = scale,
            .eps = eps,
        }, 4);
        p.e.setBuffer(t.picks.buf, t.picks.off, 5);
        p.e.setBuffer(t.weights.buf, t.weights.off, 6);
        if (t.v.plan != .none) {
            for (t.plan, 7..) |r, i| p.e.setBuffer(r.buf, r.off, i);
            p.e.setBuffer(t.x.buf, t.x.off, 11);
            p.e.setBuffer(t.x.buf, t.x.off, 12);
            p.e.setValue([2]u32{ 0, @intCast(t.shape.rows) }, 13);
            p.e.setBuffer(t.sync.buf, t.sync.off, 14);
            if (t.v.plan == .g256 or t.v.plan == .turbo) {
                p.e.dispatchGroups(mtl.Size.of((t.e + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
            } else {
                p.e.dispatchGroups(mtl.Size.of((t.e + 31) / 32, 1, 1), mtl.Size.of(1024, 1, 1));
            }
        } else p.e.dispatchGroups(mtl.Size.of(t.shape.rows, 1, 1), mtl.Size.of(32, 1, 1));
        try t.rig.finish(p);
        const picked = t.rig.bytes(t.picks, t.count() * 4);
        if (t.runs > 0 and !std.mem.eql(u8, t.previous, picked)) return error.RoutePicksNotRepeatable;
        @memcpy(t.previous, picked);
        t.runs += 1;
    }

    pub fn count(t: *Route) usize {
        return t.shape.rows * t.k;
    }

    fn rowScores(t: *Route, r: usize, s: *[384]f64, key: *[384]f64) void {
        const bias = if (t.image[r] != 0) t.bias_vl else t.bias;
        for (0..t.e) |i| {
            s[i] = @sqrt(softplus64(t.logits[r * t.e + i]));
            key[i] = s[i] + bias[i];
        }
    }

    /// The k picks in fp64 (NaN keys never win, ties to the lower id), and their unbiased scores' sum in pick order.
    fn select(t: *Route, key: *const [384]f64, s: *const [384]f64, chosen: *[6]usize, total: *f64) void {
        var used: [384]bool = @splat(false);
        total.* = 0;
        for (0..t.k) |kk| {
            var best: usize = t.e; // none
            for (0..t.e) |i| {
                if (used[i] or key[i] != key[i]) continue;
                if (best == t.e or key[i] > key[best] or (key[i] == key[best] and i < best)) best = i;
            }
            if (best == t.e) {
                chosen[kk] = t.e;
            } else {
                used[best] = true;
                chosen[kk] = best;
                total.* += s[best];
            }
        }
    }

    pub fn reference(t: *Route, want: []f64, mag: []f64) !void {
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
    pub fn simulate(t: *Route, acc: c.Accum, order: g.Order, out: []f64) !void {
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

    pub fn check(t: *Route, at: g.Gate) !?[]const u8 {
        const n = t.count();
        const picked = t.rig.bytes(t.picks, n * 4);
        const weights = t.rig.bytes(t.weights, n * 4);
        if (at == .nonfinite) {
            var s: [384]f64 = undefined;
            var key: [384]f64 = undefined;
            for (0..t.shape.rows) |r| {
                t.rowScores(r, &s, &key);
                for (0..t.k) |kk| {
                    const pick = std.mem.readInt(i32, picked[(r * t.k + kk) * 4 ..][0..4], .little);
                    if (pick < 0 or pick >= t.e) continue;
                    if (key[@intCast(pick)] != key[@intCast(pick)])
                        return try std.fmt.bufPrint(&t.msg, "row {d} pick {d} took expert {d} at a NaN key: a NaN is never picked", .{ r, kk, pick });
                }
            }
            const buf = try t.a.alloc(f64, 2 * n);
            defer t.a.free(buf);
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
        var s: [384]f64 = undefined;
        var key: [384]f64 = undefined;
        var chosen: [6]usize = undefined;
        for (0..t.shape.rows) |r| {
            t.rowScores(r, &s, &key);
            var used: [384]bool = @splat(false);
            for (0..t.k) |kk| {
                const i = r * t.k + kk;
                const pick = std.mem.readInt(i32, picked[i * 4 ..][0..4], .little);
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
                for (0..t.e) |j| {
                    if (used[j] or key[j] != key[p] or j >= p) continue;
                    return try std.fmt.bufPrint(&t.msg, "row {d} pick {d} took expert {d} while expert {d} ties it at key {d:.6}", .{ r, kk, p, j, key[p] });
                }
            }
            // The weights against the fp64 formula over the kernel's own picks.
            var total: f64 = 0;
            for (0..t.k) |kk| {
                const pick = std.mem.readInt(i32, picked[(r * t.k + kk) * 4 ..][0..4], .little);
                chosen[kk] = if (pick < 0) t.e else @intCast(pick);
                if (chosen[kk] != t.e) total += s[chosen[kk]];
            }
            for (0..t.k) |kk| {
                const i = r * t.k + kk;
                const bias = if (chosen[kk] == t.e) 0 else if (t.image[r] != 0) t.bias_vl[chosen[kk]] else t.bias[chosen[kk]];
                const want = if (chosen[kk] == t.e) 0 else (s[chosen[kk]] / (total + 1e-20)) * scale;
                const got = c.read(.f32, weights, i);
                if (c.classOf(got) != c.classOf(want)) return try std.fmt.bufPrint(&t.msg, "row {d} pick {d}: weight class {t} where the fp64 formula gives {t}", .{ r, kk, c.classOf(got), c.classOf(want) });
                if (at != .nonfinite and @abs(got - want) > c.bound(spec(t.v, t.name), t.shape, want, @abs(want)))
                    return try std.fmt.bufPrint(&t.msg, "row {d} pick {d}: weight {e:.6} where the fp64 formula from its own picks gives {e:.6} (its bias {e:.6} is in the key only)", .{ r, kk, got, want, bias });
            }
        }
        return null;
    }
};

fn refOf(r: rig_.Ref) tf.dsv41_metal.glue_tmp.Ref {
    return .{ .buf = r.buf, .off = r.off };
}

fn checkPlan(picks_b: []const u8, slots_b: []const u8, nslots_b: []const u8, pairs_b: []const u8, where_b: []const u8, np: usize, e: u32) bool {
    const nslots = std.mem.readInt(u32, nslots_b[0..4], .little);
    var total: u32 = 0;
    var prev_e: i64 = -1;
    for (0..nslots) |s| {
        const ex = std.mem.readInt(u32, slots_b[s * 12 ..][0..4], .little);
        const start = std.mem.readInt(u32, slots_b[s * 12 + 4 ..][0..4], .little);
        const cnt = std.mem.readInt(u32, slots_b[s * 12 + 8 ..][0..4], .little);
        if (ex >= e or @as(i64, ex) <= prev_e or start != total or cnt == 0) return false;
        prev_e = ex;
        for (start..start + cnt) |pos| {
            const p = std.mem.readInt(u32, pairs_b[pos * 4 ..][0..4], .little);
            if (p >= np) return false;
            const pid = std.mem.readInt(i32, picks_b[p * 4 ..][0..4], .little);
            const wh = std.mem.readInt(u32, where_b[p * 4 ..][0..4], .little);
            if (pid != @as(i32, @intCast(ex)) or wh != pos) return false;
        }
        total += cnt;
    }
    return total == np;
}

/// Bit-equality of gate_plan_256 vs gate_plan (R <= 16) and route_select + gate_plan logits (R <= 64); optional timing.
pub fn equality(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, io: std.Io, seed: u64, time: bool) !usize {
    const e: u32 = 384;
    const topk: u32 = 6;
    const k_dim: u32 = 5120;
    const max_r: usize = 64;
    const src = try std.fmt.allocPrint(a, "#define TF_DSV41_E {d}\n#define TF_DSV41_TOPK {d}\n{s}", .{ e, topk, sources.dsv41.route });
    defer a.free(src);
    const p1024 = try rig_.pipeline(device, src, "tf_dsv41_route_gate_plan");
    defer p1024.deinit();
    const p256 = try rig_.pipeline(device, src, "tf_dsv41_route_gate_plan_256");
    defer p256.deinit();
    const psel = try rig_.pipeline(device, src, "tf_dsv41_route_select");
    defer psel.deinit();
    var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const x_h = try a.alloc(u16, max_r * k_dim);
    defer a.free(x_h);
    const gw_h = try a.alloc(u16, e * k_dim);
    defer a.free(gw_h);
    for (x_h) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 0.25);
    for (gw_h) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 0.25);
    var bias: [e]f32 = undefined;
    var bias_vl: [e]f32 = undefined;
    var image: [max_r]u8 = undefined;
    for (&bias) |*v| v.* = rng.float(f32) - 0.5;
    for (&bias_vl) |*v| v.* = rng.float(f32) - 0.5;
    for (&image, 0..) |*v, i| v.* = @intCast(i % 2);
    const x_r = try rig.input(std.mem.sliceAsBytes(x_h));
    const gw_r = try rig.input(std.mem.sliceAsBytes(gw_h));
    const bias_r = try rig.input(std.mem.sliceAsBytes(&bias));
    const bias_vl_r = try rig.input(std.mem.sliceAsBytes(&bias_vl));
    const image_r = try rig.input(&image);
    const zero: [16]u8 = @splat(0);
    const sync_r = try rig.input(&zero);
    const l1 = try rig.scratch(max_r * e * 4);
    const l2 = try rig.scratch(max_r * e * 4);
    const pk1 = try rig.scratch(max_r * topk * 4);
    const pk2 = try rig.scratch(max_r * topk * 4);
    const wt1 = try rig.scratch(max_r * topk * 4);
    const wt2 = try rig.scratch(max_r * topk * 4);
    const pl_sz = [4]usize{ 12 * max_r * topk, 4, 4 * max_r * topk, 4 * max_r * topk };
    var pl1: [4]rig_.Ref = undefined;
    var pl2: [4]rig_.Ref = undefined;
    for (&pl1, &pl2, pl_sz) |*r1, *r2, n| {
        r1.* = try rig.scratch(n);
        r2.* = try rig.scratch(n);
    }
    const g1 = tf.dsv41_metal.glue_tmp;
    const rt1: g1.Route = .{ .logits = refOf(l1), .bias = refOf(bias_r), .bias_vl = refOf(bias_vl_r), .image = refOf(image_r), .picks = refOf(pk1), .weights = refOf(wt1) };
    const rt2: g1.Route = .{ .logits = refOf(l2), .bias = refOf(bias_r), .bias_vl = refOf(bias_vl_r), .image = refOf(image_r), .picks = refOf(pk2), .weights = refOf(wt2) };
    const rpl1 = [4]g1.Ref{ refOf(pl1[0]), refOf(pl1[1]), refOf(pl1[2]), refOf(pl1[3]) };
    const rpl2 = [4]g1.Ref{ refOf(pl2[0]), refOf(pl2[1]), refOf(pl2[2]), refOf(pl2[3]) };
    var bad: usize = 0;
    const rows_list = [_]u32{ 1, 2, 4, 6, 16, 24, 64 };
    for (rows_list) |rows| {
        const p = rig.begin();
        g1.gatePlan(p1024, p.e, rt1, rpl1, refOf(x_r), refOf(gw_r), refOf(sync_r), rows, k_dim, e, topk, scale);
        p.e.barrier();
        g1.gatePlan256(p256, p.e, rt2, rpl2, refOf(x_r), refOf(gw_r), refOf(sync_r), rows, k_dim, e, topk, scale);
        if (rows > 16) {
            p.e.barrier();
            g1.route(psel, p.e, rt1, rows, topk, scale);
        }
        try rig.finish(p);
        const lb = @as(usize, rows) * e * 4;
        const pb = @as(usize, rows) * topk * 4;
        if (!std.mem.eql(u8, rig.bytes(l1, lb), rig.bytes(l2, lb))) {
            bad += 1;
            std.debug.print("FAIL dsv41 route gate_plan_256 R={d}: logits differ from gate_plan\n", .{rows});
        }
        if (!std.mem.eql(u8, rig.bytes(pk1, pb), rig.bytes(pk2, pb)) or !std.mem.eql(u8, rig.bytes(wt1, pb), rig.bytes(wt2, pb))) {
            bad += 1;
            std.debug.print("FAIL dsv41 route gate_plan_256 R={d}: picks or weights differ\n", .{rows});
        }
        if (rows <= 16) {
            const ns1 = std.mem.readInt(u32, rig.bytes(pl1[1], 4)[0..4], .little);
            const ns2 = std.mem.readInt(u32, rig.bytes(pl2[1], 4)[0..4], .little);
            if (ns1 != ns2 or !std.mem.eql(u8, rig.bytes(pl1[0], ns1 * 12), rig.bytes(pl2[0], ns2 * 12))) {
                bad += 1;
                std.debug.print("FAIL dsv41 route gate_plan_256 R={d}: slots differ from gate_plan\n", .{rows});
            }
        }
        if (!checkPlan(rig.bytes(pk2, pb), rig.bytes(pl2[0], 12 * rows * topk), rig.bytes(pl2[1], 4), rig.bytes(pl2[2], pb), rig.bytes(pl2[3], pb), rows * topk, e)) {
            bad += 1;
            std.debug.print("FAIL dsv41 route gate_plan_256 R={d}: invalid plan bijection\n", .{rows});
        }
    }
    const word = if (bad == 0) "PASS" else "FAIL";
    std.debug.print("{s} equality metal dsv41 route gate_plan_256: {d} row counts (1..64) 0-ULP bit-equal, {d} differ\n", .{ word, rows_list.len, bad });
    if (time) {
        const copies: usize = 32;
        var gws: [copies]rig_.Ref = undefined;
        for (&gws) |*gw_slot| gw_slot.* = try rig.input(std.mem.sliceAsBytes(gw_h));
        for ([_]u32{ 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64 }) |rows| {
            var res: [4]f64 = undefined;
            for ([_]bool{ false, true }, 0..) |use256, idx| for ([_]bool{ false, true }, 0..) |is_cold, ci| {
                var samples: [9]f64 = undefined;
                const n_it: usize = if (is_cold) copies else 64;
                for (&samples) |*out| {
                    const t0 = std.Io.Clock.awake.now(io);
                    const pass = rig.begin();
                    for (0..n_it) |it| {
                        const gw_ref = refOf(if (is_cold) gws[it] else gw_r);
                        if (use256) g1.gatePlan256(p256, pass.e, rt2, rpl2, refOf(x_r), gw_ref, refOf(sync_r), rows, k_dim, e, topk, scale) else g1.gatePlan(p1024, pass.e, rt1, rpl1, refOf(x_r), gw_ref, refOf(sync_r), rows, k_dim, e, topk, scale);
                        pass.e.barrier();
                    }
                    try rig.finish(pass);
                    out.* = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1000.0 / @as(f64, @floatFromInt(n_it));
                }
                std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
                res[ci * 2 + idx] = samples[samples.len / 2];
            };
            std.debug.print("TIME dsv41 route R={d:>2}: warm 1024={d:.2} vs 256={d:.2} ({d:.2}x) | cold 1024={d:.2} vs 256={d:.2} ({d:.2}x)\n", .{ rows, res[0], res[1], res[0] / res[1], res[2], res[3], res[2] / res[3] });
        }
    }
    return bad;
}
