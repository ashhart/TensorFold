//! DeepSeek-V4.1's MoE route on HIP: each row's picks against float64, its exact rows bit for bit, NaN and infinities.
const std = @import("std");
const rig = @import("rig.zig");
const dsv41 = @import("../launches/dsv41.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const scale: f32 = 1.5;
const eps: f32 = 1e-20;

fn softplus64(z: f64) f64 {
    if (std.math.isNan(z)) return z;
    const e = @exp(@min(z, 20.0));
    if (z > 20.0) return z;
    if (z < -10.0) return e - 0.5 * e * e;
    return @log(1.0 + e);
}

/// One launch's inputs on the host, and its picks and weights once run.
const Call = struct {
    v: dsv41.Route,
    rows: usize,
    topk: usize,
    logits: []f32,
    bias: []f32,
    bias_vl: []f32,
    image: []u8,

    fn init(v: dsv41.Route, rows: usize, topk: usize) !Call {
        const e = v.experts();
        return .{
            .v = v,
            .rows = rows,
            .topk = topk,
            .logits = try gpa.alloc(f32, rows * e),
            .bias = try gpa.alloc(f32, e),
            .bias_vl = try gpa.alloc(f32, e),
            .image = try gpa.alloc(u8, rows),
        };
    }

    fn deinit(c: *Call) void {
        gpa.free(c.logits);
        gpa.free(c.bias);
        gpa.free(c.bias_vl);
        gpa.free(c.image);
    }

    /// Random logits in [-6, 6) and biases in [-0.5, 0.5); odd rows are image rows; rows 1 mod 4 hold a planted tie.
    fn random(c: *Call, rng: *rig.Rng) void {
        for (c.logits) |*x| x.* = rng.unit() * 12 - 6;
        for (c.bias) |*x| x.* = rng.unit() - 0.5;
        for (c.bias_vl) |*x| x.* = rng.unit() - 0.5;
        const e = c.v.experts();
        const tie = [2]usize{ 11, e - 62 };
        for (tie) |i| {
            c.bias[i] = 0.25;
            c.bias_vl[i] = 0.25;
        }
        for (c.image, 0..) |*m, r| {
            m.* = @intCast(r % 2);
            if (r % 4 == 1) for (tie) |i| {
                c.logits[r * e + i] = 40.5;
            };
        }
    }

    /// The picks [rows, topk] and weights [rows, topk] of one launch with `fault`, each output poisoned first.
    fn run(c: *const Call, t: *Rig, fault: c_int) !struct { []i32, []f32 } {
        var dl = try t.upload(c.logits);
        defer dl.free();
        var db = try t.upload(c.bias);
        defer db.free();
        var dv = try t.upload(c.bias_vl);
        defer dv.free();
        var di = try t.upload(c.image);
        defer di.free();
        const n = c.rows * c.topk;
        var dp = try t.alloc(n * 4);
        defer dp.free();
        var dw = try t.alloc(n * 4);
        defer dw.free();
        try dp.fill8(0x7f);
        try dw.fill8(0x7f);
        try dsv41.route(&t.on, c.v, at(dl), at(db), at(dv), at(di), at(dp), at(dw), c.rows, c.topk, scale, eps, fault, t.stream.handle);
        try t.stream.synchronize();
        const picks = try rig.download(i32, dp);
        errdefer gpa.free(picks);
        return .{ picks, try rig.download(f32, dw) };
    }

    fn keys(c: *const Call, r: usize, s: []f64, key: []f64) void {
        const bias = if (c.image[r] != 0) c.bias_vl else c.bias;
        const e = c.v.experts();
        for (0..e) |i| {
            s[i] = @sqrt(softplus64(c.logits[r * e + i]));
            key[i] = s[i] + bias[i];
        }
    }

    /// Row r's picks reach float64's best remaining key within fp32's slack, never past a lower tie; weights as fp64's.
    fn check(c: *const Call, r: usize, picks: []const i32, wts: []const f32) !void {
        const e = c.v.experts();
        var s: [384]f64 = undefined;
        var key: [384]f64 = undefined;
        c.keys(r, s[0..e], key[0..e]);
        var used: [384]bool = @splat(false);
        var total: f64 = 0;
        for (picks[r * c.topk ..][0..c.topk], 0..) |pick, k| {
            if (pick < 0 or pick >= e) return fail(c, r, k, "picked {d}", .{pick});
            const p: usize = @intCast(pick);
            if (used[p]) return fail(c, r, k, "repeats expert {d}", .{p});
            if (key[p] != key[p]) return fail(c, r, k, "took {d} at a NaN key", .{p});
            var best: f64 = -std.math.inf(f64);
            for (0..e) |j| if (!used[j] and key[j] == key[j]) {
                best = @max(best, key[j]);
            };
            if (key[p] < best - (1e-5 + 1e-6 * @abs(best))) return fail(c, r, k, "took {d} at {d:.7} below {d:.7}", .{ p, key[p], best });
            for (0..p) |j| if (!used[j] and key[j] == key[p]) return fail(c, r, k, "took {d} over {d} at an equal key", .{ p, j });
            used[p] = true;
            total += s[p];
        }
        for (picks[r * c.topk ..][0..c.topk], 0..) |pick, k| {
            const want = s[@intCast(pick)] / (total + 1e-20) * scale;
            const got: f64 = wts[r * c.topk + k];
            if (!@import("finite.zig").within(got, want, 1e-5 * @abs(want) + 1e-12)) return fail(c, r, k, "weight {e:.7} where {e:.7}", .{ got, want });
        }
    }
};

fn fail(c: *const Call, r: usize, k: usize, comptime fmt: []const u8, args: anytype) error{TestUnexpectedResult} {
    std.debug.print("{t} rows {d} topk {d}, row {d} pick {d}: " ++ fmt ++ "\n", .{ c.v, c.rows, c.topk, r, k } ++ args);
    return error.TestUnexpectedResult;
}

test "the route picks each row's top-k of score plus bias, ties to the lower id, at every row count and top-k" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xD54E };
    for ([_]dsv41.Route{ .backbone, .drafter }) |v| for ([_]usize{ 1, 7, 8, 9, 64, 1027 }) |rows| {
        for ([_]usize{ v.picks(), 2, 1 }) |topk| {
            var c = try Call.init(v, rows, topk);
            defer c.deinit();
            c.random(&rng);
            const picks, const wts = try c.run(t, 0);
            defer gpa.free(picks);
            defer gpa.free(wts);
            for (0..rows) |r| try c.check(r, picks, wts);
            // the planted tie's two experts are each tied row's first picks, the lower id first
            const tie = [2]i32{ 11, @intCast(v.experts() - 62) };
            var r: usize = 1;
            while (r < rows) : (r += 4) try std.testing.expectEqualSlices(i32, tie[0..@min(topk, 2)], picks[r * topk ..][0..@min(topk, 2)]);
        }
    };
}

test "rows of exact scores: the picks in order and their weights bit for bit, image rows on the zero bias too" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    const scores = [_]f32{ 32768, 9, 8, 7, 6, 5 };
    for ([_]dsv41.Route{ .backbone, .drafter }) |v| {
        const e = v.experts();
        const k = v.picks();
        var c = try Call.init(v, 3, k);
        defer c.deinit();
        @memset(c.logits, -80);
        @memset(c.bias, 0);
        @memset(c.bias_vl, 0);
        for (0..3) |r| {
            c.image[r] = @intCast(r % 2);
            // rows 0 and 1 hold the scores at ids 0 up, row 2 at every third id down from the top: picks follow scores
            for (scores[0..k], 0..) |sc, j| c.logits[r * e + (if (r == 2) e - 1 - 3 * j else j)] = sc * sc;
        }
        const picks, const wts = try c.run(t, 0);
        defer gpa.free(picks);
        defer gpa.free(wts);
        var total: f32 = 0;
        for (scores[0..k]) |sc| total += sc;
        for (0..3) |r| for (0..k) |j| {
            const id: i32 = @intCast(if (r == 2) e - 1 - 3 * j else j);
            try std.testing.expectEqual(id, picks[r * k + j]);
            try std.testing.expectEqual(scores[j] / (total + eps) * scale, wts[r * k + j]);
        };
    }
}

test "a NaN logit or bias is never picked; +inf is picked first at a NaN weight; a row of NaN picks nothing" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x4A4E };
    for ([_]dsv41.Route{ .backbone, .drafter }) |v| {
        const e = v.experts();
        const k = v.picks();
        var c = try Call.init(v, 4, k);
        defer c.deinit();
        c.random(&rng);
        @memset(c.image, 0);
        const nan = std.math.nan(f32);
        // row 0: expert 7's logit NaN; every row: expert 13's bias NaN, at a logit that would otherwise win
        c.logits[0 * e + 7] = nan;
        c.bias[13] = nan;
        for (0..4) |r| c.logits[r * e + 13] = 60;
        c.logits[2 * e + 100] = std.math.inf(f32);
        @memset(c.logits[3 * e ..][0..e], nan);
        const picks, const wts = try c.run(t, 0);
        defer gpa.free(picks);
        defer gpa.free(wts);
        for (0..3) |r| for (picks[r * k ..][0..k]) |p| try std.testing.expect(p != 7 and p != 13 and p >= 0);
        try std.testing.expectEqual(@as(i32, 100), picks[2 * k]);
        try std.testing.expect(std.math.isNan(wts[2 * k]));
        for (wts[2 * k + 1 ..][0 .. k - 1]) |w| try std.testing.expectEqual(@as(f32, 0), w);
        for (picks[3 * k ..][0..k], wts[3 * k ..][0..k]) |p, w| {
            try std.testing.expectEqual(@as(i32, -1), p);
            try std.testing.expectEqual(@as(f32, 0), w);
        }
        for (0..2) |r| try c.check(r, picks, wts);
    }
}

test "a row's route is the same alone as among other rows, and the inputs are left as they were" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5E1F };
    for ([_]dsv41.Route{ .backbone, .drafter }) |v| {
        const e = v.experts();
        const k = v.picks();
        const rows = 19;
        var c = try Call.init(v, rows, k);
        defer c.deinit();
        c.random(&rng);
        const picks, const wts = try c.run(t, 0);
        defer gpa.free(picks);
        defer gpa.free(wts);
        for (0..rows) |r| {
            var one = try Call.init(v, 1, k);
            defer one.deinit();
            @memcpy(one.logits, c.logits[r * e ..][0..e]);
            @memcpy(one.bias, c.bias);
            @memcpy(one.bias_vl, c.bias_vl);
            one.image[0] = c.image[r];
            const p1, const w1 = try one.run(t, 0);
            defer gpa.free(p1);
            defer gpa.free(w1);
            try std.testing.expectEqualSlices(i32, picks[r * k ..][0..k], p1);
            try std.testing.expectEqualSlices(u32, @ptrCast(wts[r * k ..][0..k]), @ptrCast(w1));
        }
    }
    // the inputs after a launch: the kernel reads them only
    var c = try Call.init(.backbone, 9, 6);
    defer c.deinit();
    c.random(&rng);
    var dl = try t.upload(c.logits);
    defer dl.free();
    var db = try t.upload(c.bias);
    defer db.free();
    var dv = try t.upload(c.bias_vl);
    defer dv.free();
    var di = try t.upload(c.image);
    defer di.free();
    var dp = try t.alloc(9 * 6 * 4);
    defer dp.free();
    var dw = try t.alloc(9 * 6 * 4);
    defer dw.free();
    try dsv41.route(&t.on, .backbone, at(dl), at(db), at(dv), at(di), at(dp), at(dw), 9, 6, scale, eps, 0, t.stream.handle);
    try t.stream.synchronize();
    const after = try rig.download(f32, dl);
    defer gpa.free(after);
    try std.testing.expectEqualSlices(u32, @ptrCast(c.logits), @ptrCast(after));
    const after_b = try rig.download(f32, db);
    defer gpa.free(after_b);
    try std.testing.expectEqualSlices(u32, @ptrCast(c.bias), @ptrCast(after_b));
}
