//! DREM's contract: off is byte-identical, the doomed-row plan, the routed-slot drop and the kept path.
const std = @import("std");
const coal4 = @import("coal4.zig");
const drem = @import("drem.zig");
const t = std.testing;

test {
    _ = @import("drem_window_test.zig");
}

/// DeepSeek-V4.1's routing shape: 6 of 384 routed experts and the shared one; a 40-layer target.
const k = 6;
const slots = k + 1;
const experts = 384;
const layers = 40;

const on: drem.Config = .{ .on = true };

/// A window of `rows` router rows: distinct routed ids, positive weights, the shared expert last.
fn window(gpa: std.mem.Allocator, random: std.Random, rows: usize) !coal4.Window {
    const pick = try gpa.alloc(i32, rows * slots);
    const wts = try gpa.alloc(f32, rows * slots);
    for (0..rows) |r| {
        const row = pick[r * slots ..][0..slots];
        var s: usize = 0;
        while (s < k) {
            const e: i32 = @intCast(random.uintLessThan(usize, 48));
            if (std.mem.indexOfScalar(i32, row[0..s], e) != null) continue;
            row[s] = e;
            wts[r * slots + s] = random.float(f32) + 0.01;
            s += 1;
        }
        row[k] = experts;
        wts[r * slots + k] = 1.0;
    }
    return .{ .pick = pick, .wts = wts, .rows = rows, .k = k, .slots = slots, .experts = experts };
}

fn free(gpa: std.mem.Allocator, w: coal4.Window) void {
    gpa.free(w.pick);
    gpa.free(w.wts);
}

fn copy(gpa: std.mem.Allocator, w: coal4.Window) !coal4.Window {
    var c = w;
    c.pick = try gpa.dupe(i32, w.pick);
    c.wts = try gpa.dupe(f32, w.wts);
    return c;
}

fn same(a: coal4.Window, b: coal4.Window) !void {
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(a.pick), std.mem.sliceAsBytes(b.pick));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(a.wts), std.mem.sliceAsBytes(b.wts));
}

/// A tree window: rows 1 and 4 under the root, 2 and 3 under 1, 5 under 4, 6 under 5 and 7 under 2.
const tree = [_]i32{ -1, 0, 1, 1, 0, 4, 5, 2 };

test "DREM: off by default, and off or at the probe layer and before it, every byte stays" {
    const gpa = t.allocator;
    try t.expect(!(drem.Config{}).on);
    const low: [tree.len]f32 = @splat(-5.0);
    const none: [tree.len]bool = @splat(false);
    var doomed: [tree.len]bool = @splat(true);
    try t.expectEqual(0, try drem.plan(.{}, &low, &tree, &doomed));
    try t.expectEqualSlices(bool, &none, &doomed);
    var prng = std.Random.DefaultPrng.init(7504);
    const w = try window(gpa, prng.random(), 4);
    defer free(gpa, w);
    const mask = [_]bool{ false, true, true, true };
    for (0..layers) |layer| for ([_]drem.Config{ .{}, on }) |cfg| {
        const c = try copy(gpa, w);
        defer free(gpa, c);
        const n = try drem.apply(cfg, @intCast(layer), &mask, c);
        try t.expectEqual(cfg.on and layer > 15, drem.applies(cfg, @intCast(layer)));
        if (drem.applies(cfg, @intCast(layer))) {
            try t.expectEqual(3 * k, n);
        } else {
            try t.expectEqual(0, n);
            try same(w, c);
        }
    };
}

test "DREM: a low score dooms its row and every row under it, never the root, and NaN never dooms" {
    const scores = [_]f32{ -9.0, 1.0, -1.0, 2.0, 3.0, std.math.nan(f32), -2.0, 5.0 };
    var doomed: [tree.len]bool = undefined;
    try t.expectEqual(3, try drem.plan(on, &scores, &tree, &doomed));
    try t.expectEqualSlices(bool, &.{ false, false, true, false, false, false, true, true }, &doomed);
    // A threshold at a row's own score keeps it: only strictly lower scores doom.
    try t.expectEqual(1, try drem.plan(.{ .on = true, .threshold = -1.0 }, &scores, &tree, &doomed));
    try t.expectEqualSlices(bool, &.{ false, false, false, false, false, false, true, false }, &doomed);
    // A chain dooms the suffix from its first low row.
    const chain = [_]i32{ -1, 0, 1, 2, 3 };
    var cd: [chain.len]bool = undefined;
    try t.expectEqual(3, try drem.plan(on, &.{ 4.0, 4.0, -0.5, 4.0, 4.0 }, &chain, &cd));
    try t.expectEqualSlices(bool, &.{ false, false, true, true, true }, &cd);
    // Every draft row below the threshold: one exact row remains, so a window still commits a token.
    const all: drem.Config = .{ .on = true, .threshold = std.math.inf(f32) };
    try t.expectEqual(4, try drem.plan(all, &.{ 1, 1, 1, 1, 1 }, &chain, &cd));
    try t.expectEqualSlices(bool, &.{ false, true, true, true, true }, &cd);
}

test "DREM: doomed rows drop their routed slots unscaled, the shared slot and other rows keep every byte" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(15);
    const w = try window(gpa, prng.random(), 5);
    defer free(gpa, w);
    // An earlier prune already dropped one of row 3's slots; it is not counted again.
    w.pick[3 * slots + 2] = w.drop();
    w.wts[3 * slots + 2] = 0.0;
    const before = try copy(gpa, w);
    defer free(gpa, before);
    const doomed = [_]bool{ false, true, false, true, false };
    try t.expectEqual(2 * k - 1, try drem.apply(on, 16, &doomed, w));
    for (0..w.rows) |r| for (0..slots) |s| {
        const i = r * slots + s;
        if (!doomed[r] or s == k) {
            try t.expectEqual(before.pick[i], w.pick[i]);
            try t.expectEqual(@as(u32, @bitCast(before.wts[i])), @as(u32, @bitCast(w.wts[i])));
        } else {
            try t.expectEqual(w.drop(), w.pick[i]);
            try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(w.wts[i])));
        }
    };
    try coal4.check(w);
    // Coal4 runs after DREM: only rows 2 and 4 have tails to decide, and the doomed rows' slots stay dropped.
    const stats = try coal4.apply(gpa, .{ .on = true }, 20, w);
    for (0..w.rows) |r| if (doomed[r]) for (0..k) |s| try t.expectEqual(w.drop(), w.pick[r * slots + s]);
    try t.expectEqual(2 * (k - 4), stats.rode + stats.dropped);
}

test "DREM: the kept path stops before its first doomed row" {
    const doomed = [_]bool{ false, false, true, false, false, false, true, true };
    try t.expectEqualSlices(u32, &.{ 0, 1, 3 }, try drem.kept(&doomed, &.{ 0, 1, 3 }));
    try t.expectEqualSlices(u32, &.{ 0, 1 }, try drem.kept(&doomed, &.{ 0, 1, 2, 7 }));
    try t.expectEqualSlices(u32, &.{ 0, 4, 5 }, try drem.kept(&doomed, &.{ 0, 4, 5, 6 }));
    try t.expectEqualSlices(u32, &.{0}, try drem.kept(&doomed, &.{0}));
    const none: [tree.len]bool = @splat(false);
    try t.expectEqualSlices(u32, &.{ 0, 1, 2, 7 }, try drem.kept(&none, &.{ 0, 1, 2, 7 }));
}

test "DREM: probe scores are the bias plus the products summed in index order" {
    const weights = [_]f32{ 0.5, -2.0, 1e8, -1e8 };
    const hidden = [_]f32{ 1.0, 1.0, 1.0, 1.0, 2.0, 0.25, 0.0, 1.0 };
    var out: [2]f32 = undefined;
    try drem.scores(.{ .weights = &weights, .bias = 0.75 }, &hidden, &out);
    var want: [2]f32 = undefined;
    for (&want, 0..) |*s, r| {
        var acc: f32 = 0.0;
        for (0..4) |i| acc += weights[i] * hidden[r * 4 + i];
        s.* = 0.75 + acc;
    }
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&out));
    // In index order the 1e8 products absorb -1.5, so row 0 scores 0.75 where the exact sum is -0.75.
    try t.expectEqual(@as(f32, 0.75), out[0]);
}

test "DREM: malformed parents, lengths, paths and a doomed root are refused" {
    const gpa = t.allocator;
    var d: [3]bool = undefined;
    const s3 = [_]f32{ 0, 0, 0 };
    for ([_][]const i32{ &.{}, &.{0}, &.{ -1, -1 }, &.{ -1, 1 }, &.{ -1, 0, 2 }, &.{ 0, 0, 1 } }) |p| {
        try t.expectError(error.DremShape, drem.checkParents(p));
    }
    try t.expectError(error.DremShape, drem.plan(on, &s3, &.{ -1, 0 }, d[0..2]));
    try t.expectError(error.DremShape, drem.plan(on, s3[0..2], &.{ -1, 0, 1 }, &d));
    try t.expectError(error.DremShape, drem.plan(on, &s3, &.{ -1, 0, 1 }, d[0..2]));
    var prng = std.Random.DefaultPrng.init(3);
    const w = try window(gpa, prng.random(), 3);
    defer free(gpa, w);
    try t.expectError(error.DremShape, drem.apply(on, 20, &.{ false, true }, w));
    try t.expectError(error.DremShape, drem.apply(.{}, 20, &.{ true, false, false }, w));
    const dup = w.pick[1];
    w.pick[1] = w.pick[0];
    try t.expectError(error.Coal4Pick, drem.apply(.{}, 20, &.{ false, false, false }, w));
    w.pick[1] = dup;
    const ok = [_]bool{ false, true, false };
    try t.expectError(error.DremShape, drem.kept(&ok, &.{}));
    try t.expectError(error.DremShape, drem.kept(&ok, &.{ 1, 2 }));
    try t.expectError(error.DremShape, drem.kept(&ok, &.{ 0, 3 }));
    try t.expectError(error.DremShape, drem.kept(&.{ true, false }, &.{0}));
    try t.expectError(error.DremShape, drem.kept(&.{}, &.{0}));
    var o0: [0]f32 = .{};
    try t.expectError(error.DremShape, drem.scores(.{ .weights = &.{}, .bias = 0 }, &.{}, &o0));
    var o2: [2]f32 = undefined;
    try t.expectError(error.DremShape, drem.scores(.{ .weights = &.{ 1, 1 }, .bias = 0 }, &.{ 1, 2, 3 }, &o2));
    try t.expectError(error.DremShape, drem.scores(.{ .weights = &.{ 1, 1 }, .bias = 0 }, &.{ 1, 2 }, &o2));
}
