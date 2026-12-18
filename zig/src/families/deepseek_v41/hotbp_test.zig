//! HotBP's contract: off reads only the pack's plane, exact rows stay on it, cold drafts go lo, and rank charges.
const std = @import("std");
const coal4 = @import("coal4.zig");
const hotbp = @import("hotbp.zig");
const t = std.testing;
const Plane = hotbp.Plane;
const Bits = std.DynamicBitSetUnmanaged;

/// DeepSeek-V4.1's routing shape: 6 of 384 routed experts and the shared one; a 40-layer target.
const k = 6;
const slots = k + 1;
const experts = 384;
const layers = 40;

/// A window of `rows` router rows: distinct routed ids from `pool` experts, softmax-like weights, shared last.
fn window(gpa: std.mem.Allocator, random: std.Random, rows: usize, pool: usize) !coal4.Window {
    const pick = try gpa.alloc(i32, rows * slots);
    const wts = try gpa.alloc(f32, rows * slots);
    for (0..rows) |r| {
        const row = pick[r * slots ..][0..slots];
        var s: usize = 0;
        while (s < k) {
            const e: i32 = @intCast(random.uintLessThan(usize, pool));
            if (std.mem.indexOfScalar(i32, row[0..s], e) != null) continue;
            row[s] = e;
            wts[r * slots + s] = 1.5 * (random.float(f32) + 0.01) / @as(f32, @floatFromInt(s + 1));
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

/// A hot set of exactly `ids`, `n` bits long.
fn bits(gpa: std.mem.Allocator, n: usize, ids: []const usize) !Bits {
    var b = try Bits.initEmpty(gpa, n);
    for (ids) |i| b.set(i);
    return b;
}

/// `hot` experts of `n` chosen at random, through `select` over random energies.
fn randomHot(gpa: std.mem.Allocator, random: std.Random, n: usize, hot: u32) !Bits {
    const energy = try gpa.alloc(f64, n);
    defer gpa.free(energy);
    for (energy) |*e| e.* = @floatFromInt(random.uintLessThan(u32, 50));
    return hotbp.select(gpa, energy, hot);
}

fn expectAllHi(w: coal4.Window, planes: []const Plane, s: hotbp.Stats) !void {
    var hi: u32 = 0;
    for (w.pick, planes) |p, q| {
        try t.expectEqual(if (p == w.drop()) Plane.none else Plane.hi, q);
        hi += @intFromBool(q == .hi);
    }
    try t.expectEqual(hotbp.Stats{ .hi = hi }, s);
}

test "HotBP: off by default, and off, outside layers 2..36, or all hot, every slot reads hi" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(7504);
    const w = try window(gpa, prng.random(), 4, 24);
    defer free(gpa, w);
    w.pick[2 * slots + 3] = w.drop();
    w.wts[2 * slots + 3] = 0;
    const before = try copy(gpa, w);
    defer free(gpa, before);
    var hot = try bits(gpa, experts, &.{ 0, 1, 2, 3 });
    defer hot.deinit(gpa);
    var all = try Bits.initFull(gpa, experts);
    defer all.deinit(gpa);
    try t.expect(!(hotbp.Config{}).on);
    const on: hotbp.Config = .{ .on = true, .hot = 4 };
    const cases = [_]struct { cfg: hotbp.Config, layer: u32, hot: *const Bits }{
        .{ .cfg = .{ .hot = 4 }, .layer = 10, .hot = &hot },
        .{ .cfg = .{ .hot = 4, .exact_rows = 0 }, .layer = 10, .hot = &hot },
        .{ .cfg = on, .layer = 0, .hot = &hot },
        .{ .cfg = on, .layer = 1, .hot = &hot },
        .{ .cfg = on, .layer = 37, .hot = &hot },
        .{ .cfg = on, .layer = 38, .hot = &hot },
        .{ .cfg = on, .layer = 39, .hot = &hot },
        .{ .cfg = .{ .on = true, .hot = experts }, .layer = 10, .hot = &all },
        .{ .cfg = .{ .hot = 4, .exact_rows = 9 }, .layer = 10, .hot = &hot },
        .{ .cfg = .{ .on = true, .hot = 4, .exact_rows = 9 }, .layer = 37, .hot = &hot },
    };
    var planes: [4 * slots]Plane = undefined;
    var stage: [9 * k]i32 = undefined;
    for (cases) |c| {
        const s = try hotbp.plan(gpa, c.cfg, c.layer, w, c.hot, &planes, &stage);
        try expectAllHi(w, &planes, s);
        try same(before, w);
    }
    for (2..37) |layer| try t.expect(hotbp.layerApplies(on, @intCast(layer), experts));
    try t.expectEqual(@as(usize, 0), hotbp.stageSlots(.{}, k, experts));
}

test "HotBP: a worked window, with and without the exact root" {
    const gpa = t.allocator;
    var pick = [_]i32{ 0, 5, 6, 8, 1, 5, 7, 8, 2, 9, 3, 8 };
    var wts = [_]f32{ 0.5, 0.3, 0.2, 1, 0.6, 0.3, 0.1, 1, 0.7, 0, 0.3, 1 };
    const w: coal4.Window = .{ .pick = &pick, .wts = &wts, .rows = 3, .k = 3, .slots = 4, .experts = 8 };
    var hot = try bits(gpa, 8, &.{ 0, 1 });
    defer hot.deinit(gpa);
    var planes: [12]Plane = undefined;
    var stage: [3]i32 = @splat(-7);
    const cfg: hotbp.Config = .{ .on = true, .hot = 2 };
    try t.expectEqual(@as(usize, 3), hotbp.stageSlots(cfg, 3, 8));
    const s = try hotbp.plan(gpa, cfg, 2, w, &hot, &planes, &stage);
    try t.expectEqual(hotbp.Stats{ .hi = 8, .lo = 3, .staged = 2 }, s);
    try t.expectEqualSlices(Plane, &.{ .hi, .hi, .hi, .hi, .hi, .hi, .lo, .hi, .lo, .none, .lo, .hi }, &planes);
    try t.expectEqualSlices(i32, &.{ 5, 6 }, stage[0..s.staged]);
    const free_root: hotbp.Config = .{ .on = true, .hot = 2, .exact_rows = 0 };
    try t.expectEqual(@as(usize, 0), hotbp.stageSlots(free_root, 3, 8));
    const r = try hotbp.plan(gpa, free_root, 36, w, &hot, &planes, stage[0..0]);
    try t.expectEqual(hotbp.Stats{ .hi = 5, .lo = 6 }, r);
    try t.expectEqualSlices(Plane, &.{ .hi, .lo, .lo, .hi, .hi, .lo, .lo, .hi, .lo, .none, .lo, .hi }, &planes);
    try t.expectEqualSlices(i32, &.{ 0, 5, 6, 8, 1, 5, 7, 8, 2, 9, 3, 8 }, &pick);
}

test "HotBP: a window of only exact rows reads hi and still stages its cold experts" {
    const gpa = t.allocator;
    var pick = [_]i32{ 0, 5, 6, 8, 1, 5, 7, 8, 2, 9, 3, 8 };
    var wts = [_]f32{ 0.5, 0.3, 0.2, 1, 0.6, 0.3, 0.1, 1, 0.7, 0, 0.3, 1 };
    var hot = try bits(gpa, 8, &.{ 0, 1 });
    defer hot.deinit(gpa);
    const cases = [_]struct { rows: usize, exact: u32, hi: u32, stage: []const i32 }{
        .{ .rows = 1, .exact = 1, .hi = 4, .stage = &.{ 5, 6 } },
        .{ .rows = 2, .exact = 2, .hi = 8, .stage = &.{ 5, 6, 7 } },
        .{ .rows = 1, .exact = 3, .hi = 4, .stage = &.{ 5, 6 } },
        .{ .rows = 3, .exact = 3, .hi = 11, .stage = &.{ 2, 3, 5, 6, 7 } },
        .{ .rows = 3, .exact = 5, .hi = 11, .stage = &.{ 2, 3, 5, 6, 7 } },
    };
    for (cases) |c| for ([_]u32{ 2, 36 }) |layer| {
        const w: coal4.Window = .{ .pick = pick[0 .. c.rows * 4], .wts = wts[0 .. c.rows * 4], .rows = c.rows, .k = 3, .slots = 4, .experts = 8 };
        const cfg: hotbp.Config = .{ .on = true, .hot = 2, .exact_rows = c.exact };
        var planes: [12]Plane = undefined;
        var stage: [6]i32 = @splat(-7);
        const s = try hotbp.plan(gpa, cfg, layer, w, &hot, planes[0 .. c.rows * 4], stage[0..hotbp.stageSlots(cfg, 3, 8)]);
        try t.expectEqual(hotbp.Stats{ .hi = c.hi, .staged = @intCast(c.stage.len) }, s);
        for (w.pick, planes[0 .. c.rows * 4]) |p, q| try t.expectEqual(if (p == w.drop()) Plane.none else Plane.hi, q);
        try t.expectEqualSlices(i32, c.stage, stage[0..s.staged]);
        try expectRule(gpa, cfg, w, &hot, planes[0 .. c.rows * 4], &stage, s);
    };
    try t.expectEqualSlices(i32, &.{ 0, 5, 6, 8, 1, 5, 7, 8, 2, 9, 3, 8 }, &pick);
}

/// The rule restated: exact rows and hot or root-read experts read hi, other draft slots lo; stage cold root ids.
fn expectRule(gpa: std.mem.Allocator, cfg: hotbp.Config, w: coal4.Window, hot: *const Bits, planes: []const Plane, stage: []const i32, s: hotbp.Stats) !void {
    var root = try Bits.initEmpty(gpa, w.experts);
    defer root.deinit(gpa);
    for (0..@min(cfg.exact_rows, w.rows)) |r| for (w.pick[r * w.slots ..][0..w.k]) |p| if (p != w.drop()) root.set(@intCast(p));
    var want: hotbp.Stats = .{};
    for (0..w.rows) |r| for (0..w.slots) |c| {
        const i = r * w.slots + c;
        const p = w.pick[i];
        const plane: Plane = if (p == w.drop()) .none else if (c >= w.k or r < cfg.exact_rows) .hi else blk: {
            const e: usize = @intCast(p);
            break :blk if (hot.isSet(e) or root.isSet(e)) .hi else .lo;
        };
        try t.expectEqual(plane, planes[i]);
        want.hi += @intFromBool(plane == .hi);
        want.lo += @intFromBool(plane == .lo);
    };
    var it = root.iterator(.{});
    while (it.next()) |e| if (!hot.isSet(e)) {
        try t.expectEqual(@as(i32, @intCast(e)), stage[want.staged]);
        want.staged += 1;
    };
    try t.expect(want.staged <= hotbp.stageSlots(cfg, w.k, w.experts));
    try t.expectEqual(want, s);
}

test "HotBP: random windows keep exact rows hi, read cold unshared draft slots lo, and stage the root's cold experts" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x7504_4);
    const random = prng.random();
    for (0..400) |_| {
        const rows = 1 + random.uintLessThan(usize, 16);
        const w = try window(gpa, random, rows, 12 + random.uintLessThan(usize, experts - 11));
        defer free(gpa, w);
        for (w.pick, w.wts, 0..) |*p, *x, i| if (i % slots < k and random.uintLessThan(u8, 8) == 0) {
            p.* = w.drop();
            x.* = 0;
        };
        const before = try copy(gpa, w);
        defer free(gpa, before);
        const cfg: hotbp.Config = .{ .on = true, .hot = random.uintLessThan(u32, experts), .exact_rows = random.uintLessThan(u32, 5) };
        var hot = try randomHot(gpa, random, experts, cfg.hot);
        defer hot.deinit(gpa);
        const planes = try gpa.alloc(Plane, w.pick.len);
        defer gpa.free(planes);
        const stage = try gpa.alloc(i32, hotbp.stageSlots(cfg, k, experts));
        defer gpa.free(stage);
        const s = try hotbp.plan(gpa, cfg, 2 + random.uintLessThan(u32, 35), w, &hot, planes, stage);
        try same(before, w);
        try expectRule(gpa, cfg, w, &hot, planes, stage, s);
    }
}

test "HotBP: reversing the draft rows reverses their planes and keeps the staged set" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(41);
    const random = prng.random();
    const cfg: hotbp.Config = .{ .on = true, .hot = 16 };
    var hot = try randomHot(gpa, random, experts, cfg.hot);
    defer hot.deinit(gpa);
    for (0..50) |_| {
        const rows = 3 + random.uintLessThan(usize, 8);
        const w = try window(gpa, random, rows, 48);
        defer free(gpa, w);
        const v = try copy(gpa, w);
        defer free(gpa, v);
        for (1..rows) |r| @memcpy(v.pick[r * slots ..][0..slots], w.pick[(rows - r) * slots ..][0..slots]);
        var a: [10 * slots]Plane = undefined;
        var b: [10 * slots]Plane = undefined;
        var sa: [k]i32 = undefined;
        var sb: [k]i32 = undefined;
        const x = try hotbp.plan(gpa, cfg, 20, w, &hot, a[0 .. rows * slots], &sa);
        const y = try hotbp.plan(gpa, cfg, 20, v, &hot, b[0 .. rows * slots], &sb);
        try t.expectEqual(x, y);
        try t.expectEqualSlices(i32, sa[0..x.staged], sb[0..y.staged]);
        try t.expectEqualSlices(Plane, a[0..slots], b[0..slots]);
        for (1..rows) |r| try t.expectEqualSlices(Plane, a[r * slots ..][0..slots], b[(rows - r) * slots ..][0..slots]);
    }
}

test "HotBP after Coal4: dropped slots read nothing and the rest follow the rule" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(9);
    const random = prng.random();
    const cfg: hotbp.Config = .{ .on = true, .hot = 64 };
    var hot = try randomHot(gpa, random, experts, cfg.hot);
    defer hot.deinit(gpa);
    for (0..100) |_| {
        const w = try window(gpa, random, 2 + random.uintLessThan(usize, 10), 96);
        defer free(gpa, w);
        const c = try coal4.apply(gpa, .{ .on = true }, 12, w);
        const planes = try gpa.alloc(Plane, w.pick.len);
        defer gpa.free(planes);
        var stage: [k]i32 = undefined;
        const s = try hotbp.plan(gpa, cfg, 12, w, &hot, planes, &stage);
        try t.expectEqual(c.dropped, @as(u32, @intCast(std.mem.count(Plane, planes, &.{.none}))));
        try expectRule(gpa, cfg, w, &hot, planes, &stage, s);
    }
}

test "HotBP hot set: most energy first, ties to the lower id, and the share it carries" {
    const gpa = t.allocator;
    const energy = [_]f64{ 5, 1, 5, 3, 0, 3 };
    var h = try hotbp.select(gpa, &energy, 3);
    defer h.deinit(gpa);
    for ([_]bool{ true, false, true, true, false, false }, 0..) |want, i| try t.expectEqual(want, h.isSet(i));
    try t.expectEqual(@as(f64, 13.0 / 17.0), try hotbp.captured(&energy, &h));
    inline for (.{ 0, 6 }) |n| {
        var e = try hotbp.select(gpa, &energy, n);
        defer e.deinit(gpa);
        try t.expectEqual(@as(usize, n), e.count());
    }
    var zero = try hotbp.select(gpa, &.{ 0, 0 }, 1);
    defer zero.deinit(gpa);
    try t.expect(zero.isSet(0) and !zero.isSet(1));
    try t.expectEqual(@as(f64, 0), try hotbp.captured(&.{ 0, 0 }, &zero));
    var prng = std.Random.DefaultPrng.init(3);
    const random = prng.random();
    for (0..100) |_| {
        const n = 1 + random.uintLessThan(usize, experts);
        const en = try gpa.alloc(f64, n);
        defer gpa.free(en);
        for (en) |*e| e.* = @floatFromInt(random.uintLessThan(u32, 20));
        const want = random.uintLessThan(u32, @intCast(n + 1));
        var s = try hotbp.select(gpa, en, want);
        defer s.deinit(gpa);
        try t.expectEqual(@as(usize, want), s.count());
        for (0..n) |a| for (0..n) |b| if (s.isSet(a) and !s.isSet(b))
            try t.expect(en[a] > en[b] or (en[a] == en[b] and a < b));
    }
}

test "HotBP hot set share: finite energies whose sum overflows f64 still give a share in [0, 1]" {
    const gpa = t.allocator;
    const big = [_]f64{ 1e308, 1e308 };
    for ([_][]const usize{ &.{}, &.{0}, &.{1}, &.{ 0, 1 } }, [_]f64{ 0, 0.5, 0.5, 1 }) |ids, want| {
        var h = try bits(gpa, 2, ids);
        defer h.deinit(gpa);
        try t.expectEqual(want, try hotbp.captured(&big, &h));
    }
    const small = [_]f64{ 5, 1, 5, 3, 0, 3 };
    var scaled: [small.len]f64 = undefined;
    for (&scaled, small) |*s, e| s.* = std.math.ldexp(e, 1020);
    var h = try bits(gpa, small.len, &.{ 0, 2, 3 });
    defer h.deinit(gpa);
    try t.expectEqual(try hotbp.captured(&small, &h), try hotbp.captured(&scaled, &h));
    try t.expectEqual(@as(f64, 13.0 / 17.0), try hotbp.captured(&scaled, &h));
    var prng = std.Random.DefaultPrng.init(0x7504_3);
    const random = prng.random();
    for (0..200) |_| {
        const n = 1 + random.uintLessThan(usize, experts);
        const en = try gpa.alloc(f64, n);
        defer gpa.free(en);
        var sel = try Bits.initEmpty(gpa, n);
        defer sel.deinit(gpa);
        var all: f128 = 0;
        var kept: f128 = 0;
        for (en, 0..) |*e, i| {
            e.* = if (random.boolean()) std.math.floatMax(f64) * random.float(f64) else random.float(f64);
            all += e.*;
            if (random.boolean()) {
                sel.set(i);
                kept += e.*;
            }
        }
        const share = try hotbp.captured(en, &sel);
        try t.expect(share >= 0 and share <= 1);
        if (all > 0) try t.expectApproxEqRel(@as(f64, @floatCast(kept / all)), share, 1e-12);
        sel.setRangeValue(.{ .start = 0, .end = n }, true);
        try t.expectEqual(@as(f64, if (all > 0) 1 else 0), try hotbp.captured(en, &sel));
    }
}

test "HotBP hot set refusals: bad energy, too many hot experts, and table sizes" {
    const gpa = t.allocator;
    try t.expectError(error.HotBPEnergy, hotbp.select(gpa, &.{ 1, std.math.nan(f64) }, 1));
    try t.expectError(error.HotBPEnergy, hotbp.select(gpa, &.{ std.math.inf(f64), 1 }, 1));
    try t.expectError(error.HotBPEnergy, hotbp.select(gpa, &.{ 1, -0.5 }, 1));
    try t.expectError(error.HotBPConfig, hotbp.select(gpa, &.{ 1, 2 }, 3));
    try t.expectError(error.HotBPShape, hotbp.select(gpa, &.{}, 0));
    const big: [coal4.max_experts + 1]f64 = @splat(1);
    try t.expectError(error.HotBPShape, hotbp.select(gpa, &big, 1));
    var h = try bits(gpa, 3, &.{0});
    defer h.deinit(gpa);
    try t.expectError(error.HotBPShape, hotbp.captured(&.{ 1, 2 }, &h));
    try t.expectError(error.HotBPEnergy, hotbp.captured(&.{ 1, 2, -1 }, &h));
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 1 });
    try t.expectError(error.OutOfMemory, hotbp.select(failing.allocator(), &.{ 1, 2 }, 1));
}

test "HotBP plan refusals: config, shapes, picks, and an allocation failure that writes no stage" {
    const gpa = t.allocator;
    var pick = [_]i32{ 0, 5, 6, 8, 1, 5, 7, 8 };
    var wts: [8]f32 = @splat(0.25);
    const w: coal4.Window = .{ .pick = &pick, .wts = &wts, .rows = 2, .k = 3, .slots = 4, .experts = 8 };
    var hot = try bits(gpa, 8, &.{ 0, 1 });
    defer hot.deinit(gpa);
    var wide = try bits(gpa, 9, &.{ 0, 1 });
    defer wide.deinit(gpa);
    var planes: [8]Plane = undefined;
    var stage: [3]i32 = @splat(-7);
    const cfg: hotbp.Config = .{ .on = true, .hot = 2 };
    for ([_]hotbp.Config{ .{ .on = true, .hot = 2, .lo_words = 30 }, .{ .on = true, .hot = 2, .lo_words = 136 }, .{ .hot = 2, .first_layer = 9, .last_layer = 8 }, .{ .hot = 2, .stage_depth = 0 } }) |bad|
        try t.expectError(error.HotBPConfig, hotbp.plan(gpa, bad, 4, w, &hot, &planes, &stage));
    try t.expectError(error.HotBPShape, hotbp.plan(gpa, cfg, 4, w, &wide, &planes, &stage));
    try t.expectError(error.HotBPShape, hotbp.plan(gpa, cfg, 4, w, &hot, planes[0..7], &stage));
    try t.expectError(error.HotBPShape, hotbp.plan(gpa, cfg, 4, w, &hot, &planes, stage[0..2]));
    try t.expectError(error.HotBPShape, hotbp.plan(gpa, .{ .on = true, .hot = 3 }, 4, w, &hot, &planes, &stage));
    pick[5] = 1;
    try t.expectError(error.Coal4Pick, hotbp.plan(gpa, cfg, 4, w, &hot, &planes, &stage));
    pick[5] = 5;
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, hotbp.plan(failing.allocator(), cfg, 4, w, &hot, &planes, &stage));
    try t.expectEqualSlices(i32, &.{ -7, -7, -7 }, &stage);
    try t.expectEqualSlices(i32, &.{ 0, 5, 6, 8, 1, 5, 7, 8 }, &pick);
}

/// DeepSeek-V4.1's routed experts on one of two tensor-parallel ranks.
const tp2: hotbp.Geometry = .{ .hidden = 5120, .width = 2304, .experts = experts, .k = k, .world = 2 };
const three: [hotbp.projections]u16 = @splat(48);
const two: [hotbp.projections]u16 = @splat(32);

test "HotBP geometry: an expert's bytes at its pack widths, whole and on a rank, and the cold plane's" {
    var whole = tp2;
    whole.world = 1;
    try t.expectEqual(@as(u64, 13315584), try whole.expertBytes(three));
    try t.expectEqual(@as(u64, 8891904), try whole.expertBytes(two));
    try t.expectEqual(@as(u64, 6673152), try tp2.expertBytes(three));
    try t.expectEqual(@as(u64, 4461312), try tp2.expertBytes(two));
    // core/exl3_layout.zig's rank-1 down part at 3 bits: trellis 72 * 320 * 96, suh 2 * 1152, svh 2 * 5120.
    try t.expectEqual(@as(u64, 72 * 320 * 96 + 2 * 1152 + 2 * 5120), (try tp2.expertBytes(three)) / 3);
    const cfg: hotbp.Config = .{ .on = true };
    try t.expectEqual(try tp2.expertBytes(two), try tp2.loBytes(cfg, three));
    try t.expectEqual(try tp2.expertBytes(.{ 16, 32, 24 }), try tp2.loBytes(cfg, .{ 16, 64, 24 }));
    try t.expectEqual(@as(u16, 16), hotbp.loWords(cfg, 16));
    for ([_]hotbp.Geometry{
        .{ .hidden = 5120, .width = 2304, .experts = experts, .k = k, .world = 4 },
        .{ .hidden = 5120, .width = 2304, .experts = experts, .k = k, .world = 0 },
        .{ .hidden = 5121, .width = 2304, .experts = experts, .k = k },
        .{ .hidden = 5120, .width = 2300, .experts = experts, .k = k },
        .{ .hidden = 5120, .width = 2304, .experts = 0, .k = k },
        .{ .hidden = 5120, .width = 2304, .experts = coal4.max_experts + 1, .k = k },
        .{ .hidden = 5120, .width = 2304, .experts = 4, .k = 6 },
        .{ .hidden = 5120, .width = 2304, .experts = experts, .k = coal4.max_topk + 1 },
        .{ .hidden = 0xFFFF_FFF0, .width = 0xFFFF_FF80, .experts = experts, .k = k },
    }) |g| try t.expectError(error.HotBPShape, g.expertBytes(three));
    for ([_]u16{ 8, 30, 136 }) |bad| try t.expectError(error.HotBPShape, tp2.expertBytes(.{ 48, bad, 48 }));
}

test "HotBP geometry: a single rank's width must still fall on 128-value blocks" {
    const gpa = t.allocator;
    for ([_]hotbp.Geometry{
        .{ .hidden = 128, .width = 48, .experts = 1, .k = 1 },
        .{ .hidden = 5120, .width = 2320, .experts = experts, .k = k },
        .{ .hidden = 5120, .width = 2240, .experts = experts, .k = k, .world = 1 },
        .{ .hidden = 5120, .width = 1 << 31, .experts = experts, .k = k, .world = 1 << 25 },
    }) |g| {
        try t.expectError(error.HotBPShape, g.check());
        try t.expectError(error.HotBPShape, g.expertBytes(three));
        const widths = try gpa.alloc([hotbp.projections]u16, g.experts);
        defer gpa.free(widths);
        @memset(widths, three);
        try t.expectError(error.HotBPShape, hotbp.charge(.{}, g, &pack(widths, null)));
    }
    const one: hotbp.Geometry = .{ .hidden = 128, .width = 128, .experts = 1, .k = 1 };
    try t.expectEqual(@as(u64, 3 * (8 * 8 * 96 + 2 * 256)), try one.expertBytes(three));
}

/// A 40-layer pack at one width a projection, with every interior layer's hot set `hot` (or none).
fn pack(widths: []const [hotbp.projections]u16, hot: ?*const Bits) [layers]hotbp.Layer {
    var out: [layers]hotbp.Layer = undefined;
    for (&out) |*l| l.* = .{ .hi = widths, .hot = hot };
    return out;
}

test "HotBP charge: off charges the pack as stored, on reclaims the cold plane less a staging pool" {
    const gpa = t.allocator;
    const widths: [experts][hotbp.projections]u16 = @splat(three);
    var hot = try bits(gpa, experts, &.{});
    defer hot.deinit(gpa);
    hot.setRangeValue(.{ .start = 0, .end = 64 }, true);
    const off = try hotbp.charge(.{}, tp2, &pack(&widths, null));
    try t.expectEqual(hotbp.Charge{ .hi = 102499614720, .uniform = 102499614720 }, off);
    try t.expectEqual(@as(u64, 0), off.reclaimed());
    const on = try hotbp.charge(.{ .on = true }, tp2, &pack(&widths, &hot));
    try t.expectEqual(hotbp.Charge{ .hi = 27760312320, .lo = 49966694400, .stage = 80077824, .uniform = 102499614720 }, on);
    try t.expectEqual(@as(u64, 77807084544), on.total());
    try t.expectEqual(@as(u64, 24692530176), on.reclaimed());
    try t.expectEqual(on, try hotbp.admit(.{ .on = true }, tp2, &pack(&widths, &hot), on.total()));
    try t.expectError(error.HotBPBudget, hotbp.admit(.{ .on = true }, tp2, &pack(&widths, &hot), on.total() - 1));
    try t.expectError(error.HotBPBudget, hotbp.admit(.{}, tp2, &pack(&widths, null), off.total() - 1));
    try t.expectEqual(off, try hotbp.charge(.{ .on = true, .hot = experts }, tp2, &pack(&widths, null)));
    try t.expectEqual(off, try hotbp.charge(.{ .on = true, .first_layer = 50, .last_layer = 60 }, tp2, &pack(&widths, null)));
}

test "HotBP charge: a mixed pack keeps narrower projections, and the widest cold expert sizes the stage" {
    const gpa = t.allocator;
    var widths: [experts][hotbp.projections]u16 = @splat(three);
    widths[100] = two;
    widths[200] = .{ 64, 64, 64 };
    var hot = try bits(gpa, experts, &.{});
    defer hot.deinit(gpa);
    hot.setRangeValue(.{ .start = 0, .end = 64 }, true);
    const cfg: hotbp.Config = .{ .on = true, .first_layer = 2, .last_layer = 2, .exact_rows = 2, .stage_depth = 1 };
    const c = try hotbp.charge(cfg, tp2, &pack(&widths, &hot));
    const b3 = try tp2.expertBytes(three);
    const b2 = try tp2.expertBytes(two);
    const b4 = try tp2.expertBytes(.{ 64, 64, 64 });
    try t.expectEqual(39 * (382 * b3 + b2 + b4) + 64 * b3, c.hi);
    try t.expectEqual(320 * b2, c.lo);
    try t.expectEqual(12 * b4, c.stage);
    try t.expectEqual(40 * (382 * b3 + b2 + b4), c.uniform);
}

test "HotBP charge refusals: missing or misshapen hot sets, layer widths, config, and overflow" {
    const gpa = t.allocator;
    const widths: [experts][hotbp.projections]u16 = @splat(three);
    var hot = try bits(gpa, experts, &.{ 1, 2 });
    defer hot.deinit(gpa);
    var short = try bits(gpa, experts - 1, &.{});
    defer short.deinit(gpa);
    try t.expectError(error.HotBPShape, hotbp.charge(.{ .on = true }, tp2, &pack(&widths, null)));
    try t.expectError(error.HotBPShape, hotbp.charge(.{ .on = true }, tp2, &pack(&widths, &hot)));
    try t.expectError(error.HotBPShape, hotbp.charge(.{ .on = true, .hot = 0 }, tp2, &pack(&widths, &short)));
    try t.expectError(error.HotBPShape, hotbp.charge(.{}, tp2, &pack(widths[1..], null)));
    try t.expectError(error.HotBPConfig, hotbp.charge(.{ .lo_words = 20 }, tp2, &pack(&widths, null)));
    try t.expectError(error.HotBPConfig, hotbp.charge(.{ .stage_depth = 0 }, tp2, &pack(&widths, null)));
    const max: hotbp.Geometry = .{ .hidden = 1 << 31, .width = 1 << 31, .experts = coal4.max_experts, .k = k };
    const wide: [coal4.max_experts][hotbp.projections]u16 = @splat(.{ 128, 128, 128 });
    try t.expectError(error.HotBPShape, hotbp.charge(.{}, max, &pack(&wide, null)));
}
