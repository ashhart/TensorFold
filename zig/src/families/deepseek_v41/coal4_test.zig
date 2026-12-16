//! Coal4's contract: off is byte-identical, the free-ride rule, and the grouped scatter equal to per-row routing.
const std = @import("std");
const coal4 = @import("coal4.zig");
const t = std.testing;

/// DeepSeek-V4.1's routing shape: 6 of 384 routed experts and the shared one; a 40-layer target.
const k = 6;
const slots = k + 1;
const experts = 384;
const layers = 40;

/// A window of `rows` router rows: distinct routed ids drawn from `pool` experts, softmax-like weights, shared last.
fn window(gpa: std.mem.Allocator, random: std.Random, rows: usize, pool: usize) !coal4.Window {
    const pick = try gpa.alloc(i32, rows * slots);
    const wts = try gpa.alloc(f32, rows * slots);
    for (0..rows) |r| {
        const row = pick[r * slots ..][0..slots];
        var t_: usize = 0;
        while (t_ < k) {
            const e: i32 = @intCast(random.uintLessThan(usize, pool));
            if (std.mem.indexOfScalar(i32, row[0..t_], e) != null) continue;
            row[t_] = e;
            wts[r * slots + t_] = 1.5 * (random.float(f32) + 0.01) / @as(f32, @floatFromInt(t_ + 1));
            t_ += 1;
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

const on: coal4.Config = .{ .on = true };

test "Coal4: off by default, and off, outside layers 2..36, one row, or no tail, every byte stays" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(7504);
    const w = try window(gpa, prng.random(), 4, 24);
    defer free(gpa, w);
    const cases = [_]struct { cfg: coal4.Config, layer: u32 }{
        .{ .cfg = .{}, .layer = 10 },
        .{ .cfg = .{ .on = false, .exact_rows = 0 }, .layer = 10 },
        .{ .cfg = on, .layer = 0 },
        .{ .cfg = on, .layer = 1 },
        .{ .cfg = on, .layer = 37 },
        .{ .cfg = on, .layer = 38 },
        .{ .cfg = on, .layer = 39 },
        .{ .cfg = .{ .on = true, .mandatory = k }, .layer = 10 },
        .{ .cfg = .{ .on = true, .exact_rows = 4 }, .layer = 10 },
    };
    for (cases) |case| {
        const c = try copy(gpa, w);
        defer free(gpa, c);
        try t.expectEqual(coal4.Stats{}, try coal4.apply(gpa, case.cfg, case.layer, c));
        try same(w, c);
    }
    const one = try window(gpa, prng.random(), 1, 24);
    defer free(gpa, one);
    const before = try copy(gpa, one);
    defer free(gpa, before);
    try t.expectEqual(coal4.Stats{}, try coal4.apply(gpa, .{ .on = true, .exact_rows = 0 }, 10, one));
    try same(before, one);
    // The default config spans the interior layers only.
    for (0..layers) |layer| try t.expectEqual(layer >= 2 and layer <= 36, coal4.applies(on, @intCast(layer), w));
}

test "Coal4: tails ride on an expert another row reads and drop otherwise, unscaled, in a worked window" {
    const gpa = t.allocator;
    // Root row 0 stays exact; rows 1 and 2 keep 4 slots and their tails ride or drop.
    var pick = [_]i32{
        10, 11, 12, 13, 14, 15, experts,
        20, 21, 22, 23, 15, 30, experts,
        10, 24, 25, 26, 20, 31, experts,
    };
    var wts: [3 * slots]f32 = undefined;
    for (&wts, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i + 1)) / 8.0;
    const w: coal4.Window = .{ .pick = &pick, .wts = &wts, .rows = 3, .k = k, .slots = slots, .experts = experts };
    const want_w = wts;
    const stats = try coal4.apply(gpa, on, 5, w);
    // Row 1: 15 rides (root reads it), 30 drops. Row 2: 20 rides (row 1's mandatory), 31 drops.
    const drop = w.drop();
    try t.expectEqualSlices(i32, &.{ 10, 11, 12, 13, 14, 15, experts, 20, 21, 22, 23, 15, drop, experts, 10, 24, 25, 26, 20, drop, experts }, &pick);
    try t.expectEqual(coal4.Stats{ .rode = 2, .dropped = 2 }, stats);
    for (wts, want_w, 0..) |got, want, i| try t.expectEqual(if (i == 12 or i == 19) 0.0 else want, got);
    // With every row coalesced the root's tail drops too: no row's mandatory slots read 14, 15 or 30; 20 still rides.
    var pick2 = [_]i32{
        10, 11, 12, 13, 14, 15, experts,
        20, 21, 22, 23, 15, 30, experts,
        10, 24, 25, 26, 20, 14, experts,
    };
    const w2: coal4.Window = .{ .pick = &pick2, .wts = &wts, .rows = 3, .k = k, .slots = slots, .experts = experts };
    _ = try coal4.apply(gpa, .{ .on = true, .exact_rows = 0 }, 5, w2);
    try t.expectEqualSlices(i32, &.{ 10, 11, 12, 13, drop, drop, experts, 20, 21, 22, 23, drop, drop, experts, 10, 24, 25, 26, 20, drop, experts }, &pick2);
}

/// Every expert the window reads anyway: each row's mandatory slots, and the exact rows' whole rows.
fn activeSet(cfg: coal4.Config, w: coal4.Window) std.StaticBitSet(experts) {
    var a: std.StaticBitSet(experts) = .empty;
    for (0..w.rows) |r| {
        const keep = if (r < cfg.exact_rows) w.k else cfg.mandatory;
        for (w.pick[r * slots ..][0..keep]) |p| if (p != w.drop()) a.set(@intCast(p));
    }
    return a;
}

fn unique(w: coal4.Window) usize {
    var a: std.StaticBitSet(experts + 2) = .empty;
    for (w.pick) |p| if (p < experts) a.set(@intCast(p));
    return a.count();
}

test "Coal4: random windows keep mandatory, shared, exact-row and active slots and only ever drop the rest" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(8082);
    const random = prng.random();
    var dropped_any = false;
    var rode_any = false;
    for (0..400) |case| {
        const rows = 2 + case % 15;
        const w = try window(gpa, random, rows, 8 + case % 60);
        defer free(gpa, w);
        // A slot an earlier prune dropped stays dropped and weighs 0.
        if (case % 5 == 0) {
            w.pick[slots + k - 1] = w.drop();
            w.wts[slots + k - 1] = 0.0;
        }
        const cfg: coal4.Config = .{ .on = true, .mandatory = @intCast(1 + case % 5), .exact_rows = @intCast(case % 3) };
        const before = try copy(gpa, w);
        defer free(gpa, before);
        const active = activeSet(cfg, before);
        const stats = try coal4.apply(gpa, cfg, 20, w);
        var rode: u32 = 0;
        var dropped: u32 = 0;
        for (0..rows) |r| for (0..slots) |s| {
            const i = r * slots + s;
            const tail = r >= cfg.exact_rows and s >= cfg.mandatory and s < k and before.pick[i] != before.drop();
            if (!tail) {
                try t.expectEqual(before.pick[i], w.pick[i]);
                try t.expectEqual(@as(u32, @bitCast(before.wts[i])), @as(u32, @bitCast(w.wts[i])));
            } else if (active.isSet(@intCast(before.pick[i]))) {
                try t.expectEqual(before.pick[i], w.pick[i]);
                try t.expectEqual(@as(u32, @bitCast(before.wts[i])), @as(u32, @bitCast(w.wts[i])));
                rode += 1;
            } else {
                try t.expectEqual(w.drop(), w.pick[i]);
                try t.expectEqual(@as(f32, 0.0), w.wts[i]);
                dropped += 1;
            }
        };
        try t.expectEqual(coal4.Stats{ .rode = rode, .dropped = dropped }, stats);
        try t.expect(unique(w) <= unique(before));
        // Every expert still read was already active, or belongs to a mandatory or exact slot: nothing new is read.
        try coal4.check(w);
        dropped_any = dropped_any or dropped > 0;
        rode_any = rode_any or rode > 0;
    }
    try t.expect(dropped_any and rode_any);
}

test "Coal4: with no exact rows the decision for each slot does not depend on the order of the rows" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(37);
    const random = prng.random();
    const cfg: coal4.Config = .{ .on = true, .exact_rows = 0 };
    for (0..100) |case| {
        const rows = 2 + case % 8;
        const w = try window(gpa, random, rows, 20);
        defer free(gpa, w);
        const rev = try copy(gpa, w);
        defer free(gpa, rev);
        for (0..rows) |r| {
            @memcpy(rev.pick[r * slots ..][0..slots], w.pick[(rows - 1 - r) * slots ..][0..slots]);
            @memcpy(rev.wts[r * slots ..][0..slots], w.wts[(rows - 1 - r) * slots ..][0..slots]);
        }
        _ = try coal4.apply(gpa, cfg, 3, w);
        _ = try coal4.apply(gpa, cfg, 3, rev);
        for (0..rows) |r| {
            try t.expectEqualSlices(i32, w.pick[(rows - 1 - r) * slots ..][0..slots], rev.pick[r * slots ..][0..slots]);
            const a = std.mem.sliceAsBytes(w.wts[(rows - 1 - r) * slots ..][0..slots]);
            try t.expectEqualSlices(u8, a, std.mem.sliceAsBytes(rev.wts[r * slots ..][0..slots]));
        }
    }
}

const width = 8;

/// A stand-in expert: any deterministic function of (expert, row input) serves, as both paths call it alike.
fn expert(e: i32, x: *const [width]f32) [width]f32 {
    var y: [width]f32 = undefined;
    const f: f32 = @floatFromInt(e + 1);
    for (&y, x, 0..) |*o, v, j| o.* = v * (f / 7.0) + @as(f32, @floatFromInt(j)) / f;
    return y;
}

/// Per-row routing: each row adds its kept slots' weighted expert outputs in slot order, skipping dropped slots.
fn direct(w: coal4.Window, xs: []const [width]f32, out: [][width]f32) void {
    for (0..w.rows) |r| {
        var acc: [width]f32 = @splat(0.0);
        for (0..w.slots) |s| {
            const p = w.pick[r * w.slots + s];
            if (p < 0 or p > w.experts) continue;
            const y = expert(p, &xs[r]);
            for (&acc, y) |*a, v| a.* += w.wts[r * w.slots + s] * v;
        }
        out[r] = acc;
    }
}

/// The kernels' way: run each grouped expert over its members into per-slot outputs, then the same combine.
fn grouped(gpa: std.mem.Allocator, w: coal4.Window, xs: []const [width]f32, out: [][width]f32) !void {
    const g = try coal4.group(gpa, w.pick, w.slots, w.experts + 1);
    defer g.deinit(gpa);
    const y = try gpa.alloc([width]f32, w.rows * w.slots);
    defer gpa.free(y);
    for (y) |*v| v.* = @splat(std.math.nan(f32)); // an unwritten slot poisons any combine that reads it
    for (g.ids, 0..) |e, i| for (g.of(i)) |m| {
        const row: usize = @intCast(@divTrunc(m, 32));
        const s: usize = @intCast(@mod(m, 32));
        y[row * w.slots + s] = expert(e, &xs[row]);
    };
    for (0..w.rows) |r| {
        var acc: [width]f32 = @splat(0.0);
        for (0..w.slots) |s| {
            const p = w.pick[r * w.slots + s];
            if (p < 0 or p > w.experts) continue;
            for (&acc, y[r * w.slots + s]) |*a, v| a.* += w.wts[r * w.slots + s] * v;
        }
        out[r] = acc;
    }
}

fn bits(rows: []const [width]f32) []const u8 {
    return std.mem.sliceAsBytes(rows);
}

test "Coal4: the grouped scatter equals per-row routing bit for bit, exact or coalesced, and exact rows keep their bits" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(1017);
    const random = prng.random();
    for (0..200) |case| {
        const rows = 2 + case % 15;
        const exact = try window(gpa, random, rows, 10 + case % 40);
        defer free(gpa, exact);
        const xs = try gpa.alloc([width]f32, rows);
        defer gpa.free(xs);
        for (xs) |*x| for (x) |*v| {
            v.* = (random.float(f32) - 0.5) * 64.0;
        };
        const coal = try copy(gpa, exact);
        defer free(gpa, coal);
        const cfg: coal4.Config = .{ .on = true, .exact_rows = @intCast(case % 3) };
        _ = try coal4.apply(gpa, cfg, 12, coal);
        const a = try gpa.alloc([width]f32, rows);
        defer gpa.free(a);
        const b = try gpa.alloc([width]f32, rows);
        defer gpa.free(b);
        for ([_]coal4.Window{ exact, coal }) |w| {
            direct(w, xs, a);
            try grouped(gpa, w, xs, b);
            try t.expectEqualSlices(u8, bits(a), bits(b));
        }
        // The exact rows (the committed root by default) compute the same bits as exact routing.
        direct(exact, xs, a);
        direct(coal, xs, b);
        const keep: usize = @min(cfg.exact_rows, rows);
        try t.expectEqualSlices(u8, bits(a[0..keep]), bits(b[0..keep]));
    }
}

test "Coal4 group oracle: ascending distinct ids below the table, members in flat order, dropped slots left out" {
    const gpa = t.allocator;
    const drop: i32 = experts + 1;
    const pick = [_]i32{
        7, 3, 9, drop, 1,    2, experts,
        3, 7, 5, 1,    drop, 8, experts,
    };
    const g = try coal4.group(gpa, &pick, slots, experts + 1);
    defer g.deinit(gpa);
    try t.expectEqualSlices(i32, &.{ 1, 2, 3, 5, 7, 8, 9, experts }, g.ids);
    try t.expectEqualSlices(i32, &.{ 4, 32 + 3 }, g.of(0));
    try t.expectEqualSlices(i32, &.{ 1, 32 + 0 }, g.of(2));
    try t.expectEqualSlices(i32, &.{ 0, 32 + 1 }, g.of(4));
    try t.expectEqualSlices(i32, &.{ 6, 32 + 6 }, g.of(7));
    try t.expectEqual(@as(usize, 12), g.members.len);
}

test "Coal4 refuses a window the router could not have written, by shape and by pick" {
    const gpa = t.allocator;
    var pick = [_]i32{ 1, 2, 3, 4, 5, 6, experts };
    var wts: [slots]f32 = @splat(0.25);
    const good: coal4.Window = .{ .pick = &pick, .wts = &wts, .rows = 1, .k = k, .slots = slots, .experts = experts };
    try coal4.check(good);
    var bad = good;
    bad.slots = k + 2;
    try t.expectError(error.Coal4Shape, coal4.apply(gpa, on, 4, bad));
    bad = good;
    bad.k = coal4.max_topk + 1;
    try t.expectError(error.Coal4Shape, coal4.check(bad));
    bad = good;
    bad.rows = 2;
    try t.expectError(error.Coal4Shape, coal4.check(bad));
    bad = good;
    bad.experts = coal4.max_experts + 1;
    try t.expectError(error.Coal4Shape, coal4.check(bad));
    for ([_][2]i32{ .{ 0, -1 }, .{ 0, experts }, .{ 1, 1 }, .{ 6, 5 } }) |plant| {
        var p = pick;
        p[@intCast(plant[0])] = plant[1];
        bad = good;
        bad.pick = &p;
        try t.expectError(error.Coal4Pick, coal4.apply(gpa, on, 4, bad));
    }
    try t.expectError(error.Coal4Shape, coal4.group(gpa, &pick, 0, experts + 1));
    try t.expectError(error.Coal4Shape, coal4.group(gpa, &pick, 33, experts + 1));
}

test "Coal4: an allocation failure leaves the window untouched" {
    var prng = std.Random.DefaultPrng.init(4);
    const w = try window(t.allocator, prng.random(), 5, 16);
    defer free(t.allocator, w);
    const before = try copy(t.allocator, w);
    defer free(t.allocator, before);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, coal4.apply(failing.allocator(), on, 4, w));
    try same(before, w);
}

test "Coal4 960-B1: member codes fit i32 through max_rows rows, and one row more does not" {
    try t.expectEqual(@as(usize, 67_108_864), coal4.max_rows);
    const last: i64 = @as(i64, @intCast(coal4.max_rows - 1)) * coal4.max_slots + (coal4.max_slots - 1);
    try t.expectEqual(@as(i64, std.math.maxInt(i32)), last);
    try t.expect(coal4.rowsFit(0) and coal4.rowsFit(coal4.max_rows));
    try t.expect(!coal4.rowsFit(coal4.max_rows + 1));
}

test "Coal4 960-B1: group refuses rows past max_rows before allocating or reading a pick" {
    // a long slice over one word: group's shape checks read only its length, so no pick is touched
    var word = [_]i32{0};
    const many: [*]const i32 = &word;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const past = many[0 .. (coal4.max_rows + 1) * slots];
    try t.expectError(error.Coal4Shape, coal4.group(failing.allocator(), past, slots, experts + 1));
    // max_rows rows pass the bound: the first allocation is the next step, and it fails here by design
    const fit = many[0 .. coal4.max_rows * slots];
    try t.expectError(error.OutOfMemory, coal4.group(failing.allocator(), fit, slots, experts + 1));
}
