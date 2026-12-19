//! HeadK4 through the lane engine on the CPU twin: K4-exact tables change nothing, a lossy head only proposals.
const std = @import("std");
const lanes = @import("lanes");
const twin = @import("twin.zig");
const ln = @import("lanes.zig");
const dspark = @import("dspark.zig");
const tree = @import("tree.zig");
const headk4 = @import("headk4.zig");
const servedCosts = @import("lanes_test.zig").servedCosts;

const gpa = std.testing.allocator;

const Case = struct { prompt: []const u32, max_new: u32 = 60, sampling: ?lanes.Sampling = null };

const Head = union(enum) { bf16, k4: struct { cfg: headk4.Config = .{ .on = true }, counts: ?[]const u32 = null } };

const Run = struct {
    out: [][]u32,
    drafted: u64,
    accepted: u64,
    rows: u64,
    window_hash: u64,

    fn deinit(r: Run) void {
        for (r.out) |o| gpa.free(o);
        gpa.free(r.out);
    }
};

/// Snaps the drafter's bf16 tables onto K4's grid: power-of-two scales, a ±7 code a group, the diagonal at 7/8.
fn snap(d: *twin.Drafter, group: usize) void {
    for (d.w1) |*x| x.* = if (x.* == 0) 0 else dspark.toBf16(0.875);
    for (0..d.w2.len / group) |g| {
        const xs = d.w2[g * group ..][0..group];
        var amax: f32 = 0.0;
        var at: usize = 0;
        for (xs, 0..) |b, i| if (@abs(dspark.bf16(b)) > amax) {
            amax = @abs(dspark.bf16(b));
            at = i;
        };
        if (amax == 0.0) continue;
        const s = std.math.ldexp(@as(f32, 1.0), @as(i32, @intFromFloat(@ceil(@log2(amax / 7.0)))));
        for (xs) |*x| x.* = dspark.toBf16(std.math.clamp(@round(dspark.bf16(x.*) / s), -7.0, 7.0) * s);
        xs[at] = dspark.toBf16(std.math.copysign(7.0 * s, dspark.bf16(xs[at])));
    }
}

fn run(cases: []const Case, dims: twin.Dims, head: Head, snapped: bool) !Run {
    return runWith(cases, dims, head, snapped, 0);
}

fn runWith(cases: []const Case, dims: twin.Dims, head: Head, snapped: bool, siblings: u32) !Run {
    const t = try twin.Twin.init(gpa, dims, 6);
    defer t.deinit();
    const d = try twin.Drafter.init(gpa, t, 6);
    defer d.deinit();
    if (snapped) snap(d, 32);
    var built: ?headk4.Head = null;
    defer if (built) |h| h.deinit(gpa);
    switch (head) {
        .bf16 => {},
        .k4 => |k| {
            built = (try headk4.build(gpa, k.cfg, d.w1, d.w2, dims.vocab, d.shape.rank, d.cw, k.counts)).?;
            d.head4 = &built.?;
        },
    }
    var c = try servedCosts(gpa);
    defer c.deinit(gpa);
    const x = try ln.Lanes.init(gpa, t.target(), d.pass(), c, .{ .shape = d.shape, .slots = 5, .siblings = siblings });
    defer x.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cfg = try lanes.Config.init(gpa, try x.model(arena.allocator(), 64), 16, 15);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(gpa, &cfg, x.backend(), clock.clock());
    defer e.deinit();
    x.attach(&e);
    const streams = try gpa.alloc(lanes.Stream, cases.len);
    defer gpa.free(streams);
    for (cases, streams) |cs, *s| s.* = try lanes.Stream.init(gpa, .{ .id = "s", .prompt = cs.prompt, .max_new = cs.max_new, .sampling = cs.sampling });
    defer for (streams) |*s| s.deinit(gpa);
    for (streams) |*s| try e.addStream(s);
    while (e.activeCount() > 0) try e.step();
    const out = try gpa.alloc([]u32, cases.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    return .{ .out = out, .drafted = e.drafted, .accepted = e.accepted, .rows = t.rows, .window_hash = t.window_hash };
}

fn expectSerial(cases: []const Case, r: Run, dims: twin.Dims) !void {
    for (cases, r.out) |cs, got| {
        const t = try twin.Twin.init(gpa, dims, 1);
        defer t.deinit();
        const want = try t.serial(0, cs.prompt, cs.max_new, cs.sampling, null);
        defer gpa.free(want);
        try std.testing.expectEqualSlices(u32, want, got);
    }
}

const p1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4 };
const p2 = [_]u32{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5 };
const p3 = [_]u32{ 10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30 };
const hot: lanes.Sampling = .{ .seed = 11, .temperature = 0.8, .top_k = 0, .top_p = 0.9 };
const warm: lanes.Sampling = .{ .seed = 5, .temperature = 1.0, .top_k = 20, .top_p = 0.95, .min_p = 0.02 };
const flat: lanes.Sampling = .{ .seed = 23, .temperature = 2.0 };
const mixed = [_]Case{ .{ .prompt = &p1 }, .{ .prompt = &p2, .sampling = hot }, .{ .prompt = &p3 }, .{ .prompt = &p1, .sampling = warm }, .{ .prompt = &p2, .sampling = flat } };

test "HeadK4 lanes: on K4-exact tables the served-shape scores and confidences are dspark's bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x4b34_1001);
    const rnd = prng.random();
    const vocab = 300;
    const rank = 256;
    const hidden = 40;
    const w1 = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(w1);
    const w2 = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(w2);
    for ([_][]u16{ w1, w2 }) |w| for (0..w.len / 32) |g| {
        const m: f32 = @floatFromInt(2 * rnd.uintLessThan(u32, 16) + 1);
        const s = std.math.ldexp(m, -@as(i32, @intCast(7 + rnd.uintLessThan(u32, 6))));
        for (w[g * 32 ..][0..32]) |*o| o.* = dspark.toBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -7, 7))) * s);
        w[g * 32 + rnd.uintLessThan(usize, 32)] = dspark.toBf16(-7.0 * s);
    };
    const cw = try gpa.alloc(f32, hidden + rank);
    defer gpa.free(cw);
    for (cw) |*c| c.* = rnd.floatNorm(f32) * 0.1;
    const m: dspark.Markov = .{ .w1 = w1, .w2 = w2, .rank = rank, .conf = cw };
    const h = (try headk4.build(gpa, .{ .on = true }, w1, w2, vocab, rank, cw, null)).?;
    defer h.deinit(gpa);
    var ids: [64]i32 = undefined;
    var base: [64]f32 = undefined;
    var z_bf: [64]f32 = undefined;
    var z_k4: [64]f32 = undefined;
    for (0..40) |_| {
        for (&ids, &base) |*id, *b| {
            id.* = if (rnd.uintLessThan(u8, 9) == 0) -1 else @intCast(rnd.uintLessThan(u32, vocab));
            b.* = rnd.floatNorm(f32) * 4.0;
        }
        const prev = rnd.uintLessThan(u32, vocab);
        dspark.markovZ(m, &ids, &base, prev, &z_bf);
        h.markovZ(&ids, &base, prev, &z_k4);
        for (z_bf, z_k4) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        const hp = rnd.floatNorm(f32);
        try std.testing.expectEqual(m.confidenceAfter(hp, hidden, prev), h.confidenceAfter(hp, hidden, prev));
    }
}

test "HeadK4 lanes: on K4-exact twin tables the 4-bit head drafts, accepts and commits as the bf16 head" {
    const dims: twin.Dims = .{};
    const bf = try run(&mixed, dims, .bf16, true);
    defer bf.deinit();
    const q = try run(&mixed, dims, .{ .k4 = .{} }, true);
    defer q.deinit();
    try expectSerial(&mixed, bf, dims);
    for (bf.out, q.out) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    try std.testing.expect(bf.drafted > 0 and bf.accepted > 0);
    try std.testing.expectEqual(bf.drafted, q.drafted);
    try std.testing.expectEqual(bf.accepted, q.accepted);
    try std.testing.expectEqual(bf.rows, q.rows);
    try std.testing.expectEqual(bf.window_hash, q.window_hash);
}

test "HeadK4 lanes: a lossy 4-bit head changes only proposals, and every stream commits the serial tokens" {
    var counts: [48]u32 = @splat(1);
    for ([_][]const u32{ &p1, &p2, &p3 }) |p| for (p) |tok| {
        counts[tok] += 8;
    };
    var differed: usize = 0;
    for ([_]u64{ 1, 2, 3 }) |seed| {
        const dims: twin.Dims = .{ .seed = seed };
        const bf = try run(&mixed, dims, .bf16, false);
        defer bf.deinit();
        try expectSerial(&mixed, bf, dims);
        for ([_]Head{ .{ .k4 = .{} }, .{ .k4 = .{ .counts = &counts } }, .{ .k4 = .{ .cfg = .{ .on = true, .group = 16, .steps = 1 } } } }) |head| {
            const q = try run(&mixed, dims, head, false);
            defer q.deinit();
            try expectSerial(&mixed, q, dims);
            try std.testing.expect(q.accepted > 0);
            differed += @intFromBool(q.window_hash != bf.window_hash or q.drafted != bf.drafted or q.accepted != bf.accepted);
        }
    }
    try std.testing.expect(differed > 0);
}

test "HeadK4 lanes: dspark.Markov with empty bf16 slices routes bias, markovZ, chain and tree through head4" {
    var prng = std.Random.DefaultPrng.init(0x4b34_1002);
    const rnd = prng.random();
    const vocab = 64;
    const rank = 64;
    const hidden = 16;
    const n = 4;
    const c = 12;
    const w1 = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(w1);
    const w2 = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(w2);
    for ([_][]u16{ w1, w2 }) |w| for (0..w.len / 32) |g| {
        const m: f32 = @floatFromInt(2 * rnd.uintLessThan(u32, 16) + 1);
        const s = std.math.ldexp(m, -@as(i32, @intCast(7 + rnd.uintLessThan(u32, 5))));
        for (w[g * 32 ..][0..32]) |*o| o.* = dspark.toBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -7, 7))) * s);
        w[g * 32 + rnd.uintLessThan(usize, 32)] = dspark.toBf16(7.0 * s);
    };
    const cw = try gpa.alloc(f32, hidden + rank);
    defer gpa.free(cw);
    for (cw) |*w| w.* = rnd.floatNorm(f32) * 0.1;
    const h = (try headk4.build(gpa, .{ .on = true }, w1, w2, vocab, rank, cw, null)).?;
    defer h.deinit(gpa);
    const m_bf: dspark.Markov = .{ .w1 = w1, .w2 = w2, .rank = rank, .conf = cw };
    const m_k4: dspark.Markov = .{ .w1 = &.{}, .w2 = &.{}, .rank = rank, .conf = cw, .head4 = &h };
    for (0..16) |prev| for (0..16) |id| {
        const want = m_bf.bias(@intCast(prev), @intCast(id));
        const got = m_k4.bias(@intCast(prev), @intCast(id));
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    };
    var ids: [n * c]i32 = undefined;
    var base: [n * c]f32 = undefined;
    for (&ids, &base) |*id, *b| {
        id.* = if (rnd.uintLessThan(u8, 6) == 0) -1 else @intCast(rnd.uintLessThan(u32, vocab));
        b.* = rnd.floatNorm(f32) * 2.0;
    }
    var hid: [n * hidden]f32 = undefined;
    for (&hid) |*x| x.* = rnd.floatNorm(f32);
    var d_bf: [n]u32 = undefined;
    var d_k4: [n]u32 = undefined;
    var q_bf: [n]f32 = undefined;
    var q_k4: [n]f32 = undefined;
    try dspark.chain(gpa, m_bf, &ids, &base, c, 7, .{ .pos0 = 0 }, &hid, &d_bf, &q_bf);
    try dspark.chain(gpa, m_k4, &ids, &base, c, 7, .{ .pos0 = 0 }, &hid, &d_k4, &q_k4);
    try std.testing.expectEqualSlices(u32, &d_bf, &d_k4);
    for (q_bf, q_k4) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    var t_bf: [n]u32 = undefined;
    var t_k4: [n]u32 = undefined;
    const l_bf = try tree.continuation(gpa, m_bf, &ids, &base, c, 5, n, .{ .pos0 = 0 }, &t_bf);
    const l_k4 = try tree.continuation(gpa, m_k4, &ids, &base, c, 5, n, .{ .pos0 = 0 }, &t_k4);
    try std.testing.expectEqual(l_bf, l_k4);
    try std.testing.expectEqualSlices(u32, t_bf[0..l_bf], t_k4[0..l_k4]);
}

test "HeadK4 lanes: sibling trees match bf16 on K4-exact tables and keep serial commits on lossy tables" {
    const dims: twin.Dims = .{};
    const bf = try runWith(&mixed, dims, .bf16, true, 2);
    defer bf.deinit();
    const q = try runWith(&mixed, dims, .{ .k4 = .{} }, true, 2);
    defer q.deinit();
    try expectSerial(&mixed, bf, dims);
    for (bf.out, q.out) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    try std.testing.expectEqual(bf.drafted, q.drafted);
    try std.testing.expectEqual(bf.accepted, q.accepted);
    try std.testing.expectEqual(bf.rows, q.rows);
    try std.testing.expectEqual(bf.window_hash, q.window_hash);
    const lossy = try runWith(&mixed, .{ .seed = 2 }, .{ .k4 = .{} }, false, 2);
    defer lossy.deinit();
    try expectSerial(&mixed, lossy, .{ .seed = 2 });
    try std.testing.expect(lossy.accepted > 0);
}
