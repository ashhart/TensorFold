//! Host unit tests for FITQ CUDA segment planning, layout sizing, and narrow/spread rules.
const std = @import("std");
const host = @import("fitq_plan.zig");

const Code = host.Code;
const Seg = host.Seg;

fn blankSeg(n: u32, k: u32) Seg {
    return .{
        .w = 0,
        .kt = @intCast((k + 63) / 64),
        .kts = 0,
        .nks = 0,
        .n = @intCast(n),
        .n128 = @intCast(host.rows128(n)),
        .ntok = 0,
        .tok_in = 0,
        .xq = 0,
        .ldx = 0,
        .xamax = 0,
        .xsum = 0,
        .acc = 0,
        .cnt = 0,
        .out = 0,
        .ldo = 0,
        .srow = 0,
        .osign = 0,
        .bo = 1,
        .g = 0,
        .c = 0,
        .unit0 = 0,
        .units = 0,
        .b0 = 0,
    };
}

test "fitq plan: only the eight FITQ codes exist, with canonical ids 0..7" {
    try std.testing.expectEqual(@as(usize, 8), std.enums.values(Code).len);
    try std.testing.expectEqual(@as(u8, 0), @backingInt(Code.t2));
    try std.testing.expectEqual(@as(u8, 1), @backingInt(Code.t2p5));
    try std.testing.expectEqual(@as(u8, 2), @backingInt(Code.t3));
    try std.testing.expectEqual(@as(u8, 3), @backingInt(Code.t3p5));
    try std.testing.expectEqual(@as(u8, 4), @backingInt(Code.t4));
    try std.testing.expectEqual(@as(u8, 5), @backingInt(Code.t5));
    try std.testing.expectEqual(@as(u8, 6), @backingInt(Code.t6));
    try std.testing.expectEqual(@as(u8, 7), @backingInt(Code.plain8));
    try std.testing.expectEqual(@as(?Code, .t4), Code.parse("t4"));
    try std.testing.expectEqual(@as(?Code, null), Code.parse("plain8"));
    try std.testing.expectEqual(@as(?Code, null), Code.parse("v2_pd0102"));
    try std.testing.expectEqual(@as(?Code, null), Code.parse("plain6"));
}

test "fitq plan: spread producer on long rows at 1-16 rows only" {
    try std.testing.expectEqual(@as(?u32, 8), host.rotSpread(2048, 6144, 1));
    try std.testing.expectEqual(@as(?u32, 8), host.rotSpread(2048, 6144, 16));
    try std.testing.expectEqual(@as(?u32, null), host.rotSpread(2048, 6144, 17));
    try std.testing.expectEqual(@as(?u32, null), host.rotSpread(2048, 4096, 1));
    try std.testing.expectEqual(@as(?u32, 8), host.rotSpread(512, 16384, 16));
    try std.testing.expectEqual(@as(?u32, 8), host.rotSpread(512, 8192, 8));
    try std.testing.expectEqual(@as(?u32, null), host.rotSpread(512, 8192, 9));
    try std.testing.expectEqual(@as(?u32, null), host.rotSpread(512, 4096, 1));
    try std.testing.expectEqual(@as(?u32, null), host.rotSpread(512, 32768, 1));
    try std.testing.expectEqual(@as(u32, 8192), host.rotSpreadShared(2048, 8));
    try std.testing.expectEqual(@as(u32, 2048), host.rotSpreadShared(512, 8));
}

test "fitq plan: kernel-order sizes pad tails to 128 rows and 64 columns" {
    try std.testing.expectEqual(@as(usize, 16 * 32 * 24 * 32 * 4), try host.layout(.t3, 2048, 2048));
    try std.testing.expectEqual(@as(usize, 9 * 17 * 64 * 32 * 4), try host.layout(.plain8, 1040, 1040));
    try std.testing.expectError(error.FitqShape, host.layout(.t4, 1000, 2048));
    try std.testing.expectError(error.FitqShape, host.layout(.t4, 2048, host.max_k + 16));
    try std.testing.expectEqual(@as(usize, 2048 / 16 * 128 * 32 * 4), host.fileBytes(.t4, 2048, 2048));
}

test "fitq plan: splits from (N, K) only, forced splits clamp, units and blocks in table order" {
    var segs = [_]Seg{ blankSeg(2048, 6144), blankSeg(6144, 6144) };
    const p = host.plan(&segs, 108, 0);
    try std.testing.expectEqual(@as(i32, 3), segs[0].nks);
    try std.testing.expectEqual(@as(i32, 32), segs[0].kts);
    try std.testing.expectEqual(@as(i32, 3), segs[1].nks);
    try std.testing.expectEqual(@as(i32, 48), segs[1].unit0);
    try std.testing.expectEqual(@as(i32, 16), segs[1].b0);
    try std.testing.expectEqual(host.Plan{ .units = 48 + 144, .blocks = 64 }, p);
    _ = host.plan(&segs, 108, 4);
    try std.testing.expectEqual(@as(i32, 4), segs[0].nks);
    try std.testing.expectEqual(@as(i32, 24), segs[0].kts);
}

test "fitq plan: 33-64 rows read each weight tile once on launches of >= 1 unit/SM and <= 2 splits" {
    const Case = struct { ns: []const u32, k: u32, once: bool };
    const cases = [_]Case{
        .{ .ns = &.{ 12288, 512, 512, 640 }, .k = 2560, .once = true },
        .{ .ns = &.{ 10240, 6144 }, .k = 2560, .once = true },
        .{ .ns = &.{10240}, .k = 320, .once = true },
        .{ .ns = &.{248320}, .k = 2560, .once = true },
        .{ .ns = &.{2560}, .k = 6144, .once = false },
        .{ .ns = &.{320}, .k = 10240, .once = false },
        .{ .ns = &.{4096}, .k = 16384, .once = false },
    };
    for (cases) |cs| {
        var segs: [4]Seg = undefined;
        for (segs[0..cs.ns.len], cs.ns) |*s, n| s.* = blankSeg(n, cs.k);
        _ = host.plan(segs[0..cs.ns.len], 74, 0);
        try std.testing.expectEqual(cs.once, host.decodesOnceRead(segs[0..cs.ns.len], 74));
    }
    try std.testing.expect(!host.decodesOnceRead(&.{}, 74));
    for (std.enums.values(Code)) |c| {
        const b = host.onceReadShared(c);
        try std.testing.expect(b >= 64 * 128 * 4 + 16 and b <= 48 * 1024 + 16);
    }
    try std.testing.expectEqual(@as(u32, 49168), host.onceReadShared(.plain8));
    try std.testing.expectEqual(@as(u32, 46608), host.onceReadShared(.t2p5));
    try std.testing.expectEqual(@as(u32, 40976), host.onceReadShared(.t6));
}

test "fitq plan: narrow splits keep short matrices whole and split narrow long ones" {
    try std.testing.expect(host.narrowFits(20, 1, 74));
    try std.testing.expect(!host.narrowFits(74, 1, 74));
    try std.testing.expect(!host.narrowFits(20, 2, 74));
    try std.testing.expectEqual(@as(u32, 1), host.narrowSplits(8, 20, 74, .t4));
    try std.testing.expect(host.narrowSplits(96, 20, 74, .t4) >= 2);
    var segs = [_]Seg{blankSeg(2560, 6144)};
    const p = host.planNarrow(&segs, .t4, 74);
    try std.testing.expectEqual(@as(u32, 20), p.blocks);
    try std.testing.expect(p.units >= 40);
}

test "fitq plan: segment validates vsum against code capability and checks alignment" {
    const m: host.Matrix = .{ .code = .t4, .w = 256, .n = 256, .k = 512, .srow = 256, .rot_in = 512, .unit = 0.5, .vsum = 512 };
    const x: host.Rows = .{ .xq = 256, .ldx = 512, .amax = 256, .sum = 256 };
    const o: host.Out = .{ .y = 256, .ldo = 256, .acc = 256, .cnt = 256 };
    const s = try host.segment(m, x, o);
    try std.testing.expectEqual(@as(i32, 8), s.kt);
    try std.testing.expectEqual(Code.t4.centre(), s.c);
    var bad = m;
    bad.code = .t3;
    try std.testing.expectError(error.FitqShape, host.segment(bad, x, o));
    _ = try host.VsTab.of(&.{512});
    try std.testing.expectError(error.FitqShape, host.VsTab.of(&.{0}));
}

test "fitq plan: narrow_wn supports t4/t5/t6 only, scales splits across SMs, and bounds scratch" {
    const t = std.testing;
    for (std.enums.values(Code)) |c| {
        const ok = (c == .t4 or c == .t5 or c == .t6);
        try t.expectEqual(ok, host.wnCode(c));
        if (!ok) try t.expectEqual(@as(usize, 0), host.wnAccBytes(c, 4096, 12288, 170));
    }
    try t.expectEqual(@as(u32, 1), host.wnSplits(64, 0, 170));
    try t.expectEqual(@as(u32, 1), host.wnSplits(64, 32, 0));
    try t.expectEqual(@as(u32, 1), host.wnSplits(4, 32, 170));
    try t.expectEqual(@as(u32, 1), host.wnSplits(64, 1940, 170));
    try t.expectEqual(@as(u32, 16), host.wnSplits(64, 8, 170));
    try t.expectEqual(@as(u32, 16), host.wnSplits(64, 32, 170));
    try t.expectEqual(@as(u32, 21), host.wnSplits(192, 32, 170));
    try t.expectEqual(@as(u32, 6), host.wnSplits(192, 32, 48));
    try t.expectEqual(host.wn_max_splits, host.wnSplits(512, 1, 170));
    try t.expectEqual(host.narrowAccBytes(4096, 21), host.segAccBytes(.t5, 4096, 12288, 170));
    try t.expectEqual(host.accBytes(248320), host.segAccBytes(.t6, 248320, 4096, 170));
    var segs = [_]Seg{ blankSeg(8192, 4096), blankSeg(1024, 4096) };
    const p = host.planWn(&segs, 8);
    try t.expectEqual(host.Plan{ .units = 64 * 8 + 8 * 8, .blocks = 72 }, p);
    try t.expectEqual(@as(i32, 8), segs[0].nks);
    try t.expectEqual(@as(i32, 0), segs[0].unit0);
    try t.expectEqual(@as(i32, 512), segs[0].units);
    try t.expectEqual(@as(i32, 512), segs[1].unit0);
    try t.expectEqual(@as(i32, 64), segs[1].units);
    try t.expectEqual(@as(i32, 64), segs[1].b0);
    var tiny = [_]Seg{blankSeg(256, 128)};
    _ = host.planWn(&tiny, 16);
    try t.expectEqual(@as(i32, 2), tiny[0].nks);
    _ = host.planWn(&tiny, 0);
    try t.expectEqual(@as(i32, 1), tiny[0].nks);
}
