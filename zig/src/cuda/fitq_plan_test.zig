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

test "fitq plan: thirteen FITQ codes exist, with canonical ids 0..12" {
    try std.testing.expectEqual(@as(usize, 13), std.enums.values(Code).len);
    try std.testing.expectEqual(@as(u8, 0), @backingInt(Code.t2));
    try std.testing.expectEqual(@as(u8, 1), @backingInt(Code.t2p5));
    try std.testing.expectEqual(@as(u8, 2), @backingInt(Code.t3));
    try std.testing.expectEqual(@as(u8, 3), @backingInt(Code.t3p5));
    try std.testing.expectEqual(@as(u8, 4), @backingInt(Code.t4));
    try std.testing.expectEqual(@as(u8, 5), @backingInt(Code.t5));
    try std.testing.expectEqual(@as(u8, 6), @backingInt(Code.t6));
    try std.testing.expectEqual(@as(u8, 7), @backingInt(Code.plain8));
    try std.testing.expectEqual(@as(u8, 8), @backingInt(Code.fq2));
    try std.testing.expectEqual(@as(u8, 9), @backingInt(Code.fq2p5));
    try std.testing.expectEqual(@as(u8, 10), @backingInt(Code.fq3));
    try std.testing.expectEqual(@as(u8, 11), @backingInt(Code.fq6));
    try std.testing.expectEqual(@as(u8, 12), @backingInt(Code.fq5p5));
    try std.testing.expectEqual(@as(?Code, .t4), Code.parse("t4"));
    try std.testing.expectEqual(@as(?Code, .fq6), Code.parse("fq6"));
    try std.testing.expectEqual(@as(?Code, .fq5p5), Code.parse("fq5p5"));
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

test "fitq plan: narrow_wn supports t4/t5/t6/fq6 only, scales splits across SMs, and bounds scratch" {
    const t = std.testing;
    for (std.enums.values(Code)) |c| {
        const ok = (c == .t4 or c == .t5 or c == .t6 or c == .fq6);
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

const Code2 = host.Code2;

test "fitq plan v2: all 16 FITQ 2.0 codes, ids 0..15, constants, centres, default units, and parse" {
    const t = std.testing;
    const vals = std.enums.values(Code2);
    try t.expectEqual(@as(usize, 16), vals.len);
    const Want = struct { c: Code2, id: u8, v: u8, l: u8, ks_c: u8, w: u8, fb: u8, nib: u8, sc: u8, d: u8, c256: i32, ub: u32, tail2: bool };
    const want = [_]Want{
        .{ .c = .fq0p5, .id = 0, .v = 16, .l = 32, .ks_c = 8, .w = 4, .fb = 0, .nib = 0, .sc = 1, .d = 0, .c256 = 384, .ub = 0x3F40BFF2, .tail2 = false },
        .{ .c = .fq0p75, .id = 1, .v = 16, .l = 32, .ks_c = 12, .w = 6, .fb = 0, .nib = 0, .sc = 1, .d = 0, .c256 = 256, .ub = 0x3FA43882, .tail2 = true },
        .{ .c = .fq1, .id = 2, .v = 8, .l = 32, .ks_c = 8, .w = 8, .fb = 0, .nib = 1, .sc = 1, .d = 0, .c256 = 1920, .ub = 0x3E56958A, .tail2 = false },
        .{ .c = .fq1p25, .id = 3, .v = 8, .l = 32, .ks_c = 10, .w = 10, .fb = 0, .nib = 2, .sc = 1, .d = 0, .c256 = 3840, .ub = 0x3E18AD25, .tail2 = true },
        .{ .c = .fq1p5, .id = 4, .v = 8, .l = 32, .ks_c = 12, .w = 12, .fb = 0, .nib = 2, .sc = 1, .d = 0, .c256 = 3840, .ub = 0x3E19EED5, .tail2 = false },
        .{ .c = .fq1p75, .id = 5, .v = 4, .l = 32, .ks_c = 7, .w = 14, .fb = 0, .nib = 2, .sc = 1, .d = 0, .c256 = 3840, .ub = 0x3E24ED9B, .tail2 = true },
        .{ .c = .fq2, .id = 6, .v = 4, .l = 32, .ks_c = 8, .w = 16, .fb = 0, .nib = 3, .sc = 1, .d = 0, .c256 = 5760, .ub = 0x3E004030, .tail2 = false },
        .{ .c = .fq2p5, .id = 7, .v = 4, .l = 32, .ks_c = 10, .w = 20, .fb = 0, .nib = 3, .sc = 1, .d = 0, .c256 = 5760, .ub = 0x3E05617A, .tail2 = false },
        .{ .c = .fq3, .id = 8, .v = 4, .l = 32, .ks_c = 8, .w = 24, .fb = 1, .nib = 2, .sc = 1, .d = 8, .c256 = 4864, .ub = 0x3E18A01C, .tail2 = false },
        .{ .c = .fq3p5, .id = 9, .v = 4, .l = 24, .ks_c = 6, .w = 28, .fb = 2, .nib = 2, .sc = 1, .d = 4, .c256 = 5376, .ub = 0x3E14F4B8, .tail2 = false },
        .{ .c = .fq4, .id = 10, .v = 4, .l = 32, .ks_c = 8, .w = 32, .fb = 2, .nib = 3, .sc = 1, .d = 4, .c256 = 7296, .ub = 0x3DF62ACF, .tail2 = false },
        .{ .c = .fq4p5, .id = 11, .v = 4, .l = 32, .ks_c = 10, .w = 36, .fb = 2, .nib = 3, .sc = 1, .d = 4, .c256 = 7296, .ub = 0x3DFCE181, .tail2 = false },
        .{ .c = .fq5, .id = 12, .v = 4, .l = 32, .ks_c = 8, .w = 40, .fb = 3, .nib = 3, .sc = 4, .d = 7, .c256 = 29312, .ub = 0x3D073D59, .tail2 = false },
        .{ .c = .fq5p5, .id = 13, .v = 4, .l = 24, .ks_c = 6, .w = 44, .fb = 4, .nib = 3, .sc = 3, .d = 4, .c256 = 24960, .ub = 0x3D1DDC2B, .tail2 = false },
        .{ .c = .fq6, .id = 14, .v = 4, .l = 32, .ks_c = 8, .w = 48, .fb = 4, .nib = 4, .sc = 3, .d = 4, .c256 = 30720, .ub = 0x3D116618, .tail2 = false },
        .{ .c = .plain8, .id = 15, .v = 0, .l = 0, .ks_c = 0, .w = 64, .fb = 0, .nib = 0, .sc = 1, .d = 0, .c256 = 32768, .ub = 0x3F800000, .tail2 = false },
    };
    for (want) |w| {
        try t.expectEqual(w.id, @backingInt(w.c));
        try t.expectEqual(w.c, try Code2.fromId(w.id));
        const sp = w.c.spec();
        try t.expectEqual(w.v, sp.v);
        try t.expectEqual(w.l, sp.l);
        try t.expectEqual(w.ks_c, sp.ks_c);
        try t.expectEqual(@as(u32, w.w), w.c.words());
        try t.expectEqual(w.fb, sp.f_bits);
        try t.expectEqual(w.nib, sp.n_nibbles);
        try t.expectEqual(w.sc, sp.sc);
        try t.expectEqual(w.d, sp.delta);
        try t.expectEqual(w.c256, w.c.centre256());
        try t.expectEqual(@as(f32, @floatFromInt(w.c256)) / 256.0, w.c.centre());
        try t.expectEqual(w.ub, @as(u32, @bitCast(w.c.defaultUnit())));
        try t.expectEqual(w.tail2, w.c.hasTail2());
        try t.expect(w.c.called(w.c.name()));
        if (w.c != .plain8) {
            try t.expectEqual(@as(?Code2, w.c), Code2.parse(w.c.name()));
        } else {
            try t.expectEqual(@as(?Code2, null), Code2.parse("plain8"));
        }
    }
    for ([_][]const u8{ "", "t2", "t4", "t6", "FQ4", "fq7", "fq0", "fq2p25", "plain6" }) |bad| {
        try t.expectEqual(@as(?Code2, null), Code2.parse(bad));
    }
    for ([_]u32{ 16, 17, 255, 256, std.math.maxInt(u32) }) |bad_id| {
        try t.expectError(error.FitqCode, Code2.fromId(bad_id));
    }
}

test "fitq plan v2: layoutV2, fileBytesV2, sRowBytesV2, and input-major tileIndexV2" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1 * 1 * 4 * 32 * 4), try host.layoutV2(.fq0p5, 16, 16));
    try t.expectEqual(@as(usize, 1 * 1 * 6 * 32 * 4), try host.layoutV2(.fq0p75, 128, 64));
    try t.expectEqual(@as(usize, 2 * 2 * 10 * 32 * 4), try host.layoutV2(.fq1p25, 144, 80));
    try t.expectEqual(@as(usize, 16 * 32 * 14 * 32 * 4), try host.layoutV2(.fq1p75, 2048, 2048));
    try t.expectEqual(try host.layout(.t4, 2048, 6144), try host.layoutV2(.fq4, 2048, 6144));
    try t.expectEqual(try host.layout(.t6, 1040, 1040), try host.layoutV2(.fq6, 1040, 1040));
    try t.expectEqual(try host.layout(.plain8, 1040, 1040), try host.layoutV2(.plain8, 1040, 1040));
    try t.expectEqual(@as(usize, 2048 * 1024), try host.fileBytesV2(.plain8, 2048, 1024));
    try t.expectEqual(@as(usize, (2048 / 16) * (6144 / 16) * 48 * 4), try host.fileBytesV2(.fq6, 2048, 6144));
    try t.expectEqual(@as(usize, (144 / 16) * (80 / 16) * 6 * 4), try host.fileBytesV2(.fq0p75, 144, 80));
    try t.expectEqual(@as(usize, 4 * 2048), try host.sRowBytesV2(2048));
    try t.expectEqual(@as(usize, 4 * 16), try host.sRowBytesV2(16));
    try t.expectEqual(@as(usize, 3 * (128 / 16) + 5), try host.tileIndexV2(128, 256, 5, 3));
    try t.expectEqual(@as(usize, 0), try host.tileIndexV2(128, 256, 0, 0));
    try t.expectEqual(@as(usize, 15 * 8 + 7), try host.tileIndexV2(128, 256, 7, 15));
    try t.expectEqual(@as(usize, (3 * 8 + 5) * 14), try host.tileWordOffsetV2(.fq1p75, 128, 256, 5, 3));
    try t.expectError(error.FitqCode, host.tileWordOffsetV2(.plain8, 128, 256, 0, 0));
}

test "fitq plan v2: fail-closed refusals for bad shapes, overflow, rotations, unit, and fp32 scales" {
    const t = std.testing;
    try t.expectError(error.FitqShape, host.layoutV2(.fq4, 0, 256));
    try t.expectError(error.FitqShape, host.layoutV2(.fq4, 256, 0));
    try t.expectError(error.FitqShape, host.layoutV2(.fq4, 1000, 2048));
    try t.expectError(error.FitqShape, host.layoutV2(.fq4, 2048, 1000));
    try t.expectError(error.FitqShape, host.layoutV2(.fq4, 2048, host.max_k + 16));
    try t.expectError(error.FitqShape, host.fileBytesV2(.fq4, 0, 16));
    try t.expectError(error.FitqShape, host.fileBytesV2(.fq4, 16, 15));
    try t.expectEqual(@as(usize, 0xFFFF_FFF0) * @as(usize, 0xFFFF_FFF0), try host.fileBytesV2(.plain8, 0xFFFF_FFF0, 0xFFFF_FFF0));
    try t.expect(try host.layoutV2(.fq4, 0xFFFF_FFF0, 64) > 0);
    try t.expectError(error.FitqShape, host.batchLayoutV2(.fq4, 256, 512, 0));
    try t.expectEqual(8 * (try host.layoutV2(.fq4, 256, 512)), try host.batchLayoutV2(.fq4, 256, 512, 8));
    try t.expectError(error.FitqOverflow, host.batchLayoutV2(.plain8, 0xFFFF_FFF0, 32768, 0xFFFF_FFFF));
    try t.expectError(error.FitqShape, host.sRowBytesV2(0));
    try t.expectError(error.FitqShape, host.tileIndexV2(128, 256, 8, 0));
    try t.expectError(error.FitqShape, host.tileIndexV2(128, 256, 0, 16));
    try t.expectError(error.FitqShape, host.tileIndexV2(120, 256, 0, 0));
    const ok: host.MatrixV2 = .{
        .code = .fq6,
        .w = 256,
        .n = 256,
        .k = 512,
        .srow = 256,
        .osign = 64,
        .rot_in = 256,
        .rot_out = 128,
        .unit = @as(f64, Code2.fq6.defaultUnit()),
    };
    try host.validateMatrixV2(ok);
    const bad_rots = [_]host.MatrixV2{
        blk: {
            var m = ok;
            m.rot_in = 0;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.rot_in = 3;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.rot_in = 1024;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.rot_in = host.max_rot_in * 2;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.rot_out = 0;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.rot_out = 256;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.osign = 0;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.rot_out = 1;
            m.osign = 64;
            break :blk m;
        },
    };
    for (bad_rots) |m| try t.expectError(error.FitqRotation, host.validateMatrixV2(m));
    const subnormal_u: f64 = @floatCast(@as(f32, @bitCast(@as(u32, 0x0000_0001))));
    const bad_units = [_]f64{ 0.0, -1.0, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), 0.1, subnormal_u };
    for (bad_units) |u| {
        var m = ok;
        m.unit = u;
        try t.expectError(error.FitqUnit, host.validateMatrixV2(m));
    }
    const bad_ptrs = [_]host.MatrixV2{
        blk: {
            var m = ok;
            m.w = 0;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.w = 264;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.srow = 0;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.srow = 264;
            break :blk m;
        },
        blk: {
            var m = ok;
            m.osign = 66;
            break :blk m;
        },
    };
    for (bad_ptrs) |m| try t.expectError(error.FitqShape, host.validateMatrixV2(m));
    var sbuf: [16]u8 = undefined;
    for ([_]f32{ 0.5, 1.25, 1e-6, 65504.0 }, 0..) |v, i| {
        std.mem.writeInt(u32, sbuf[4 * i ..][0..4], @bitCast(v), .little);
    }
    try host.validateSRowF32(&sbuf, 4);
    try t.expectError(error.FitqScale, host.validateSRowF32(sbuf[0..12], 4));
    for ([_]u32{ 0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001 }) |bad_bits| {
        var b = sbuf;
        std.mem.writeInt(u32, b[8..12], bad_bits, .little);
        try t.expectError(error.FitqScale, host.validateSRowF32(&b, 4));
    }
}

fn mirrorNib(u: u32) u32 {
    return u -% 15 *% ((u >> 4) & 0x0F0F0F0F);
}

fn mirrorWin(w: []const u32, e: i32, l: u8) u32 {
    const bits: i32 = @intCast(32 * w.len);
    const b: usize = @intCast(@mod(e - 32, bits));
    const idx0 = b >> 5;
    const r: u5 = @intCast(b & 31);
    var x = if (r == 0) w[idx0] else (w[idx0] << r) | (w[(idx0 + 1) % w.len] >> @intCast(@as(u6, 32) - r));
    if (l < 32) x &= (@as(u32, 1) << @intCast(l)) - 1;
    return x;
}

fn mirrorDecodeV2(code: Code2, w: []const u32, q: *[256]u8) void {
    const k0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
    const k1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };
    const s = code.spec();
    if (code == .plain8) {
        for (0..64) |i| std.mem.writeInt(u32, q[4 * i ..][0..4], w[i], .little);
        return;
    }
    for (0..16) |f| {
        var a: [4]u32 = undefined;
        if (s.v == 16) {
            const x = mirrorWin(w[0..s.w], @intCast((f + 1) * s.ks_c), s.l);
            const av = x *% k0[f & 3];
            const sv = if (code == .fq0p75) av -% ((av >> 1) & 0x55555555) else av;
            for (0..4) |qi| a[qi] = (sv >> @intCast(2 * qi)) & 0x03030303;
        } else if (s.v == 8) {
            for (0..2) |h| {
                const t = 2 * f + h;
                const x = mirrorWin(w[0..s.w], @intCast((t + 1) * s.ks_c), s.l);
                const av = x *% k0[t & 3];
                if (code == .fq1) {
                    a[2 * h] = av & 0x0F0F0F0F;
                    a[2 * h + 1] = (av >> 4) & 0x0F0F0F0F;
                } else {
                    a[2 * h] = mirrorNib(av);
                    a[2 * h + 1] = mirrorNib(x *% k1[t & 3]);
                }
            }
        } else {
            const wc: usize = 2 * @as(usize, s.ks_c);
            const wf = w[wc..];
            for (0..4) |i| {
                const t = 4 * f + i;
                const x = mirrorWin(w[0..wc], @intCast((t + 1) * s.ks_c), s.l);
                const av = x *% k0[t & 3];
                var cv = mirrorNib(av);
                if (s.n_nibbles == 3) cv +%= (x *% k1[t & 3]) & 0x0F0F0F0F;
                if (s.n_nibbles == 4) cv +%= mirrorNib(x *% k1[t & 3]);
                const fv: u32 = switch (s.f_bits) {
                    0 => 0,
                    1 => (wf[t >> 3] >> @intCast(t & 7)) & 0x01010101,
                    2 => (wf[t >> 2] >> @intCast(2 * (t & 3))) & 0x03030303,
                    3 => blk: {
                        const g = t >> 3;
                        const w0 = wf[3 * g];
                        const w1 = wf[3 * g + 1];
                        const w2 = wf[3 * g + 2];
                        break :blk switch (t & 7) {
                            0 => w0 & 0x07070707,
                            1 => (w0 >> 3) & 0x07070707,
                            2 => w1 & 0x07070707,
                            3 => (w1 >> 3) & 0x07070707,
                            4 => w2 & 0x07070707,
                            5 => (w2 >> 3) & 0x07070707,
                            6 => ((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404),
                            else => ((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606),
                        };
                    },
                    else => if ((t & 1) != 0) (wf[t >> 1] >> 4) & 0x0F0F0F0F else wf[t >> 1] & 0x0F0F0F0F,
                };
                a[i] = @as(u32, s.sc) *% cv +% @as(u32, s.delta) *% fv;
            }
        }
        for (0..4) |qi| std.mem.writeInt(u32, q[16 * f + 4 * qi ..][0..4], a[qi], .little);
    }
}

fn mirrorF32ToF16Bits(f: f32) u16 {
    const u: u32 = @bitCast(f);
    const sign: u32 = (u >> 16) & 0x8000;
    const exp: i32 = @intCast((u >> 23) & 0xFF);
    const mant: u32 = u & 0x007FFFFF;
    if (exp == 255) return @intCast(if (mant == 0) sign | 0x7C00 else sign | 0x7E00 | (mant >> 13));
    if (exp == 0) return @intCast(sign);
    var he = exp - 112;
    if (he >= 31) return @intCast(sign | 0x7C00);
    if (he > 0) {
        var r = mant + 0x00000FFF + ((mant >> 13) & 1);
        if (r >= 0x00800000) {
            r = 0;
            he += 1;
            if (he >= 31) return @intCast(sign | 0x7C00);
        }
        return @intCast(sign | (@as(u32, @intCast(he)) << 10) | (r >> 13));
    }
    const shift = 1 - he;
    if (shift > 11) return @intCast(sign);
    const sig = 0x00800000 | mant;
    const ts: u5 = @intCast(13 + shift);
    var q = sig >> ts;
    const low_mask = (@as(u32, 1) << ts) - 1;
    const half = @as(u32, 1) << @intCast(@as(u6, ts) - 1);
    const rem = sig & low_mask;
    if (rem > half or (rem == half and (q & 1) != 0)) q += 1;
    return @intCast(sign | q);
}

test "fitq plan v2: 16-code decode invariants, input-major repack round-trip, and fp32->fp16 RNE" {
    const t = std.testing;
    var xs: [64]u32 = undefined;
    var x: u32 = 0x12345678;
    for (&xs) |*dst| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        dst.* = x;
    }
    const zeros: [64]u32 = @splat(0);
    const max_q = [_]u8{ 3, 2, 15, 30, 30, 30, 45, 45, 38, 42, 57, 57, 229, 195, 240, 255 };
    for (std.enums.values(Code2), max_q) |c, mq| {
        var q: [256]u8 = undefined;
        mirrorDecodeV2(c, zeros[0..c.words()], &q);
        try t.expect(std.mem.allEqual(u8, &q, 0));
        mirrorDecodeV2(c, xs[0..c.words()], &q);
        for (q) |qv| try t.expect(qv <= mq);
    }
    var q_t4: [256]u8 = undefined;
    mirrorDecodeV2(.fq4, xs[0..32], &q_t4);
    try t.expectEqualSlices(u8, &.{ 32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39 }, q_t4[0..16]);
    var q_t5: [256]u8 = undefined;
    mirrorDecodeV2(.fq5, xs[0..40], &q_t5);
    try t.expectEqualSlices(u8, &.{ 110, 134, 108, 163, 78, 108, 139, 131, 103, 133, 102, 98, 125, 116, 113, 143 }, q_t5[0..16]);
    const a = t.allocator;
    const n: u32 = 144;
    const k: u32 = 80;
    for ([_]Code2{ .fq0p5, .fq0p75, .fq1p25, .fq1p75, .fq3, .fq4p5, .fq5p5, .fq6 }) |c| {
        const w = c.words();
        const src = try a.alloc(u32, (try host.fileBytesV2(c, n, k)) / 4);
        defer a.free(src);
        for (src, 0..) |*v, idx| v.* = @truncate((idx + 1) *% 0x9E3779B9);
        const dst = try a.alloc(u32, (try host.layoutV2(c, n, k)) / 4);
        defer a.free(dst);
        @memset(dst, 0xDEAD_BEEF);
        const nb = host.rows128(n) / 128;
        const kt = (k + 63) / 64;
        const wch4 = w / 4;
        for (0..nb) |bi| for (0..kt) |bj| {
            const wt = bi * kt + bj;
            const dst_wt = dst[wt * w * 32 ..];
            for (0..32) |lane| {
                const i: u32 = @intCast(8 * bi + (lane >> 2));
                const j: u32 = @intCast(4 * bj + (lane & 3));
                const inside = i < n / 16 and j < k / 16;
                const off = if (inside) try host.tileWordOffsetV2(c, n, k, i, j) else 0;
                for (0..wch4) |ci| {
                    for (0..4) |e| dst_wt[ci * 128 + 4 * lane + e] = if (inside) src[off + 4 * ci + e] else 0;
                }
                if (c.hasTail2()) {
                    for (0..2) |e| dst_wt[wch4 * 128 + 2 * lane + e] = if (inside) src[off + 4 * wch4 + e] else 0;
                }
            }
        };
        for (0..nb) |bi| for (0..kt) |bj| {
            const wt = bi * kt + bj;
            const dst_wt = dst[wt * w * 32 ..];
            for (0..32) |lane| {
                var got: [64]u32 = undefined;
                for (0..wch4) |ci| {
                    for (0..4) |e| got[4 * ci + e] = dst_wt[ci * 128 + 4 * lane + e];
                }
                if (c.hasTail2()) {
                    for (0..2) |e| got[4 * wch4 + e] = dst_wt[wch4 * 128 + 2 * lane + e];
                }
                const i: u32 = @intCast(8 * bi + (lane >> 2));
                const j: u32 = @intCast(4 * bj + (lane & 3));
                if (i < n / 16 and j < k / 16) {
                    const off = try host.tileWordOffsetV2(c, n, k, i, j);
                    try t.expectEqualSlices(u32, src[off .. off + w], got[0..w]);
                } else {
                    try t.expect(std.mem.allEqual(u32, got[0..w], 0));
                }
            }
        };
    }
    const f32_cases = [_]u32{
        0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x477FE000, 0x477FF000,
        0x38800000, 0x387FFFFF, 0x33800000, 0x33000000, 0x33000001, 0x32FFFFFF,
        0x3F801000, 0x3F803000, 0x3F801001, 0x7F800000, 0xFF800000, 0x7FC00000,
    };
    for (f32_cases) |bits| {
        const f: f32 = @bitCast(bits);
        const want_h: u16 = @bitCast(@as(f16, @floatCast(f)));
        const got_h = mirrorF32ToF16Bits(f);
        if (std.math.isNan(f)) {
            try t.expect((got_h & 0x7C00) == 0x7C00 and (got_h & 0x03FF) != 0);
        } else {
            try t.expectEqual(want_h, got_h);
        }
    }
}
