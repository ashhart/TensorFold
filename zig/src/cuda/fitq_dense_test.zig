//! Host unit tests for FITQ dense projection coalescing and split-K planning rules.
const std = @import("std");
const host = @import("fitq_plan.zig");
const dense = @import("fitq_dense.zig");

const Code = host.Code;
const Seg = host.Seg;
const Mat = dense.Mat;
const Call = dense.Call;
const Span = dense.Span;
const most = dense.most;
const spans = dense.spans;
const onceFits = dense.onceFits;
const wideSplit = dense.wideSplit;
const narrowRows = dense.narrowRows;

fn testMat(code: Code, n: u32, k: u32, rot_in: u32, isign: u64, w: u64) Mat {
    return .{ .m = .{ .code = code, .w = w, .n = n, .k = k, .srow = 0x100, .rot_in = rot_in, .unit = 1.0 }, .isign = isign };
}

test "fitq_dense: Inkling 5-projection attention group shares 1 produce and fits in 1 launch at seg_tab=5" {
    const t = std.testing;
    var c: Call = .{};
    for ([_]u32{ 3072, 1024, 1024, 384, 3072 }, 0..) |n, i| {
        try c.add(testMat(.plain8, n, 2304, 256, 0x200, 0x1000 * (i + 1)), 0x8000 * (i + 1), n);
    }
    var order: [most]usize = undefined;
    var sp: [most]Span = undefined;
    try t.expectEqual(@as(usize, 1), spans(c, &order, &sp));
    try t.expectEqual(Span{ .at = 0, .end = 5, .produce = true }, sp[0]);
    try t.expectEqualSlices(usize, &.{ 0, 1, 2, 3, 4 }, order[0..5]);
    try c.add(testMat(.plain8, 256, 2304, 256, 0x200, 0x6000), 0x30000, 256);
    try t.expectEqual(@as(usize, 2), spans(c, &order, &sp));
    try t.expectEqual(Span{ .at = 5, .end = 6, .produce = false }, sp[1]);
}

test "fitq_dense: Nanbeige QKV and gate/up coalesce into 1 produce and 1 launch; distinct signs split produce" {
    const t = std.testing;
    var qkv: Call = .{};
    try qkv.add(testMat(.t6, 7168, 7168, 256, 0x400, 0x1000), 0x10000, 7168);
    try qkv.add(testMat(.t6, 1024, 7168, 256, 0x400, 0x2000), 0x20000, 1024);
    try qkv.add(testMat(.t6, 1024, 7168, 256, 0x400, 0x3000), 0x30000, 1024);
    var order: [most]usize = undefined;
    var sp: [most]Span = undefined;
    try t.expectEqual(@as(usize, 1), spans(qkv, &order, &sp));
    try t.expectEqual(Span{ .at = 0, .end = 3, .produce = true }, sp[0]);

    // Mixed signs (Inkling core layer: wq has sign A, wr+gate share sign B)
    var core: Call = .{};
    try core.add(testMat(.plain8, 3072, 2304, 256, 0x500, 0x1000), 0x10000, 3072);
    try core.add(testMat(.plain8, 384, 2304, 256, 0x600, 0x2000), 0x20000, 384);
    try core.add(testMat(.plain8, 3072, 2304, 256, 0x600, 0x3000), 0x30000, 3072);
    try t.expectEqual(@as(usize, 2), spans(core, &order, &sp));
    try t.expectEqual(Span{ .at = 0, .end = 1, .produce = true }, sp[0]);
    try t.expectEqual(Span{ .at = 1, .end = 3, .produce = true }, sp[1]);
}

test "fitq_dense: onceFits and wideSplit match SM wave planning rules" {
    const t = std.testing;
    try t.expect(!onceFits(344, 1023, 74) and onceFits(344, 1024, 74)); // Nanbeige gate+up (344 blocks)
    try t.expect(onceFits(56, 1024, 74) and onceFits(18, 1024, 74) and !onceFits(20, 1024, 74));
    var seg = [1]Seg{try host.segment(testMat(.plain8, 2304, 3072, 1024, 0x100, 0x1000).m, .{ .xq = 0x1000, .ldx = 3072, .amax = 0x2000, .sum = 0x3000 }, .{ .y = 0x4000, .ldo = 2304, .acc = 0x5000, .cnt = 0x6000 })};
    _ = host.plan(&seg, 74, 0);
    try t.expect(seg[0].units > 0 and wideSplit(&seg, 74) == 9 and narrowRows(seg[0], .t4, 74) == null);
}
