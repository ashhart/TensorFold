const std = @import("std");
const fwd = @import("forward.zig");
const config = @import("config.zig");

test "cache offsets from the tree origin are signed: a ring made below the origin counts back" {
    try std.testing.expectEqual(@as(i64, 128), fwd.elementsFrom(0x1000, 0x1100));
    try std.testing.expectEqual(@as(i64, -128), fwd.elementsFrom(0x1100, 0x1000));
    try std.testing.expectEqual(@as(i64, 0), fwd.elementsFrom(0x7f00_0000_0000, 0x7f00_0000_0000));
}

test "the ring holds a prompt chunk and a window, in whole key tiles" {
    try std.testing.expectEqual(@as(usize, 8768), fwd.ringSize(fwd.prompt_rows, 513));
    try std.testing.expect(fwd.ringSize(fwd.prompt_rows, 513) - 513 >= fwd.prompt_rows);
}

test "kolibri1_1 plan: the two dense layers count their slot ids and weights once (8,192 rows: 65,536 bytes)" {
    var why: config.Why = .{};
    var m: fwd.Model = undefined;
    m.c = try config.parse(std.testing.allocator, config.kolibri11.pinned, &why);
    m.dense = .{ 0, 0 };
    m.planned = 0;
    try m.denseSlots(undefined, 8192);
    try std.testing.expectEqual(@as(usize, 2 * 8192 * 4), m.planned.?);
}
