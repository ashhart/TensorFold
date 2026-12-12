const std = @import("std");

const tile = 128;
const margin = tile / 2;
const minimum = 8 * tile;

pub fn position(len: usize) ?u32 {
    if (len < minimum + margin or len > std.math.maxInt(u32)) return null;
    return @intCast(std.mem.alignBackward(usize, len - margin, tile));
}

pub fn plan(a: std.mem.Allocator, starts: []const u32, len: usize, header: bool) ![]const u32 {
    const cut = position(len) orelse return starts;
    var keep = starts.len;
    if (header and keep != 0 and starts[keep - 1] > len - margin) keep -= 1;
    const previous = if (keep == 0) 0 else starts[keep - 1];
    if (cut -| previous < minimum) return starts;
    const out = try a.alloc(u32, keep + 1);
    @memcpy(out[0..keep], starts[0..keep]);
    out[keep] = cut;
    return out;
}

test "turn starts: suffix shares aligned prefixes across different endings" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]usize{ 0, 512, 1087 }) |n| try std.testing.expectEqualSlices(u32, &.{}, try plan(a, &.{}, n, false));
    for ([_]usize{ 1088, 1093, 1118 }) |n| {
        try std.testing.expectEqualSlices(u32, &.{1024}, try plan(a, &.{@intCast(n - 4)}, n, true));
    }
    try std.testing.expectEqualSlices(u32, &.{1920}, try plan(a, &.{}, 2048, false));
    try std.testing.expectEqualSlices(u32, &.{ 4096, 6016 }, try plan(a, &.{4096}, 6144, false));
    try std.testing.expectEqualSlices(u32, &.{4096}, try plan(a, &.{4096}, 4110, false));
    try std.testing.expectEqualSlices(u32, &.{ 4096, 4100 }, try plan(a, &.{ 4096, 4100 }, 4110, true));
    try std.testing.expectEqualSlices(u32, &.{ 1880, 2039 }, try plan(a, &.{ 1880, 2039 }, 2048, true));
}
