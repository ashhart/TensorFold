const std = @import("std");
const bpe = @import("tokenizer_bpe.zig");

test "FX113 empty BPE ranks emit exact IDs without scratch allocation" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try out.ensureTotalCapacity(a, 512);
    var syms: [512]bpe.Sym = undefined;
    for (&syms, 0..) |*s, i| s.* = .{ .id = @intCast(1000 + i), .start = i, .len = 1 };
    const merges: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    const pieces: std.StringHashMapUnmanaged(u32) = .empty;
    var fail = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    for ([_]usize{ 0, 1, 2, 31, 32, 33, 128, 512 }) |n| {
        out.clearRetainingCapacity();
        try bpe.mergeHeap(fail.allocator(), "", syms[0..n], &merges, &pieces, &out);
        try std.testing.expectEqual(n, out.items.len);
        for (out.items, 0..) |id, i| try std.testing.expectEqual(@as(u32, @intCast(1000 + i)), id);
    }
    try std.testing.expectEqual(@as(usize, 0), fail.allocations);
    try std.testing.expect(!fail.has_induced_failure);
}

test "FX113 empty BPE ranks preserve output OOM and nonempty merge decisions" {
    const a = std.testing.allocator;
    const syms = [_]bpe.Sym{ .{ .id = 1, .start = 0, .len = 1 }, .{ .id = 2, .start = 1, .len = 1 } };
    var merges: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    defer merges.deinit(a);
    var pieces: std.StringHashMapUnmanaged(u32) = .empty;
    defer pieces.deinit(a);
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    var fail = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, bpe.mergeHeap(fail.allocator(), "ab", &syms, &merges, &pieces, &out));
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
    try merges.put(a, (@as(u64, 1) << 32) | 2, 0);
    try pieces.put(a, "ab", 99);
    try bpe.mergeHeap(a, "ab", &syms, &merges, &pieces, &out);
    try std.testing.expectEqualSlices(u32, &.{99}, out.items);
}
