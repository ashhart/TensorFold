const t = @import("std").testing;
const abi = @import("abi.zig");
const pinned = @import("copy_source_pinned.zig");

test "pinned upload-source metrics use cached driver/context totals" {
    const context_a: abi.Context = @ptrFromInt(0x1000);
    const context_b: abi.Context = @ptrFromInt(0x2000);
    var first = pinned.track(1, context_a, 12);
    var spare = pinned.track(1, context_a, 6);
    var other = pinned.track(2, context_b, 7);
    try t.expectEqual(@as(?usize, 18), pinned.bytes(1, context_a));
    try t.expectEqual(@as(?usize, 7), pinned.bytes(2, context_b));
    try t.expectEqual(@as(?usize, 0), pinned.bytes(1, context_b));
    pinned.untrack(&first, 12);
    pinned.untrack(&spare, 6);
    pinned.untrack(&other, 7);
    try t.expectEqual(@as(?usize, 0), pinned.bytes(1, context_a));
}
