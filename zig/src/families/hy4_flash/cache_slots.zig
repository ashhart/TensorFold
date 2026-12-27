//! A served stream's cache slots: its window, a verify window past it, rounded to whole 512-slot pages.
const std = @import("std");
const groups = @import("index_groups.zig");

/// The longest window the native Hy4-flash engine serves: the model's own 1M positions.
pub const most_context: u32 = 1048576;
/// The pending row and DFly2's five drafts.
pub const max_window: u32 = 6;
/// A prompt chunk's rows at most.
pub const prompt_rows: u32 = 1024;
/// The slots of caches that hold `context` tokens and a verify window past them.
pub fn of(context: u32) u32 {
    return @intCast(((@as(u64, context) + max_window + 511) / 512) * 512);
}

/// The longest window's slots, and the index groups they score.
pub const most: u32 = of(most_context);
pub const most_groups: u32 = most / groups.slots;

pub fn check(capacity: u32) !void {
    if (capacity < 2048 or capacity % 512 != 0 or capacity > most) return error.BadHy4Capacity;
}

test "every window up to the model's 1,048,576 tokens gets caches the engine and the index recall accept" {
    const recall = @import("index_recall.zig");
    try std.testing.expectEqual(@as(u32, 1049088), most);
    try std.testing.expectEqual(@as(u32, 262272), most_groups);
    for (most_context - 6..most_context + 1) |context| {
        const slots = of(@intCast(context));
        try check(slots);
        const shape: recall.Shape = .{ .rows = 1, .score_groups = slots / groups.slots, .group_budget = 512 };
        try shape.check();
        try std.testing.expect(slots >= context + max_window);
    }
    try std.testing.expectEqual(@as(u32, 1048576), of(most_context - 6));
    try std.testing.expectEqual(@as(u32, 1049088), of(most_context - 5));
    try std.testing.expectError(error.BadHy4Capacity, check(most + 512));
    try std.testing.expectError(error.BadHy4Capacity, check(1536));
    try std.testing.expectError(error.BadHy4Capacity, check(4097));
    const past: recall.Shape = .{ .rows = 1, .score_groups = most_groups + 1, .group_budget = 512 };
    try std.testing.expectError(error.BadHy4RecallShape, past.check());
}
