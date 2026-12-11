//! Two allocated launch texts made in order: both come back, or neither is kept.
const std = @import("std");

/// `make.first(a)` then `make.second(a)`; a second that fails frees the first before the error returns.
pub fn textPair(a: std.mem.Allocator, make: anytype) ![2][]u8 {
    const first = try make.first(a);
    errdefer a.free(first);
    return .{ first, try make.second(a) };
}

const Two = struct {
    pub fn first(_: Two, a: std.mem.Allocator) ![]u8 {
        return a.dupe(u8, "this GPU's text");
    }

    pub fn second(_: Two, a: std.mem.Allocator) ![]u8 {
        return a.dupe(u8, "the pre-M5 text");
    }
};

test "text pair: a failed first or second expansion leaves no text allocated" {
    // first text (0), second text (1), then success.
    for ([_]usize{ 0, 1, std.math.maxInt(usize) }) |fail_index| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        const a = failing.allocator();
        if (textPair(a, Two{})) |pair| {
            try std.testing.expect(fail_index > 1);
            try std.testing.expectEqualStrings("this GPU's text", pair[0]);
            try std.testing.expectEqualStrings("the pre-M5 text", pair[1]);
            a.free(pair[0]);
            a.free(pair[1]);
        } else |err| {
            try std.testing.expect(fail_index <= 1);
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
        try std.testing.expectEqual(fail_index <= 1, failing.has_induced_failure);
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        try std.testing.expectEqual(failing.allocations, failing.deallocations);
    }
}
