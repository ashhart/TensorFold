const std = @import("std");
const completion = @import("server_completion.zig");

const fixture =
    \\[{"type":"text","text":"hello"},{"text":" world"},null,7,{"text":false},{"image_url":"unused"},
    \\ {"text":"abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz0123456789"}]
;
const expected = "hello worldabcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz0123456789";

fn collectAndRelease(a: std.mem.Allocator, parts: []const std.json.Value) !void {
    var strings: std.ArrayList([]u8) = .empty;
    defer {
        for (strings.items) |text| a.free(text);
        strings.deinit(a);
    }
    for (0..12) |_| {
        const content = try completion.collectTextParts(a, &strings, parts);
        try std.testing.expectEqualStrings(expected, content);
    }
    for (strings.items) |text| try std.testing.expectEqualStrings(expected, text);
}

test "chat text cleanup: every allocation failure releases current and earlier messages" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture, .{});
    defer parsed.deinit();
    try std.testing.checkAllAllocationFailures(std.testing.allocator, collectAndRelease, .{parsed.value.array.items});
}

test "chat text cleanup: successful concatenation preserves bytes and ownership" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture, .{});
    defer parsed.deinit();
    try collectAndRelease(std.testing.allocator, parsed.value.array.items);
}

test "chat text cleanup: empty and non-text arrays keep empty content" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "[null,{},false,{\"text\":0},{\"text\":\"\"}]", .{});
    defer parsed.deinit();
    var strings: std.ArrayList([]u8) = .empty;
    defer {
        for (strings.items) |text| a.free(text);
        strings.deinit(a);
    }
    try std.testing.expectEqualStrings("", try completion.collectTextParts(a, &strings, &.{}));
    try std.testing.expectEqualStrings("", try completion.collectTextParts(a, &strings, parsed.value.array.items));
    try std.testing.expectEqual(@as(usize, 2), strings.items.len);
}

test {
    _ = @import("server_sse_test.zig");
    _ = @import("server_stop_test.zig");
}
