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

test "chat tool rewrite: non-Mistral styles and non-chat replies stay verbatim" {
    const a = std.testing.allocator;
    const ChatStyle = @import("tool_mistral.zig").ChatStyle;
    const sample = "[TOOL_CALLS]read[ARGS]{\"p\":\"a\"}";
    const want = "<tool_call>{\"name\":\"read\",\"arguments\":{\"p\":\"a\"}}</tool_call>";

    for ([_]ChatStyle{ .qwen, .gemma, .gemma4, .llama3, .deepseek, .glm, .lfm2 }) |style| {
        const out = try completion.rewriteNonStreamChat(a, true, style, false, sample);
        try std.testing.expectEqual(sample.ptr, out.ptr);
        try std.testing.expectEqualStrings(sample, out);
    }

    for ([_]ChatStyle{ .mistral, .mistral5 }) |style| {
        const plain = try completion.rewriteNonStreamChat(a, false, style, true, sample);
        try std.testing.expectEqual(sample.ptr, plain.ptr);
        try std.testing.expectEqualStrings(sample, plain);

        const rw = try completion.rewriteNonStreamChat(a, true, style, false, sample);
        defer a.free(rw);
        try std.testing.expectEqualStrings(want, rw);
    }

    const nc = try completion.rewriteNonStreamChat(a, true, .qwen, true, sample);
    defer a.free(nc);
    try std.testing.expectEqualStrings(want, nc);
}

test {
    _ = @import("server_sse_test.zig");
    _ = @import("server_stop_test.zig");
}
