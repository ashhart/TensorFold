//! QB3: a stop whose characters the tokenizer spells one byte a token is found when its last byte lands.
const std = @import("std");
const t = std.testing;
const json = @import("json");
const server = @import("root.zig");
const late = @import("late_system_test.zig");

test "QB3: a four-emoji stop spelled one byte a token ends the reply at its last byte, not at the reply's end" {
    const stop = "\u{1F642}\u{1F642}\u{1F642}\u{1F642}"; // 16 bytes, 4 characters
    const before = "Hello ";
    var text: late.DropLate = .{};
    var backend: late.Capture = .{ .reply = before ++ stop ++ " and a long tail after the stop" };
    defer t.allocator.free(backend.prompt);
    const srv = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "false", "true" }) |stream| {
        const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"prompt\":\"go\",\"max_tokens\":200,\"stop\":[\"{s}\"],\"stream\":{s},\"stream_options\":{{\"include_usage\":true}}}}", .{ stop, stream });
        const got = try late.exchange(srv, "/v1/completions", body);
        defer t.allocator.free(got.body);
        try t.expectEqual(@as(u16, 200), got.status);
        // whole and streamed replies count the same tokens: the reply's bytes up to the stop's last
        const at = std.mem.indexOf(u8, got.body, "\"completion_tokens\":") orelse return error.TestNoUsage;
        const rest = got.body[at + "\"completion_tokens\":".len ..];
        const end = std.mem.indexOfAny(u8, rest, ",}") orelse return error.TestNoUsage;
        try t.expectEqual(@as(usize, before.len + stop.len), try std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..end], " "), 10));
        try t.expect(std.mem.indexOf(u8, got.body, "long tail") == null);
    }
}

test "QB3: the stop window holds every stop spelled one byte a token, for the engine's hook and the server's check" {
    const reply_text = @import("reply_text.zig");
    for ([_][]const u8{ "END", "\u{1F642}\u{1F642}\u{1F642}\u{1F642}", "\u{505C}\u{6B62}\u{3057}\u{307E}\u{3059}" }) |stop| {
        const window = (reply_text.Stops{ .strings = &.{stop} }).tail();
        try t.expect(window >= stop.len);
    }
}
