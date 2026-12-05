//! ``--handover`` is off unless given, and needs the disk cache.
const std = @import("std");
const cli = @import("cli.zig");

test "--handover: needs the disk cache, default off, advertised" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const off = try cli.parse(a, &.{ "m", "--prompt-cache-disk=cache" }, &u);
    try std.testing.expect(!off.handover and off.learn_conversations);
    const on = try cli.parse(a, &.{ "m", "--handover", "--prompt-cache-disk=cache" }, &u);
    try std.testing.expect(on.handover and on.learn_conversations);
    const legacy = try cli.parse(a, &.{ "m", "--learn-conversations", "--handover" }, &u);
    try std.testing.expect(legacy.handover and legacy.learn_conversations);
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--handover" }, &u));
    try std.testing.expect(std.mem.indexOf(u8, u.message, "--handover") != null);
    try std.testing.expect(std.mem.indexOf(u8, u.message, "--prompt-cache-disk") != null);
    var output: std.Io.Writer.Allocating = .init(a);
    try cli.capabilities(&output.writer, .{ .version = "test" });
    try std.testing.expect(std.mem.indexOf(u8, output.written(), "\"--handover\": {}") != null);
}

test "--handover: Windows refuses it at startup by name, as the page disk tier is refused there" {
    if (@import("builtin").os.tag != .windows) return error.SkipZigTest;
    try std.testing.expectError(error.HandoverPlatform, @import("handover.zig").platform());
}

test "--handover: POSIX hosts keep it" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    try @import("handover.zig").platform();
}

test "--handover: learn daily budget parses independently in either flag order" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    for ([_][]const []const u8{
        &.{ "m", "--prompt-cache-disk=cache", "--handover", "--learn-daily-gib", "2.5" },
        &.{ "m", "--prompt-cache-disk=cache", "--learn-daily-gib", "2.5", "--handover" },
    }) |argv| {
        const got = try cli.parse(a, argv, &u);
        try std.testing.expect(got.handover);
        try std.testing.expectEqual(@as(f64, 2.5), got.learn_daily_gib);
    }
}

fn refusesRemoteHandover(args: []const []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var u: cli.Usage = .{};
    try std.testing.expectError(error.Usage, cli.parse(arena.allocator(), args, &u));
    try std.testing.expect(std.mem.indexOf(u8, u.message, "--prefill-from") != null);
    if (@import("builtin").os.tag != .macos) return; // --prefill-from is the Mac's; elsewhere the flag is refused
    try std.testing.expect(std.mem.indexOf(u8, u.message, "--handover") != null);
    try std.testing.expect(std.mem.indexOf(u8, u.message, "not supported yet") != null);
}

test "handover before remote prefill is refused before startup" {
    try refusesRemoteHandover(&.{ "m", "--prompt-cache-disk=cache", "--handover", "--prefill-from=http://localhost:8000", "--mcdma-link=test" });
}

test "remote prefill before handover is refused before startup" {
    try refusesRemoteHandover(&.{ "m", "--prefill-from=http://localhost:8000", "--mcdma-link=test", "--prompt-cache-disk=cache", "--handover" });
}
