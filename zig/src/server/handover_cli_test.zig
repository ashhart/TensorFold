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
