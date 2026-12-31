//! CLI flag parsing, mutual-exclusion refusals, Open forwarding, and capabilities checks for `--horizon-kv`.
const std = @import("std");
const cli = @import("cli.zig");

test "horizon kv: parses directory, rejects blank/conflict values, forwards to Open and advertises in capabilities" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    try std.testing.expect((try cli.parse(a, &.{"m"}, &u)).horizon_kv == null);
    try std.testing.expect((try cli.request(a, "d", "t", try cli.parse(a, &.{"m"}, &u))).horizon_kv == null);
    for ([_][]const []const u8{
        &.{ "m", "--horizon-kv", "/tmp/hkv_cold" },
        &.{ "m", "--horizon-kv=/tmp/hkv_cold" },
    }) |argv| {
        const parsed = try cli.parse(a, argv, &u);
        try std.testing.expectEqualStrings("/tmp/hkv_cold", parsed.horizon_kv.?);
        const opened = try cli.request(a, "d", "t", parsed);
        try std.testing.expectEqualStrings("/tmp/hkv_cold", opened.horizon_kv.?);
    }
    for ([_][]const []const u8{
        &.{ "m", "--horizon-kv" },
        &.{ "m", "--horizon-kv", "--no-thinking" },
        &.{ "m", "--horizon-kv=" },
        &.{ "m", "--horizon-kv", "" },
    }) |argv| {
        try std.testing.expectError(error.Usage, cli.parse(a, argv, &u));
        try std.testing.expect(std.mem.indexOf(u8, u.message, "--horizon-kv") != null);
    }
    for ([_][]const []const u8{
        &.{ "m", "--horizon-kv", "/tmp/hkv", "--prompt-cache-disk", "/tmp/disk" },
        &.{ "m", "--prompt-cache-disk", "/tmp/disk", "--horizon-kv", "/tmp/hkv" },
        &.{ "m", "--horizon-kv", "/tmp/hkv", "--learn-dir", "/tmp/disk" },
    }) |argv| {
        try std.testing.expectError(error.Usage, cli.parse(a, argv, &u));
        try std.testing.expect(std.mem.indexOf(u8, u.message, "--horizon-kv") != null);
    }
    var output: std.Io.Writer.Allocating = .init(a);
    try cli.capabilities(&output.writer, .{ .version = "test" });
    try std.testing.expect(std.mem.indexOf(u8, output.written(), "\"--horizon-kv\": {}") != null);
    for ([_][]const u8{ "glm5_next", "glm_moe_dsa" }) |mt| {
        var glm_open = try cli.request(a, "d", mt, try cli.parse(a, &.{ "m", "--horizon-kv", "/tmp/hkv_cold" }, &u));
        try std.testing.expect(glm_open.fsrRefusal("cuda") == null);
        try std.testing.expect(glm_open.fsrRefusal("metal") != null);
        glm_open.horizon_window = 16384;
        try std.testing.expect(glm_open.fsrRefusal("cuda") != null);
    }
}
