const std = @import("std");
const cli = @import("cli.zig");

test "bridge flags default off, parse explicitly, validate device and preserve native device" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const plain = try cli.parse(a, &.{"model"}, &u);
    try std.testing.expect(!plain.hf_fallback.enabled);
    try std.testing.expectEqual(@as(?u32, null), plain.device);
    const opted = try cli.parse(a, &.{ "model", "--hf-fallback", "--hf-fallback-device", "cpu", "--hf-fallback-cache-dir", "cache" }, &u);
    try std.testing.expect(opted.hf_fallback.enabled);
    try std.testing.expectEqualStrings("cpu", opted.hf_fallback.device);
    if (@import("builtin").os.tag == .linux) {
        const ordinal = try cli.parse(a, &.{ "model", "--device", "1", "--hf-fallback" }, &u);
        try std.testing.expectEqual(@as(?u32, 1), ordinal.device);
    }
    try std.testing.expectEqualStrings("cache", opted.hf_fallback.cache_dir.?);
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "model", "--hf-fallback-device", "bogus" }, &u));
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "model", "--hf-fallback-cache-dir", "" }, &u));
}
