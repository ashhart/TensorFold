//! Myelin's server side: every switch off by default, Day-0 only on its own flag, install only for an admin key.
const std = @import("std");
const builtin = @import("builtin");
const cli = @import("cli.zig");
const t = std.testing;

test "myelin server: no switch is on by default; --myelin-day0 opens Day-0 alone and only where Metal serves" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const plain = try cli.request(a, "d", "gemma2", try cli.parse(a, &.{"m"}, &u));
    try t.expect(!plain.myelin and !plain.myelin_day0 and plain.myelin_cache_dir == null and !plain.myelin_no_cache);
    if (builtin.os.tag != .macos) return t.expectError(error.Usage, cli.parse(a, &.{ "m", "--myelin-day0" }, &u));
    const day0 = try cli.request(a, "d", "gemma2", try cli.parse(a, &.{ "m", "--myelin-day0" }, &u));
    try t.expect(day0.myelin_day0 and !day0.myelin);
}
