const std = @import("std");
const cli = @import("cli.zig");
const Usage = cli.Usage;
const parse = cli.parse;
const request = cli.request;

test "serve --variant reaches the native EXLR8 request and null preserves the default" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    const args = try parse(a, &.{ "m", "--variant", "bit250" }, &u);
    try std.testing.expectEqualStrings("bit250", (try request(a, "d", "qwen4_exp", args)).variant.?);
    try std.testing.expect((try request(a, "d", "qwen4_exp", try parse(a, &.{"m"}, &u))).variant == null);
}
