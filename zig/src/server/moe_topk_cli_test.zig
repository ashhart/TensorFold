//! cli.zig's --moe-top-k boundary: parsing, forwarding to the open request and usage errors.
const std = @import("std");
const cli = @import("cli.zig");
const Usage = cli.Usage;
const parse = cli.parse;
const request = cli.request;

test "--moe-top-k: the flag parses into the open request, unset stays null, a non-integer is a usage error" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    const defaults = try parse(a, &.{"m"}, &u);
    try std.testing.expectEqual(@as(?i64, null), defaults.moe_top_k);
    try std.testing.expectEqual(@as(?i64, null), (try request(a, "d", "minimax_m3_vl", defaults)).moe_top_k);
    for ([_][]const u8{ "1", "2", "256" }) |v| {
        const args = try parse(a, &.{ "m", "--moe-top-k", v }, &u);
        const expected = try std.fmt.parseInt(i64, v, 10);
        try std.testing.expectEqual(@as(?i64, expected), args.moe_top_k);
        try std.testing.expectEqual(args.moe_top_k, (try request(a, "d", "minimax_m3_vl", args)).moe_top_k);
    }
    for ([_][]const []const u8{
        &.{ "m", "--moe-top-k" },
        &.{ "m", "--moe-top-k=abc" },
        &.{ "m", "--moe-top-k=1.5" },
    }) |argv| try std.testing.expectError(error.Usage, parse(a, argv, &u));
}
