//! serve's --parallel through parse and request: auto, unlimited and 0 are one request; counts have no code ceiling.
const std = @import("std");
const cli = @import("cli.zig");
const presize = @import("core").parallel.presize;

test "serve --parallel: auto, unlimited and 0 ask the engine's memory fit; 128 and 5000 are exact" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const default = try cli.request(a, "d", "t", try cli.parse(a, &.{"m"}, &u));
    for ([_][]const u8{ "auto", "AUTO", "unlimited", "Unlimited", "0", " auto " }) |text| {
        const args = try cli.parse(a, &.{ "m", "--parallel", text }, &u);
        try std.testing.expect(args.parallel_named);
        const o = try cli.request(a, "d", "t", args);
        try std.testing.expectEqual(presize, o.lanes);
        try std.testing.expect(!o.lanes_fixed);
        try std.testing.expectEqual(default.lanes, o.lanes);
    }
    for ([_]u32{ 1, 16, 32, 64, 128, 4096, 4097, 5000, std.math.maxInt(u32) }) |n| {
        var buf: [32]u8 = undefined;
        const o = try cli.request(a, "d", "t", try cli.parse(a, &.{ "m", try std.fmt.bufPrint(&buf, "--parallel={d}", .{n}) }, &u));
        try std.testing.expectEqual(n, o.lanes);
        try std.testing.expect(o.lanes_fixed);
    }
}

test "serve --parallel: negative, signed, fractional, oversized and wordy values are refused by name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    for ([_][]const u8{ "-1", "-64", "+8", "1.5", "1e3", "1_000", "0x40", "4294967296", "two", "" }) |text| {
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--parallel", text }, &u));
        try std.testing.expect(std.mem.indexOf(u8, u.message, "argument --parallel") != null);
        try std.testing.expect(std.mem.indexOf(u8, u.message, "unlimited") != null);
    }
    try std.testing.expect(cli.parallel("-1") == null and cli.parallel("unlimited").? == presize);
    try std.testing.expect(!cli.parallelFixed("0") and !cli.parallelFixed("unlimited") and cli.parallelFixed("5000"));
}
