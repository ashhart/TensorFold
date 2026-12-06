//! CLI tests for --spill-max-age.
const std = @import("std");
const cli = @import("cli.zig");
const Usage = cli.Usage;
const parse = cli.parse;
const request = cli.request;

test "--spill-max-age bounds how long conversation states stay on disk: 7 days by default, 0 for none, days only" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    const plain = try parse(a, &.{"m"}, &u);
    try std.testing.expectEqual(@as(f64, 7), plain.spill_max_age_days);
    try std.testing.expectEqual(@as(u64, 7 * 86400), (try request(a, "d", "t", plain)).learn_max_age_s);
    const short = try parse(a, &.{ "m", "--spill-max-age", "0.5" }, &u);
    try std.testing.expectEqual(@as(u64, 43200), (try request(a, "d", "t", short)).learn_max_age_s);
    const none = try parse(a, &.{ "m", "--spill-max-age=0" }, &u);
    try std.testing.expectEqual(@as(u64, 0), (try request(a, "d", "t", none)).learn_max_age_s);
    try std.testing.expectError(error.Usage, parse(a, &.{ "m", "--spill-max-age", "-1" }, &u));
}

test "--spill-max-age bounds: positive subsecond retention stays enabled" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    for ([_][]const u8{ "0.000001", "0.000005", "0.000006" }) |days| {
        const args = try parse(a, &.{ "m", "--spill-max-age", days }, &u);
        const opened = try request(a, "d", "t", args);
        try std.testing.expectEqual(@as(u64, 1), opened.learn_max_age_s);
    }
    const disabled = try parse(a, &.{ "m", "--spill-max-age=0" }, &u);
    try std.testing.expectEqual(@as(u64, 0), (try request(a, "d", "t", disabled)).learn_max_age_s);
}
