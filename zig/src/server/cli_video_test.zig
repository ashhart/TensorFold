//! --vision-video-tokens: given or not, and the default's floor when no video library loads.
const std = @import("std");
const cli = @import("cli.zig");

test "video tokens: the default falls to the floor only when the flag is not given and no video library loads" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const plain = try cli.parse(a, &.{ "m", "--vision" }, &u);
    try std.testing.expect(!plain.vision_video_tokens_set);
    try std.testing.expectEqual(@as(u32, 64), cli.videoTokens(plain, false));
    try std.testing.expectEqual(@as(u32, 16384), cli.videoTokens(plain, true));
    for ([_][]const u8{ "64", "16384", "262144" }) |value| {
        const n = try std.fmt.parseInt(u32, value, 10);
        const given = try cli.parse(a, &.{ "m", "--vision", "--vision-video-tokens", value }, &u);
        try std.testing.expect(given.vision_video_tokens_set);
        try std.testing.expectEqual(n, cli.videoTokens(given, false)); // a given budget stays, library or not
        try std.testing.expectEqual(n, cli.videoTokens(given, true));
    }
    var lowered = plain;
    lowered.vision_video_tokens = cli.videoTokens(plain, false);
    try std.testing.expectEqual(@as(u32, 64), (try cli.request(a, "d", "t", lowered)).vision.?.video_tokens);
}
