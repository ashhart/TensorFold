//! DeepSeek-V4.1's Metal image preparation: a thin image's short side, and degenerate vision config refusals.
const std = @import("std");
const vision = @import("dsv41_metal").vision;
const prep = @import("dsv41_metal").vision_prep;
const vprep = @import("dsv41_metal").vision_prepare;

test "prepare: a one-pixel image keeps a one-pixel short side, never a zero side" {
    const a = std.testing.allocator;
    const cfg: vision.Config = .{};
    // 1x84 and 8192x1 at budget 5, 1x2604 at 64: each used to fit a zero side, which resample.into divided by.
    const cases = [_]struct { u32, u32, u32 }{ .{ 1, 84, 5 }, .{ 8192, 1, 5 }, .{ 1, 2604, 64 } };
    for (cases) |c| {
        const png = try vprep.solidPng(a, c[0], c[1], .{ 90, 120, 150 });
        defer a.free(png);
        const p = try vprep.prepare(std.testing.io, a, png, c[2], cfg);
        defer a.free(p.pixels);
        try std.testing.expect(p.gh >= 1 and p.gw >= 1);
        try std.testing.expect(p.tokens >= 1 and p.tokens <= c[2]);
    }
    // contain itself keeps both sides at one pixel or more at every aspect a one-pixel image can take.
    for ([_]u32{ 1, 42, 126, 8192 }) |bh| {
        for ([_]u32{ 1, 42, 126, 8192 }) |bw| {
            const f = prep.contain(1, @max(84, 2 * bh), bw, bh);
            try std.testing.expect(f[0] >= 1 and f[1] >= 1);
            const g = prep.contain(@max(84, 2 * bw), 1, bw, bh);
            try std.testing.expect(g[0] >= 1 and g[1] >= 1);
        }
    }
}

test "check: a degenerate vision config is refused by a named error" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.ZeroHeads, vision.Config.parse(a, "{\"vision_config\": {\"num_hidden_layers\": 32, \"hidden_size\": 1024, \"num_attention_heads\": 0, \"intermediate_size\": 2816, \"patch_size\": 14, \"rope_theta\": 10000, \"downsample_ratio\": 3, \"max_image_tokens\": 1024, \"min_pixels\": 295936, \"max_wh_ratio\": null}}", 5120));
    try std.testing.expectError(error.LowDownsampleRatio, vision.Config.parse(a, "{\"vision_config\": {\"num_hidden_layers\": 32, \"hidden_size\": 1024, \"num_attention_heads\": 16, \"intermediate_size\": 2816, \"patch_size\": 14, \"rope_theta\": 10000, \"downsample_ratio\": 1, \"max_image_tokens\": 1024, \"min_pixels\": 295936, \"max_wh_ratio\": null}}", 5120));
    try std.testing.expectError(error.ZeroMaxWhRatio, vision.Config.parse(a, "{\"vision_config\": {\"num_hidden_layers\": 32, \"hidden_size\": 1024, \"num_attention_heads\": 16, \"intermediate_size\": 2816, \"patch_size\": 14, \"rope_theta\": 10000, \"downsample_ratio\": 3, \"max_image_tokens\": 1024, \"min_pixels\": 295936, \"max_wh_ratio\": 0}}", 5120));
    for ([_]u32{ 1, 2, 3, 4 }) |b| {
        const png = try vprep.solidPng(a, 40, 30, .{ 1, 2, 3 });
        defer a.free(png);
        try std.testing.expectError(error.TooFewTokens, vprep.prepare(std.testing.io, a, png, b, .{}));
    }
}

const video = @import("dsv41_metal").video_prepare;
const api = @import("dsv41_metal").host.api;

const Borrowed = struct {
    reverse: bool = false,
    padding: u8 = 123,
    invalid: bool = false,
    got: usize = 0,

    fn source(b: *Borrowed, times: []const f64) api.VideoSource {
        return .{ .frames = times.len, .rate_num = 0, .rate_den = 0, .times = times, .width = 28, .height = 28, .ctx = b, .decode = decode };
    }

    fn decode(ctx: *anyopaque, indices: []const u32, sink: api.FrameSink) anyerror!void {
        const b: *Borrowed = @ptrCast(@alignCast(ctx));
        var rgb: [28 * 95]u8 = undefined;
        for (indices, 0..) |index, k| {
            b.got += 1;
            const colour: u8 = @intCast(if (b.reverse) 255 - index else index);
            for (0..28) |y| {
                @memset(rgb[y * 95 ..][0..84], colour);
                @memset(rgb[y * 95 + 84 ..][0..11], b.padding + @as(u8, @intCast(k)));
            }
            const extent: usize = 27 * 95 + 84; // No padding after the last visible row is required.
            try sink.take(sink.ctx, k, rgb[0 .. extent - @intFromBool(b.invalid)], 28, 28, 95);
        }
        @memset(&rgb, 0);
    }
};

test "prepare video: bounded uniform frames have image patches and content identities, not the decoder buffer" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: vision.Config = .{ .min_pixels = 0 };
    var b: Borrowed = .{};
    var clock: [121]f64 = undefined;
    for (&clock, 0..) |*time, i| time.* = @as(f64, @floatFromInt(i)) / 24;
    const p = try video.prepare(a, b.source(&clock), 160, 256, cfg);
    try std.testing.expectEqual(@as(usize, 16), p.groups.len);
    try std.testing.expectEqual(@as(f64, 0), p.times[0]);
    try std.testing.expectEqual(@as(f64, 5), p.times[15]);
    var sum: u32 = 0;
    for (p.groups, p.times, 0..) |g, at, i| {
        sum += g.tokens;
        if (i > 0) try std.testing.expect(at - p.times[i - 1] >= 0.25);
        try std.testing.expectEqual(@as(u32, 2), g.gh);
        try std.testing.expectEqual(@as(u32, 2), g.gw);
    }
    try std.testing.expect(sum <= 160);
    const png = try vprep.solidPng(a, 28, 28, @splat(0));
    const still = try vprep.prepare(std.testing.io, a, png, 10, cfg);
    try std.testing.expectEqualSlices(f32, still.pixels, p.groups[0].pixels);
    try std.testing.expectEqual(@as(f32, -1), p.groups[0].pixels[0]);
    try std.testing.expect(p.groups[15].pixels[0] > p.groups[0].pixels[0]);
    b.padding = 10;
    const same = try video.prepare(a, b.source(&clock), 160, 256, cfg);
    try std.testing.expectEqual(p.groups[0].hash, same.groups[0].hash);
    b.reverse = true;
    const other = try video.prepare(a, b.source(&clock), 160, 256, cfg);
    try std.testing.expectEqualSlices(f64, p.times, other.times);
    try std.testing.expect(p.groups[0].hash != other.groups[0].hash);
    try std.testing.expectEqualStrings("\nFrame at 5.000 seconds: ", p.labels[15]);
}

test "prepare video: short and slow clips yield distinct available frames; truncated RGB and excessive work are refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: vision.Config = .{ .min_pixels = 0 };
    var b: Borrowed = .{};
    try std.testing.expectEqual(@as(usize, 1), (try video.prepare(a, b.source(&.{0}), 16, 16, cfg)).groups.len);
    const slow = try video.prepare(a, b.source(&.{ 0, 1, 2 }), 16, 16, cfg);
    try std.testing.expectEqualSlices(f64, &.{ 0, 1, 2 }, slow.times);
    const seen = b.got;
    try std.testing.expectError(error.VideoWorkLimit, video.prepare(a, b.source(&(@as([601]f64, @splat(0)))), 64, 16, cfg));
    try std.testing.expectEqual(seen, b.got);
    const uneven = [_]f64{ 0, 0.5, 1, 3.5, 4, 4.5 };
    const clip = try video.prepare(a, b.source(&uneven), 64, 16, cfg);
    try std.testing.expectEqualSlices(f64, &uneven, clip.times);
    try std.testing.expectEqualStrings("\nFrame at 3.500 seconds: ", clip.labels[3]);
    const sparse = try video.prepare(a, b.source(&uneven), 64, 4, cfg);
    try std.testing.expectEqualSlices(f64, &.{ 0, 1, 3.5, 4.5 }, sparse.times);
    const decoded = b.got;
    try std.testing.expectError(error.VideoTiming, video.prepare(a, b.source(&.{ 0, 1, 0.5 }), 64, 16, cfg));
    try std.testing.expectEqual(decoded, b.got);
    b.invalid = true;
    try std.testing.expectError(error.BadVideo, video.prepare(a, b.source(&.{0}), 16, 16, cfg));
}
