//! X-Cfg-Gamma for every f32 the metadata can hold, and unchanged text for the gammas a request may send.
const std = @import("std");
const Conn = @import("http_conn.zig").Conn;
const speech_metadata = @import("speech_metadata.zig");
const Metadata = speech_metadata.Metadata;
const testing = std.testing;

fn gammaHeader(gamma: f32, out: []u8) ![]const u8 {
    var c = try Conn.init(testing.allocator, -1, "speech metadata");
    defer c.deinit();
    c.version = "HTTP/1.1";
    try (Metadata{ .enabled = false, .cfg_gamma = gamma }).add(&c);
    @memcpy(out[0..c.out.items.len], c.out.items);
    return out[0..c.out.items.len];
}

test "speech metadata: X-Cfg-Gamma prints the widest f32 values whole" {
    const wide = [_]f32{ std.math.floatMax(f32), -std.math.floatMax(f32), std.math.floatMin(f32), -std.math.floatTrueMin(f32), -1.1754942e-38 };
    for (wide) |g| {
        var got: [128]u8 = undefined;
        var want: [128]u8 = undefined;
        try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "X-Cfg-Gamma: {d}\r\n", .{g}), try gammaHeader(g, &got));
    }
    var got: [128]u8 = undefined;
    try testing.expectEqualStrings("X-Cfg-Gamma: 340282350000000000000000000000000000000\r\n", try gammaHeader(std.math.floatMax(f32), &got));
}

test "speech metadata: the gammas a request may send keep their header text" {
    const cases = [_]struct { f32, []const u8 }{ .{ 1, "1" }, .{ 1.25, "1.25" }, .{ 2.5, "2.5" }, .{ 3, "3" }, .{ 5, "5" } };
    for (cases) |case| {
        var got: [128]u8 = undefined;
        var want: [64]u8 = undefined;
        try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "X-Cfg-Gamma: {s}\r\n", .{case[1]}), try gammaHeader(case[0], &got));
    }
}

test "speech metadata: every f32 exponent, edge mantissas and random bit patterns fit the gamma buffer" {
    var buf: [speech_metadata.gamma_text_bytes]u8 = undefined;
    var longest: usize = 0;
    const mantissas = [_]u32{ 0, 1, 0x2AAAAA, 0x400000, 0x555555, 0x7FFFFE, 0x7FFFFF };
    for (0..256) |exponent| for (mantissas) |mantissa| for ([_]u32{ 0, 1 }) |sign| {
        const bits: u32 = sign << 31 | @as(u32, @intCast(exponent)) << 23 | mantissa;
        longest = @max(longest, (try std.fmt.bufPrint(&buf, "{d}", .{@as(f32, @bitCast(bits))})).len);
    };
    var prng = std.Random.DefaultPrng.init(0x5eed_6a33);
    for (0..200_000) |_| {
        const g: f32 = @bitCast(prng.random().int(u32));
        longest = @max(longest, (try std.fmt.bufPrint(&buf, "{d}", .{g})).len);
    }
    try testing.expect(longest > 24 and longest <= speech_metadata.gamma_text_bytes);
}
