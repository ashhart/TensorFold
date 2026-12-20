//! `finishOwned` against the per-pixel map `finish` runs: identity paths move the buffer, mapped paths copy and free.
const std = @import("std");
const picture = @import("picture.zig");

/// The per-pixel map `finish` ran before its identity path: orientation, then alpha over white.
fn finishReference(a: std.mem.Allocator, s: picture.Samples) !picture.Rgb {
    const w, const h = picture.orientedSize(s);
    const out = try a.alloc(u8, w * h * 3);
    for (0..h) |y| for (0..w) |x| {
        const sx, const sy = picture.orientedFrom(s, x, y);
        const px = s.data[(sy * s.width + sx) * s.channels ..][0..s.channels];
        const alpha: u8 = if (s.channels == 4) px[3] else 255;
        for (out[(y * w + x) * 3 ..][0..3], px[0..3]) |*c, v| c.* = picture.overWhite(v, alpha);
    };
    return .{ .width = w, .height = h, .pixels = out };
}

test "finishOwned moves an unwarped RGB buffer into the output, and copies and frees every mapped path" {
    const a = std.testing.allocator;
    const cases = [_]struct { channels: usize, orientation: u32 }{
        .{ .channels = 3, .orientation = 1 }, // moved: the identity pixel map
        .{ .channels = 3, .orientation = 9 },
        .{ .channels = 3, .orientation = 3 }, // copied: rotated
        .{ .channels = 4, .orientation = 1 }, // copied: alpha over white
        .{ .channels = 4, .orientation = 7 },
    };
    for (cases) |k| {
        const data = try a.alloc(u8, 4 * 5 * k.channels);
        for (data, 0..) |*b, i| b.* = @intCast((i * 37 + i / 4) % 256);
        const s: picture.Samples = .{
            .width = 4,
            .height = 5,
            .channels = k.channels,
            .data = data,
            .orientation = k.orientation,
        };
        var want = try finishReference(a, s);
        defer want.deinit(a);
        var got = try picture.finishOwned(a, s); // mapped paths free `data` here
        defer got.deinit(a);
        try std.testing.expectEqual(want.width, got.width);
        try std.testing.expectEqual(want.height, got.height);
        try std.testing.expect(std.mem.eql(u8, want.pixels, got.pixels));
        if (k.channels == 3 and (k.orientation < 2 or k.orientation > 8))
            try std.testing.expectEqual(data.ptr, got.pixels.ptr)
        else
            try std.testing.expect(got.pixels.ptr != data.ptr);
    }
    // a buffer padded past the picture can not move: the output's free must own the whole allocation
    const padded = try a.alloc(u8, 3 * 2 * 3 + 8);
    for (padded, 0..) |*b, i| b.* = @intCast(i % 256);
    const want_padded = try a.dupe(u8, padded[0 .. 3 * 2 * 3]);
    defer a.free(want_padded);
    const padded_ptr = padded.ptr;
    const s: picture.Samples = .{ .width = 3, .height = 2, .channels = 3, .data = padded, .orientation = 1 };
    var got = try picture.finishOwned(a, s);
    defer got.deinit(a);
    try std.testing.expectEqual(@as(usize, 3 * 2 * 3), got.pixels.len);
    try std.testing.expect(got.pixels.ptr != padded_ptr);
    try std.testing.expect(std.mem.eql(u8, want_padded, got.pixels));
}
