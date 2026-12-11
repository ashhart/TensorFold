//! libtfvideo's incremental encoder: geometry refusals always, an encode/decode round trip when an encoder exists.
const std = @import("std");
const tfvideo = @import("tfvideo.zig");

const options: tfvideo.EncoderOptions = .{ .width = 64, .height = 48, .fps_num = 24 };

test "encoder: geometry, fps and quality are refused before any library is opened" {
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 0, .height = 48, .fps_num = 24 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 64, .height = 0, .fps_num = 24 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 65, .height = 48, .fps_num = 24 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 64, .height = 47, .fps_num = 24 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 64, .height = 48, .fps_num = 0 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 64, .height = 48, .fps_num = 24, .fps_den = 0 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 64, .height = 48, .fps_num = std.math.maxInt(u32) }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 64, .height = 48, .fps_num = 24, .fps_den = std.math.maxInt(u32) }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 64, .height = 48, .fps_num = 24, .quality = 101 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.open(.{ .width = 32769, .height = 48, .fps_num = 24 }));
}

test "encoder: a frame's byte count is checked multiplication at both ends" {
    try std.testing.expectEqual(@as(usize, 64 * 48 * 3), try tfvideo.frameBytes(64, 48));
    try std.testing.expectEqual(@as(usize, 2 * 2 * 3), try tfvideo.frameBytes(2, 2));
    try std.testing.expectError(error.Invalid, tfvideo.frameBytes(std.math.maxInt(u32), std.math.maxInt(u32)));
}

test "encoder: a host without libtfvideo names the missing library, and an older one names the missing symbols" {
    const installed = tfvideo.version() != null;
    if (!installed) {
        try std.testing.expectError(error.NoLibrary, tfvideo.Encoder.open(options));
        return;
    }
    var encoder = tfvideo.Encoder.open(options) catch |err| switch (err) {
        // An older or encoder-less library: decode still works, encode refuses.
        error.EncoderUnavailable, error.NoEncoder, error.GplEncoder => return,
        else => return err,
    };
    defer encoder.deinit();
    try std.testing.expectError(error.Size, encoder.writeRgb24Frame(&[_]u8{}));
    const short: [64]u8 = @splat(0);
    try std.testing.expectError(error.Size, encoder.writeRgb24Frame(&short));
}

test "encoder: RGB24 frames round-trip through the decoder with BT.709 metadata" {
    var encoder = tfvideo.Encoder.open(.{ .width = 64, .height = 48, .fps_num = 30000, .fps_den = 1001, .quality = 80 }) catch |err| switch (err) {
        error.NoLibrary => {
            std.debug.print("skipping: libtfvideo is not installed on this host\n", .{});
            return error.SkipZigTest;
        },
        error.EncoderUnavailable, error.NoEncoder, error.GplEncoder => {
            std.debug.print("skipping: this host's libtfvideo has no permitted encoder\n", .{});
            return error.SkipZigTest;
        },
        else => return err,
    };
    defer encoder.deinit();
    const frames = 5;
    var rgb: [64 * 48 * 3]u8 = undefined;
    for (0..frames) |k| {
        for (0..48) |y| for (0..64) |x| {
            const o = (y * 64 + x) * 3;
            rgb[o] = if (k == 0) 255 else @intCast((x * 4 + k * 7) & 255);
            rgb[o + 1] = if (k == 0) 0 else @intCast((y * 5 + k * 3) & 255);
            rgb[o + 2] = if (k == 0) 0 else @intCast(((x + y) * 2 + k) & 255);
        };
        try encoder.writeRgb24Frame(&rgb);
    }
    const bytes = try encoder.finish();
    defer encoder.freeOutput(bytes);
    try std.testing.expect(bytes.len > 0);
    const nclx = std.mem.indexOf(u8, bytes, "nclx") orelse return error.TestUnexpectedResult;
    try std.testing.expect(nclx + 11 <= bytes.len);
    const primaries = std.mem.readInt(u16, bytes[nclx + 4 ..][0..2], .big);
    const transfer = std.mem.readInt(u16, bytes[nclx + 6 ..][0..2], .big);
    const matrix = std.mem.readInt(u16, bytes[nclx + 8 ..][0..2], .big);
    try std.testing.expectEqual(@as(u16, 1), primaries);
    try std.testing.expectEqual(@as(u16, 1), transfer);
    try std.testing.expectEqual(@as(u16, 1), matrix);
    try std.testing.expectEqual(@as(u8, 0), bytes[nclx + 10] & 0x80);

    var video = tfvideo.Video.open(bytes) catch |err| switch (err) {
        error.NoDecoder => {
            // e.g. SVT-AV1 encoded but this build has no libdav1d: the bytes are fine, this host cannot decode.
            std.debug.print("skipping decode: this libtfvideo has no decoder for the encoded stream\n", .{});
            return error.SkipZigTest;
        },
        else => return err,
    };
    defer video.close();
    try std.testing.expectEqual(@as(i64, frames), video.info.frames);
    try std.testing.expectEqual(@as(c_int, 64), video.info.width);
    try std.testing.expectEqual(@as(c_int, 48), video.info.height);
    try std.testing.expectEqual(@as(c_int, 30000), video.info.rate_num);
    try std.testing.expectEqual(@as(c_int, 1001), video.info.rate_den);
    const Sink = struct {
        seen: usize = 0,
        pub fn take(s: *@This(), k: usize, data: []const u8, width: usize, height: usize, stride: usize) !void {
            try std.testing.expectEqual(@as(usize, 0), k);
            try std.testing.expect(width == 64 and height == 48 and stride >= 64 * 3);
            try std.testing.expect(data.len >= 64 * 3);
            try std.testing.expect(data[0] > 150 and data[1] < 100 and data[2] < 100); // the red first frame
            s.seen += 1;
        }
    };
    var sink: Sink = .{};
    try video.frames(&.{0}, &sink);
    try std.testing.expectEqual(@as(usize, 1), sink.seen);
}
