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

test "encoder: openWithAudio refuses invalid container and audio parameters before loading" {
    const webm: tfvideo.EncoderOptions = .{ .width = 64, .height = 48, .fps_num = 24, .container = .webm };
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.openWithAudio(webm, .{}));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.openWithAudio(options, .{ .sample_rate = 0 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.openWithAudio(options, .{ .sample_rate = 4000 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.openWithAudio(options, .{ .sample_rate = 192000 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.openWithAudio(options, .{ .channels = 0 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.openWithAudio(options, .{ .channels = 3 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.openWithAudio(options, .{ .bitrate = 600000 }));
    try std.testing.expectError(error.Invalid, tfvideo.Encoder.openWithAudio(.{ .width = 65, .height = 48, .fps_num = 24 }, .{}));
}

test "encoder: a frame's byte count is checked multiplication at both ends" {
    try std.testing.expectEqual(@as(usize, 64 * 48 * 3), try tfvideo.frameBytes(64, 48));
    try std.testing.expectEqual(@as(usize, 2 * 2 * 3), try tfvideo.frameBytes(2, 2));
    try std.testing.expectError(error.Invalid, tfvideo.frameBytes(std.math.maxInt(u32), std.math.maxInt(u32)));
}

test "encoder: a host without libtfvideo names the missing library, and an older one names the missing symbols" {
    const installed = tfvideo.version() != null;
    if (!installed) {
        try std.testing.expect(!tfvideo.audioEncoderAvailable());
        try std.testing.expectError(error.NoLibrary, tfvideo.requireAudioEncoder());
        try std.testing.expectError(error.NoLibrary, tfvideo.Encoder.open(options));
        try std.testing.expectError(error.NoLibrary, tfvideo.Encoder.openWithAudio(options, .{}));
        return;
    }
    if (tfvideo.audioEncoderAvailable()) {
        try tfvideo.requireAudioEncoder();
    } else {
        try std.testing.expectError(error.EncoderUnavailable, tfvideo.requireAudioEncoder());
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
    const samples: [4]f32 = @splat(0.0);
    try std.testing.expectError(error.State, encoder.writeAudioF32(&samples));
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

    if (!tfvideo.boundedAvailable() or std.mem.indexOf(u8, bytes, "avcC") == null) return;
    const bounded = try tfvideo.Video.openBounded(bytes, tfvideo.sequence_limits);
    defer bounded.close();
    try std.testing.expectEqual(@as(usize, frames), bounded.times.len);
    try std.testing.expect(bounded.times[frames - 1] < 0.25);
    sink.seen = 0;
    try bounded.frames(&.{0}, &sink);
    try std.testing.expectEqual(@as(usize, 1), sink.seen);

    const tail = try lastMp4SampleOffset(bytes, frames);
    const damaged = try std.testing.allocator.dupe(u8, bytes);
    defer std.testing.allocator.free(damaged);
    // Break the last AVC packet's NAL length without changing the container's timeline.
    std.mem.writeInt(u32, damaged[tail..][0..4], 0x7fff_ffff, .big);
    const bad = try tfvideo.Video.openBounded(damaged, tfvideo.sequence_limits);
    defer bad.close();
    try std.testing.expectEqualSlices(f64, bounded.times, bad.times);
    sink.seen = 0;
    bad.frames(&.{0}, &sink) catch |err| {
        try std.testing.expect(err == error.Decode or err == error.VideoTiming);
        try std.testing.expectEqual(@as(usize, 1), sink.seen);
        return;
    };
    return error.TestUnexpectedResult;
}

// The generated MP4 has one track with its last sample at the end of the media data box.
fn lastMp4SampleOffset(bytes: []const u8, frames: usize) !usize {
    const mdat = std.mem.indexOf(u8, bytes, "mdat") orelse return error.TestUnexpectedResult;
    const stsz = std.mem.lastIndexOf(u8, bytes, "stsz") orelse return error.TestUnexpectedResult;
    try std.testing.expect(mdat >= 4 and stsz + 16 <= bytes.len);
    const end = mdat - 4 + @as(usize, std.mem.readInt(u32, bytes[mdat - 4 ..][0..4], .big));
    try std.testing.expect(end > mdat + 4 and end <= stsz);
    try std.testing.expectEqual(frames, @as(usize, std.mem.readInt(u32, bytes[stsz + 12 ..][0..4], .big)));
    var size: usize = std.mem.readInt(u32, bytes[stsz + 8 ..][0..4], .big);
    if (size == 0) {
        const off = stsz + 16 + (frames - 1) * 4;
        try std.testing.expect(off + 4 <= bytes.len);
        size = std.mem.readInt(u32, bytes[off..][0..4], .big);
    }
    try std.testing.expect(size >= 4 and size <= end - mdat - 4);
    return end - size;
}
