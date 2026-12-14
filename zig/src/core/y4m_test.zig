//! The Y4M writer against a byte-exact parser: headers, BT.709 planes, exact planar frames and every refusal.
const std = @import("std");
const y4m = @import("y4m.zig");

const Allocator = std.mem.Allocator;

const Stream = struct {
    gpa: Allocator,
    bytes: []u8,

    fn deinit(s: *Stream) void {
        s.gpa.free(s.bytes);
    }
};

/// A whole stream of RGB24 frames: header, each frame, finish.
fn stream(gpa: Allocator, options: y4m.Options, frames: []const []const u8) !Stream {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    var w = try y4m.Writer.init(gpa, &out.writer, options);
    defer w.deinit();
    try w.writeHeader();
    for (frames) |frame| try w.writeRgb24Frame(frame);
    try w.finish();
    return .{ .gpa = gpa, .bytes = try out.toOwnedSlice() };
}

const Parsed = struct {
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    chroma: y4m.Chroma,
    header: []const u8,
    frames: []const []const u8,

    fn deinit(p: *Parsed, gpa: Allocator) void {
        gpa.free(p.frames);
    }

    fn frameBytes(p: Parsed) usize {
        const pixels = p.width * p.height;
        return switch (p.chroma) {
            .yuv420p => pixels + (p.width / 2) * (p.height / 2) * 2,
            .yuv444p => pixels * 3,
        };
    }
};

/// The smallest verifier: every tag is known, and every frame's payload is sliced at the geometry's size.
fn parse(gpa: Allocator, bytes: []const u8) !Parsed {
    const nl = std.mem.indexOfScalar(u8, bytes, '\n') orelse return error.NoHeader;
    var p: Parsed = .{
        .width = 0,
        .height = 0,
        .fps_num = 0,
        .fps_den = 0,
        .chroma = undefined,
        .header = bytes[0..nl],
        .frames = &.{},
    };
    var chroma: ?y4m.Chroma = null;
    var saw_range = false;
    var saw_space = false;
    var it = std.mem.tokenizeScalar(u8, bytes[0..nl], ' ');
    try std.testing.expectEqualStrings("YUV4MPEG2", it.next() orelse "");
    while (it.next()) |token| {
        if (std.mem.startsWith(u8, token, "W")) {
            p.width = try std.fmt.parseInt(usize, token[1..], 10);
        } else if (std.mem.startsWith(u8, token, "H")) {
            p.height = try std.fmt.parseInt(usize, token[1..], 10);
        } else if (std.mem.startsWith(u8, token, "F")) {
            const colon = std.mem.indexOfScalar(u8, token, ':') orelse return error.BadFrameRate;
            p.fps_num = try std.fmt.parseInt(u32, token[1..colon], 10);
            p.fps_den = try std.fmt.parseInt(u32, token[colon + 1 ..], 10);
        } else if (std.mem.eql(u8, token, "C420jpeg") or std.mem.eql(u8, token, "XYSCSS=420JPEG")) {
            chroma = .yuv420p;
        } else if (std.mem.eql(u8, token, "C444") or std.mem.eql(u8, token, "XYSCSS=444")) {
            chroma = .yuv444p;
        } else if (std.mem.eql(u8, token, "XCOLORRANGE=LIMITED")) {
            saw_range = true;
        } else if (std.mem.eql(u8, token, "XCOLORSPACE=BT709")) {
            saw_space = true;
        } else if (!std.mem.eql(u8, token, "Ip") and !std.mem.eql(u8, token, "A1:1")) {
            return error.UnknownTag;
        }
    }
    p.chroma = chroma orelse return error.NoChroma;
    try std.testing.expect(p.width > 0 and p.height > 0);
    try std.testing.expect(p.fps_num > 0 and p.fps_den > 0);
    try std.testing.expect(saw_range and saw_space);
    const frame_len = p.frameBytes();
    var at = nl + 1;
    var list: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer list.deinit(gpa);
    while (at < bytes.len) {
        if (!std.mem.startsWith(u8, bytes[at..], "FRAME\n")) return error.BadMarker;
        at += "FRAME\n".len;
        if (frame_len > bytes.len - at) return error.Truncated;
        try list.append(gpa, bytes[at..][0..frame_len]);
        at += frame_len;
    }
    p.frames = try list.toOwnedSlice(gpa);
    return p;
}

/// A frame of one packed RGB24 colour.
fn solid(comptime w: usize, comptime h: usize, rgb: [3]u8) [w * h * 3]u8 {
    var frame: [w * h * 3]u8 = undefined;
    for (0..w * h) |i| {
        frame[i * 3] = rgb[0];
        frame[i * 3 + 1] = rgb[1];
        frame[i * 3 + 2] = rgb[2];
    }
    return frame;
}

/// The U and V bytes of one 4:4:4 1x1 frame, so rounding is read without subsampling.
fn chromaOf(gpa: Allocator, rgb: [3]u8) ![2]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var w = try y4m.Writer.init(gpa, &out.writer, .{ .width = 1, .height = 1, .fps_num = 1, .chroma = .yuv444p });
    defer w.deinit();
    const frame = solid(1, 1, rgb);
    try w.writeHeader();
    try w.writeRgb24Frame(&frame);
    try w.finish();
    var p = try parse(gpa, out.written());
    defer p.deinit(gpa);
    return .{ p.frames[0][1], p.frames[0][2] };
}

test "y4m: the 4:2:0 header is the exact YUV4MPEG2 line and a frame is the marker plus its planes" {
    const gpa = std.testing.allocator;
    const y = [_]u8{ 16, 17, 18, 19, 20, 21, 22, 23 };
    const u = [_]u8{ 128, 129 };
    const v = [_]u8{ 130, 131 };
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var w = try y4m.Writer.init(gpa, &out.writer, .{ .width = 4, .height = 2, .fps_num = 30000, .fps_den = 1001 });
    defer w.deinit();
    try w.writeHeader();
    try w.writeYuv420pFrame(&y, &u, &v);
    try w.finish();
    try std.testing.expectEqualStrings(
        "YUV4MPEG2 W4 H2 F30000:1001 Ip A1:1 C420jpeg XYSCSS=420JPEG XCOLORRANGE=LIMITED XCOLORSPACE=BT709",
        std.mem.sliceTo(out.written(), '\n'),
    );
    try std.testing.expectEqualStrings(
        "YUV4MPEG2 W4 H2 F30000:1001 Ip A1:1 C420jpeg XYSCSS=420JPEG XCOLORRANGE=LIMITED XCOLORSPACE=BT709\n" ++
            "FRAME\n" ++ "\x10\x11\x12\x13\x14\x15\x16\x17" ++ "\x80\x81" ++ "\x82\x83",
        out.written(),
    );
    var p = try parse(gpa, out.written());
    defer p.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), p.frames.len);
    try std.testing.expectEqualSlices(u8, &y, p.frames[0][0..8]);
    try std.testing.expectEqualSlices(u8, &u, p.frames[0][8..10]);
    try std.testing.expectEqualSlices(u8, &v, p.frames[0][10..12]);
}

test "y4m: 4:4:4 keeps odd sides and every plane byte" {
    const gpa = std.testing.allocator;
    const y = [_]u8{ 1, 2, 3, 4, 5, 6 };
    const u = [_]u8{ 7, 8, 9, 10, 11, 12 };
    const v = [_]u8{ 13, 14, 15, 16, 17, 18 };
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var w = try y4m.Writer.init(gpa, &out.writer, .{ .width = 3, .height = 2, .fps_num = 24, .chroma = .yuv444p });
    defer w.deinit();
    try w.writeHeader();
    try w.writeYuv444pFrame(&y, &u, &v);
    try w.finish();
    var p = try parse(gpa, out.written());
    defer p.deinit(gpa);
    try std.testing.expectEqual(y4m.Chroma.yuv444p, p.chroma);
    try std.testing.expectEqual(@as(usize, 3), p.width);
    try std.testing.expectEqual(@as(usize, 18), p.frames[0].len);
    try std.testing.expectEqualSlices(u8, &y, p.frames[0][0..6]);
    try std.testing.expectEqualSlices(u8, &u, p.frames[0][6..12]);
    try std.testing.expectEqualSlices(u8, &v, p.frames[0][12..18]);
}

test "y4m: BT.709 limited-range primaries land on their known planes" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { rgb: [3]u8, y: u8, u: u8, v: u8 }{
        .{ .rgb = .{ 0, 0, 0 }, .y = 16, .u = 128, .v = 128 },
        .{ .rgb = .{ 255, 255, 255 }, .y = 235, .u = 128, .v = 128 },
        .{ .rgb = .{ 128, 128, 128 }, .y = 126, .u = 128, .v = 128 },
        .{ .rgb = .{ 255, 0, 0 }, .y = 62, .u = 102, .v = 240 },
        .{ .rgb = .{ 0, 255, 0 }, .y = 172, .u = 42, .v = 26 },
        .{ .rgb = .{ 0, 0, 255 }, .y = 31, .u = 240, .v = 118 },
    };
    for (cases) |case| {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var w = try y4m.Writer.init(gpa, &out.writer, .{ .width = 2, .height = 2, .fps_num = 1 });
        defer w.deinit();
        const frame = solid(2, 2, case.rgb);
        try w.writeHeader();
        try w.writeRgb24Frame(&frame);
        try w.finish();
        var p = try parse(gpa, out.written());
        defer p.deinit(gpa);
        try std.testing.expectEqualSlices(u8, &.{ case.y, case.y }, p.frames[0][0..2]);
        try std.testing.expectEqualSlices(u8, &.{ case.y, case.y }, p.frames[0][2..4]);
        try std.testing.expectEqual(case.u, p.frames[0][4]);
        try std.testing.expectEqual(case.v, p.frames[0][5]);
    }
}

test "y4m: chroma rounding is symmetric across zero for complementary primaries" {
    const gpa = std.testing.allocator;
    const red = try chromaOf(gpa, .{ 255, 0, 0 });
    const cyan = try chromaOf(gpa, .{ 0, 255, 255 });
    try std.testing.expectEqual(@as(u8, 102), red[0]);
    try std.testing.expectEqual(@as(u8, 240), red[1]);
    try std.testing.expectEqual(@as(u8, 154), cyan[0]);
    try std.testing.expectEqual(@as(u8, 16), cyan[1]);
    // Red and cyan are complements: equal magnitudes either side of 128, not a +1 bias on the negative side.
    try std.testing.expectEqual(@as(i32, 128) - @as(i32, red[0]), @as(i32, cyan[0]) - 128);
    try std.testing.expectEqual(@as(i32, red[1]) - 128, 128 - @as(i32, cyan[1]));
}

test "y4m: 4:2:0 chroma is the rounded mean of the four pixels' 4:4:4 chroma" {
    const gpa = std.testing.allocator;
    const colors = [_][3]u8{ .{ 255, 0, 0 }, .{ 0, 0, 255 }, .{ 0, 255, 0 }, .{ 0, 0, 0 } };
    var chroma: [4][2]u8 = undefined;
    for (colors, 0..) |color, i| {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var w = try y4m.Writer.init(gpa, &out.writer, .{ .width = 1, .height = 1, .fps_num = 1, .chroma = .yuv444p });
        defer w.deinit();
        const frame = solid(1, 1, color);
        try w.writeHeader();
        try w.writeRgb24Frame(&frame);
        try w.finish();
        var p = try parse(gpa, out.written());
        defer p.deinit(gpa);
        chroma[i] = .{ p.frames[0][1], p.frames[0][2] };
    }
    var frame: [12]u8 = undefined;
    for (colors, 0..) |color, i| {
        frame[i * 3] = color[0];
        frame[i * 3 + 1] = color[1];
        frame[i * 3 + 2] = color[2];
    }
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var w = try y4m.Writer.init(gpa, &out.writer, .{ .width = 2, .height = 2, .fps_num = 1 });
    defer w.deinit();
    try w.writeHeader();
    try w.writeRgb24Frame(&frame);
    try w.finish();
    var p = try parse(gpa, out.written());
    defer p.deinit(gpa);
    var us: u32 = 0;
    var vs: u32 = 0;
    for (chroma) |c| {
        us += c[0];
        vs += c[1];
    }
    try std.testing.expectEqual(@as(u8, @intCast(@divTrunc(us + 2, 4))), p.frames[0][4]);
    try std.testing.expectEqual(@as(u8, @intCast(@divTrunc(vs + 2, 4))), p.frames[0][5]);
}

test "y4m: refused geometry is named, and an oversized budget never multiplies past its checks" {
    const gpa = std.testing.allocator;
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try std.testing.expectError(error.InvalidWidth, y4m.Writer.init(gpa, &out.writer, .{ .width = 0, .height = 2, .fps_num = 1 }));
    try std.testing.expectError(error.InvalidHeight, y4m.Writer.init(gpa, &out.writer, .{ .width = 2, .height = 0, .fps_num = 1 }));
    try std.testing.expectError(error.InvalidFps, y4m.Writer.init(gpa, &out.writer, .{ .width = 2, .height = 2, .fps_num = 0 }));
    try std.testing.expectError(error.InvalidFps, y4m.Writer.init(gpa, &out.writer, .{ .width = 2, .height = 2, .fps_num = 1, .fps_den = 0 }));
    try std.testing.expectError(error.OddDimensions, y4m.Writer.init(gpa, &out.writer, .{ .width = 3, .height = 2, .fps_num = 1 }));
    try std.testing.expectError(error.OddDimensions, y4m.Writer.init(gpa, &out.writer, .{ .width = 2, .height = 3, .fps_num = 1 }));
    try std.testing.expectError(error.TooLarge, y4m.Writer.init(gpa, &out.writer, .{ .width = 32768, .height = 32768, .fps_num = 1 }));
    try std.testing.expectError(error.TooLarge, y4m.Writer.init(gpa, &out.writer, .{ .width = 32769, .height = 2, .fps_num = 1 }));
}

test "y4m: frames before a header, a second header and frames after finish refuse in order" {
    const gpa = std.testing.allocator;
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var w = try y4m.Writer.init(gpa, &out.writer, .{ .width = 2, .height = 2, .fps_num = 1 });
    defer w.deinit();
    const frame = solid(2, 2, .{ 10, 20, 30 });
    try std.testing.expectError(error.NotStarted, w.writeRgb24Frame(&frame));
    try std.testing.expectError(error.NotStarted, w.finish());
    try w.writeHeader();
    try std.testing.expectError(error.Started, w.writeHeader());
    try w.writeRgb24Frame(&frame);
    try w.finish();
    try std.testing.expectError(error.Finished, w.writeRgb24Frame(&frame));
    try w.finish();
}

test "y4m: a mismatched RGB buffer or plane refuses and poisons later writes" {
    const gpa = std.testing.allocator;
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var w = try y4m.Writer.init(gpa, &out.writer, .{ .width = 2, .height = 2, .fps_num = 1 });
    defer w.deinit();
    try w.writeHeader();
    const black = solid(2, 2, .{ 0, 0, 0 });
    const four: [4]u8 = @splat(0);
    try std.testing.expectError(error.BufferSize, w.writeYuv420pFrame(&four, &[_]u8{ 1, 2 }, &[_]u8{1}));
    try std.testing.expectError(error.Failed, w.writeHeader());
    try std.testing.expectError(error.Failed, w.writeRgb24Frame(&black));

    var out2: std.Io.Writer.Allocating = .init(gpa);
    defer out2.deinit();
    var w2 = try y4m.Writer.init(gpa, &out2.writer, .{ .width = 2, .height = 2, .fps_num = 1 });
    defer w2.deinit();
    try w2.writeHeader();
    try std.testing.expectError(error.BufferSize, w2.writeRgb24Frame(&[_]u8{ 0, 1, 2, 3, 4 }));
    try std.testing.expectError(error.Failed, w2.writeRgb24Frame(&black));

    var out3: std.Io.Writer.Allocating = .init(gpa);
    defer out3.deinit();
    var w444 = try y4m.Writer.init(gpa, &out3.writer, .{ .width = 2, .height = 2, .fps_num = 1, .chroma = .yuv444p });
    defer w444.deinit();
    try w444.writeHeader();
    const zeros: [4]u8 = @splat(0);
    try std.testing.expectError(error.Chroma, w444.writeYuv420pFrame(&zeros, &[_]u8{1}, &[_]u8{1}));
}

test "y4m: allocation failure at the first row scratch is OutOfMemory, with nothing left behind" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try std.testing.expectError(
        error.OutOfMemory,
        y4m.Writer.init(failing.allocator(), &out.writer, .{ .width = 4, .height = 4, .fps_num = 1 }),
    );
}

test "y4m: two frames stay two frames, and finish leaves the sink's bytes whole" {
    const gpa = std.testing.allocator;
    const red = solid(4, 4, .{ 255, 0, 0 });
    const blue = solid(4, 4, .{ 0, 0, 255 });
    var s = try stream(gpa, .{ .width = 4, .height = 4, .fps_num = 30 }, &.{ &red, &blue });
    defer s.deinit();
    var p = try parse(gpa, s.bytes);
    defer p.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), p.frames.len);
    try std.testing.expectEqual(@as(u32, 30), p.fps_num);
    try std.testing.expectEqual(@as(u32, 1), p.fps_den);
    try std.testing.expectEqual(@as(usize, 24), p.frames[0].len);
}
