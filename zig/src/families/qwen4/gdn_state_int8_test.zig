//! The resting INT8 codec: bounded round trips, half-even ties, symmetric codes and fail-closed framing checks.
const std = @import("std");
const q8 = @import("gdn_state_int8.zig");
const t = std.testing;
const a = t.allocator;
const shape: q8.Shape = .{ .heads = 2, .value_dim = 3, .key_dim = 8 };

fn fill(out: []f32, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (out, 0..) |*x, i| x.* = (r.float(f32) * 2 - 1) * std.math.pow(f32, 10, @floatFromInt(@as(i32, @intCast(i % 7)) - 3));
}

fn framed(src: []const f32) ![]u8 {
    const frame = try a.alloc(u8, try shape.frameBytes());
    errdefer a.free(frame);
    try q8.encode(shape, src, frame);
    return frame;
}

test "Qwen4 GDN state int8: round trip stays within half a step of every value channel" {
    var src: [48]f32 = undefined;
    var back: [48]f32 = undefined;
    for (0..16) |seed| {
        fill(&src, seed);
        const frame = try framed(&src);
        defer a.free(frame);
        try t.expectEqual(@as(usize, q8.header_bytes + 6 * 4 + 48), frame.len);
        try q8.decode(frame, shape, &back);
        for (0..6) |ch| {
            var amax: f32 = 0;
            for (src[ch * 8 ..][0..8]) |x| amax = @max(amax, @abs(x));
            const scale = q8.channelScale(amax);
            for (src[ch * 8 ..][0..8], back[ch * 8 ..][0..8]) |x, y| {
                try t.expect(@abs(x - y) <= scale * 0.5 + @abs(x) * 0x1p-22);
                try t.expect(std.math.sign(y) == 0 or std.math.sign(x) == std.math.sign(y));
            }
        }
    }
}

test "Qwen4 GDN state int8: deterministic half-even codes, symmetric grid and exact channel peaks" {
    try t.expectEqual(@as(f32, 2), q8.roundHalfEven(2.5));
    try t.expectEqual(@as(f32, 4), q8.roundHalfEven(3.5));
    try t.expectEqual(@as(f32, -2), q8.roundHalfEven(-2.5));
    try t.expectEqual(@as(f32, -4), q8.roundHalfEven(-3.5));
    try t.expectEqual(@as(f32, 0), q8.roundHalfEven(0.5));
    try t.expectEqual(@as(f32, 1), q8.roundHalfEven(0.5000001));
    try t.expectEqual(@as(f32, 126), q8.roundHalfEven(126.4));
    var src: [48]f32 = @splat(0);
    // channel 0 peaks at 127 so its scale is exactly 1 and k + 0.5 lands on a tie
    src[0] = 127;
    src[1] = -127;
    src[2] = 2.5;
    src[3] = -2.5;
    src[4] = 3.5;
    src[5] = 0.5;
    src[6] = -0.5;
    src[7] = 1.5;
    const frame = try framed(&src);
    defer a.free(frame);
    const codes = frame[q8.header_bytes + 6 * 4 ..];
    const want = [_]i8{ 127, -127, 2, -2, 4, 0, 0, 2 };
    for (want, codes[0..8]) |w, got| try t.expectEqual(w, @as(i8, @bitCast(got)));
    const again = try framed(&src);
    defer a.free(again);
    try t.expectEqualSlices(u8, frame, again);
    var back: [48]f32 = undefined;
    try q8.decode(frame, shape, &back);
    try t.expectEqual(@as(f32, 127), back[0]);
    try t.expectEqual(@as(f32, -127), back[1]);
    for (src[8..], back[8..]) |x, y| try t.expectEqual(x, y);
}

test "Qwen4 GDN state int8: zero and subnormal channels round-trip without a division by zero" {
    var src: [48]f32 = @splat(0);
    const tiny = std.math.floatTrueMin(f32);
    src[8] = tiny;
    src[9] = -tiny * 3;
    const frame = try framed(&src);
    defer a.free(frame);
    const scale0: f32 = @bitCast(std.mem.readInt(u32, frame[q8.header_bytes..][0..4], .little));
    try t.expectEqual(@as(f32, 0), scale0);
    var back: [48]f32 = @splat(1);
    try q8.decode(frame, shape, &back);
    for (src, back) |x, y| try t.expectEqual(x, y);
}

test "Qwen4 GDN state int8: NaN, Inf and unrepresentable peaks are refused before any frame byte is written" {
    var src: [48]f32 = @splat(0.25);
    const out = try a.alloc(u8, try shape.frameBytes());
    defer a.free(out);
    for ([_]f32{ std.math.nan(f32), -std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        src[17] = bad;
        @memset(out, 0xa5);
        try t.expectError(error.NonFinite, q8.encode(shape, &src, out));
        for (out) |byte| try t.expectEqual(@as(u8, 0xa5), byte);
    }
    // the largest finite peak either frames a finite grid or is refused; it never decodes to Inf
    src[17] = -std.math.floatMax(f32);
    var back: [48]f32 = undefined;
    if (q8.encode(shape, &src, out)) {
        try q8.decode(out, shape, &back);
        for (back) |x| try t.expect(std.math.isFinite(x));
    } else |err| try t.expectEqual(error.OutOfRange, err);
}

test "Qwen4 GDN state int8: shapes and lengths that disagree are refused on encode and decode" {
    var src: [48]f32 = undefined;
    fill(&src, 7);
    const frame = try framed(&src);
    defer a.free(frame);
    try t.expectError(error.BadShape, (q8.Shape{ .heads = 0, .value_dim = 3, .key_dim = 8 }).frameBytes());
    try t.expectError(error.BadShape, (q8.Shape{ .heads = 2, .value_dim = 3, .key_dim = 0 }).elements());
    try t.expectError(error.ShapeMismatch, q8.encode(shape, src[0..47], frame));
    try t.expectError(error.FrameLength, q8.encode(shape, &src, frame[0 .. frame.len - 1]));
    var back: [48]f32 = undefined;
    try t.expectError(error.ShapeMismatch, q8.decode(frame, shape, back[0..40]));
    try t.expectError(error.ShapeMismatch, q8.decode(frame, .{ .heads = 3, .value_dim = 2, .key_dim = 8 }, &back));
    try t.expectError(error.ShapeMismatch, q8.decode(frame, .{ .heads = 2, .value_dim = 6, .key_dim = 4 }, &back));
    try t.expectError(error.FrameLength, q8.verify(frame[0 .. q8.header_bytes - 1], shape));
    try t.expectError(error.FrameLength, q8.verify(frame[0 .. frame.len - 1], shape));
}

test "Qwen4 GDN state int8: every corrupted header, scale, code or body byte is refused without a write" {
    var src: [48]f32 = undefined;
    fill(&src, 11);
    const frame = try framed(&src);
    defer a.free(frame);
    var back: [48]f32 = @splat(9);
    const cases = [_]struct { at: usize, err: q8.Error }{
        .{ .at = 0, .err = error.BadMagic },
        .{ .at = 4, .err = error.BadVersion },
        .{ .at = 6, .err = error.BadReserved },
        .{ .at = 9, .err = error.ShapeMismatch },
        .{ .at = 21, .err = error.BadReserved },
        .{ .at = 25, .err = error.BadChecksum },
        .{ .at = q8.header_bytes + 2, .err = error.BadChecksum },
        .{ .at = frame.len - 1, .err = error.BadChecksum },
    };
    for (cases) |c| {
        frame[c.at] ^= 0x40;
        try t.expectError(c.err, q8.decode(frame, shape, &back));
        frame[c.at] ^= 0x40;
        for (back) |x| try t.expectEqual(@as(f32, 9), x);
    }
    try q8.verify(frame, shape);
    const reseal = struct {
        fn run(f: []u8) void {
            var crc = std.hash.Crc32.init();
            crc.update(f[0..24]);
            crc.update(f[q8.header_bytes..]);
            std.mem.writeInt(u32, f[24..28], crc.final(), .little);
        }
    }.run;
    const scale_at = q8.header_bytes + 4;
    const saved = frame[scale_at..][0..4].*;
    for ([_]f32{ -1, std.math.nan(f32), std.math.inf(f32), -0.0, std.math.floatMax(f32) }) |bad| {
        std.mem.writeInt(u32, frame[scale_at..][0..4], @bitCast(bad), .little);
        reseal(frame);
        try t.expectError(error.BadScale, q8.decode(frame, shape, &back));
    }
    frame[scale_at..][0..4].* = saved;
    const code_at = q8.header_bytes + 6 * 4 + 3;
    frame[code_at] = 0x80;
    reseal(frame);
    try t.expectError(error.BadCode, q8.decode(frame, shape, &back));
    for (back) |x| try t.expectEqual(@as(f32, 9), x);
}
