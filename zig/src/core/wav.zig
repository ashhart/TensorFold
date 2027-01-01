//! WAV in and out for the codec; reference clips resample through core/audio.zig.
const std = @import("std");

pub const Audio = struct {
    rate: u32,
    samples: []f32, // mono

    pub fn deinit(a: Audio, gpa: std.mem.Allocator) void {
        gpa.free(a.samples);
    }
};

/// RIFF WAVE: PCM 8 / 16 / 24 / 32-bit or IEEE float32, any channel count (averaged to mono).
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Audio {
    if (bytes.len < 12 or !std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..12], "WAVE")) return error.NotWav;
    var at: usize = 12;
    var fmt_tag: u16 = 0;
    var channels: u16 = 0;
    var rate: u32 = 0;
    var bits: u16 = 0;
    var data: ?[]const u8 = null;
    while (at + 8 <= bytes.len) {
        const id = bytes[at..][0..4];
        const len = std.mem.readInt(u32, bytes[at + 4 ..][0..4], .little);
        const body = bytes[at + 8 .. @min(bytes.len, at + 8 + len)];
        if (std.mem.eql(u8, id, "fmt ")) {
            if (body.len < 16) return error.BadWav;
            fmt_tag = std.mem.readInt(u16, body[0..2], .little);
            channels = std.mem.readInt(u16, body[2..4], .little);
            rate = std.mem.readInt(u32, body[4..8], .little);
            bits = std.mem.readInt(u16, body[14..16], .little);
            // extensible
            if (fmt_tag == 0xFFFE and body.len >= 26) fmt_tag = std.mem.readInt(u16, body[24..26], .little);
        } else if (std.mem.eql(u8, id, "data")) {
            data = body;
        }
        at += 8 + @as(usize, len) + (len & 1);
    }
    const d = data orelse return error.BadWav;
    if (channels == 0 or rate == 0) return error.BadWav;
    const out = switch (fmt_tag) {
        1 => switch (bits) {
            8 => try decodeSamples(u8, gpa, d, channels),
            16 => try decodeSamples(i16, gpa, d, channels),
            24 => try decodeSamples(i24, gpa, d, channels),
            32 => try decodeSamples(i32, gpa, d, channels),
            else => return error.UnsupportedWav,
        },
        3 => if (bits == 32) try decodeSamples(f32, gpa, d, channels) else return error.UnsupportedWav,
        else => return error.UnsupportedWav,
    };
    return .{ .rate = rate, .samples = out };
}

fn decodeSamples(comptime Sample: type, gpa: std.mem.Allocator, data: []const u8, channels: usize) ![]f32 {
    const bps = @bitSizeOf(Sample) / 8;
    const divisor: f32 = @floatFromInt(channels);
    const out = try gpa.alloc(f32, data.len / (bps * channels));
    var offset: usize = 0;
    for (out) |*o| {
        var sum: f32 = 0;
        for (0..channels) |_| {
            const p = data[offset..][0..bps];
            const v: f32 = switch (Sample) {
                u8 => (@as(f32, @floatFromInt(p[0])) - 128.0) / 128.0,
                i16 => @as(f32, @floatFromInt(std.mem.readInt(i16, p, .little))) / 32768.0,
                i24 => @as(f32, @floatFromInt(std.mem.readInt(i24, p, .little))) / 8388608.0,
                i32 => @as(f32, @floatFromInt(std.mem.readInt(i32, p, .little))) / 2147483648.0,
                f32 => @bitCast(std.mem.readInt(u32, p, .little)),
                else => unreachable,
            };
            sum += v;
            offset += bps;
        }
        o.* = sum / divisor;
    }
    return out;
}

/// 16-bit PCM mono: round(clamp(x, -1, 1) * 32767) (the oracle's write_wav).
pub fn encode16(gpa: std.mem.Allocator, samples: []const f32, rate: u32) ![]u8 {
    const n = samples.len;
    const pcm_bytes = std.math.mul(usize, n, 2) catch return error.OutOfMemory;
    const total = std.math.add(usize, 44, pcm_bytes) catch return error.OutOfMemory;
    const out = try gpa.alloc(u8, total);
    header(out[0..44], rate, n);
    for (samples, 0..) |s, i| {
        const v: i16 = @intFromFloat(@round(std.math.clamp(s, -1.0, 1.0) * 32767.0));
        std.mem.writeInt(i16, out[44 + 2 * i ..][0..2], v, .little);
    }
    return out;
}

/// A 16-bit mono header for n samples (streaming writers patch the sizes at the end; n = 0x7FFFFFF0 for unknown).
pub fn header(h: *[44]u8, rate: u32, n: usize) void {
    const data_len: u32 = @intCast(@min(n *| 2, 0xFFFFFFF0));
    @memcpy(h[0..4], "RIFF");
    std.mem.writeInt(u32, h[4..8], data_len +% 36, .little);
    @memcpy(h[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, h[16..20], 16, .little);
    std.mem.writeInt(u16, h[20..22], 1, .little);
    std.mem.writeInt(u16, h[22..24], 1, .little);
    std.mem.writeInt(u32, h[24..28], rate, .little);
    std.mem.writeInt(u32, h[28..32], rate *| 2, .little);
    std.mem.writeInt(u16, h[32..34], 2, .little);
    std.mem.writeInt(u16, h[34..36], 16, .little);
    @memcpy(h[36..40], "data");
    std.mem.writeInt(u32, h[40..44], data_len, .little);
}

pub fn pcm16(samples: []const f32, out: []u8) void {
    for (samples, 0..) |s, i| {
        const v: i16 = @intFromFloat(@round(std.math.clamp(s, -1.0, 1.0) * 32767.0));
        std.mem.writeInt(i16, out[2 * i ..][0..2], v, .little);
    }
}

/// torchaudio.functional.resample(x, from, to) for a float32 waveform, shared with the speech route (core/audio.zig).
pub const resample = @import("audio.zig").resample;

test "a written 16-bit WAV parses back to its samples, clamped and rounded" {
    const gpa = std.testing.allocator;
    const x = [_]f32{ 0, 0.5, -0.5, 1.5, -2.0, 1.0 / 32767.0 };
    const bytes = try encode16(gpa, &x, 22050);
    defer gpa.free(bytes);
    const a = try parse(gpa, bytes);
    defer a.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 22050), a.rate);
    const want = [_]i16{ 0, 16384, -16384, 32767, -32767, 1 };
    for (a.samples, want) |s, w| try std.testing.expectEqual(@as(f32, @floatFromInt(w)) / 32768.0, s);
}

test "voice WAV: a huge trailing chunk cannot overflow the RIFF advance" {
    var bytes: [44]u8 = undefined;
    header(&bytes, 44100, 0);
    @memcpy(bytes[36..40], "JUNK");
    std.mem.writeInt(u32, bytes[40..44], 0xFFFFFFF8, .little);
    try std.testing.expectError(error.BadWav, parse(std.testing.allocator, &bytes));
}

test "voice WAV: a truncated maximal data chunk is bounded by the available bytes" {
    var bytes: [46]u8 = @splat(0);
    header(bytes[0..44], 44100, 1);
    std.mem.writeInt(u32, bytes[40..44], 0xFFFFFFFF, .little);
    const audio = try parse(std.testing.allocator, &bytes);
    defer audio.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 1), audio.samples.len);
    try std.testing.expectEqual(@as(f32, 0), audio.samples[0]);
}

fn expectFixture(comptime T: type, channels: u16, samples: []const T, want: []const f32) !void {
    const gpa = std.testing.allocator;
    const size = @bitSizeOf(T) / 8;
    const bytes = try gpa.alloc(u8, 44 + size * samples.len);
    defer gpa.free(bytes);
    header(bytes[0..44], 48000, 0);
    std.mem.writeInt(u32, bytes[4..8], @intCast(bytes.len - 8), .little);
    std.mem.writeInt(u16, bytes[20..22], if (T == f32) 3 else 1, .little);
    std.mem.writeInt(u16, bytes[22..24], channels, .little);
    std.mem.writeInt(u16, bytes[32..34], channels * size, .little);
    std.mem.writeInt(u32, bytes[28..32], 48000 * @as(u32, channels) * size, .little);
    std.mem.writeInt(u16, bytes[34..36], size * 8, .little);
    std.mem.writeInt(u32, bytes[40..44], @intCast(bytes.len - 44), .little);
    const Bits = @Int(.unsigned, @bitSizeOf(T));
    for (samples, 0..) |v, i| std.mem.writeInt(Bits, bytes[44 + size * i ..][0..size], @bitCast(v), .little);
    const audio = try parse(gpa, bytes);
    defer audio.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 48000), audio.rate);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(audio.samples));
}

test "WAV sample formats preserve downmix bits and discard partial frames" {
    try expectFixture(u8, 2, &.{ 0, 255, 128, 192, 7 }, &.{ -1.0 / 256.0, 0.25 });
    try expectFixture(i16, 2, &.{ -32768, 0, 16384, 8192, 7 }, &.{ -0.5, 0.375 });
    try expectFixture(i24, 2, &.{ -8388608, 0, 4194304, 2097152, 7 }, &.{ -0.5, 0.375 });
    try expectFixture(i32, 2, &.{ -2147483648, 0, 1073741824, 536870912, 7 }, &.{ -0.5, 0.375 });
    try expectFixture(f32, 3, &.{ 16777216.0, 1.0, -16777216.0, 0.75, -0.25, 1.0, 7 }, &.{ 0.0, 0.5 });
    try expectFixture(f32, 1, &.{ -0.0, 0.5 }, &.{ 0.0, 0.5 });
}

test "WAV header saturates byte rate and sample byte count on extreme inputs" {
    var h: [44]u8 = undefined;
    header(&h, 0x8000_0000, 1);
    try std.testing.expectEqual(std.math.maxInt(u32), std.mem.readInt(u32, h[28..32], .little));
    header(&h, 16000, std.math.maxInt(usize));
    try std.testing.expectEqual(@as(u32, 0xFFFFFFF0), std.mem.readInt(u32, h[40..44], .little));
}
