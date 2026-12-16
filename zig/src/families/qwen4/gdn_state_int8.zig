//! Resting GDN recurrent states as value-axis symmetric INT8: an f32 scale per value channel, framed and checked.
const std = @import("std");

pub const magic: [4]u8 = "TFG8".*;
pub const version: u16 = 1;
/// Magic, version, reserved, three dimensions, reserved, then a CRC-32 over the header's first 24 bytes and body.
pub const header_bytes: usize = 28;
/// The largest code; -128 is never written, so every code has its negation and the grid is symmetric.
pub const code_max: i8 = 127;

pub const Error = error{
    BadShape,
    ShapeMismatch,
    FrameLength,
    NonFinite,
    OutOfRange,
    BadMagic,
    BadVersion,
    BadReserved,
    BadChecksum,
    BadScale,
    BadCode,
};

/// A recurrent state's geometry: `heads` value heads of `value_dim` channels, each a row of `key_dim` f32.
pub const Shape = struct {
    heads: u32,
    value_dim: u32,
    key_dim: u32,

    /// Value channels, one scale each.
    pub fn channels(s: Shape) Error!usize {
        if (s.heads == 0 or s.value_dim == 0 or s.key_dim == 0) return error.BadShape;
        return std.math.mul(usize, s.heads, s.value_dim) catch error.BadShape;
    }

    pub fn elements(s: Shape) Error!usize {
        return std.math.mul(usize, try s.channels(), s.key_dim) catch error.BadShape;
    }

    /// Bytes of one framed state: header, f32 scales, then one i8 code per element.
    pub fn frameBytes(s: Shape) Error!usize {
        const scales = std.math.mul(usize, try s.channels(), 4) catch return error.BadShape;
        const body = std.math.add(usize, scales, try s.elements()) catch return error.BadShape;
        return std.math.add(usize, header_bytes, body) catch error.BadShape;
    }
};

/// Round to nearest with ties to even; exact for every finite |v| below 2^23, which a code's quotient always is.
pub fn roundHalfEven(v: f32) f32 {
    const low = @floor(v);
    const diff = v - low;
    if (diff > 0.5) return low + 1;
    if (diff < 0.5) return low;
    return if (@mod(low, 2) == 0) low else low + 1;
}

/// The scale of one channel from its largest magnitude; a tiny nonzero channel keeps the smallest subnormal scale.
pub fn channelScale(amax: f32) f32 {
    if (amax == 0) return 0;
    const scale = amax / @as(f32, code_max);
    return if (scale == 0) std.math.floatTrueMin(f32) else scale;
}

/// The code of one element, from its channel's nonzero scale.
pub fn code(x: f32, scale: f32) i8 {
    const q = roundHalfEven(x / scale);
    return @intFromFloat(std.math.clamp(q, -@as(f32, code_max), @as(f32, code_max)));
}

fn header(s: Shape) [header_bytes]u8 {
    var h: [header_bytes]u8 = @splat(0);
    @memcpy(h[0..4], &magic);
    std.mem.writeInt(u16, h[4..6], version, .little);
    std.mem.writeInt(u32, h[8..12], s.heads, .little);
    std.mem.writeInt(u32, h[12..16], s.value_dim, .little);
    std.mem.writeInt(u32, h[16..20], s.key_dim, .little);
    return h;
}

fn checksum(head: []const u8, body: []const u8) u32 {
    var crc = std.hash.Crc32.init();
    crc.update(head[0..24]);
    crc.update(body);
    return crc.final();
}

/// Frames one state into `out` (exactly `shape.frameBytes()` long); refuses NaN, Inf and unrepresentable scales.
pub fn encode(shape: Shape, src: []const f32, out: []u8) Error!void {
    const n = try shape.channels();
    const k: usize = shape.key_dim;
    if (src.len != try shape.elements()) return error.ShapeMismatch;
    if (out.len != try shape.frameBytes()) return error.FrameLength;
    for (src) |x| if (!std.math.isFinite(x)) return error.NonFinite;
    const scales = out[header_bytes..][0 .. n * 4];
    const codes = out[header_bytes + n * 4 ..];
    for (0..n) |ch| {
        const row = src[ch * k ..][0..k];
        var amax: f32 = 0;
        for (row) |x| amax = @max(amax, @abs(x));
        const scale = channelScale(amax);
        if (!std.math.isFinite(scale * @as(f32, code_max))) return error.OutOfRange;
        std.mem.writeInt(u32, scales[ch * 4 ..][0..4], @bitCast(scale), .little);
        const dst = codes[ch * k ..][0..k];
        for (row, dst) |x, *q| q.* = if (scale == 0) 0 else @bitCast(code(x, scale));
    }
    const h = header(shape);
    @memcpy(out[0..header_bytes], &h);
    std.mem.writeInt(u32, out[24..28], checksum(out[0..header_bytes], out[header_bytes..]), .little);
}

/// Every check decode makes before it writes: framing, geometry, checksum, finite scales and codes in range.
pub fn verify(frame: []const u8, shape: Shape) Error!void {
    const n = try shape.channels();
    const k: usize = shape.key_dim;
    if (frame.len < header_bytes) return error.FrameLength;
    if (!std.mem.eql(u8, frame[0..4], &magic)) return error.BadMagic;
    if (std.mem.readInt(u16, frame[4..6], .little) != version) return error.BadVersion;
    if (std.mem.readInt(u16, frame[6..8], .little) != 0 or std.mem.readInt(u32, frame[20..24], .little) != 0) return error.BadReserved;
    const want = header(shape);
    if (!std.mem.eql(u8, frame[8..20], want[8..20])) return error.ShapeMismatch;
    if (frame.len != try shape.frameBytes()) return error.FrameLength;
    if (std.mem.readInt(u32, frame[24..28], .little) != checksum(frame[0..header_bytes], frame[header_bytes..])) return error.BadChecksum;
    const scales = frame[header_bytes..][0 .. n * 4];
    const codes = frame[header_bytes + n * 4 ..];
    for (0..n) |ch| {
        const scale: f32 = @bitCast(std.mem.readInt(u32, scales[ch * 4 ..][0..4], .little));
        if (std.math.signbit(scale) or !std.math.isFinite(scale * @as(f32, code_max))) return error.BadScale;
        for (codes[ch * k ..][0..k]) |byte| {
            const q: i8 = @bitCast(byte);
            if (q < -code_max or (scale == 0 and q != 0)) return error.BadCode;
        }
    }
}

/// Writes the f32 state a verified frame holds into `out`; nothing is written unless every check passed.
pub fn decode(frame: []const u8, shape: Shape, out: []f32) Error!void {
    if (out.len != try shape.elements()) return error.ShapeMismatch;
    try verify(frame, shape);
    const n = try shape.channels();
    const k: usize = shape.key_dim;
    const scales = frame[header_bytes..][0 .. n * 4];
    const codes = frame[header_bytes + n * 4 ..];
    for (0..n) |ch| {
        const scale: f32 = @bitCast(std.mem.readInt(u32, scales[ch * 4 ..][0..4], .little));
        for (codes[ch * k ..][0..k], out[ch * k ..][0..k]) |byte, *x| x.* = @as(f32, @floatFromInt(@as(i8, @bitCast(byte)))) * scale;
    }
}
