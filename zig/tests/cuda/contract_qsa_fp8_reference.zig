//! Independent BF16-to-E4M3FN encoding reference for FP8 QSA producer checks.
const std = @import("std");

fn decodePositiveE4m3(code: u8) f64 {
    const exponent: u8 = (code >> 3) & 0x0f;
    const fraction: f64 = @floatFromInt(code & 0x07);
    if (exponent == 0) return fraction / 512.0;
    return (1.0 + fraction / 8.0) * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(exponent)) - 7.0);
}

/// Independently model E4M3FN round-to-nearest conversion, including overflow-to-NaN.
fn encodeE4m3(x: f64) u8 {
    const bits: u64 = @bitCast(x);
    const sign: u8 = if (bits >> 63 != 0) 0x80 else 0;
    if (std.math.isNan(x)) return sign | 0x7f;
    const value = @abs(x);
    // The 464 midpoint rounds to 448, then 466 overflows to NaN.
    if (value > 464.0) return sign | 0x7f;
    var best: u8 = 0;
    var distance = value;
    for (1..0x7f) |raw| {
        const code: u8 = @intCast(raw);
        const candidate = decodePositiveE4m3(code);
        const candidate_distance = @abs(value - candidate);
        if (candidate_distance < distance or
            (candidate_distance == distance and code & 1 == 0 and best & 1 != 0))
        {
            best = code;
            distance = candidate_distance;
        }
    }
    return sign | best;
}

fn decodeBf16(word: u16) f64 {
    const bits: u32 = @as(u32, word) << 16;
    const value: f32 = @bitCast(bits);
    return @floatCast(value);
}

/// Compare FP8 bytes with an independent f64 E4M3FN encoding of their BF16 controls.
pub fn expectBf16Encoding(bf16_bytes: []const u8, fp8_bytes: []const u8) !void {
    if (bf16_bytes.len != fp8_bytes.len * 2) return error.PoolEncodingLengthMismatch;
    for (fp8_bytes, 0..) |actual, i| {
        const word = std.mem.readInt(u16, bf16_bytes[i * 2 ..][0..2], .little);
        const expected = encodeE4m3(decodeBf16(word));
        if (actual != expected) return error.PoolEncodingMismatch;
    }
}

/// Pin edge behavior of the reference independently of the CUDA producer's output distribution.
pub fn verifyEncoderEdges() !void {
    const negative_zero = std.math.copysign(@as(f64, 0), -1);
    const cases = [_]struct { x: f64, code: u8 }{
        .{ .x = 0, .code = 0x00 },
        .{ .x = negative_zero, .code = 0x80 },
        .{ .x = 1, .code = 0x38 },
        .{ .x = -1, .code = 0xb8 },
        .{ .x = std.math.pow(f64, 2, -9), .code = 0x01 },
        .{ .x = std.math.pow(f64, 2, -10), .code = 0x00 },
        .{ .x = 3 * std.math.pow(f64, 2, -10), .code = 0x02 },
        .{ .x = 1.0625, .code = 0x38 },
        .{ .x = 1.1875, .code = 0x3a },
        .{ .x = 1.9375, .code = 0x40 },
        .{ .x = 448, .code = 0x7e },
        .{ .x = 449, .code = 0x7e },
        .{ .x = 464, .code = 0x7e },
        .{ .x = 466, .code = 0x7f },
        .{ .x = 480, .code = 0x7f },
        .{ .x = 500, .code = 0x7f },
        .{ .x = -1e30, .code = 0xff },
        .{ .x = std.math.inf(f64), .code = 0x7f },
        .{ .x = -std.math.inf(f64), .code = 0xff },
        .{ .x = std.math.nan(f64), .code = 0x7f },
        .{ .x = -std.math.nan(f64), .code = 0xff },
    };
    for (cases) |case| if (encodeE4m3(case.x) != case.code) return error.E4m3ReferenceEdgeMismatch;
}
