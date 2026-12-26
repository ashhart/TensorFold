//! The stored codes and scale bytes as exact values, and each format's weight before any rounding.
const exact = @import("exact.zig");
const Exact = exact.Exact;

/// OCP E4M3FN: sign, four exponent bits (bias 7), three mantissa bits; 0x7f and 0xff are NaN, no infinity.
pub fn e4m3(code: u8) Exact {
    const mag = code & 0x7f;
    if (mag == 0x7f) return Exact.not_a_number;
    const e: i32 = mag >> 3;
    const m: u128 = mag & 7;
    if (e == 0) return .{ .negative = code >= 0x80, .mant = m, .exp = -9 };
    return .{ .negative = code >= 0x80, .mant = 8 + m, .exp = e - 10 };
}

/// E2M1 in the low four bits: 0, 0.5, 1, 1.5, 2, 3, 4, 6, then their negatives from code 8 (-0) up. No NaN.
pub fn e2m1(code: u8) Exact {
    const e: i32 = (code >> 1) & 3;
    const m: u128 = code & 1;
    if (e == 0) return .{ .negative = code & 8 != 0, .mant = m, .exp = -1 };
    return .{ .negative = code & 8 != 0, .mant = 2 + m, .exp = e - 2 };
}

/// E2M1 under ModelOpt's e2m1_nz5 map, which reads code 8, the negative zero, as +5.
pub fn e2m1Nz5(code: u8) Exact {
    return if (code & 15 == 8) .{ .mant = 5 } else e2m1(code);
}

/// A UE8M0 scale byte: 2^(byte - 127), never zero or infinite; 255 is NaN. Byte 0 is subnormal in fp32.
pub fn ue8m0(byte: u8) Exact {
    return if (byte == 255) Exact.not_a_number else Exact.power(@as(i32, byte) - 127);
}

/// An MXFP8 weight. fp32 holds it without rounding, or it is past fp32's range and becomes an infinity.
pub fn mxfp8(code: u8, scale: u8) Exact {
    return e4m3(code).mul(ue8m0(scale));
}

/// An MXFP4 weight, in fp32 as `mxfp8`.
pub fn mxfp4(code: u8, scale: u8) Exact {
    return e2m1(code).mul(ue8m0(scale));
}

/// An NVFP4 weight before its projection's global scale: an E2M1 code under an E4M3 scale, exact in bf16.
pub fn nvfp4(code: u8, scale: u8) Exact {
    return e2m1(code).mul(e4m3(scale));
}

/// A block FP8 weight: an E4M3 code under a stored fp32 scale (bf16 and fp16 scales widen without loss).
pub fn blockFp8(code: u8, scale: f32) Exact {
    return e4m3(code).mul(Exact.fromF32(scale));
}

/// NVFP4 as the loaders store it: the product with `global` rounded to fp32, then that rounded to bf16.
pub fn nvfp4Bf16(code: u8, scale: u8, global: f32) u16 {
    const product = nvfp4(code, scale).mul(Exact.fromF32(global)).round(exact.fp32);
    return @intCast(Exact.from(exact.fp32, product).round(exact.bf16));
}
