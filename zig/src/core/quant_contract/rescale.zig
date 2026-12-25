//! The decoders' shortcut: a code read as value / 2^shift times a factor 2^shift * scale, and where it is exact.
const exact = @import("exact.zig");
const codes = @import("codes.zig");
const Exact = exact.Exact;

/// E4M3 bits placed in an fp16 word read as value / 2^8: the exponent biases are 7 and 15.
pub const fp8_shift = 8;
/// E2M1 bits placed in an fp16 word read as value / 2^14: the exponent biases are 1 and 15.
pub const fp4_shift = 14;

/// The last scale byte a shortcut decodes: 246 for FP8, 240 for FP4. One further, its factor is 2^128.
pub fn lastScale(shift: u8) u8 {
    return 254 - shift;
}

/// The shortcut's fp32 word at any byte. Past `lastScale` a zero code gives NaN and every other an infinity.
pub fn shortcut(code: Exact, byte: u8, shift: u8) u64 {
    const small = code.mul(Exact.power(-@as(i32, shift)));
    const factor = codes.ue8m0(byte).mul(Exact.power(shift)).round(exact.fp32);
    return small.mul(Exact.from(exact.fp32, factor)).round(exact.fp32);
}

/// The factor's word as (byte + shift) << 23, as some decoders form it: past byte 255 the sum leaves its field.
pub fn addedFactor(byte: u8, shift: u8) u32 {
    return (@as(u32, byte) + shift) << 23;
}
