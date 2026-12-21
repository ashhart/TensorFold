//! Pure SiOQ v0.9.8 codebook math, ABI checks, and CRC/hash helpers for DeepSeek-V4.1.
const std = @import("std");
const builtin = @import("builtin");

pub const CPT_LUT_I8: [64]i8 = .{
    -120, -105, -95, -88, -82, -77, -72, -68,
    -64,  -60,  -57, -54, -51, -48, -45, -42,
    -39,  -36,  -34, -31, -29, -26, -24, -21,
    -19,  -16,  -13, -11, -8,  -6,  -3,  0,
    3,    6,    8,   11,  13,  16,  19,  21,
    24,   26,   29,  31,  34,  36,  39,  42,
    45,   48,   51,  54,  57,  60,  64,  68,
    72,   77,   82,  88,  95,  105, 120, 0,
};

/// Direct-to-INT8 universal 25-level POP25 codebook (SIOQ_CB_POP25 = 8).
pub fn pop25EvalI8(state16: u16) i8 {
    const m: u32 = (@as(u32, state16) *% 0xCBAC1FED +% 0x9E3779B9) >> 8;
    return @as(i8, @intCast(@popCount(m))) - 12;
}

/// Evaluates the 64-entry symmetric INT8 CPT codebook for a 16-bit trellis state.
pub fn cptEvalI8(state16: u16) i8 {
    const p1: u32 = (@as(u32, state16) *% 0x9E3779B1 +% 0x243F6A88) >> 27;
    const p2: u32 = (@as(u32, state16) *% 0x85EBCA77 +% 0xB7E15162) >> 27;
    return CPT_LUT_I8[p1 + p2];
}

/// Decodes an 8-element PRQ-I8 group from a 16-bit signed seed.
pub fn prqDecode8I8(seed: u16) [8]i8 {
    const base: u32 = @as(u32, seed & 0x7FFF);
    const sign: i32 = if ((seed & 0x8000) != 0) -1 else 1;
    var h0: u32 = base *% 0x9E3779B1 +% 0x85EBCA77;
    h0 ^= h0 >> 16;
    h0 *%= 0x7FEB352D;
    h0 ^= h0 >> 15;
    var h1: u32 = base *% 0xC2B2AE3D +% 0x27D4EB2F;
    h1 ^= h1 >> 15;
    h1 *%= 0x165667B1;
    h1 ^= h1 >> 16;
    return .{
        @intCast(sign * @as(i32, CPT_LUT_I8[(h0 >> 0) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h0 >> 6) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h0 >> 12) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h0 >> 18) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h1 >> 0) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h1 >> 6) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h1 >> 12) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h1 >> 18) & 63])),
    };
}

/// Validates that a SiOQ v0.9.8 layout ABI value is recognized (0..13 or canonical=16).
pub fn isValidLayoutAbi(abi: u32) bool {
    return abi <= 13 or abi == 16;
}

const crc32c_table: [256]u32 = blk: {
    @setEvalBranchQuota(10000);
    var t: [256]u32 = undefined;
    for (0..256) |i| {
        var c_val: u32 = @intCast(i);
        for (0..8) |_| {
            c_val = if ((c_val & 1) != 0) (c_val >> 1) ^ 0x82F63B78 else c_val >> 1;
        }
        t[i] = c_val;
    }
    break :blk t;
};

/// Castagnoli CRC32C with ARMv8 hardware acceleration when available.
pub fn crc32c(data: []const u8) u32 {
    if (comptime builtin.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(builtin.cpu.features, .crc)) {
        var crc: u32 = 0xFFFF_FFFF;
        var i: usize = 0;
        while (i + 8 <= data.len) : (i += 8) {
            const word = std.mem.readInt(u64, data[i..][0..8], .little);
            crc = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
                : [out] "=r" (-> u32),
                : [in] "r" (crc),
                  [val] "r" (word),
            );
        }
        while (i < data.len) : (i += 1) {
            const byte: u32 = data[i];
            crc = asm ("crc32cb %[out:w], %[in:w], %[val:w]"
                : [out] "=r" (-> u32),
                : [in] "r" (crc),
                  [val] "r" (byte),
            );
        }
        return ~crc;
    }
    var crc: u32 = 0xFFFF_FFFF;
    for (data) |b| {
        crc = crc32c_table[(crc ^ b) & 0xFF] ^ (crc >> 8);
    }
    return ~crc;
}

/// 128-bit prefix fingerprint built from two independent XxHash64 lanes over token IDs.
pub fn prefixHash128(tokens: []const u32) [16]u8 {
    const raw = std.mem.sliceAsBytes(tokens);
    const lo = std.hash.XxHash64.hash(0x510C_4B56_0000_0001, raw);
    const hi = std.hash.XxHash64.hash(0x9E37_79B9_7F4A_7C15, raw);
    var out: [16]u8 = undefined;
    std.mem.writeInt(u64, out[0..8], lo, .little);
    std.mem.writeInt(u64, out[8..16], hi, .little);
    return out;
}
