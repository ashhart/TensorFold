//! GLM-5.3's reduced-precision and M5 kernel choices: each off by default, so default replies keep main's arithmetic.
const std = @import("std");
const env = @import("sys").environment;

pub const CoreQuant = enum { bf16, fp8, int4 };
pub const kv_fp8_name = "TF_GLM_DSA_KV_FP8";
pub const core_quant_name = "TF_GLM_DSA_CORE_QUANT";
pub const m5_name = "TF_GLM_DSA_M5";

/// FP8 latent and index caches for an EXL3 checkpoint; unset or 0 keeps bf16 caches.
pub fn kvFp8(raw: ?[]const u8) env.Error!bool {
    return env.value(bool, kv_fp8_name, raw, false);
}

/// An EXL3 checkpoint's core dense weights: unset or bf16 keeps the stored bf16; fp8 or int4 requantize at load.
pub fn coreQuant(raw: ?[]const u8) env.Error!CoreQuant {
    return @fromBackingInt(@intCast(try env.value(u8, core_quant_name, raw, 0)));
}

/// M5 NAX dense, MLA, index and EXL3 expert kernels on a Mac with tensor units; unset or 0 keeps main's kernels.
pub fn m5(raw: ?[]const u8) env.Error!bool {
    return env.value(bool, m5_name, raw, false);
}

pub fn readKvFp8() env.Error!bool {
    return kvFp8(env.rawText(kv_fp8_name));
}

pub fn readCoreQuant() env.Error!CoreQuant {
    return coreQuant(env.rawText(core_quant_name));
}

pub fn readM5() env.Error!bool {
    return m5(env.rawText(m5_name));
}

test "glm_dsa precision: unset keeps bf16 caches, bf16 core weights and main's kernels" {
    try std.testing.expect(!try kvFp8(null));
    try std.testing.expectEqual(CoreQuant.bf16, try coreQuant(null));
    try std.testing.expect(!try m5(null));
    try std.testing.expect(!try kvFp8("0") and !try m5("0"));
}

test "glm_dsa precision: each lossy or reordered choice needs its explicit value" {
    try std.testing.expect(try kvFp8("1"));
    try std.testing.expect(try m5("1"));
    for ([_]CoreQuant{ .bf16, .fp8, .int4 }) |q| try std.testing.expectEqual(q, try coreQuant(@tagName(q)));
}

test "glm_dsa precision: malformed values are refused by name, never read as on or off" {
    for ([_][]const u8{ "", "true", "2", "on" }) |v| {
        try std.testing.expectError(error.InvalidEnvironment, kvFp8(v));
        try std.testing.expectError(error.InvalidEnvironment, m5(v));
    }
    for ([_][]const u8{ "", "BF16", "fp4", "int8", "1" }) |v| try std.testing.expectError(error.InvalidEnvironment, coreQuant(v));
}
