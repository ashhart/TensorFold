//! GLM-5.3's reduced-precision, M5 kernel and index coverage choices: each off by default, keeping main's arithmetic.
const std = @import("std");
const env = @import("sys").environment;

pub const CoreQuant = enum { bf16, fp8, int4 };
pub const kv_fp8_name = "TF_GLM_DSA_KV_FP8";
pub const core_quant_name = "TF_GLM_DSA_CORE_QUANT";
pub const m5_name = "TF_GLM_DSA_M5";
pub const index_coverage_name = "TF_GLM_DSA_INDEX_COVERAGE";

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

/// The legacy blocked index scan over every visible key; unset or 0 keeps main's grid.
pub fn indexCoverage(raw: ?[]const u8) env.Error!bool {
    return env.value(bool, index_coverage_name, raw, false);
}

/// Through position 2047 top-k keeps every visible key, so the blocked scan runs from last position 2048 on.
pub fn indexScans(last_pos: u32) bool {
    return last_pos >= 2048;
}

/// Legacy blocked scan threadgroups (256 keys each): main's last_pos / 512 + 1, or every visible key when covering.
pub fn legacyIndexGroups(last_pos: u32, coverage: bool) u32 {
    return if (coverage) last_pos / 256 + 1 else last_pos / 512 + 1;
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

pub fn readIndexCoverage() env.Error!bool {
    return indexCoverage(env.rawText(index_coverage_name));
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

test "glm_dsa precision: index coverage is off unless exactly 1" {
    try std.testing.expect(!try indexCoverage(null));
    try std.testing.expect(!try indexCoverage("0"));
    try std.testing.expect(try indexCoverage("1"));
    for ([_][]const u8{ "", "true", "2", "on", " " }) |v| try std.testing.expectError(error.InvalidEnvironment, indexCoverage(v));
}

test "glm_dsa precision: a malformed index coverage value is refused at startup by its name" {
    const Fake = struct {
        pub fn get(_: @This(), name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, index_coverage_name)) "yes" else null;
        }
    };
    const why = (try env.refusal(std.testing.allocator, Fake{}, .{ .metal = true })).?;
    defer std.testing.allocator.free(why);
    try std.testing.expect(std.mem.startsWith(u8, why, index_coverage_name ++ "=\"yes\""));
}

test "glm_dsa precision: unset or 0 keeps main's index grid at 2048 and 4096; 1 covers every visible key" {
    try std.testing.expect(!indexScans(2047));
    try std.testing.expect(indexScans(2048) and indexScans(4096));
    // last position, main's groups, full groups, main's first unscored key
    const cases = [_][4]u32{ .{ 2047, 4, 8, 1024 }, .{ 2048, 5, 9, 1280 }, .{ 4096, 9, 17, 2304 } };
    for (cases) |x| {
        for ([_]?[]const u8{ null, "0" }) |raw| {
            const groups = legacyIndexGroups(x[0], try indexCoverage(raw));
            try std.testing.expectEqual(x[1], groups);
            try std.testing.expectEqual(x[3], groups * 256);
            try std.testing.expect(groups * 256 <= x[0]);
        }
        const full = legacyIndexGroups(x[0], try indexCoverage("1"));
        try std.testing.expectEqual(x[2], full);
        try std.testing.expect(full * 256 > x[0] and (full - 1) * 256 <= x[0]);
    }
}
