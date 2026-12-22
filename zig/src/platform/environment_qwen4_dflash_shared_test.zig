//! Strict startup admission for the shared two-reader Qwen4 DFlash2 pass.
const std = @import("std");
const e = @import("environment.zig");
const name = "TF_QWEN4_DFLASH_SHARED_2";
const Fixture = struct {
    raw: ?[]const u8,
    pub fn get(f: @This(), key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, name)) f.raw else null;
    }
};
const refused = [_][]const u8{ "", " ", "\t", "2", "true", "on", " 1", "1 ", "01" };

test "environment: TF_QWEN4_DFLASH_SHARED_2 is exact 0/1, off when unset, and refuses blank" {
    try std.testing.expect(!e.rule(name).blank_default);
    try std.testing.expectEqual(@as(?u64, null), try e.parse(name, null));
    try std.testing.expectEqual(false, try e.value(bool, name, null, false));
    try std.testing.expectEqual(false, try e.value(bool, name, "0", false));
    try std.testing.expectEqual(true, try e.value(bool, name, "1", false));
    for (refused) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, e.parse(name, raw));
        try std.testing.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
        try std.testing.expectError(error.InvalidEnvironment, e.checkScope(.common, Fixture{ .raw = raw }));
    }
}

test "environment: TF_QWEN4_DFLASH_SHARED_2 startup refusal names the flag on Metal and CUDA" {
    const a = std.testing.allocator;
    for ([_]?[]const u8{ null, "0", "1" }) |raw| {
        try std.testing.expect((try e.refusal(a, Fixture{ .raw = raw }, .{ .metal = true })) == null);
        try std.testing.expect((try e.refusal(a, Fixture{ .raw = raw }, .{ .cuda = true })) == null);
    }
    for (refused) |raw| for ([_]e.Flags{ .{ .metal = true }, .{ .cuda = true } }) |flags| {
        const why = (try e.refusal(a, Fixture{ .raw = raw }, flags)).?;
        defer a.free(why);
        try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
    };
}

test "environment: TF_X_DECODE_FEEDBACK is exact 0/1, off when unset, and refuses blank on CUDA" {
    const key = "TF_X_DECODE_FEEDBACK";
    const CudaFix = struct {
        raw: ?[]const u8,
        pub fn get(f: @This(), k: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, k, key)) f.raw else null;
        }
    };
    const a = std.testing.allocator;
    try std.testing.expect(!e.rule(key).blank_default);
    try std.testing.expectEqual(@as(?u64, null), try e.parse(key, null));
    try std.testing.expectEqual(false, try e.value(bool, key, null, false));
    try std.testing.expectEqual(false, try e.value(bool, key, "0", false));
    try std.testing.expectEqual(true, try e.value(bool, key, "1", false));
    for ([_]?[]const u8{ null, "0", "1" }) |raw| {
        try std.testing.expect((try e.refusal(a, CudaFix{ .raw = raw }, .{ .cuda = true })) == null);
    }
    for (refused) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, e.parse(key, raw));
        try std.testing.expectError(error.InvalidEnvironment, e.value(bool, key, raw, false));
        try std.testing.expectError(error.InvalidEnvironment, e.checkScope(.cuda, CudaFix{ .raw = raw }));
        const why = (try e.refusal(a, CudaFix{ .raw = raw }, .{ .cuda = true })).?;
        defer a.free(why);
        try std.testing.expect(std.mem.indexOf(u8, why, key) != null);
    }
}

test "environment: TF_QWEN4_METAL_GPU_SAMPLE_VERIFY is exact 0/1, off when unset, and refuses blank on Metal" {
    const key = "TF_QWEN4_METAL_GPU_SAMPLE_VERIFY";
    const MetalFix = struct {
        raw: ?[]const u8,
        pub fn get(f: @This(), k: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, k, key)) f.raw else null;
        }
    };
    const a = std.testing.allocator;
    try std.testing.expect(!e.rule(key).blank_default);
    try std.testing.expectEqual(@as(?u64, null), try e.parse(key, null));
    try std.testing.expectEqual(false, try e.value(bool, key, null, false));
    try std.testing.expectEqual(false, try e.value(bool, key, "0", false));
    try std.testing.expectEqual(true, try e.value(bool, key, "1", false));
    for ([_]?[]const u8{ null, "0", "1" }) |raw| {
        try std.testing.expect((try e.refusal(a, MetalFix{ .raw = raw }, .{ .metal = true })) == null);
    }
    for (refused) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, e.parse(key, raw));
        try std.testing.expectError(error.InvalidEnvironment, e.value(bool, key, raw, false));
        try std.testing.expectError(error.InvalidEnvironment, e.checkScope(.metal, MetalFix{ .raw = raw }));
        const why = (try e.refusal(a, MetalFix{ .raw = raw }, .{ .metal = true })).?;
        defer a.free(why);
        try std.testing.expect(std.mem.indexOf(u8, why, key) != null);
    }
}

test "environment: TF_QWEN4_DFLASH_PRICES_MS names malformed tables on CUDA only" {
    const key = "TF_QWEN4_DFLASH_PRICES_MS";
    const Table = struct {
        raw: []const u8,
        pub fn get(f: @This(), k: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, k, key)) f.raw else null;
        }
    };
    const t = std.testing;
    const valid = "35.0107201,38.7893131,43.8333317,48.4093216,54.4279267,58.1307397,61.5319985,65.1658432,9.79382056";
    try t.expectEqual(@as(?u64, 9), try e.parse(key, valid));
    try t.expectEqual(9.79382056, (try e.dflashPrices(valid))[8]);
    try t.expect((try e.refusal(t.allocator, Table{ .raw = valid }, .{ .cuda = true })) == null);
    for ([_][]const u8{
        "",                       " ",                  " 0",                  "1,2,3,4,5,6,7,8",     "1,2,3,4,5,6,7,8,9,10",
        "1,2,,4,5,6,7,8,9",       "1,2,3,4,5,6,7,8,",   "1,2,3,4,5,6,7,8,9,",  "1,2,3,0,5,6,7,8,9",   "1,2,3,4,5,6,7,8,-1",
        "1,2,3,4,5,6,7,8, 0",     " 1,2,3,4,5,6,7,8,9", "nan,2,3,4,5,6,7,8,9", "1,2,3,4,5,6,7,8,inf", "1e308,2,3,4,5,6,7,8,1e308",
        "1,2,3,4,5,6,7,8,5e-324",
    }) |raw| {
        const env: Table = .{ .raw = raw };
        try t.expectError(error.InvalidEnvironment, e.checkScope(.cuda, env));
        const why = (try e.refusal(t.allocator, env, .{ .cuda = true })).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, key) != null);
        try t.expect(std.mem.indexOf(u8, why, e.rule(key).forms) != null);
        try t.expect((try e.refusal(t.allocator, env, .{ .metal = true })) == null);
    }
}
