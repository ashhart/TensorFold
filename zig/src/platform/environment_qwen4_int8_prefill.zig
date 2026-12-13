//! Opt-in Metal 4 NAX INT8 prefill rules and valid-value rows for Qwen4.
const std = @import("std");
const environment = @import("environment.zig");

pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_QWEN4_HC_INT8", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 enables opt-in approximate Metal 4 NAX H128-INT8 HC prefill for >=64 rows)" },
            .{ .name = "TF_QWEN4_HC_CACHE", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 1; 1 caches quantized H128-INT8 HC weights across prompt chunks when TF_QWEN4_HC_INT8=1)" },
            .{ .name = "TF_QWEN4_INT8_DENSE", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 enables opt-in approximate Metal 4 NAX INT8 dense EXL3 mul1 prefill for >=32 rows)" },
            .{ .name = "TF_QWEN4_INT8_MOE", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 enables opt-in approximate Metal 4 NAX INT8 routed EXL3 mul1 MoE prefill for >=32 rows)" },
        };
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_HC_INT8", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_HC_INT8", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_HC_CACHE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_HC_CACHE", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_INT8_DENSE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_INT8_DENSE", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_INT8_MOE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_INT8_MOE", .raw = "1", .n = 1 },
    };
}

const One = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(v: One, name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, v.name)) v.raw else null;
    }
};

test "environment: Qwen4 Metal 4 NAX INT8 prefill switches are exactly 0 or 1 and refuse blank/whitespace at Metal startup" {
    const a = std.testing.allocator;
    const metal_start: environment.Flags = .{ .metal = true };
    const switches = [_]struct { name: [:0]const u8, default: bool }{
        .{ .name = "TF_QWEN4_HC_INT8", .default = false },
        .{ .name = "TF_QWEN4_HC_CACHE", .default = true },
        .{ .name = "TF_QWEN4_INT8_DENSE", .default = false },
        .{ .name = "TF_QWEN4_INT8_MOE", .default = false },
    };
    for (switches) |sw| {
        try std.testing.expectEqual(@as(?u64, null), try environment.parse(sw.name, null));
        try std.testing.expectEqual(sw.default, try environment.value(bool, sw.name, null, sw.default));
        try std.testing.expectEqual(@as(?u64, 0), try environment.parse(sw.name, "0"));
        try std.testing.expectEqual(@as(?u64, 1), try environment.parse(sw.name, "1"));
        try std.testing.expect(!try environment.value(bool, sw.name, "0", sw.default));
        try std.testing.expect(try environment.value(bool, sw.name, "1", sw.default));
        for ([_]?[]const u8{ null, "0", "1" }) |raw| {
            try environment.checkScope(.metal, One{ .name = sw.name, .raw = raw });
            try std.testing.expect(try environment.refusal(a, One{ .name = sw.name, .raw = raw }, metal_start) == null);
        }
        for ([_][]const u8{ "", " ", "\t", " \t\r\n", " 0", "1 ", "00", "01", "2", "-1", "true", "false", "on", "off", "yes", "no", "garbage" }) |raw| {
            try std.testing.expectError(error.InvalidEnvironment, environment.parse(sw.name, raw));
            try std.testing.expectError(error.InvalidEnvironment, environment.value(bool, sw.name, raw, sw.default));
            try std.testing.expectError(error.InvalidEnvironment, environment.checkScope(.metal, One{ .name = sw.name, .raw = raw }));
            const why = (try environment.refusal(a, One{ .name = sw.name, .raw = raw }, metal_start)).?;
            defer a.free(why);
            try std.testing.expect(std.mem.startsWith(u8, why, sw.name));
            try std.testing.expect(try environment.refusal(a, One{ .name = sw.name, .raw = raw }, .{ .cuda = true, .cpu = true }) == null);
        }
    }
}
