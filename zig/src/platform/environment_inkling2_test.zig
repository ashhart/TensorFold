//! Validation tests for the 25 Inkling 2 Mini Metal EXL3 and CUDA environment rules.
const std = @import("std");
const e = @import("environment.zig");
const ink_rules = @import("environment_inkling2_rules.zig");
const t = std.testing;
const a = t.allocator;

const Env = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(v: Env, name: []const u8) ?[]const u8 {
        if (std.mem.eql(u8, name, v.name)) return v.raw;
        return null;
    }
};

test "environment: Inkling 2 Mini rules register with strict refusals" {
    const rules = ink_rules.rules(e.Rule);
    try t.expectEqual(@as(usize, 25), rules.len);
    for (rules) |r| {
        try t.expect(r.scope == e.Scope.metal or r.scope == e.Scope.cuda);
        try t.expectEqual(@as(?u64, null), try e.parse(r.name, null));
        const bad: []const []const u8 = if (r.kind == .path)
            &.{ "key\nfile", "key\x1b[2Kfile", "\x7f" }
        else if (e.isReal(r.kind))
            &.{ "typo", "nan", "-inf", "1\nwrong" }
        else
            &.{ "typo", "-1", "18446744073709551616", "1\nwrong" };
        for (bad) |raw| {
            try t.expectError(error.InvalidEnvironment, e.parse(r.name, raw));
            try t.expect((try e.refusal(a, Env{ .name = r.name, .raw = raw }, .{})) == null);
            const why = (try e.refusal(a, Env{ .name = r.name, .raw = raw }, .{ .metal = r.scope == .metal, .cuda = r.scope == .cuda })).?;
            defer a.free(why);
            try t.expect(std.mem.indexOf(u8, why, r.name) != null);
            try t.expect(std.mem.indexOf(u8, why, r.forms) != null);
            for (why) |byte| try t.expect(byte >= 0x20 and byte <= 0x7e);
        }
        try t.expect((try e.refusal(a, Env{ .name = r.name, .raw = null }, .{ .metal = r.scope == .metal, .cuda = r.scope == .cuda })) == null);
    }
}

test "environment: Inkling 2 Mini flag switches accept 0 or 1 and reject invalid values" {
    inline for (.{
        "TF_EXL3_DISP",
        "TF_INK_AUTO_DRAFTER",
        "TF_INK_DF2_CHANCES",
        "TF_INK_DF2_CONF_LOG",
        "TF_INK_DF2_GUMBEL_COUPLE",
        "TF_INK_DF2_TREE",
        "TF_INK_DRAFT_CONF",
        "TF_INK_DRAFT_CONF_LOG",
        "TF_INK_FAST_PROFILE",
        "TF_INK_STAGE_MS",
        "TF_INK_STAGE_MS_PREFILL",
        "TF_INK_TAIL_HASH",
    }) |name| {
        for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(false, try e.value(bool, name, raw, false));
        try t.expectEqual(true, try e.value(bool, name, "1", false));
        try t.expectEqual(false, try e.value(bool, name, "0", false));
        for ([_][]const u8{ "2", "yes", "on", "-1" }) |raw| {
            try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
        }
    }
    for ([_]?[]const u8{ null, "", " \t", "1" }) |raw| try t.expectEqual(true, try e.value(bool, "TF_INK_FAST_PROFILE", raw, true));
    try t.expectEqual(false, try e.value(bool, "TF_INK_FAST_PROFILE", "0", true));
}

test "environment: Inkling 2 Mini drafter numeric, word and path controls parse cleanly" {
    for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(@as(u32, 8), try e.value(u32, "TF_INK_DF2_TREE_BUDGET", raw, 8));
    inline for ([_]u32{ 2, 6, 8, 12, 16 }) |v| {
        try t.expectEqual(v, try e.value(u32, "TF_INK_DF2_TREE_BUDGET", std.fmt.comptimePrint("{d}", .{v}), 8));
    }
    for ([_][]const u8{ "0", "1", "17", "-1", "yes" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(u32, "TF_INK_DF2_TREE_BUDGET", raw, 8));
    }
    try t.expectApproxEqAbs(@as(f64, 0.85), try e.value(f64, "TF_INK_DF2_TREE_SLOPE", null, 0.85), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 1.25), try e.value(f64, "TF_INK_DF2_TREE_SLOPE", "1.25", 0.85), 1e-9);
    for ([_][]const u8{ "0", "-0.5", "4.5", "nan" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(f64, "TF_INK_DF2_TREE_SLOPE", raw, 0.85));
    }
    try t.expectApproxEqAbs(@as(f64, 0.85), try e.value(f64, "TF_INK_DF2_GUMBEL_ALPHA", null, 0.85), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.7), try e.value(f64, "TF_INK_DF2_GUMBEL_ALPHA", "0.7", 0.85), 1e-9);
    for ([_][]const u8{ "0", "-0.5", "2.5", "nan" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(f64, "TF_INK_DF2_GUMBEL_ALPHA", raw, 0.85));
    }
    for ([_][:0]const u8{ "TF_INK_DF2_FLOOR", "TF_INK_DRAFT_FLOOR" }) |name| {
        try t.expectApproxEqAbs(@as(f64, 0.4), try e.value(f64, name, "0.4", 0.0), 1e-9);
        for ([_][]const u8{ "-0.1", "1.1", "nan" }) |raw| {
            try t.expectError(error.InvalidEnvironment, e.value(f64, name, raw, 0.0));
        }
    }
    try t.expectEqual(@as(u32, 12), try e.value(u32, "TF_INK_DRAFT_MAX_LANES", "12", 0));
    try t.expectEqual(@as(u32, 7), try e.value(u32, "TF_INK_SHARED_DRAFTS", "7", 3));
    try t.expectEqual(@as(?u64, 0), try e.parse("TF_INK_DRAFTER", "dspark"));
    try t.expectEqual(@as(?u64, 1), try e.parse("TF_INK_DRAFTER", "dflash2"));
    try t.expectError(error.InvalidEnvironment, e.parse("TF_INK_DRAFTER", "other"));
    try t.expectEqualStrings("/tmp/vocab.u32", (try e.path("TF_INK_DF2_VOCAB", "/tmp/vocab.u32")).?);
    try t.expectError(error.InvalidEnvironment, e.path("TF_INK_DF2_VOCAB", "/tmp/bad\npath"));
    for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| try t.expectEqual(@as(u32, 0), try e.value(u32, "TF_INKLING2_SLIDING_V2", raw, 0));
    try t.expectEqual(@as(u32, 1), try e.value(u32, "TF_INKLING2_SLIDING_V2", "1", 0));
    try t.expectEqual(@as(u32, 2), try e.value(u32, "TF_INKLING2_SLIDING_V2", "2", 0));
    for ([_][]const u8{ "3", "-1", "yes" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(u32, "TF_INKLING2_SLIDING_V2", raw, 0));
    }
}

test "environment: TF_INKLING2_Q8_DENSE defaults off and parses 0 or 1 strictly" {
    const name = "TF_INKLING2_Q8_DENSE";
    try t.expectEqual(e.Scope.metal, e.rule(name).scope);
    for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| {
        try t.expectEqual(false, try e.value(bool, name, raw, false));
    }
    try t.expectEqual(true, try e.value(bool, name, "1", false));
    for ([_][]const u8{ "2", "true", "yes", "on", "-1", " 1", "1 ", "bogus" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
        const why = (try e.refusal(a, Env{ .name = name, .raw = raw }, .{ .metal = true })).?;
        defer a.free(why);
        try t.expect(std.mem.indexOf(u8, why, name) != null);
    }
    try t.expect((try e.refusal(a, Env{ .name = name, .raw = "bogus" }, .{})) == null);
}

test "environment: TF_INKLING2_SMALL_NAX defaults off and parses 0 or 1 strictly" {
    const name = "TF_INKLING2_SMALL_NAX";
    try t.expectEqual(e.Scope.metal, e.rule(name).scope);
    for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| {
        try t.expectEqual(false, try e.value(bool, name, raw, false));
    }
    try t.expectEqual(true, try e.value(bool, name, "1", false));
    for ([_][]const u8{ "2", "true", "yes", "on", "-1", " 1", "1 ", "bogus" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
        const why = (try e.refusal(a, Env{ .name = name, .raw = raw }, .{ .metal = true })).?;
        defer a.free(why);
        try t.expect(std.mem.indexOf(u8, why, name) != null);
    }
    try t.expect((try e.refusal(a, Env{ .name = name, .raw = "bogus" }, .{})) == null);
}
