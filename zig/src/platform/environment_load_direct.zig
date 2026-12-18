//! TF_LOAD_DIRECT: the direct loader's existing exact-zero switch, and Metal's strict default-off cache bypass.
const std = @import("std");
const environment = @import("environment.zig");

/// The Linux and Windows direct loader's reading: only exact 0 turns it off; no aliases or new refusals.
pub fn enabled(raw: ?[]const u8) bool {
    return !std.mem.eql(u8, raw orelse "", "0");
}

/// The process's setting as the direct loader reads it (`enabled`).
pub fn legacy() bool {
    return enabled((environment.Process{}).get("TF_LOAD_DIRECT"));
}

/// Metal's checkpoint cache bypass: on only for exactly 1; blank or any other text is refused by name.
pub fn metal() environment.Error!bool {
    return environment.value(bool, "TF_LOAD_DIRECT", (environment.Process{}).get("TF_LOAD_DIRECT"), false);
}

/// Checked when a Metal backend starts, before any checkpoint is read; other backends keep `enabled`'s reading.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_LOAD_DIRECT", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 on Metal (default 0 keeps cached checkpoint reads; 1 reads copied shards past the file cache)" },
        };
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_LOAD_DIRECT", .raw = "0", .n = 0 },
        .{ .name = "TF_LOAD_DIRECT", .raw = "1", .n = 1 },
    };
}

test "environment: direct loading retains exact-zero disabling" {
    try std.testing.expect(!enabled("0"));
    try std.testing.expect(enabled(null));
    for ([_][]const u8{ "", "1", "00", " 0", "0 ", "false", "off", "no", "garbage" }) |raw|
        try std.testing.expect(enabled(raw));
}

/// One injected setting: the startup validator reads it as the process environment, so blank text needs no setenv.
const One = struct {
    raw: ?[]const u8,
    pub fn get(v: One, name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, "TF_LOAD_DIRECT")) v.raw else null;
    }
};

test "environment: TF_LOAD_DIRECT is off on Metal unless exactly 1, and anything else stops a Metal start by name" {
    const a = std.testing.allocator;
    const metal_start: environment.Flags = .{ .metal = true };
    for ([_]?[]const u8{ null, "0", "1" }) |raw| {
        // no valid checkpoint start is refused: unset and 0 are off, 1 on
        try std.testing.expectEqual(raw != null and raw.?[0] == '1', try environment.value(bool, "TF_LOAD_DIRECT", raw, false));
        try std.testing.expect(try environment.refusal(a, One{ .raw = raw }, metal_start) == null);
    }
    for ([_][]const u8{ "", " ", "\t", " 0", "1 ", "00", "01", "2", "-1", "true", "on", "yes", "false", "off", "no", "garbage" }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, environment.value(bool, "TF_LOAD_DIRECT", raw, false));
        const why = (try environment.refusal(a, One{ .raw = raw }, metal_start)).?;
        defer a.free(why);
        try std.testing.expect(std.mem.indexOf(u8, why, "TF_LOAD_DIRECT") != null);
        // a CUDA or CPU start does not check it: the direct loader reads it as before, on unless exactly 0
        try std.testing.expect(try environment.refusal(a, One{ .raw = raw }, .{ .cuda = true, .cpu = true }) == null);
        try std.testing.expect(enabled(raw));
    }
}
