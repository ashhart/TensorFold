//! TF_RUNTIME_LORA_UNMERGED at startup: unset or 0 off; 1 refused by name while no engine applies runtime adapters.
const std = @import("std");
const environment = @import("environment.zig");

pub const name: [:0]const u8 = "TF_RUNTIME_LORA_UNMERGED";

/// The refusal for exact `1`: the registry and cache keys exist, but no device engine dispatches an adapter yet.
pub const unwired = name ++ "=1: no engine applies unmerged runtime LoRA adapters yet; unset it or set 0";

/// Null when unset or 0, the registry's refusal naming the setting for any other text, `unwired` for 1.
pub fn refusal(a: std.mem.Allocator, env: anytype) !?[]const u8 {
    const raw = env.get(name) orelse return null;
    const on = environment.parse(name, raw) catch return try environment.describe(a, name, raw);
    return if ((on orelse 0) == 1) unwired else null;
}

/// A device opener's check of the process environment: true, with `problem` set, when it must not open.
pub fn refused(a: std.mem.Allocator, problem: *[]const u8) !bool {
    problem.* = (try refusal(a, environment.Process{})) orelse return false;
    return true;
}

const Map = struct {
    raw: ?[]const u8,
    pub fn get(m: Map, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, name)) m.raw else null;
    }
};

test "runtime lora environment: unset and 0 pass, 1 is refused as unwired, anything else by name as malformed" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(a, Map{ .raw = null }));
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(a, Map{ .raw = "0" }));
    try std.testing.expectEqualStrings(unwired, (try refusal(a, Map{ .raw = "1" })).?);
    for ([_][]const u8{ "", " ", "2", "01", "1 ", "true", "on", "yes", "-1", "0x1" }) |raw| {
        const why = (try refusal(a, Map{ .raw = raw })) orelse return error.TestUnexpectedResult;
        try std.testing.expectStringStartsWith(why, name ++ "=\"");
        try std.testing.expect(std.mem.indexOf(u8, why, "expected 0 or 1") != null);
    }
}
