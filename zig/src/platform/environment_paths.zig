const std = @import("std");
const env = @import("environment.zig");
const Error = env.Error;
const rule = env.rule;
const checked = env.checked;
pub fn readPath(name: [:0]const u8, raw: ?[]const u8) Error!?[]const u8 {
    std.debug.assert(rule(name).kind == .path);
    _ = (try checked(name, raw)) orelse return null;
    return std.mem.trim(u8, raw.?, rule(name).trim);
}

pub fn isReal(kind: anytype) bool {
    return kind == .real or kind == .positive_real or kind == .signed_real;
}
