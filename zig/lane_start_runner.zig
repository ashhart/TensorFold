//! Use the maintained allocation-checking runner with only the expected startup refusal log allowed.
const std = @import("std");
fn expectedRefusal(comptime level: std.log.Level, comptime scope: @EnumLiteral(), comptime format: []const u8, args: anytype) void {
    if (comptime level == .err) {
        if (comptime std.mem.startsWith(u8, format, "shared rounds would draft unpriced:")) return;
        @panic("unexpected lane startup error log");
    }
    std.log.defaultLog(level, scope, format, args);
}
pub const std_options: std.Options = .{ .logFn = expectedRefusal };
pub const main = @import("glm_dsa_preflight_runner.zig").main;
