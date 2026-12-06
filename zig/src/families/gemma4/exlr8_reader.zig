//! Kindling AI's FORMAT.md defines these EXLR8 weights; TensorFold owns their validated mappings and placement.
const std = @import("std");
pub const plan = @import("exlr8_plan.zig");
pub fn Reader(comptime ex: type) type {
    return @import("qwen_exlr8").ReaderFor(ex, plan);
}
pub fn open(comptime ex: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8) !?*Reader(ex) {
    var why: plan.Problem = .{};
    return Reader(ex).open(a, io, dir, variant orelse plan.default_profile, &why) catch |err| {
        std.log.err("{s}: {s}", .{ why.text(), @errorName(err) });
        return err;
    };
}
