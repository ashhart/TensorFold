const std = @import("std");
const Launch = @import("metal_launch_helpers.zig").Launch;
const limits = @import("contract").limits;
const source = @import("kernel_sources").inkling2_tfq6;
pub fn resolve(d: limits.MetalLaunch, function: []const u8, tensor: bool, comptime assemble: bool) ?Launch {
    if (!std.mem.startsWith(u8, d.name, "metal inkling2 tfq6 ")) return null;
    if (!assemble) return @as(Launch, undefined);
    return .{ .decl = d, .function = function, .here = source, .pre_m5 = source, .language = if (tensor) null else .{ 3, 1 }, .pre_language = .{ 3, 1 } };
}
