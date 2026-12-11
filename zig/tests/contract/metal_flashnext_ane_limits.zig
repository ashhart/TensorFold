//! Gate 5 sources for Flash Next's opt-in ANE pack and merge: the shipped fn_ane library on every Metal GPU.
const std = @import("std");
const limits = @import("contract").limits;
const sources = @import("kernel_sources");
const Launch = @import("metal_launch_helpers.zig").Launch;

/// These launches' source, or null when the name belongs to another family; an unknown function is refused.
pub fn launchOf(d: limits.MetalLaunch, fun: []const u8, comptime assemble: bool) !?Launch {
    if (!std.mem.startsWith(u8, d.name, "flashnext ane ")) return null;
    if (!std.mem.eql(u8, fun, "fnext_ane_pack") and !std.mem.eql(u8, fun, "fnext_ane_merge")) return error.UnknownLaunch;
    if (!assemble) return @as(Launch, undefined);
    return .{ .decl = d, .function = fun, .here = sources.flashnext_ane, .pre_m5 = sources.flashnext_ane };
}
