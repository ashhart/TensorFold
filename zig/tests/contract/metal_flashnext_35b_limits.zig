//! Gate 5 sources for flashnext 35b launches: 35B kernel texts on M5 and pre-M5 targets.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const limits = @import("contract").limits;
const helpers = @import("metal_launch_helpers.zig");
const source = @import("metal_flashnext_35b_source.zig");
const Launch = helpers.Launch;

/// These launches' sources, or null when the name belongs to another family; a record's last word is its function.
pub fn launchOf(a: std.mem.Allocator, device: mtl.Device, d: limits.MetalLaunch, fun: []const u8, comptime assemble: bool) !?Launch {
    if (!std.mem.startsWith(u8, d.name, "flashnext 35b ")) return null;
    try source.known(fun);
    if (!assemble) return @as(Launch, undefined);
    if (std.mem.eql(u8, fun, "tf_sattn_nax") or std.mem.eql(u8, fun, "tf_attn256_nax")) {
        const text = try source.attention(a, fun);
        const pre = try helpers.preM5(a, "", text);
        return .{ .decl = d, .function = fun, .here = if (device.tensorUnits()) try tf.frags.source(device, a, text) else pre, .pre_m5 = pre };
    }
    if (std.mem.startsWith(u8, fun, "custom_kernel_")) {
        // the recorded names run past a file name's length in the offline build: the file's own stem names the kernel
        const alias = try source.stem(fun);
        const text = try source.role(a, try std.fmt.allocPrint(a, "{s}.metal", .{alias}));
        const renamed = try std.mem.replaceOwned(u8, a, text, fun, alias);
        return .{ .decl = d, .function = alias, .here = renamed, .pre_m5 = renamed };
    }
    const text = if (std.mem.eql(u8, fun, "fz_gdn"))
        try source.gdn(a)
    else if (std.mem.startsWith(u8, fun, "pf_"))
        try source.prompt(a)
    else
        try source.glue(a);
    return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text };
}
