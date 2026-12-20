//! Gate 5 launch resolver for GLM mixed 4/64 routed + 8/64 shared MoE kernels.
const std = @import("std");
const limits = @import("contract").limits;
const Launch = @import("metal_launch_helpers.zig").Launch;

pub fn resolveLimit(a: std.mem.Allocator, d: limits.MetalLaunch, fun: []const u8, comptime assemble: bool) !Launch {
    if (!assemble) return undefined;
    const t = try @import("metal_glm_sh8.zig").buildSources(a);
    defer for (t) |x| a.free(x);
    const down = std.mem.indexOf(u8, d.name, "down") != null;
    const idx: usize = if (std.mem.indexOf(u8, d.name, " pick ") != null)
        (if (std.mem.endsWith(u8, d.name, "_pick") and down) 5 else 4)
    else if (std.mem.indexOf(u8, d.name, " two ") != null)
        (if (down) 3 else 2)
    else if (down) 1 else 0;
    return .{ .decl = d, .function = fun, .here = try a.dupe(u8, t[idx]), .pre_m5 = try a.dupe(u8, t[idx]) };
}
