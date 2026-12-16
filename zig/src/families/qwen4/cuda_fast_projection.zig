//! Narrow automatic selection for the qualified Qwen4-35B-A3B checkpoint.
const std = @import("std");
const dims = @import("moe_geometry.zig");

pub fn qualified(c: anytype, ctx: anytype) !bool {
    if (c.quant.mode != .fp8_block or c.layers != 40 or c.hidden != 2048 or c.vocab != 248320 or
        c.streams != 4 or c.lowrank != 256 or c.intermediate != dims.intermediate or
        c.experts != dims.experts or c.top_k != dims.top) return false;
    if (try ctx.capability() != 121) return false;
    var buf: [256]u8 = undefined;
    return std.mem.eql(u8, try ctx.name(&buf), "NVIDIA GB10");
}
