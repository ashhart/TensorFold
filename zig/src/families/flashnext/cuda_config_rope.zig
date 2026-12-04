//! RoPE admission: the base, the rotated share, and the check that config.json names them as the kernels apply them.
const std = @import("std");
const flashnext_geom = @import("cuda_shape.zig");
const h = @import("cuda_config_helpers.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        /// RoPE's base: Scratch.inv's 10,000,000 (the Python engine's default when the config names none).
        pub const rope_theta: f64 = 10_000_000;
        /// The rotated share of a head: 64 of 256 features, `half` pairs.
        pub const partial_rotary: f64 = @as(f64, @floatFromInt(2 * S.half)) / @as(f64, @floatFromInt(S.head_dim));

        /// RoPE as the kernels apply it: base 10,000,000 on 64 of 256 features, no scaling (text positions only).
        pub fn rope(text: std.json.ObjectMap) ?[]const u8 {
            if (h.given(text, "rope_scaling") != null) return "rope_scaling";
            const params = h.object(text, "rope_parameters");
            const theta = (if (params) |p| h.given(p, "rope_theta") else null) orelse h.given(text, "rope_theta");
            if (theta) |v| if (h.float(v) != rope_theta) return "rope_theta";
            const partial = (if (params) |p| h.given(p, "partial_rotary_factor") else null) orelse h.given(text, "partial_rotary_factor");
            if (partial) |v| if (h.float(v) != partial_rotary) return "partial_rotary_factor";
            const p = params orelse return null;
            for ([_][]const u8{ "rope_type", "type" }) |name| if (h.given(p, name)) |v| if (!h.holds(v, .{ .word = "default" })) return "rope_parameters.rope_type";
            if (h.given(p, "factor")) |v| if (h.float(v) != 1) return "rope_parameters.factor";
            return null;
        }
    };
}
