//! Numeric JSON and rotary configuration readers shared by the JSON loader.
const std = @import("std");
const RopeType = @import("config.zig").RopeType;

pub fn parseRopeScaling(
    ro: std.json.ObjectMap,
    rope_type: *RopeType,
    factor: *f64,
    low_f: *f64,
    high_f: *f64,
    orig_max: *f64,
    beta_fast: *f64,
    beta_slow: *f64,
    mscale: *f64,
    mscale_all_dim: *f64,
) void {
    const rt_val = ro.get("rope_type") orelse ro.get("type");
    if (rt_val) |rv| {
        if (rv == .string) {
            if (std.mem.eql(u8, rv.string, "llama3")) {
                rope_type.* = .llama3;
            } else if (std.mem.eql(u8, rv.string, "linear")) {
                rope_type.* = .linear;
            } else if (std.mem.eql(u8, rv.string, "yarn")) {
                rope_type.* = .yarn;
            }
        }
    }
    if (ro.get("factor")) |v| if (v != .null) {
        factor.* = asF64(v);
    };
    if (ro.get("low_freq_factor")) |v| if (v != .null) {
        low_f.* = asF64(v);
    };
    if (ro.get("high_freq_factor")) |v| if (v != .null) {
        high_f.* = asF64(v);
    };
    if (ro.get("original_max_position_embeddings")) |v| if (v != .null) {
        orig_max.* = asF64(v);
    };
    if (ro.get("beta_fast")) |v| if (v != .null) {
        beta_fast.* = asF64(v);
    };
    if (ro.get("beta_slow")) |v| if (v != .null) {
        beta_slow.* = asF64(v);
    };
    if (ro.get("mscale")) |v| if (v != .null) {
        mscale.* = asF64(v);
    };
    if (ro.get("mscale_all_dim")) |v| if (v != .null) {
        mscale_all_dim.* = asF64(v);
    };
}

pub fn getUsize(obj: std.json.ObjectMap, key: []const u8) error{InvalidConfig}!usize {
    const v = obj.get(key) orelse return error.InvalidConfig;
    if (v != .integer) return error.InvalidConfig;
    return std.math.cast(usize, v.integer) orelse error.InvalidConfig;
}

pub fn getUsizeOr(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    if (v != .integer) return fallback;
    return std.math.cast(usize, v.integer) orelse fallback;
}

pub fn asF64(v: std.json.Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0,
    };
}
