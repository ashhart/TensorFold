//! NemoChonk Metal sources the contract compiles: shared header plus dsa and dsa_long bodies.
const std = @import("std");

const header = @embedFile("nc_common.h");
const dsa_raw = @embedFile("dsa.metal");
const dsa_long_raw = @embedFile("dsa_long.metal");

fn stripInclude(comptime src: []const u8) []const u8 {
    const needle = "#include \"nc_common.h\"\n";
    const i = std.mem.indexOf(u8, src, needle) orelse @compileError("nemochonk DSA source missing nc_common.h include");
    return src[0..i] ++ src[i + needle.len ..];
}

/// Header plus DSA body, as one translation unit the runtime compiler can build.
pub const dsa = header ++ "\n" ++ stripInclude(dsa_raw);
/// Header plus long-context DSA body (bit-exact multi-row scores and synchronized parallel radix top-k).
pub const dsa_long = header ++ "\n" ++ stripInclude(dsa_long_raw);

pub const LimitsSource = struct {
    here: []const u8,
    pre_m5: []const u8,
    language: ?[2]u32 = null,
};

pub fn limitsSource(name: []const u8) LimitsSource {
    if (std.mem.startsWith(u8, name, "metal nemochonk dsa long ")) return .{ .here = dsa_long, .pre_m5 = dsa_long };
    return .{ .here = dsa, .pre_m5 = dsa };
}
