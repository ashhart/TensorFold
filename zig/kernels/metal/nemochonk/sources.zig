//! NemoChonk Metal sources the contract compiles: the shared header, then dsa.metal without its include.
const std = @import("std");

const header = @embedFile("nc_common.h");
const dsa_raw = @embedFile("dsa.metal");

fn stripInclude(comptime src: []const u8) []const u8 {
    const needle = "#include \"nc_common.h\"\n";
    const i = std.mem.indexOf(u8, src, needle) orelse @compileError("dsa.metal no longer includes nc_common.h");
    return src[0..i] ++ src[i + needle.len ..];
}

/// Header plus DSA body, as one translation unit the runtime compiler can build.
pub const dsa = header ++ "\n" ++ stripInclude(dsa_raw);
