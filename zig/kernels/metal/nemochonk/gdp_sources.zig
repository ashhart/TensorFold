//! Embedded Metal sources for NemoChonk GDP decode contract limits and planted controls.
const std = @import("std");

pub const common = @embedFile("nc_common.h");
pub const gdp_common = @embedFile("gdp_common.h");
pub const gdp_dec = @embedFile("gdp_dec.metal");

fn stripPragmaOnce(a: std.mem.Allocator, src: []const u8) ![]u8 {
    const needle = "#pragma once\n";
    const idx = std.mem.indexOf(u8, src, needle) orelse return a.dupe(u8, src);
    return std.mem.concat(a, u8, &.{ src[0..idx], src[idx + needle.len ..] });
}

fn expandOnce(a: std.mem.Allocator, src: []const u8, needle: []const u8, body: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, src, needle) orelse return error.MissingHeaderInclude;
    if (std.mem.indexOfPos(u8, src, idx + needle.len, needle) != null) return error.DuplicateHeaderInclude;
    const stripped = try stripPragmaOnce(a, body);
    defer a.free(stripped);
    return std.mem.concat(a, u8, &.{ src[0..idx], stripped, src[idx + needle.len ..] });
}

/// Expand the local header chain once for runtime and offline Metal compilation.
pub fn standalone(a: std.mem.Allocator) ![]u8 {
    const hdr = try expandOnce(a, gdp_common, "#include \"nc_common.h\"", common);
    defer a.free(hdr);
    return expandOnce(a, gdp_dec, "#include \"gdp_common.h\"", hdr);
}
