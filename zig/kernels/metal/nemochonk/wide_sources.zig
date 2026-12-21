//! Embedded Metal sources for NemoChonk fast wide-residual contract limits and planted controls.
const std = @import("std");

pub const common = @embedFile("nc_common.h");
pub const wide_res_fast = @embedFile("wide_res_fast.metal");

/// Expand the single local header include once for runtime and offline Metal compilation.
pub fn standalone(a: std.mem.Allocator) ![]u8 {
    const header = if (std.mem.startsWith(u8, common, "#pragma once\n")) common["#pragma once\n".len..] else common;
    const needle = "#include \"nc_common.h\"";
    const idx = std.mem.indexOf(u8, wide_res_fast, needle) orelse return error.MissingHeaderInclude;
    if (std.mem.indexOfPos(u8, wide_res_fast, idx + needle.len, needle) != null) return error.DuplicateHeaderInclude;
    return std.mem.concat(a, u8, &.{ wide_res_fast[0..idx], header, wide_res_fast[idx + needle.len ..] });
}
