//! Embedded Metal sources for NemoChonk EXL3 contract limits, runtime probes, and planted controls.
const std = @import("std");

pub const common = @embedFile("nc_common.h");
pub const exl3_common = @embedFile("exl3_common.h");
pub const exl3_dense = @embedFile("exl3_dense.metal");
pub const exl3_dense_prefill = @embedFile("exl3_dense_prefill.metal");
pub const exl3_moe_plan = @embedFile("exl3_moe_plan.metal");
pub const exl3_moe_dec = @embedFile("exl3_moe_dec.metal");
pub const exl3_moe_prefill = @embedFile("exl3_moe_prefill.metal");
pub const fq2_dense = @embedFile("fq2_dense.metal");
pub const fq2_moe_common = @embedFile("fq2_moe_common.h");
pub const fq2_moe_dec = @embedFile("fq2_moe_dec.metal");
pub const fq2_moe_prefill = @embedFile("fq2_moe_prefill.metal");

pub const Unit = enum {
    dense,
    dense_prefill,
    moe_plan,
    moe_dec,
    moe_prefill,
    fq2_dense,
    fq2_moe_dec,
    fq2_moe_prefill,
};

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

/// Expand local headers once for Metal 3.2 (nax_src = "") or Metal 4.0 NAX (nax_src = kernel_sources.nax).
pub fn standalone(a: std.mem.Allocator, unit: Unit, nax_src: []const u8) ![]u8 {
    const h0 = try expandOnce(a, exl3_common, "#include \"nc_common.h\"", common);
    defer a.free(h0);
    const h1 = if (nax_src.len > 0)
        try expandOnce(a, h0, "#include \"../nax.h\"", nax_src)
    else
        try expandOnce(a, h0, "#include \"../nax.h\"", "");
    defer a.free(h1);
    const body = switch (unit) {
        .dense => exl3_dense,
        .dense_prefill => exl3_dense_prefill,
        .moe_plan => exl3_moe_plan,
        .moe_dec => exl3_moe_dec,
        .moe_prefill => exl3_moe_prefill,
        .fq2_dense => fq2_dense,
        .fq2_moe_dec => {
            const h2 = try expandOnce(a, fq2_moe_common, "#include \"exl3_common.h\"", h1);
            defer a.free(h2);
            return expandOnce(a, fq2_moe_dec, "#include \"fq2_moe_common.h\"", h2);
        },
        .fq2_moe_prefill => {
            const h2 = try expandOnce(a, fq2_moe_common, "#include \"exl3_common.h\"", h1);
            defer a.free(h2);
            return expandOnce(a, fq2_moe_prefill, "#include \"fq2_moe_common.h\"", h2);
        },
    };
    return expandOnce(a, body, "#include \"exl3_common.h\"", h1);
}
