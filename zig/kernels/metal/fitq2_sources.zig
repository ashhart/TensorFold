//! Embedded Metal sources for NemoChonk FITQ 2.0 contract limits, controls and offline checks.
const std = @import("std");

const nc_common = @embedFile("nemochonk/nc_common.h");
const exact_common = @embedFile("nemochonk/fitq2_exact_bridge_common.h");
const dec_common = @embedFile("nemochonk/fitq2_exact_bridge_dec_common.h");
const decode_h = @embedFile("core/fitq2_decode.h");
const exact_math = @embedFile("core/fitq2_exact_math.h");

pub const Unit = enum { bridge, exact_dense, exact_dec_enc, exact_dec_fast, exact_moe, exact_moe_rot, exact_nax, exact_nax_fast, fp16_dense, fp16_moe };

pub fn standalone(a: std.mem.Allocator, unit: Unit) ![]u8 {
    const body = switch (unit) {
        .bridge => @embedFile("nemochonk/fitq2_bridge.metal"),
        .exact_dense => @embedFile("nemochonk/fitq2_exact_bridge_dense.metal"),
        .exact_dec_enc => @embedFile("nemochonk/fitq2_exact_bridge_dec_enc.metal"),
        .exact_dec_fast => @embedFile("nemochonk/fitq2_exact_bridge_dec_fast.metal"),
        .exact_moe => @embedFile("nemochonk/fitq2_exact_bridge_moe.metal"),
        .exact_moe_rot => @embedFile("nemochonk/fitq2_exact_bridge_moe_rot.metal"),
        .exact_nax => @embedFile("nemochonk/fitq2_exact_bridge_nax.metal"),
        .exact_nax_fast => @embedFile("nemochonk/fitq2_exact_bridge_nax_fast.metal"),
        .fp16_dense => @embedFile("nemochonk/fitq2_fp16_nax_dense.metal"),
        .fp16_moe => @embedFile("nemochonk/fitq2_fp16_nax_moe.metal"),
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try appendExpanded(a, &out, body, unit);
    return out.toOwnedSlice(a);
}

fn includeText(name: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "nc_common.h")) return nc_common;
    if (std.mem.eql(u8, name, "fitq2_exact_bridge_common.h")) return exact_common;
    if (std.mem.eql(u8, name, "fitq2_exact_bridge_dec_common.h")) return dec_common;
    if (std.mem.eql(u8, name, "../core/fitq2_decode.h")) return decode_h;
    if (std.mem.eql(u8, name, "../core/fitq2_exact_math.h")) return exact_math;
    return null;
}

fn appendExpanded(a: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8, unit: Unit) !void {
    var seen: std.StringHashMap(void) = .init(a);
    defer seen.deinit();
    try expand(a, out, text, &seen, unit);
}

fn expand(a: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8, seen: *std.StringHashMap(void), unit: Unit) !void {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "#include \"") and std.mem.endsWith(u8, trimmed, "\"")) {
            const name = trimmed["#include \"".len .. trimmed.len - 1];
            if (includeText(name)) |expanded| {
                if (seen.contains(name)) continue;
                try seen.put(name, {});
                try expand(a, out, expanded, seen, unit);
                continue;
            }
        }
        if (std.mem.eql(u8, trimmed, "#pragma once")) continue;
        try out.appendSlice(a, line);
        try out.append(a, '\n');
    }
}
