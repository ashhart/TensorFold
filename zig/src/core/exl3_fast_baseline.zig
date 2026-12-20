//! Frozen-main planner, six-bucket ABI adapted, mcg on the codebook table; host hashes freeze the bodies.
const std = @import("std");
const sources = @import("kernel_sources");

pub fn requireExact(want: []const u8, got: []const u8) !void {
    if (!std.mem.eql(u8, want, got)) return error.DefaultOutputChanged;
}

pub fn source(a: std.mem.Allocator) ![]u8 {
    var text = try a.dupe(u8, @embedFile("exl3_fast_main_plan.metal"));
    defer a.free(text);
    const edits = [_][2][]const u8{
        .{ "ind[5][4]", "ind[6][4]" },       .{ "uint off[5]", "uint off[6]" },                                                                                                    .{ "pad[3]", "pad[2]" },
        .{ "bcnt[5]", "bcnt[6]" },           .{ "boff[5]", "boff[6]" },                                                                                                            .{ "b < 5u", "b < 6u" },
        .{ "uint b = 4u;", "uint b = 5u;" }, .{ "cur[5] = { boff[0], boff[1], boff[2], boff[3], boff[4] }", "cur[6] = { boff[0], boff[1], boff[2], boff[3], boff[4], boff[5] }" },
    };
    for (edits) |edit| {
        if (std.mem.indexOf(u8, text, edit[0]) == null) return error.BaselineNotAssembled;
        const next = try std.mem.replaceOwned(u8, a, text, edit[0], edit[1]);
        a.free(text);
        text = next;
    }
    const begin = std.mem.indexOf(u8, sources.core_exl3_fast, "struct TfMoePlan {") orelse return error.BaselineNotAssembled;
    const end = std.mem.indexOfPos(u8, sources.core_exl3_fast, begin, "template <uint H, uint W>") orelse return error.BaselineNotAssembled;
    const joined = try std.mem.concat(a, u8, &.{ sources.core_exl3_fast[0..begin], text, sources.core_exl3_fast[end..] });
    defer a.free(joined);
    if (std.mem.count(u8, joined, inline_mcg) != 3 or std.mem.count(u8, joined, inline_mcg32) != 1) return error.BaselineNotAssembled;
    const narrow = try std.mem.replaceOwned(u8, a, joined, inline_mcg, "} else if (false) {");
    defer a.free(narrow);
    return std.mem.replaceOwned(u8, a, narrow, inline_mcg32, "} else if (false) {");
}

/// The 16-column routed walk's and the general routed kernels' inline mcg branch; the baseline disables it.
pub const inline_mcg = "} else if (codebook == 1u) {";

/// The 32-column routed walk's inline mcg branch; the baseline disables it so mcg reads the codebook table.
pub const inline_mcg32 = "} else if (desc.codebook == 1u) {";
