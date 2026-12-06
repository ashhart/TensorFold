//! Mixed-width routed experts on each projection's affine_mm (TF_GLM_MIXED_NAX): selection, pipelines, fallbacks.
const std = @import("std");
const t = std.testing;
const mtl = @import("metal");
const affine = @import("affine.zig");
const wide = @import("wide.zig");
const mixed = @import("mixed_nax.zig");
const kernels = @import("kernels.zig");
const Config = @import("config.zig").Config;

const c: Config = .{};

/// A routed projection [experts, n, k] at `bits` in groups of `group`, no bytes behind it.
fn q(bits: u8, group: u16, n: u32, k: u32) affine.Affine {
    const empty: affine.Ref = .{ .buf = undefined };
    return .{ .w = empty, .s = empty, .b = empty, .n = n, .k = k, .bits = bits, .group = group };
}

/// GLM-5.3-Flash's routed gate (or up) and down at the given widths, all g64.
fn layer(gu: u8, down: u8) [3]affine.Affine {
    const g = q(gu, 64, c.moe_inter, c.hidden);
    return .{ g, g, q(down, 64, c.hidden, c.moe_inter) };
}

fn planOf(on: bool, l: [3]affine.Affine) ?mixed.Plan {
    return mixed.plan(on, l[0], l[1], l[2]);
}

test "GLM gathers: mixed NAX takes 4/4/5, 4/4/6, 4/4/8 and 2/2/4 on each projection's own affine_mm" {
    for ([_][2]u8{ .{ 4, 5 }, .{ 4, 6 }, .{ 4, 8 }, .{ 2, 4 }, .{ 4, 2 }, .{ 5, 4 }, .{ 8, 6 }, .{ 6, 8 } }) |w| {
        const l = layer(w[0], w[1]);
        // the issue's layers: one width for gate and up, another for down, sent to the sorted gathers today
        try t.expectEqual(wide.Routed.gather, wide.routed(l[0], l[1], l[2], false));
        try t.expectEqual(mixed.Plan{ .gate_up = w[0], .down = w[1] }, planOf(true, l).?);
        // negative control: switched off, the same layer keeps the sorted gathers' bytes
        try t.expectEqual(@as(?mixed.Plan, null), planOf(false, l));
    }
}

test "GLM gathers: mixed NAX leaves uniform 4/64 and 2/64 on their tiles and takes uniform 5, 6 and 8 when on" {
    for ([_]u8{ 4, 2 }) |bits| {
        const l = layer(bits, bits);
        try t.expect(wide.routed(l[0], l[1], l[2], false) != .gather);
        try t.expectEqual(@as(?mixed.Plan, null), planOf(true, l));
    }
    for ([_]u8{ 5, 6, 8 }) |bits| try t.expectEqual(mixed.Plan{ .gate_up = bits, .down = bits }, planOf(true, layer(bits, bits)).?);
}

test "GLM gathers: mixed NAX refuses FP8, 3 bits, other groups, split stacks and two gate/up widths" {
    const good = layer(4, 5);
    var fp8 = good;
    fp8[2].fp8 = true;
    var split = good;
    split[0].more = 1;
    split[1].more = 1;
    var three = good;
    three[2].bits = 3; // a sorted row width with no affine_mm here
    var g32 = good;
    g32[2].group = 32;
    var g128 = good;
    g128[0].group = 128;
    g128[1].group = 128;
    var apart = good;
    apart[1].bits = 6;
    for ([_][3]affine.Affine{ fp8, split, three, g32, g128, apart }) |l| try t.expectEqual(@as(?mixed.Plan, null), planOf(true, l));
}

test "GLM gathers: mixed NAX refuses partial tiles and mismatched shapes at the boundary" {
    const good = layer(4, 6);
    try t.expect(planOf(true, good) != null);
    // down's rows one 32-row step short of a 64-wide tile; down reading the act at another width
    var short = good;
    short[2].n = c.hidden - 32;
    var narrow = good;
    narrow[2].k = c.moe_inter - 64;
    // gate and up one 64-column group wider than down reads; gate and up of two shapes
    var wide_act = good;
    wide_act[0].n += 64;
    wide_act[1].n += 64;
    var shapes = good;
    shapes[1].k = c.hidden - 64;
    for ([_][3]affine.Affine{ short, narrow, wide_act, shapes }) |l| try t.expectEqual(@as(?mixed.Plan, null), planOf(true, l));
    // the smallest whole tiles pass: gate and up 64 rows, k and down's n one 64-group
    try t.expect(planOf(true, .{ q(4, 64, 64, 64), q(4, 64, 64, 64), q(5, 64, 64, 64) }) != null);
}

test "GLM gathers: mixed NAX takes exactly the opted-in g64 tiled layers of every width triple" {
    var taken: usize = 0;
    for (affine.row_bits) |gb| for (affine.row_bits) |ub| for (affine.row_bits) |db| for ([_]u16{ 32, 64 }) |group| {
        const l = [3]affine.Affine{ q(gb, group, 2048, 4096), q(ub, group, 2048, 4096), q(db, group, 4096, 2048) };
        const p = planOf(true, l);
        try t.expectEqual(@as(?mixed.Plan, null), planOf(false, l));
        const uniform = gb == ub and ub == db and (gb == 4 or gb == 2);
        const want = group == 64 and gb == ub and gb != 3 and db != 3 and !uniform;
        try t.expectEqual(want, p != null);
        if (p) |x| {
            try t.expectEqual(wide.Routed.gather, wide.routed(l[0], l[1], l[2], false));
            try t.expect(mixed.tiled(l[0]) and mixed.tiled(l[2]) and x.gate_up == gb and x.down == db);
            taken += 1;
        }
    };
    // gate=up at 2, 4, 5, 6 or 8 bits with down at any of those five, less uniform 4/64 and 2/64
    try t.expectEqual(@as(usize, 5 * 5 - 2), taken);
}

fn mark(i: usize) mtl.Pipeline {
    return .{ .id = @ptrFromInt(0x10000 * (i + 1)) };
}

fn set(i: usize) @import("../../core/affine_mm.zig").Pipes {
    var p: @import("../../core/affine_mm.zig").Pipes = undefined;
    for (&p, 0..) |*x, j| x.* = mark(i * 8 + j);
    return p;
}

test "GLM gathers: mixed NAX launches each width on the pipelines compiled for it" {
    var w: wide.Pipes = undefined;
    w.mm2 = set(2);
    w.mm5 = set(5);
    w.mm6 = set(6);
    w.mm8 = set(8);
    const mm4 = set(4);
    for (mixed.widths) |bits| {
        const got = mixed.pipes(bits, mm4, &w);
        try t.expectEqual(set(bits)[1].id, got[1].id);
        try t.expectEqual(set(bits)[7].id, got[7].id);
        // the dense products' own choice agrees at every width wide.zig compiles
        if (bits != 4) try t.expectEqual(got[0].id, wide.mm(&w, q(bits, 64, 64, 64)).?[0].id);
    }
    // planted fault: gate/up and down at two widths, as the uniform path would, launches down on gate's codes
    const p = planOf(true, layer(4, 5)).?;
    try t.expect(mixed.pipes(p.gate_up, mm4, &w)[3].id != mixed.pipes(p.down, mm4, &w)[3].id);
}

test "GLM gathers: mixed NAX is off unless TF_GLM_MIXED_NAX turns it on at load" {
    try t.expectEqual(false, std.meta.fieldInfo(kernels.Kernels, .mixed_nax).attrs.defaultValue(bool).?);
    try t.expectEqualStrings("TF_GLM_MIXED_NAX", mixed.switch_name);
}
