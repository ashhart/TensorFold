//! DFlash2 absorb pages on HIP: 64-row pages cover a span once, and each page size takes one tile family.
const std = @import("std");
const hip = @import("hip");
const absorb = @import("absorb.zig");

const registry = hip.registry;
const entries = hip.launches.mlx_entries;
const Ops = hip.ops.Ops;

/// A drafter's absorb products as (n, k): fc over its concatenated taps, then a layer's keys or values.
const Geometry = struct { hidden: u32, taps: u32, kv: u32 };

/// Muse Glimmer 1.5's DFlash-2 drafter (5 taps of 6656, 8 heads of 128), then the stock Qwen3.8-27B one.
const geometries = [_]Geometry{ .{ .hidden = 6656, .taps = 5, .kv = 1024 }, .{ .hidden = 5120, .taps = 5, .kv = 1024 } };

/// RDNA 3.5 first, then every other GPU with a table: the rule is the same on each.
const gpus = [_][]const u8{ "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1100", "gfx1201", "gfx942" };

fn products(g: Geometry) [2][2]u32 {
    return .{ .{ g.hidden, g.taps * g.hidden }, .{ g.kv, g.hidden } };
}

/// The shape `affine` gives a page's product of `m` rows under `o`: weights at 4 bits, group 64, bf16 tables.
fn shapeOf(o: Ops, nk: [2]u32, m: u32) registry.Shape {
    return .{ .m = m, .n = nk[0], .k = nk[1], .bits = 4, .group = 64, .fp16 = !o.bf16, .round = o.window };
}

/// The family of the entry `affine` takes for a page's product of `m` rows under `o`, matrix cores on or off.
fn familyOf(gfx: []const u8, matrix_on: bool, o: Ops, nk: [2]u32, m: u32) ?registry.Family {
    const r = entries.kernelsOn(gfx);
    const path: registry.Path = if (o.prefill) .prefill else .decode;
    const e = r.select(entries.envOn(gfx, true, true, matrix_on), .mlx, .project, path, shapeOf(o, nk, m)) orelse return null;
    return e.family;
}

/// Whether every page size from 1 to 64 rows takes an entry of one family under `o`, on `gfx`.
fn oneFamily(gfx: []const u8, matrix_on: bool, o: Ops, nk: [2]u32) !bool {
    const first = familyOf(gfx, matrix_on, o, nk, 1) orelse return error.NoTile;
    for (1..absorb.page_rows + 1) |m| {
        const f = familyOf(gfx, matrix_on, o, nk, @intCast(m)) orelse return error.NoTile;
        if (f != first) return false;
    }
    return true;
}

fn targetOps(arena: *hip.Arena) Ops {
    return .{ .l = undefined, .bf16 = true, .stream = hip.counting, .arena = arena };
}

test "DFlash2 absorb pages: a span is cut into pages of at most 64 rows, in order, covering it once" {
    try std.testing.expectEqual(@as(usize, 64), absorb.page_rows);
    try std.testing.expect(absorb.page(0, 0) == null);
    for (1..300) |total| {
        var at: usize = 0;
        var pages: usize = 0;
        while (absorb.page(total, at)) |p| {
            try std.testing.expectEqual(at, p.at);
            try std.testing.expect(p.n >= 1 and p.n <= absorb.page_rows);
            // every page but the last is full
            if (p.at + p.n < total) try std.testing.expectEqual(absorb.page_rows, p.n);
            at = p.at + p.n;
            pages += 1;
        }
        try std.testing.expectEqual(total, at);
        try std.testing.expectEqual((total + absorb.page_rows - 1) / absorb.page_rows, pages);
        try std.testing.expect(absorb.page(total, total) == null and absorb.page(total, total + 1) == null);
    }
    try std.testing.expectEqual(absorb.Page{ .at = 64, .n = 36 }, absorb.page(100, 64).?);
}

test "DFlash2 absorb pages: an absorb's ops take the prompt's tiles and change nothing else" {
    var arena = hip.Arena.counting();
    const o = targetOps(&arena);
    const p = absorb.ops(o);
    try std.testing.expect(p.prefill and !o.prefill);
    try std.testing.expect(p.window == o.window and p.bf16 == o.bf16 and p.stream == o.stream);
    try std.testing.expect(p.arena == o.arena and p.blas == o.blas and p.route_tap == null);
}

test "DFlash2 absorb pages: on gfx115x every page size from 1 to 64 rows takes one family, so ring bytes agree" {
    var arena = hip.Arena.counting();
    const o = absorb.ops(targetOps(&arena));
    for (gpus) |gfx| for ([_]bool{ true, false }) |matrix_on| for (geometries) |g| for (products(g)) |nk| {
        if (!try oneFamily(gfx, matrix_on, o, nk)) {
            std.debug.print("{s} matrix {}: ({d}, {d}) changes family by page size\n", .{ gfx, matrix_on, nk[0], nk[1] });
            return error.TestUnexpectedResult;
        }
        // a 1-row page and a full 64-row page write their rows on the same tile family
        const one = familyOf(gfx, matrix_on, o, nk, 1).?;
        try std.testing.expectEqual(one, familyOf(gfx, matrix_on, o, nk, absorb.page_rows).?);
    };
}

test "DFlash2 absorb pages: the decode tiles split pages by size on gfx115x, the bytes absorb no longer takes" {
    var arena = hip.Arena.counting();
    const o = targetOps(&arena);
    for ([_][]const u8{ "gfx1150", "gfx1151", "gfx1152", "gfx1153" }) |gfx| for (geometries) |g| for (products(g)) |nk| {
        // a call outside a lane round: the stream tile to 15 rows, the matrix cores from 16
        try std.testing.expect(!try oneFamily(gfx, true, o, nk));
        try std.testing.expectEqual(registry.Family.stream, familyOf(gfx, true, o, nk, 15).?);
        try std.testing.expectEqual(registry.Family.gemm, familyOf(gfx, true, o, nk, 16).?);
    };
}
