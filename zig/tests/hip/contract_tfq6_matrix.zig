//! TFQ6's scalar A8 symbols held to main's kernels byte for byte: each one's shapes, and the strip paths they reach.
const std = @import("std");

pub const Shape = struct { rows: usize, n: usize, k: usize };
pub const Op = enum { gu, down };

/// A scalar A8 symbol, main's copy of it (contract_tfq6_old.hip), rows a strip, its shapes and its planted control's.
pub const Symbol = struct {
    op: Op,
    bm: usize,
    name: [:0]const u8,
    old: [:0]const u8,
    control: [:0]const u8,
    served: []const Shape,
    misaligned: []const Shape,
    planted: Shape,
};

/// The activation slots a projection's LDS stages (`MAX_SLOTS` in quant/tfq6_moe_impl.hpp): 64 gate+up, 32 down.
pub fn slots(op: Op) usize {
    return if (op == .gu) 64 else 32;
}

/// The strip decoders of tfq6_proj_strip_a8: one, two or more rows staged once, else the per-block fallback.
pub const Path = enum { one, two, many, fallback };

/// The path a strip of `nb` rows over `nbc` 128-column blocks takes; `aligned`: the weight rows start on 16 bytes.
pub fn path(op: Op, nb: usize, nbc: usize, aligned: bool) Path {
    if (!aligned or nbc > slots(op) / nb) return .fallback;
    return if (nb == 1) .one else if (nb == 2) .two else .many;
}

fn s(rows: usize, n: usize, k: usize) Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

// Each strip size at its last staged k and one block past it, three ragged last strips, and three rows at once.
const gu4 = [_]Shape{ s(1, 128, 8192), s(1, 128, 8320), s(2, 128, 4096), s(2, 128, 4224), s(4, 128, 2048), s(4, 128, 2176), s(3, 256, 512), s(5, 128, 2176), s(6, 128, 512), s(7, 256, 256) };
const gu8 = [_]Shape{ s(1, 128, 8192), s(1, 128, 8320), s(2, 128, 4096), s(2, 128, 4224), s(8, 128, 1024), s(8, 128, 1152), s(5, 256, 512), s(9, 128, 1152), s(10, 128, 512), s(11, 256, 256), s(15, 128, 256) };
const down4 = [_]Shape{ s(1, 128, 4096), s(1, 128, 4224), s(2, 128, 2048), s(2, 128, 2176), s(4, 128, 1024), s(4, 128, 1152), s(3, 256, 512), s(5, 128, 1152), s(6, 128, 512), s(7, 256, 256) };
const down8 = [_]Shape{ s(1, 128, 4096), s(1, 128, 4224), s(2, 128, 2048), s(2, 128, 2176), s(8, 128, 512), s(8, 128, 640), s(5, 256, 768), s(9, 128, 640), s(10, 128, 512), s(11, 256, 256), s(15, 128, 256) };
// Words one u32 past 16 bytes: one, two, three and a full strip then one, all through the fallback.
const off4 = [_]Shape{ s(1, 128, 256), s(2, 128, 512), s(3, 128, 256), s(5, 128, 256) };
const off8 = [_]Shape{ s(1, 128, 256), s(2, 128, 512), s(3, 128, 256), s(9, 128, 256) };

pub const symbols = [_]Symbol{
    .{ .op = .gu, .bm = 4, .name = "tf_tfq6_moe_gu_a8", .old = "tf_ctl_tfq6_old_gu_a8", .control = "tf_ctl_tfq6_moe_gu_omit_su", .served = &gu4, .misaligned = &off4, .planted = s(5, 128, 2176) },
    .{ .op = .gu, .bm = 8, .name = "tf_tfq6_moe_gu_a8_bm8", .old = "tf_ctl_tfq6_old_gu_a8_bm8", .control = "tf_ctl_tfq6_moe_gu_a8_bm8_omit_su", .served = &gu8, .misaligned = &off8, .planted = s(9, 128, 1152) },
    .{ .op = .down, .bm = 4, .name = "tf_tfq6_moe_down_a8", .old = "tf_ctl_tfq6_old_down_a8", .control = "tf_ctl_tfq6_moe_down_omit_sv", .served = &down4, .misaligned = &off4, .planted = s(5, 128, 1152) },
    .{ .op = .down, .bm = 8, .name = "tf_tfq6_moe_down_a8_bm8", .old = "tf_ctl_tfq6_old_down_a8_bm8", .control = "tf_ctl_tfq6_moe_down_a8_bm8_omit_sv", .served = &down8, .misaligned = &off8, .planted = s(9, 128, 640) },
};

/// What a symbol's shapes reach: each path, a ragged last strip, and per strip size (1, 2, BM) each capacity side.
const Reach = struct {
    paths: [4]bool = @splat(false),
    ragged: bool = false,
    staged_at_cap: [3]bool = @splat(false),
    fallback_past_cap: [3]bool = @splat(false),
    misaligned_rows: [3]bool = @splat(false),
};

fn reach(sym: Symbol) Reach {
    var r: Reach = .{};
    for (sym.served) |x| {
        const nbc = x.k / 128;
        var m0: usize = 0;
        while (m0 < x.rows) : (m0 += sym.bm) {
            const nb = @min(sym.bm, x.rows - m0);
            r.paths[@backingInt(path(sym.op, nb, nbc, true))] = true;
            if (m0 > 0 and nb < sym.bm) r.ragged = true;
            for ([_]usize{ 1, 2, sym.bm }, 0..) |size, i| if (nb == size) {
                if (nbc == slots(sym.op) / nb) r.staged_at_cap[i] = true;
                if (nbc == slots(sym.op) / nb + 1) r.fallback_past_cap[i] = true;
            };
        }
    }
    for (sym.misaligned) |x| {
        var m0: usize = 0;
        while (m0 < x.rows) : (m0 += sym.bm) {
            const nb = @min(sym.bm, x.rows - m0);
            if (path(sym.op, nb, x.k / 128, false) == .fallback) r.misaligned_rows[@min(nb, 3) - 1] = true;
        }
    }
    return r;
}

test "tfq6 scalar matrix: every symbol reaches each strip path, a ragged last strip and both capacity sides" {
    for (symbols) |sym| {
        const r = reach(sym);
        for (r.paths) |hit| try std.testing.expect(hit);
        try std.testing.expect(r.ragged);
        for (r.staged_at_cap, r.fallback_past_cap) |at, past| try std.testing.expect(at and past);
        for (r.misaligned_rows) |hit| try std.testing.expect(hit);
    }
}

test "tfq6 scalar matrix: shapes are whole 128 blocks, the planted shape splits strips, symbols are distinct" {
    for (symbols, 0..) |sym, i| {
        for ([_][]const Shape{ sym.served, sym.misaligned, &.{sym.planted} }) |list| for (list) |x| {
            try std.testing.expect(x.rows > 0 and x.n > 0 and x.k > 0 and x.n % 128 == 0 and x.k % 128 == 0);
        };
        try std.testing.expect(sym.planted.rows > sym.bm);
        try std.testing.expect(path(sym.op, sym.bm, sym.planted.k / 128, true) == .fallback);
        try std.testing.expect(path(sym.op, 1, sym.planted.k / 128, true) == .one);
        for (symbols[0..i]) |other| try std.testing.expect(!std.mem.eql(u8, sym.name, other.name));
    }
}

test "tfq6 scalar matrix: the path mirror stages up to the slots and falls back one block past them" {
    try std.testing.expectEqual(Path.one, path(.gu, 1, 64, true));
    try std.testing.expectEqual(Path.fallback, path(.gu, 1, 65, true));
    try std.testing.expectEqual(Path.many, path(.down, 8, 4, true));
    try std.testing.expectEqual(Path.fallback, path(.down, 8, 5, true));
    try std.testing.expectEqual(Path.fallback, path(.down, 1, 1, false));
}
