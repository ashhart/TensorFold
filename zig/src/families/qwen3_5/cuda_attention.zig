//! A batch with a paged stream keys its captured graph apart; the kernels read each stream through its own layout.
const std = @import("std");
const environment = @import("sys").environment;

const all_rows_name = "TF_QWEN35_ATTN_ALL_ROWS";

pub fn parseAllRows(raw: ?[]const u8) !bool {
    return environment.value(bool, all_rows_name, raw, false);
}

pub fn allRows() !bool {
    return environment.read(bool, all_rows_name, false);
}

/// Only a BF16 decode window wider than one row takes the single all-length rows launch.
pub fn rowsOnly(enabled: bool, prompt: bool, total: usize) bool {
    return enabled and !prompt and total > 1;
}

pub fn hasPages(segs: anytype) bool {
    for (segs) |sg| if (sg.pt != 0) return true;
    return false;
}

/// An fp8 decode window's partials kernel: the paged one reads each stream through its own layout.
pub fn partial8(shape: anytype, fns: anytype) @TypeOf(fns.paged) {
    return if (shape.paged) fns.paged else fns.whole;
}

/// An fp8 decode window's rows tile: w2, MT2 (paged or whole), the join, or the four-tile kernel (paged or whole).
pub fn rows8(shape: anytype, fns: anytype) @TypeOf(fns.whole) {
    return if (shape.w2) fns.w2whole else if (shape.mt2) (if (shape.paged) fns.mt2_paged else fns.mt2_whole) else (if (shape.join) fns.join else if (shape.paged) fns.paged else fns.whole);
}

/// The rows a rows-tile block takes (MT2: two m16 tiles of `group` query heads, else four) and its threads.
pub fn tileRows(shape: anytype, group: usize) usize {
    return if (shape.mt2) 32 / group else 64 / group;
}

pub fn rows8Threads(shape: anytype) usize {
    return if (shape.mt2 or shape.w2) 128 else 256;
}

test "Qwen attention path: fp8 decode kernels, tiles and threads by shape" {
    const S = struct { paged: bool = false, mt2: bool = false, w2: bool = false, join: bool = false };
    const fns = .{ .w2whole = 1, .mt2_paged = 2, .mt2_whole = 3, .join = 4, .paged = 5, .whole = 6 };
    try std.testing.expectEqual(2, rows8(S{ .paged = true, .mt2 = true }, fns));
    try std.testing.expectEqual(3, rows8(S{ .mt2 = true }, fns));
    try std.testing.expectEqual(1, rows8(S{ .w2 = true }, fns));
    try std.testing.expectEqual(4, rows8(S{ .paged = true, .join = true }, fns));
    try std.testing.expectEqual(5, rows8(S{ .paged = true }, fns));
    try std.testing.expectEqual(6, rows8(S{}, fns));
    try std.testing.expectEqual(7, partial8(S{ .paged = true }, .{ .paged = 7, .whole = 8 }));
    try std.testing.expectEqual(8, partial8(S{}, .{ .paged = 7, .whole = 8 }));
    try std.testing.expectEqual(@as(usize, 5), tileRows(S{ .mt2 = true }, 6));
    try std.testing.expectEqual(@as(usize, 10), tileRows(S{ .w2 = true }, 6));
    try std.testing.expectEqual(@as(usize, 128), rows8Threads(S{ .mt2 = true }));
    try std.testing.expectEqual(@as(usize, 128), rows8Threads(S{ .w2 = true }));
    try std.testing.expectEqual(@as(usize, 256), rows8Threads(S{ .paged = true }));
}

test "Qwen attention path: unpaged, paged and mixed segment tables" {
    const Seg = struct { pt: u64 };
    try std.testing.expect(!hasPages(@as([]const Seg, &.{})));
    try std.testing.expect(!hasPages(@as([]const Seg, &.{ .{ .pt = 0 }, .{ .pt = 0 } })));
    try std.testing.expect(hasPages(@as([]const Seg, &.{ .{ .pt = 0x4000 }, .{ .pt = 0 } })));
    try std.testing.expect(hasPages(@as([]const Seg, &.{ .{ .pt = 0 }, .{ .pt = 0x4000 } })));
}

test "Qwen attention path: all-rows flag is strict and defaults off" {
    for ([_]?[]const u8{ null, "", " ", "\t", " \t\r\n" }) |raw| try std.testing.expect(!try parseAllRows(raw));
    try std.testing.expect(!try parseAllRows("0"));
    try std.testing.expect(try parseAllRows("1"));
    for ([_][]const u8{ "2", "yes", "on", "true", "00", "1 " }) |raw| try std.testing.expectError(error.InvalidEnvironment, parseAllRows(raw));
}

test "Qwen attention path: all-rows opt-in is limited to multi-row decode windows" {
    for ([_]bool{ false, true }) |prompt| for ([_]usize{ 1, 4, 8, 16 }) |total| {
        try std.testing.expect(!rowsOnly(false, prompt, total));
        try std.testing.expectEqual(!prompt and total > 1, rowsOnly(true, prompt, total));
    };
}

test "Qwen attention path: layout is part of every captured shape key" {
    const Shape = @import("cuda_shapes.zig").Shape;
    for (1..129) |rows| for (1..rows + 1) |segments| for ([_]u8{ 1, 2, 4, 8, 16 }) |slots| {
        var plain = Shape.init(rows, segments, true, false, slots);
        for ([_]bool{ false, true }) |hidden| {
            plain.hidden = hidden;
            var pages = plain;
            pages.paged = true;
            try std.testing.expectEqual(plain.key() | (1 << 28), pages.key());
            try std.testing.expect(plain.key() != pages.key());
        }
    };
}
