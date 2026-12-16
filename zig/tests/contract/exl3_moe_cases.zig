//! Registered MoE dimensions and descriptor mixes, shared with host coverage checks.
const std = @import("std");
const c = @import("contract").spec;

pub const Kind = enum { gate, up, down };
pub const Mode = enum { low, high, books, control, tail, h5, mixed, reuse, shared, guard_control };
pub const Variant = struct { mode: Mode = .low, bm32: bool = false, unaligned: bool = false };
pub const experts = 16;
pub const picks = 8;

pub fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

pub const served = [_]c.Shape{ sh(16, 256, 512), sh(17, 256, 256), sh(31, 384, 256) };
pub const wide = [_]c.Shape{ sh(65, 256, 512), sh(95, 256, 256), sh(97, 384, 256) };
pub const shared = [_]c.Shape{ sh(3072, 256, 256), sh(3073, 256, 256), sh(4097, 256, 256) };

pub fn halvesFor(mode: Mode, kind: Kind, e: usize) u16 {
    const kk = @backingInt(kind);
    return switch (mode) {
        .low => if ((e + kk) % 2 == 0) 4 else 6,
        .high => @intCast(8 + 2 * ((e + kk) % 3)),
        .books => ([_]u16{ 4, 6, 8, 10, 12 })[(e + kk) % 5],
        .h5 => 5,
        .reuse => ([_]u16{ 4, 5, 6, 8, 10, 12 })[e % 6],
        else => ([_]u16{ 4, 5, 6, 8, 10, 12 })[(e + kk) % 6],
    };
}

pub const list = [_]struct { v: Variant, name: []const u8 }{
    .{ .v = .{ .mode = .low }, .name = "h4/h6 mixed and empty experts" },
    .{ .v = .{ .mode = .high }, .name = "h8/h10/h12 mixed experts" },
    .{ .v = .{ .mode = .books }, .name = "mul1, mcg and inst3 codebooks" },
    .{ .v = .{ .mode = .control }, .name = "control: the mul1 multiplier's last hex digit" },
    .{ .v = .{ .mode = .h5 }, .name = "h5 BM16 aligned" },
    .{ .v = .{ .mode = .h5, .unaligned = true }, .name = "h5 BM16 two-byte aligned" },
    .{ .v = .{ .mode = .h5, .bm32 = true }, .name = "h5 BM32 aligned" },
    .{ .v = .{ .mode = .h5, .bm32 = true, .unaligned = true }, .name = "h5 BM32 two-byte aligned" },
    .{ .v = .{ .mode = .mixed, .unaligned = true }, .name = "mixed widths BM16 rebuild" },
    .{ .v = .{ .mode = .mixed, .bm32 = true, .unaligned = true }, .name = "mixed widths BM32 rebuild" },
    .{ .v = .{ .mode = .reuse }, .name = "mixed widths BM16 gate/up plan reuse" },
    .{ .v = .{ .mode = .reuse, .bm32 = true }, .name = "mixed widths BM32 gate/up plan reuse" },
    .{ .v = .{ .mode = .shared, .bm32 = true }, .name = "shared prompt scratch and enlarged chunk tails" },
    .{ .v = .{ .mode = .guard_control, .bm32 = true }, .name = "control: shared prompt metadata write" },
};

test "MoE contract host: registered fixtures cover h5 and six buckets in every projection role" {
    for ([_]Mode{ .mixed, .reuse }) |mode| for ([_]Kind{ .gate, .up, .down }) |kind| {
        var seen: [13]bool = @splat(false);
        for (0..experts) |e| seen[halvesFor(mode, kind, e)] = true;
        for ([_]usize{ 4, 5, 6, 8, 10, 12 }) |h| try std.testing.expect(seen[h]);
    };
    for (0..experts) |e| {
        try std.testing.expectEqual(halvesFor(.reuse, .gate, e), halvesFor(.reuse, .up, e));
        try std.testing.expect(halvesFor(.mixed, .gate, e) != halvesFor(.mixed, .up, e));
    }
}
