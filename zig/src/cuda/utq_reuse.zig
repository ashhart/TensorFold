//! Shape checks for optional Qwen4 CUDA decode kernels. Unsupported slabs use the original launch.
const std = @import("std");

pub fn mixedSupportedMask(comptime utq: type) u32 {
    var mask: u32 = 0;
    for ([_]u8{ 3, 4, 5, 6, 7 }) |r| mask |= @as(u32, 1) << utq.plan.pairBit(.gauss128_i8, r).?;
    for ([_]u8{ 8, 9, 10 }) |r| mask |= @as(u32, 1) << utq.plan.pairBit(.gauss1024_i8, r).?;
    return mask;
}

/// Only combinations of the eight specializations in utq_mixed_lookup.cuh may share a grid.
pub fn mixed(w: anytype, ids: u64, slots: u32, split: u32, supported: u32) bool {
    if (ids == 0 or slots == 0 or slots > 128 or slots % 8 != 0 or w.num_experts != 256) return false;
    if (w.e_rate_cb == 0 or w.e_word_off == 0 or w.lut_i8 == 0) return false;
    if (w.n != w.eff_n or w.k != w.eff_k) return false;
    if (w.pair_mask == 0 or w.pair_mask & ~supported != 0) return false;
    return (w.n == 512 and w.k == 2048 and split == 8) or
        (w.n == 2048 and w.k == 512 and split == 1);
}

test "UTQ mixed decode requires complete unpadded projections and per-expert metadata" {
    const supported: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 10) | (1 << 11) | (1 << 12);
    const W = struct {
        n: u32 = 512,
        k: u32 = 2048,
        eff_n: u32 = 512,
        eff_k: u32 = 2048,
        num_experts: u32 = 256,
        e_rate_cb: u64 = 64,
        e_word_off: u64 = 128,
        lut_i8: u64 = 256,
        pair_mask: u32 = 0x1c,
    };
    const expect = std.testing.expect;
    for ([_]u32{ 0x04, 0x0e, 0x1a, 0x1c, 0x414, 0x418, 0xc08, 0xc10, 0x1c00, 0x141a }) |mask| {
        for (1..17) |i| {
            const slots: u32 = @intCast(8 * i);
            try expect(mixed(W{ .pair_mask = mask }, 1, slots, 8, supported));
            const down: W = .{ .pair_mask = mask, .n = 2048, .eff_n = 2048, .k = 512, .eff_k = 512 };
            try expect(mixed(down, 1, slots, 1, supported));
            try expect(!mixed(down, 1, slots, 8, supported));
        }
    }
    for ([_]u32{ 0, 1, 7, 15, 129, 256 }) |n| try expect(!mixed(W{}, 1, n, 8, supported));
    for ([_]u32{ 0, 0x20, 0x38, 0x2000, 0x80000c }) |mask|
        try expect(!mixed(W{ .pair_mask = mask }, 1, 8, 8, supported));
    try expect(!mixed(W{}, 0, 8, 8, supported));
    try expect(!mixed(W{}, 1, 8, 4, supported));
    inline for (.{ "e_rate_cb", "e_word_off", "lut_i8", "num_experts", "eff_k", "eff_n", "n", "k" }) |field| {
        var w: W = .{};
        @field(w, field) = 0;
        try expect(!mixed(w, 1, 8, 8, supported));
    }
}

pub const DenseBatch = enum {
    b2_w4,
    b4_w4,
    b4_w8,
    b8_w8,

    pub fn width(self: DenseBatch) u32 {
        return switch (self) {
            .b2_w4 => 2,
            .b4_w4, .b4_w8 => 4,
            .b8_w8 => 8,
        };
    }

    pub fn warps(self: DenseBatch) u32 {
        return switch (self) {
            .b2_w4, .b4_w4 => 4,
            .b4_w8, .b8_w8 => 8,
        };
    }
};

/// Selects dense batch kernel (8 warps for wide shapes matching dense_rot2, 4 otherwise) with <= 2048 elements/split.
pub fn denseBatch(ws: anytype, rows: u32, split: u32) ?DenseBatch {
    if (rows < 2 or rows > 16) return null;
    if (ws.len != 1 and ws.len != 2) return null;
    const w = ws[0];
    if (w.codebook != .gauss1024_i8 or w.bpw_x2 < 8 or w.bpw_x2 > 12) return null;
    var n = w.n;
    if (ws.len == 2) {
        const u = ws[1];
        if (w.signs != u.signs or w.k != u.k or w.codebook != u.codebook or w.bpw_x2 != u.bpw_x2) return null;
        if (!(w.n == 8192 and (u.n == 4096 or u.n == 8192)) and !(w.n == 512 and u.n == 512)) return null;
        n += u.n;
    }
    return switch (w.k) {
        2048 => switch (n) {
            248320, 16384 => if (split != 1) null else if (rows <= 4) .b4_w8 else .b8_w8,
            12288 => if (split != 2) null else if (rows <= 4) .b4_w8 else .b8_w8,
            8192 => if (split != 4) null else if (rows <= 4) .b4_w8 else .b8_w8,
            4096 => if (split != 2) null else if (rows == 2) .b2_w4 else .b4_w4,
            1024 => if (split != 8) null else if (rows == 2) .b2_w4 else .b4_w4,
            512 => if (split != 8) null else if (rows <= 8) .b2_w4 else .b4_w4,
            else => null,
        },
        4096 => if (n != 2048 or split != 8) null else if (rows == 2) .b2_w4 else .b4_w4,
        512 => if (n == 2048 and split == 1) .b2_w4 else null,
        else => null,
    };
}

test "UTQ dense reuse preserves split boundaries and handles arbitrary rows 2..16 across CB2 rates 8..12" {
    const W = struct {
        n: u32,
        k: u32 = 2048,
        codebook: enum { gauss128_i8, gauss1024_i8 } = .gauss1024_i8,
        bpw_x2: u8 = 12,
        signs: u64 = 16,
    };
    const cases = [_][3]u32{
        .{ 248320, 2048, 1 }, .{ 16384, 2048, 1 },
        .{ 12288, 2048, 2 },  .{ 8192, 2048, 4 },
        .{ 4096, 2048, 2 },   .{ 1024, 2048, 8 },
        .{ 512, 2048, 8 },    .{ 2048, 4096, 8 },
        .{ 2048, 512, 1 },
    };
    const expect = std.testing.expect;
    for ([_]u8{ 8, 9, 10, 11, 12 }) |rate| {
        for (cases) |p| {
            const w = [_]W{.{ .n = p[0], .k = p[1], .bpw_x2 = rate }};
            for (0..18) |rows| {
                for (0..10) |split| {
                    const b = denseBatch(&w, @intCast(rows), @intCast(split));
                    const ok = split == p[2] and rows >= 2 and rows <= 16;
                    try expect((b != null) == ok);
                    if (b) |plan| {
                        try expect((plan.warps() == 8) == (p[0] >= 8192));
                        try expect(p[1] % (p[2] * 128) == 0 and p[1] / p[2] <= 2048);
                    }
                }
            }
        }
    }
    const a: W = .{ .n = 8192 };
    const b: W = .{ .n = 4096 };
    const g: W = .{ .n = 512 };
    try expect(denseBatch(&[_]W{ a, b }, 3, 2) == .b4_w8);
    try expect(denseBatch(&[_]W{ a, b }, 8, 2) == .b8_w8);
    try expect(denseBatch(&[_]W{ a, a }, 16, 1) == .b8_w8);
    try expect(denseBatch(&[_]W{ g, g }, 2, 8) == .b2_w4);
    try expect(denseBatch(&[_]W{ g, g }, 5, 8) == .b4_w4);
    try expect(denseBatch(&[_]W{ g, g }, 16, 8) == .b4_w4);
    for ([_]W{ .{ .n = 4096, .signs = 32 }, .{ .n = 4096, .bpw_x2 = 10 }, .{ .n = 4096, .k = 4096 }, .{ .n = 4096, .codebook = .gauss128_i8 }, .{ .n = 4095 } }) |other|
        try expect(denseBatch(&[_]W{ a, other }, 16, 2) == null);
    try expect(denseBatch(&[_]W{ b, a }, 16, 2) == null);
    try expect(denseBatch(&[_]W{ a, b, b }, 16, 1) == null);
    try expect(denseBatch(&[_]W{.{ .n = 8192, .bpw_x2 = 7 }}, 8, 4) == null);
    try expect(denseBatch(&[_]W{.{ .n = 8192, .bpw_x2 = 13 }}, 8, 4) == null);
}
