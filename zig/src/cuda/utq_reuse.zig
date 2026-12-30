//! Shape checks for optional Qwen4 CUDA decode kernels. Unsupported slabs use the original launch.
const std = @import("std");

pub fn mixedSupportedMask(comptime utq: type) u32 {
    var mask: u32 = 0;
    for ([_]u8{ 5, 6, 7 }) |r| mask |= @as(u32, 1) << utq.plan.pairBit(.gauss128_i8, r).?;
    for ([_]u8{ 8, 9 }) |r| mask |= @as(u32, 1) << utq.plan.pairBit(.gauss1024_i8, r).?;
    return mask;
}

/// Only combinations of the five specializations in utq_mixed_lookup.cuh may share a grid.
pub fn mixed(w: anytype, ids: u64, slots: u32, split: u32, supported: u32) bool {
    if (ids == 0 or slots == 0 or slots > 128 or slots % 8 != 0 or w.num_experts != 256) return false;
    if (w.e_rate_cb == 0 or w.e_word_off == 0 or w.lut_i8 == 0) return false;
    if (w.n != w.eff_n or w.k != w.eff_k) return false;
    if (@popCount(w.pair_mask) != 3 or w.pair_mask & ~supported != 0) return false;
    return (w.n == 512 and w.k == 2048 and split == 8) or
        (w.n == 2048 and w.k == 512 and split == 1);
}

test "UTQ mixed decode requires complete unpadded projections and per-expert metadata" {
    const supported: u32 = (1 << 2) | (1 << 3) | (1 << 4) | (1 << 10) | (1 << 11);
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
    for ([_]u32{ 0x1c, 0x414, 0x418, 0xc08, 0xc10 }) |mask| {
        for (1..17) |i| {
            const slots: u32 = @intCast(8 * i);
            try expect(mixed(W{ .pair_mask = mask }, 1, slots, 8, supported));
            const down: W = .{ .pair_mask = mask, .n = 2048, .eff_n = 2048, .k = 512, .eff_k = 512 };
            try expect(mixed(down, 1, slots, 1, supported));
            try expect(!mixed(down, 1, slots, 8, supported));
        }
    }
    for ([_]u32{ 0, 1, 7, 15, 129, 256 }) |n| try expect(!mixed(W{}, 1, n, 8, supported));
    for ([_]u32{ 0, 4, 0xc00, 0x1d, 0x38, 0x80000c }) |mask|
        try expect(!mixed(W{ .pair_mask = mask }, 1, 8, 8, supported));
    try expect(!mixed(W{}, 0, 8, 8, supported));
    try expect(!mixed(W{}, 1, 8, 4, supported));
    inline for (.{ "e_rate_cb", "e_word_off", "lut_i8", "num_experts", "eff_k", "eff_n", "n", "k" }) |field| {
        var w: W = .{};
        @field(w, field) = 0;
        try expect(!mixed(w, 1, 8, 8, supported));
    }
}
