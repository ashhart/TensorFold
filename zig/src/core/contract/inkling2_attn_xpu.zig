//! Xe2's chain for Inkling 2's float64 attention reference, and the clip's NaN rule of the card's fmin.
const std = @import("std");
const ref = @import("inkling2_attn_ref.zig");

/// Xe2's DPAS counted as CUDA's mma, over the baseline's chunks: 256 keys global, 128 sliding, folded in order.
pub const chain: ref.Chain = .{ .dot = 8 * 17, .tile = 4 * 17 + 1, .unit = 0x1p-23, .fold = .{
    .global_tiles = 4,
    .global_subs = 0,
    .global_chunk = 256,
    .sliding_tiles = 2,
    .sliding_chunks = 9,
} };

test "the XPU chain folds 256-key global chunks" {
    try std.testing.expectEqual(@as(usize, 256), chain.fold.global_chunk);
}

test "the prep model's f32 clip is @min(thr / norm, 1): a NaN norm gives 1 there too, as OpenCL's fmin does" {
    var nan_norm: f32 = std.math.nan(f32);
    nan_norm = 0.5 / nan_norm;
    try std.testing.expectEqual(@as(f32, 1), @min(nan_norm, 1.0));
}
