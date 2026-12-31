//! Host verification of NVFP4 WMMA SwiGLU rounding points, unscaled e2m1 dequant, and post-group scale placement.
const std = @import("std");

extern fn tf_host_nv4_swiglu(f32, f32, bool) u16;
extern fn tf_host_nv4_swiglu_matches_separate() bool;
extern fn tf_host_nv4_dequant_exact() bool;
extern fn tf_host_nv4_scale_placement(u16, c_uint, f32, bool) u32;

test "NVFP4 WMMA host: SwiGLU preserves BF16 rounding points on 0.5 + 1/512 counterexample and sweep" {
    try std.testing.expectEqual(@as(u16, 0x3e9f), tf_host_nv4_swiglu(0.501953125, 1.0, true));
    try std.testing.expectEqual(@as(u16, 0x3ea0), tf_host_nv4_swiglu(0.501953125, 1.0, false));
    try std.testing.expect(tf_host_nv4_swiglu_matches_separate());
}

test "NVFP4 WMMA host: unscaled v_perm dequant matches e2m1 levels for decode, records, and native prefill" {
    try std.testing.expect(tf_host_nv4_dequant_exact());
}

test "NVFP4 WMMA host: post-group scale placement matches scalar overflow and NaN semantics" {
    // 0x7f7f * 6.0 overflows to +inf before * (1/8), matching nvfp4_tiles.hpp; pre-scaling stayed finite (0x7f3f).
    const post_inf = tf_host_nv4_scale_placement(0x7f7f, 7, 0.125, true);
    const pre_fin = tf_host_nv4_scale_placement(0x7f7f, 7, 0.125, false);
    try std.testing.expectEqual(@as(u32, 0x7f800000), post_inf);
    try std.testing.expectEqual(@as(u16, 0x7f3f), @as(u16, @truncate(pre_fin >> 16)));
    // 0x7f7f * 6.0 * 0.0 -> (+inf) * 0.0 = NaN post-scale, matching nvfp4_tiles.hpp; pre-scaling gave 0.0.
    const post_nan: f32 = @bitCast(tf_host_nv4_scale_placement(0x7f7f, 7, 0.0, true));
    const pre_zero: f32 = @bitCast(tf_host_nv4_scale_placement(0x7f7f, 7, 0.0, false));
    try std.testing.expect(std.math.isNan(post_nan));
    try std.testing.expectEqual(@as(f32, 0.0), pre_zero);
}
