//! DFlash2 scalar arithmetic where the shared kernels use a different reduction or rounding order.
const std = @import("std");
pub const body = @embedFile("../../../kernels/metal/core/qwen4_dflash2.metal");
pub const prefix = "#define TF_QH 16\n#define TF_KVH 2\n#define TF_D 128\n";
pub const gather = @import("dflash2_tap_gather.zig");
pub const text = prefix ++ body ++ gather.source;
pub const Norm = extern struct { rows: u32, heads: u32, dim: u32, eps: f32 };
pub const Rope = extern struct { rows: u32, heads: u32, dim: u32 };
pub const Attention = extern struct { rows: u32, cap: u32, kept: u32, window: u32, causal: u32, scale: f32, begin: u64, end: u64 };
// The reused top-k's span rows and result rows, plus each norm's inverse (at most 128 heads of width 2048).
pub const inverse_bytes = 128 * 16 * 4;
pub const result_bytes = 16 * 136;
pub const topk_bytes = 16 * 16 * 136;
pub const score_bytes = 8 * 16 * (2047 + 8) * 4;
pub const device_bytes = inverse_bytes + result_bytes + topk_bytes + score_bytes + @import("dflash2_rope.zig").max_bytes;
test "Qwen4 DFlash2 Metal source uses explicit 16/2/128 geometry and bounded argument words" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Attention));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(Attention, "begin"));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Norm));
    try @import("metal_control.zig").audit(text);
    for ([_][]const u8{ "simd_sum", "atomic_", "threadgroup_barrier" }) |s| try std.testing.expect(std.mem.indexOf(u8, body, s) == null);
}
