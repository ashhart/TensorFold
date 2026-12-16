//! TF_FLASHNEXT_HEAD_MXFP8's re-code: a BF16 lm_head as the codes and scales a checkpoint MXFP8 head stores.
const std = @import("std");
const head = @import("head_mxfp8.zig");
const drafter = @import("cuda_mtp_mxfp8.zig");

/// Row-major E4M3 codes [rows * cols] and UE8M0 scales [rows * cols / 32], the layout projection.mxfp8 packs.
pub const Codes = struct {
    codes: []u8,
    scales: []u8,

    pub fn deinit(c: Codes, gpa: std.mem.Allocator) void {
        gpa.free(c.scales);
        gpa.free(c.codes);
    }
};

/// Re-codes BF16 `weights` [rows, cols] by the drafter's no-saturation scale rule; a non-finite weight refuses first.
pub fn encode(gpa: std.mem.Allocator, weights: []const u8, rows: usize, cols: usize) !Codes {
    if (rows == 0 or cols == 0 or cols % head.k_tile != 0) return error.HeadMxfp8Geometry;
    const n = try std.math.mul(usize, rows, cols);
    if (weights.len != try std.math.mul(usize, n, 2)) return error.HeadMxfp8Geometry;
    for (0..n) |i| if (std.mem.readInt(u16, weights[i * 2 ..][0..2], .little) & 0x7f80 == 0x7f80) return error.HeadMxfp8NonFinite;
    const codes = try gpa.alloc(u8, n);
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(u8, n / head.group);
    drafter.encode(weights, rows, cols, codes, scales);
    return .{ .codes = codes, .scales = scales };
}
