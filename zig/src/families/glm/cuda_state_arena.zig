//! GLM's CUDA state arena: one zeroed device allocation handed out field by field.
const std = @import("std");
const cuda = @import("cuda");

/// Sub-allocations of one device allocation, 256-byte aligned like the driver's own.
pub const Arena = struct {
    buf: cuda.DeviceBuffer,
    used: usize = 0,

    pub fn take(a: *Arena, bytes: usize) u64 {
        const at = std.mem.alignForward(usize, a.used, 256);
        a.used = at + bytes;
        std.debug.assert(a.used <= a.buf.len);
        return a.buf.ptr + at;
    }
};

/// Allocates `sizes` (bytes) in one zeroed device buffer and hands out each field's address in order.
pub fn arena(d: *const cuda.Driver, sizes: []const usize, out: []u64) !Arena {
    var total: usize = 0;
    for (sizes) |n| total += std.mem.alignForward(usize, n, 256);
    var a: Arena = .{ .buf = try cuda.DeviceBuffer.alloc(d, @max(total, 256)) };
    errdefer a.buf.free();
    try a.buf.fill8(0, null);
    for (sizes, out) |n, *p| p.* = a.take(n);
    return a;
}

const l2_persist = cuda.memory_receipt.l2_persist;

/// Contiguous KDA conv + double-buffered recurrent state span [conv .. rec + 2 * kda_layers * rec_layer].
pub fn kdaSpan(conv: u64, rec: u64, kda_layers: usize, rec_layer: usize) l2_persist.Span {
    if (kda_layers == 0 or rec_layer == 0 or rec == 0) return .{};
    const total_rec = std.math.mul(usize, 2 * kda_layers, rec_layer) catch return .{};
    if (conv != 0 and rec > conv and rec - conv <= 64 * 1024 * 1024) {
        return l2_persist.contiguousSpan(conv, rec + total_rec);
    }
    return .{ .ptr = rec, .bytes = total_rec };
}

/// Best-effort Blackwell/GB10 L2 persistence pinning for GLM's contiguous KDA recurrent state slab.
pub fn pinKda(d: *const cuda.Driver, stream: cuda.Stream, conv: u64, rec: u64, kda_layers: usize, rec_layer: usize) l2_persist.Result {
    const span = kdaSpan(conv, rec, kda_layers, rec_layer);
    return l2_persist.apply(d, stream, span.ptr, span.bytes);
}

test "GLM KDA L2 persistence: contiguous conv+rec span pins on sm_120, gates conservatively on sm_121, skips pure MLA" {
    const MiB: usize = 1024 * 1024;
    const rtx: l2_persist.Caps = .{ .l2_bytes = 96 * MiB, .max_persisting = 64 * MiB, .max_window = 128 * MiB };
    const spark: l2_persist.Caps = .{ .l2_bytes = 24 * MiB, .max_persisting = 18 * MiB, .max_window = 64 * MiB };

    // Pure MLA GLM (0 KDA layers): empty span.
    try std.testing.expectEqual(l2_persist.Span{}, kdaSpan(0x1000, 0x2000, 0, 64 * 1024));

    // Compact TP-sharded KDA slab (8 MiB): pins on both RTX PRO 6000 and GB10 Spark.
    const conv_ptr: u64 = 0x4000_0000;
    const rec_ptr: u64 = conv_ptr + 512 * 1024;
    const compact = kdaSpan(conv_ptr, rec_ptr, 8, 512 * 1024);
    try std.testing.expectEqual(conv_ptr, compact.ptr);
    try std.testing.expectEqual(512 * 1024 + 8 * MiB, compact.bytes);
    try std.testing.expectEqual(@as(f32, 1.0), l2_persist.computePlan(rtx, compact.ptr, compact.bytes).?.hit_ratio);
    try std.testing.expectEqual(@as(f32, 1.0), l2_persist.computePlan(spark, compact.ptr, compact.bytes).?.hit_ratio);

    // Full single-rank KDA slab (48 MiB): pins whole on RTX PRO 6000, skips on GB10 24 MiB L2.
    const full = kdaSpan(conv_ptr, rec_ptr, 24, 1 * MiB);
    try std.testing.expectEqual(512 * 1024 + 48 * MiB, full.bytes);
    try std.testing.expectEqual(@as(f32, 1.0), l2_persist.computePlan(rtx, full.ptr, full.bytes).?.hit_ratio);
    try std.testing.expectEqual(l2_persist.Outcome.skipped_oversized_for_small_l2, l2_persist.classify(spark, full.ptr, full.bytes).outcome);
}
