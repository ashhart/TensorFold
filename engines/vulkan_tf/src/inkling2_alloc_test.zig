//! Shared load sizing and refusal checks use the same plan as the real allocations.
const std = @import("std");
const allocation = @import("inkling2_alloc.zig");
const status = @import("memory_status.zig");
const C = @import("inkling2.zig");
test "Inkling memory: load preflight includes packed padding, small weights, scratch and initial KV" {
    const specs = [_]struct { byte_len: usize }{ .{ .byte_len = 1 }, .{ .byte_len = 4097 } };
    const options: allocation.LoadOptions = .{ .context = 65536, .chunk_rows = 2048, .initial_global_ring = 32768, .buckets = true, .splitk = true, .paged = false };
    const needed = allocation.loadBytes(&specs, 201024, 200058, options, false);
    const plan = allocation.Scratch.init(2048, 201024, 200058, true, true);
    try std.testing.expectEqual(@as(usize, 200058 * 4), plan.host_logits.bytes);
    try std.testing.expectEqual(@as(usize, 201024 * 4), plan.logits_buf.bytes);
    try std.testing.expect(needed > 12288 + allocation.smallLayout().total_bytes + plan.deviceBytes(false));
    try status.require(.{ .operation = .load, .needed = needed, .free = needed });
    try std.testing.expectError(error.OutOfDeviceMemory, status.require(.{ .operation = .load, .needed = needed, .free = needed - 1 }));
    var paged = options;
    paged.paged = true;
    const global = 16 * @as(u64, C.NUM_KV_HEADS) * 32768 * C.HEAD_DIM * 2;
    try std.testing.expectEqual(global, needed - allocation.loadBytes(&specs, 201024, 200058, paged, false));
    const without_optional = allocation.Scratch.init(2048, 201024, 200058, false, false);
    try std.testing.expectEqual(@as(usize, 0), without_optional.gu_bucket_buf.bytes);
    try std.testing.expectEqual(@as(usize, 0), without_optional.splitk_buf.bytes);
    try std.testing.expect(plan.deviceBytes(false) > without_optional.deviceBytes(false));
    try std.testing.expectEqual(@as(u64, plan.tokens_buf.bytes + plan.out_tok_buf.bytes + plan.logits_buf.bytes), plan.deviceBytes(true) - plan.deviceBytes(false));
}
