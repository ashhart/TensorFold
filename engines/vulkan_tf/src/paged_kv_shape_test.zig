const std = @import("std");
const kv = @import("paged_kv.zig");
const gpu = @import("gpu.zig");
const t = std.testing;

fn refuses(count: usize, stripes: usize, row_bytes: usize, context: u32, expected: anyerror) !void {
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var ctx: gpu.Context = undefined;
    try t.expectError(expected, kv.Pool.create(failing.allocator(), &ctx, count, stripes, row_bytes, context));
    try t.expect(!failing.has_induced_failure);
}

test "sparse KV shape: empty geometry refuses before host or GPU allocation" {
    try refuses(0, 2, 128, 256, error.InvalidSparseGeometry);
    try refuses(2, 0, 128, 256, error.InvalidSparseGeometry);
    try refuses(2, 2, 0, 256, error.InvalidSparseGeometry);
    try refuses(2, 2, 128, 0, error.InvalidSparseGeometry);
}

test "sparse KV shape: overflowing byte geometry refuses before allocator use" {
    const max: usize = std.math.maxInt(usize);
    try refuses(2, 2, max, 256, error.InvalidSparseGeometry);
    try refuses(2, max, 128, 256, error.InvalidSparseGeometry);
    try refuses(max, 2, 128, 256, error.InvalidSparseGeometry);
    try refuses(16, 1, max / (@as(usize, kv.page_tokens) * 16), 256, error.InvalidSparseGeometry);
}

test "sparse KV shape: live allocator overflow refuses without reaching Vulkan" {
    var ctx: gpu.Context = undefined;
    try t.expectError(error.InvalidSparseGeometry, kv.Pool.create(t.allocator, &ctx, 2, 2, std.math.maxInt(usize), 256));
}

test "sparse KV shape: unrepresentable rounded context refuses before allocation" {
    try refuses(2, 2, 128, std.math.maxInt(u32), error.ContextLengthExceeded);
}

test "sparse KV shape: valid geometry retains byte layout and whole-page rounding" {
    for ([_]u32{ 1, 256, 257, 1048576 }) |context| {
        const shape = try kv.layout(2, 2, 128, context);
        const pages: usize = (@as(usize, context) + kv.page_tokens - 1) / kv.page_tokens;
        try t.expectEqual(pages, shape.virtual_pages);
        try t.expectEqual(@as(usize, 32768), shape.stripe_bytes);
        try t.expectEqual(pages * 2 * 32768, shape.virtual_bytes);
    }
    const boundary = try kv.layout(2, 2, 128, std.math.maxInt(u32) - 255);
    try t.expectEqual(@as(usize, std.math.maxInt(u32) / kv.page_tokens), boundary.virtual_pages);
}

test "sparse KV shape: valid geometry reaches the allocator without calling Vulkan on OOM" {
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var ctx: gpu.Context = undefined;
    try t.expectError(error.OutOfMemory, kv.Pool.create(failing.allocator(), &ctx, 2, 2, 128, 256));
    try t.expect(failing.has_induced_failure);
}
