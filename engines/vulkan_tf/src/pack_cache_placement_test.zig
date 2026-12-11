//! The real streaming cache loader must distinguish absent files from failed GPU placement.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const pack = @import("pack_cache.zig");
const os = @import("os.zig");
const a = std.testing.allocator;
var attempts: usize = 0;
fn createBuffer(_: vk.VkDevice, _: *const vk.VkBufferCreateInfo, _: ?*const anyopaque, _: *vk.VkBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
    attempts += 1;
    return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
}
fn load(ctx: *gpu.Context, path: []const u8, fp: u64) !?pack.PackCache {
    const result = pack.PackCache.tryLoadPathChecked(a, ctx, path, fp, false);
    if (comptime @typeInfo(@TypeOf(result)) == .error_union) return try result;
    return result;
}
test "Inkling memory: valid warm cache placement OOM propagates and never becomes a cache miss" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "warm.vktf" });
    defer a.free(path);
    var writer = pack.Writer.init(a);
    defer writer.deinit();
    try writer.addBytes("test.weight", 1, 256, pack.FORMAT_QK4_256, &(@as([144]u8, @splat(7))));
    try writer.saveToPath(path, 42);
    var ctx: gpu.Context = undefined;
    ctx.device = @ptrFromInt(1);
    ctx.caps = .{ .max_alloc_bytes = 1024 * 1024 };
    ctx.dev = undefined;
    ctx.dev.createBuffer = createBuffer;
    if (comptime @hasField(gpu.Context, "requested_context")) ctx.requested_context = 8192;
    if (comptime @hasField(gpu.Context, "last_memory_failure")) ctx.last_memory_failure = null;
    attempts = 0;
    var invalid = try load(&ctx, path, 43);
    defer if (invalid) |*cache| cache.deinit();
    try std.testing.expect(invalid == null);
    try std.testing.expectEqual(@as(usize, 0), attempts);
    const failed = load(&ctx, path, 42);
    try std.testing.expectError(error.OutOfDeviceMemory, failed);
    try std.testing.expect(attempts > 0);
    try std.testing.expectEqual(@as(u32, 8192), ctx.last_memory_failure.?.context);
    try std.testing.expect(ctx.last_memory_failure.?.operation == .cache);
}
