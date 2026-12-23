//! Host and Metal unit tests for GLM-5.4 (glm_loop).
const std = @import("std");
const mtl = @import("metal");
const gl = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");

test {
    _ = gl;
}

test "glm_loop: metallib pipelines compile and dispatch bounds checks refuse zero dims" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    const queue = try device.queue();
    defer queue.deinit();
    const buf = try device.buffer(256, mtl.ResourceOptions.shared);
    defer buf.deinit();
    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.serial);
    try std.testing.expectError(error.InvalidDispatchDims, k.encodeEmbed(enc, buf, .{ .buf = buf }, buf, 0, 32, 64));
    try std.testing.expectError(error.InvalidDispatchDims, k.encodeRms(enc, buf, .{ .buf = buf }, buf, 1, 0, 1e-5));
    try std.testing.expectError(error.InvalidDispatchDims, k.encodeMoeRoute(enc, buf, .{ .buf = buf }, buf, buf, 1, 0, 1, 1.0));
    try std.testing.expectError(error.BufferOutOfBounds, k.encodeEmbed(enc, buf, .{ .buf = buf }, buf, 1, 1024, 1024));
    enc.end();
}

test "glm_loop: vision smartResize enforces patch*merge divisibility and token cap" {
    const vc: gl.config.VisionConfig = .{};
    const sz = try gl.vision.smartResize(vc, 448, 448, 256);
    try std.testing.expectEqual(@as(u32, 448), sz[0]);
    try std.testing.expectEqual(@as(u32, 448), sz[1]);
    const big = try gl.vision.smartResize(vc, 4096, 2048, 512);
    try std.testing.expect((big[0] % 28) == 0 and (big[1] % 28) == 0);
    try std.testing.expect((big[0] / 28) * (big[1] / 28) <= 512);
}

test "glm_loop expert_cache: LRU evicts oldest unpinned slot without clobbering same-batch hits" {
    const t = std.testing;
    var lru = try gl.expert_cache.LruTable.init(t.allocator, 4, 2);
    defer lru.deinit();

    var slots: [4]u32 = undefined;
    var misses: [4]gl.expert_cache.LruTable.Miss = undefined;
    const m1 = try lru.prepareBatch(3, &.{ 0, 1, 2, 3 }, &slots, &misses);
    try t.expectEqual(@as(usize, 4), m1);
    try t.expectEqual(@as(u64, 0), lru.hits);
    try t.expectEqual(@as(u64, 4), lru.misses);

    const m2 = try lru.prepareBatch(3, &.{ 0, 3, 4, 5 }, &slots, &misses);
    try t.expectEqual(@as(usize, 2), m2);
    try t.expectEqual(@as(u64, 2), lru.hits);
    try t.expectEqual(@as(u64, 6), lru.misses);
    try t.expect(lru.map[3 * gl.config.max_experts + 0] >= 0);
    try t.expect(lru.map[3 * gl.config.max_experts + 3] >= 0);
    try t.expect(lru.map[3 * gl.config.max_experts + 4] >= 0);
    try t.expect(lru.map[3 * gl.config.max_experts + 5] >= 0);
    try t.expectEqual(@as(i32, -1), lru.map[3 * gl.config.max_experts + 1]);
    try t.expectEqual(@as(i32, -1), lru.map[3 * gl.config.max_experts + 2]);
}

test "glm_loop: encodeRmsStrided refuses invalid stride and shardNumber partitions deterministically" {
    const t = std.testing;
    try t.expectEqual(@as(?u32, 1), gl.shards.shardNumber("model-00001-of-00282.safetensors"));
    try t.expectEqual(@as(?u32, 274), gl.shards.shardNumber("/dir/model-00274-of-00282.safetensors"));
    try t.expectEqual(@as(?u32, null), gl.shards.shardNumber("model.safetensors"));
    try t.expect(!gl.shards.isRank0EpShard("model-00001-of-00282.safetensors"));
    try t.expect(!gl.shards.isRank0EpShard("model-00002-of-00282.safetensors"));
    try t.expect(gl.shards.isRank0EpShard("model-00004-of-00282.safetensors"));
    try t.expect(gl.shards.isRank0EpShard("model-00005-of-00282.safetensors"));

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const buf = try device.buffer(256, mtl.ResourceOptions.shared);
    defer buf.deinit();
    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.serial);
    try t.expectError(error.InvalidDispatchDims, k.encodeRmsStrided(enc, buf, 0, .{ .buf = buf }, buf, 0, 1, 32, 16, 32, 1e-5));
    try t.expectError(error.BufferOutOfBounds, k.encodeRmsStrided(enc, buf, 0, .{ .buf = buf }, buf, 0, 4, 64, 64, 128, 1e-5));
    enc.end();
}
