//! Failed drains retain real transfer operands and mapped staging until completion is confirmed.
const std = @import("std");
const gpu = @import("gpu.zig");
const pack = @import("pack_cache.zig");
const Mock = @import("exact_accel_faults.zig").Mock;
const t = std.testing;
const a = t.allocator;

fn noRelease() !void {
    try t.expect(Mock.outstanding);
    try t.expect(!Mock.early_release);
    try t.expectEqual(@as(usize, 0), Mock.destroys);
    try t.expectEqual(@as(usize, 0), Mock.unmaps);
    try t.expectEqual(@as(usize, 0), Mock.frees);
}

test "transfer lifetime: failed synchronous transfer and repeated drain retain both buffers" {
    var bytes: [64]u8 = @splat(7);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    const dst: gpu.Buffer = .{ .handle = 1, .memory = 11, .len = bytes.len };
    const stage: gpu.Buffer = .{ .handle = 2, .memory = 22, .len = bytes.len, .ptr = &bytes, .coherent = true };
    Mock.wait_fails = true;
    try t.expectError(error.GpuTimeout, ctx.copyFromHostStaging(dst, 0, stage, bytes.len));
    ctx.freeBuffer(dst);
    ctx.freeBuffer(stage);
    try noRelease();
    try t.expectError(error.GpuTimeout, ctx.waitIdle());
    try noRelease();
    Mock.wait_fails = false;
    try ctx.waitIdle();
    try t.expectEqual(@as(usize, 2), Mock.destroys);
    try t.expectEqual(@as(usize, 1), Mock.unmaps);
    try t.expectEqual(@as(usize, 2), Mock.frees);
}

test "transfer lifetime: temporary upload staging remains mapped after failed completion" {
    var bytes: [512]u8 = @splat(7);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    const data: [128]u8 = @splat(3);
    const dst: gpu.Buffer = .{ .handle = 1, .memory = 11, .len = 128 };
    Mock.wait_fails = true;
    try t.expectError(error.GpuTimeout, ctx.upload(dst, 0, &data));
    ctx.freeBuffer(dst);
    try noRelease();
    Mock.wait_fails = false;
    try ctx.waitIdle();
    try t.expectEqual(@as(usize, 2), Mock.destroys);
    try t.expect(!Mock.early_release);
}

test "transfer lifetime: ping-pong upload and download retain outstanding operands on slot wait failure" {
    var bytes: [16384]u8 = @splat(7);
    var data: [32768]u8 = @splat(3);
    for ([_]bool{ false, true }) |download| {
        var ctx = Mock.init(a, &bytes);
        defer Mock.cleanup(&ctx) catch unreachable;
        const device: gpu.Buffer = .{ .handle = 1, .memory = 11, .len = data.len };
        ctx.staging_buf = .{ .handle = 2, .memory = 22, .ptr = &bytes, .len = bytes.len, .coherent = true };
        Mock.wait_fails = true;
        if (download) try t.expectError(error.GpuTimeout, ctx.download(device, 0, &data)) else try t.expectError(error.GpuTimeout, ctx.upload(device, 0, &data));
        ctx.freeBuffer(device);
        ctx.freeBuffer(ctx.staging_buf.?);
        ctx.staging_buf = null;
        try noRelease();
        Mock.wait_fails = false;
        try ctx.waitIdle();
        try t.expectEqual(@as(usize, 2), Mock.destroys);
    }
}

test "transfer lifetime: actual streaming cache failure holds destination and staging until drain" {
    const data = try a.alloc(u8, (32 << 20) + 4096);
    defer a.free(data);
    @memset(data, 3);
    const stage = try a.alloc(u8, 32 << 20);
    defer a.free(stage);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "pending.vktf" });
    defer a.free(path);
    var writer = pack.Writer.init(a);
    defer writer.deinit();
    try writer.addBytes("test.weight", 1, 256, pack.FORMAT_QK4_256, data);
    try writer.saveToPath(path, 42);
    var ctx = Mock.init(a, stage);
    defer Mock.cleanup(&ctx) catch unreachable;
    Mock.wait_fails = true;
    try t.expectError(error.GpuTimeout, pack.PackCache.tryLoadPathStreaming(a, &ctx, path, 42));
    try noRelease();
    Mock.wait_fails = false;
    try ctx.waitIdle();
    try t.expectEqual(@as(usize, 2), Mock.destroys);
    try t.expect(!Mock.early_release);
}

test "transfer lifetime: failed submission with unknown execution requires a confirmed device drain" {
    var bytes: [64]u8 = @splat(7);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    const dst: gpu.Buffer = .{ .handle = 1, .memory = 11, .len = bytes.len };
    const stage: gpu.Buffer = .{ .handle = 2, .memory = 22, .len = bytes.len, .ptr = &bytes, .coherent = true };
    Mock.submit_fails = true;
    Mock.submit_uncertain = true;
    Mock.wait_fails = true;
    try t.expectError(error.SubmitFailed, ctx.copyFromHostStaging(dst, 0, stage, bytes.len));
    ctx.freeBuffer(dst);
    ctx.freeBuffer(stage);
    try noRelease();
    try t.expectError(error.GpuTimeout, ctx.waitIdle());
    try noRelease();
    Mock.wait_fails = false;
    try ctx.waitIdle();
    try t.expectEqual(@as(usize, 2), Mock.destroys);
}

test "transfer lifetime: failed shutdown drain retains staging and its pending ownership records" {
    var bytes: [64]u8 = @splat(7);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    const dst: gpu.Buffer = .{ .handle = 1, .memory = 11, .len = bytes.len };
    const stage: gpu.Buffer = .{ .handle = 2, .memory = 22, .len = bytes.len, .ptr = &bytes, .coherent = true };
    ctx.staging_buf = stage;
    Mock.wait_fails = true;
    try t.expectError(error.GpuTimeout, ctx.copyFromHostStaging(dst, 0, stage, bytes.len));
    ctx.freeBuffer(dst);
    ctx.destroyOwnedResources();
    try noRelease();
    try t.expect(ctx.staging_buf != null);
    Mock.wait_fails = false;
    try ctx.waitIdle();
    ctx.freeBuffer(stage);
    ctx.staging_buf = null;
    try t.expectEqual(@as(usize, 2), Mock.destroys);
}

test "transfer lifetime: ownership allocation failure happens before any submission" {
    var bytes: [64]u8 = @splat(7);
    var ctx = Mock.init(a, &bytes);
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    ctx.a = failing.allocator();
    defer Mock.cleanup(&ctx) catch unreachable;
    const dst: gpu.Buffer = .{ .handle = 1, .memory = 11, .len = bytes.len };
    const stage: gpu.Buffer = .{ .handle = 2, .memory = 22, .len = bytes.len, .ptr = &bytes, .coherent = true };
    try t.expectError(error.AllocFailed, ctx.copyFromHostStaging(dst, 0, stage, bytes.len));
    try t.expectEqual(@as(usize, 0), Mock.submits);
    ctx.freeBuffer(dst);
    ctx.freeBuffer(stage);
    try t.expect(!Mock.early_release);
}

test "transfer lifetime: a retry cannot overwrite shared staging while an earlier drain still fails" {
    var bytes: [64]u8 = @splat(7);
    const data: [64]u8 = @splat(3);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    const dst: gpu.Buffer = .{ .handle = 1, .memory = 11, .len = bytes.len };
    const stage: gpu.Buffer = .{ .handle = 2, .memory = 22, .len = bytes.len, .ptr = &bytes, .coherent = true };
    ctx.staging_buf = stage;
    Mock.wait_fails = true;
    _ = try ctx.copyFromHostStagingAsync(dst, 0, stage, 0, bytes.len);
    try t.expectError(error.GpuTimeout, ctx.upload(dst, 0, &data));
    try t.expectEqual(@as(usize, 1), Mock.submits);
    for (bytes) |b| try t.expectEqual(@as(u8, 7), b);
    ctx.freeBuffer(dst);
    ctx.freeBuffer(stage);
    ctx.staging_buf = null;
    try noRelease();
}
