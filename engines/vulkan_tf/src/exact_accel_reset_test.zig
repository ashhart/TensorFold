//! Batched reset fills keep their device-local operands owned through the model's unwind until a confirmed drain.
const std = @import("std");
const gpu = @import("gpu.zig");
const Model = @import("model.zig").Model;
const Mock = @import("exact_accel_faults.zig").Mock;
const t = std.testing;
const a = t.allocator;

/// Handles 10 and 30 are device-local scratch; 20 is coherent host scratch, cleared on the host.
const device: u64 = (1 << 1) | (1 << 3);
const host: u64 = 1 << 2;

/// The reset state the constructor allocates, through the model's own scratch allocators.
fn resetModel(ctx: *gpu.Context) !Model {
    var m: Model = undefined;
    m.a = a;
    m.ctx = ctx;
    m.pos = 9;
    m.scratch_bufs = .empty;
    m.host_logits = &.{};
    m.mamba_conv_state_buf = .{};
    m.mamba_ssm_state_buf = .{};
    errdefer m.freeScratch();
    m.gdn_conv_buf = try m.allocDevScratch(256);
    m.gdn_state_buf = try m.allocHostScratch(256);
    m.short_conv_state_buf = try m.allocDevScratch(512);
    return m;
}

/// Failed drains keep the filled buffers; one confirmed drain destroys each exactly once, and later drains add nothing.
fn drainsReclaimOnce(ctx: *gpu.Context) !void {
    try t.expectEqual(@as(u64, 0), Mock.destroyed & device);
    Mock.wait_fails = true;
    for (0..2) |_| try t.expectError(error.GpuTimeout, ctx.waitIdle());
    try t.expectEqual(@as(u64, 0), Mock.destroyed & device);
    Mock.wait_fails = false;
    try ctx.waitIdle();
    try t.expectEqual(device | host, Mock.destroyed);
    try t.expectEqual(@as(u64, 0), Mock.destroyed_early & device);
    try t.expectEqual(@as(usize, 3), Mock.destroys);
    try ctx.waitIdle();
    try t.expectEqual(@as(usize, 3), Mock.destroys);
    try t.expectEqual(@as(usize, 0), ctx.dma_buffers.items.len);
}

test "reset fill: an unconfirmed reset fill keeps device-local state through the constructor's unwind" {
    var bytes: [1024]u8 = @splat(7);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    var m = try resetModel(&ctx);
    Mock.wait_fails = true;
    try t.expectError(error.GpuTimeout, m.reset());
    try t.expectEqual(@as(u32, 9), m.pos);
    try t.expectEqual(@as(usize, 2), Mock.fills);
    try t.expectEqual(@as(usize, 1), Mock.submits);
    for (bytes[0..256]) |b| try t.expectEqual(@as(u8, 0), b);
    m.freeScratch(); // the constructor's errdefer and the model's teardown
    try t.expect(Mock.outstanding);
    try t.expectEqual(host, Mock.destroyed);
    try drainsReclaimOnce(&ctx);
}

test "reset fill: an ambiguous reset submission keeps the fill operands until a confirmed device drain" {
    var bytes: [1024]u8 = @splat(7);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    var m = try resetModel(&ctx);
    Mock.submit_fails = true;
    Mock.submit_uncertain = true;
    try t.expectError(error.SubmitFailed, m.reset());
    Mock.submit_fails = false;
    m.freeScratch();
    try t.expectEqual(host, Mock.destroyed);
    try drainsReclaimOnce(&ctx);
}

test "reset fill: refusals before queue work submit nothing and release the reset state at once" {
    var bytes: [1024]u8 = @splat(7);
    for (0..3) |mode| {
        var ctx = Mock.init(a, &bytes);
        defer Mock.cleanup(&ctx) catch unreachable;
        var m = try resetModel(&ctx);
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        if (mode == 0) ctx.a = failing.allocator();
        Mock.begin_fails = mode == 1;
        Mock.reset_fails = mode == 2;
        if (mode == 2) ctx.cmd_used = 1;
        try t.expectError(if (mode == 0) error.AllocFailed else error.SubmitFailed, m.reset());
        ctx.a = a;
        try t.expectEqual(@as(usize, 0), Mock.submits);
        try t.expectEqual(@as(usize, 0), Mock.fills);
        try t.expectEqual(@as(usize, 0), ctx.dma_buffers.items.len);
        m.freeScratch();
        try t.expectEqual(device | host, Mock.destroyed);
        try t.expectEqual(@as(u64, 0), Mock.destroyed_early);
    }
}

test "reset fill: a confirmed reset fill reclaims every operand once at teardown" {
    var bytes: [1024]u8 = @splat(7);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    var m = try resetModel(&ctx);
    try m.reset();
    try t.expectEqual(@as(u32, 0), m.pos);
    try t.expectEqual(@as(usize, 0), ctx.dma_buffers.items.len);
    m.freeScratch();
    try t.expectEqual(device | host, Mock.destroyed);
    try t.expectEqual(@as(u64, 0), Mock.destroyed_early);
    try t.expectEqual(@as(usize, 3), Mock.destroys);
}
