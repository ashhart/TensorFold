//! Unit and live Dual-Die ANE tests for `ane.zig` replicas and `ane_share.zig` parallel multi-stream execution.
const std = @import("std");
const mtl = @import("metal.zig");
const ane = mtl.ane;
const share_mod = @import("ane_share.zig");

test "ane share stream policy: 32+ cores fan out across up to 4 streams, single-die stays at 1" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 1), share_mod.streamCountFor(0, 16));
    try t.expectEqual(@as(u32, 1), share_mod.streamCountFor(16, 16));
    try t.expectEqual(@as(u32, 1), share_mod.streamCountFor(32, 1));
    try t.expectEqual(@as(u32, 2), share_mod.streamCountFor(32, 2));
    try t.expectEqual(@as(u32, 3), share_mod.streamCountFor(32, 3));
    try t.expectEqual(@as(u32, 4), share_mod.streamCountFor(32, 4));
    try t.expectEqual(@as(u32, 4), share_mod.streamCountFor(32, 16));
    try t.expectEqual(@as(u32, 4), share_mod.streamCountFor(32, 64));
    try t.expectEqual(@as(u32, 4), share_mod.streamCountFor(64, 8));
}

test "ane multi-replica 1x1 conv matches single-replica output bit-for-bit across 4 concurrent threads" {
    if (@import("builtin").os.tag != .macos or !ane.available()) return error.SkipZigTest;
    const t = std.testing;
    try t.expect(ane.numCores() >= 16);
    try t.expect(ane.numEngines() >= 1);
    const a = t.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const k = 256;
    const n = 64;
    const s = 128;
    const weights = try ane.Blob.init(a, &.{n * k});
    defer weights.deinit(a);
    const w = weights.values(0, n * k);
    for (w, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i * 7919 % 41)) - 20)) / 64.0);
    const mil = try ane.conv(a, k, n, s);
    defer a.free(mil);
    const program = try ane.Program.initWithReplicas(mil, weights.bytes, ane.max_replicas);
    defer program.deinit();
    try t.expectEqual(@as(u32, ane.max_replicas), program.replicaCount());
    var xs: [ane.max_replicas]ane.Surface = undefined;
    var ys: [ane.max_replicas]ane.Surface = undefined;
    var reqs: [ane.max_replicas]ane.Request = undefined;
    var ref_ys: [ane.max_replicas][]f16 = undefined;
    for (0..ane.max_replicas) |i| {
        xs[i] = try ane.Surface.init(device, k * s * 2);
        ys[i] = try ane.Surface.init(device, n * s * 2);
        const buf = xs[i].buffer.slice(f16, k * s);
        for (buf, 0..) |*v, j| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((j + i * 97) * 104729 % 33)) - 16)) / 8.0);
        const ref_req = try program.request(xs[i], ys[i]);
        defer ref_req.deinit();
        try ref_req.run();
        ref_ys[i] = try a.dupe(f16, ys[i].buffer.slice(f16, n * s));
        @memset(ys[i].buffer.slice(f16, n * s), 0);
        reqs[i] = try program.requestOn(i, xs[i], ys[i]);
    }
    defer {
        for (0..ane.max_replicas) |i| {
            a.free(ref_ys[i]);
            reqs[i].deinit();
            xs[i].deinit();
            ys[i].deinit();
        }
    }
    const Runner = struct {
        fn go(req: ane.Request, failed: *std.atomic.Value(bool)) void {
            req.run() catch failed.store(true, .release);
        }
    };
    var failed: std.atomic.Value(bool) = .init(false);
    var threads: [ane.max_replicas]std.Thread = undefined;
    for (0..ane.max_replicas) |i| threads[i] = try std.Thread.spawn(.{}, Runner.go, .{ reqs[i], &failed });
    for (threads) |th| th.join();
    try t.expect(!failed.load(.acquire));
    for (0..ane.max_replicas) |i| try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_ys[i]), std.mem.sliceAsBytes(ys[i].buffer.slice(f16, n * s)));
}

test "ane share 4-stream Dual-Die execution matches 1-stream output bit-for-bit across 1..8 slices" {
    if (@import("builtin").os.tag != .macos or !ane.available()) return error.SkipZigTest;
    const t = std.testing;
    const a = t.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const k: usize = 256;
    const n: usize = 128;
    const layers: usize = 2;
    const slices: u32 = 8;
    const Ctx = struct {
        fn make(_: *anyopaque, _: usize, layer: usize) anyerror!ane.Program {
            const scratch = std.heap.page_allocator;
            const blob = try ane.Blob.init(scratch, &.{n * k});
            defer blob.deinit(scratch);
            const w = blob.values(0, n * k);
            for (w, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i + layer * 131) * 7919 % 41)) - 20)) / 64.0);
            const mil = try ane.conv(scratch, k, n, share_mod.width);
            defer scratch.free(mil);
            return ane.Program.init(mil, blob.bytes);
        }
    };
    var ctx: Ctx = .{};
    const shape: share_mod.Shape = .{ .input = k, .output = n, .layers = layers, .weights = n * k };
    const sh1 = try share_mod.Share.initWithStreams(a, device, queue, &ctx, Ctx.make, shape, n, slices, false, 1);
    defer sh1.deinit();
    const sh4 = try share_mod.Share.initWithStreams(a, device, queue, &ctx, Ctx.make, shape, n, slices, false, 4);
    defer sh4.deinit();
    try t.expectEqual(@as(u32, 1), sh1.streams());
    try t.expectEqual(@as(u32, 4), sh4.streams());

    for (0..slices) |si| {
        const x1 = sh1.inputs[si].buffer.slice(f16, k * share_mod.width);
        const x4 = sh4.inputs[si].buffer.slice(f16, k * share_mod.width);
        for (x1, x4, 0..) |*v1, *v4, j| {
            const val: f16 = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((j + si * 37) * 104729 % 33)) - 16)) / 8.0);
            v1.* = val;
            v4.* = val;
        }
    }

    for ([_]u32{ 1, 2, 3, 4, 5, 8 }) |used| {
        for (0..layers) |layer| {
            for (0..used) |si| {
                @memset(sh1.outputs[si].buffer.slice(f16, n * share_mod.width), 0);
                @memset(sh4.outputs[si].buffer.slice(f16, n * share_mod.width), 0);
            }
            const p1 = sh1.next(layer, used);
            sh1.event.set(p1[0]);
            while (sh1.event.value() < p1[1]) std.atomic.spinLoopHint();

            const p4 = sh4.next(layer, used);
            sh4.event.set(p4[0]);
            while (sh4.event.value() < p4[1]) std.atomic.spinLoopHint();

            try t.expect(!sh1.failed.load(.acquire));
            try t.expect(!sh4.failed.load(.acquire));
            for (0..used) |si| {
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(sh1.outputs[si].buffer.slice(f16, n * share_mod.width)), std.mem.sliceAsBytes(sh4.outputs[si].buffer.slice(f16, n * share_mod.width)));
            }
        }
    }
}

test "ane share 4-stream helpers park cleanly when idle and wake for a new prompt chunk" {
    if (@import("builtin").os.tag != .macos or !ane.available()) return error.SkipZigTest;
    const t = std.testing;
    const a = t.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const k: usize = 256;
    const n: usize = 64;
    const Ctx = struct {
        fn make(_: *anyopaque, _: usize, _: usize) anyerror!ane.Program {
            const scratch = std.heap.page_allocator;
            const blob = try ane.Blob.init(scratch, &.{n * k});
            defer blob.deinit(scratch);
            for (blob.values(0, n * k), 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i * 17 % 11)) - 5)) / 32.0);
            const mil = try ane.conv(scratch, k, n, share_mod.width);
            defer scratch.free(mil);
            return ane.Program.init(mil, blob.bytes);
        }
    };
    var ctx: Ctx = .{};
    const shape: share_mod.Shape = .{ .input = k, .output = n, .layers = 1, .weights = n * k };
    const sh = try share_mod.Share.initWithStreams(a, device, queue, &ctx, Ctx.make, shape, n, 4, false, 4);
    defer sh.deinit();
    for (0..4) |si| {
        for (sh.inputs[si].buffer.slice(f16, k * share_mod.width), 0..) |*v, j| {
            v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((j + si * 7) % 9)) - 4)) / 8.0);
        }
    }
    const p0 = sh.next(0, 4);
    sh.event.set(p0[0]);
    while (sh.event.value() < p0[1]) std.atomic.spinLoopHint();
    const ref0 = try a.dupe(f16, sh.outputs[3].buffer.slice(f16, n * share_mod.width));
    defer a.free(ref0);
    // Let helpers exhaust their spin budget and park on idle_cond, then wake them for a second chunk.
    const ts: std.c.timespec = .{ .sec = 0, .nsec = 40 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&ts, null);
    @memset(sh.outputs[3].buffer.slice(f16, n * share_mod.width), 0);
    const p1 = sh.next(0, 4);
    sh.event.set(p1[0]);
    while (sh.event.value() < p1[1]) std.atomic.spinLoopHint();
    try t.expect(!sh.failed.load(.acquire));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ref0), std.mem.sliceAsBytes(sh.outputs[3].buffer.slice(f16, n * share_mod.width)));
}
