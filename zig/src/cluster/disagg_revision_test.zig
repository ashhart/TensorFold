//! Host-only resource and transactional-ownership regressions for TCP handover.
const std = @import("std");
const fabric = @import("fabric");
const resources = @import("disagg_resources.zig");
const dw = @import("disagg_wire.zig");
const toy = @import("toy.zig");
const decode = @import("disagg_toy_decode.zig");
const t = std.testing;

test "tcp revision: worker permits remain bounded under concurrent admission" {
    const Stress = struct {
        workers: resources.Workers = .{},
        violated: std.atomic.Value(bool) = .init(false),
        fn run(s: *@This()) void {
            for (0..2000) |_| {
                if (!s.workers.acquire(3)) continue;
                if (s.workers.active.load(.acquire) > 3) s.violated.store(true, .release);
                std.atomic.spinLoopHint();
                s.workers.release();
            }
        }
    };
    var s: Stress = .{};
    var threads: [8]std.Thread = undefined;
    for (&threads) |*thread| thread.* = try std.Thread.spawn(.{}, Stress.run, .{&s});
    for (threads) |thread| thread.join();
    try t.expect(!s.violated.load(.acquire));
    try t.expectEqual(@as(u32, 0), s.workers.active.load(.acquire));
    try t.expect(!s.workers.acquire(0));
    for (0..3) |_| try t.expect(s.workers.acquire(3));
    try t.expect(!s.workers.acquire(3));
    for (0..3) |_| s.workers.release();
}

test "tcp revision: a million page rows are planned lazily and chunks reuse bounded temporary storage" {
    const layers = [_]fabric.manifest.Layer{.{
        .index = 0,
        .kind = .attention,
        .shape = &.{ 2, 1, 1_000_000, 1, 4 },
        .dims = &.{ .kv, .head, .block, .token, .head_dim },
        .dtype = .float32,
    }};
    var frames: resources.Frames = .{ .layers = &layers, .cap = 1024 };
    var count: u32 = 0;
    while (try frames.next()) |frame| {
        try t.expect(frame.rows <= 32);
        count += 1;
    }
    try t.expectEqual(@as(u32, 31250), count);
    var tracked = std.testing.FailingAllocator.init(t.allocator, .{});
    var sender = resources.Chunks.init(tracked.allocator());
    defer sender.deinit();
    var receiver = resources.Chunks.init(tracked.allocator());
    defer receiver.deinit();
    const payload: [1024]u8 = @splat(0x73);
    var peak: usize = 0;
    for (0..4096) |i| {
        const digest = dw.chunkDigest(@splat(7), @intCast(i), 0, .attention, i, 1, &payload);
        const encoded = try dw.encodeStateChunk(sender.next(), .{
            .handoff_id = @splat(7),
            .chunk_index = @intCast(i),
            .layer_index = 0,
            .kind = .attention,
            .row_start = i,
            .rows = 1,
            .payload_sha256 = digest,
            .payload = &payload,
        });
        const arrived = try receiver.next().dupe(u8, encoded);
        const chunk = try dw.decodeStateChunk(arrived);
        try t.expectEqualSlices(u8, &payload, chunk.payload);
        peak = @max(peak, tracked.allocated_bytes - tracked.freed_bytes);
    }
    try t.expect(peak < 32 * payload.len);
}

fn commitWithFailures(a: std.mem.Allocator, weights: *const toy.Weights) !void {
    var node = try decode.ToyDecodeNode.init(a, weights, 9);
    defer node.deinit();
    const old: [4]f32 = .{ 1, 2, 3, 4 };
    for (0..2) |l| for (0..2) |h| try node.rank.installSlotHeadKv(9, @intCast(l), @intCast(h), &old);
    const sink = node.sink();
    const slot = try sink.begin_fn(sink.ptr, @splat(4), .{
        .handoff_id = @splat(4),
        .fingerprint = sink.fingerprint(),
        .prompt_len = 4,
        .prompt_sha256 = @splat(0),
        .state_tokens = 4,
        .first_token = null,
        .total_chunks = 2,
        .total_state_bytes = 256,
        .state_sha256 = @splat(0),
        .manifest_json = "",
    }, undefined);
    const values: [32]f32 = @splat(9);
    const layer: fabric.manifest.Layer = .{
        .index = 0,
        .kind = .attention,
        .shape = &.{ 2, 2, 4, 1, 2 },
        .dims = &.{ .kv, .head, .block, .token, .head_dim },
        .dtype = .float32,
    };
    for (0..2) |l| {
        var current = layer;
        current.index = @intCast(l);
        try sink.put_chunk_fn(sink.ptr, slot, &current, 0, 4, std.mem.sliceAsBytes(&values));
    }
    sink.commit_fn(sink.ptr, slot, &.{ 1, 2, 3, 4 }, null) catch |err| {
        const active = node.active_staging;
        sink.abort_fn(sink.ptr, slot);
        try t.expectEqual(@as(u32, 1), active);
        for (0..2) |l| for (0..2) |h| {
            try t.expectEqualSlices(f32, &old, node.rank.slotHeadKv(9, @intCast(l), @intCast(h)).?);
        };
        try t.expectEqual(@as(u32, 0), node.active_staging);
        try t.expectEqual(@as(u32, 0), node.commits);
        try t.expectEqual(@as(u32, 1), node.aborts);
        return err;
    };
    try t.expectEqual(@as(u32, 0), node.active_staging);
    try t.expectEqual(@as(u32, 1), node.commits);
    for (0..2) |l| for (0..2) |h| {
        try t.expectEqualSlices(f32, &@as([16]f32, @splat(9)), node.rank.slotHeadKv(9, @intCast(l), @intCast(h)).?);
    };
}

test "tcp revision: sink commit OOM preserves every old head and abort owns failed staging exactly once" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const weights = try toy.Weights.init(arena.allocator(), .{ .heads = 2, .layers = 2, .hd = 2 }, 91);
    try t.checkAllAllocationFailures(t.allocator, commitWithFailures, .{&weights});
}

test "tcp revision: lazy planning preserves dense row and recurrent part order" {
    const layers = [_]fabric.manifest.Layer{
        .{ .index = 0, .kind = .attention, .shape = &.{ 2, 1, 5, 1, 2 }, .dims = &.{ .kv, .head, .block, .token, .head_dim }, .dtype = .float32 },
        .{ .index = 1, .kind = .recurrent, .shape = &.{}, .dims = &.{}, .dtype = .float32, .parts = &.{
            .{ .name = "recurrence", .shape = &.{4}, .dims = &.{.channel}, .dtype = .float32 },
            .{ .name = "conv", .shape = &.{2}, .dims = &.{.channel}, .dtype = .float32 },
        } },
    };
    const legacy = try fabric.frames.plan(t.allocator, &.{
        .{ .rows = 5, .row_bytes = 16 }, .{ .rows = 2, .row_bytes = 0, .sizes = &.{ 16, 8 } },
    }, 32);
    defer t.allocator.free(legacy);
    var lazy: resources.Frames = .{ .layers = &layers, .cap = 32 };
    for (legacy) |expected| try t.expectEqual(expected, (try lazy.next()).?);
    try t.expect(try lazy.next() == null);
}
