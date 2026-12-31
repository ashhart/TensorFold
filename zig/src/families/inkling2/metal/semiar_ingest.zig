//! A stream's ingest: the command buffer that commits a chunk of verified tap rows into its stored context.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const batch = @import("semiar_batch.zig");
const buffers = @import("semiar_buffers.zig");
const encode = @import("semiar_encode.zig");
const policy = @import("semiar_policy.zig");

const Stream = lanes.Stream;

/// Each slot has a single writer per dispatch, even on a ring smaller than the ingest scratch.
pub fn commit(ctx: *const encode.Context, s: *const buffers.Scratch, lane: *buffers.Lane, src: buffers.Ref, rows: usize) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = ctx.queue.commandBuffer();
    const e = cb.compute(.concurrent);
    var done: usize = 0;
    while (done < rows) {
        const n: u32 = @intCast(batch.chunk(rows, done, @import("../semiar_config.zig").window_size));
        const desc: batch.RingDesc = .{ .first = 0, .rows = n, .pos = lane.end + @as(u32, @intCast(done)) };
        encode.ingestChunk(ctx, e, s, &.{desc}, &.{lane}, encode.row(src, done, batch.tap_bytes), n);
        done += n;
    }
    e.end();
    cb.commit();
    try buffers.checked(cb, "absorb");
    lane.advance(lane.end + @as(u32, @intCast(rows)));
}

pub fn absorb(ctx: *const encode.Context, s: *const buffers.Scratch, lane: *buffers.Lane, item: lanes.drafter.Absorb, cal: *policy.Calibration) !void {
    const f = item.features;
    if (f.space != .device or f.dtype != .bf16 or f.row_bytes != batch.tap_bytes or f.ready != .none or f.buffer == 0)
        return error.DraftFeaturesUnsupported;
    const n = item.follow.len;
    if (item.start > lane.end or (!item.prompt and item.start != lane.end) or n > std.math.maxInt(u32) - item.start)
        return error.DraftContextGap;
    try batch.validateRows(n, f.rows, item.rows);
    const buf: mtl.Buffer = .{ .id = @ptrFromInt(f.buffer) };
    if (f.rows > (buf.length() -| f.offset) / batch.tap_bytes) return error.DraftFeaturesUnsupported;
    // A stepped mark may already have committed part or all of these prompt rows.
    var first: usize = @intCast(lane.end - item.start);
    if (first >= n) return;
    const src: buffers.Ref = .{ .buf = buf, .off = @intCast(f.offset) };
    if (item.rows) |indices| {
        while (first < n) {
            var end = first + 1;
            while (end < n and indices[end] == indices[first] + (end - first)) end += 1;
            try commit(ctx, s, lane, encode.row(src, indices[first], batch.tap_bytes), end - first);
            first = end;
        }
    } else try commit(ctx, s, lane, encode.row(src, first, batch.tap_bytes), n - first);
    if (!item.prompt) observe(lane, item.stream, item.follow, cal);
    lane.discard();
}

/// Observe the matching prefix and the first rejection, even if a copy supplied more tokens.
pub fn observe(lane: *const buffers.Lane, stream: *const Stream, follow: []const u32, calibration: *policy.Calibration) void {
    if (stream.grammar != null or lane.drafted == 0 or follow.len == 0) return;
    const sampled = stream.sampling != null;
    for (0..@min(follow.len, lane.drafted)) |i| {
        const hit = follow[i] == lane.tokens[i];
        calibration.observe(sampled, lane.own_logp[i], hit);
        if (!hit) break;
    }
}

test "Semi-AR ingest: a kept row's draft lands, the first refused one misses, and a grammar's replacement is not counted" {
    const t = std.testing;
    var stream = try Stream.init(t.allocator, .{ .id = "ingest", .prompt = &.{ 1, 2 }, .max_new = 16 });
    defer stream.deinit(t.allocator);
    var lane: buffers.Lane = .{ .buffers = @splat(.{ .id = undefined }) };
    lane.drafted = 3;
    lane.tokens[0..3].* = .{ 10, 11, 12 };
    lane.own_logp[0..3].* = .{ -0.1, -0.5, -2.0 };
    var calibration: policy.Calibration = .{};
    observe(&lane, &stream, &.{ 10, 11, 99 }, &calibration);
    try t.expectEqual([2]f64{ 1, 1 }, calibration.counts[0][policy.Calibration.bin(-0.1)]);
    try t.expectEqual([2]f64{ 1, 1 }, calibration.counts[0][policy.Calibration.bin(-0.5)]);
    try t.expectEqual([2]f64{ 1, 0 }, calibration.counts[0][policy.Calibration.bin(-2.0)]);
    var constraint: lanes.grammar.Constraint = undefined;
    stream.grammar = &constraint;
    observe(&lane, &stream, &.{ 10, 11, 99 }, &calibration);
    try t.expectEqual([2]f64{ 1, 1 }, calibration.counts[0][policy.Calibration.bin(-0.1)]);
    stream.grammar = null;
    observe(&lane, &stream, &.{10}, &calibration);
    try t.expectEqual([2]f64{ 2, 2 }, calibration.counts[0][policy.Calibration.bin(-0.1)]);
    observe(&lane, &stream, &.{}, &calibration);
    observe(&lane, &stream, &.{ 99, 11, 12 }, &calibration);
    try t.expectEqual([2]f64{ 1, 1 }, calibration.counts[0][policy.Calibration.bin(-0.5)]);
    try t.expectEqual([2]f64{ 3, 2 }, calibration.counts[0][policy.Calibration.bin(-0.1)]);
}
