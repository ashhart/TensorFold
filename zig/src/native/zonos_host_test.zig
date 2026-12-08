//! Host sizing tests for ZONOS3's load plan, parallel lanes and guided twin streams.
const std = @import("std");
const cfg = @import("zonos3").config;
const z3 = @import("zonos3");
const host = @import("zonos_host.zig");
const plan = host.plan;
const need = host.need;
const laneBytes = host.laneBytes;
const twinBytes = host.twinBytes;
const chunkFrames = host.chunkFrames;
const Layout = host.Layout;

test "plan: every frame budget a load admits is one the codec opens with, its pass no longer than the budget" {
    const t = std.testing;
    for ([_]u32{ 12, 16, 31, 32 }) |n| {
        const p = try plan(.{ .max_frames = n });
        try t.expectEqual(n, p.frames);
        try p.codec.validate();
        try t.expectEqual(@as(usize, n), p.codec.max_frames);
        try t.expectEqual(@as(usize, @min(n, 32)), p.codec.pass_frames);
        try t.expectEqual(need(4096, n), p.need);
    }
    try t.expectError(error.BadZonosFrames, plan(.{ .max_frames = 11 }));
    const d = try plan(.{});
    try t.expectEqual(@as(usize, 32), d.codec.pass_frames);
    try t.expectEqual(@as(u64, 3_833_389_568), d.need);
}

test "chunkFrames: a streamed reply's chunks double to a second" {
    const t = std.testing;
    var spoken: usize = 0;
    for ([_]usize{ 1, 2, 4, 8, 15, 15 }) |want| {
        try t.expectEqual(want, chunkFrames(spoken));
        spoken += want;
    }
}

test "Layout: the condition rows sit before the text and the silence rows after it" {
    const t = std.testing;
    var p = try z3.prompt.build(t.allocator, &.{ 9, 8 }, .embedding, @splat(1), 3);
    defer p.deinit(t.allocator);
    const l = try Layout.of(p.rows);
    try t.expectEqual(p.condition_row, l.condition_row);
    try t.expectEqual(@as(usize, 3), l.prefill);
    try t.expectError(error.BadPromptLayout, Layout.of(p.rows[0..3]));
}

test "laneBytes: each request at once past the first adds a backbone lane and a decoder lane, no weights" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 1_236_862_976), laneBytes(4096, 2000));
    try t.expectEqual(@as(u64, 10_913_792), laneBytes(4096, 2000) - z3.Codec.laneBytes(.{ .max_frames = 2000 }));
    try t.expect(laneBytes(4096, 1000) < laneBytes(4096, 2000));
}

test "twinBytes: a guided request's second stream is the caches and recurrent state again, no weights" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 10_913_792), twinBytes(.{ .max_ctx = 4096 }));
    try t.expectEqual(@as(u64, 2 * 2 * 4096 * cfg.kv_width * 4), twinBytes(.{ .max_ctx = 8192 }) - twinBytes(.{ .max_ctx = 4096 }));
}
