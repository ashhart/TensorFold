//! Host-only recording checks for reusable relative-bias dispatch geometry and eligibility.
const std = @import("std");
const rb = @import("relbias_plan.zig");
const ap = @import("attention_plan.zig");
const t = std.testing;

const Recorder = struct {
    launches: [2]struct { kind: rb.Kind, grid: [3]u32, scratch: usize } = undefined,
    count: usize = 0,

    fn plan(r: *Recorder, min: u32, context: usize, heads: u32, kv_heads: u32, window: u32, segments: usize, tree: bool, kind: rb.Kind) void {
        if (!rb.enabled(min, context, heads, kv_heads, window, segments, tree, kind)) return;
        r.launches[r.count] = .{ .kind = kind, .grid = rb.grid(1) catch unreachable, .scratch = rb.scratchBytes(1) };
        r.count += 1;
    }
};

test "relative-bias projection records scalar and GQA only at the selected global context" {
    var rec: Recorder = .{};
    rec.plan(rb.default_min_context, 245760, rb.heads, rb.kv_heads, 0, 1, false, .scalar);
    rec.plan(rb.default_min_context, 245761, rb.heads, rb.kv_heads, 0, 1, false, .scalar);
    rec.plan(rb.default_min_context, 245761, rb.heads, rb.kv_heads, 0, 1, false, .gqa);
    try t.expectEqual(@as(usize, 2), rec.count);
    for (rec.launches[0..2]) |launch| {
        try t.expectEqual([3]u32{ 8, 32, 1 }, launch.grid);
        try t.expectEqual(@as(usize, 49152), launch.scratch);
    }
    rec.plan(rb.default_min_context, 32768, rb.heads, rb.kv_heads, 1024, 1, false, .scalar);
    rec.plan(rb.default_min_context, 32768, rb.heads, rb.kv_heads, 0, 2, false, .gqa);
    rec.plan(rb.default_min_context, 32768, rb.heads, rb.kv_heads, 0, 1, true, .scalar);
    rec.plan(rb.default_min_context, 32768, rb.heads, rb.kv_heads, 0, 1, false, .other);
    rec.plan(0, 1048576, rb.heads, rb.kv_heads, 0, 1, false, .scalar);
    try t.expectEqual(@as(usize, 2), rec.count);
}

test "relative-bias scratch covers every head and the exact 1024-key extent" {
    try t.expectEqual(@as(usize, 24 * 1024 * 2), rb.scratchBytes(1));
    try t.expectEqual(@as(usize, 32 * 24 * 1024 * 2), rb.scratchBytes(32));
    try t.expectEqual(@as(usize, 0), rb.offset(0, 0, 0));
    try t.expectEqual(@as(usize, 1023), rb.offset(0, 0, 1023));
    try t.expectEqual(@as(usize, 1024), rb.offset(0, 1, 0));
    try t.expectEqual(@as(usize, 23 * 1024 + 17), rb.offset(0, 23, 17));
    try t.expectEqual(@as(usize, 24 * 1024 + 23 * 1024 + 1023), rb.offset(1, 23, 1023));
    try t.expectEqual([3]u32{ 64, 32, 1 }, rb.grid(8));
    try t.expectError(error.Inkling2RelBiasHeads, rb.grid(0));
}

test "non-Mini head geometry keeps uncached prompt and merge planning" {
    var rec: Recorder = .{};
    rec.plan(rb.default_min_context, 245761, 48, 8, 0, 1, false, .scalar);
    try t.expectEqual(@as(usize, 0), rec.count);
    const layer = ap.Layer.global(245761);
    const rows = ap.Rows{ .rows = 1, .heads = 48, .kv_heads = 8, .last_pos = 245760, .streams = 1 };
    const launch = try ap.attendMetal(rows, layer, ap.slotsFor(layer, 245761), 0);
    try t.expectEqual(ap.Path.prompt, launch.path);
    try t.expectEqual([3]u32{ 1, 8, 16 }, launch.grid);
    try t.expectEqual([3]u32{ 48, 1, 1 }, launch.merge_grid);
    try t.expectEqual(@as(u32, 16), launch.partials_rh);
    try t.expectEqual(@as(u32, 1), launch.subs);
}
