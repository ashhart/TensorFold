//! Host tests for Flash Next XPU Level Zero recorded command-list replay on stock BF16 KV.
const std = @import("std");
const ze = @import("ze");
const graph = @import("xpu_graph.zig");

const FakeDropper = struct {
    dropped: usize = 0,
    last: usize = 0,

    pub fn drop(self: *FakeDropper, lists: [graph.max_tp]ze.H) void {
        if (lists[0]) |p| {
            self.dropped += 1;
            self.last = @intFromPtr(p);
        }
    }
};

fn fakeLists(id: usize) [graph.max_tp]ze.H {
    var out: [graph.max_tp]ze.H = @splat(null);
    out[0] = @ptrFromInt(id * 64);
    return out;
}

test "flashnext xpu graph: KV buckets cover dense through 262144 and return null past cap" {
    try std.testing.expectEqual(@as(?u8, 0), graph.kvBucket(1));
    try std.testing.expectEqual(@as(?u8, 0), graph.kvBucket(2051));
    try std.testing.expectEqual(@as(?u8, 1), graph.kvBucket(2052));
    try std.testing.expectEqual(@as(?u8, 1), graph.kvBucket(8192));
    try std.testing.expectEqual(@as(?u8, 2), graph.kvBucket(8193));
    try std.testing.expectEqual(@as(?u8, 5), graph.kvBucket(262144));
    try std.testing.expectEqual(@as(?u8, null), graph.kvBucket(262145));
    try std.testing.expectEqual(@as(usize, 0), graph.bucketBlocks(0));
    try std.testing.expectEqual(@as(usize, 2048), graph.bucketBlocks(1));
    try std.testing.expectEqual(@as(u32, 2), graph.poolGroups(1));
    try std.testing.expectEqual(@as(u32, 2), graph.poolGroups(4));
    try std.testing.expectEqual(@as(u32, 3), graph.poolGroups(5));
    try std.testing.expectEqual(@as(u32, 5), graph.poolGroups(16));
    try std.testing.expectEqual(@as(u32, 32), graph.scoreColumns(1, 65536));
    try std.testing.expectEqual(@as(u32, 16), graph.scoreColumns(2, 1024));
}

test "flashnext xpu graph: Conditions restrict replay to single-card 1..16-row passes" {
    const ok: graph.Conditions = .{ .enabled = true, .format = .mlx_q4, .tp = 1, .rows = 1, .save_prompt_streams = false };
    try std.testing.expect(ok.usable());
    var c = ok;
    c.rows = 16;
    try std.testing.expect(c.usable());
    c.rows = 17;
    try std.testing.expect(!c.usable());
    c = ok;
    c.rows = 0;
    try std.testing.expect(!c.usable());
    c = ok;
    c.tp = 2;
    try std.testing.expect(!c.usable());
    c = ok;
    c.enabled = false;
    try std.testing.expect(!c.usable());
    c = ok;
    c.save_prompt_streams = true;
    try std.testing.expect(!c.usable());
}

test "flashnext xpu graph: LRU cache hits, evicts oldest, invalidates seq, and frees on deinit" {
    var cache: graph.GraphCache = .{};
    var d: FakeDropper = .{};
    for (1..graph.GraphCache.capacity + 1) |i| {
        const key: graph.Key = .{ .seq_ptr = if (i <= 4) 0x1000 else 0x2000, .rows = @intCast(i), .inplace = true, .logits_mode = 1, .bucket = 0 };
        try std.testing.expectEqual(@as(?graph.Entry, null), cache.put(key, fakeLists(i)));
    }
    try std.testing.expectEqual(graph.GraphCache.capacity, cache.len);
    const k1: graph.Key = .{ .seq_ptr = 0x1000, .rows = 1, .inplace = true, .logits_mode = 1, .bucket = 0 };
    try std.testing.expect(cache.get(k1) != null);
    const k_new: graph.Key = .{ .seq_ptr = 0x3000, .rows = 1, .inplace = false, .logits_mode = 2, .bucket = 1 };
    const evicted = cache.put(k_new, fakeLists(99)).?;
    try std.testing.expectEqual(@as(u8, 2), evicted.key.rows);
    d.drop(evicted.lists);
    try std.testing.expectEqual(@as(usize, 1), d.dropped);
    cache.invalidateSeq(0x1000, &d);
    try std.testing.expectEqual(@as(usize, 4), d.dropped);
    try std.testing.expectEqual(graph.GraphCache.capacity - 3, cache.len);
    try std.testing.expectEqual(@as(?[graph.max_tp]ze.H, null), cache.get(k1));
    cache.deinit(&d);
    try std.testing.expectEqual(@as(usize, 0), cache.len);
    try std.testing.expectEqual(graph.GraphCache.capacity + 1, d.dropped);
}

test "flashnext xpu graph: replay stays off unless XPU_L0_REPLAY=1 asks for it on one card" {
    const o: @import("xpu_engine.zig").Options = .{};
    try std.testing.expect(!o.l0_replay);
    for (1..graph.max_tp + 1) |tp| try std.testing.expect(!graph.armed(o.l0_replay, tp, .mlx_q4));
    try std.testing.expect(graph.armed(true, 1, .mlx_q4));
    try std.testing.expect(!graph.armed(true, 2, .mlx_q4));
    try std.testing.expect(!graph.armed(true, graph.max_tp, .mlx_q4));
    // A runner load did not arm keeps l0_graph false, so no pass meets the replay conditions.
    const unarmed = std.meta.fieldInfo(@import("xpu_forward.zig").Runner, .l0_graph).attrs.defaultValue(bool).?;
    try std.testing.expect(!unarmed);
    const c: graph.Conditions = .{ .enabled = unarmed, .format = .mlx_q4, .tp = 1, .rows = 1, .save_prompt_streams = false };
    try std.testing.expect(!c.usable());
}

test "flashnext xpu graph: stock replay refuses TFQ and FP8 at load and dispatch" {
    const Shape = @import("xpu_shape.zig");
    const FakeRunner = struct { l0_graph: bool = true, tp: usize = 1, shp: struct { model: Shape.Shape } };
    for ([_]Shape.Shape{ Shape.flash_next, Shape.qwen4_q4g32 }) |stock| {
        var runner: FakeRunner = .{ .shp = .{ .model = stock } };
        try std.testing.expect(graph.armed(true, 1, runner.shp.model.format));
        try std.testing.expect(graph.conditions(&runner, 1, false).usable());
        for ([_]Shape.Format{ .tfq, .fp8 }) |format| {
            runner.shp.model.format = format;
            try std.testing.expect(!graph.armed(true, 1, format));
            try std.testing.expect(!graph.conditions(&runner, 1, false).usable());
            try std.testing.expect(!graph.conditions(&runner, 16, false).usable());
        }
    }
}
