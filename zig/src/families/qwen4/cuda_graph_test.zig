//! Host unit tests for Qwen4 CUDA forward graph keys, staging layout, replay, and capture-failure fallback.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const cg = @import("cuda_graph.zig");

const MockBuffer = struct {
    ptr: u64,
    len: usize,
};

const MockBackend = struct {
    pub const Buffer = MockBuffer;
    held: usize = 0,
    next_ptr: u64 = 0x10000,
    pub fn allocate(b: *MockBackend, n: usize) !MockBuffer {
        const ptr = b.next_ptr;
        b.next_ptr += ((n + 255) & ~@as(usize, 255));
        b.held += n;
        return .{ .ptr = ptr, .len = n };
    }
    pub fn release(b: *MockBackend, buf: MockBuffer) void {
        b.held -= buf.len;
    }
};

const MockCache = struct {
    map: std.AutoHashMapUnmanaged(cg.Key, cg.Key) = .empty,
    seen: std.AutoHashMapUnmanaged(cg.Key, void) = .empty,
    captures: u64 = 0,
    updates: u64 = 0,
    replays: u64 = 0,
    off: bool = false,
    fail_capture: bool = false,

    pub fn clear(c: *MockCache, a: std.mem.Allocator) void {
        c.map.clearAndFree(a);
        c.seen.clearAndFree(a);
    }

    pub fn run(c: *MockCache, a: std.mem.Allocator, _: u8, key: cg.Key, pass: anytype) !void {
        if (c.off) return pass.run();
        const slot = key.slot();
        if (c.map.getPtr(slot)) |held_key| {
            if (std.meta.eql(held_key.*, key)) {
                c.replays += 1;
                return;
            }
            try pass.run();
            if (c.fail_capture) {
                c.off = true;
                return pass.run();
            }
            held_key.* = key;
            c.updates += 1;
            return;
        }
        if (!c.seen.contains(slot)) {
            try c.seen.put(a, slot, {});
            return pass.run();
        }
        try pass.run();
        if (c.fail_capture) {
            c.off = true;
            return pass.run();
        }
        try c.map.put(a, slot, key);
        c.captures += 1;
    }
};

test "Qwen4 CUDA graph key separates stream count, slot, rows, taps, and buffer pointers" {
    const seg_a = cg.SegmentKey{ .slot_index = 0, .rows = 1, .capacity = 4096, .state_bytes = 64000, .state_ptr = 0x1000, .last_ptr = 0x2000, .taps_ptr = 0 };
    const seg_b = cg.SegmentKey{ .slot_index = 1, .rows = 1, .capacity = 4096, .state_bytes = 64000, .state_ptr = 0x3000, .last_ptr = 0x4000, .taps_ptr = 0 };
    const k0 = cg.Key.build(0x5000, 0x6000, 0, 0, 1, &.{seg_a});
    const k0_same = cg.Key.build(0x5000, 0x6000, 0, 0, 1, &.{seg_a});
    try t.expectEqual(k0, k0_same);
    try t.expectEqual(@as(u64, 0), k0.moving);

    // Changing slot, row count, tap count, pointer, or stream count must select a distinct key.
    try t.expect(!std.meta.eql(k0, cg.Key.build(0x5000, 0x6000, 0, 0, 1, &.{seg_b})));
    var seg_rows = seg_a;
    seg_rows.rows = 16;
    try t.expect(!std.meta.eql(k0, cg.Key.build(0x5000, 0x6000, 0, 0, 16, &.{seg_rows})));
    try t.expect(!std.meta.eql(k0, cg.Key.build(0x5000, 0x6000, 0x7000, 5, 1, &.{seg_a})));
    try t.expect(!std.meta.eql(k0, cg.Key.build(0x5000, 0x6000, 0, 0, 2, &.{ seg_a, seg_b })));
    try t.expect(!std.meta.eql(k0, cg.Key.build(0x5100, 0x6000, 0, 0, 1, &.{seg_a})));
}

test "Qwen4 CUDA graph staging layout aligns positions and per-layer PLE offsets" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    const layout = try cg.StagingLayout.of(&c, 4, 16);
    try t.expectEqual(@as(usize, 16), layout.pos_bytes);
    try t.expect(layout.total_bytes >= layout.pos_bytes);
    if (c.ple_count > 0) {
        try t.expect(layout.ple_layer_bytes > 0);
        try t.expectEqual(@as(usize, 0), layout.ple_layer_bytes % 16);
        var seen: usize = 0;
        for (0..c.layers) |i| {
            if (!c.ple[i]) continue;
            try t.expectEqual(layout.pos_bytes + seen * layout.ple_layer_bytes, layout.ple_offsets[i]);
            seen += 1;
        }
        try t.expectEqual(c.ple_count, seen);
    }
}

test "Qwen4 CUDA graph runner warms once, captures second, replays third, and falls back on capture failure" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    var b: MockBackend = .{};
    const Runner = cg.Runner(MockBackend, MockCache);
    var runner = try Runner.init(&b, &c, 2, 16);
    defer {
        runner.deinit(t.allocator, &b);
        t.expectEqual(@as(usize, 0), b.held) catch unreachable;
    }

    const Pass = struct {
        ran: bool = false,
        runs: usize = 0,
        logits_offset: usize = 0,
        offset_value: usize,
        pub fn run(self: *@This()) !void {
            self.ran = true;
            self.runs += 1;
            self.logits_offset = self.offset_value;
        }
    };

    const seg = cg.SegmentKey{ .slot_index = 0, .rows = 1, .capacity = 64, .state_bytes = 1024, .state_ptr = 0x100, .last_ptr = 0x200, .taps_ptr = 0 };
    const key = cg.Key.build(0x300, runner.inputs.ptr, 0, 0, 1, &.{seg});
    var pass: Pass = .{ .offset_value = 4096 };

    // 1st sighting runs eagerly without capture.
    const r1 = try runner.run(t.allocator, 0, key, &pass);
    try t.expect(!r1.replayed);
    try t.expectEqual(@as(usize, 4096), r1.logits_offset);
    try t.expectEqual(@as(usize, 1), pass.runs);
    try t.expectEqual(@as(u64, 0), runner.cache.captures);

    // 2nd sighting captures and records logits_offset.
    const r2 = try runner.run(t.allocator, 0, key, &pass);
    try t.expect(!r2.replayed);
    try t.expectEqual(@as(usize, 4096), r2.logits_offset);
    try t.expectEqual(@as(usize, 2), pass.runs);
    try t.expectEqual(@as(u64, 1), runner.cache.captures);

    // 3rd sighting replays without re-running pass and returns cached logits_offset.
    const r3 = try runner.run(t.allocator, 0, key, &pass);
    try t.expect(r3.replayed);
    try t.expectEqual(@as(usize, 4096), r3.logits_offset);
    try t.expectEqual(@as(usize, 2), pass.runs);
    try t.expectEqual(@as(u64, 1), runner.cache.replays);

    // Capture failure falls back cleanly to eager retry on a new key.
    var seg2 = seg;
    seg2.rows = 4;
    const key2 = cg.Key.build(0x300, runner.inputs.ptr, 0, 0, 4, &.{seg2});
    runner.cache.fail_capture = true;
    var pass2: Pass = .{ .offset_value = 8192 };
    _ = try runner.run(t.allocator, 0, key2, &pass2);
    const r_fail = try runner.run(t.allocator, 0, key2, &pass2);
    try t.expect(!r_fail.replayed);
    try t.expectEqual(@as(usize, 8192), r_fail.logits_offset);
    try t.expect(runner.cache.off);
    try t.expectEqual(@as(usize, 3), pass2.runs);
}

test "Qwen4 CUDA graph key separates attention chunks, sparse mode, and moving score_stride" {
    const base = cg.SegmentKey{
        .slot_index = 0,
        .rows = 16,
        .capacity = 8192,
        .state_bytes = 64000,
        .state_ptr = 0x1000,
        .last_ptr = 0x2000,
        .taps_ptr = 0,
        .attn_chunks = 1,
        .attn_sparse = false,
        .attn_score_stride = 0,
    };
    const k_short = cg.Key.build(0x5000, 0x6000, 0, 0, 16, &.{base});
    try t.expectEqual(@as(u64, 0), k_short.moving);

    // Non-sparse calls never read score_stride, so moving stays 0 and the key is unchanged.
    var dense_other_stride = base;
    dense_other_stride.attn_score_stride = 120;
    try t.expectEqual(k_short, cg.Key.build(0x5000, 0x6000, 0, 0, 16, &.{dense_other_stride}));

    // Crossing a 512-token chunk boundary changes the graph slot (shape_hash).
    var seg_chunks2 = base;
    seg_chunks2.attn_chunks = 2;
    const k_chunks2 = cg.Key.build(0x5000, 0x6000, 0, 0, 16, &.{seg_chunks2});
    try t.expect(!std.meta.eql(k_short.slot(), k_chunks2.slot()));

    // Entering sparse attention adds QSA kernels and changes the graph slot.
    var seg_sparse_a = base;
    seg_sparse_a.attn_chunks = 5;
    seg_sparse_a.attn_sparse = true;
    seg_sparse_a.attn_score_stride = 513;
    const k_sparse_a = cg.Key.build(0x5000, 0x6000, 0, 0, 16, &.{seg_sparse_a});
    try t.expect(!std.meta.eql(k_short.slot(), k_sparse_a.slot()));
    try t.expect(k_sparse_a.moving != 0);

    // Changing only score_stride inside sparse mode preserves the slot but changes moving for in-place update.
    var seg_sparse_b = seg_sparse_a;
    seg_sparse_b.attn_score_stride = 733;
    const k_sparse_b = cg.Key.build(0x5000, 0x6000, 0, 0, 16, &.{seg_sparse_b});
    try t.expectEqual(k_sparse_a.slot(), k_sparse_b.slot());
    try t.expect(k_sparse_a.moving != k_sparse_b.moving);
    try t.expect(!std.meta.eql(k_sparse_a, k_sparse_b));

    // In a multi-stream batch, swapping score_stride between segments changes moving.
    var seg_s1_a = seg_sparse_a;
    seg_s1_a.slot_index = 1;
    var seg_s1_b = seg_sparse_b;
    seg_s1_b.slot_index = 1;
    const k_pair_ab = cg.Key.build(0x5000, 0x6000, 0, 0, 32, &.{ seg_sparse_a, seg_s1_b });
    const k_pair_ba = cg.Key.build(0x5000, 0x6000, 0, 0, 32, &.{ seg_sparse_b, seg_s1_a });
    try t.expectEqual(k_pair_ab.slot(), k_pair_ba.slot());
    try t.expect(k_pair_ab.moving != k_pair_ba.moving);
}

test "Qwen4 CUDA graph AttentionShape tracks chunk and sparse transitions and Runner refreshes moving keys" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.index_ratio = 4;
    c.index_budget = 2048; // top = 512, limit = 512 * 4 + 3 = 2051

    const short_shape = try cg.AttentionShape.of(&c, 64, 16, 8192);
    try t.expectEqual(@as(u32, 1), short_shape.chunks);
    try t.expect(!short_shape.sparse);
    try t.expectEqual(@as(u32, 0), short_shape.score_stride);

    const mid_shape = try cg.AttentionShape.of(&c, 512, 1, 8192);
    try t.expectEqual(@as(u32, 2), mid_shape.chunks);
    try t.expect(!mid_shape.sparse);
    try t.expectEqual(@as(u32, 0), mid_shape.score_stride);

    const long_shape_a = try cg.AttentionShape.of(&c, 2052, 1, 8192);
    try t.expectEqual(@as(u32, 5), long_shape_a.chunks);
    try t.expect(long_shape_a.sparse);
    try t.expectEqual(@as(u32, 513), long_shape_a.score_stride);

    const long_shape_b = try cg.AttentionShape.of(&c, 2919, 16, 8192);
    try t.expectEqual(@as(u32, 5), long_shape_b.chunks);
    try t.expect(long_shape_b.sparse);
    try t.expectEqual(@as(u32, 733), long_shape_b.score_stride);

    // A pure linear-attention config returns an empty attention shape without requiring QSA geometry.
    for (0..c.layers) |i| c.kinds[i] = .linear_attention;
    const no_qsa = try cg.AttentionShape.of(&c, 2919, 16, 8192);
    try t.expectEqual(cg.AttentionShape{}, no_qsa);

    // Runner must update logits_offsets on in-place moving refresh and replay cleanly afterward.
    var b: MockBackend = .{};
    const Runner = cg.Runner(MockBackend, MockCache);
    var runner = try Runner.init(&b, &c, 2, 16);
    defer runner.deinit(t.allocator, &b);

    const Pass = struct {
        ran: bool = false,
        runs: usize = 0,
        logits_offset: usize = 0,
        offset_value: usize,
        pub fn run(self: *@This()) !void {
            self.ran = true;
            self.runs += 1;
            self.logits_offset = self.offset_value;
        }
    };

    const seg_a = cg.SegmentKey{
        .slot_index = 0,
        .rows = 16,
        .capacity = 8192,
        .state_bytes = 1024,
        .state_ptr = 0x100,
        .last_ptr = 0x200,
        .taps_ptr = 0,
        .attn_chunks = long_shape_a.chunks,
        .attn_sparse = long_shape_a.sparse,
        .attn_score_stride = long_shape_a.score_stride,
    };
    var seg_b = seg_a;
    seg_b.attn_score_stride = long_shape_b.score_stride;
    const key_a = cg.Key.build(0x300, runner.inputs.ptr, 0, 0, 16, &.{seg_a});
    const key_b = cg.Key.build(0x300, runner.inputs.ptr, 0, 0, 16, &.{seg_b});

    var pass: Pass = .{ .offset_value = 4096 };
    _ = try runner.run(t.allocator, 0, key_a, &pass); // warm
    _ = try runner.run(t.allocator, 0, key_a, &pass); // capture
    try t.expectEqual(@as(u64, 1), runner.cache.captures);

    // Moving update on the same slot must refresh logits_offsets without adding another map entry.
    pass.offset_value = 6144;
    const r_upd = try runner.run(t.allocator, 0, key_b, &pass);
    try t.expect(!r_upd.replayed);
    try t.expectEqual(@as(usize, 6144), r_upd.logits_offset);
    try t.expectEqual(@as(u64, 1), runner.cache.updates);
    try t.expectEqual(@as(usize, 1), runner.logits_offsets.count());

    // Replaying the refreshed key must return the updated logits offset.
    const r_rep = try runner.run(t.allocator, 0, key_b, &pass);
    try t.expect(r_rep.replayed);
    try t.expectEqual(@as(usize, 6144), r_rep.logits_offset);
    try t.expectEqual(@as(u64, 1), runner.cache.replays);
}
