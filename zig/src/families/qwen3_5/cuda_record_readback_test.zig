//! Host unit tests for Qwen3.5 CUDA >8-layer tap sets, ring readback, tree paths and drafter coexistence.
const std = @import("std");
const lanes = @import("lanes");
const E = @import("cuda_engine.zig");
const geometry = @import("cuda_geometry.zig");
const native = @import("cuda_native.zig");
const rb = @import("cuda_record_readback.zig");
const t = std.testing;

const MemoryReader = struct {
    base: u64,
    bytes: []const u8,
    calls: usize = 0,

    pub fn read(self: *@This(), ptr: u64, out: []u8) !void {
        if (ptr < self.base) return error.OutOfBounds;
        const off: usize = @intCast(ptr - self.base);
        if (off + out.len > self.bytes.len) return error.OutOfBounds;
        @memcpy(out, self.bytes[off..][0..out.len]);
        self.calls += 1;
    }
};

fn makeGeometry(layer_count: usize, hidden: usize) geometry.Geometry {
    return .{
        .hidden = hidden,
        .intermediate = hidden * 2,
        .layers = layer_count,
        .vocab = 256,
        .k_heads = 1,
        .v_heads = 1,
        .q_heads = 2,
        .kv_heads = 1,
        .eps = 1e-6,
        .tied = false,
        .context = 512,
        .linear = @splat(false),
    };
}

fn tokenWord(pos: usize, layer: u32, channel: usize) u16 {
    return @intCast(((pos & 0x1F) << 11) | ((layer & 0x3F) << 5) | (channel & 0x1F));
}

test "qwen3_5 setTaps: accepts more than 8 layers (23 and 128) and refuses invalid, duplicate or stage taps" {
    var e: E.Engine = undefined;
    e.g = makeGeometry(128, 16);
    e.g.whole = 0;
    e.n_taps = 0;

    var lens23: [23]u32 = undefined;
    for (&lens23, 0..) |*v, i| v.* = @intCast(i);
    try e.setTaps(&lens23);
    try t.expectEqual(@as(usize, 23), e.n_taps);
    try t.expectEqualSlices(u32, &lens23, e.taps[0..e.n_taps]);

    var all128: [geometry.max_layers]u32 = undefined;
    for (&all128, 0..) |*v, i| v.* = @intCast(i);
    try e.setTaps(&all128);
    try t.expectEqual(@as(usize, 128), e.n_taps);

    var too_many: [geometry.max_layers + 1]u32 = undefined;
    for (&too_many, 0..) |*v, i| v.* = @intCast(i % 128);
    try t.expectError(error.TooManyTaps, e.setTaps(&too_many));

    e.g.layers = 24;
    try t.expectError(error.BadTap, e.setTaps(&.{ 0, 24 }));
    try t.expectError(error.DuplicateTap, e.setTaps(&.{ 3, 7, 3 }));

    e.g.whole = 24;
    try t.expectError(error.StageTaps, e.setTaps(&.{0}));
}

test "qwen3_5 planTaps: preserves drafter leading slots and maps >8 overlapping lens layers" {
    const draft = [_]u32{ 1, 9, 17, 25, 33 };
    var lens: [23]u32 = undefined;
    for (&lens, 0..) |*v, i| v.* = @intCast(i);
    const plan = try rb.planTaps(&draft, &lens, 36);
    // 5 drafter layers (1, 9, 17, 25, 33) + 20 extra lens layers not in draft = 25 unique layers
    try t.expectEqual(@as(usize, 25), plan.union_n);
    try t.expectEqualSlices(u32, &draft, plan.unionSlice()[0..5]);
    try t.expectEqual(@as(usize, 23), plan.record_n);
    for (lens, plan.slotSlice()) |layer, slot| {
        try t.expectEqual(layer, plan.unionSlice()[slot]);
    }
    try t.expect(!rb.slotsAreIdentity(plan.slotSlice(), plan.union_n));

    const solo = try rb.planTaps(&.{}, &lens, 24);
    try t.expectEqual(@as(usize, 23), solo.union_n);
    try t.expect(rb.slotsAreIdentity(solo.slotSlice(), solo.union_n));

    try t.expectError(error.BadTap, rb.planTaps(&.{}, &.{ 0, 24 }, 24));
    try t.expectError(error.DuplicateTap, rb.planTaps(&.{}, &.{ 4, 5, 4 }, 24));
    try t.expectError(error.DuplicateTap, rb.planTaps(&.{ 2, 2 }, &.{0}, 24));
}

test "qwen3_5 readRingHost: reads 23 layers across ring wraparound, chunked staging and reordered slots" {
    const gpa = t.allocator;
    const tap_rows: usize = 6;
    const hidden: usize = 8;
    const draft = [_]u32{ 1, 9, 17 };
    var lens: [23]u32 = undefined;
    for (&lens, 0..) |*v, i| v.* = @intCast(i);
    const plan = try rb.planTaps(&draft, &lens, 24);
    try t.expectEqual(@as(usize, 23), plan.union_n);

    const elem_bytes = hidden * 2;
    const src_row = plan.union_n * elem_bytes;
    const dst_row = plan.record_n * elem_bytes;
    const ring_buf = try gpa.alloc(u8, tap_rows * src_row);
    defer gpa.free(ring_buf);
    @memset(ring_buf, 0);

    // Populate logical positions 4..10 (wrapping slots 4, 5, 0, 1, 2, 3)
    const start: u64 = 4;
    const count: usize = 6;
    for (0..count) |r| {
        const pos = start + r;
        const slot: usize = @intCast(pos % tap_rows);
        const row_words = std.mem.bytesAsSlice(u16, ring_buf[slot * src_row ..][0..src_row]);
        for (plan.unionSlice(), 0..) |layer, ti| {
            for (0..hidden) |c| row_words[ti * hidden + c] = tokenWord(@intCast(pos), layer, c);
        }
    }

    const base_addr: u64 = 0x10000;
    var reader: MemoryReader = .{ .base = base_addr, .bytes = ring_buf };
    // Stage fits only 2 source rows at a time, forcing multiple chunked reads plus ring wraparound
    const stage = try gpa.alloc(u8, src_row * 2);
    defer gpa.free(stage);
    const dst = try gpa.alloc(u8, count * dst_row);
    defer gpa.free(dst);

    try rb.readRingHost(&reader, base_addr, tap_rows, plan.union_n, plan.slotSlice(), hidden, start, count, null, stage, dst);
    try t.expect(reader.calls >= 3);

    for (0..count) |r| {
        const pos = start + r;
        const out_words = std.mem.bytesAsSlice(u16, dst[r * dst_row ..][0..dst_row]);
        for (lens, 0..) |layer, j| {
            for (0..hidden) |c| {
                try t.expectEqual(tokenWord(@intCast(pos), layer, c), out_words[j * hidden + c]);
            }
        }
    }
}

test "qwen3_5 readRingHost: gathers non-prefix tree paths across ring wraparound and refuses bad sizes" {
    const gpa = t.allocator;
    const tap_rows: usize = 8;
    const hidden: usize = 4;
    var lens: [12]u32 = undefined;
    for (&lens, 0..) |*v, i| v.* = @intCast(i * 2);
    const plan = try rb.planTaps(&.{}, &lens, 24);

    const elem_bytes = hidden * 2;
    const row_bytes = plan.union_n * elem_bytes;
    const ring_buf = try gpa.alloc(u8, tap_rows * row_bytes);
    defer gpa.free(ring_buf);
    @memset(ring_buf, 0);

    const start: u64 = 6; // window rows 0..5 map to ring slots 6, 7, 0, 1, 2, 3
    for (0..6) |wrow| {
        const pos = start + wrow;
        const slot: usize = @intCast(pos % tap_rows);
        const words = std.mem.bytesAsSlice(u16, ring_buf[slot * row_bytes ..][0..row_bytes]);
        for (lens, 0..) |layer, ti| {
            for (0..hidden) |c| words[ti * hidden + c] = tokenWord(@intCast(pos), layer, c);
        }
    }

    const path = [_]u32{ 0, 2, 3, 5 }; // rejected rows 1 and 4 must not appear
    const base_addr: u64 = 0x20000;
    var reader: MemoryReader = .{ .base = base_addr, .bytes = ring_buf };
    const stage = try gpa.alloc(u8, row_bytes * 4);
    defer gpa.free(stage);
    const dst = try gpa.alloc(u8, path.len * row_bytes);
    defer gpa.free(dst);

    try rb.readRingHost(&reader, base_addr, tap_rows, plan.union_n, plan.slotSlice(), hidden, start, path.len, &path, stage, dst);
    for (path, 0..) |wrow, idx| {
        const pos = start + wrow;
        const words = std.mem.bytesAsSlice(u16, dst[idx * row_bytes ..][0..row_bytes]);
        for (lens, 0..) |layer, ti| {
            for (0..hidden) |c| try t.expectEqual(tokenWord(@intCast(pos), layer, c), words[ti * hidden + c]);
        }
    }

    try t.expectError(error.TapStageTooSmall, rb.readRingHost(&reader, base_addr, tap_rows, plan.union_n, plan.slotSlice(), hidden, start, 1, null, stage[0 .. row_bytes - 1], dst));
    try t.expectError(error.TapBufferTooSmall, rb.readRingHost(&reader, base_addr, tap_rows, plan.union_n, plan.slotSlice(), hidden, start, path.len, &path, stage, dst[0 .. dst.len - 1]));
    try t.expectError(error.RowsNotHeld, rb.readRingHost(&reader, base_addr, tap_rows, plan.union_n, plan.slotSlice(), hidden, start, 2, &path, stage, dst));
}

test "qwen3_5 Lanes prepareFeatures, prompt host view, extraStreamBytes and error refusals" {
    const gpa = t.allocator;
    var e: E.Engine = undefined;
    e.gpa = gpa;
    e.g = makeGeometry(24, 16);
    e.g.whole = 0;
    e.scratch_rows = 4096;
    e.n_taps = 0;
    e.graphs = .empty;
    defer e.graphs.deinit(gpa);

    var l: native.Lanes = .{ .gpa = gpa, .io = t.io, .e = &e, .capacity = 512, .target = undefined };
    defer {
        l.record.deinit(gpa);
        l.caches.deinit(gpa);
        l.pool.deinit(gpa);
        l.fills.deinit(gpa);
    }

    var lens12: [12]u32 = undefined;
    for (&lens12, 0..) |*v, i| v.* = @intCast(i * 2);
    try rb.prepareFeatures(&l, &lens12);
    try t.expectEqual(@as(usize, 12), e.n_taps);
    try t.expectEqualSlices(u32, &lens12, l.record.tapsSlice());
    try t.expectEqual(e.tapBytes(), rb.extraStreamBytes(&l));
    // Re-preparing identical taps is idempotent even after streams exist
    var dummy_stream = try lanes.Stream.init(gpa, .{ .id = "s", .prompt = &.{ 1, 2, 3 }, .max_new = 4 });
    defer dummy_stream.deinit(gpa);
    var dummy_cache: E.Cache = undefined;
    dummy_cache.tap = null;
    dummy_cache.written = 3;
    try l.caches.put(gpa, &dummy_stream, &dummy_cache);
    try rb.prepareFeatures(&l, &lens12);
    try t.expectError(error.TapsAfterStreams, rb.prepareFeatures(&l, &.{0}));
    try t.expectError(error.TapsMismatch, rb.hostFeatures(&l, &dummy_stream, &.{0}, 0, 1));

    // Seed captured host prompt rows and verify hostFeatures returns them with .space == .host
    const row_bytes = 12 * 16 * 2;
    try l.record.beginPrompt(gpa, &dummy_stream, 2);
    const entry = l.record.prompts.getPtr(&dummy_stream).?;
    try entry.bytes.resize(gpa, 3 * row_bytes);
    for (entry.bytes.items, 0..) |*b, idx| b.* = @truncate(idx);
    entry.rows = 3;

    const f = try rb.hostFeatures(&l, &dummy_stream, &lens12, 3, 2);
    try t.expectEqual(lanes.backend.Features.Space.host, f.space);
    try t.expectEqual(lanes.backend.Features.Dtype.bf16, f.dtype);
    try t.expectEqual(@as(u32, 2), f.rows);
    try t.expectEqual(@as(u32, row_bytes), f.row_bytes);
    try t.expectEqual(@as(u64, row_bytes), f.offset);
    const view: [*]const u8 = @ptrFromInt(f.buffer + f.offset);
    try t.expectEqualSlices(u8, entry.bytes.items[row_bytes .. 3 * row_bytes], view[0 .. 2 * row_bytes]);

    // Zero-row request succeeds with valid host view; out-of-range without tap ring fails closed
    const empty = try rb.hostFeatures(&l, &dummy_stream, &lens12, 3, 0);
    try t.expectEqual(@as(u32, 0), empty.rows);
    try t.expectEqual(lanes.backend.Features.Space.host, empty.space);
    l.record.beforeVerify(gpa, &dummy_stream);
    try t.expectError(error.NoTaps, rb.hostFeatures(&l, &dummy_stream, &lens12, 0, 1));
}
