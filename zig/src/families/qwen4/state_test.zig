//! The real frame owner is exercised with a queued-copy recorder over owned memory, never a model fallback.
const std = @import("std");
const cfg = @import("config.zig");
const a = std.testing.allocator;
pub const Backend = struct {
    pub const Buffer = []align(16) u8;
    live: usize = 0,
    allocs: usize = 0,
    copies: usize = 0,
    zero_offset: usize = 0,
    zero_bytes: usize = 0,
    fail_copy: bool = false,
    fail_write: bool = false,
    fail_drain: bool = false,
    pub fn allocationBytes(n: usize) !u64 {
        return n;
    }
    pub fn allocate(b: *Backend, n: usize) !Buffer {
        const out = try a.alignedAlloc(u8, .@"16", n);
        b.live += 1;
        b.allocs += 1;
        @memset(out, 0xcc);
        return out;
    }
    pub fn release(b: *Backend, buffer: Buffer) void {
        a.free(buffer);
        b.live -= 1;
    }
    pub fn zero(b: *Backend, buffer: Buffer, offset: usize, n: usize) !void {
        b.zero_offset = offset;
        b.zero_bytes = n;
        @memset(buffer[offset..][0..n], 0);
    }
    pub fn copy(b: *Backend, to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, n: usize) !void {
        b.copies += 1;
        if (b.fail_copy) return error.PlantedCopy;
        @memcpy(to[to_offset..][0..n], from[from_offset..][0..n]);
    }
    pub fn write(b: *Backend, to: Buffer, offset: usize, bytes: []const u8) !void {
        if (b.fail_write) {
            b.fail_write = false;
            return error.PlantedWrite;
        }
        @memcpy(to[offset..][0..bytes.len], bytes);
    }
    pub fn drain(b: *Backend) !void {
        if (b.fail_drain) return error.PlantedDrain;
    }
};
const State = @import("state.zig").State(Backend);
const PagedPages = @import("paged_pages.zig").Pages(Backend);
pub fn complete(s: *State, tokens: []const u32) !void {
    for (0..s.rows) |row| {
        const view = try s.row(row, .{ .bytes = s.layout.state_bytes });
        @memset(view.buffer[view.offset..][0..view.len], @intCast(17 + row));
    }
    for (0..s.layers()) |layer| try s.captured(layer);
    try s.advanced(tokens);
}
fn stateIs(s: *State, value: u8) !void {
    const v = try s.current(.{ .bytes = s.layout.state_bytes });
    for (v.buffer[v.offset..][0..v.len]) |byte| try std.testing.expectEqual(value, byte);
}
fn kvIs(s: *State, value: u8) !void {
    const v = try s.kv(.{ .bytes = s.layout.kv_bytes });
    for (v.buffer[v.offset..][0..v.len]) |byte| try std.testing.expectEqual(value, byte);
}
test "Qwen4 frames: every partial keep and rejection picks its exact frame; another stream remains unchanged" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var b: Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    var other = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer other.close() catch unreachable;
    try other.reset();
    try kvIs(&other, 0xcc);
    try std.testing.expectEqual(other.layout.kv_bytes, b.zero_offset);
    try std.testing.expectEqual(other.bytes - other.layout.kv_bytes, b.zero_bytes);
    for (0..5) |keep| {
        try s.reset();
        try kvIs(&s, 0xcc);
        try std.testing.expectEqual(s.layout.kv_bytes, b.zero_offset);
        try std.testing.expectEqual(s.bytes - s.layout.kv_bytes, b.zero_bytes);
        try stateIs(&s, 0);
        try s.begin(4);
        try complete(&s, &.{ 1, 2, 3, 4 });
        try s.keep(keep);
        try std.testing.expectEqual(keep, s.pos);
        try stateIs(&s, if (keep == 0) 0 else @intCast(16 + keep));
        try std.testing.expectEqualSlices(u32, (&[_]u32{ 1, 2, 3, 4 })[0..keep], s.history());
        try stateIs(&other, 0);
        try std.testing.expectEqual(@as(usize, 0), other.pos);
        try kvIs(&other, 0xcc);
    }
    try s.begin(2);
    try complete(&s, &.{ 5, 6 });
    try s.abort();
    try std.testing.expectEqual(@as(usize, 4), s.pos);
    try stateIs(&s, 20);
}
test "Qwen4 frames: missing rows, cancellation, phase, capacity and failed drains preserve ownership" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: Backend = .{};
    try std.testing.expectError(error.Qwen4StateBudget, State.open(a, &b, &c, 32, 4, 0));
    try std.testing.expectEqual(@as(usize, 0), b.allocs);
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    try std.testing.expectError(error.Qwen4StatePhase, s.begin(1));
    try s.reset();
    const n = b.copies;
    try std.testing.expectError(error.Qwen4StateCapacity, s.begin(5));
    try std.testing.expectEqual(n, b.copies);
    try s.begin(1);
    try std.testing.expectError(error.Qwen4StateMissingRow, s.advanced(&.{1}));
    try std.testing.expectEqual(@as(usize, 0), s.pos);
    s.poison();
    try s.abort();
    try stateIs(&s, 0);
    b.fail_copy = true;
    try std.testing.expectError(error.PlantedCopy, s.begin(1));
    try std.testing.expectError(error.Qwen4StateMissingBase, s.abort());
    b.fail_copy = false;
    try s.reset();
    try s.begin(1);
    try complete(&s, &.{7});
    b.fail_copy = true;
    try std.testing.expectError(error.PlantedCopy, s.keep(1));
    try std.testing.expectError(error.Qwen4StatePhase, s.begin(1));
    b.fail_copy = false;
    try s.abort();
    try stateIs(&s, 0);
    b.fail_drain = true;
    try std.testing.expectError(error.PlantedDrain, s.close());
    try std.testing.expectEqual(@as(usize, 1), b.live);
    b.fail_drain = false;
    try s.close();
    try std.testing.expectEqual(@as(usize, 0), b.live);
}

test {
    _ = @import("frames_default_test.zig");
    _ = @import("batch_in_place_test.zig");
}

test "Qwen4 paged recurrent, convolution, and PLE frames use lease state pages" {
    var problem: cfg.Problem = .{};
    // Recurrent frames occupy one contiguous pool run per lane.
    var c = cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem) catch |err| {
        std.debug.print("paged state test config parse failed: {s}\n", .{@errorName(err)});
        return err;
    };
    defer c.deinit();
    const capacity = 32;
    const window = 2;
    const frame_count = window + 2;
    const state_layout = @import("state_layout.zig").Layout.of(&c, capacity) catch |err| {
        std.debug.print("paged state test state layout failed: {s}\n", .{@errorName(err)});
        return err;
    };
    const paged_layout = @import("kv_pages.zig").Page.layout(&c, 16) catch |err| {
        std.debug.print("paged state test KV layout failed: {s}\n", .{@errorName(err)});
        return err;
    };
    const frame_bytes = frame_count * state_layout.state_bytes;
    const pool_layout = paged_layout.poolLayout(0, 0, frame_bytes);
    const page_count = pool_layout.runPages() + pool_layout.pages(capacity);
    const table_bytes = pool_layout.pages(capacity) * @sizeOf(u32);
    const budget = page_count * @as(usize, @intCast(pool_layout.pageBytes())) + table_bytes;
    var b: Backend = .{};
    const pages = PagedPages.init(a, &b, paged_layout, pool_layout, state_layout, frame_count, 1, capacity, page_count, @intCast(budget)) catch |err| {
        std.debug.print("paged state test page owner init failed: {s}\n", .{@errorName(err)});
        return err;
    };
    defer pages.deinit();
    try std.testing.expect(std.meta.eql(state_layout, try @import("state_layout.zig").Layout.of(&c, capacity)));
    try std.testing.expect(std.meta.eql(paged_layout, try @import("kv_pages.zig").Page.layout(&c, pages.layout.page_tokens)));
    try std.testing.expectEqual(frame_count, pages.state_frames);
    try std.testing.expectEqual(pool_layout.pages(capacity), pages.most_pages);
    var s = State.openPagedWithLayout(a, &b, &c, state_layout, window, 0, pages, 0) catch |err| {
        std.debug.print("paged state test state open failed: {s}\n", .{@errorName(err)});
        return err;
    };
    defer s.deinitDrained();
    s.reset() catch |err| {
        std.debug.print("paged state test initial reset failed: {s}\n", .{@errorName(err)});
        return err;
    };

    const layer = state_layout.layers[0];
    const ranges = [_]@import("state_layout.zig").Range{ layer.conv, layer.recurrent, layer.ple };
    for (ranges) |range| if (range.bytes > 0) {
        const current = s.current(range) catch |err| {
            std.debug.print("paged state test current before begin failed: {s}\n", .{@errorName(err)});
            return err;
        };
        @memset(current.buffer[current.offset..][0..current.len], 0x11);
    };
    pages.admit(0, pool_layout.pages(window), 0) catch |err| {
        std.debug.print("paged state test admission failed: {s}\n", .{@errorName(err)});
        return err;
    };
    s.beginVerify(2) catch |err| {
        std.debug.print("paged state test begin failed: {s}\n", .{@errorName(err)});
        return err;
    };
    for (0..2) |row| for (ranges) |range| if (range.bytes > 0) {
        const output = s.row(row, range) catch |err| {
            std.debug.print("paged state test row {d} failed: {s}\n", .{ row, @errorName(err) });
            return err;
        };
        @memset(output.buffer[output.offset..][0..output.len], @intCast(0x30 + row));
    };
    for (ranges) |range| if (range.bytes > 0) {
        const span = try s.rowSpan(range);
        const want_len = s.layout.state_bytes + range.bytes;
        try std.testing.expectEqual(want_len, span.len);
        const first = try s.row(0, range);
        const last = try s.row(1, range);
        try std.testing.expectEqual(first.offset, span.offset);
        try std.testing.expectEqual(last.offset + last.len - span.offset, span.len);
    };
    // An oversized rounded extent must not let a row enter padding beyond the two logical frames.
    const original_frames = pages.state_frames;
    const original_state_bytes = pages.state_layout.state_bytes;
    pages.state_frames = 2;
    pages.state_layout.state_bytes = 1;
    const run = pages.frame_runs.?.of(0) orelse return error.TestMissingStateRun;
    const physical_bytes = run.pages * @as(usize, @intCast(pool_layout.pageBytes()));
    try std.testing.expect(physical_bytes > 2);
    const padded_span = pages.stateSpanAddress(0, 1, .{ .offset = 0, .bytes = 1 }, 2, false);
    pages.state_frames = original_frames;
    pages.state_layout.state_bytes = original_state_bytes;
    try std.testing.expectError(error.Qwen4PagedStateRun, padded_span);
    for (0..s.layers()) |i| s.captured(i) catch |err| {
        std.debug.print("paged state test capture failed: {s}\n", .{@errorName(err)});
        return err;
    };
    s.advanced(&.{ 3, 4 }) catch |err| {
        std.debug.print("paged state test advance failed: {s}\n", .{@errorName(err)});
        return err;
    };
    s.keep(1) catch |err| {
        std.debug.print("paged state test keep failed: {s}\n", .{@errorName(err)});
        return err;
    };
    for (ranges) |range| if (range.bytes > 0) {
        const current = s.current(range) catch |err| {
            std.debug.print("paged state test current after keep failed: {s}\n", .{@errorName(err)});
            return err;
        };
        for (current.buffer[current.offset..][0..current.len], 0..) |byte, i| {
            if (byte != 0x30) std.debug.print("paged state test kept byte mismatch: offset={d} expected=48 found={d}\n", .{ range.offset + i, byte });
            try std.testing.expectEqual(@as(u8, 0x30), byte);
        }
    };
    s.reset() catch |err| {
        std.debug.print("paged state test reset failed: {s}\n", .{@errorName(err)});
        return err;
    };
    for (ranges) |range| if (range.bytes > 0) {
        const current = s.current(range) catch |err| {
            std.debug.print("paged state test current after reset failed: {s}\n", .{@errorName(err)});
            return err;
        };
        for (current.buffer[current.offset..][0..current.len], 0..) |byte, i| {
            if (byte != 0) std.debug.print("paged state test reset byte mismatch: offset={d} expected=0 found={d}\n", .{ range.offset + i, byte });
            try std.testing.expectEqual(@as(u8, 0), byte);
        }
    };
    const state_run = pages.frame_runs.?.of(0) orelse return error.TestMissingStateRun;
    if (pool_layout.runPages() != state_run.pages) {
        std.debug.print("paged state test run size: expected={d} actual={d}\n", .{ pool_layout.runPages(), state_run.pages });
    }
    if (pages.frame_leases[0].promised != 0 or pages.pool.census().leased != state_run.pages or pages.leases[0].ids.items.len != 0) {
        std.debug.print("paged state test lease counts: run_pages={d} frame_promised={d} pool_leased={d} kv_ids={d}\n", .{
            state_run.pages, pages.frame_leases[0].promised, pages.pool.census().leased, pages.leases[0].ids.items.len,
        });
    }
    try std.testing.expectEqual(pool_layout.runPages(), state_run.pages);
    try std.testing.expectEqual(@as(usize, 0), pages.frame_leases[0].promised);
    try std.testing.expectEqual(state_run.pages, pages.pool.census().leased);
    try std.testing.expectEqual(@as(usize, 0), pages.leases[0].ids.items.len);
}
