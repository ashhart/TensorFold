//! Lockstep front/tail KV sync: 100% draft acceptance, skipped-keep flush, drops, release resets, and prefix reuse.
const std = @import("std");

/// Minimal front-stage control operations used by `FrontSync` (backed by `front_rpc.Client` or a host test fake).
pub const Ops = struct {
    ptr: *anyopaque,
    keep: *const fn (ptr: *anyopaque, accepted: u32) anyerror!u32,
    drop: *const fn (ptr: *anyopaque) anyerror!void,
    reset: *const fn (ptr: *anyopaque) anyerror!void,
};

pub const FrontSync = struct {
    gpa: std.mem.Allocator,
    /// Committed token IDs currently packed in the tail's layer-20 KV cache (enables 3-node prefix reuse).
    kv_tokens: std.ArrayList(u32) = .empty,
    /// Pending window token IDs recorded at verify/window time so `keep` or a defensive flush can commit them.
    last_feeds: [16]u32 = @splat(0),
    last_count: u32 = 0,

    pub fn init(gpa: std.mem.Allocator) FrontSync {
        return .{ .gpa = gpa };
    }

    pub fn deinit(s: *FrontSync) void {
        s.kv_tokens.deinit(s.gpa);
    }

    /// Longest prefix of `prompt[0 .. prompt.len - 1]` already packed in the tail's layer-20 KV cache.
    pub fn prefixHit(s: *const FrontSync, prompt: []const u32) u32 {
        if (prompt.len <= 1) return 0;
        const pre_n = prompt.len - 1;
        var keep_kv: u32 = 0;
        const max_cmp = @min(s.kv_tokens.items.len, pre_n);
        while (keep_kv < max_cmp and s.kv_tokens.items[keep_kv] == prompt[keep_kv]) : (keep_kv += 1) {}
        return keep_kv;
    }

    /// Reset local tracking before issuing a front `reset()` + `prefill()`.
    pub fn beginPrefill(s: *FrontSync) void {
        s.kv_tokens.clearRetainingCapacity();
        s.last_count = 0;
    }

    /// Record the full committed prompt once prefill + final-token window + `front.keep(0)` complete.
    pub fn recordPrefill(s: *FrontSync, prompt: []const u32) void {
        s.kv_tokens.appendSlice(s.gpa, prompt) catch s.kv_tokens.clearRetainingCapacity();
    }

    /// Defensive flush before `window()`: commit all pending rows if the prior window skipped `keep()`.
    pub fn beforeWindow(s: *FrontSync, ops: Ops) !void {
        if (s.last_count == 0) return;
        _ = try ops.keep(ops.ptr, s.last_count - 1);
        s.kv_tokens.appendSlice(s.gpa, s.last_feeds[0..s.last_count]) catch s.kv_tokens.clearRetainingCapacity();
        s.last_count = 0;
    }

    /// Record the token IDs submitted in a verify/decode window so `keep()` (or a defensive flush) can commit them.
    pub fn afterWindow(s: *FrontSync, feeds: []const u32) void {
        const n_rec: usize = @min(feeds.len, s.last_feeds.len);
        @memcpy(s.last_feeds[0..n_rec], feeds[0..n_rec]);
        s.last_count = @intCast(n_rec);
    }

    /// Commit `kept` rows of a `rows`-row window in lockstep (`kept >= rows` commits `rows - 1`, `0` drops).
    pub fn keep(s: *FrontSync, ops: Ops, kept: u32, rows: u32, committed_feeds: ?[]const u32) !void {
        if (rows == 0) return error.BadWindow;
        if (kept >= rows) {
            _ = try ops.keep(ops.ptr, rows - 1);
            if (s.last_count >= rows) {
                s.kv_tokens.appendSlice(s.gpa, s.last_feeds[0..rows]) catch s.kv_tokens.clearRetainingCapacity();
            } else {
                s.kv_tokens.clearRetainingCapacity();
            }
            s.last_count = 0;
            return;
        }
        if (kept == 0) {
            try ops.drop(ops.ptr);
            s.last_count = 0;
            return;
        }
        _ = try ops.keep(ops.ptr, kept - 1);
        if (committed_feeds) |feeds| {
            if (feeds.len >= kept) {
                s.kv_tokens.appendSlice(s.gpa, feeds[0..kept]) catch s.kv_tokens.clearRetainingCapacity();
            } else {
                s.kv_tokens.clearRetainingCapacity();
            }
        } else if (s.last_count >= kept) {
            s.kv_tokens.appendSlice(s.gpa, s.last_feeds[0..kept]) catch s.kv_tokens.clearRetainingCapacity();
        } else {
            s.kv_tokens.clearRetainingCapacity();
        }
        s.last_count = 0;
    }

    /// Stream release: drop any unkept window record and reset the front stage.
    pub fn release(s: *FrontSync, ops: Ops) void {
        s.last_count = 0;
        ops.reset(ops.ptr) catch {};
    }
};

const MockFront = struct {
    pos: u32 = 0,
    pending_rows: ?u32 = null,
    keeps: std.ArrayList(u32) = .empty,
    drops: u32 = 0,
    resets: u32 = 0,
    gpa: std.mem.Allocator,

    fn deinit(m: *MockFront) void {
        m.keeps.deinit(m.gpa);
    }

    fn ops(m: *MockFront) Ops {
        return .{ .ptr = m, .keep = keepFn, .drop = dropFn, .reset = resetFn };
    }

    fn window(m: *MockFront, expected_pos: u32, rows: u32) !void {
        if (m.pending_rows != null) return error.UncommittedPending;
        if (m.pos != expected_pos) return error.PositionMismatch;
        m.pending_rows = rows;
    }

    fn keepFn(ptr: *anyopaque, accepted: u32) anyerror!u32 {
        const m: *MockFront = @ptrCast(@alignCast(ptr));
        const n = m.pending_rows orelse return error.NoPending;
        if (accepted >= n) return error.BadKeep;
        m.pos += accepted + 1;
        m.pending_rows = null;
        try m.keeps.append(m.gpa, accepted);
        return m.pos;
    }

    fn dropFn(ptr: *anyopaque) anyerror!void {
        const m: *MockFront = @ptrCast(@alignCast(ptr));
        if (m.pending_rows == null) return error.NoPending;
        m.pending_rows = null;
        m.drops += 1;
    }

    fn resetFn(ptr: *anyopaque) anyerror!void {
        const m: *MockFront = @ptrCast(@alignCast(ptr));
        m.pos = 0;
        m.pending_rows = null;
        m.resets += 1;
    }
};

test "EXL3 tail C1: 100% draft acceptance commits all rows on front stage without KV desync" {
    const t = std.testing;
    var mock = MockFront{ .gpa = t.allocator };
    defer mock.deinit();
    var sync = FrontSync.init(t.allocator);
    defer sync.deinit();

    // Prompt of 5 tokens committed.
    sync.beginPrefill();
    mock.pos = 5;
    sync.recordPrefill(&.{ 10, 20, 30, 40, 50 });

    // Verify 4 rows (1 pending + 3 drafts) and accept ALL 4 (kept == 4 == rows).
    const win1 = [_]u32{ 51, 52, 53, 54 };
    try sync.beforeWindow(mock.ops());
    try mock.window(5, win1.len);
    sync.afterWindow(&win1);
    try sync.keep(mock.ops(), 4, 4, null);

    try t.expectEqual(@as(u32, 9), mock.pos);
    try t.expectEqual(@as(?u32, null), mock.pending_rows);
    try t.expectEqual(@as(u32, 0), sync.last_count);
    try t.expectEqualSlices(u32, &.{3}, mock.keeps.items);
    try t.expectEqualSlices(u32, &.{ 10, 20, 30, 40, 50, 51, 52, 53, 54 }, sync.kv_tokens.items);

    // Next verify window starts cleanly at pos=9 without double-keeping or PositionMismatch.
    const win2 = [_]u32{ 55, 56 };
    try sync.beforeWindow(mock.ops());
    try mock.window(9, win2.len);
    sync.afterWindow(&win2);
    try t.expectEqualSlices(u32, &.{3}, mock.keeps.items);
}

test "EXL3 tail C1: skipped keep() defensively flushes pending rows before the next window" {
    const t = std.testing;
    var mock = MockFront{ .gpa = t.allocator };
    defer mock.deinit();
    var sync = FrontSync.init(t.allocator);
    defer sync.deinit();

    sync.beginPrefill();
    mock.pos = 3;
    sync.recordPrefill(&.{ 1, 2, 3 });

    // Window 1 runs 3 rows; caller accepts all 3 implicitly and skips keep().
    const win1 = [_]u32{ 4, 5, 6 };
    try sync.beforeWindow(mock.ops());
    try mock.window(3, win1.len);
    sync.afterWindow(&win1);
    try t.expectEqual(@as(u32, 3), sync.last_count);
    try t.expectEqual(@as(u32, 3), mock.pos); // still pending on front

    // Window 2 starts at tail pos=6: beforeWindow() must flush keep(2) first so front reaches pos=6!
    const win2 = [_]u32{ 7, 8 };
    try sync.beforeWindow(mock.ops());
    try t.expectEqual(@as(u32, 6), mock.pos);
    try t.expectEqual(@as(u32, 0), sync.last_count);
    try t.expectEqualSlices(u32, &.{2}, mock.keeps.items);
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, sync.kv_tokens.items);

    try mock.window(6, win2.len);
    sync.afterWindow(&win2);
    try sync.keep(mock.ops(), 1, 2, &.{7});
    try t.expectEqual(@as(u32, 7), mock.pos);
    try t.expectEqualSlices(u32, &.{ 2, 0 }, mock.keeps.items);
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6, 7 }, sync.kv_tokens.items);
}

test "EXL3 tail C1: drop, release reset, and prefix reuse stay consistent" {
    const t = std.testing;
    var mock = MockFront{ .gpa = t.allocator };
    defer mock.deinit();
    var sync = FrontSync.init(t.allocator);
    defer sync.deinit();

    sync.beginPrefill();
    mock.pos = 4;
    sync.recordPrefill(&.{ 10, 20, 30, 40 });

    // Zero acceptance -> drop.
    try sync.beforeWindow(mock.ops());
    try mock.window(4, 3);
    sync.afterWindow(&.{ 41, 42, 43 });
    try sync.keep(mock.ops(), 0, 3, null);
    try t.expectEqual(@as(u32, 1), mock.drops);
    try t.expectEqual(@as(u32, 4), mock.pos);
    try t.expectEqual(@as(u32, 0), sync.last_count);

    // Next window left pending, then stream is released -> last_count cleared and front reset.
    try sync.beforeWindow(mock.ops());
    try mock.window(4, 2);
    sync.afterWindow(&.{ 44, 45 });
    sync.release(mock.ops());
    try t.expectEqual(@as(u32, 0), sync.last_count);
    try t.expectEqual(@as(u32, 1), mock.resets);
    try t.expectEqual(@as(u32, 0), mock.pos);

    // Prefix hit over retained KV tokens (excluding prompt's last token).
    try t.expectEqual(@as(u32, 3), sync.prefixHit(&.{ 10, 20, 30, 99 }));
    try t.expectEqual(@as(u32, 4), sync.prefixHit(&.{ 10, 20, 30, 40, 50 }));
    try t.expectEqual(@as(u32, 0), sync.prefixHit(&.{99}));
}
