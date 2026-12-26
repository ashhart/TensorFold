//! Engram reader-pool job queue and demand-group priority helpers.

const std = @import("std");
const linux = std.os.linux;

/// One extent for a pool thread: file bytes [off, off + buf.len) into `buf` (the batch's own buffer), batch `bi`.
pub const Job = struct { bi: u32, fd: linux.fd_t, size: u64, direct: bool, buf: []u8, off: u64 };

/// The reader threads without io_uring; `mu` guards the queue, every batch's `left` / `failed`, and the batch list.
pub const Pool = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work: std.c.pthread_cond_t = .{},
    done: std.c.pthread_cond_t = .{},
    jobs: std.ArrayList(Job) = .empty,
    head: usize = 0,
    stop: bool = false,
    threads: []std.Thread = &.{},

    pub fn lock(p: *Pool) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
    }

    pub fn unlock(p: *Pool) void {
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }

    /// Under the pool lock, advance all demanded batches in waiter order before sleeping.
    pub fn promoteDemand(p: *Pool, batches: []const u32) void {
        var end = batches.len;
        while (end > 0) {
            end -= 1;
            p.promotePending(batches[end]);
        }
    }

    /// Under the pool lock, give a demanded batch's unstarted extents priority over queued read-ahead.
    pub fn promotePending(p: *Pool, bi: u32) void {
        const pending = p.jobs.items[p.head..];
        var first: usize = 0;
        while (first < pending.len and pending[first].bi != bi) : (first += 1) {}
        if (first == 0 or first == pending.len) return;
        // Enqueues and promotions keep each batch contiguous, including the tail of a partly started batch.
        var end = first + 1;
        while (end < pending.len and pending[end].bi == bi) : (end += 1) {}
        std.mem.rotate(Job, pending[0..end], first);
    }
};

/// Under the pool lock, prioritize the demand group before its first wait, then wait for batch `bi`.
pub fn waitPool(r: anytype, p: *Pool, bi: u32, demand: []const u32) !void {
    p.lock();
    defer p.unlock();
    if (demand.len > 1 or r.batches.items[bi].left > 0) p.promoteDemand(demand);
    while (r.batches.items[bi].left > 0) _ = std.c.pthread_cond_wait(&p.done, &p.mu);
    if (r.batches.items[bi].failed) return error.EngramReadFailed;
}

test "Engram pool brings only unstarted extents of the demanded batch to the head" {
    var bytes: [6]u8 = @splat(0);
    var jobs: [bytes.len]Job = undefined;
    for ([_]u32{ 7, 4, 4, 7, 7, 9 }, &jobs, 0..) |bi, *job, i| {
        job.* = .{ .bi = bi, .fd = 0, .size = bytes.len, .direct = false, .buf = bytes[i..][0..1], .off = i };
    }
    var pool: Pool = .{ .head = 1 };
    defer pool.jobs.deinit(std.testing.allocator);
    try pool.jobs.appendSlice(std.testing.allocator, &jobs);
    pool.promotePending(7);
    pool.promotePending(7); // already at the head
    pool.promotePending(12); // no unstarted extents
    try std.testing.expectEqual(@as(usize, 1), pool.head);
    const expected = [_]u64{ 0, 3, 4, 1, 2, 5 };
    for (pool.jobs.items, expected) |job, off| {
        try std.testing.expectEqual(off, job.off);
        try std.testing.expectEqual(&bytes[@intCast(off)], &job.buf[0]);
    }
}

test "Engram pool advances every demanded batch before unrelated read-ahead" {
    var bytes: [9]u8 = @splat(0);
    var jobs: [bytes.len]Job = undefined;
    for ([_]u32{ 7, 4, 4, 7, 7, 8, 9, 9, 6 }, &jobs, 0..) |bi, *job, i| {
        job.* = .{ .bi = bi, .fd = 0, .size = bytes.len, .direct = false, .buf = bytes[i..][0..1], .off = i };
    }
    var pool: Pool = .{ .head = 1 };
    defer pool.jobs.deinit(std.testing.allocator);
    try pool.jobs.appendSlice(std.testing.allocator, &jobs);

    pool.promoteDemand(&.{ 7, 12, 9 }); // batch 12 has no unstarted extents

    try std.testing.expectEqual(@as(usize, 1), pool.head);
    const expected = [_]usize{ 0, 3, 4, 6, 7, 1, 2, 5, 8 };
    for (pool.jobs.items, expected) |job, i| {
        try std.testing.expectEqual(jobs[i].bi, job.bi);
        try std.testing.expectEqual(jobs[i].off, job.off);
        try std.testing.expectEqual(jobs[i].buf.ptr, job.buf.ptr);
        try std.testing.expectEqual(jobs[i].buf.len, job.buf.len);
    }
}
