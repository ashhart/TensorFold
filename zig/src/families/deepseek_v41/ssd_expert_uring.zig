//! Bounded io_uring chunk pump for 4 KiB-aligned SSD expert reads: >2 GiB splitting, EINTR retry, safe teardown.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const espa = core.espa_expert_stream;

pub const page_align: usize = @intCast(espa.page_align);
pub const max_batch_depth: usize = 32;
/// Maximum single SQE / pread transfer size (2 GiB - 4 KiB: Linux MAX_RW_COUNT, page-aligned, fits u32).
pub const max_sqe_bytes: usize = 0x7fff_f000;

pub const RawSpan = struct {
    offset: u64,
    buf: []u8,
};

pub const ReadStats = struct {
    rows_read: u64 = 0,
    bytes_read: u64 = 0,
    batches: u64 = 0,
    short_read_retries: u64 = 0,
    verifications: u64 = 0,
};

/// Returns the bounded page-aligned transfer length for one SQE or pread call without u32 overflow.
pub fn sqeChunkLen(remaining: usize) usize {
    return @min(remaining, max_sqe_bytes);
}

/// Generic io_uring chunk pump: splits >2 GiB spans, retries EINTR/partial submit, drains or retires on error.
pub fn runUringChunk(
    comptime Ring: type,
    comptime Cqe: type,
    comptime eintr_neg: i32,
    ring: *Ring,
    fd: anytype,
    chunk: []const RawSpan,
    direct_io: bool,
    stats: *ReadStats,
    retired: *bool,
) !void {
    const State = enum { pending, inflight, done };
    var states: [max_batch_depth]State = @splat(.pending);
    var remaining: [max_batch_depth]usize = @splat(0);
    var asked: [max_batch_depth]usize = @splat(0);
    for (chunk, 0..) |sp, i| remaining[i] = sp.buf.len;

    var done_count: usize = 0;
    var queued: usize = 0;
    var in_flight: usize = 0;
    var first_err: ?anyerror = null;
    var ring_broken = false;
    var cqes: [max_batch_depth]Cqe = undefined;

    while ((first_err == null and done_count < chunk.len) or in_flight > 0) {
        if (first_err == null) {
            for (0..chunk.len) |i| {
                if (in_flight + queued >= max_batch_depth) break;
                if (states[i] != .pending) continue;
                const sp = chunk[i];
                const done = sp.buf.len - remaining[i];
                const ask = sqeChunkLen(remaining[i]);
                _ = ring.read(@intCast(i), fd, .{ .buffer = sp.buf[done .. done + ask] }, sp.offset + done) catch {
                    first_err = error.ReadFailed;
                    ring_broken = true;
                    break;
                };
                asked[i] = ask;
                states[i] = .inflight;
                queued += 1;
            }
            while (first_err == null and queued > 0) {
                const taken = ring.submit() catch |err| switch (err) {
                    error.SignalInterrupt => continue,
                    else => {
                        first_err = error.ReadFailed;
                        ring_broken = true;
                        break;
                    },
                };
                if (taken == 0) {
                    if (in_flight > 0) break;
                    first_err = error.ReadFailed;
                    ring_broken = true;
                    break;
                }
                const accepted = @min(taken, queued);
                in_flight += accepted;
                queued -= accepted;
            }
            if (in_flight == 0 and queued == 0 and first_err == null and done_count < chunk.len) {
                first_err = error.ReadFailed;
            }
        }
        if (ring_broken or in_flight == 0) break;

        const n = while (true) {
            const got_n = ring.copy_cqes(cqes[0..], 1) catch |err| switch (err) {
                error.SignalInterrupt => continue,
                else => {
                    first_err = first_err orelse error.ReadFailed;
                    ring_broken = true;
                    break @as(usize, 0);
                },
            };
            if (got_n > 0) break got_n;
        };
        if (ring_broken) break;

        for (cqes[0..n]) |c| {
            if (in_flight == 0) {
                first_err = first_err orelse error.ReadFailed;
                ring_broken = true;
                break;
            }
            in_flight -= 1;
            if (c.user_data >= chunk.len) {
                first_err = first_err orelse error.ReadFailed;
                continue;
            }
            const idx: usize = @intCast(c.user_data);
            if (c.res < 0) {
                if (c.res == eintr_neg) {
                    states[idx] = if (first_err == null) .pending else .done;
                    continue;
                }
                first_err = first_err orelse error.ReadFailed;
                states[idx] = .done;
                continue;
            }
            if (c.res == 0) {
                first_err = first_err orelse error.ShortRead;
                states[idx] = .done;
                continue;
            }
            const got: usize = @intCast(c.res);
            if (got > asked[idx]) {
                first_err = first_err orelse error.ReadFailed;
                states[idx] = .done;
                continue;
            }
            if (direct_io and got < asked[idx] and (got & (page_align - 1)) != 0) {
                first_err = first_err orelse error.ShortRead;
                states[idx] = .done;
                continue;
            }
            remaining[idx] -= got;
            if (remaining[idx] == 0) {
                states[idx] = .done;
                done_count += 1;
            } else {
                states[idx] = if (first_err == null) .pending else .done;
                if (got < asked[idx]) stats.short_read_retries += 1;
            }
        }
        if (ring_broken) break;
    }

    // Never leave queued SQEs or in-flight buffer references behind when returning an error.
    if (ring_broken or queued > 0 or in_flight > 0) {
        ring.deinit();
        retired.* = true;
    }
    if (first_err) |err| return err;
}

const FakeCqe = struct { user_data: u64, res: i32 };

const FakeRing = struct {
    const Entry = struct { ud: u64, len: usize };
    const ReadBuf = struct { buffer: []u8 };

    sq: [max_batch_depth]Entry = undefined,
    sq_len: usize = 0,
    inflight: [max_batch_depth]Entry = undefined,
    inflight_len: usize = 0,
    submit_eintrs: usize = 0,
    wait_eintrs: usize = 0,
    submit_cap: usize = max_batch_depth,
    fail_submit_after: ?usize = null,
    fail_wait_after: ?usize = null,
    fail_cqe_first: bool = false,
    submits: usize = 0,
    waits: usize = 0,
    deinited: bool = false,

    pub fn read(self: *FakeRing, user_data: u64, _: i32, buf: ReadBuf, _: u64) !void {
        if (self.sq_len >= max_batch_depth) return error.SubmissionQueueFull;
        if (buf.buffer.len > std.math.maxInt(u32)) return error.Overflow;
        self.sq[self.sq_len] = .{ .ud = user_data, .len = buf.buffer.len };
        self.sq_len += 1;
    }

    pub fn submit(self: *FakeRing) !u32 {
        if (self.submit_eintrs > 0) {
            self.submit_eintrs -= 1;
            return error.SignalInterrupt;
        }
        if (self.fail_submit_after) |lim| if (self.submits >= lim) return error.SystemResources;
        self.submits += 1;
        const take = @min(self.sq_len, self.submit_cap);
        for (0..take) |i| {
            self.inflight[self.inflight_len] = self.sq[i];
            self.inflight_len += 1;
        }
        const rem = self.sq_len - take;
        for (0..rem) |i| self.sq[i] = self.sq[take + i];
        self.sq_len = rem;
        return @intCast(take);
    }

    pub fn copy_cqes(self: *FakeRing, out: []FakeCqe, _: u32) !u32 {
        if (self.wait_eintrs > 0) {
            self.wait_eintrs -= 1;
            return error.SignalInterrupt;
        }
        if (self.fail_wait_after) |lim| if (self.waits >= lim) return error.SystemResources;
        self.waits += 1;
        if (self.inflight_len == 0) return 0;
        const e = self.inflight[0];
        const rem = self.inflight_len - 1;
        for (0..rem) |i| self.inflight[i] = self.inflight[i + 1];
        self.inflight_len = rem;
        const res: i32 = if (self.fail_cqe_first) blk: {
            self.fail_cqe_first = false;
            break :blk -5;
        } else @intCast(e.len);
        out[0] = .{ .user_data = e.ud, .res = res };
        return 1;
    }

    pub fn deinit(self: *FakeRing) void {
        self.sq_len = 0;
        self.inflight_len = 0;
        self.deinited = true;
    }
};

test "dsv41 ssd uring: sqeChunkLen bounds 4 GiB+ spans to page-aligned u32-safe SQEs" {
    try t.expectEqual(@as(usize, 4096), sqeChunkLen(4096));
    try t.expectEqual(max_sqe_bytes, sqeChunkLen(max_sqe_bytes));
    try t.expectEqual(max_sqe_bytes, sqeChunkLen(max_sqe_bytes + page_align));
    const four_gib: usize = @as(usize, 1) << 32;
    const chunk = sqeChunkLen(four_gib);
    try t.expect(chunk <= std.math.maxInt(u32));
    try t.expectEqual(@as(usize, 0), chunk & (page_align - 1));
    try t.expectEqual(max_sqe_bytes, sqeChunkLen(std.math.maxInt(usize)));
}

test "dsv41 ssd uring: retries SignalInterrupt, partial submit, drains CQE errors, and retires broken ring" {
    var b0: [page_align]u8 align(page_align) = @splat(0);
    var b1: [page_align]u8 align(page_align) = @splat(0);
    var b2: [page_align]u8 align(page_align) = @splat(0);
    const spans = [_]RawSpan{
        .{ .offset = page_align, .buf = &b0 },
        .{ .offset = 2 * page_align, .buf = &b1 },
        .{ .offset = 3 * page_align, .buf = &b2 },
    };

    // 1. SignalInterrupt on both submit and copy_cqes + partial submits (1 at a time) complete cleanly.
    {
        var ring: FakeRing = .{ .submit_eintrs = 2, .wait_eintrs = 2, .submit_cap = 1 };
        var stats: ReadStats = .{};
        var retired = false;
        try runUringChunk(FakeRing, FakeCqe, -4, &ring, 0, &spans, true, &stats, &retired);
        try t.expect(!retired);
        try t.expect(!ring.deinited);
        try t.expectEqual(@as(usize, 0), ring.sq_len);
        try t.expectEqual(@as(usize, 0), ring.inflight_len);
    }

    // 2. CQE error drains every remaining in-flight request before returning without retiring a healthy ring.
    {
        var ring: FakeRing = .{ .fail_cqe_first = true };
        var stats: ReadStats = .{};
        var retired = false;
        try t.expectError(error.ReadFailed, runUringChunk(FakeRing, FakeCqe, -4, &ring, 0, &spans, true, &stats, &retired));
        try t.expect(!retired);
        try t.expectEqual(@as(usize, 0), ring.sq_len);
        try t.expectEqual(@as(usize, 0), ring.inflight_len);
    }

    // 3. Terminal submit failure with unconsumed SQEs retires ring so no stale SQEs or in-flight buffers remain.
    {
        var ring: FakeRing = .{ .submit_cap = 1, .fail_submit_after = 1 };
        var stats: ReadStats = .{};
        var retired = false;
        try t.expectError(error.ReadFailed, runUringChunk(FakeRing, FakeCqe, -4, &ring, 0, &spans, true, &stats, &retired));
        try t.expect(retired);
        try t.expect(ring.deinited);
        try t.expectEqual(@as(usize, 0), ring.sq_len);
        try t.expectEqual(@as(usize, 0), ring.inflight_len);
    }

    // 4. Terminal copy_cqes failure while in-flight retires ring before returning caller buffers.
    {
        var ring: FakeRing = .{ .fail_wait_after = 1 };
        var stats: ReadStats = .{};
        var retired = false;
        try t.expectError(error.ReadFailed, runUringChunk(FakeRing, FakeCqe, -4, &ring, 0, &spans, true, &stats, &retired));
        try t.expect(retired);
        try t.expect(ring.deinited);
        try t.expectEqual(@as(usize, 0), ring.inflight_len);
    }
}
