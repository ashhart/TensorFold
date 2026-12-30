//! Events the engine thread hands one request, read by the request's own thread.
const std = @import("std");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

pub const Mailbox = struct {
    io: std.Io,
    gpa: Allocator,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    audio: usize = 0,
    tokens: std.ArrayList(u32) = .empty,
    chunks: std.ArrayList(usize) = .empty, // where each round's tokens end
    unread: std.atomic.Value(u32) = .init(0), // tokens landed and not yet written to the client (Request.unread)
    rows: std.ArrayList(api.LogprobRow) = .empty, // one a token of `tokens`, for requests with logprobs
    prompt_rows: ?[]api.LogprobRow = null, // one a prompt token after the first, for requests with prompt_logprobs
    cached: ?u32 = null,
    cache_ticket: ?api.CacheTicket = null,
    progress: ?api.Progress = null, // the newest prompt progress (return_progress requests): a slow reader sends the last
    prefilled_ns: ?i96 = null,
    finished: bool = false,
    reason: api.Reason = .stop,
    failure_code: ?api.FailureCode = null,
    stats: api.Stats = .{},
    widths: []u32 = &.{},
    raised: []bool = &.{},
    telemetry: []u8 = "",
    message: []u8 = "",
    oom: bool = false, // an event's tokens, chunk end or rows found no memory: the reply is short, and takes no more

    pub fn onEvent(ctx: *anyopaque, _: api.Id, event: *const api.Event) void {
        const m: *Mailbox = @ptrCast(@alignCast(ctx));
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        switch (event.*) {
            .prefilled => |cached| {
                m.cached = cached;
                m.prefilled_ns = std.Io.Clock.awake.now(m.io).toNanoseconds();
            },
            .progress => |p| m.progress = p,
            .logprobs => |r| if (!m.oom) m.rows.appendSlice(m.gpa, r) catch {
                m.oom = true;
            },
            .prompt_logprobs => |r| m.prompt_rows = m.gpa.dupe(api.LogprobRow, r) catch null,
            .tokens => |t| if (!m.oom) m.round(t) catch {
                m.oom = true;
            },
            .audio => |n| m.audio = n,
            .finished => |f| {
                m.finished = true;
                m.reason = f.reason;
                m.failure_code = f.failure_code;
                m.stats = f.stats;
                m.cache_ticket = f.cache_ticket;
                m.widths = m.gpa.dupe(u32, f.stats.prefill_widths) catch &.{};
                m.raised = m.gpa.dupe(bool, f.stats.prefill_raised) catch &.{};
                m.telemetry = m.gpa.dupe(u8, f.stats.telemetry_json) catch "";
                m.message = m.gpa.dupe(u8, f.message) catch "";
            },
        }
        m.cond.signal(m.io);
    }

    /// One round's tokens and the chunk end after them, both or neither: a reader never sees tokens without their end.
    fn round(m: *Mailbox, t: []const u32) Allocator.Error!void {
        try m.tokens.ensureUnusedCapacity(m.gpa, t.len);
        try m.chunks.ensureUnusedCapacity(m.gpa, 1);
        m.tokens.appendSliceAssumeCapacity(t);
        _ = m.unread.fetchAdd(@intCast(t.len), .monotonic); // only tokens the reader will take and count down
        m.chunks.appendAssumeCapacity(m.tokens.items.len);
    }

    /// Before the reader takes chunk `index`, lock held: a lost event or `rows` short of its end fails, and unlocks.
    pub fn sound(m: *Mailbox, index: usize, rows: bool) error{ OutOfMemory, Failed }!void {
        const short = rows and index < m.chunks.items.len and m.chunks.items[index] > m.rows.items.len;
        if (!m.oom and !short) return;
        m.mutex.unlock(m.io);
        return if (m.oom) error.OutOfMemory else error.Failed;
    }

    pub fn deinit(m: *Mailbox) void {
        m.tokens.deinit(m.gpa);
        m.chunks.deinit(m.gpa);
        m.rows.deinit(m.gpa);
        if (m.prompt_rows) |r| m.gpa.free(r);
        m.gpa.free(m.widths);
        m.gpa.free(m.raised);
        m.gpa.free(m.telemetry);
        m.gpa.free(m.message);
    }
};

fn send(box: *Mailbox, event: api.Event) void {
    Mailbox.onEvent(box, 1, &event);
}

test "Server recovery: an event the mailbox finds no memory for marks it, and nothing lands after" {
    var failures: usize = 0;
    for (0..64) |fail_index| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var box: Mailbox = .{ .io = std.testing.io, .gpa = failing.allocator() };
        defer box.deinit();
        // rounds of growing length, so each list grows more than once: every append can be the one that fails
        const row: api.LogprobRow = .{ .token = 7, .logprob = -1 };
        const rows = [_]api.LogprobRow{ row, row, row, row, row, row };
        const ids = [_]u32{ 7, 8, 9, 10, 11, 12 };
        for (1..7) |n| {
            send(&box, .{ .logprobs = rows[0..n] });
            send(&box, .{ .tokens = ids[0..n] });
        }
        send(&box, .{ .finished = .{ .reason = .stop } });
        // tokens never land without their chunk end, and no chunk ends past the rows sent before it
        if (box.chunks.items.len > 0) try std.testing.expectEqual(box.tokens.items.len, box.chunks.getLast());
        for (box.chunks.items) |end| try std.testing.expect(end <= box.rows.items.len);
        try std.testing.expectEqual(box.tokens.items.len, box.unread.load(.monotonic));
        box.mutex.lockUncancelable(box.io);
        if (!failing.has_induced_failure) {
            try box.sound(0, true);
            box.mutex.unlock(box.io);
            try std.testing.expect(!box.oom and box.tokens.items.len == 21 and box.chunks.items.len == 6 and box.rows.items.len == 21);
            break;
        }
        failures += 1;
        // whatever landed first, the reader fails at once rather than end the reply on it, and lets the lock go
        try std.testing.expect(box.oom);
        try std.testing.expectError(error.OutOfMemory, box.sound(0, false));
        try std.testing.expect(box.mutex.tryLock());
        box.mutex.unlock(box.io);
    } else return error.TestUnexpectedResult;
    try std.testing.expect(failures >= 3);
}

test "Server recovery: a chunk past the logprob rows that came is refused to a reader of rows alone" {
    var box: Mailbox = .{ .io = std.testing.io, .gpa = std.testing.allocator };
    defer box.deinit();
    send(&box, .{ .logprobs = &.{.{ .token = 7, .logprob = -1 }} });
    send(&box, .{ .tokens = &.{ 7, 8, 9 } });
    box.mutex.lockUncancelable(box.io);
    try box.sound(0, false); // its tokens alone are whole
    try box.sound(1, true); // no chunk there yet
    try std.testing.expectError(error.Failed, box.sound(0, true));
    try std.testing.expect(box.mutex.tryLock());
    box.mutex.unlock(box.io);
}
