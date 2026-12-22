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
            .logprobs => |r| m.rows.appendSlice(m.gpa, r) catch {},
            .prompt_logprobs => |r| m.prompt_rows = m.gpa.dupe(api.LogprobRow, r) catch null,
            .tokens => |t| if (m.tokens.appendSlice(m.gpa, t)) |_| {
                _ = m.unread.fetchAdd(@intCast(t.len), .monotonic); // only tokens the reader will take and count down
                m.chunks.append(m.gpa, m.tokens.items.len) catch {};
            } else |_| {},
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
