//! Idle warm read-back preserves cache states used after enqueue (#10947).
const std = @import("std");
const t = std.testing;
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const admit = @import("lane_host_admit.zig");
const queue = @import("lane_cache_queue.zig");
const warm = @import("lane_host_warm.zig");
const pc = @import("prompt_cache.zig");
const fx = @import("rows_async_fixture.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Request = api.Request;

const kept_at = 64;
const warm_len = 96;

const Sink = struct {
    done: ?api.Reason = null,
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const s: *Sink = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .finished => |f| s.done = f.reason,
            else => {},
        }
    }
};

fn inRam(s: *const pc.Store, tokens: []const u32, at: u32) bool {
    for (s.entries.items) |e| if (!e.expired and e.at == at and std.mem.eql(u32, e.tokens, tokens[0..at])) return true;
    return false;
}

fn onDisk(x: *const fx.Fixture, tokens: []const u32, at: u32) bool {
    for (x.r.states.items) |st| if (st.at == at and std.mem.eql(u32, st.tokens, tokens[0..at])) return true;
    return false;
}

const Case = enum { full, room, stale };

/// A foreground keep: the family stands at `at` on `tokens`, as a finished prompt pass leaves it.
fn foreground(x: *fx.Fixture, tokens: []const u32, at: u32) !void {
    try x.keep(tokens, at);
    try x.settle();
}

fn scenario(case: Case, delayed: bool) !void {
    const gpa = t.allocator;
    const x = try fx.Fixture.keyed(@tagName(case), .evicted, true, 1 << 20, 0, 0, false);
    defer x.close();
    const state = x.s.family.vtable.bytes(x.s.family.ptr, kept_at);
    const ending = x.s.family.vtable.bytes(x.s.family.ptr, warm_len);
    const filled = (if (case == .stale) @as(u64, 3) else 2) * state; // the fresh states push the old one to disk
    x.s.budget = filled;
    const old = fx.prompt(1);
    const a = fx.prompt(2);
    const b = fx.prompt(3);
    const stale = fx.prompt(4);

    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2, .warm_turns = true, .prompt_cache = true });
    defer host.queued.deinit(gpa);
    defer host.admitted.deinit(gpa);
    host.cache = &x.s;

    try foreground(x, &old, kept_at);
    if (case == .stale) try foreground(x, &stale, kept_at);
    const warm_req: Request = .{ .prompt = old[0..warm_len], .max_tokens = 0, .background = true, .history_len = warm_len, .born = kept_at };
    var sink: Sink = .{};
    try host.engine().submit(7, &warm_req, .{ .ctx = &sink, .event = Sink.event });
    const job = host.queued.items[0];
    const enqueued = x.s.clock;
    var live = true;
    defer if (live) {
        for (host.queued.items, 0..) |queued, i| if (queued == job) {
            _ = host.queued.orderedRemove(i);
            break;
        };
        host.remove(job);
        host.finish(job, .failed, "test cleanup");
    };
    var fg_job: LaneHost.Job = .{ .host = &host, .id = 8, .request = &.{ .prompt = &a, .max_tokens = 4 }, .sink = undefined };
    if (!delayed) {
        try host.queued.insert(gpa, 0, &fg_job);
        host.lock();
        _ = admit.pick(&host);
        host.unlock();
        host.queued.clearRetainingCapacity();
    }

    try foreground(x, &a, kept_at); // fresh foreground states, kept after the warm pass queued
    try foreground(x, &b, kept_at);
    try t.expect(!inRam(&x.s, &old, kept_at));
    try t.expect(onDisk(x, &old, kept_at));
    if (case == .room) x.s.budget = 3 * state + ending; // room freed for the read-back state and the warm end
    const evicted = x.s.counts.evicted;
    if (delayed) {
        try t.expectEqual(@as(u64, 1), enqueued);
        host.lock();
        _ = admit.pick(&host);
        host.unlock();
        host.queued.clearRetainingCapacity();
    }

    try host.admitted.append(gpa, job); // idle: the warm pass is admitted and looks up its state
    const l = try queue.lookup(&host, job);
    job.marks = l.marks;
    var borrowed = l.entry;
    defer if (borrowed) |e| x.s.release(e);
    if (delayed and !inRam(&x.s, &a, kept_at)) {
        std.debug.print("enqueue={d}, first-scan={d}, foreground A evicted before warm lookup\n", .{ enqueued, job.cache_clock.? });
    }
    try t.expect(inRam(&x.s, &a, kept_at));
    try t.expect(inRam(&x.s, &b, kept_at));
    switch (case) {
        .full => try t.expectEqual(@as(?*pc.Entry, null), l.entry), // read back only by evicting a fresh state
        .room, .stale => try t.expectEqual(@as(u32, kept_at), l.entry.?.at),
    }
    try t.expectEqual(case == .stale, !inRam(&x.s, &stale, kept_at) and evicted + 1 == x.s.counts.evicted);
    if (case != .stale) try t.expectEqual(evicted, x.s.counts.evicted);
    if (borrowed) |e| x.s.release(e);
    borrowed = null;
    if (delayed) try t.expectEqual(enqueued, job.cache_clock.?);
    if (case == .stale) {
        host.remove(job);
        host.finish(job, .length, "");
        live = false;
        return;
    }

    var arena: std.heap.ArenaAllocator = .init(gpa); // The unstarted job borrows this stream storage.
    defer arena.deinit();
    job.stream = try lanes.Stream.init(arena.allocator(), .{ .id = "warm", .prompt = old[0..warm_len], .max_new = 0 });
    x.f.prompt = &old; // The family reads one token past the end.
    x.f.at = warm_len;
    try t.expect(warm.pass(&host, job, 0));
    live = false;
    try t.expectEqual(api.Reason.length, sink.done.?);
    try t.expect(inRam(&x.s, &a, kept_at));
    try t.expect(inRam(&x.s, &b, kept_at));
    try t.expectEqual(evicted, x.s.counts.evicted);
    try t.expectEqual(case == .room, inRam(&x.s, &old, warm_len));
}

test "idle-only warm: a warm pass read back from disk keeps fresher foreground states resident (#10947)" {
    try scenario(.full, false);
}

test "idle-only warm: with room free, a warm pass reads its state back and keeps its end, evicting nothing (#10947)" {
    try scenario(.room, false);
}

test "idle-only warm: a warm pass may still evict a state older than its queueing (#10947)" {
    try scenario(.stale, false);
}

test "idle-only warm: submit protects foreground keeps before the first admission scan (#10947 v2)" {
    try scenario(.full, true);
}
