//! Actual LaneHost queues, rounds, constraints and external drafts under deterministic backend-call injections.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const policy = @import("structured_fuzz_policy.zig");
const Oracle = @import("structured_fuzz_oracle.zig").Oracle;
const a = std.testing.allocator;
const io = std.testing.io;
const be = lanes.backend;
pub const count = 8;
pub const Case = struct { request: api.Request, oracle: Oracle };

pub const Result = struct {
    tokens: [count][]u32,
    reasons: [count]api.Reason,
    drafted: u64 = 0,
    accepted: u64 = 0,
    constrained_accepted: u64 = 0,
    holds: u32,
    held_reads: u32,
    mixed: usize,
    arrivals_in_verify: usize,
    cancel_in_verify: usize,
    continued_after_end: usize,
    injected: ?u32,
    admissions: u64,
    by_kind_accepted: [4]u64 = @splat(0),
    by_kind_attempted: [4]usize,
    constrained_to_plain: usize,
    plain_to_constrained: usize,
    injected_current_proposal: bool,
    pub fn deinit(r: Result) void {
        for (r.tokens) |tokens| a.free(tokens);
    }
};

const Box = struct {
    run: *Run = undefined,
    index: usize = 0,
    tokens: std.ArrayList(u32) = .empty,
    done: std.atomic.Value(bool) = .init(false),
    ends: usize = 0,
    late: bool = false,
    bad_prefix: bool = false,
    reason: api.Reason = .failed,
    drafted: u64 = 0,
    accepted: u64 = 0,

    fn event(ptr: *anyopaque, id: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ptr));
        if (b.ends != 0) b.late = true;
        if (id != b.index + 1) b.late = true;
        switch (e.*) {
            .tokens => |tokens| {
                b.tokens.appendSlice(a, tokens) catch @panic("test allocation failed");
                b.run.cases[b.index].oracle.prefix(b.tokens.items, false) catch {
                    b.bad_prefix = true;
                };
                if (!b.run.drafts and b.index == 2 and !b.run.cancelled and b.run.cancel_at > 0 and b.tokens.items.len >= b.run.cancel_at) {
                    b.run.cancelled = true;
                    b.run.engine.cancel(3);
                }
            },
            .finished => |end| {
                b.reason = end.reason;
                b.drafted = end.stats.drafted;
                b.accepted = end.stats.accepted;
                b.ends += 1;
                b.done.store(true, .release);
            },
            else => {},
        }
    }
};

const Run = struct {
    engine: api.Engine,
    cases: *const [count]Case,
    requests: *[count]api.Request,
    boxes: *[count]Box,
    drafts: bool,
    seed: u64,
    cancel_at: usize,
    fault: bool,
    joined: bool = false,
    cancelled: bool = false,
    mixed: usize = 0,
    arrivals: usize = 0,
    cancels: usize = 0,
    continued: usize = 0,
    injected: ?u32 = null,
    peak: usize = 0,
    host: *api.LaneHost,
    core: *lanes.Engine,
    attempted: [4]usize = @splat(0),
    offered: [count][8]u32 = undefined,
    offered_len: [count]usize = @splat(0),
    offered_step: [count]u64 = @splat(0),
    injected_current_proposal: bool = false,
    slots: [6]?*lanes.Stream = @splat(null),
    previous: [6]?bool = @splat(null),
    previous_request: [6]usize = @splat(0),
    constrained_to_plain: usize = 0,
    plain_to_constrained: usize = 0,

    fn send(r: *Run, i: usize) !void {
        try r.engine.submit(@intCast(i + 1), &r.requests[i], .{ .ctx = &r.boxes[i], .event = Box.event });
    }
    fn take(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const r: *Run = @ptrCast(@alignCast(ptr));
        const constrained = s.grammar != null;
        var free_slot: ?usize = null;
        for (r.slots[0..r.host.info_.lanes], 0..) |slot, i| if (slot == null) {
            if (free_slot == null) free_slot = i;
            if (r.previous[i] != null and r.previous[i].? != constrained) {
                free_slot = i;
                break;
            }
        };
        const i = free_slot orelse return error.LaneMemory;
        const request = s.prompt()[0] - 10;
        if (r.previous[i]) |before| {
            r.constrained_to_plain += @intFromBool(before and !constrained);
            r.plain_to_constrained += @intFromBool(!before and constrained);
            if (before != constrained) std.debug.print("STRUCTURED_SLOT slot={d} previous_request={d} next_request={d} constrained_before={} constrained_after={}\n", .{ i, r.previous_request[i] + 1, request + 1, before, constrained });
        }
        r.slots[i] = s;
        r.previous[i] = constrained;
        r.previous_request[i] = request;
    }
    fn give(ptr: *anyopaque, s: *lanes.Stream) void {
        const r: *Run = @ptrCast(@alignCast(ptr));
        for (&r.slots) |*slot| if (slot.* == s) {
            slot.* = null;
            return;
        };
        @panic("released a backend slot twice");
    }
};

var current: ?*Run = null;
var underlying: *const be.Backend.VTable = undefined;
var head_table: *const lanes.drafter.Drafter.VTable = undefined;

pub fn kindIndex(kind: @FieldType(Oracle, "kind")) usize {
    return switch (kind) {
        .grammar => 0,
        .schema => 1,
        .tool => 2,
        .plain => 3,
    };
}

const Spy = struct {
    fn hold(ptr: *anyopaque, items: []const lanes.drafter.Hold) anyerror!void {
        try head_table.hold(ptr, items);
        const head: *lanes.drafted_fixture.FakeDrafter = @ptrCast(@alignCast(ptr));
        const r = current.?;
        for (items) |it| {
            const lane = head.lanes.getPtr(it.stream).?;
            const index = it.stream.prompt()[0] - 10;
            r.attempted[kindIndex(r.cases[index].oracle.kind)] += lane.held.items.len;
            if (r.fault and r.injected != null and index == 1) continue;
            const constraint = it.stream.grammar orelse continue;
            if (lane.held.items.len == 0) continue;
            var matcher: policy.State = @as(*policy.State, @ptrCast(@alignCast(constraint.rules.ptr))).*;
            const committed = matcher.len + @intFromBool(matcher.done);
            const position = it.position - it.stream.prompt_len;
            if (committed + 1 == position) {
                // The first hold precedes the pending token's commit; later holds see that commit already.
                if (!matcher.permits(it.pending)) return error.InvalidFixturePending;
                if (it.pending == 96) matcher.done = true else matcher.len += 1;
            } else if (committed != position) return error.FixtureGrammarPosition;
            var guess: std.ArrayList(u32) = .empty;
            defer guess.deinit(a);
            try guess.appendSlice(a, lane.history.items);
            try guess.append(a, it.pending);
            const wanted = lanes.fake.next(guess.items, it.stream.sampling, it.position);
            const valid: u32 = for (0..lanes.fake.vocab) |offset| {
                const token: u32 = @intCast((wanted + offset) % lanes.fake.vocab);
                if (matcher.permits(token)) break token;
            } else return error.NoFixtureContinuation;
            lane.held.items[0] = valid;
            // The first proposal predicts the fake target's masked continuation; the next deliberately disagrees.
            if (lane.held.items.len > 1) @memset(lane.held.items[1..], 94);
        }
    }
    fn held(ptr: *anyopaque, streams: []const *lanes.Stream, out: []const []u32) anyerror!void {
        try head_table.held(ptr, streams, out);
        const r = current.?;
        for (streams, out) |s, tokens| {
            const index = s.prompt()[0] - 10;
            if (tokens.len > r.offered[index].len) return error.TooManyFixtureDrafts;
            @memcpy(r.offered[index][0..tokens.len], tokens);
            r.offered_len[index] = tokens.len;
            r.offered_step[index] = r.core.steps;
        }
    }
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const r = current.?;
        const target: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        r.peak = @max(r.peak, target.lanes.count());
        var constrained = false;
        var free = false;
        for (windows) |w| {
            constrained = constrained or w.stream.grammar != null;
            free = free or w.stream.grammar == null;
        }
        r.mixed += @intFromBool(constrained and free);
        r.continued += @intFromBool(r.boxes[0].done.load(.acquire) and windows.len > 0);
        if (!r.joined) {
            r.joined = true;
            for (4..count) |i| try r.send(i);
            r.arrivals += count - 4;
        }
        if (r.drafts and !r.fault and !r.cancelled) for (windows) |w| {
            if (w.stream.prompt()[0] == 12 and w.stream.emitted().len >= 3 + r.seed % 4) {
                r.cancelled = true;
                r.engine.cancel(3);
                r.cancels += 1;
                break;
            }
        };
        try underlying.verify(ptr, windows, out);
        if (r.fault and r.injected == null) for (windows, out) |w, o| {
            if (w.stream.prompt()[0] != 11 or !w.stream.drafts) continue;
            const c = w.stream.grammar orelse continue;
            const m: *policy.State = @ptrCast(@alignCast(c.rules.ptr));
            const rejected = m.policy.rejects.load(.monotonic);
            const token = m.policy.last_rejected.load(.monotonic);
            const index = w.stream.prompt()[0] - 10;
            const same_window = r.offered_step[index] == r.core.steps and
                std.mem.indexOfScalar(u32, r.offered[index][0..r.offered_len[index]], token) != null;
            if (rejected == 0 or token != 94 or m.permits(token) or !same_window) continue;
            const probe = try a.alloc(u32, w.stream.emitted().len + 1);
            defer a.free(probe);
            @memcpy(probe[0..w.stream.emitted().len], w.stream.emitted());
            probe[probe.len - 1] = token;
            try std.testing.expectError(error.GrammarPrefixViolation, r.cases[index].oracle.prefix(probe, false));
            o.sampled[0] = token;
            r.injected = token;
            r.injected_current_proposal = true;
            std.debug.print("STRUCTURED_INVALID_DRAFT token={d} rejections={d} request=2 current_window=true offered={d} independent_oracle_rejects=true echoed_as_target_pick=true\n", .{ token, rejected, r.offered_len[index] });
            break;
        };
    }
};

pub fn run(cases: *const [count]Case, seed: u64, depth: u32, drafts: bool, cancel_at: usize, fault: bool) !Result {
    var target: lanes.fake.Fake = .{ .gpa = a, .prefill_chunks = if (seed % 2 == 0) 2 else 0 };
    defer target.deinit();
    var table = target.backend().vtable.*;
    underlying = target.backend().vtable;
    table.verify = Spy.verify;
    if (seed % 2 == 0) table.prefill_step = target.stepped().vtable.prefill_step;
    var tb = target.backend();
    tb.vtable = &table;
    var head: lanes.drafted_fixture.FakeDrafter = .{ .facts_ = .{ .depth = depth, .step_ms = 0.05, .batched = true } };
    defer head.deinit();
    var hd = head.drafter();
    head_table = hd.vtable;
    var hv = hd.vtable.*;
    hv.hold = Spy.hold;
    hv.held = Spy.held;
    hd.vtable = &hv;
    var wrapped = try lanes.drafted.Drafted.init(a, tb, hd);
    defer wrapped.deinit();
    var model = lanes.drafted_fixture.base();
    model.copy_drafts = false;
    model.max_streams = 6;
    var cfg = try lanes.Config.init(a, wrapped.facts(model), 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, wrapped.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .lanes = 4 + @as(u32, @intCast(seed % 2)), .structures = true });
    host.srpt = .{};
    host.prefix = .{ .ns = 0 };
    host.share = .{};
    var requests: [count]api.Request = undefined;
    for (&requests, cases) |*q, c| {
        q.* = c.request;
        q.drafts = drafts;
    }
    var boxes: [count]Box = @splat(.{});
    defer for (&boxes) |*b| b.tokens.deinit(a);
    var r: Run = .{ .engine = host.engine(), .cases = cases, .requests = &requests, .boxes = &boxes, .drafts = drafts, .seed = seed, .cancel_at = cancel_at, .fault = fault, .host = &host, .core = &core };
    target.reserve = .{ .ctx = &r, .take = Run.take, .give = Run.give };
    for (&boxes, 0..) |*b, i| b.* = .{ .run = &r, .index = i };
    current = &r;
    defer current = null;
    for (0..4) |i| try r.send(i);
    try host.start();
    var running = true;
    defer if (running) host.stop();
    const began = std.Io.Clock.awake.now(io).toNanoseconds();
    while (true) {
        var done: usize = 0;
        for (&boxes) |*b| done += @intFromBool(b.done.load(.acquire));
        if (done == count) break;
        if (std.Io.Clock.awake.now(io).toNanoseconds() - began > 10 * std.time.ns_per_s) return error.StructuredScheduleStalled;
        std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    }
    host.stop();
    running = false;
    var result: Result = .{ .tokens = undefined, .reasons = undefined, .holds = head.holds, .held_reads = head.helds, .mixed = r.mixed, .arrivals_in_verify = r.arrivals, .cancel_in_verify = r.cancels, .continued_after_end = r.continued, .injected = r.injected, .admissions = host.admissions, .by_kind_attempted = r.attempted, .constrained_to_plain = r.constrained_to_plain, .plain_to_constrained = r.plain_to_constrained, .injected_current_proposal = r.injected_current_proposal };
    var made: usize = 0;
    errdefer for (result.tokens[0..made]) |tokens| a.free(tokens);
    for (&boxes, 0..) |*b, i| if (b.bad_prefix) {
        const invalid_emitted = std.mem.indexOfScalar(u32, b.tokens.items, 94) != null;
        std.debug.print("STRUCTURED_PREFIX_VIOLATION request={d} invalid94_emitted={}\n", .{ i + 1, invalid_emitted });
        return error.GrammarPrefixViolation;
    };
    for (&boxes, &result.tokens, &result.reasons, cases, 0..) |*b, *tokens, *reason, c, i| {
        if (b.ends != 1 or b.late) return error.StructuredFinishOwnership;
        if (b.reason == .failed and !(fault and i == 1 and r.injected != null)) return error.StructuredRequestFailed;
        if (b.reason != .failed) try c.oracle.prefix(b.tokens.items, b.reason == .stop);
        tokens.* = try a.dupe(u32, b.tokens.items);
        made += 1;
        reason.* = b.reason;
        result.drafted += b.drafted;
        result.accepted += b.accepted;
        result.by_kind_accepted[kindIndex(c.oracle.kind)] += b.accepted;
        if (c.oracle.kind != .plain) result.constrained_accepted += b.accepted;
    }
    try std.testing.expect(r.peak <= host.info_.lanes);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
    try std.testing.expectEqual(@as(usize, 0), wrapped.lanes.count());
    try std.testing.expectEqual(@as(usize, 0), head.lanes.count());
    for (r.slots) |slot| try std.testing.expect(slot == null);
    return result;
}
