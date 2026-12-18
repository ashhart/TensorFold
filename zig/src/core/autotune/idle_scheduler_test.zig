//! Deterministic scheduling, interruption, refusal, persistence and concurrent admission controls.

const std = @import("std");
const t = std.testing;
const gov = @import("governor.zig");
const store = @import("profile.zig");
const fx = @import("autotune_test.zig");
const Config = @import("knobs.zig").CandidateConfig;
const a = t.allocator;
const policy: gov.Policy = .{ .warmup_steps = 0, .measured_steps = 2 };
const budget: gov.Budget = .{ .cooldown_ns = 1 };
const Drift = enum { none, logit, token, nan };

pub const Fake = struct {
    signals: gov.Signals = .{},
    time: u64 = 100,
    realtime: bool = false,
    starts: usize = 0,
    polls: usize = 0,
    cancels: usize = 0,
    active: bool = false,
    pending: bool = false,
    arrive_start: bool = false,
    arrive_poll: bool = false,
    fail_start: bool = false,
    fail_poll: bool = false,
    config: Config = Config.canonical,
    work: gov.Work = .measure,
    drift: Drift = .none,
    words: [fx.ref_logits.len]u32 = undefined,
    tokens: [fx.ref_tokens.len]u32 = undefined,
    seen: [256]Config = undefined,
    seen_len: usize = 0,
    checks: usize = 0,
    stop_at: ?usize = null,
    said_yield: bool = false,
    wasted: usize = 0,
    arrive_check: ?usize = null,
    check_ns: u64 = 0,
    callback_ns: u64 = 0,
    last_bound: u64 = 0,
    bound_time: u64 = 0,

    const vtable: gov.TrialRunner.VTable = .{ .should_yield = shouldYield, .start = start, .poll = poll, .cancel = cancel };

    pub fn runner(self: *Fake) gov.TrialRunner {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub fn clock(self: *Fake) gov.Clock {
        return .{ .ptr = self, .now_ns = now };
    }

    fn of(ptr: *anyopaque) *Fake {
        return @ptrCast(@alignCast(ptr));
    }

    fn now(ptr: *anyopaque) u64 {
        const self = of(ptr);
        return if (self.realtime) @intCast(std.Io.Clock.awake.now(t.io).toNanoseconds()) else self.time;
    }

    fn shouldYield(ptr: *anyopaque) bool {
        const self = of(ptr);
        defer self.checks += 1;
        self.time += self.check_ns;
        if (self.arrive_check == self.checks) self.signals.requestBegin() catch {};
        if (self.stop_at) |at| if (self.checks >= at) {
            self.said_yield = true;
        };
        return self.said_yield;
    }

    fn start(ptr: *anyopaque, cfg: Config, work: gov.Work, bound: u64) gov.TrialError!void {
        const self = of(ptr);
        std.debug.assert(bound > 0 and bound <= gov.callback_budget_ns and !self.active);
        self.wasted += @intFromBool(self.said_yield or self.signals.active_requests.load(.acquire) != 0);
        self.starts += 1;
        self.config = cfg;
        self.work = work;
        self.active = true;
        self.last_bound = bound;
        self.bound_time = self.time;
        self.time += self.callback_ns;
        if (self.arrive_start) self.signals.requestBegin() catch {};
        if (self.fail_start) return error.TrialFailed;
    }

    fn poll(ptr: *anyopaque, bound: u64) gov.TrialError!gov.Step {
        const self = of(ptr);
        std.debug.assert(bound > 0 and bound <= gov.callback_budget_ns and self.active);
        self.wasted += @intFromBool(self.said_yield or self.signals.active_requests.load(.acquire) != 0);
        self.polls += 1;
        self.last_bound = bound;
        self.bound_time = self.time;
        self.time += self.callback_ns;
        if (self.arrive_poll) {
            self.signals.requestBegin() catch {};
            return .pending;
        }
        if (self.fail_poll) return error.TrialFailed;
        if (self.pending) return .pending;
        if (self.work == .warmup) return .warmed;
        self.tokens = fx.ref_tokens;
        self.words = fx.refWords();
        self.seen[self.seen_len] = self.config;
        self.seen_len += 1;
        var ns: u64 = 100_000;
        if (!self.config.eql(Config.canonical)) {
            ns = if (self.config.eql(fx.fast300)) 97_000 else 98_500;
            switch (self.drift) {
                .none => {},
                .logit => self.words[3] ^= 1,
                .token => self.tokens[0] ^= 1,
                .nan => self.words[0] = 0x7fc0_0000,
            }
        }
        return .{ .measured = .{ .latency_ns = ns, .tokens = &self.tokens, .logits = .{ .f32 = &self.words } } };
    }

    fn cancel(ptr: *anyopaque) void {
        const self = of(ptr);
        std.debug.assert(self.active);
        self.active = false;
        self.cancels += 1;
    }

    pub fn scheduler(self: *Fake, p: *store.Profile, list: []const Config) !gov.Scheduler {
        return gov.Scheduler.init(a, p, &self.signals, self.runner(), self.clock(), .cuda, .mixed, list, policy, budget);
    }
};

pub fn drive(s: *gov.Scheduler, f: *Fake) !void {
    for (0..2000) |_| {
        f.time = @max(f.time, s.ready_at);
        const state = try s.tick();
        if (state == .completed or state == .exhausted) return;
    }
    return error.DidNotFinish;
}

test "busy admission refuses before allocation or any trial and resumes with zero wasted steps" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{};
    var fail = t.FailingAllocator.init(a, .{ .fail_index = 0 });
    try f.signals.requestBegin();
    try t.expectError(error.Busy, gov.Scheduler.init(fail.allocator(), &p, &f.signals, f.runner(), f.clock(), .cuda, .mixed, &.{fx.fast150}, policy, budget));
    try t.expect(!fail.has_induced_failure and f.starts == 0);
    try f.signals.requestEnd();
    var s = try f.scheduler(&p, &.{fx.fast150});
    try f.signals.requestBegin();
    try t.expectEqual(.active, try s.tick());
    try t.expectEqual(@as(usize, 0), f.starts + f.polls);
    try f.signals.requestEnd();
    try drive(&s, &f);
    try t.expect(p.winnerFor(.mixed).?.sealed());
    try t.expectEqual(@as(usize, 0), f.wasted);
}

test "every cooperative checkpoint yields without work afterward and retries the interrupted candidate" {
    var baseline = store.Profile.init(try fx.storeKey());
    defer baseline.deinit(a);
    var probe: Fake = .{};
    var complete = try probe.scheduler(&baseline, &.{fx.fast150});
    try drive(&complete, &probe);
    for (0..probe.checks) |at| {
        var p = store.Profile.init(baseline.key);
        defer p.deinit(a);
        var f: Fake = .{};
        var s = try f.scheduler(&p, &.{fx.fast150});
        f.stop_at = f.checks + at;
        for (0..1000) |_| {
            f.time = @max(f.time, s.ready_at);
            const state = try s.tick();
            if (state == .yielding or state == .active or state == .completed) break;
        }
        try t.expectEqual(@as(usize, 0), f.wasted);
        try t.expect(!f.active and !p.isBlacklisted(try fx.fast150.id()));
        f.stop_at = null;
        f.said_yield = false;
        try drive(&s, &f);
        try t.expect(p.winnerFor(.mixed).?.sealed());
    }
}

test "arrival inside start or poll cancels immediately without blacklisting" {
    for ([_]bool{ true, false }) |during_start| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Fake = .{};
        var s = try f.scheduler(&p, &.{fx.fast150});
        f.arrive_start = during_start;
        f.arrive_poll = !during_start;
        if (during_start) {
            try t.expectEqual(.yielding, try s.tick());
            try t.expectEqual(@as(usize, 0), f.polls);
        } else {
            _ = try s.tick();
            try t.expectEqual(.yielding, try s.tick());
        }
        try t.expect(!f.active and s.measured == 0 and p.blacklisted.items.len == 0);
        const starts = f.starts;
        _ = try s.tick();
        try t.expectEqual(starts, f.starts);
        try f.signals.requestBegin();
        try f.signals.requestEnd();
        f.arrive_start = false;
        f.arrive_poll = false;
        try drive(&s, &f);
        try t.expectEqual(@as(usize, 0), f.wasted);
    }
}

test "one bit logit or token drift and nonfinite outputs permanently reject a faster candidate" {
    for ([_]Drift{ .logit, .token, .nan }) |drift| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Fake = .{ .drift = drift };
        var s = try f.scheduler(&p, &.{fx.fast300});
        try drive(&s, &f);
        try t.expectEqual(@as(u32, 1), s.counts.blacklisted);
        try t.expectEqual(@as(u32, 0), s.counts.promoted);
        try t.expect(p.isBlacklisted(try fx.fast300.id()));
        try t.expectEqual(null, p.winnerFor(.mixed));
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const destination = fx.tmpStore(&tmp);
        try s.checkpoint(destination);
        var loaded = (try destination.load(a, p.key)).hit;
        defer loaded.deinit(a);
        var retry: Fake = .{};
        var again = try retry.scheduler(&loaded, &.{fx.fast300});
        try drive(&again, &retry);
        try t.expectEqual(@as(usize, 0), retry.starts);
        try t.expect(loaded.isBlacklisted(try fx.fast300.id()));
    }
}

test "registry order is deterministic deduplicated and never replaces a faster stored winner" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{};
    var foreign = fx.fast300;
    foreign.domain = .json;
    var s = try f.scheduler(&p, &.{ fx.fast150, fx.fast300, fx.fast150, foreign, Config.canonical });
    try drive(&s, &f);
    try t.expectEqual(@as(u32, 2), s.counts.tested);
    try t.expect(p.winnerFor(.mixed).?.id.eql(try fx.fast300.id()));
    try t.expect((try s.registry[0].id()).raw < (try s.registry[1].id()).raw);
    var slower: Fake = .{};
    var retry = try slower.scheduler(&p, &.{fx.fast150});
    try drive(&retry, &slower);
    try t.expectEqual(@as(u32, 0), retry.counts.promoted);
    try t.expectEqual(@as(u32, 300), p.winnerFor(.mixed).?.gain_bps);
}

test "trial count wall deadline timeout thermal guard cooldown and clock overflow fail closed" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{};
    var s = try f.scheduler(&p, &.{fx.fast150});
    s.budget.max_trials = 1;
    try drive(&s, &f);
    try t.expectEqual(.exhausted, s.state);
    try t.expectEqual(@as(usize, 1), f.starts);
    try t.expectEqual(null, p.winnerFor(.mixed));
    var timed = try f.scheduler(&p, &.{fx.fast150});
    f.pending = true;
    _ = try timed.tick();
    f.time += timed.budget.trial_ns;
    const polls = f.polls;
    try t.expectEqual(.cooldown, try timed.tick());
    try t.expectEqual(polls, f.polls);
    try t.expect(!f.active and timed.measured == 0);
    const starts = f.starts;
    _ = try timed.tick();
    try t.expectEqual(starts, f.starts);
    f.time = timed.ready_at;
    f.signals.thermal_blocked.store(true, .release);
    try t.expectEqual(.cooldown, try timed.tick());
    f.signals.thermal_blocked.store(false, .release);
    f.time = timed.deadline;
    try t.expectEqual(.exhausted, try timed.tick());
    try t.expectEqual(@as(usize, 0), p.blacklisted.items.len);
    f.time = std.math.maxInt(u64);
    try t.expectError(error.ClockOverflow, f.scheduler(&p, &.{fx.fast150}));
    f.time = 100;
    var rollback = try f.scheduler(&p, &.{fx.fast150});
    _ = try rollback.tick();
    f.time = 99;
    try t.expectError(error.ClockRegression, rollback.tick());
    try t.expect(!f.active and rollback.state == .failed);
}

test "invalid budgets refuse before allocation including zero overflow and out of bound values" {
    const invalid = [_]gov.Budget{
        .{ .max_trials = 0 },                 .{ .max_trials = std.math.maxInt(u32) },  .{ .wall_ns = 0 },
        .{ .wall_ns = std.math.maxInt(u64) }, .{ .trial_ns = 0 },                       .{ .trial_ns = 1_000_001 },
        .{ .cooldown_ns = 0 },                .{ .cooldown_ns = std.math.maxInt(u64) }, .{ .wall_ns = 1 },
    };
    for (invalid) |bad| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Fake = .{};
        var fail = t.FailingAllocator.init(a, .{ .fail_index = 0 });
        try t.expectError(error.BadBudget, gov.Scheduler.init(fail.allocator(), &p, &f.signals, f.runner(), f.clock(), .cuda, .mixed, &.{fx.fast150}, policy, bad));
        try t.expect(!fail.has_induced_failure and f.starts == 0);
    }
}

test "allocation failures preserve disk profile and checkpoint retries atomically" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const destination = fx.tmpStore(&tmp);
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    try destination.save(a, &p);
    var f: Fake = .{};
    var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
    try t.expectError(error.OutOfMemory, gov.Scheduler.init(fail.allocator(), &p, &f.signals, f.runner(), f.clock(), .cuda, .mixed, &.{fx.fast150}, policy, budget));
    try t.expectEqual(@as(usize, 0), f.starts);
    var s = try f.scheduler(&p, &.{fx.fast150});
    s.allocator = fail.allocator();
    fail.has_induced_failure = false;
    try drive(&s, &f);
    try t.expect(!fail.has_induced_failure);
    try t.expectError(error.OutOfMemory, s.checkpoint(destination));
    try t.expect(s.dirty);
    var old = (try destination.load(a, p.key)).hit;
    defer old.deinit(a);
    try t.expectEqual(null, old.winnerFor(.mixed));
    s.allocator = a;
    try s.checkpoint(destination);
    try t.expect(!s.dirty);
    var loaded = (try destination.load(a, p.key)).hit;
    defer loaded.deinit(a);
    try t.expect(loaded.winnerFor(.mixed).?.sealed());
    try t.expectEqual(@as(u32, 150), loaded.winnerFor(.mixed).?.gain_bps);
}

test "runner failures stop quiescent without rejecting the candidate and profile mutation refuses" {
    for ([_]bool{ true, false }) |start_fails| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Fake = .{ .fail_start = start_fails, .fail_poll = !start_fails };
        var s = try f.scheduler(&p, &.{fx.fast150});
        if (!start_fails) _ = try s.tick();
        try t.expectError(error.TrialFailed, s.tick());
        try t.expect(!f.active and s.state == .failed and p.blacklisted.items.len == 0);
    }
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{};
    var s = try f.scheduler(&p, &.{fx.fast150});
    p.key.model[0] = if (p.key.model[0] == 'a') 'b' else 'a';
    try t.expectError(error.ProfileChanged, s.tick());
    try t.expectEqual(@as(usize, 0), f.starts);
}

test "a request that begins and ends on another thread still invalidates partial timing" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{};
    var s = try f.scheduler(&p, &.{fx.fast150});
    _ = try s.tick();
    const Worker = struct {
        fn run(signals: *gov.Signals) void {
            signals.requestBegin() catch unreachable;
            signals.requestEnd() catch unreachable;
        }
    };
    const thread = try std.Thread.spawn(.{}, Worker.run, .{&f.signals});
    thread.join();
    try t.expectEqual(.yielding, try s.tick());
    try t.expectEqual(@as(usize, 0), f.polls);
    try t.expect(!f.active and s.measured == 0 and p.blacklisted.items.len == 0);
    try drive(&s, &f);
    try t.expect(p.winnerFor(.mixed).?.sealed());
    try t.expectError(error.NoRequest, f.signals.requestEnd());
    f.signals.active_requests.store(std.math.maxInt(u32), .release);
    try t.expectError(error.SignalOverflow, f.signals.requestBegin());
}

test "interrupted candidate discards partial samples while completed candidates remain tried" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{};
    var s = try f.scheduler(&p, &.{ fx.fast150, fx.fast300 });
    for (0..100) |_| {
        f.time = @max(f.time, s.ready_at);
        _ = try s.tick();
        if (s.cursor == 1 and s.measured == 1) break;
    }
    try t.expectEqual(@as(usize, 1), s.cursor);
    try t.expectEqual(@as(u8, 1), s.measured);
    const tried = s.registry[0];
    const cursor = s.cursor;
    try f.signals.requestBegin();
    try f.signals.requestEnd();
    try t.expectEqual(.yielding, try s.tick());
    try t.expectEqual(@as(u8, 0), s.measured);
    try t.expectEqual(cursor, s.cursor);
    const before = f.seen_len;
    try drive(&s, &f);
    for (f.seen[before..f.seen_len]) |cfg| try t.expect(!cfg.eql(tried));
    try t.expectEqual(@as(u32, 2), s.counts.tested);
    try t.expectEqual(@as(usize, 0), p.blacklisted.items.len);
}

test "warmups honor admission and thermal cooldown recovery before further work" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{};
    var s = try gov.Scheduler.init(a, &p, &f.signals, f.runner(), f.clock(), .cuda, .mixed, &.{fx.fast150}, .{
        .warmup_steps = 2,
        .measured_steps = 1,
    }, budget);
    _ = try s.tick();
    _ = try s.tick();
    try t.expectEqual(@as(u8, 1), s.warmups);
    _ = try s.tick();
    f.signals.thermal_blocked.store(true, .release);
    try t.expectEqual(.cooldown, try s.tick());
    try t.expect(!f.active and s.warmups == 0);
    f.signals.thermal_blocked.store(false, .release);
    const starts = f.starts;
    try t.expectEqual(.cooldown, try s.tick());
    try t.expectEqual(starts, f.starts);
    try drive(&s, &f);
    try t.expect(p.winnerFor(.mixed).?.sealed());
    try t.expectEqual(@as(usize, 0), f.wasted);
}

test "all preparation allocations fail cleanly and drift rejection allocates nothing" {
    for (0..2) |index| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Fake = .{};
        var fail = t.FailingAllocator.init(a, .{ .fail_index = index, .resize_fail_index = 0 });
        try t.expectError(error.OutOfMemory, gov.Scheduler.init(fail.allocator(), &p, &f.signals, f.runner(), f.clock(), .cuda, .mixed, &.{fx.fast150}, policy, budget));
        try t.expect(fail.has_induced_failure and f.starts == 0);
    }
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{ .drift = .logit };
    var s = try f.scheduler(&p, &.{fx.fast150});
    var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
    s.allocator = fail.allocator();
    try drive(&s, &f);
    try t.expect(!fail.has_induced_failure and p.isBlacklisted(try fx.fast150.id()));
}

test "checkpoint refuses busy admission before allocating and stop cancels pending work" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Fake = .{ .pending = true };
    var s = try f.scheduler(&p, &.{fx.fast150});
    _ = try s.tick();
    try t.expectError(error.Busy, s.checkpoint(fx.tmpStore(&tmp)));
    try s.stop();
    try t.expect(!f.active and s.state == .completed);
    try f.signals.requestBegin();
    try t.expectError(error.Busy, s.checkpoint(fx.tmpStore(&tmp)));
    try f.signals.requestEnd();
}

test "scheduler arrival inside either callback returns quiescent below two milliseconds" {
    var worst: u64 = 0;
    for ([_]bool{ true, false }) |during_start| for (0..16) |_| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Fake = .{ .realtime = true };
        var s = try f.scheduler(&p, &.{fx.fast150});
        if (!during_start) _ = try s.tick();
        f.arrive_start = during_start;
        f.arrive_poll = !during_start;
        const before = Fake.now(&f);
        try t.expectEqual(.yielding, try s.tick());
        const elapsed = Fake.now(&f) - before;
        worst = @max(worst, elapsed);
        try t.expect(elapsed < 2 * std.time.ns_per_ms and !f.active and f.wasted == 0);
    };
    std.debug.print("\nidle scheduler: 32 callback arrivals; worst tick return {d} ns\n", .{worst});
}
