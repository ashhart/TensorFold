//! Host tests for the idle governor: promotion, drift blacklisting, yield preemption and allocation failures.

const std = @import("std");
const testing = std.testing;
const knobs = @import("knobs.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const gov = @import("governor.zig");
const fx = @import("autotune_test.zig");
const Config = knobs.CandidateConfig;
const ref_tokens = fx.ref_tokens;
const ref_logits = fx.ref_logits;
const refWords = fx.refWords;
const storeKey = fx.storeKey;
const cfg = fx.cfg;
const fast150 = fx.fast150;
const noise50 = fx.noise50;
const edge149 = fx.edge149;
const fast300 = fx.fast300;

const policy: gov.Policy = .{ .warmup_steps = 2, .measured_steps = 3 };

test {
    _ = @import("assignment_regression_test.zig");
    _ = @import("idle_scheduler_test.zig");
    _ = @import("scheduler_regression_test.zig");
    _ = @import("tune_plan_test.zig");
}

const Drift = enum { none, ulp, token, zero_sign, nan, inf };

const Plan = struct { cfg: Config, ns: u64, drift: Drift = .none, from_trial: usize = 0 };

/// A device fake: plan-table latencies, planted drift, and a live request at the `yield_at`-th yield check.
const Fake = struct {
    plans: []const Plan,
    ref_ns: u64 = 100_000,
    yield_at: ?usize = null,
    checks: usize = 0,
    steps: usize = 0,
    steps_after_yield: usize = 0,
    said_yield: bool = false,
    last: ?Config = null,
    trial: usize = 0,
    measured: [256]Config = undefined,
    measured_len: usize = 0,
    tokens: [ref_tokens.len]u32 = undefined,
    words: [ref_logits.len]u32 = undefined,

    active: bool = false,
    work: gov.Work = .warmup,
    config: Config = Config.canonical,

    const vtable: gov.TrialRunner.VTable = .{ .should_yield = shouldYield, .start = start, .poll = poll, .cancel = cancel };

    fn start(ptr: *anyopaque, c: Config, work: gov.Work, budget_ns: u64) gov.TrialError!void {
        std.debug.assert(budget_ns == gov.callback_budget_ns);
        const self = of(ptr);
        self.active = true;
        self.config = c;
        self.work = work;
    }

    fn poll(ptr: *anyopaque, budget_ns: u64) gov.TrialError!gov.Step {
        std.debug.assert(budget_ns == gov.callback_budget_ns);
        const self = of(ptr);
        std.debug.assert(self.active);
        return switch (self.work) {
            .warmup => blk: {
                try warmup(ptr, self.config);
                break :blk .warmed;
            },
            .measure => .{ .measured = try measure(ptr, self.config) },
        };
    }

    fn cancel(ptr: *anyopaque) void {
        of(ptr).active = false;
    }

    fn runner(self: *Fake) gov.TrialRunner {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn of(ptr: *anyopaque) *Fake {
        return @ptrCast(@alignCast(ptr));
    }

    fn shouldYield(ptr: *anyopaque) bool {
        const self = of(ptr);
        defer self.checks += 1;
        if (self.yield_at) |at| if (self.checks >= at) {
            self.said_yield = true;
        };
        return self.said_yield;
    }

    fn step(self: *Fake) void {
        self.steps += 1;
        if (self.said_yield) self.steps_after_yield += 1;
    }

    fn warmup(ptr: *anyopaque, c: Config) gov.TrialError!void {
        const self = of(ptr);
        self.step();
        if (self.last == null or !self.last.?.eql(c)) self.trial = 0;
        self.last = c;
    }

    fn measure(ptr: *anyopaque, c: Config) gov.TrialError!gov.Trial {
        const self = of(ptr);
        self.step();
        if (self.last == null or !self.last.?.eql(c)) self.trial = 0;
        self.last = c;
        defer self.trial += 1;
        self.measured[self.measured_len] = c;
        self.measured_len += 1;
        self.tokens = ref_tokens;
        self.words = refWords();
        var ns = self.ref_ns;
        for (self.plans) |p| if (p.cfg.eql(c)) {
            ns = p.ns;
            if (self.trial >= p.from_trial) switch (p.drift) {
                .none => {},
                .ulp => self.words[3] += 1,
                .token => self.tokens[4] = 12,
                .zero_sign => self.words[1] ^= 0x8000_0000,
                .nan => self.words[6] = 0x7fc0_0000,
                .inf => self.words[6] = 0x7f80_0000,
            };
        };
        return .{ .latency_ns = ns, .tokens = &self.tokens, .logits = .{ .f32 = &self.words } };
    }

    fn timesMeasured(self: *const Fake, c: Config) usize {
        var n: usize = 0;
        for (self.measured[0..self.measured_len]) |m| n += @intFromBool(m.eql(c));
        return n;
    }
};

fn runPlans(a: std.mem.Allocator, f: *Fake, p: *store.Profile, list: []const Config) !gov.Outcome {
    try gov.prepare(a, p, list.len);
    return gov.run(a, f.runner(), p, .cuda, .mixed, list, policy);
}

test "a +1.5% exact candidate is promoted; +0.5% noise and 149 bps are not" {
    try testing.expectEqual(@as(u32, 150), gov.gainBps(100_000, 98_500));
    try testing.expectEqual(@as(u32, 149), gov.gainBps(100_000, 98_501));
    try testing.expectEqual(@as(u32, 0), gov.gainBps(100_000, 100_001));
    try testing.expectEqual(@as(u64, 4), gov.median(&.{ 9, 1, 4, 100, 2 }));
    try testing.expectEqual(@as(u64, std.math.maxInt(u64) - 1), gov.median(&.{ std.math.maxInt(u64), std.math.maxInt(u64) - 1 }));
    const plans = [_]Plan{ .{ .cfg = fast150, .ns = 98_500 }, .{ .cfg = noise50, .ns = 99_500 }, .{ .cfg = edge149, .ns = 98_501 } };
    var p = store.Profile.init(try storeKey());
    defer p.deinit(testing.allocator);
    var quiet = Fake{ .plans = &plans };
    const none = try runPlans(testing.allocator, &quiet, &p, &.{ noise50, edge149 });
    try testing.expectEqual(null, none.completed.promoted);
    try testing.expectEqual(@as(usize, 2), none.completed.measured);
    try testing.expectEqual(@as(usize, 0), p.winners.items.len);
    var f = Fake{ .plans = &plans };
    const out = try runPlans(testing.allocator, &f, &p, &.{ noise50, fast150, edge149 });
    const w = out.completed.promoted.?;
    try testing.expect(w.id.eql(try fast150.id()));
    try testing.expectEqual(@as(u32, 150), w.gain_bps);
    try testing.expect(w.sealed());
    try testing.expectEqual(@as(u64, 100_000), out.completed.reference_median_ns);
    try testing.expect(p.winnerFor(.mixed).?.id.eql(w.id));
    try testing.expectEqual(@as(usize, 4 * policy.measured_steps), f.measured_len);
    var g = Fake{ .plans = &(plans ++ [_]Plan{.{ .cfg = fast300, .ns = 97_000 }}) };
    _ = try runPlans(testing.allocator, &g, &p, &.{ fast300, fast150 });
    try testing.expectEqual(@as(usize, 1), p.winners.items.len);
    try testing.expectEqual(@as(u32, 300), p.winnerFor(.mixed).?.gain_bps);
}

test "planted drift is blacklisted at once, never promoted even when fastest, and never measured again" {
    const ulp = cfg(.c4096, 6, .default);
    const token = cfg(.c4096, 7, .default);
    const zero = cfg(.c4096, 8, .default);
    const nan = cfg(.c4096, 9, .default);
    const inf = cfg(.c4096, 10, .default);
    const plans = [_]Plan{
        .{ .cfg = ulp, .ns = 50_000, .drift = .ulp, .from_trial = 2 }, .{ .cfg = token, .ns = 60_000, .drift = .token },
        .{ .cfg = zero, .ns = 70_000, .drift = .zero_sign },           .{ .cfg = nan, .ns = 60_000, .drift = .nan, .from_trial = 1 },
        .{ .cfg = inf, .ns = 60_000, .drift = .inf },                  .{ .cfg = fast150, .ns = 98_500 },
    };
    const list = [_]Config{ ulp, token, zero, nan, inf, fast150 };
    var p = store.Profile.init(try storeKey());
    defer p.deinit(testing.allocator);
    var f = Fake{ .plans = &plans };
    const out = (try runPlans(testing.allocator, &f, &p, &list)).completed;
    try testing.expectEqual(@as(usize, 5), out.blacklisted);
    try testing.expect(out.promoted.?.id.eql(try fast150.id()));
    try testing.expectEqual(@as(usize, 3), f.timesMeasured(ulp));
    try testing.expectEqual(@as(usize, 1), f.timesMeasured(token));
    const want = [_]gate.ExactnessVerdict{ .logit_bit_mismatch, .token_mismatch, .logit_bit_mismatch, .non_finite, .non_finite };
    for (p.blacklisted.items, want, list[0..5]) |m, v, c| {
        try testing.expectEqual(v, m.verdict);
        try testing.expect(m.id.eql(try c.id()));
    }
    var again = Fake{ .plans = &plans };
    const second = (try runPlans(testing.allocator, &again, &p, &list)).completed;
    try testing.expectEqual(@as(usize, 5), second.skipped);
    for (list[0..5]) |c| try testing.expectEqual(@as(usize, 0), again.timesMeasured(c));
    var w = p.winnerFor(.mixed).?;
    w.id = try ulp.id();
    try testing.expectError(error.Blacklisted, p.promote(testing.allocator, w));
    try p.blacklist(testing.allocator, .{ .id = try fast150.id(), .verdict = .token_mismatch });
    try p.blacklist(testing.allocator, .{ .id = try fast150.id(), .verdict = .non_finite });
    try testing.expectEqual(@as(usize, 6), p.blacklisted.items.len);
    try testing.expectEqual(null, p.winnerFor(.mixed));
}

test "a non-finite or unsteady reference stops the run without touching the profile" {
    var p = store.Profile.init(try storeKey());
    defer p.deinit(testing.allocator);
    const ref = Config.canonical;
    var nan = Fake{ .plans = &.{.{ .cfg = ref, .ns = 1, .drift = .nan }} };
    try testing.expectError(error.ReferenceNonFinite, runPlans(testing.allocator, &nan, &p, &.{fast150}));
    var shaky = Fake{ .plans = &.{.{ .cfg = ref, .ns = 1, .drift = .ulp, .from_trial = 2 }} };
    try testing.expectError(error.ReferenceUnstable, runPlans(testing.allocator, &shaky, &p, &.{fast150}));
    try testing.expectEqual(@as(usize, 0), p.winners.items.len + p.blacklisted.items.len);
    try testing.expectError(error.BadPolicy, gov.run(testing.allocator, nan.runner(), &p, .cuda, .mixed, &.{}, .{ .measured_steps = 0 }));
}

test "skips: other domains, foreign dispatch, the reference itself and invalid configs are never measured" {
    var p = store.Profile.init(try storeKey());
    defer p.deinit(testing.allocator);
    var json = fast150;
    json.domain = .json;
    var bad = fast150;
    bad.concurrency = 0;
    const list = [_]Config{ json, cfg(.c4096, 4, .metal_nax), Config.canonical, bad };
    var f = Fake{ .plans = &.{} };
    const out = (try runPlans(testing.allocator, &f, &p, &list)).completed;
    try testing.expectEqual(@as(usize, 4), out.skipped);
    try testing.expectEqual(@as(usize, policy.measured_steps), f.measured_len);
}

test "shouldYield is checked before every step and a yield anywhere leaves the profile byte-identical" {
    const a = testing.allocator;
    const plans = [_]Plan{ .{ .cfg = fast150, .ns = 98_500 }, .{ .cfg = noise50, .ns = 99_500 } };
    var base = store.Profile.init(try storeKey());
    defer base.deinit(a);
    try base.blacklist(a, .{ .id = try edge149.id(), .verdict = .token_mismatch });
    const before = try base.encode(a);
    defer a.free(before);
    var baseline = Fake{ .plans = &plans };
    var complete = store.Profile.init(base.key);
    defer complete.deinit(a);
    try complete.blacklisted.appendSlice(a, base.blacklisted.items);
    _ = try runPlans(a, &baseline, &complete, &.{ fast150, noise50 });
    const checks = baseline.checks;
    for (0..checks + 1) |at| {
        var p = store.Profile.init(base.key);
        defer p.deinit(a);
        try p.blacklisted.appendSlice(a, base.blacklisted.items);
        var f = Fake{ .plans = &plans, .yield_at = at };
        const out = try runPlans(a, &f, &p, &.{ fast150, noise50 });
        try testing.expectEqual(@as(usize, 0), f.steps_after_yield);
        if (at == checks) {
            try testing.expect(out.completed.promoted != null);
            try testing.expectEqual(baseline.steps, f.steps);
            continue;
        }
        try testing.expect(f.steps >= out.yielded.steps_run);
        try testing.expect(!f.active);
        const after = try p.encode(a);
        defer a.free(after);
        try testing.expectEqualStrings(before, after);
    }
}

fn oomScenario(a: std.mem.Allocator, s: store.ProfileStore) !void {
    const plans = [_]Plan{ .{ .cfg = fast150, .ns = 98_500 }, .{ .cfg = noise50, .ns = 99_500, .drift = .ulp } };
    var p = store.Profile.init(try storeKey());
    defer p.deinit(a);
    var f = Fake{ .plans = &plans };
    const out = try runPlans(a, &f, &p, &.{ noise50, fast150 });
    try testing.expect(out.completed.promoted != null);
    try s.save(a, &p);
    var loaded = switch (try s.load(a, p.key)) {
        .hit => |h| h,
        .miss => return error.UnexpectedMiss,
    };
    defer loaded.deinit(a);
    try testing.expect(loaded.isBlacklisted(try noise50.id()));
}

test "every allocation failure in run, encode, save and load is clean and leak-free" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index, .resize_fail_index = 0 });
        oomScenario(failing.allocator(), fx.tmpStore(&tmp)) catch |e| {
            try testing.expectEqual(error.OutOfMemory, e);
            try testing.expect(failing.has_induced_failure);
            continue;
        };
        try testing.expect(fail_index > 4);
        break;
    }
}

test "zero reference or candidate latency cannot promote a dispatch assignment" {
    for ([_]bool{ false, true }) |reference| {
        var p = store.Profile.init(try storeKey());
        defer p.deinit(testing.allocator);
        var f: Fake = .{ .plans = &.{.{ .cfg = fast300, .ns = 0 }} };
        if (reference) f.ref_ns = 0;
        try gov.prepare(testing.allocator, &p, 1);
        try testing.expectError(error.TrialFailed, gov.run(testing.allocator, f.runner(), &p, .cuda, .mixed, &.{fast300}, .{
            .warmup_steps = 0,
            .measured_steps = 1,
        }));
        try testing.expectEqual(@as(usize, 0), p.winners.items.len);
    }
}
