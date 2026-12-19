//! Bounded trial lifecycle, cancellation inside work, incremental verification and publication regressions.

const std = @import("std");
const t = std.testing;
const gov = @import("governor.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const fx = @import("autotune_test.zig");
const Config = @import("knobs.zig").CandidateConfig;
const a = t.allocator;
const words_count = 8192;
const chunks = words_count / gate.chunk_words;
const total_verify_checks = 3 * chunks + 1;

const Mode = enum { none, start_warmup, poll_warmup, start_measure, poll_measure, scan, tokens, logits, publish, fail };

fn stopIndex(mode: Mode) ?usize {
    return switch (mode) {
        .scan => 2,
        .tokens => chunks + 2,
        .logits => 2 * chunks + 2,
        else => null,
    };
}

const Sliced = struct {
    mode: Mode,
    config: Config = Config.canonical,
    work: gov.Work = .warmup,
    active: bool = false,
    borrowed: bool = false,
    request: bool = false,
    arrivals: usize = 0,
    pending_before_arrive: usize = 0,
    pending_seen: usize = 0,
    simulate_delay_ms: i64 = 0,
    budget_mismatches: usize = 0,
    starts: usize = 0,
    polls: usize = 0,
    starts_after_arrival: usize = 0,
    polls_after_arrival: usize = 0,
    yield_checks_after_arrival: usize = 0,
    cancels_after_arrival: usize = 0,
    second_candidate_started: bool = false,
    verifications: usize = 0,
    after_candidate: usize = 0,
    candidate_finished: bool = false,
    cancels: usize = 0,
    scratch: u32 = 0,
    tokens: [words_count]u32 = @splat(42),
    words: [words_count]u32 = @splat(0x3f80_0000),

    const vtable: gov.TrialRunner.VTable = .{
        .should_yield = shouldYield,
        .start = start,
        .poll = poll,
        .cancel = cancel,
    };

    fn runner(self: *Sliced) gov.TrialRunner {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn of(ptr: *anyopaque) *Sliced {
        return @ptrCast(@alignCast(ptr));
    }

    fn arrive(self: *Sliced) void {
        self.arrivals += 1;
        self.request = true;
        if (self.simulate_delay_ms > 0) std.Io.sleep(t.io, .fromMilliseconds(self.simulate_delay_ms), .awake) catch {};
    }

    fn shouldYield(ptr: *anyopaque) bool {
        const self = of(ptr);
        if (self.borrowed and self.config.eql(fx.fast150)) {
            if (stopIndex(self.mode)) |index| if (self.verifications == index) self.arrive();
            self.verifications += 1;
        }
        if (self.candidate_finished and !self.active) {
            self.after_candidate += 1;
            if (self.mode == .publish and self.after_candidate == 2) self.arrive();
        }
        if (self.request) self.yield_checks_after_arrival += 1;
        return self.request;
    }

    fn start(ptr: *anyopaque, config: Config, work: gov.Work, budget: u64) gov.TrialError!void {
        const self = of(ptr);
        if (budget != gov.callback_budget_ns) self.budget_mismatches += 1;
        std.debug.assert(budget == gov.callback_budget_ns);
        std.debug.assert(!self.active);
        self.starts += 1;
        if (self.request) self.starts_after_arrival += 1;
        if (config.eql(fx.fast300)) self.second_candidate_started = true;
        self.config = config;
        self.work = work;
        self.active = true;
        self.scratch = 99;
        self.pending_seen = 0;
        if (config.eql(fx.fast150)) {
            if ((self.mode == .start_warmup and work == .warmup) or
                (self.mode == .start_measure and work == .measure)) self.arrive();
            if (self.mode == .fail) return error.TrialFailed;
        }
    }

    fn poll(ptr: *anyopaque, budget: u64) gov.TrialError!gov.Step {
        const self = of(ptr);
        if (budget != gov.callback_budget_ns) self.budget_mismatches += 1;
        std.debug.assert(budget == gov.callback_budget_ns and self.active);
        self.polls += 1;
        if (self.request) {
            self.polls_after_arrival += 1;
            return error.TrialFailed;
        }
        if (self.config.eql(fx.fast150) and
            ((self.mode == .poll_warmup and self.work == .warmup) or
                (self.mode == .poll_measure and self.work == .measure)))
        {
            if (self.pending_seen < self.pending_before_arrive) {
                self.pending_seen += 1;
                return .pending;
            }
            self.arrive();
            return .pending;
        }
        if (self.work == .warmup) return .warmed;
        self.borrowed = true;
        self.verifications = 0;
        return .{ .measured = .{
            .latency_ns = if (self.config.eql(Config.canonical)) 100_000 else 98_500,
            .tokens = &self.tokens,
            .logits = .{ .f32 = &self.words },
        } };
    }

    fn cancel(ptr: *anyopaque) void {
        const self = of(ptr);
        if (self.request) self.cancels_after_arrival += 1;
        if (self.config.eql(fx.fast150) and self.borrowed) self.candidate_finished = true;
        self.active = false;
        self.borrowed = false;
        self.scratch = 0;
        self.cancels += 1;
    }
};

fn expectYielded(f: *const Sliced, mode: Mode) !void {
    try t.expectEqual(@as(usize, 1), f.arrivals);
    try t.expectEqual(@as(usize, 0), f.budget_mismatches);
    try t.expect(f.starts > 0 and f.polls > 0);
    try t.expectEqual(@as(usize, 0), f.starts_after_arrival);
    try t.expectEqual(@as(usize, 0), f.polls_after_arrival);
    try t.expectEqual(@as(usize, 1), f.yield_checks_after_arrival);
    const want_cancels_after: usize = if (mode == .publish) 0 else 1;
    try t.expectEqual(want_cancels_after, f.cancels_after_arrival);
    if (stopIndex(mode)) |stop| {
        try t.expectEqual(stop + 1, f.verifications);
        try t.expect(f.verifications < total_verify_checks);
    } else if (mode == .publish) {
        try t.expectEqual(total_verify_checks, f.verifications);
        try t.expectEqual(@as(usize, 2), f.after_candidate);
    }
    try t.expect(!f.active and !f.borrowed and f.scratch == 0 and f.cancels > 0);
}

test "W01-1 arrival inside start or pending poll cancels quiescent without extra work and permits safe reuse" {
    const modes = [_]Mode{ .start_warmup, .poll_warmup, .start_measure, .poll_measure };
    for (modes) |mode| for (0..16) |_| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Sliced = .{ .mode = mode };
        try gov.prepare(a, &p, 1);
        const before = try p.encode(a);
        defer a.free(before);
        const out = try gov.run(a, f.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{ .warmup_steps = 1, .measured_steps = 1 });
        try t.expect(out == .yielded);
        try expectYielded(&f, mode);
        const after = try p.encode(a);
        defer a.free(after);
        try t.expectEqualStrings(before, after);
        f.mode = .none;
        f.request = false;
        const next = try gov.run(a, f.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{ .warmup_steps = 0, .measured_steps = 1 });
        try t.expect(next.completed.promoted.?.sealed());
        try t.expectEqual(@as(usize, 0), f.budget_mismatches);
        try t.expect(!f.active and !f.borrowed and f.scratch == 0);
    };
}

test "W01-1 cancellation during finite scan token hashing logit hashing and final publication preserves winners" {
    for ([_]Mode{ .scan, .tokens, .logits, .publish }) |mode| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        try gov.prepare(a, &p, 1);
        var seed: Sliced = .{ .mode = .none };
        _ = try gov.run(a, seed.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{ .warmup_steps = 0, .measured_steps = 1 });
        try gov.prepare(a, &p, 1);
        const before = try p.encode(a);
        defer a.free(before);
        var f: Sliced = .{ .mode = mode };
        const out = try gov.run(a, f.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{ .warmup_steps = 0, .measured_steps = 1 });
        try t.expect(out == .yielded);
        try expectYielded(&f, mode);
        const after = try p.encode(a);
        defer a.free(after);
        try t.expectEqualStrings(before, after);
    }
}

test "W01-1 delayed callback yield cancels deterministically across all modes without extra callbacks" {
    const modes = [_]Mode{ .start_warmup, .poll_warmup, .start_measure, .poll_measure, .scan, .tokens, .logits, .publish };
    for (modes) |mode| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        try gov.prepare(a, &p, 1);
        var seed: Sliced = .{ .mode = .none };
        const seeded = try gov.run(a, seed.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{ .warmup_steps = 0, .measured_steps = 1 });
        try t.expect(seeded.completed.promoted.?.sealed());
        const candidates: []const Config = if (mode == .publish) &.{fx.fast150} else &.{ fx.fast150, fx.fast300 };
        try gov.prepare(a, &p, candidates.len);
        const before = try p.encode(a);
        defer a.free(before);
        var f: Sliced = .{
            .mode = mode,
            .pending_before_arrive = 2,
            .simulate_delay_ms = if (mode == .start_measure or mode == .poll_measure) 3 else 0,
        };
        const out = try gov.run(a, f.runner(), &p, .cuda, .mixed, candidates, .{ .warmup_steps = 1, .measured_steps = 1 });
        try t.expect(out == .yielded);
        try expectYielded(&f, mode);
        try t.expect(!f.second_candidate_started);
        if (mode == .poll_warmup or mode == .poll_measure) try t.expectEqual(@as(usize, 2), f.pending_seen);
        const after = try p.encode(a);
        defer a.free(after);
        try t.expectEqualStrings(before, after);
    }
}

const Interrupt = struct {
    checks: usize = 0,
    stop: ?usize = null,

    fn requested(ptr: *anyopaque) bool {
        const self: *Interrupt = @ptrCast(@alignCast(ptr));
        defer self.checks += 1;
        return if (self.stop) |at| self.checks >= at else false;
    }

    fn control(self: *Interrupt) gate.Interrupt {
        return .{ .ptr = self, .requested = requested };
    }
};

test "W01-1 every verification chunk cancels and f32 and bf16 receipts retain the original exact bits" {
    const tokens: [1025]u32 = @splat(17);
    const words: [1027]u32 = @splat(0x8000_0000);
    const halves: [1027]u16 = @splat(0x8000);
    for ([_]gate.Logits{ .{ .f32 = &words }, .{ .bf16 = &halves } }) |logits| {
        var probe: Interrupt = .{};
        const receipt = try gate.sealInterruptible(&tokens, logits, probe.control());
        try t.expect(receipt.eql(try gate.seal(&tokens, logits)));
        try t.expectEqual(@as(usize, 16), probe.checks);
        for (0..probe.checks) |at| {
            var interrupted: Interrupt = .{ .stop = at };
            try t.expectError(error.Cancelled, gate.sealInterruptible(&tokens, logits, interrupted.control()));
            try t.expectEqual(at + 1, interrupted.checks);
        }
    }
}

test "W01-1 trial failure cancels partial start and oversized candidate batches refuse before work" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    try gov.prepare(a, &p, 1);
    var f: Sliced = .{ .mode = .fail };
    try t.expectError(error.TrialFailed, gov.run(a, f.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{
        .warmup_steps = 0,
        .measured_steps = 1,
    }));
    try t.expect(!f.active and f.scratch == 0);
    const list: [gov.max_candidates + 1]Config = @splat(fx.fast150);
    const cancels = f.cancels;
    try t.expectError(error.BadPolicy, gov.run(a, f.runner(), &p, .cuda, .mixed, &list, .{}));
    try t.expectEqual(cancels, f.cancels);
}

test "W01-1 unprepared execution refuses before work and prepared execution needs no allocator" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: Sliced = .{ .mode = .none };
    var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
    try t.expectError(error.Unprepared, gov.run(fail.allocator(), f.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{}));
    try t.expectEqual(@as(usize, 0), f.cancels);
    try gov.prepare(a, &p, 1);
    const out = try gov.run(fail.allocator(), f.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{});
    try t.expect(out.completed.promoted.?.sealed());
    try t.expect(!fail.has_induced_failure);
}
