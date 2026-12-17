//! Bounded trial lifecycle, cancellation inside work, incremental verification and publication regressions.

const std = @import("std");
const t = std.testing;
const gov = @import("governor.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const fx = @import("autotune_test.zig");
const Config = @import("knobs.zig").CandidateConfig;
const a = t.allocator;
const bound_ns = 2 * std.time.ns_per_ms;
const words_count = 8192;
const chunks = words_count / gate.chunk_words;

const Mode = enum { none, start_warmup, poll_warmup, start_measure, poll_measure, scan, tokens, logits, publish, fail };

fn now() i96 {
    return std.Io.Clock.awake.now(t.io).toNanoseconds();
}

const Sliced = struct {
    mode: Mode,
    config: Config = Config.canonical,
    work: gov.Work = .warmup,
    active: bool = false,
    borrowed: bool = false,
    request: bool = false,
    arrival: i96 = 0,
    verifications: usize = 0,
    after_candidate: usize = 0,
    candidate_finished: bool = false,
    last_check: i96 = 0,
    max_gap: i96 = 0,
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
        self.arrival = now();
        self.request = true;
    }

    fn insideWork(self: *Sliced) void {
        self.arrive();
        while (now() - self.arrival < 100_000) std.atomic.spinLoopHint();
    }

    fn shouldYield(ptr: *anyopaque) bool {
        const self = of(ptr);
        const at = now();
        if (self.last_check != 0) self.max_gap = @max(self.max_gap, at - self.last_check);
        self.last_check = at;
        if (self.borrowed and self.config.eql(fx.fast150)) {
            const stop: ?usize = switch (self.mode) {
                .scan => 2,
                .tokens => chunks + 2,
                .logits => 2 * chunks + 2,
                else => null,
            };
            if (stop) |index| if (self.verifications == index) self.arrive();
            self.verifications += 1;
        }
        if (self.candidate_finished and !self.active) {
            self.after_candidate += 1;
            if (self.mode == .publish and self.after_candidate == 2) self.arrive();
        }
        return self.request;
    }

    fn start(ptr: *anyopaque, config: Config, work: gov.Work, budget: u64) gov.TrialError!void {
        const self = of(ptr);
        std.debug.assert(budget == gov.callback_budget_ns);
        std.debug.assert(!self.active);
        self.config = config;
        self.work = work;
        self.active = true;
        self.scratch = 99;
        if (config.eql(fx.fast150)) {
            if ((self.mode == .start_warmup and work == .warmup) or
                (self.mode == .start_measure and work == .measure)) self.insideWork();
            if (self.mode == .fail) return error.TrialFailed;
        }
    }

    fn poll(ptr: *anyopaque, budget: u64) gov.TrialError!gov.Step {
        const self = of(ptr);
        std.debug.assert(budget == gov.callback_budget_ns and self.active);
        if (self.request) return error.TrialFailed;
        if (self.config.eql(fx.fast150) and
            ((self.mode == .poll_warmup and self.work == .warmup) or
                (self.mode == .poll_measure and self.work == .measure)))
        {
            self.insideWork();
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
        if (self.config.eql(fx.fast150) and self.borrowed) self.candidate_finished = true;
        self.active = false;
        self.borrowed = false;
        self.scratch = 0;
        self.cancels += 1;
    }
};

test "W01-1 arrival inside start or pending poll cancels quiescent below 2 ms and permits safe reuse" {
    const modes = [_]Mode{ .start_warmup, .poll_warmup, .start_measure, .poll_measure };
    var worst: i96 = 0;
    var gap: i96 = 0;
    for (modes) |mode| for (0..16) |_| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Sliced = .{ .mode = mode };
        try gov.prepare(a, &p, 1);
        const before = try p.encode(a);
        defer a.free(before);
        const out = try gov.run(a, f.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{ .warmup_steps = 1, .measured_steps = 1 });
        const elapsed = now() - f.arrival;
        worst = @max(worst, elapsed);
        gap = @max(gap, f.max_gap);
        try t.expect(out == .yielded);
        try t.expect(f.arrival != 0 and elapsed < bound_ns);
        try t.expect(!f.active and !f.borrowed and f.scratch == 0 and f.cancels > 0);
        const after = try p.encode(a);
        defer a.free(after);
        try t.expectEqualStrings(before, after);
        f.mode = .none;
        f.request = false;
        const next = try gov.run(a, f.runner(), &p, .cuda, .mixed, &.{fx.fast150}, .{ .warmup_steps = 0, .measured_steps = 1 });
        try t.expect(next.completed.promoted.?.sealed());
        try t.expect(!f.active and f.scratch == 0);
    };
    std.debug.print("\npreemption: 64 callback arrivals; worst return {d} ns; worst checkpoint gap {d} ns\n", .{ worst, gap });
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
        const elapsed = now() - f.arrival;
        try t.expect(out == .yielded);
        try t.expect(f.arrival != 0 and elapsed < bound_ns);
        try t.expect(f.max_gap < bound_ns);
        try t.expect(!f.active and !f.borrowed and f.scratch == 0);
        const after = try p.encode(a);
        defer a.free(after);
        try t.expectEqualStrings(before, after);
        std.debug.print("\npreemption: {t}; return {d} ns; checkpoint gap {d} ns\n", .{ mode, elapsed, f.max_gap });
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
