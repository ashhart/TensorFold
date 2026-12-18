//! A single-owner idle sweep; only request and thermal signals may be changed concurrently.

const std = @import("std");
const gov = @import("governor.zig");
const knobs = @import("knobs.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const Config = knobs.CandidateConfig;

pub const Signals = @import("admission.zig").Signals;

pub const Clock = struct {
    ptr: *anyopaque,
    now_ns: *const fn (*anyopaque) u64,

    fn now(self: Clock) u64 {
        return self.now_ns(self.ptr);
    }
};

pub const Budget = struct {
    max_trials: u32 = 128,
    wall_ns: u64 = 5 * std.time.ns_per_s,
    trial_ns: u64 = std.time.ns_per_ms,
    cooldown_ns: u64 = std.time.ns_per_ms,

    pub fn validate(self: Budget) error{BadBudget}!void {
        if (self.max_trials == 0 or self.max_trials > 4096 or self.wall_ns == 0 or
            self.wall_ns > 60 * std.time.ns_per_s or self.trial_ns == 0 or
            self.trial_ns > std.time.ns_per_ms or self.trial_ns > self.wall_ns or
            self.cooldown_ns == 0 or self.cooldown_ns > self.wall_ns) return error.BadBudget;
    }
};

pub const State = enum { idle, active, yielding, cooldown, exhausted, completed, failed };
pub const Counters = struct { tested: u32 = 0, blacklisted: u32 = 0, promoted: u32 = 0, trials: u32 = 0 };

pub const Scheduler = struct {
    allocator: std.mem.Allocator,
    profile: *store.Profile,
    key: store.StoreKey,
    signals: *Signals,
    runner: gov.TrialRunner,
    clock: Clock,
    budget: Budget,
    policy: gov.Policy,
    domain: knobs.TrafficDomain,
    registry: [gov.max_candidates]Config = undefined,
    registry_len: usize = 0,
    cursor: usize = 0,
    state: State = .idle,
    counts: Counters = .{},
    dirty: bool = false,
    deadline: u64,
    last_now: u64,
    ready_at: u64 = 0,
    trial_started: u64 = 0,
    generation: u64 = 0,
    in_flight: bool = false,
    reference: ?gate.ExactnessReceipt = null,
    reference_bucket: u16 = 0,
    reference_ns: u64 = 0,
    first: ?gate.ExactnessReceipt = null,
    warmups: u8 = 0,
    measured: u8 = 0,
    latencies: [gov.max_measured]u64 = undefined,

    /// One live owner per signals/profile; stop before releasing the runner or its borrowed storage.
    pub fn init(
        a: std.mem.Allocator,
        profile: *store.Profile,
        signals: *Signals,
        runner: gov.TrialRunner,
        clock: Clock,
        backend: @import("fingerprint.zig").Backend,
        domain: knobs.TrafficDomain,
        registry: []const Config,
        policy: gov.Policy,
        budget: Budget,
    ) !Scheduler {
        if (!signals.acquire()) return error.Busy;
        defer signals.release();
        if (signals.pending != null) return error.Busy;
        try policy.validate();
        try budget.validate();
        try profile.key.validate();
        if (registry.len > gov.max_candidates) return error.BadPolicy;
        if (signals.active_requests.load(.acquire) != 0 or signals.waiting.load(.acquire) or runner.shouldYield()) return error.Busy;
        if (signals.thermal_blocked.load(.acquire)) return error.Thermal;
        const now = clock.now();
        const deadline = std.math.add(u64, now, budget.wall_ns) catch return error.ClockOverflow;
        var self: Scheduler = .{
            .allocator = a,
            .profile = profile,
            .key = profile.key,
            .signals = signals,
            .runner = runner,
            .clock = clock,
            .domain = domain,
            .policy = policy,
            .budget = budget,
            .deadline = deadline,
            .last_now = now,
        };
        for (registry) |cfg| {
            var canonical = Config.canonical.withDomain(domain);
            canonical.concurrency = cfg.concurrency;
            if (gov.skipReason(profile, backend, canonical, cfg) != null) continue;
            var duplicate = false;
            for (self.registry[0..self.registry_len]) |old|
                duplicate = duplicate or (try old.id()).sameAssignment(try cfg.id());
            if (!duplicate) {
                self.registry[self.registry_len] = cfg;
                self.registry_len += 1;
            }
        }
        std.mem.sort(Config, self.registry[0..self.registry_len], {}, less);
        if (signals.active_requests.load(.acquire) != 0 or signals.waiting.load(.acquire) or runner.shouldYield()) return error.Busy;
        if (profile.blacklisted.items.len > store.max_entries or profile.winners.items.len > store.max_entries or
            self.registry_len > store.max_entries - profile.blacklisted.items.len) return error.BadPolicy;
        try profile.blacklisted.ensureUnusedCapacity(a, self.registry_len);
        if (self.requested()) return error.Busy;
        var missing: [knobs.max_concurrency]bool = @splat(false);
        for (self.registry[0..self.registry_len]) |cfg| {
            if (profile.winnerForBucket(domain, cfg.concurrency) == null) missing[cfg.concurrency - 1] = true;
        }
        var slots: usize = 0;
        for (missing) |needed| slots += @intFromBool(needed);
        if (slots > store.max_entries - profile.winners.items.len) return error.BadPolicy;
        try profile.winners.ensureUnusedCapacity(a, slots);
        return self;
    }

    fn less(_: void, lhs: Config, rhs: Config) bool {
        return (lhs.id() catch unreachable).raw < (rhs.id() catch unreachable).raw;
    }

    fn requested(self: *Scheduler) bool {
        return self.signals.active_requests.load(.acquire) != 0 or
            self.signals.waiting.load(.acquire) or self.runner.shouldYield();
    }

    fn cancel(self: *Scheduler) void {
        if (self.in_flight) self.signals.cancelPending();
        self.in_flight = false;
    }

    fn discard(self: *Scheduler) void {
        self.cancel();
        self.warmups = 0;
        self.measured = 0;
        self.first = null;
    }

    pub fn stop(self: *Scheduler) error{Busy}!void {
        if (!self.signals.acquire()) return error.Busy;
        defer self.signals.release();
        self.discard();
        self.state = .completed;
    }

    fn timestamp(self: *Scheduler) !u64 {
        const now = self.clock.now();
        if (now < self.last_now) return error.ClockRegression;
        self.last_now = now;
        return now;
    }

    fn pause(self: *Scheduler, state: State, now: u64) State {
        self.discard();
        self.reference = null;
        self.ready_at = now + @min(self.budget.cooldown_ns, self.deadline -| now);
        self.state = state;
        return state;
    }

    fn interruptedReceipt(ptr: *anyopaque) bool {
        const self: *Scheduler = @ptrCast(@alignCast(ptr));
        const wants_yield = self.requested();
        const now = self.clock.now();
        return wants_yield or self.signals.thermal_blocked.load(.acquire) or
            self.signals.generation.load(.acquire) != self.generation or now < self.last_now or
            now >= self.deadline or now -| self.trial_started >= self.budget.trial_ns;
    }

    fn guard(self: *Scheduler) !?State {
        const wants_yield = self.requested();
        const now = try self.timestamp();
        if (wants_yield) return self.pause(if (self.in_flight) .yielding else .active, now);
        if ((self.reference != null or self.in_flight or self.measured != 0 or self.warmups != 0) and
            self.signals.generation.load(.acquire) != self.generation)
            return self.pause(.yielding, now);
        if (now >= self.deadline) return self.pause(.exhausted, now);
        if (self.signals.thermal_blocked.load(.acquire)) return self.pause(.cooldown, now);
        if (self.in_flight and now - self.trial_started >= self.budget.trial_ns)
            return self.pause(.cooldown, now);
        return null;
    }

    fn callbackBudget(self: *const Scheduler, now: u64) u64 {
        return @min(gov.callback_budget_ns, self.deadline - now, self.budget.trial_ns - (now - self.trial_started));
    }

    /// One start or poll per tick; callbacks retain the existing 250 us, allocation-free contract.
    pub fn tick(self: *Scheduler) !State {
        if (self.state == .completed or self.state == .exhausted or self.state == .failed) return self.state;
        if (!self.signals.acquire()) return .active;
        defer self.signals.release();
        errdefer {
            self.discard();
            self.state = .failed;
        }
        if (!std.meta.eql(self.key, self.profile.key)) return error.ProfileChanged;
        if (try self.guard()) |state| return state;
        const now = self.last_now;
        if (now < self.ready_at) {
            self.state = .cooldown;
            return self.state;
        }
        while (self.cursor < self.registry_len and self.profile.isBlacklisted(try self.registry[self.cursor].id()))
            self.cursor += 1;
        if (self.cursor == self.registry_len) {
            self.cancel();
            self.state = .completed;
            return self.state;
        }
        self.state = .idle;
        var canonical = Config.canonical.withDomain(self.domain);
        canonical.concurrency = self.registry[self.cursor].concurrency;
        if (self.reference != null and self.reference_bucket != canonical.concurrency) {
            self.discard();
            self.reference = null;
        }
        const cfg = if (self.reference == null) canonical else self.registry[self.cursor];
        const work: gov.Work = if (self.warmups < self.policy.warmup_steps) .warmup else .measure;
        if (!self.in_flight) {
            if (self.counts.trials == self.budget.max_trials) return self.pause(.exhausted, now);
            self.generation = self.signals.generation.load(.acquire);
            if (try self.guard()) |state| return state;
            const at = self.last_now;
            self.trial_started = at;
            self.in_flight = true;
            self.counts.trials += 1;
            self.signals.pending = self.runner;
            try self.runner.vtable.start(self.runner.ptr, cfg, work, self.callbackBudget(at));
            if (try self.guard()) |state| return state;
            return self.state;
        }
        if (try self.guard()) |state| return state;
        const step = try self.runner.vtable.poll(self.runner.ptr, self.callbackBudget(self.last_now));
        if (try self.guard()) |state| return state;
        switch (step) {
            .pending => return self.state,
            .warmed => {
                if (work != .warmup) return error.TrialFailed;
                self.warmups += 1;
                self.cancel();
            },
            .measured => |trial| {
                if (work != .measure or trial.latency_ns == 0 or trial.latency_ns > self.budget.trial_ns)
                    return error.TrialFailed;
                const receipt = gate.sealInterruptible(trial.tokens, trial.logits, .{
                    .ptr = self,
                    .requested = interruptedReceipt,
                }) catch |e| switch (e) {
                    error.Cancelled => {
                        if (try self.guard()) |state| return state;
                        return self.pause(.yielding, self.last_now);
                    },
                    error.NonFinite => {
                        if (self.reference == null) return error.ReferenceNonFinite;
                        try self.reject(cfg, .non_finite);
                        return self.state;
                    },
                };
                if (try self.guard()) |state| return state;
                if (self.reference orelse self.first) |ref| {
                    const verdict = gate.receiptVerdict(ref, receipt);
                    if (verdict != .exact) {
                        if (self.reference == null) return error.ReferenceUnstable;
                        try self.reject(cfg, verdict);
                        return self.state;
                    }
                }
                self.cancel();
                self.first = receipt;
                self.latencies[self.measured] = trial.latency_ns;
                self.measured += 1;
                if (self.measured == self.policy.measured_steps) try self.finish(cfg);
            },
        }
        return self.state;
    }

    fn reject(self: *Scheduler, cfg: Config, verdict: gate.ExactnessVerdict) !void {
        self.cancel();
        try self.profile.blacklist(self.allocator, gate.markerFor(try cfg.id(), verdict).?);
        self.dirty = true;
        self.counts.blacklisted += 1;
        self.advance();
    }

    fn finish(self: *Scheduler, cfg: Config) !void {
        const ns = gov.median(self.latencies[0..self.measured]);
        if (self.reference == null) {
            self.reference = self.first;
            self.reference_bucket = cfg.concurrency;
            self.reference_ns = ns;
            self.discard();
            return;
        }
        const gain = gov.gainBps(self.reference_ns, ns);
        const old_gain = if (self.profile.winnerForBucket(cfg.domain, cfg.concurrency)) |w| w.gain_bps else 0;
        if (gain >= self.policy.min_gain_bps and gain > old_gain) {
            try self.profile.promote(self.allocator, .{
                .id = try cfg.id(),
                .gain_bps = gain,
                .verified = true,
                .reference = self.reference.?.seal(),
                .candidate = self.first.?.seal(),
            });
            self.dirty = true;
            self.counts.promoted += 1;
        }
        self.advance();
    }

    fn advance(self: *Scheduler) void {
        self.counts.tested += 1;
        self.cursor += 1;
        self.discard();
        self.ready_at = self.last_now + @min(self.budget.cooldown_ns, self.deadline -| self.last_now);
    }

    /// Call with serving admission paused; filesystem sync is maintenance, outside cooperative device ticks.
    pub fn checkpoint(self: *Scheduler, destination: store.ProfileStore) !void {
        if (!self.signals.acquire()) return error.Busy;
        defer self.signals.release();
        if (self.in_flight or self.requested()) return error.Busy;
        if (!std.meta.eql(self.key, self.profile.key)) return error.ProfileChanged;
        if (!self.dirty) return;
        try destination.save(self.allocator, self.profile);
        self.dirty = false;
    }
};
