//! Starvation-proof shortest-prefill-first scheduler with bounded quanta, fair aging, and preemption.

const std = @import("std");

pub const Config = struct {
    parallel_limit: usize = 4,
    max_queued_and_running: usize = 256,
    aging_tokens_per_tick: u32 = 512,
    max_wait_ticks: u64 = 32,
    max_prefill_quantum: u32 = 4_096,

    pub fn validate(self: Config) Error!void {
        if (self.parallel_limit == 0 or
            self.max_queued_and_running == 0 or
            self.max_wait_ticks == 0 or
            self.max_prefill_quantum == 0)
        {
            return error.InvalidConfig;
        }
    }
};

pub const DispatchDecision = struct {
    request_id: u64,
    committed_tokens: u32,
    remaining_tokens: u32,
    quantum_tokens: u32,
    wait_ticks: u64,
    total_wait_ticks: u64,
    promoted_by_aging: bool,
};

pub const YieldAdvisory = struct {
    victim_request_id: u64,
    starving_request_id: u64,
    starving_wait_ticks: u64,
};

pub const ProgressReceipt = struct {
    request_id: u64,
    committed_tokens: u32,
    remaining_tokens: u32,
};

pub const PreemptReceipt = struct {
    request_id: u64,
    committed_tokens: u32,
    remaining_tokens: u32,
    preempt_count: u32,
    completed: bool,
};

pub const CancelReceipt = struct {
    request_id: u64,
    was_running: bool,
    committed_tokens: u32,
    remaining_tokens: u32,
};

pub const Stats = struct {
    parallel_limit: usize = 0,
    running_count: usize = 0,
    queued_count: usize = 0,
    current_tick: u64 = 0,
    total_dispatched: u64 = 0,
    total_completed: u64 = 0,
    total_preempted: u64 = 0,
    total_cancelled: u64 = 0,
    total_aging_promotions: u64 = 0,
};

pub const Error = error{
    InvalidConfig,
    InvalidParallelLimit,
    EmptyPrompt,
    DuplicateRequest,
    QueueFull,
    UnknownRequest,
    NotRunning,
    ProgressExceedsPrompt,
    ClockOverflow,
    OutOfMemory,
};

const JobState = enum {
    queued,
    running,
};

const Job = struct {
    request_id: u64,
    total_prompt_tokens: u32,
    committed_tokens: u32 = 0,
    enqueued_tick: u64,
    ready_since_tick: u64,
    last_dispatch_tick: u64 = 0,
    last_service_seq: u64 = 0,
    preempt_count: u32 = 0,
    state: JobState = .queued,

    fn remainingTokens(self: Job) u32 {
        return self.total_prompt_tokens - self.committed_tokens;
    }
};

pub const Rank = struct {
    starving: bool,
    effective_remaining: u64,
    ready_since_tick: u64,
    last_service_seq: u64,
    enqueued_tick: u64,
    remaining_tokens: u32,
    request_id: u64,

    /// Rank an unstarted admission without constructing a per-request scheduler.
    pub fn queued(cfg: Config, remaining: u32, wait_ticks: u64, request_id: u64) Rank {
        const since = std.math.maxInt(u64) - wait_ticks;
        return .{
            .starving = wait_ticks >= cfg.max_wait_ticks,
            .effective_remaining = @as(u64, remaining) -| (wait_ticks *| @as(u64, cfg.aging_tokens_per_tick)),
            .ready_since_tick = since,
            .last_service_seq = 0,
            .enqueued_tick = since,
            .remaining_tokens = remaining,
            .request_id = request_id,
        };
    }

    pub fn beats(a: Rank, b: Rank) bool {
        if (a.starving != b.starving) return a.starving;
        if (a.starving) {
            if (a.ready_since_tick != b.ready_since_tick) return a.ready_since_tick < b.ready_since_tick;
            if (a.last_service_seq != b.last_service_seq) return a.last_service_seq < b.last_service_seq;
            if (a.enqueued_tick != b.enqueued_tick) return a.enqueued_tick < b.enqueued_tick;
            return a.request_id < b.request_id;
        }
        if (a.effective_remaining != b.effective_remaining) {
            return a.effective_remaining < b.effective_remaining;
        }
        if (a.ready_since_tick != b.ready_since_tick) return a.ready_since_tick < b.ready_since_tick;
        if (a.last_service_seq != b.last_service_seq) return a.last_service_seq < b.last_service_seq;
        if (a.remaining_tokens != b.remaining_tokens) return a.remaining_tokens < b.remaining_tokens;
        return a.request_id < b.request_id;
    }
};

/// Schedules concurrent agent prefills shortest-first with fair aging and deadline yield advisories.
pub const Scheduler = struct {
    gpa: std.mem.Allocator,
    config: Config,
    parallel_limit: usize,
    jobs: std.ArrayList(Job) = .empty,
    by_id: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    running_count: usize = 0,
    current_tick: u64 = 0,
    service_seq: u64 = 0,
    total_dispatched: u64 = 0,
    total_completed: u64 = 0,
    total_preempted: u64 = 0,
    total_cancelled: u64 = 0,
    total_aging_promotions: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, config: Config) Error!Scheduler {
        try config.validate();
        return .{
            .gpa = gpa,
            .config = config,
            .parallel_limit = config.parallel_limit,
        };
    }

    pub fn deinit(self: *Scheduler) void {
        self.jobs.deinit(self.gpa);
        self.by_id.deinit(self.gpa);
    }

    pub fn stats(self: *const Scheduler) Stats {
        return .{
            .parallel_limit = self.parallel_limit,
            .running_count = self.running_count,
            .queued_count = self.jobs.items.len - self.running_count,
            .current_tick = self.current_tick,
            .total_dispatched = self.total_dispatched,
            .total_completed = self.total_completed,
            .total_preempted = self.total_preempted,
            .total_cancelled = self.total_cancelled,
            .total_aging_promotions = self.total_aging_promotions,
        };
    }

    /// Advances the scheduler clock monotonically, rejecting overflow instead of stalling aging.
    pub fn advanceTick(self: *Scheduler, delta: u64) Error!void {
        self.current_tick = std.math.add(u64, self.current_tick, delta) catch return error.ClockOverflow;
    }

    /// Updates the live --parallel concurrency ceiling without corrupting active prefills.
    pub fn setParallelLimit(self: *Scheduler, new_limit: usize) Error!void {
        if (new_limit == 0) return error.InvalidParallelLimit;
        self.parallel_limit = new_limit;
    }

    /// Returns how many running prefills exceed the current parallel ceiling after a downward resize.
    pub fn overLimitCount(self: *const Scheduler) usize {
        return self.running_count -| self.parallel_limit;
    }

    /// Returns true if any queued job has reached or exceeded the max_wait_ticks ceiling.
    pub fn hasStarvingWaiter(self: *const Scheduler) bool {
        for (self.jobs.items) |job| {
            if (job.state == .queued and (self.current_tick - job.ready_since_tick) >= self.config.max_wait_ticks) {
                return true;
            }
        }
        return false;
    }

    /// Selects the running job with the most remaining prompt work to yield when draining slots.
    pub fn selectPreemptVictim(self: *const Scheduler) ?u64 {
        const victim = self.findPreemptVictimJob() orelse return null;
        return victim.request_id;
    }

    /// Advises which running job to preempt when slots are full and a queued waiter hits max_wait_ticks.
    pub fn selectDeadlineYieldVictim(self: *const Scheduler) ?YieldAdvisory {
        if (self.running_count < self.parallel_limit) return null;
        var best_waiter: ?Job = null;
        var best_rank: Rank = undefined;
        for (self.jobs.items) |job| {
            if (job.state != .queued) continue;
            const rank = self.rankOf(job);
            if (!rank.starving) continue;
            if (best_waiter == null or rank.beats(best_rank)) {
                best_waiter = job;
                best_rank = rank;
            }
        }
        const waiter = best_waiter orelse return null;
        const victim = self.findDeadlineVictimJob() orelse return null;
        return .{
            .victim_request_id = victim.request_id,
            .starving_request_id = waiter.request_id,
            .starving_wait_ticks = self.current_tick - waiter.ready_since_tick,
        };
    }

    pub fn enqueue(self: *Scheduler, request_id: u64, total_prompt_tokens: u32) Error!void {
        if (total_prompt_tokens == 0) return error.EmptyPrompt;
        if (self.by_id.contains(request_id)) return error.DuplicateRequest;
        if (self.jobs.items.len >= self.config.max_queued_and_running) return error.QueueFull;
        const idx = self.jobs.items.len;
        try self.jobs.append(self.gpa, .{
            .request_id = request_id,
            .total_prompt_tokens = total_prompt_tokens,
            .enqueued_tick = self.current_tick,
            .ready_since_tick = self.current_tick,
        });
        errdefer _ = self.jobs.pop();
        try self.by_id.putNoClobber(self.gpa, request_id, idx);
    }

    /// Dispatches the highest-priority queued prefill with a bounded quantum when headroom permits.
    pub fn dispatchNext(self: *Scheduler) ?DispatchDecision {
        if (self.running_count >= self.parallel_limit) return null;
        var best_idx: ?usize = null;
        var best_rank: Rank = undefined;

        for (self.jobs.items, 0..) |job, idx| {
            if (job.state != .queued) continue;
            const rank = self.rankOf(job);
            if (best_idx == null or rank.beats(best_rank)) {
                best_idx = idx;
                best_rank = rank;
            }
        }

        const chosen_idx = best_idx orelse return null;
        const seq = self.nextServiceSeq();
        const job = &self.jobs.items[chosen_idx];
        const ready_wait = self.current_tick - job.ready_since_tick;
        const total_wait = self.current_tick - job.enqueued_tick;
        const remaining = job.remainingTokens();
        job.state = .running;
        job.last_dispatch_tick = self.current_tick;
        job.last_service_seq = seq;
        self.running_count += 1;
        self.total_dispatched +|= 1;
        if (best_rank.starving) self.total_aging_promotions +|= 1;

        return .{
            .request_id = job.request_id,
            .committed_tokens = job.committed_tokens,
            .remaining_tokens = remaining,
            .quantum_tokens = @min(remaining, self.config.max_prefill_quantum),
            .wait_ticks = ready_wait,
            .total_wait_ticks = total_wait,
            .promoted_by_aging = best_rank.starving,
        };
    }

    /// Commits chunked prefill progress for a running request without allowing prompt overflow.
    pub fn recordProgress(self: *Scheduler, request_id: u64, newly_committed: u32) Error!ProgressReceipt {
        const idx = self.by_id.get(request_id) orelse return error.UnknownRequest;
        const job = &self.jobs.items[idx];
        if (job.state != .running) return error.NotRunning;
        const next_committed = addChecked(job.committed_tokens, newly_committed, job.total_prompt_tokens) orelse {
            return error.ProgressExceedsPrompt;
        };
        job.committed_tokens = next_committed;
        return .{
            .request_id = job.request_id,
            .committed_tokens = job.committed_tokens,
            .remaining_tokens = job.remainingTokens(),
        };
    }

    /// Preempts a running job, preserving original arrival and progress while resetting service wait.
    pub fn preempt(self: *Scheduler, request_id: u64, newly_committed: u32) Error!PreemptReceipt {
        const idx = self.by_id.get(request_id) orelse return error.UnknownRequest;
        const job = &self.jobs.items[idx];
        if (job.state != .running) return error.NotRunning;
        const next_committed = addChecked(job.committed_tokens, newly_committed, job.total_prompt_tokens) orelse {
            return error.ProgressExceedsPrompt;
        };
        job.committed_tokens = next_committed;
        const remaining = job.remainingTokens();
        if (remaining == 0) {
            const total = job.total_prompt_tokens;
            const preempts = job.preempt_count;
            self.removeAt(idx);
            self.running_count -= 1;
            self.total_completed +|= 1;
            return .{
                .request_id = request_id,
                .committed_tokens = total,
                .remaining_tokens = 0,
                .preempt_count = preempts,
                .completed = true,
            };
        }
        job.state = .queued;
        job.ready_since_tick = self.current_tick;
        job.preempt_count +|= 1;
        self.running_count -= 1;
        self.total_preempted +|= 1;
        return .{
            .request_id = job.request_id,
            .committed_tokens = job.committed_tokens,
            .remaining_tokens = remaining,
            .preempt_count = job.preempt_count,
            .completed = false,
        };
    }

    pub fn complete(self: *Scheduler, request_id: u64) Error!ProgressReceipt {
        const idx = self.by_id.get(request_id) orelse return error.UnknownRequest;
        const job = self.jobs.items[idx];
        if (job.state != .running) return error.NotRunning;
        self.removeAt(idx);
        self.running_count -= 1;
        self.total_completed +|= 1;
        return .{
            .request_id = request_id,
            .committed_tokens = job.total_prompt_tokens,
            .remaining_tokens = 0,
        };
    }

    /// Cancels a queued or running request idempotently and reports committed prefix tokens.
    pub fn cancel(self: *Scheduler, request_id: u64) ?CancelReceipt {
        const idx = self.by_id.get(request_id) orelse return null;
        const job = self.jobs.items[idx];
        const was_running = job.state == .running;
        self.removeAt(idx);
        if (was_running) self.running_count -= 1;
        self.total_cancelled +|= 1;
        return .{
            .request_id = request_id,
            .was_running = was_running,
            .committed_tokens = job.committed_tokens,
            .remaining_tokens = job.remainingTokens(),
        };
    }

    fn findPreemptVictimJob(self: *const Scheduler) ?Job {
        var victim: ?Job = null;
        for (self.jobs.items) |job| {
            if (job.state != .running) continue;
            if (victim) |best| {
                const job_rem = job.remainingTokens();
                const best_rem = best.remainingTokens();
                if (job_rem > best_rem or
                    (job_rem == best_rem and job.last_dispatch_tick < best.last_dispatch_tick) or
                    (job_rem == best_rem and job.last_dispatch_tick == best.last_dispatch_tick and
                        job.enqueued_tick > best.enqueued_tick) or
                    (job_rem == best_rem and job.last_dispatch_tick == best.last_dispatch_tick and
                        job.enqueued_tick == best.enqueued_tick and job.request_id > best.request_id))
                {
                    victim = job;
                }
            } else {
                victim = job;
            }
        }
        return victim;
    }

    fn findDeadlineVictimJob(self: *const Scheduler) ?Job {
        var victim: ?Job = null;
        for (self.jobs.items) |job| {
            if (job.state != .running) continue;
            if (victim) |best| {
                const job_rem = job.remainingTokens();
                const best_rem = best.remainingTokens();
                if (job.last_dispatch_tick < best.last_dispatch_tick or
                    (job.last_dispatch_tick == best.last_dispatch_tick and job_rem > best_rem) or
                    (job.last_dispatch_tick == best.last_dispatch_tick and job_rem == best_rem and
                        job.request_id > best.request_id))
                {
                    victim = job;
                }
            } else {
                victim = job;
            }
        }
        return victim;
    }

    fn nextServiceSeq(self: *Scheduler) u64 {
        if (self.service_seq == std.math.maxInt(u64)) {
            self.compactServiceSeq();
        }
        self.service_seq += 1;
        return self.service_seq;
    }

    fn compactServiceSeq(self: *Scheduler) void {
        var assigned: u64 = 0;
        var prev_min: u64 = 0;
        while (true) {
            var next_min: ?u64 = null;
            for (self.jobs.items) |job| {
                if (job.last_service_seq > prev_min) {
                    if (next_min == null or job.last_service_seq < next_min.?) {
                        next_min = job.last_service_seq;
                    }
                }
            }
            const target = next_min orelse break;
            assigned += 1;
            for (self.jobs.items) |*job| {
                if (job.last_service_seq == target) job.last_service_seq = assigned;
            }
            prev_min = target;
        }
        self.service_seq = assigned;
    }

    fn rankOf(self: *const Scheduler, job: Job) Rank {
        var rank = Rank.queued(self.config, job.remainingTokens(), self.current_tick - job.ready_since_tick, job.request_id);
        rank.ready_since_tick = job.ready_since_tick;
        rank.enqueued_tick = job.enqueued_tick;
        rank.last_service_seq = job.last_service_seq;
        return rank;
    }

    fn removeAt(self: *Scheduler, idx: usize) void {
        const removed = self.jobs.swapRemove(idx);
        _ = self.by_id.remove(removed.request_id);
        if (idx < self.jobs.items.len) {
            const moved_id = self.jobs.items[idx].request_id;
            self.by_id.putAssumeCapacity(moved_id, idx);
        }
    }

    fn addChecked(current: u32, delta: u32, max_total: u32) ?u32 {
        const sum = std.math.add(u32, current, delta) catch return null;
        if (sum > max_total) return null;
        return sum;
    }
};
