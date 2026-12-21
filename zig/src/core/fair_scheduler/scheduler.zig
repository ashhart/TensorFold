const std = @import("std");
const Allocator = std.mem.Allocator;
const policy = @import("policy.zig");
const progress = @import("progress.zig");
const reservation = @import("reservation.zig");
const RunningPrefixSet = @import("prefix_set.zig").RunningPrefixSet;

pub const PriorityClass = policy.PriorityClass;
pub const Config = policy.Config;
pub const Progress = progress.Progress;
pub const Telemetry = progress.Telemetry;
const checkedAdd = progress.checkedAdd;

pub const Error = policy.PolicyError || progress.ProgressError || error{
    DuplicateRequest,
    QueueFull,
    UnknownRequest,
    NotRunning,
    IncompleteRequest,
    OutOfMemory,
};

pub const State = enum { waiting, running };

pub const RequestSpec = struct {
    id: u64,
    class: PriorityClass,
    prompt_tokens: u64,
    cached_tokens: u64 = 0,
    block_tokens: u64 = 16,
    prefix_hash: u64 = 0,
    warm_prefix_tokens: u64 = 0,
};

pub const Slot = struct {
    id: u64,
    class: PriorityClass,
    state: State,
    progress: Progress,
    prefix_hash: u64,
    warm_prefix_tokens: u64,
    wait_ticks: u64 = 0,
    active_grant_tokens: u64 = 0,
    grant_start_done: u64 = 0,
    active_grant_vcost: u128 = 0,
    loaned_from_p0_floor: bool = false,
};

pub const Admission = struct {
    id: u64,
    class: PriorityClass,
    next_token: u64,
    remaining_tokens: u64,
    granted_tokens: u64,
    locality_credit: u64,
    rescued: bool,
    reclaimed_loan_id: ?u64 = null,
};

pub const ProgressUpdate = struct {
    id: u64,
    done_tokens: u64,
    committed_tokens: u64,
    newly_committed_tokens: u64,
    remaining_tokens: u64,
};

pub const CompletionResult = struct {
    id: u64,
    class: PriorityClass,
    committed_tokens: u64,
    newly_committed_tokens: u64,
};

pub const PreemptDisposition = enum { requeued, completed };

pub const PreemptResult = struct {
    id: u64,
    class: PriorityClass,
    disposition: PreemptDisposition,
    committed_tokens: u64,
    newly_committed_tokens: u64,
    discarded_tokens: u64,
    next_token: u64,
    remaining_tokens: u64,
};

pub const CancelResult = struct {
    id: u64,
    class: PriorityClass,
    was_running: bool,
    committed_tokens: u64,
    newly_committed_tokens: u64,
    discarded_tokens: u64,
    remaining_tokens: u64,
};

const CandidateKey = struct {
    id: u64,
    rescued: bool,
    wait_ticks: u64,
    overdue: u64,
    score: i128,
    class_rank: u8,
    locality_credit: u64,
    remaining_tokens: u64,
};

// Pure-integer fair-share, starvation-proof, permutation-invariant token-budget scheduler.
pub const FairScheduler = struct {
    allocator: Allocator,
    config: Config,
    slots: std.AutoArrayHashMapUnmanaged(u64, Slot) = .empty,
    running_count: usize = 0,
    in_flight_tokens: u64 = 0,
    logical_tick: u64 = 0,
    last_admitted_prefix: ?u64 = null,
    class_vtime: [PriorityClass.count]u64 = @splat(0),
    p0_floor: reservation.InteractiveFloorState = .{},
    telemetry: Telemetry = .{},

    pub fn init(allocator: Allocator, config: Config) Error!FairScheduler {
        try config.validate();
        return .{ .allocator = allocator, .config = config };
    }

    pub fn deinit(self: *FairScheduler) void {
        self.slots.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn setMaxRunning(self: *FairScheduler, max_running: usize) Error!void {
        if (max_running == 0 or max_running > self.config.max_queued) return error.InvalidParallel;
        if (max_running < self.config.reserve_interactive_slots) return error.InvalidInteractiveReserve;
        self.config.max_running = max_running;
    }

    pub fn setReserveInteractiveSlots(self: *FairScheduler, reserve: usize) Error!void {
        if (reserve > self.config.max_running) return error.InvalidInteractiveReserve;
        self.config.reserve_interactive_slots = reserve;
    }

    pub fn isInteractiveFloorLoaned(self: *const FairScheduler) bool {
        return self.p0_floor.loan_active;
    }

    pub fn setStepTokenBudget(self: *FairScheduler, step_token_budget: u64) Error!void {
        if (step_token_budget == 0) return error.InvalidTokenBudget;
        self.config.step_token_budget = step_token_budget;
    }

    // Insertion validates upfront and never mutates fair-share state, preserving permutation invariance.
    pub fn enqueue(self: *FairScheduler, spec: RequestSpec) Error!void {
        if (self.slots.contains(spec.id)) return error.DuplicateRequest;
        if (self.slots.count() >= self.config.max_queued) return error.QueueFull;
        const prog = try Progress.init(spec.prompt_tokens, spec.cached_tokens, spec.block_tokens);
        if (spec.warm_prefix_tokens > spec.prompt_tokens) return error.InvalidWarmPrefix;
        const slot: Slot = .{
            .id = spec.id,
            .class = spec.class,
            .state = .waiting,
            .progress = prog,
            .prefix_hash = spec.prefix_hash,
            .warm_prefix_tokens = spec.warm_prefix_tokens,
            .grant_start_done = prog.done_tokens,
        };
        try self.slots.put(self.allocator, spec.id, slot);
        if (spec.class == .interactive) self.p0_floor.recordActivity(self.logical_tick);
    }

    // Preflights logical_tick and every waiting slot's wait_ticks before applying any mutation.
    pub fn tick(self: *FairScheduler, elapsed: u64) Error!void {
        const next_tick = try checkedAdd(self.logical_tick, elapsed);
        for (self.slots.values()) |slot| {
            if (slot.state == .waiting) _ = try checkedAdd(slot.wait_ticks, elapsed);
        }
        self.logical_tick = next_tick;
        for (self.slots.values()) |*slot| {
            if (slot.state == .waiting) slot.wait_ticks += elapsed;
        }
        const p0_run = self.runningCountForClass(.interactive);
        const p0_wait = self.waitingCountForClass(.interactive);
        _ = self.p0_floor.evaluate(self.config, self.logical_tick, p0_run, p0_wait);
    }

    /// Cooperatively preempts one occupied loaned non-P0 slot at its committed boundary for P0.
    pub fn reclaimLoanedSlot(self: *FairScheduler) Error!?PreemptResult {
        if (self.config.reserve_interactive_slots == 0) return null;
        if (self.runningCountForClass(.interactive) >= self.config.reserve_interactive_slots) return null;
        var has_waiting_p0 = false;
        var has_zero_rem_p0 = false;
        for (self.slots.values()) |slot| {
            if (slot.state == .waiting and slot.class == .interactive) {
                has_waiting_p0 = true;
                if (slot.progress.remaining() == 0) has_zero_rem_p0 = true;
            }
        }
        if (!has_waiting_p0) return null;
        const victim = reservation.selectLoanedVictim(
            self.slots.values(),
            self.availableTokenBudget(),
            has_zero_rem_p0,
        ) orelse return null;
        const next_reclaims = try checkedAdd(self.telemetry.interactive_floor_reclaims, 1);
        const res = try self.preempt(victim);
        self.telemetry.interactive_floor_reclaims = next_reclaims;
        return res;
    }

    // Selects the unique total-order winner, reclaiming an occupied loaned slot for P0 if full.
    pub fn admit(self: *FairScheduler) Error!?Admission {
        var reclaimed_loan_id: ?u64 = null;
        if (self.running_count >= self.config.max_running) {
            const rec = (try self.reclaimLoanedSlot()) orelse return null;
            reclaimed_loan_id = rec.id;
        }
        const avail = self.availableTokenBudget();
        const run_p0 = self.runningCountForClass(.interactive);
        const wait_p0 = self.waitingCountForClass(.interactive);
        const gate = reservation.AdmitFloorGate.check(
            &self.p0_floor,
            self.config,
            self.logical_tick,
            self.running_count,
            run_p0,
            wait_p0,
        );
        var hot = RunningPrefixSet{};
        defer hot.deinit(self.allocator);
        for (self.slots.values()) |slot| {
            if (slot.state == .running and slot.prefix_hash != 0) try hot.add(self.allocator, slot.prefix_hash);
        }
        var best_opt: ?CandidateKey = null;
        var base_best_opt: ?CandidateKey = null;
        var blocked_by_floor = false;
        for (self.slots.values()) |slot| {
            if (slot.state != .waiting) continue;
            if (slot.progress.remaining() > 0 and avail == 0) continue;
            if (slot.class != .interactive and !gate.allow_non_p0) {
                blocked_by_floor = true;
                continue;
            }
            const loc = self.config.localityCredit(slot.warm_prefix_tokens, hot.contains(self.last_admitted_prefix, slot.prefix_hash));
            const key = self.candidateKey(slot, loc);
            const base_key = if (loc == 0) key else self.candidateKey(slot, 0);
            if (best_opt == null or isBetterKey(key, best_opt.?)) best_opt = key;
            if (base_best_opt == null or isBetterKey(base_key, base_best_opt.?)) base_best_opt = base_key;
        }
        const best = best_opt orelse {
            if (blocked_by_floor) {
                const b = self.telemetry.interactive_floor_blocks;
                self.telemetry.interactive_floor_blocks = try checkedAdd(b, 1);
            }
            return null;
        };
        const base_best = base_best_opt.?;
        const winner = self.slots.getPtr(best.id).?;
        const rem = winner.progress.remaining();
        const cap = self.config.classPolicy(winner.class).max_chunk_tokens;
        const grant_tokens: u64 = if (rem == 0) 0 else @min(rem, @min(cap, avail));
        const locality_boosted = !best.rescued and best.locality_credit > 0 and best.id != base_best.id;

        const c_idx = winner.class.index();
        const next_admissions = try checkedAdd(self.telemetry.admissions, 1);
        const next_class_admissions = try checkedAdd(self.telemetry.class_admissions[c_idx], 1);
        const next_tokens_granted = try checkedAdd(self.telemetry.tokens_granted, grant_tokens);
        const next_in_flight = try checkedAdd(self.in_flight_tokens, grant_tokens);
        const next_rescues = if (best.rescued)
            try checkedAdd(self.telemetry.starvation_rescues, 1)
        else
            self.telemetry.starvation_rescues;
        const next_locality = if (locality_boosted)
            try checkedAdd(self.telemetry.locality_boosts, 1)
        else
            self.telemetry.locality_boosts;
        const uses_loaned_slot = winner.class != .interactive and gate.uses_loan_if_non_p0;
        const next_loans = if (uses_loaned_slot)
            try checkedAdd(self.telemetry.interactive_floor_loans, 1)
        else
            self.telemetry.interactive_floor_loans;
        for (self.slots.values()) |slot| {
            if (slot.state == .waiting and slot.id != winner.id) _ = try checkedAdd(slot.wait_ticks, 1);
        }

        const vcost = self.config.virtualCost(grant_tokens, winner.class);
        winner.state = .running;
        winner.wait_ticks = 0;
        winner.active_grant_tokens = grant_tokens;
        winner.grant_start_done = winner.progress.done_tokens;
        winner.active_grant_vcost = vcost;
        winner.loaned_from_p0_floor = uses_loaned_slot;
        for (self.slots.values()) |*slot| {
            if (slot.state == .waiting) slot.wait_ticks += 1;
        }
        self.running_count += 1;
        self.in_flight_tokens = next_in_flight;
        self.chargeVtime(winner.class, vcost);
        if (winner.class == .interactive) self.p0_floor.recordActivity(self.logical_tick);
        self.last_admitted_prefix = if (winner.prefix_hash != 0) winner.prefix_hash else null;
        self.telemetry.admissions = next_admissions;
        self.telemetry.class_admissions[c_idx] = next_class_admissions;
        self.telemetry.tokens_granted = next_tokens_granted;
        self.telemetry.starvation_rescues = next_rescues;
        self.telemetry.locality_boosts = next_locality;
        self.telemetry.interactive_floor_loans = next_loans;
        return .{
            .id = winner.id,
            .class = winner.class,
            .next_token = winner.progress.done_tokens,
            .remaining_tokens = winner.progress.remaining(),
            .granted_tokens = grant_tokens,
            .locality_credit = best.locality_credit,
            .rescued = best.rescued,
            .reclaimed_loan_id = reclaimed_loan_id,
        };
    }

    pub fn admitBatch(self: *FairScheduler, out: []Admission) Error![]Admission {
        var count: usize = 0;
        while (count < out.len) {
            const admitted = try self.admit() orelse break;
            out[count] = admitted;
            count += 1;
        }
        return out[0..count];
    }

    pub fn recordProgress(self: *FairScheduler, id: u64, done_tokens: u64) Error!ProgressUpdate {
        const slot = try self.runningSlot(id);
        const grant_limit = slot.grant_start_done + slot.active_grant_tokens;
        const preview = try slot.progress.previewProgress(done_tokens, grant_limit);
        const c_idx = slot.class.index();
        const next_committed = try checkedAdd(self.telemetry.tokens_committed, preview.newly_committed);
        const next_class_committed = try checkedAdd(
            self.telemetry.class_tokens_committed[c_idx],
            preview.newly_committed,
        );
        slot.progress.apply(preview);
        self.telemetry.tokens_committed = next_committed;
        self.telemetry.class_tokens_committed[c_idx] = next_class_committed;
        return .{
            .id = id,
            .done_tokens = slot.progress.done_tokens,
            .committed_tokens = slot.progress.committed_tokens,
            .newly_committed_tokens = preview.newly_committed,
            .remaining_tokens = slot.progress.remaining(),
        };
    }

    pub fn complete(self: *FairScheduler, id: u64) Error!CompletionResult {
        const slot = try self.runningSlot(id);
        if (!slot.progress.isComplete()) return error.IncompleteRequest;
        const preview = slot.progress.previewRewind();
        const c_idx = slot.class.index();
        const next_completions = try checkedAdd(self.telemetry.completions, 1);
        const next_committed = try checkedAdd(self.telemetry.tokens_committed, preview.newly_committed);
        const next_class_committed = try checkedAdd(
            self.telemetry.class_tokens_committed[c_idx],
            preview.newly_committed,
        );
        const copy = slot.*;
        self.telemetry.completions = next_completions;
        self.telemetry.tokens_committed = next_committed;
        self.telemetry.class_tokens_committed[c_idx] = next_class_committed;
        self.releaseRunning(copy, preview.new_committed);
        _ = self.slots.swapRemove(id);
        return .{
            .id = id,
            .class = copy.class,
            .committed_tokens = preview.new_committed,
            .newly_committed_tokens = preview.newly_committed,
        };
    }

    // Requeues partial work at the committed block boundary; completes and frees full-completion slots.
    pub fn preempt(self: *FairScheduler, id: u64) Error!PreemptResult {
        const slot = try self.runningSlot(id);
        const preview = slot.progress.previewRewind();
        const c_idx = slot.class.index();
        const next_preemptions = try checkedAdd(self.telemetry.preemptions, 1);
        const next_preempt_completions = if (preview.full_completion)
            try checkedAdd(self.telemetry.preempt_completions, 1)
        else
            self.telemetry.preempt_completions;
        const next_completions = if (preview.full_completion)
            try checkedAdd(self.telemetry.completions, 1)
        else
            self.telemetry.completions;
        const next_committed = try checkedAdd(self.telemetry.tokens_committed, preview.newly_committed);
        const next_class_committed = try checkedAdd(
            self.telemetry.class_tokens_committed[c_idx],
            preview.newly_committed,
        );
        const next_preserved = try checkedAdd(self.telemetry.tokens_preserved, preview.new_committed);
        const next_discarded = try checkedAdd(self.telemetry.tokens_discarded, preview.discarded);

        const copy = slot.*;
        self.telemetry.preemptions = next_preemptions;
        self.telemetry.preempt_completions = next_preempt_completions;
        self.telemetry.completions = next_completions;
        self.telemetry.tokens_committed = next_committed;
        self.telemetry.class_tokens_committed[c_idx] = next_class_committed;
        self.telemetry.tokens_preserved = next_preserved;
        self.telemetry.tokens_discarded = next_discarded;
        self.releaseRunning(copy, preview.new_committed);
        if (preview.full_completion) {
            _ = self.slots.swapRemove(id);
        } else {
            slot.progress.apply(preview);
            slot.state = .waiting;
            slot.wait_ticks = 0;
            slot.active_grant_tokens = 0;
            slot.grant_start_done = slot.progress.done_tokens;
            slot.active_grant_vcost = 0;
            slot.loaned_from_p0_floor = false;
        }
        return .{
            .id = id,
            .class = copy.class,
            .disposition = if (preview.full_completion) .completed else .requeued,
            .committed_tokens = preview.new_committed,
            .newly_committed_tokens = preview.newly_committed,
            .discarded_tokens = preview.discarded,
            .next_token = preview.new_done,
            .remaining_tokens = preview.remaining,
        };
    }

    pub fn cancel(self: *FairScheduler, id: u64) Error!CancelResult {
        const slot = self.slots.getPtr(id) orelse return error.UnknownRequest;
        const was_running = slot.state == .running;
        const preview = if (was_running) slot.progress.previewRewind() else progress.Preview{
            .new_done = slot.progress.done_tokens,
            .new_committed = slot.progress.committed_tokens,
            .newly_committed = 0,
            .discarded = 0,
            .remaining = slot.progress.remaining(),
            .full_completion = slot.progress.isComplete(),
        };
        const c_idx = slot.class.index();
        const next_cancellations = try checkedAdd(self.telemetry.cancellations, 1);
        const next_committed = try checkedAdd(self.telemetry.tokens_committed, preview.newly_committed);
        const next_class_committed = try checkedAdd(
            self.telemetry.class_tokens_committed[c_idx],
            preview.newly_committed,
        );
        const next_discarded = try checkedAdd(self.telemetry.tokens_discarded, preview.discarded);

        const copy = slot.*;
        self.telemetry.cancellations = next_cancellations;
        self.telemetry.tokens_committed = next_committed;
        self.telemetry.class_tokens_committed[c_idx] = next_class_committed;
        self.telemetry.tokens_discarded = next_discarded;
        if (was_running) self.releaseRunning(copy, preview.new_committed);
        _ = self.slots.swapRemove(id);
        return .{
            .id = id,
            .class = copy.class,
            .was_running = was_running,
            .committed_tokens = preview.new_committed,
            .newly_committed_tokens = preview.newly_committed,
            .discarded_tokens = preview.discarded,
            .remaining_tokens = preview.remaining,
        };
    }

    pub fn snapshot(self: *const FairScheduler, id: u64) ?Slot {
        return self.slots.get(id);
    }

    pub fn contains(self: *const FairScheduler, id: u64) bool {
        return self.slots.contains(id);
    }

    pub fn totalCount(self: *const FairScheduler) usize {
        return self.slots.count();
    }

    pub fn runningCount(self: *const FairScheduler) usize {
        return self.running_count;
    }

    pub fn waitingCount(self: *const FairScheduler) usize {
        return self.slots.count() - self.running_count;
    }

    pub fn waitingCountForClass(self: *const FairScheduler, class: PriorityClass) usize {
        var count: usize = 0;
        for (self.slots.values()) |slot| {
            if (slot.state == .waiting and slot.class == class) count += 1;
        }
        return count;
    }

    pub fn runningCountForClass(self: *const FairScheduler, class: PriorityClass) usize {
        var count: usize = 0;
        for (self.slots.values()) |slot| {
            if (slot.state == .running and slot.class == class) count += 1;
        }
        return count;
    }

    pub fn availableTokenBudget(self: *const FairScheduler) u64 {
        return self.config.step_token_budget -| self.in_flight_tokens;
    }

    pub fn inFlightTokens(self: *const FairScheduler) u64 {
        return self.in_flight_tokens;
    }

    pub fn classVtime(self: *const FairScheduler, class: PriorityClass) u64 {
        return self.class_vtime[class.index()];
    }

    fn runningSlot(self: *FairScheduler, id: u64) Error!*Slot {
        const slot = self.slots.getPtr(id) orelse return error.UnknownRequest;
        if (slot.state != .running) return error.NotRunning;
        return slot;
    }

    fn candidateKey(self: *const FairScheduler, slot: Slot, locality_credit: u64) CandidateKey {
        const cp = self.config.classPolicy(slot.class);
        const rescued = slot.wait_ticks >= cp.starvation_age_ticks;
        const overdue = if (rescued) slot.wait_ticks - cp.starvation_age_ticks else 0;
        return .{
            .id = slot.id,
            .rescued = rescued,
            .wait_ticks = slot.wait_ticks,
            .overdue = overdue,
            .score = self.tier1Score(slot, locality_credit),
            .class_rank = slot.class.rank(),
            .locality_credit = locality_credit,
            .remaining_tokens = slot.progress.remaining(),
        };
    }

    fn tier1Score(self: *const FairScheduler, slot: Slot, locality_credit: u64) i128 {
        const cp = self.config.classPolicy(slot.class);
        const bias: i128 = @as(i128, cp.priority_bias);
        const loc: i128 = @as(i128, locality_credit);
        const age_raw: u128 = @as(u128, slot.wait_ticks) * @as(u128, self.config.age_weight);
        const age_cap: u128 = @as(u128, 1) << 120;
        const age: i128 = @intCast(@min(age_raw, age_cap));
        const penalty: i128 = @as(i128, self.class_vtime[slot.class.index()]);
        return bias + loc + age - penalty;
    }

    fn releaseRunning(self: *FairScheduler, slot: Slot, final_committed: u64) void {
        self.running_count -= 1;
        self.in_flight_tokens -= slot.active_grant_tokens;
        const slice_committed = final_committed -| slot.grant_start_done;
        const actual_vcost = self.config.virtualCost(slice_committed, slot.class);
        const refund = slot.active_grant_vcost -| actual_vcost;
        if (refund > 0) self.refundVtime(slot.class, refund);
    }

    fn chargeVtime(self: *FairScheduler, class: PriorityClass, vcost: u128) void {
        var next: [PriorityClass.count]u128 = undefined;
        for (0..PriorityClass.count) |i| next[i] = self.class_vtime[i];
        next[class.index()] += vcost;
        self.normalizeVtime(next);
    }

    fn refundVtime(self: *FairScheduler, class: PriorityClass, refund: u128) void {
        var next: [PriorityClass.count]u128 = undefined;
        for (0..PriorityClass.count) |i| next[i] = self.class_vtime[i];
        next[class.index()] -|= refund;
        self.normalizeVtime(next);
    }

    fn normalizeVtime(self: *FairScheduler, values: [PriorityClass.count]u128) void {
        var min_v: u128 = values[0];
        for (values[1..]) |v| min_v = @min(min_v, v);
        for (0..PriorityClass.count) |i| {
            const rel = values[i] - min_v;
            self.class_vtime[i] = @intCast(@min(rel, @as(u128, self.config.max_vtime_lead)));
        }
    }
};

// Strict total order over waiting candidates, ending with request id for permutation invariance.
fn isBetterKey(lhs: CandidateKey, rhs: CandidateKey) bool {
    if (lhs.rescued != rhs.rescued) return lhs.rescued;
    if (lhs.rescued) {
        if (lhs.wait_ticks != rhs.wait_ticks) return lhs.wait_ticks > rhs.wait_ticks;
        if (lhs.overdue != rhs.overdue) return lhs.overdue > rhs.overdue;
        if (lhs.class_rank != rhs.class_rank) return lhs.class_rank > rhs.class_rank;
        if (lhs.remaining_tokens != rhs.remaining_tokens) return lhs.remaining_tokens < rhs.remaining_tokens;
        return lhs.id < rhs.id;
    }
    if (lhs.score != rhs.score) return lhs.score > rhs.score;
    if (lhs.class_rank != rhs.class_rank) return lhs.class_rank > rhs.class_rank;
    if (lhs.wait_ticks != rhs.wait_ticks) return lhs.wait_ticks > rhs.wait_ticks;
    if (lhs.locality_credit != rhs.locality_credit) return lhs.locality_credit > rhs.locality_credit;
    if (lhs.remaining_tokens != rhs.remaining_tokens) return lhs.remaining_tokens < rhs.remaining_tokens;
    return lhs.id < rhs.id;
}
