//! Preemption-only lossless KV spill admission policy and deterministic spill batch planner.

const std = @import("std");
const Allocator = std.mem.Allocator;
const key_mod = @import("key.zig");
const envelope = @import("envelope.zig");
const reg_mod = @import("registry.zig");

pub const SpillKey = key_mod.SpillKey;
pub const KvDtype = key_mod.KvDtype;
pub const Priority = reg_mod.Priority;
pub const EvictionRegistry = reg_mod.EvictionRegistry;

/// Spill activation trigger; normal steady decode uses `.none` and produces zero spills.
pub const Trigger = enum {
    none,
    preemption,
    preemption_idle_only,
};

pub const InitialState = enum {
    active_decode,
    preempted_interactive,
    preempted_batch,
    idle_shared_prefix,
    idle_cold_prefix,
};

pub const PageEligibility = enum {
    active_decode,
    preempted,
    idle_prefix,
    unowned,
};

pub const AdmissionRefusal = enum {
    trigger_inactive,
    active_decode_protected,
    not_eligible,
    already_resident_on_tier,
    transfer_in_flight,
    oversized_page,
    zero_budget,
    unknown_page,
};

pub const AdmissionResult = union(enum) {
    admit: Priority,
    refuse: AdmissionRefusal,
};

pub const SpillAction = struct {
    key: SpillKey,
    kv_dtype: KvDtype,
    payload_bytes: u64,
    encoded_bytes: u64,
    priority: Priority,
    eligibility: PageEligibility,
    last_touch_tick: u64,
};

pub const SpillPlan = struct {
    allocator: Allocator,
    actions: std.ArrayList(SpillAction) = .empty,
    planned_hbm_bytes: u64 = 0,
    planned_tier_bytes: u64 = 0,
    shortfall_bytes: u64 = 0,
    skipped_active_decode: usize = 0,
    skipped_already_resident: usize = 0,
    skipped_in_flight: usize = 0,
    skipped_oversized: usize = 0,
    skipped_not_eligible: usize = 0,

    pub fn deinit(self: *SpillPlan) void {
        self.actions.deinit(self.allocator);
        self.* = undefined;
    }
};

pub const PlannerConfig = struct {
    max_pages_per_plan: usize = 256,
    max_bytes_per_plan: u64 = 512 * 1024 * 1024,
    max_page_bytes: u64 = 64 * 1024 * 1024,
};

pub const PlannerStats = struct {
    plans_computed: u64 = 0,
    pages_admitted: u64 = 0,
    refused_active_decode: u64 = 0,
    refused_trigger_inactive: u64 = 0,
    refused_already_resident: u64 = 0,
    refused_in_flight: u64 = 0,
    refused_oversized: u64 = 0,
    refused_not_eligible: u64 = 0,
};

const TrackedPage = struct {
    kv_dtype: KvDtype,
    payload_bytes: u64,
    active_decode_refs: u32 = 0,
    preempted_interactive_refs: u32 = 0,
    preempted_batch_refs: u32 = 0,
    idle_prefix: bool = false,
    shared_prefix: bool = false,
    last_touch_tick: u64 = 0,

    fn eligibility(self: TrackedPage) PageEligibility {
        if (self.active_decode_refs > 0) return .active_decode;
        if (self.preempted_interactive_refs > 0 or self.preempted_batch_refs > 0) return .preempted;
        if (self.idle_prefix) return .idle_prefix;
        return .unowned;
    }

    fn retentionPriority(self: TrackedPage) ?Priority {
        if (self.active_decode_refs > 0) return null;
        if (self.preempted_interactive_refs > 0) return .preempted_interactive;
        if (self.preempted_batch_refs > 0) return .preempted_batch;
        if (self.idle_prefix) return if (self.shared_prefix) .idle_shared_prefix else .idle_cold_prefix;
        return null;
    }
};

/// Orders spill candidates deterministically: preempted pages first, then oldest touch, then key bytes.
fn spillActionLessThan(_: void, a: SpillAction, b: SpillAction) bool {
    const pa = @backingInt(a.priority);
    const pb = @backingInt(b.priority);
    if (pa != pb) return pa > pb;
    if (a.last_touch_tick != b.last_touch_tick) return a.last_touch_tick < b.last_touch_tick;
    return key_mod.keyLessThan(a.key, b.key);
}

/// Plans lossless HBM-to-tier KV spills strictly for preempted or idle prefix pages, never active decode.
pub const SpillPlanner = struct {
    allocator: Allocator,
    config: PlannerConfig,
    pages: std.AutoHashMapUnmanaged(SpillKey, TrackedPage) = .empty,
    touch_clock: u64 = 0,
    stats: PlannerStats = .{},

    pub fn init(allocator: Allocator, config: PlannerConfig) SpillPlanner {
        return .{ .allocator = allocator, .config = config };
    }

    pub fn deinit(self: *SpillPlanner) void {
        self.pages.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn trackedCount(self: *const SpillPlanner) usize {
        return self.pages.count();
    }

    fn nextTick(self: *SpillPlanner) error{CounterOverflow}!u64 {
        if (self.touch_clock == std.math.maxInt(u64)) return error.CounterOverflow;
        self.touch_clock += 1;
        return self.touch_clock;
    }

    /// Registers an HBM-resident KV page with its initial decode, preemption, or idle-prefix ownership.
    pub fn registerPage(
        self: *SpillPlanner,
        key: SpillKey,
        kv_dtype: KvDtype,
        payload_bytes: u64,
        state: InitialState,
    ) !void {
        if (self.touch_clock == std.math.maxInt(u64)) return error.CounterOverflow;
        if (self.pages.contains(key)) return error.PageAlreadyTracked;
        try self.pages.ensureUnusedCapacity(self.allocator, 1);
        const tick = try self.nextTick();
        var page = TrackedPage{
            .kv_dtype = kv_dtype,
            .payload_bytes = payload_bytes,
            .last_touch_tick = tick,
        };
        switch (state) {
            .active_decode => page.active_decode_refs = 1,
            .preempted_interactive => page.preempted_interactive_refs = 1,
            .preempted_batch => page.preempted_batch_refs = 1,
            .idle_shared_prefix => {
                page.idle_prefix = true;
                page.shared_prefix = true;
            },
            .idle_cold_prefix => {
                page.idle_prefix = true;
                page.shared_prefix = false;
            },
        }
        self.pages.putAssumeCapacity(key, page);
    }

    /// Attaches an active decode owner; immediately bars the page from spill admission until detached.
    pub fn attachActiveDecode(self: *SpillPlanner, key: SpillKey) !void {
        const page = self.pages.getPtr(key) orelse return error.UnknownPage;
        if (page.active_decode_refs == std.math.maxInt(u32)) return error.RefCountOverflow;
        page.last_touch_tick = try self.nextTick();
        page.active_decode_refs += 1;
    }

    /// Detaches an active decode owner; optionally marks the page as an idle prefix when no active owner remains.
    pub fn detachActiveDecode(self: *SpillPlanner, key: SpillKey, retain_as_idle_prefix: bool, shared: bool) !void {
        const page = self.pages.getPtr(key) orelse return error.UnknownPage;
        if (page.active_decode_refs == 0) return error.RefCountUnderflow;
        page.last_touch_tick = try self.nextTick();
        page.active_decode_refs -= 1;
        if (retain_as_idle_prefix) {
            page.idle_prefix = true;
            page.shared_prefix = page.shared_prefix or shared;
        }
    }

    /// Transitions one active decode owner to preempted; shared pages stay protected while other decoders remain.
    pub fn preemptActiveDecode(self: *SpillPlanner, key: SpillKey, interactive: bool) !void {
        const page = self.pages.getPtr(key) orelse return error.UnknownPage;
        if (page.active_decode_refs == 0) return error.RefCountUnderflow;
        if (interactive) {
            if (page.preempted_interactive_refs == std.math.maxInt(u32)) return error.RefCountOverflow;
        } else {
            if (page.preempted_batch_refs == std.math.maxInt(u32)) return error.RefCountOverflow;
        }
        page.last_touch_tick = try self.nextTick();
        page.active_decode_refs -= 1;
        if (interactive) {
            page.preempted_interactive_refs += 1;
        } else {
            page.preempted_batch_refs += 1;
        }
    }

    /// Moves a preempted request owner back to active decode, immediately restoring full spill protection.
    pub fn resumePreemptedToActive(self: *SpillPlanner, key: SpillKey, interactive: bool) !void {
        const page = self.pages.getPtr(key) orelse return error.UnknownPage;
        if (page.active_decode_refs == std.math.maxInt(u32)) return error.RefCountOverflow;
        if (interactive) {
            if (page.preempted_interactive_refs == 0) return error.RefCountUnderflow;
            page.last_touch_tick = try self.nextTick();
            page.preempted_interactive_refs -= 1;
        } else {
            if (page.preempted_batch_refs == 0) return error.RefCountUnderflow;
            page.last_touch_tick = try self.nextTick();
            page.preempted_batch_refs -= 1;
        }
        page.active_decode_refs += 1;
    }

    pub fn releasePreempted(self: *SpillPlanner, key: SpillKey, interactive: bool, keep_idle_prefix: bool) !void {
        const page = self.pages.getPtr(key) orelse return error.UnknownPage;
        if (interactive) {
            if (page.preempted_interactive_refs == 0) return error.RefCountUnderflow;
            page.last_touch_tick = try self.nextTick();
            page.preempted_interactive_refs -= 1;
        } else {
            if (page.preempted_batch_refs == 0) return error.RefCountUnderflow;
            page.last_touch_tick = try self.nextTick();
            page.preempted_batch_refs -= 1;
        }
        if (keep_idle_prefix) page.idle_prefix = true;
    }

    pub fn touchPage(self: *SpillPlanner, key: SpillKey) !void {
        const page = self.pages.getPtr(key) orelse return error.UnknownPage;
        page.last_touch_tick = try self.nextTick();
    }

    pub fn removePage(self: *SpillPlanner, key: SpillKey) bool {
        return self.pages.remove(key);
    }

    pub fn eligibilityOf(self: *const SpillPlanner, key: SpillKey) ?PageEligibility {
        const page = self.pages.get(key) orelse return null;
        return page.eligibility();
    }

    pub fn payloadBytesOf(self: *const SpillPlanner, key: SpillKey) ?u64 {
        const page = self.pages.get(key) orelse return null;
        return page.payload_bytes;
    }

    pub fn dtypeOf(self: *const SpillPlanner, key: SpillKey) ?KvDtype {
        const page = self.pages.get(key) orelse return null;
        return page.kv_dtype;
    }

    /// Evaluates spill admission for one page without mutating planner or registry state.
    pub fn evaluateAdmission(
        self: *const SpillPlanner,
        key: SpillKey,
        trigger: Trigger,
        registry: *const EvictionRegistry,
    ) AdmissionResult {
        if (trigger == .none) return .{ .refuse = .trigger_inactive };
        const page = self.pages.get(key) orelse return .{ .refuse = .unknown_page };
        if (page.active_decode_refs > 0) return .{ .refuse = .active_decode_protected };
        const elig = page.eligibility();
        if (elig == .unowned) return .{ .refuse = .not_eligible };
        if (trigger == .preemption_idle_only and elig != .idle_prefix) {
            return .{ .refuse = .not_eligible };
        }
        if (registry.config.max_bytes == 0) return .{ .refuse = .zero_budget };
        if (page.payload_bytes > self.config.max_page_bytes or page.payload_bytes > registry.config.max_page_bytes) {
            return .{ .refuse = .oversized_page };
        }
        const enc = envelope.encodedSize(page.payload_bytes) catch return .{ .refuse = .oversized_page };
        if (enc > registry.config.max_bytes) return .{ .refuse = .oversized_page };
        if (registry.hasActiveTransfer(key)) return .{ .refuse = .transfer_in_flight };
        if (registry.isVerifiedResident(key, page.kv_dtype, enc)) return .{ .refuse = .already_resident_on_tier };
        return .{ .admit = page.retentionPriority().? };
    }

    /// Computes a deterministic, permutation-invariant spill plan up to `reclaim_target_bytes`.
    pub fn planSpill(
        self: *SpillPlanner,
        allocator: Allocator,
        trigger: Trigger,
        reclaim_target_bytes: u64,
        registry: *const EvictionRegistry,
    ) !SpillPlan {
        var plan = SpillPlan{ .allocator = allocator };
        errdefer plan.deinit();
        if (trigger == .none or reclaim_target_bytes == 0) {
            self.stats.plans_computed += 1;
            if (trigger == .none) self.stats.refused_trigger_inactive += 1;
            plan.shortfall_bytes = reclaim_target_bytes;
            return plan;
        }
        var delta: PlannerStats = .{ .plans_computed = 1 };
        var candidates: std.ArrayList(SpillAction) = .empty;
        defer candidates.deinit(allocator);
        var it = self.pages.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            const page = kv.value_ptr.*;
            switch (self.evaluateAdmission(key, trigger, registry)) {
                .admit => |priority| {
                    const enc = envelope.encodedSize(page.payload_bytes) catch continue;
                    try candidates.append(allocator, .{
                        .key = key,
                        .kv_dtype = page.kv_dtype,
                        .payload_bytes = page.payload_bytes,
                        .encoded_bytes = enc,
                        .priority = priority,
                        .eligibility = page.eligibility(),
                        .last_touch_tick = page.last_touch_tick,
                    });
                },
                .refuse => |reason| switch (reason) {
                    .active_decode_protected => {
                        plan.skipped_active_decode += 1;
                        delta.refused_active_decode += 1;
                    },
                    .already_resident_on_tier => {
                        plan.skipped_already_resident += 1;
                        delta.refused_already_resident += 1;
                    },
                    .transfer_in_flight => {
                        plan.skipped_in_flight += 1;
                        delta.refused_in_flight += 1;
                    },
                    .oversized_page, .zero_budget => {
                        plan.skipped_oversized += 1;
                        delta.refused_oversized += 1;
                    },
                    .not_eligible, .unknown_page => {
                        plan.skipped_not_eligible += 1;
                        delta.refused_not_eligible += 1;
                    },
                    .trigger_inactive => {},
                },
            }
        }
        std.mem.sort(SpillAction, candidates.items, {}, spillActionLessThan);
        const tier_cap = @min(self.config.max_bytes_per_plan, registry.config.max_bytes);
        for (candidates.items) |cand| {
            if (plan.planned_hbm_bytes >= reclaim_target_bytes) break;
            if (plan.actions.items.len >= self.config.max_pages_per_plan) break;
            const next_tier = std.math.add(u64, plan.planned_tier_bytes, cand.encoded_bytes) catch continue;
            if (next_tier > tier_cap) continue;
            try plan.actions.append(allocator, cand);
            plan.planned_hbm_bytes +|= cand.payload_bytes;
            plan.planned_tier_bytes = next_tier;
            delta.pages_admitted += 1;
        }
        plan.shortfall_bytes = if (plan.planned_hbm_bytes < reclaim_target_bytes)
            reclaim_target_bytes - plan.planned_hbm_bytes
        else
            0;
        self.stats.plans_computed += delta.plans_computed;
        self.stats.pages_admitted += delta.pages_admitted;
        self.stats.refused_active_decode += delta.refused_active_decode;
        self.stats.refused_already_resident += delta.refused_already_resident;
        self.stats.refused_in_flight += delta.refused_in_flight;
        self.stats.refused_oversized += delta.refused_oversized;
        self.stats.refused_not_eligible += delta.refused_not_eligible;
        return plan;
    }
};
