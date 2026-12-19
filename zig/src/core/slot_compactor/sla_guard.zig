const std = @import("std");
const SlotTable = @import("compactor.zig").SlotTable;
const types = @import("types.zig");

pub const SlaPolicy = struct {
    max_tenants: u16,
    base_step_us: u32,
    per_decode_token_us: u32,
    per_prefill_token_us: u32,
    default_itl_budget_us: u32,
    max_prefill_tokens_per_step: u32,

    pub fn validate(self: SlaPolicy) !void {
        if (self.max_tenants == 0 or self.max_tenants > 256) return error.InvalidTenantCount;
        if (self.per_decode_token_us == 0) return error.InvalidDecodeLatency;
        if (self.per_prefill_token_us == 0) return error.InvalidPrefillLatency;
        if (self.default_itl_budget_us == 0 or self.default_itl_budget_us < self.base_step_us)
            return error.InvalidItlBudget;
        if (self.max_prefill_tokens_per_step == 0) return error.InvalidPrefillCap;
    }
};

pub const TenantQuota = struct {
    tenant_id: u64,
    max_slots: u16,
    max_kv_pages: u32,
    max_decode_itl_us: u32,
    guaranteed_decode_slots: u16 = 0,
    weight: u16 = 1,

    pub fn validate(self: TenantQuota, policy: SlaPolicy) !void {
        if (self.max_slots == 0 or self.max_slots > 256) return error.InvalidSlotQuota;
        if (self.max_kv_pages == 0) return error.InvalidPageQuota;
        if (self.max_decode_itl_us == 0 or self.max_decode_itl_us < policy.base_step_us)
            return error.InvalidItlBudget;
        if (self.guaranteed_decode_slots > self.max_slots) return error.InvalidDecodeGuarantee;
        if (self.weight == 0) return error.InvalidWeight;
    }
};

pub const TenantUsage = struct {
    quota: TenantQuota,
    active_slots: u16 = 0,
    decode_slots: u16 = 0,
    kv_pages_held: u32 = 0,
    admitted: u64 = 0,
    sla_throttled_steps: u64 = 0,
    throttled_prefill_tokens: u64 = 0,
};

pub const StepLatencyBudget = struct {
    effective_itl_budget_us: u32,
    decode_step_us: u32,
    remaining_prefill_us: u32,
    max_safe_prefill_tokens: u32,
    active_decodes: u16,
    decode_sla_saturated: bool,
};

pub const SlaStepResult = struct {
    plan: types.StepPlan,
    budget: StepLatencyBudget,
    estimated_step_us: u32,
    prefill_tokens_planned: u32,
    throttled_prefill_tokens: u32,
};

pub const SlaCounters = struct {
    guarded_steps: u64 = 0,
    throttled_steps: u64 = 0,
    throttled_prefill_tokens: u64 = 0,
};

const RequestBinding = struct {
    request_id: u64,
    tenant_index: u16,
};

pub const SlaGuard = struct {
    allocator: std.mem.Allocator,
    policy: SlaPolicy,
    tenants: []?TenantUsage,
    bindings: [256]?RequestBinding = @splat(null),
    tenant_count: u16 = 0,
    counters: SlaCounters = .{},

    pub fn init(allocator: std.mem.Allocator, policy: SlaPolicy) !SlaGuard {
        try policy.validate();
        const tenants = try allocator.alloc(?TenantUsage, policy.max_tenants);
        @memset(tenants, null);
        return .{ .allocator = allocator, .policy = policy, .tenants = tenants };
    }

    pub fn deinit(self: *SlaGuard) void {
        self.allocator.free(self.tenants);
        self.* = undefined;
    }

    pub fn registerTenant(self: *SlaGuard, quota: TenantQuota) !void {
        try quota.validate(self.policy);
        if (self.findTenant(quota.tenant_id) != null) return error.DuplicateTenant;
        const next_count = try std.math.add(u16, self.tenant_count, 1);
        if (next_count > self.policy.max_tenants) return error.TenantsFull;
        var guaranteed: u16 = quota.guaranteed_decode_slots;
        for (self.tenants) |entry| {
            if (entry) |usage| guaranteed = try std.math.add(u16, guaranteed, usage.quota.guaranteed_decode_slots);
        }
        if (guaranteed > 256) return error.DecodeGuaranteeOverflow;
        for (self.tenants) |*slot| {
            if (slot.* != null) continue;
            slot.* = .{ .quota = quota };
            self.tenant_count = next_count;
            return;
        }
        return error.TenantsFull;
    }

    pub fn unregisterTenant(self: *SlaGuard, tenant_id: u64) !void {
        const index = self.findTenant(tenant_id) orelse return error.UnknownTenant;
        const usage = self.tenants[index].?;
        if (usage.active_slots != 0) return error.TenantActive;
        self.tenant_count = try std.math.sub(u16, self.tenant_count, 1);
        self.tenants[index] = null;
    }

    pub fn tenantUsage(self: *const SlaGuard, tenant_id: u64) ?TenantUsage {
        const index = self.findTenant(tenant_id) orelse return null;
        return self.tenants[index];
    }

    pub fn ownerOf(self: *const SlaGuard, request_id: u64) ?u64 {
        const idx = self.findBinding(request_id) orelse return null;
        const tenant_idx = self.bindings[idx].?.tenant_index;
        return if (self.tenants[tenant_idx]) |usage| usage.quota.tenant_id else null;
    }

    // Derives the tightest active decode ITL ceiling and exact integer prefill token cap for the step.
    pub fn computeLatencyBudget(self: *const SlaGuard, table: *const SlotTable) !StepLatencyBudget {
        const effective_itl = self.activeDecodeItlCeiling(null);
        const decode_us = try std.math.mul(u32, table.decode_count, self.policy.per_decode_token_us);
        const decode_step_us = try std.math.add(u32, self.policy.base_step_us, decode_us);
        if (decode_step_us > effective_itl) return error.DecodeSlaExceeded;
        const remaining_us = try std.math.sub(u32, effective_itl, decode_step_us);
        const raw_prefill = remaining_us / self.policy.per_prefill_token_us;
        const max_safe = @min(raw_prefill, self.policy.max_prefill_tokens_per_step);
        return .{
            .effective_itl_budget_us = effective_itl,
            .decode_step_us = decode_step_us,
            .remaining_prefill_us = remaining_us,
            .max_safe_prefill_tokens = max_safe,
            .active_decodes = table.decode_count,
            .decode_sla_saturated = max_safe == 0,
        };
    }

    pub fn admitChecked(self: *SlaGuard, table: *SlotTable, tenant_id: u64, req: types.AdmitReq) !types.SlotId {
        const ti = self.findTenant(tenant_id) orelse return error.UnknownTenant;
        if (self.findBinding(req.request_id) != null) return error.DuplicateRequest;
        var usage = self.tenants[ti].?;
        const next_slots = try std.math.add(u16, usage.active_slots, 1);
        if (next_slots > usage.quota.max_slots) return error.TenantSlotQuotaExceeded;
        const next_pages = try std.math.add(u32, usage.kv_pages_held, req.kv_pages_held);
        if (next_pages > usage.quota.max_kv_pages) return error.TenantPageQuotaExceeded;
        const next_admitted = try std.math.add(u64, usage.admitted, 1);
        const next_decodes = if (req.phase == .decode) try std.math.add(u16, usage.decode_slots, 1) else usage.decode_slots;
        if (req.phase == .prefill) {
            const active_after = try std.math.add(u16, table.active_count, 1);
            if (active_after > table.policy.max_slots) return error.SlotsFull;
            const free_after = try std.math.sub(u16, table.policy.max_slots, active_after);
            if (free_after < try self.unfilledDecodeGuarantees()) return error.TenantDecodeReserved;
        } else {
            try self.checkDecodeAdmissionSla(table, usage.quota.max_decode_itl_us);
        }
        const bind_idx = self.freeBindingIndex() orelse return error.SlotsFull;
        const slot_id = try table.admit(req);
        usage.active_slots = next_slots;
        usage.decode_slots = next_decodes;
        usage.kv_pages_held = next_pages;
        usage.admitted = next_admitted;
        self.tenants[ti] = usage;
        self.bindings[bind_idx] = .{ .request_id = req.request_id, .tenant_index = ti };
        return slot_id;
    }

    pub fn transitionToDecodeChecked(self: *SlaGuard, table: *SlotTable, request_id: u64) !void {
        const bi = self.findBinding(request_id) orelse return error.UnknownRequest;
        const ti = self.bindings[bi].?.tenant_index;
        var usage = self.tenants[ti] orelse return error.UnknownTenant;
        const slot = table.get(request_id) orelse return error.UnknownRequest;
        if (slot.phase == .decode) return error.AlreadyDecoding;
        try self.checkDecodeAdmissionSla(table, usage.quota.max_decode_itl_us);
        const next_decodes = try std.math.add(u16, usage.decode_slots, 1);
        try table.transitionToDecode(request_id);
        usage.decode_slots = next_decodes;
        self.tenants[ti] = usage;
    }

    pub fn finishChecked(self: *SlaGuard, table: *SlotTable, request_id: u64) !void {
        const bi = self.findBinding(request_id) orelse return error.UnknownRequest;
        const ti = self.bindings[bi].?.tenant_index;
        var usage = self.tenants[ti] orelse return error.UnknownTenant;
        const slot = table.get(request_id) orelse return error.UnknownRequest;
        const next_slots = try std.math.sub(u16, usage.active_slots, 1);
        const next_decodes = if (slot.phase == .decode) try std.math.sub(u16, usage.decode_slots, 1) else usage.decode_slots;
        const next_pages = try std.math.sub(u32, usage.kv_pages_held, slot.kv_pages_held);
        try table.finish(request_id);
        usage.active_slots = next_slots;
        usage.decode_slots = next_decodes;
        usage.kv_pages_held = next_pages;
        self.tenants[ti] = usage;
        self.bindings[bi] = null;
    }

    // Snapshots active phases before preemption so tenant decode and page totals stay exact on commit.
    pub fn preemptChecked(
        self: *SlaGuard,
        table: *SlotTable,
        needed_pages: u32,
        out_victims: []types.PreemptReceipt,
    ) !types.PreemptSummary {
        var phases: [256]?types.Phase = @splat(null);
        for (self.bindings, 0..) |entry, i| {
            if (entry) |binding| {
                if (table.get(binding.request_id)) |slot| phases[i] = slot.phase;
            }
        }
        const summary = try table.preemptForMemory(needed_pages, out_victims);
        for (out_victims[0..summary.victim_count]) |victim| {
            const bi = self.findBinding(victim.request_id) orelse continue;
            const ti = self.bindings[bi].?.tenant_index;
            if (self.tenants[ti]) |*usage| {
                if (usage.active_slots > 0) usage.active_slots -= 1;
                if (phases[bi] == .decode and usage.decode_slots > 0) usage.decode_slots -= 1;
                usage.kv_pages_held -|= victim.released_kv_pages;
            }
            self.bindings[bi] = null;
        }
        return summary;
    }

    pub fn planSlaGuardedStep(
        self: *SlaGuard,
        table: *SlotTable,
        out_actions: []types.StepAction,
    ) !SlaStepResult {
        const budget = try self.computeLatencyBudget(table);
        const unthrottled = try table.previewPrefillTokens(table.policy.max_step_tokens);
        const planned_prefill = try table.previewPrefillTokens(budget.max_safe_prefill_tokens);
        const throttled = try std.math.sub(u32, unthrottled, planned_prefill);
        const prefill_us = try std.math.mul(u32, planned_prefill, self.policy.per_prefill_token_us);
        const estimated_us = try std.math.add(u32, budget.decode_step_us, prefill_us);
        if (estimated_us > budget.effective_itl_budget_us) return error.DecodeSlaExceeded;
        var next_counters = self.counters;
        next_counters.guarded_steps = try std.math.add(u64, next_counters.guarded_steps, 1);
        if (throttled > 0) {
            next_counters.throttled_steps = try std.math.add(u64, next_counters.throttled_steps, 1);
            next_counters.throttled_prefill_tokens = try std.math.add(u64, next_counters.throttled_prefill_tokens, throttled);
            for (self.tenants) |entry| {
                const usage = entry orelse continue;
                if (usage.decode_slots == 0) continue;
                _ = try std.math.add(u64, usage.sla_throttled_steps, 1);
                _ = try std.math.add(u64, usage.throttled_prefill_tokens, throttled);
            }
        }
        const plan = try table.planStepWithPrefillCap(budget.max_safe_prefill_tokens, out_actions);
        self.counters = next_counters;
        if (throttled > 0) {
            for (self.tenants) |*entry| {
                if (entry.*) |*usage| {
                    if (usage.decode_slots == 0) continue;
                    usage.sla_throttled_steps += 1;
                    usage.throttled_prefill_tokens += throttled;
                }
            }
        }
        return .{
            .plan = plan,
            .budget = budget,
            .estimated_step_us = estimated_us,
            .prefill_tokens_planned = planned_prefill,
            .throttled_prefill_tokens = throttled,
        };
    }

    fn checkDecodeAdmissionSla(self: *const SlaGuard, table: *const SlotTable, candidate_itl_us: u32) !void {
        const next_decodes = try std.math.add(u16, table.decode_count, 1);
        const ceiling = self.activeDecodeItlCeiling(candidate_itl_us);
        const decode_us = try std.math.mul(u32, next_decodes, self.policy.per_decode_token_us);
        const step_us = try std.math.add(u32, self.policy.base_step_us, decode_us);
        if (step_us > ceiling) return error.DecodeSlaExceeded;
    }

    fn activeDecodeItlCeiling(self: *const SlaGuard, candidate_itl_us: ?u32) u32 {
        var ceiling: ?u32 = candidate_itl_us;
        for (self.tenants) |entry| {
            const usage = entry orelse continue;
            if (usage.decode_slots == 0) continue;
            ceiling = if (ceiling) |cur| @min(cur, usage.quota.max_decode_itl_us) else usage.quota.max_decode_itl_us;
        }
        return ceiling orelse self.policy.default_itl_budget_us;
    }

    fn unfilledDecodeGuarantees(self: *const SlaGuard) !u16 {
        var total: u16 = 0;
        for (self.tenants) |entry| {
            const usage = entry orelse continue;
            if (usage.decode_slots >= usage.quota.guaranteed_decode_slots) continue;
            const gap = usage.quota.guaranteed_decode_slots - usage.decode_slots;
            total = try std.math.add(u16, total, gap);
        }
        return total;
    }

    fn findTenant(self: *const SlaGuard, tenant_id: u64) ?u16 {
        for (self.tenants, 0..) |entry, i| {
            if (entry) |usage| {
                if (usage.quota.tenant_id == tenant_id) return @intCast(i);
            }
        }
        return null;
    }

    fn findBinding(self: *const SlaGuard, request_id: u64) ?usize {
        for (self.bindings, 0..) |entry, i| {
            if (entry) |binding| {
                if (binding.request_id == request_id) return i;
            }
        }
        return null;
    }

    fn freeBindingIndex(self: *const SlaGuard) ?usize {
        for (self.bindings, 0..) |entry, i| {
            if (entry == null) return i;
        }
        return null;
    }
};
