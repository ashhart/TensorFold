const std = @import("std");
const SlotPolicy = @import("config.zig").SlotPolicy;
const types = @import("types.zig");
const Slot = types.Slot;
const SlotId = types.SlotId;

pub const SlotTable = struct {
    allocator: std.mem.Allocator,
    policy: SlotPolicy,
    slots: []?Slot,
    active_count: u16 = 0,
    decode_count: u16 = 0,
    pages_held: u32 = 0,
    counters: types.Counters = .{},

    pub fn init(allocator: std.mem.Allocator, policy: SlotPolicy) !SlotTable {
        try policy.validate();
        const slots = try allocator.alloc(?Slot, policy.max_slots);
        @memset(slots, null);
        return .{ .allocator = allocator, .policy = policy, .slots = slots };
    }

    pub fn deinit(self: *SlotTable) void {
        self.allocator.free(self.slots);
        self.* = undefined;
    }

    pub fn get(self: *const SlotTable, request_id: u64) ?Slot {
        const id = self.find(request_id) orelse return null;
        return self.slots[id];
    }

    pub fn admit(self: *SlotTable, req: types.AdmitReq) !SlotId {
        if (self.find(req.request_id) != null) return error.DuplicateRequest;
        if (req.phase == .prefill and req.committed_tokens > req.total_prompt_tokens)
            return error.InvalidProgress;
        if (req.phase == .decode and req.committed_tokens < req.total_prompt_tokens)
            return error.PromptIncomplete;
        const active = try std.math.add(u16, self.active_count, 1);
        if (active > self.policy.max_slots) return error.SlotsFull;
        const prefills = try std.math.sub(u16, self.active_count, self.decode_count);
        const prefill_limit = try std.math.sub(u16, self.policy.max_slots, self.policy.reserved_decode_slots);
        if (req.phase == .prefill and prefills >= prefill_limit) return error.DecodeReserved;
        const decodes = if (req.phase == .decode) try self.nextDecodeCount() else self.decode_count;
        const pages = try std.math.add(u32, self.pages_held, req.kv_pages_held);
        if (pages > self.policy.kv_page_capacity) return error.InsufficientPages;
        const free = try std.math.sub(u32, self.policy.kv_page_capacity, pages);
        if (req.phase == .prefill and free < self.policy.min_free_kv_pages_for_prefill)
            return error.PrefillPageReserve;
        const admitted = try std.math.add(u64, self.counters.admitted, 1);
        for (self.slots, 0..) |slot, index| {
            if (slot != null) continue;
            const id: SlotId = @intCast(index);
            self.slots[index] = .{
                .slot_id = id,
                .request_id = req.request_id,
                .phase = req.phase,
                .committed_tokens = req.committed_tokens,
                .total_prompt_tokens = req.total_prompt_tokens,
                .kv_pages_held = req.kv_pages_held,
                .priority_rank = req.priority_rank,
                .admitted_tick = req.admitted_tick,
                .exactness_seal = req.exactness_seal,
                .pinned = req.pinned,
            };
            self.active_count = active;
            self.decode_count = decodes;
            self.pages_held = pages;
            self.counters.admitted = admitted;
            return id;
        }
        return error.SlotsFull;
    }

    // Planning records work offered, while commitTokens records only work the caller has executed and sealed.
    pub fn planStep(self: *SlotTable, out_actions: []types.StepAction) !types.StepPlan {
        return self.planStepWithPrefillCap(self.policy.max_step_tokens, out_actions);
    }

    // Caps prefill tokens for callers enforcing an external decode latency ceiling without altering decode order.
    pub fn planStepWithPrefillCap(self: *SlotTable, prefill_cap: u32, out_actions: []types.StepAction) !types.StepPlan {
        var actions: [256]types.StepAction = undefined;
        var order: [256]Slot = undefined;
        const count = try self.ordered(&order, false);
        var plan: types.StepPlan = .{};
        const decode_cost = try std.math.mul(u32, self.decode_count, self.policy.decode_token_cost_per_slot);
        if (decode_cost > self.policy.max_step_tokens) return error.DecodeBudgetExceeded;
        for (order[0..count]) |slot| {
            if (slot.phase != .decode) continue;
            try appendAction(&actions, &plan, slot, 1, self.policy.decode_token_cost_per_slot);
        }
        var remaining = @min(try std.math.sub(u32, self.policy.max_step_tokens, plan.token_cost), prefill_cap);
        for (order[0..count]) |slot| {
            if (slot.phase != .prefill or remaining == 0) continue;
            const pending = try std.math.sub(u64, slot.total_prompt_tokens, slot.committed_tokens);
            const tokens: u32 = @intCast(@min(pending, remaining, self.policy.prefill_chunk_cap_tokens));
            if (tokens == 0) continue;
            try appendAction(&actions, &plan, slot, tokens, tokens);
            remaining = try std.math.sub(u32, remaining, tokens);
        }
        if (out_actions.len < plan.action_count) return error.OutputTooSmall;
        const steps = try std.math.add(u64, self.counters.planned_steps, 1);
        const cost = try std.math.add(u64, self.counters.planned_token_cost, plan.token_cost);
        @memcpy(out_actions[0..plan.action_count], actions[0..plan.action_count]);
        self.counters.planned_steps = steps;
        self.counters.planned_token_cost = cost;
        return plan;
    }

    pub fn previewPrefillTokens(self: *const SlotTable, prefill_cap: u32) !u32 {
        var order: [256]Slot = undefined;
        const count = try self.ordered(&order, false);
        const decode_cost = try std.math.mul(u32, self.decode_count, self.policy.decode_token_cost_per_slot);
        if (decode_cost > self.policy.max_step_tokens) return error.DecodeBudgetExceeded;
        var remaining = @min(try std.math.sub(u32, self.policy.max_step_tokens, decode_cost), prefill_cap);
        var scheduled: u32 = 0;
        for (order[0..count]) |slot| {
            if (slot.phase != .prefill or remaining == 0) continue;
            const pending = try std.math.sub(u64, slot.total_prompt_tokens, slot.committed_tokens);
            const tokens: u32 = @intCast(@min(pending, remaining, self.policy.prefill_chunk_cap_tokens));
            if (tokens == 0) continue;
            scheduled = try std.math.add(u32, scheduled, tokens);
            remaining = try std.math.sub(u32, remaining, tokens);
        }
        return scheduled;
    }

    // needed_pages is an amount to release, independent of the current free-page count.
    pub fn preemptForMemory(self: *SlotTable, needed_pages: u32, out_victims: []types.PreemptReceipt) !types.PreemptSummary {
        if (needed_pages == 0) return .{};
        var candidates: [256]Slot = undefined;
        const count = try self.ordered(&candidates, true);
        var selected: [256]bool = @splat(false);
        var victims: [256]types.PreemptReceipt = undefined;
        var summary: types.PreemptSummary = .{};
        var decodes: u16 = 0;
        while (summary.released_kv_pages < needed_pages) {
            const remaining = try std.math.sub(u32, needed_pages, summary.released_kv_pages);
            var best: ?usize = null;
            for (candidates[0..count], 0..) |slot, i| {
                if (selected[i] or slot.pinned or slot.kv_pages_held == 0) continue;
                if (best) |old| {
                    if (victimClass(slot) != victimClass(candidates[old])) continue;
                    const old_pages = candidates[old].kv_pages_held;
                    const fits = slot.kv_pages_held <= remaining;
                    const old_fits = old_pages <= remaining;
                    if (fits and !old_fits) best = i;
                    if (!fits and !old_fits and slot.kv_pages_held < old_pages) best = i;
                } else best = i;
            }
            const i = best orelse return error.InsufficientPreemptiblePages;
            const slot = candidates[i];
            selected[i] = true;
            victims[summary.victim_count] = .{
                .request_id = slot.request_id,
                .slot_id = slot.slot_id,
                .preserved_committed_tokens = slot.committed_tokens,
                .released_kv_pages = slot.kv_pages_held,
                .exactness_seal = slot.exactness_seal,
            };
            summary.victim_count = try std.math.add(u16, summary.victim_count, 1);
            summary.released_kv_pages = try std.math.add(u32, summary.released_kv_pages, slot.kv_pages_held);
        }
        @memset(&selected, false);
        var cursor = summary.victim_count;
        while (cursor != 0) {
            cursor = try std.math.sub(u16, cursor, 1);
            const without = try std.math.sub(u32, summary.released_kv_pages, victims[cursor].released_kv_pages);
            if (without < needed_pages) continue;
            selected[cursor] = true;
            summary.released_kv_pages = without;
        }
        var kept: u16 = 0;
        for (victims[0..summary.victim_count], 0..) |victim, i| {
            if (selected[i]) continue;
            victims[kept] = victim;
            kept = try std.math.add(u16, kept, 1);
            summary.preserved_committed_tokens = try std.math.add(u64, summary.preserved_committed_tokens, victim.preserved_committed_tokens);
            if (self.slots[victim.slot_id].?.phase == .decode) decodes = try std.math.add(u16, decodes, 1);
        }
        summary.victim_count = kept;
        if (out_victims.len < summary.victim_count) return error.OutputTooSmall;
        const active = try std.math.sub(u16, self.active_count, summary.victim_count);
        const decode_count = try std.math.sub(u16, self.decode_count, decodes);
        const pages = try std.math.sub(u32, self.pages_held, summary.released_kv_pages);
        var counters = self.counters;
        counters.preempted = try std.math.add(u64, counters.preempted, summary.victim_count);
        counters.preserved_tokens = try std.math.add(u64, counters.preserved_tokens, summary.preserved_committed_tokens);
        counters.released_pages = try std.math.add(u64, counters.released_pages, summary.released_kv_pages);
        @memcpy(out_victims[0..summary.victim_count], victims[0..summary.victim_count]);
        for (victims[0..summary.victim_count]) |victim| self.slots[victim.slot_id] = null;
        self.active_count = active;
        self.decode_count = decode_count;
        self.pages_held = pages;
        self.counters = counters;
        return summary;
    }

    // Stable physical order makes the second compaction a no-op and keeps every surviving record intact.
    pub fn compactDense(self: *SlotTable, out_moves: []types.SlotMove) !types.CompactSummary {
        var dense: [256]?Slot = @splat(null);
        var moves: [256]types.SlotMove = undefined;
        var destination: u16 = 0;
        var moved: u16 = 0;
        for (self.slots, 0..) |entry, index| {
            var slot = entry orelse continue;
            if (slot.slot_id != index) return error.SlotIndexMismatch;
            if (slot.slot_id != destination) {
                moves[moved] = .{ .request_id = slot.request_id, .from = slot.slot_id, .to = destination };
                moved = try std.math.add(u16, moved, 1);
            }
            slot.slot_id = destination;
            dense[destination] = slot;
            destination = try std.math.add(u16, destination, 1);
        }
        if (destination != self.active_count) return error.InvalidSlotCount;
        if (out_moves.len < moved) return error.OutputTooSmall;
        var counters = self.counters;
        if (moved != 0) {
            counters.compactions = try std.math.add(u64, counters.compactions, 1);
            counters.moved_slots = try std.math.add(u64, counters.moved_slots, moved);
        }
        @memcpy(out_moves[0..moved], moves[0..moved]);
        @memcpy(self.slots, dense[0..self.slots.len]);
        self.counters = counters;
        return .{ .move_count = moved, .active_count = destination };
    }

    pub fn transitionToDecode(self: *SlotTable, request_id: u64) !void {
        const id = self.find(request_id) orelse return error.UnknownRequest;
        var slot = self.slots[id].?;
        if (slot.phase == .decode) return error.AlreadyDecoding;
        if (slot.committed_tokens != slot.total_prompt_tokens) return error.PromptIncomplete;
        const count = try self.nextDecodeCount();
        const transitioned = try std.math.add(u64, self.counters.transitioned, 1);
        slot.phase = .decode;
        self.slots[id] = slot;
        self.decode_count = count;
        self.counters.transitioned = transitioned;
    }

    pub fn commitTokens(self: *SlotTable, request_id: u64, tokens: u64, exactness_seal: [32]u8) !void {
        const id = self.find(request_id) orelse return error.UnknownRequest;
        var slot = self.slots[id].?;
        const committed = try std.math.add(u64, slot.committed_tokens, tokens);
        if (slot.phase == .prefill and committed > slot.total_prompt_tokens) return error.InvalidProgress;
        const total = try std.math.add(u64, self.counters.committed_tokens, tokens);
        slot.committed_tokens = committed;
        slot.exactness_seal = exactness_seal;
        self.slots[id] = slot;
        self.counters.committed_tokens = total;
    }

    pub fn finish(self: *SlotTable, request_id: u64) !void {
        const id = self.find(request_id) orelse return error.UnknownRequest;
        const slot = self.slots[id].?;
        const active = try std.math.sub(u16, self.active_count, 1);
        const decodes = if (slot.phase == .decode) try std.math.sub(u16, self.decode_count, 1) else self.decode_count;
        const pages = try std.math.sub(u32, self.pages_held, slot.kv_pages_held);
        const finished = try std.math.add(u64, self.counters.finished, 1);
        const tokens = try std.math.add(u64, self.counters.finished_tokens, slot.committed_tokens);
        self.slots[id] = null;
        self.active_count = active;
        self.decode_count = decodes;
        self.pages_held = pages;
        self.counters.finished = finished;
        self.counters.finished_tokens = tokens;
    }

    fn nextDecodeCount(self: *const SlotTable) !u16 {
        const count = try std.math.add(u16, self.decode_count, 1);
        const cost = try std.math.mul(u32, count, self.policy.decode_token_cost_per_slot);
        if (cost > self.policy.max_step_tokens) return error.DecodeBudgetExceeded;
        return count;
    }

    fn find(self: *const SlotTable, request_id: u64) ?SlotId {
        for (self.slots, 0..) |slot, index| {
            if (slot) |active| {
                if (active.request_id == request_id) return @intCast(index);
            }
        }
        return null;
    }

    fn ordered(self: *const SlotTable, out: *[256]Slot, victims: bool) !usize {
        var count: usize = 0;
        for (self.slots) |entry| {
            if (entry) |slot| {
                out[count] = slot;
                count = try std.math.add(usize, count, 1);
            }
        }
        std.mem.sort(Slot, out[0..count], victims, less);
        return count;
    }
};

fn appendAction(actions: *[256]types.StepAction, plan: *types.StepPlan, slot: Slot, tokens: u32, cost: u32) !void {
    actions[plan.action_count] = .{
        .request_id = slot.request_id,
        .slot_id = slot.slot_id,
        .phase = slot.phase,
        .token_count = tokens,
        .budget_cost = cost,
    };
    plan.action_count = try std.math.add(u16, plan.action_count, 1);
    if (slot.phase == .decode) {
        plan.decode_count = try std.math.add(u16, plan.decode_count, 1);
    } else plan.prefill_count = try std.math.add(u16, plan.prefill_count, 1);
    plan.token_cost = try std.math.add(u32, plan.token_cost, cost);
}

fn victimClass(slot: Slot) u8 {
    return if (slot.phase == .decode) 2 else if (slot.committed_tokens == 0) 0 else 1;
}

fn less(victims: bool, a: Slot, b: Slot) bool {
    if (victims) {
        const a_class = victimClass(a);
        const b_class = victimClass(b);
        if (a_class != b_class) return a_class < b_class;
        if (a.priority_rank != b.priority_rank) return a.priority_rank > b.priority_rank;
        if (a.admitted_tick != b.admitted_tick) return a.admitted_tick > b.admitted_tick;
        if (a.phase == .prefill and a.committed_tokens != b.committed_tokens)
            return a.committed_tokens < b.committed_tokens;
        return a.request_id > b.request_id;
    }
    if (a.priority_rank != b.priority_rank) return a.priority_rank < b.priority_rank;
    if (a.admitted_tick != b.admitted_tick) return a.admitted_tick < b.admitted_tick;
    return a.request_id < b.request_id;
}
