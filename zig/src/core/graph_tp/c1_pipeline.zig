//! C1 row planning and transactional 2:1 KV metadata, with no allocation during round transitions.
const std = @import("std");

pub const Identity = struct {
    request_id: u64,
    slot_id: u32,
    node_id: u32,

    pub fn less(a: Identity, b: Identity) bool {
        if (a.request_id != b.request_id) return a.request_id < b.request_id;
        if (a.slot_id != b.slot_id) return a.slot_id < b.slot_id;
        return a.node_id < b.node_id;
    }

    pub fn equal(a: Identity, b: Identity) bool {
        return a.request_id == b.request_id and a.slot_id == b.slot_id and a.node_id == b.node_id;
    }
};

pub const Request = struct {
    key: Identity,
    acceptance_probability: f32,
    max_draft_rows: u32,
};

pub const RoundBudget = struct {
    total_row_budget: u32,
    max_batch: u32,
    marginal_cutoff: f32 = 0.10,
};

pub const Allocation = struct {
    request: Request,
    draft_rows: u32 = 0,
    verify_rows: u32 = 1,
    next_probability: f32,

    fn less(_: void, a: Allocation, b: Allocation) bool {
        return Identity.less(a.request.key, b.request.key);
    }
};

pub const PlanView = struct {
    allocations: []const Allocation,
    total_rows: u32,
    draft_rows: u32,
};

/// Caller-owned stable scratch admits sorted requests first, then grants the highest marginal probability.
pub fn planInto(requests: []const Request, budget: RoundBudget, scratch: []Allocation) !PlanView {
    if (scratch.len < requests.len) return error.InsufficientScratch;
    for (requests, scratch[0..requests.len]) |request, *entry| entry.* = .{
        .request = request,
        .next_probability = request.acceptance_probability,
    };
    return planInPlace(scratch[0..requests.len], budget);
}

fn planInPlace(entries: []Allocation, budget: RoundBudget) !PlanView {
    @setFloatMode(.strict);
    if (!std.math.isFinite(budget.marginal_cutoff) or
        budget.marginal_cutoff < 0 or budget.marginal_cutoff > 1) return error.InvalidProbability;
    for (entries) |entry| {
        const p = entry.request.acceptance_probability;
        if (!std.math.isFinite(p) or p < 0 or p > 1) return error.InvalidProbability;
    }
    std.mem.sort(Allocation, entries, {}, Allocation.less);
    for (entries, 0..) |entry, i| {
        if (i > 0 and Identity.equal(entries[i - 1].request.key, entry.request.key))
            return error.DuplicateIdentity;
    }
    const batch = @min(entries.len, budget.max_batch, budget.total_row_budget);
    const admitted = entries[0..batch];
    var total: u32 = @intCast(batch);
    var drafts: u32 = 0;
    while (total < budget.total_row_budget) {
        var best: ?usize = null;
        for (admitted, 0..) |entry, i| {
            if (entry.draft_rows >= entry.request.max_draft_rows or
                entry.next_probability <= budget.marginal_cutoff) continue;
            if (best == null or entry.next_probability > admitted[best.?].next_probability) best = i;
        }
        const index = best orelse break;
        const entry = &admitted[index];
        entry.draft_rows += 1;
        entry.verify_rows += 1;
        entry.next_probability *= entry.request.acceptance_probability;
        total += 1;
        drafts += 1;
    }
    return .{ .allocations = admitted, .total_rows = total, .draft_rows = drafts };
}

/// Preparation convenience; the returned rows are immutable until deinit and all failure paths free storage.
pub const StepPlan = struct {
    storage: std.ArrayList(Allocation),
    view: PlanView,

    pub fn init(gpa: std.mem.Allocator, requests: []const Request, budget: RoundBudget) !StepPlan {
        var storage: std.ArrayList(Allocation) = .empty;
        errdefer storage.deinit(gpa);
        for (requests) |request| try storage.append(gpa, .{
            .request = request,
            .next_probability = request.acceptance_probability,
        });
        const view = try planInPlace(storage.items, budget);
        return .{ .storage = storage, .view = view };
    }

    pub fn deinit(self: *StepPlan, gpa: std.mem.Allocator) void {
        self.storage.deinit(gpa);
        self.* = undefined;
    }
};

pub const KvState = struct {
    committed_pos: u64,
    compressed_len: u64,
    pending_carry: u1,
    swa_ring_head: u32,
    lineage_gen_id: u64,
};

pub const Ticket = struct { key: Identity, lineage_gen_id: u64 };
pub const Phase = enum { idle, drafting, verifying, staged };

/// The caller owns branch-private KV payloads; these checkpoints restore lengths, carry ownership and ring head.
pub const KvRound = struct {
    key: Identity,
    state: KvState,
    checkpoint: KvState,
    swa_capacity: u32,
    draft_limit: u32 = 0,
    phase: Phase = .idle,

    pub fn init(key: Identity, state: KvState, swa_capacity: u32) !KvRound {
        if (swa_capacity == 0 or state.swa_ring_head >= swa_capacity or
            state.compressed_len != state.committed_pos / 2 or
            state.pending_carry != state.committed_pos % 2) return error.InvalidKvState;
        return .{ .key = key, .state = state, .checkpoint = state, .swa_capacity = swa_capacity };
    }

    pub fn begin(self: *KvRound, draft_limit: u32) !Ticket {
        if (self.phase != .idle) return error.RoundActive;
        const generation = std.math.add(u64, self.state.lineage_gen_id, 1) catch return error.LineageExhausted;
        _ = std.math.add(u64, self.state.committed_pos, draft_limit) catch return error.PositionOverflow;
        self.state.lineage_gen_id = generation;
        self.checkpoint = self.state;
        self.draft_limit = draft_limit;
        self.phase = .drafting;
        return .{ .key = self.key, .lineage_gen_id = generation };
    }

    fn check(self: *const KvRound, ticket: Ticket) !void {
        if (!Identity.equal(ticket.key, self.key) or ticket.lineage_gen_id != self.state.lineage_gen_id or
            self.phase == .idle) return error.StaleLineage;
    }

    pub fn verify(self: *KvRound, ticket: Ticket) !void {
        try self.check(ticket);
        if (self.phase != .drafting) return error.InvalidPhase;
        self.phase = .verifying;
    }

    /// Acceptance is a prefix of the draft; tentative metadata remains rollbackable until commit.
    pub fn accept(self: *KvRound, ticket: Ticket, accepted: u32) !void {
        try self.check(ticket);
        if (self.phase != .verifying) return error.InvalidPhase;
        if (accepted > self.draft_limit) return error.AcceptanceOverflow;
        const position = std.math.add(u64, self.checkpoint.committed_pos, accepted) catch
            return error.PositionOverflow;
        self.state.committed_pos = position;
        self.state.compressed_len = position / 2;
        self.state.pending_carry = @intCast(position % 2);
        self.state.swa_ring_head = @intCast((@as(u64, self.checkpoint.swa_ring_head) + accepted) %
            self.swa_capacity);
        self.phase = .staged;
    }

    pub fn commit(self: *KvRound, ticket: Ticket) !void {
        try self.check(ticket);
        if (self.phase != .staged) return error.InvalidPhase;
        self.phase = .idle;
    }

    pub fn rollback(self: *KvRound, ticket: Ticket) !void {
        try self.check(ticket);
        self.state = self.checkpoint;
        self.phase = .idle;
    }
};
