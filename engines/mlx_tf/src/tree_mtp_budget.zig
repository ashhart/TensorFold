//! Pure-integer Tree-MTP draft topology planner, KV-headroom clamp, and session acceptance ledger.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tree = @import("tree_steps.zig");
const bounds = @import("verify_tree_bounds.zig");

pub const max_rows = tree.max_rows;
pub const slot_limit = tree.slot_limit;

pub const Error = error{
    InvalidBudgetConfig,
    EmptyCandidates,
    InvalidTopology,
    DuplicateSiblingToken,
    KvHeadroomExhausted,
    GenerationBudgetExhausted,
    TargetLengthMismatch,
    SessionAlreadyExists,
    UnknownSession,
    CounterOverflow,
};

pub const RegistryError = Error || Allocator.Error;

/// Pure-integer static resource limits for Tree-MTP speculative rounds (0 floating-point fields).
pub const BudgetConfig = struct {
    max_nodes: u64 = 16,
    max_depth: u64 = 8,
    max_width: u64 = 4,
    max_branch_slots: u64 = slot_limit,
    verify_row_limit: u64 = max_rows,
    kv_capacity: u64,
    reserved_tail_tokens: u64 = 0,

    pub fn validate(cfg: BudgetConfig) Error!void {
        if (cfg.max_nodes == 0 or cfg.max_nodes > max_rows) return error.InvalidBudgetConfig;
        if (cfg.max_width == 0 or cfg.max_width > max_rows) return error.InvalidBudgetConfig;
        if (cfg.max_depth >= max_rows) return error.InvalidBudgetConfig;
        if (cfg.max_branch_slots > slot_limit) return error.InvalidBudgetConfig;
        if (cfg.verify_row_limit == 0 or cfg.verify_row_limit > max_rows) return error.InvalidBudgetConfig;
        if (cfg.kv_capacity == 0 or cfg.reserved_tail_tokens >= cfg.kv_capacity) return error.InvalidBudgetConfig;
    }

    pub fn usableKv(cfg: BudgetConfig) u64 {
        return cfg.kv_capacity -| cfg.reserved_tail_tokens;
    }
};

/// Clamped per-round integer budget guaranteed never to overshoot KV capacity or max_new.
pub const RoundAllowance = struct {
    kv_used: u64,
    usable_kv: u64,
    kv_headroom: u64,
    allowed_nodes: u32,
    allowed_depth: u32,
    allowed_width: u32,
    allowed_branch_slots: u32,
    clamped_by_kv: bool,
    clamped_by_max_new: bool,
};

pub fn computeRoundAllowance(cfg: BudgetConfig, kv_used: u64, remaining_max_new: u64) Error!RoundAllowance {
    try cfg.validate();
    if (remaining_max_new == 0) return error.GenerationBudgetExhausted;
    const usable = cfg.usableKv();
    if (kv_used >= usable) return error.KvHeadroomExhausted;
    const headroom = usable - kv_used;

    const nominal_nodes = @min(@min(cfg.max_nodes, cfg.verify_row_limit), @as(u64, max_rows));
    const clamped_nodes = @min(nominal_nodes, headroom);
    const depth_from_kv = headroom - 1;
    const depth_from_gen = remaining_max_new - 1;
    const depth_cap = @min(depth_from_kv, depth_from_gen);
    const clamped_depth = @min(cfg.max_depth, depth_cap);

    return .{
        .kv_used = kv_used,
        .usable_kv = usable,
        .kv_headroom = headroom,
        .allowed_nodes = @intCast(clamped_nodes),
        .allowed_depth = @intCast(clamped_depth),
        .allowed_width = @intCast(@min(cfg.max_width, clamped_nodes)),
        .allowed_branch_slots = @intCast(@min(cfg.max_branch_slots, @as(u64, slot_limit))),
        .clamped_by_kv = (clamped_nodes < nominal_nodes) or (depth_from_kv < cfg.max_depth),
        .clamped_by_max_new = depth_from_gen < @min(cfg.max_depth, depth_from_kv),
    };
}

/// Caller-proposed draft node ordered topologically (root at index 0 with parent_idx == -1).
pub const CandidateNode = struct {
    parent_idx: i32,
    token_id: u32,
    score_q16: u64,
};

/// Admitted, prefix-closed, KV-clamped draft tree ready for target verification.
pub const PlannedTree = struct {
    node_count: u32,
    max_depth_used: u32,
    branch_slots_used: u32,
    kv_used_before: u64,
    kv_peak_during_verify: u64,
    usable_kv: u64,
    remaining_max_new: u64,
    clamped_by_kv: bool,
    clamped_by_branch_slots: bool,
    parents: [max_rows]i32,
    tokens: [max_rows]u32,
    depths: [max_rows]u32,
    steps: [max_rows]u32,

    pub fn parentSlice(p: *const PlannedTree) []const i32 {
        return p.parents[0..p.node_count];
    }

    pub fn tokenSlice(p: *const PlannedTree) []const u32 {
        return p.tokens[0..p.node_count];
    }

    pub fn depthSlice(p: *const PlannedTree) []const u32 {
        return p.depths[0..p.node_count];
    }

    pub fn stepSlice(p: *const PlannedTree) []const u32 {
        return p.steps[0..p.node_count];
    }

    /// Builds mlx_tf verify-tree metadata; succeeds whenever kv_used_before fits in u32.
    pub fn verifyMetadata(p: *const PlannedTree) bounds.Error!bounds.Metadata {
        if (p.kv_used_before > std.math.maxInt(u32) or p.usable_kv > std.math.maxInt(u32)) {
            return error.PositionOverflow;
        }
        return bounds.build(p.parentSlice(), .{
            .token_count = p.node_count,
            .verify_rows = max_rows,
            .pos = @intCast(p.kv_used_before),
            .max_context = @intCast(p.usable_kv),
            .is_tree = true,
        });
    }
};

fn validateCandidates(candidates: []const CandidateNode) Error!void {
    if (candidates.len == 0) return error.EmptyCandidates;
    if (candidates.len > max_rows) return error.InvalidTopology;
    if (candidates[0].parent_idx != -1) return error.InvalidTopology;
    for (candidates[1..], 1..) |c, i| {
        if (c.parent_idx < 0 or c.parent_idx >= @as(i32, @intCast(i))) return error.InvalidTopology;
        for (candidates[1..i]) |prev| {
            if (prev.parent_idx == c.parent_idx and prev.token_id == c.token_id) {
                return error.DuplicateSiblingToken;
            }
        }
    }
}

/// Selects a deterministic prefix-closed subtree respecting node, depth, width, TG-slot, and KV clamps.
pub fn planTree(
    cfg: BudgetConfig,
    kv_used: u64,
    remaining_max_new: u64,
    candidates: []const CandidateNode,
) Error!PlannedTree {
    try validateCandidates(candidates);
    const allow = try computeRoundAllowance(cfg, kv_used, remaining_max_new);

    var admitted_orig: [max_rows]usize = undefined;
    var orig_to_admitted: [max_rows]i32 = @splat(-1);
    var cand_depths: [max_rows]u32 = undefined;
    var child_counts: [max_rows]u32 = @splat(0);
    var out_parents: [max_rows]i32 = undefined;
    var out_tokens: [max_rows]u32 = undefined;
    var out_depths: [max_rows]u32 = undefined;
    var out_steps: [max_rows]u32 = undefined;

    const cand_cap = @min(candidates.len, max_rows);
    cand_depths[0] = 0;
    for (1..cand_cap) |i| {
        const p: usize = @intCast(candidates[i].parent_idx);
        cand_depths[i] = cand_depths[p] + 1;
    }

    admitted_orig[0] = 0;
    orig_to_admitted[0] = 0;
    out_parents[0] = -1;
    out_tokens[0] = candidates[0].token_id;
    out_depths[0] = 0;
    var count: u32 = 1;
    var max_depth_used: u32 = 0;
    var branch_slots_used: u32 = 0;
    var clamped_by_slots = false;

    while (count < allow.allowed_nodes) {
        var best_idx: ?usize = null;
        for (1..cand_cap) |i| {
            if (orig_to_admitted[i] != -1) continue;
            const p_orig: usize = @intCast(candidates[i].parent_idx);
            const p_new = orig_to_admitted[p_orig];
            if (p_new < 0) continue;
            if (cand_depths[i] > allow.allowed_depth) continue;
            if (child_counts[@intCast(p_new)] >= allow.allowed_width) continue;

            if (best_idx) |bi| {
                const a = candidates[i];
                const b = candidates[bi];
                const better = if (a.score_q16 != b.score_q16)
                    a.score_q16 > b.score_q16
                else if (cand_depths[i] != cand_depths[bi])
                    cand_depths[i] < cand_depths[bi]
                else if (a.token_id != b.token_id)
                    a.token_id < b.token_id
                else
                    i < bi;
                if (better) best_idx = i;
            } else {
                best_idx = i;
            }
        }

        const pick = best_idx orelse break;
        const p_orig: usize = @intCast(candidates[pick].parent_idx);
        const p_new: u32 = @intCast(orig_to_admitted[p_orig]);

        out_parents[count] = @intCast(p_new);
        var probe_steps: [max_rows]u32 = undefined;
        const needed_slots = tree.compileTreeSteps(out_parents[0 .. count + 1], probe_steps[0 .. count + 1]) catch |err| {
            if (err == error.TooManyBranchSlots) {
                clamped_by_slots = true;
                orig_to_admitted[pick] = -2;
                continue;
            }
            return error.InvalidTopology;
        };
        if (needed_slots > allow.allowed_branch_slots) {
            clamped_by_slots = true;
            orig_to_admitted[pick] = -2;
            continue;
        }

        orig_to_admitted[pick] = @intCast(count);
        admitted_orig[count] = pick;
        out_tokens[count] = candidates[pick].token_id;
        out_depths[count] = cand_depths[pick];
        child_counts[p_new] += 1;
        if (cand_depths[pick] > max_depth_used) max_depth_used = cand_depths[pick];
        branch_slots_used = needed_slots;
        count += 1;
    }

    const final_slots = tree.compileTreeSteps(out_parents[0..count], out_steps[0..count]) catch {
        return error.InvalidTopology;
    };

    return .{
        .node_count = count,
        .max_depth_used = max_depth_used,
        .branch_slots_used = final_slots,
        .kv_used_before = kv_used,
        .kv_peak_during_verify = kv_used + count,
        .usable_kv = allow.usable_kv,
        .remaining_max_new = remaining_max_new,
        .clamped_by_kv = allow.clamped_by_kv,
        .clamped_by_branch_slots = clamped_by_slots or (final_slots > allow.allowed_branch_slots),
        .parents = out_parents,
        .tokens = out_tokens,
        .depths = out_depths,
        .steps = out_steps,
    };
}

/// Exactness-preserving longest-match path verified against target-model next-token outputs.
pub const VerifiedSelection = struct {
    committed_len: u32,
    accepted_drafts: u32,
    last_matched_node: u32,
    kv_slots_to_commit: u64,
    kv_slots_reclaimed: u64,
    committed_tokens: [max_rows + 1]u32,
    accepted_nodes: [max_rows]u32,

    pub fn committedSlice(s: *const VerifiedSelection) []const u32 {
        return s.committed_tokens[0..s.committed_len];
    }

    pub fn acceptedNodeSlice(s: *const VerifiedSelection) []const u32 {
        return s.accepted_nodes[0..s.accepted_drafts];
    }
};

/// Selects the unique exact target-matching path from root and appends the target bonus token.
pub fn selectVerifiedPath(plan: *const PlannedTree, target_next_tokens: []const u32) Error!VerifiedSelection {
    if (target_next_tokens.len != plan.node_count) return error.TargetLengthMismatch;

    const max_commit_u64 = @min(plan.remaining_max_new, plan.usable_kv -| plan.kv_used_before);
    if (max_commit_u64 == 0) return error.KvHeadroomExhausted;
    const max_commit: u32 = @intCast(@min(max_commit_u64, @as(u64, max_rows + 1)));

    var sel: VerifiedSelection = .{
        .committed_len = 0,
        .accepted_drafts = 0,
        .last_matched_node = 0,
        .kv_slots_to_commit = 0,
        .kv_slots_reclaimed = 0,
        .committed_tokens = undefined,
        .accepted_nodes = undefined,
    };

    var cur: u32 = 0;
    while (sel.committed_len < max_commit) {
        const exact_tok = target_next_tokens[cur];
        sel.committed_tokens[sel.committed_len] = exact_tok;
        sel.committed_len += 1;

        var matched_child: ?u32 = null;
        for (1..plan.node_count) |idx| {
            if (plan.parents[idx] == @as(i32, @intCast(cur)) and plan.tokens[idx] == exact_tok) {
                matched_child = @intCast(idx);
                break;
            }
        }
        const next_node = matched_child orelse break;
        if (sel.committed_len == max_commit) break;
        sel.accepted_nodes[sel.accepted_drafts] = next_node;
        sel.accepted_drafts += 1;
        cur = next_node;
    }

    sel.last_matched_node = cur;
    sel.kv_slots_to_commit = sel.committed_len;
    sel.kv_slots_reclaimed = @as(u64, plan.node_count) -| (@as(u64, sel.accepted_drafts) + 1);
    return sel;
}

/// Isolated pure-integer accounting ledger for a single serving session.
pub const SessionLedger = struct {
    session_id: u64,
    epoch: u64 = 1,
    cfg: BudgetConfig,
    kv_used: u64 = 0,
    remaining_max_new: u64,
    rounds: u64 = 0,
    draft_nodes_proposed: u64 = 0,
    draft_nodes_accepted: u64 = 0,
    tokens_committed: u64 = 0,
    kv_clamps: u64 = 0,
    branch_slot_clamps: u64 = 0,

    pub fn acceptRateBps(s: SessionLedger) u64 {
        if (s.draft_nodes_proposed == 0) return 0;
        const num = @as(u128, s.draft_nodes_accepted) * 10_000;
        return @intCast(num / @as(u128, s.draft_nodes_proposed));
    }

    pub fn avgTokensPerRoundQ16(s: SessionLedger) u64 {
        if (s.rounds == 0) return 0;
        const num = @as(u128, s.tokens_committed) << 16;
        return @intCast(num / @as(u128, s.rounds));
    }
};

fn checkedAdd(a: u64, b: u64) Error!u64 {
    return std.math.add(u64, a, b) catch error.CounterOverflow;
}

/// Session-keyed registry guaranteeing zero cross-session bleed across interleaved rounds.
pub const LedgerRegistry = struct {
    sessions: std.AutoHashMapUnmanaged(u64, SessionLedger) = .empty,

    pub fn deinit(r: *LedgerRegistry, gpa: Allocator) void {
        r.sessions.deinit(gpa);
    }

    pub fn createSession(
        r: *LedgerRegistry,
        gpa: Allocator,
        session_id: u64,
        cfg: BudgetConfig,
        initial_kv_used: u64,
        max_new_tokens: u64,
    ) RegistryError!void {
        try cfg.validate();
        if (initial_kv_used > cfg.usableKv()) return error.KvHeadroomExhausted;
        if (r.sessions.contains(session_id)) return error.SessionAlreadyExists;
        try r.sessions.put(gpa, session_id, .{
            .session_id = session_id,
            .cfg = cfg,
            .kv_used = initial_kv_used,
            .remaining_max_new = max_new_tokens,
        });
    }

    pub fn get(r: *const LedgerRegistry, session_id: u64) Error!SessionLedger {
        return r.sessions.get(session_id) orelse error.UnknownSession;
    }

    pub fn planForSession(
        r: *const LedgerRegistry,
        session_id: u64,
        candidates: []const CandidateNode,
    ) Error!PlannedTree {
        const s = try r.get(session_id);
        return planTree(s.cfg, s.kv_used, s.remaining_max_new, candidates);
    }

    pub fn commitRound(
        r: *LedgerRegistry,
        session_id: u64,
        plan: *const PlannedTree,
        target_next_tokens: []const u32,
    ) Error!VerifiedSelection {
        const ptr = r.sessions.getPtr(session_id) orelse return error.UnknownSession;
        if (plan.kv_used_before != ptr.kv_used or plan.usable_kv != ptr.cfg.usableKv()) {
            return error.InvalidTopology;
        }
        const sel = try selectVerifiedPath(plan, target_next_tokens);
        const next_kv = try checkedAdd(ptr.kv_used, sel.kv_slots_to_commit);
        if (next_kv > ptr.cfg.usableKv()) return error.KvHeadroomExhausted;
        if (sel.committed_len > ptr.remaining_max_new) return error.GenerationBudgetExhausted;

        const next_rounds = try checkedAdd(ptr.rounds, 1);
        const proposed_drafts: u64 = plan.node_count -| 1;
        const next_proposed = try checkedAdd(ptr.draft_nodes_proposed, proposed_drafts);
        const next_accepted = try checkedAdd(ptr.draft_nodes_accepted, sel.accepted_drafts);
        const next_committed = try checkedAdd(ptr.tokens_committed, sel.committed_len);
        const next_kv_clamps = try checkedAdd(ptr.kv_clamps, @intFromBool(plan.clamped_by_kv));
        const next_slot_clamps = try checkedAdd(ptr.branch_slot_clamps, @intFromBool(plan.clamped_by_branch_slots));

        ptr.kv_used = next_kv;
        ptr.remaining_max_new -= sel.committed_len;
        ptr.rounds = next_rounds;
        ptr.draft_nodes_proposed = next_proposed;
        ptr.draft_nodes_accepted = next_accepted;
        ptr.tokens_committed = next_committed;
        ptr.kv_clamps = next_kv_clamps;
        ptr.branch_slot_clamps = next_slot_clamps;
        return sel;
    }

    pub fn resetSession(
        r: *LedgerRegistry,
        session_id: u64,
        initial_kv_used: u64,
        max_new_tokens: u64,
    ) Error!void {
        const ptr = r.sessions.getPtr(session_id) orelse return error.UnknownSession;
        if (initial_kv_used > ptr.cfg.usableKv()) return error.KvHeadroomExhausted;
        const next_epoch = try checkedAdd(ptr.epoch, 1);
        ptr.* = .{
            .session_id = session_id,
            .epoch = next_epoch,
            .cfg = ptr.cfg,
            .kv_used = initial_kv_used,
            .remaining_max_new = max_new_tokens,
        };
    }

    pub fn removeSession(r: *LedgerRegistry, session_id: u64) bool {
        return r.sessions.remove(session_id);
    }
};
