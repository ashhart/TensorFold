//! Keep a window's held prefix, host drafts, masks, probes and graft metadata aligned after a cut.
const std = @import("std");
const accept = @import("accept.zig");

/// Cuts `p` to at most `count` draft rows while keeping parents, masks, probes and grafts valid.
pub fn prefix(a: std.mem.Allocator, p: anytype, count: u32) !void {
    const orig_held = p.held;
    const orig_rows: usize = 1 + p.count();
    const mask_words: usize = if (p.masks.len > 0 and orig_rows > 0) p.masks.len / orig_rows else 0;
    if (count >= p.count()) {
        clampMeta(p);
        return;
    }
    if (count == 0) {
        p.kind = .none;
        p.held = 0;
        p.tokens = &.{};
        p.parents = null;
        p.lanes = null;
        p.deferred_copy = &.{};
        if (mask_words > 0) p.masks = p.masks[0..mask_words];
    } else if (p.parents) |parents| {
        const drafts = if (p.held == 0) p.tokens else blk: {
            const all = try a.alloc(u32, p.count());
            @memset(all[0..p.held], 0);
            @memcpy(all[p.held..], p.tokens);
            break :blk all;
        };
        const kept_map = try keptTreeIndices(a, drafts.len, parents, count);
        const tree = try accept.sanitizeTree(a, drafts, parents, count);
        if (mask_words > 0) {
            const out_masks = try a.alloc(u32, (1 + tree.tokens.len) * mask_words);
            @memcpy(out_masks[0..mask_words], p.masks[0..mask_words]);
            for (kept_map, 0..) |orig_idx, new_idx| {
                const src_off = (1 + orig_idx) * mask_words;
                const dst_off = (1 + new_idx) * mask_words;
                @memcpy(out_masks[dst_off .. dst_off + mask_words], p.masks[src_off .. src_off + mask_words]);
            }
            p.masks = out_masks;
        }
        var kept_held: u32 = 0;
        for (kept_map) |orig_idx| {
            if (orig_idx < orig_held) kept_held += 1;
        }
        p.held = kept_held;
        p.tokens = tree.tokens[kept_held..];
        if (kept_held < orig_held) p.lanes = null;
        p.parents = if (tree.parents.len == 0) null else tree.parents;
    } else {
        const keep_held: u32 = @min(orig_held, count);
        const keep_tokens: usize = @min(p.tokens.len, @as(usize, count - keep_held));
        p.held = keep_held;
        p.tokens = p.tokens[0..keep_tokens];
        if (keep_held < orig_held) p.lanes = null;
        if (mask_words > 0) p.masks = p.masks[0 .. (1 + @as(usize, keep_held) + keep_tokens) * mask_words];
    }
    clampMeta(p);
}

fn keptTreeIndices(a: std.mem.Allocator, token_len: usize, parents: []const i32, budget: usize) ![]usize {
    const n = @min(budget, @min(token_len, parents.len));
    const kept = try a.alloc(i32, n);
    @memset(kept, -1);
    var out: std.ArrayList(usize) = .empty;
    for (0..n) |i| {
        const q = parents[i];
        if (q >= 0 and (q >= @as(i32, @intCast(i)) or kept[@intCast(q)] < 0)) continue;
        kept[i] = @intCast(out.items.len);
        try out.append(a, i);
    }
    return out.items;
}

/// Where a window's own rows end: a grammar's or a hint's drafts after them are neither the proposer's nor the head's.
pub fn ownRows(p: anytype, rows: usize) usize {
    return if (p.grammar_from > 0) p.grammar_from else if (p.hint_from > 0) p.hint_from else rows;
}

fn clampMeta(p: anytype) void {
    const n: u32 = @intCast(p.count());
    if (p.branch_from > n) p.branch_from = 0;
    const grafts = if (p.branch_from > 0) n + 1 - p.branch_from else 0;
    p.graft_recalled = p.graft_recalled[0..@min(grafts, p.graft_recalled.len)];
    if (p.probe_rows) |rows| p.probe_rows = if (n == 0) null else @min(rows, n);
    if (p.grammar_from > n) p.grammar_from = 0;
    if (@hasField(@TypeOf(p.*), "hint_from")) {
        if (p.hint_from > n) p.hint_from = 0;
    }
    if (n == 0 and p.kind != .forced) p.kind = .none;
}

/// Applies the per-stream adaptive draft ceiling across all speculative proposal classes.
pub fn applyDraftBudget(a: std.mem.Allocator, s: anytype, p: anytype) !void {
    return applyDraftBudgetWithEntropy(a, s, p, true);
}

/// Applies the per-stream draft ceiling, optionally gating entropy governance (off for fixed lane_depth).
pub fn applyDraftBudgetWithEntropy(a: std.mem.Allocator, s: anytype, p: anytype, allow_entropy: bool) !void {
    if (p.kind == .forced) return;
    var limit: ?u32 = if (s.draft_budget) |hook| hook.max_drafts(hook.ctx) else null;
    if (allow_entropy and @hasField(@TypeOf(s.*), "entropy_gov")) {
        if (s.entropy_gov) |gov| if (gov.isThrottled()) {
            limit = if (limit) |cur| @min(cur, gov.current_k) else gov.current_k;
        };
    }
    const cap = limit orelse return;
    if (p.deferred_copy.len > cap) p.deferred_copy = p.deferred_copy[0..cap];
    try prefix(a, p, cap);
}

pub fn selected(a: std.mem.Allocator, p: anytype, nodes: []const u32) !void {
    if (p.branch_from == 0) return;
    var first: u32 = 0;
    var grafts: usize = 0;
    for (nodes, 0..) |n, i| if (n + 1 >= p.branch_from) {
        if (first == 0) first = @intCast(i + 1);
        grafts += 1;
    };
    if (p.graft_recalled.len > 0) {
        const flags = try a.alloc(bool, grafts);
        var i: usize = 0;
        for (nodes) |n| if (n + 1 >= p.branch_from) {
            flags[i] = p.recallRow(n + 1);
            i += 1;
        };
        p.graft_recalled = flags;
    }
    p.branch_from = first;
}
