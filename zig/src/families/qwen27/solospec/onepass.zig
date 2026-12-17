//! Fuse a lone target window with a draft suffix and publish a next tree only after accepted target keep.
const std = @import("std");
const core = @import("core");
const ss = core.solospec;
const Round = @import("../round_plan.zig").Round;
const Input = @import("../round_plan.zig").Input;
const bf16 = @import("bf16_round");
const propose = @import("propose.zig");

pub const Pending = struct {
    key: usize,
    slot: u32,
    verify_rows: usize,
    anchor: usize,
    cap: usize,
    k: usize,
    tokens: []u32,
    parents: []i32,
    ids: []u32,
    logits: []f32,
    hidden: ?[]f32,
    verify_tokens: [ss.schedule.max_window]u32 = undefined,
    captured: bool = false,

    pub fn deinit(p: Pending, a: std.mem.Allocator) void {
        if (p.hidden) |h| a.free(h);
        a.free(p.logits);
        a.free(p.ids);
        a.free(p.parents);
        a.free(p.tokens);
    }
};

pub fn prepare(m: anytype, input: *Input, key: usize) !bool {
    if (m.fused != null or m.guard.active) return error.RecurrentRoundAlreadyActive;
    const r = m.runner orelse return error.SoloSpecRunnerUnbound;
    if (r.kv != null) return error.SoloSpecPagedAttentionUnsupported;
    const v = input.ids.len;
    const limit = @min(ss.schedule.max_window, @min(r.model.frame.capacity, input.capacity -| input.start));
    if (v >= limit or r.reduce != null) return false;
    const st = try m.streamState(key);
    st.slot = input.slot;
    const cap = @min(limit - v, @min(m.max_block, st.budget.current));
    const head = if (m.bundle.tree_head) |*h| h else null;
    const k: usize = if (head) |h| h.config.k else @min(m.target.config.vocab, 8);
    const tokens = try m.allocator.alloc(u32, v + cap);
    errdefer m.allocator.free(tokens);
    const parents = try m.allocator.alloc(i32, v + cap);
    errdefer m.allocator.free(parents);
    const ids = try m.allocator.alloc(u32, cap * k);
    errdefer m.allocator.free(ids);
    const logits = try m.allocator.alloc(f32, cap * k);
    errdefer m.allocator.free(logits);
    const hidden = if (head) |h| try m.allocator.alloc(f32, cap * h.config.d_h) else null;
    errdefer if (hidden) |h| m.allocator.free(h);
    @memcpy(tokens[0..v], input.ids);
    for (0..v) |row| parents[row] = if (input.parents) |ps| ps[row] else @as(i32, @intCast(row)) - 1;
    for (0..cap) |row| tokens[v + row] = if (row < st.carry.len) st.carry.token_ids[row] else m.mask_token_id;
    const anchor = v - 1;
    const mask = try m.stageOnePass(key, input.slot, input.start, parents[0..v], anchor, cap);
    for (v..v + cap) |row| parents[row] = mask.rows[row].parent;
    m.fused = .{ .key = key, .slot = input.slot, .verify_rows = v, .anchor = anchor, .cap = cap, .k = k, .tokens = tokens, .parents = parents, .ids = ids, .logits = logits, .hidden = hidden };
    input.ids = tokens;
    input.parents = parents;
    return true;
}

pub fn forward(m: anytype, round: *const Round) !void {
    const p = if (m.fused) |*p| p else return error.InvalidSoloSpecRound;
    errdefer abort(m, round);
    if (m.executor) |exec| {
        try exec.forward_one_pass(exec.ptr, p.key, p.tokens[0..p.verify_rows], p.tokens[p.verify_rows..], m.active_mask.?, p.k, p.hidden != null, p.verify_tokens[0..p.verify_rows], p.ids, p.logits, p.hidden);
    } else {
        const r = m.runner orelse return error.SoloSpecRunnerUnbound;
        try r.verifyHead(round, .all);
        const vocab = m.target.config.vocab;
        const logits = m.target.frame.get(.logits).buffer.slice(u16, p.tokens.len * vocab);
        for (0..p.cap) |row| try propose.extractTopKBf16(logits[(p.verify_rows + row) * vocab ..][0..vocab], p.k, p.ids[row * p.k ..][0..p.k], p.logits[row * p.k ..][0..p.k]);
        if (p.hidden) |hidden| {
            const width = m.target.config.hidden;
            const raw = m.target.frame.get(.hidden).buffer.slice(u16, p.tokens.len * width);
            for (raw[p.verify_rows * width ..], hidden) |bits, *value| value.* = bf16.value(bits);
        }
    }
    p.captured = true;
}

pub fn finish(m: anytype, round: *const Round, accepted: []const u32, pending: u32) !void {
    const p = m.fused orelse return error.InvalidSoloSpecRound;
    if (!p.captured or accepted.len == 0) return error.InvalidSoloSpecRound;
    _ = try m.commitAccepted(p.key, round, accepted, @intCast(p.cap));
    m.fused = null;
    defer p.deinit(m.allocator);
    const st = try m.streamState(p.key);
    st.cached = null;
    st.last_pending = pending;
    if (accepted[accepted.len - 1] == p.anchor) {
        st.cached = try propose.score(m, st, p.cap, p.k, p.ids, p.logits, p.hidden, pending);
    }
}

pub fn abort(m: anytype, round: ?*const Round) void {
    const p = m.fused orelse return;
    _ = m.rollbackDraft(p.key, round) catch {};
    m.fused = null;
    p.deinit(m.allocator);
}
