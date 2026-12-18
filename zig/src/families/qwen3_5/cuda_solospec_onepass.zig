//! Lone-window fused verification stages next-tree readout until authoritative lane acceptance arrives.
const std = @import("std");
const lanes = @import("lanes");
const ss = @import("core").solospec;
const E = @import("cuda_engine.zig");
const S = @import("cuda_solospec.zig");
const draws = @import("draw.zig");
const be = lanes.backend;

pub const Pending = struct {
    stream: *lanes.Stream,
    cache: *E.Cache,
    verify_rows: usize,
    anchor: usize,
    cap: usize,
    k: usize,
    ids: []u32,
    logits: []f32,
    hidden: ?[]f32,

    pub fn deinit(p: Pending, a: std.mem.Allocator) void {
        if (p.hidden) |h| a.free(h);
        a.free(p.logits);
        a.free(p.ids);
    }
};

pub fn verify(d: anytype, w: be.Window, out: be.Verified) !bool {
    if (d.e.round != null or d.e.g.whole != 0) return false;
    const ctx = d.streams.getPtr(w.stream) orelse return false;
    if (d.fused) |old| {
        if (d.state.guard.active) return error.RecurrentRoundAlreadyActive;
        old.deinit(d.gpa);
        d.fused = null;
    }
    const cache = d.resolveCache(w.stream) orelse return error.UnknownQwenStream;
    const v = w.rows();
    const limit = @min(ss.schedule.max_window, @min(d.e.verify_rows, cache.cap -| cache.len));
    if (v >= limit or w.held > 0) return false;
    const cap = @min(limit - v, @min(d.state.max_draft_block, ctx.budget.current));
    const head = if (d.state.bundle.tree_head) |*h| h else null;
    const k: usize = if (head) |h| h.config.k else @min(d.e.g.vocab, 8);
    const ids = try d.gpa.alloc(u32, cap * k);
    errdefer d.gpa.free(ids);
    const logits = try d.gpa.alloc(f32, cap * k);
    errdefer d.gpa.free(logits);
    const hidden = if (head) |h| try d.gpa.alloc(f32, cap * h.config.d_h) else null;
    errdefer if (hidden) |h| d.gpa.free(h);
    var all_ids: [ss.schedule.max_window]u32 = undefined;
    var parents: [ss.schedule.max_window]i32 = undefined;
    all_ids[0] = w.pending;
    @memcpy(all_ids[1..v], w.tokens);
    for (0..v) |r| parents[r] = if (w.parents) |p| p[r] else @as(i32, @intCast(r)) - 1;
    const anchor = v - 1;
    for (0..cap) |r| all_ids[v + r] = if (r < ctx.carry.len) ctx.carry.token_ids[r] else d.state.mask_token_id;
    const mask = try d.state.armOnePass(cache, parents[0..v], anchor, cap);
    errdefer _ = d.state.rollbackCache(d.e, cache) catch {};
    for (v..v + cap) |r| parents[r] = mask.rows[r].parent;
    if (d.executor) |exec| {
        try exec.forward_one_pass(exec.ptr, w.stream, all_ids[0..v], all_ids[v .. v + cap], mask, k, hidden != null, out.sampled, ids, logits, hidden);
    } else {
        if (w.stream.penalties.active()) try d.e.penalties.stageWindow(d.gpa, w, cache.len, 0);
        try d.e.forward(&.{.{ .cache = cache, .rows = v + cap, .parents = parents[0 .. v + cap], .undo = true }}, all_ids[0 .. v + cap], .logits);
        for (out.sampled, w.positions, 0..) |*token, pos, r| {
            const allowed = if (w.masks.len > 0) w.masks[r * draws.mask_words ..][0..draws.mask_words] else &.{};
            token.* = try draws.draw(d.gpa, d.e.rowLogits(r), w.stream.sampling, pos, allowed);
        }
        for (0..cap) |r| try S.extractTopKBf16(d.e.rowLogits(v + r), k, ids[r * k ..][0..k], logits[r * k ..][0..k]);
        if (hidden) |h| try d.state.readDraftHidden(d.e, v, cap, h);
    }
    @memcpy(out.drafts, w.tokens);
    d.fused = .{ .stream = w.stream, .cache = cache, .verify_rows = v, .anchor = anchor, .cap = cap, .k = k, .ids = ids, .logits = logits, .hidden = hidden };
    return true;
}

pub fn absorb(d: anytype, it: lanes.drafter.Absorb) !bool {
    const p = d.fused orelse return false;
    if (p.stream != it.stream) return false;
    d.fused = null;
    defer p.deinit(d.gpa);
    const n = if (it.rows) |rows| rows.len else it.follow.len;
    if (n == 0 or n > p.verify_rows) return error.InvalidSoloSpecRound;
    var prefix: [ss.schedule.max_window]u32 = undefined;
    for (prefix[0..n], 0..) |*row, r| row.* = @intCast(r);
    const path = it.rows orelse prefix[0..n];
    if (d.state.guard.active) {
        if (d.executor) |exec| {
            _ = try d.state.guard.commitAccepted(path);
            d.state.clearActive();
            try exec.commit_or_rollback(exec.ptr, it.stream, path);
        } else _ = try d.state.commitAcceptedCache(d.e, p.cache, path, @intCast(p.cap));
    }
    if (path[n - 1] != p.anchor) return false;
    const ctx = d.streams.getPtr(it.stream) orelse return error.UnknownSoloSpecStream;
    const head = if (d.state.bundle.tree_head) |*h| h else null;
    const pending = it.follow[n - 1];
    ctx.held = try d.scoreProposal(head, p.cap, p.k, p.ids, p.logits, p.hidden, &ctx.carry, pending, p.cap);
    ctx.has_held = true;
    ctx.last_pending = pending;
    return true;
}
