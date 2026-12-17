//! The 27B lane backend's drafts: each drafting slot's tree, up to eight in one drafter pass, and the held trees.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const q = tf.qwen27;
const lanes = tf.lanes;
const be = lanes.backend;
const lb = @import("qwen27_lanes.zig");
const draft_block = @import("qwen27_draft_block.zig");
const Metal = lb.Metal;
const Tree = q.dflash.selector.Tree;
const Proposal = q.dflash.runtime_model.Model.Proposal;

/// The target draw's keyed Gumbel noise for a token at a position (lanes.sampling.sample), finite for the selector.
pub const Draw = struct {
    seed: u64,
    pub fn noise(d: *Draw) q.dflash.selector.Noise {
        return .{ .ptr = d, .draw = draw };
    }
    fn draw(ptr: *anyopaque, position: u64, token: u32) anyerror!f64 {
        const d: *const Draw = @ptrCast(@alignCast(ptr));
        return -@log(-@log(@min(lanes.sampling.uniform(d.seed, position, token), 1.0 - 0x1p-53)));
    }
};

/// A shared round reads each node's chance from its tree's scores, so only a lone stream's tree takes the noise.
pub fn followsDraw(lone: bool, s: *const lanes.Stream) bool {
    return lone and s.sampling != null;
}

/// The draw a tree aims at: a lone sampled stream's, drafting on from where it stands; else none (drafter scores).
pub fn drawFor(lone: bool, s: *const lanes.Stream, position: u64, stands: u64) @TypeOf(s.sampling) {
    return if (position == stands + 1 and followsDraw(lone, s)) s.sampling else null;
}

/// Only slots that currently draft compete for rows in the next shared allocation.
fn live(b: *const Metal) usize {
    var n: usize = 0;
    for (b.owners[0..b.runner.slots]) |owner| n += @intFromBool(owner != null);
    return n;
}

/// Count every proposed node whose parent row was kept, and those the target drew, by own log-probability.
pub fn observe(b: *Metal, path: []const u32) void {
    const t = b.trees[0] orelse return;
    if (b.from_tree == 0) return;
    const stream = b.owners[0] orelse return;
    if (!stream.shared_round) b.draft_block.observe(@intFromPtr(stream), draft_block.landed(path, b.from_tree));
    var kept: [lb.max_rows]bool = @splat(false);
    for (path) |r| kept[r] = true;
    for (t.tokens, t.parents, 0..) |token, parent, i| {
        const parent_row: usize = @intCast(parent + 1);
        if (parent_row > b.from_tree or !kept[parent_row]) continue;
        b.landing.observeFor(stream.shared_round, stream.sampling != null, Metal.local(t, i), token == b.sampled[parent_row]);
    }
}

/// Held drafts the core reads as a chain (a first round): the tree's first-child path, last token repeated.
pub fn heldChain(b: *const Metal, slot: u32, out: []u32, pending: u32) void {
    var n: usize = 0;
    if (b.trees[slot]) |t| {
        var parent: i32 = -1;
        for (t.tokens, t.parents, 0..) |token, p, i| {
            if (n == out.len) break;
            if (p != parent) continue;
            out[n] = token;
            n += 1;
            parent = @intCast(i);
        }
    }
    const fill = if (n > 0) out[n - 1] else pending;
    for (out[n..]) |*x| x.* = fill;
}

pub fn capacityFn(ptr: *anyopaque, s: *lanes.Stream) u32 {
    const b = Metal.self(ptr);
    const slot = b.slotOf(s) orelse return 0;
    return if (b.draftsOwn(slot)) @import("qwen27_window.zig").proposal(b.window, b.copies, b.nodes, b.window + 1, live(b) == 1) else 0;
}

/// Each drafting slot proposes its next tree, up to eight in one drafter pass; a shared round's kept taps first.
pub fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
    const b = Metal.self(ptr);
    errdefer mtl.pass_metrics.end();
    @import("qwen27_slots.zig").promoteDue(b); // a stream moves into a freed slot 0 before it drafts
    var batch: [8]Proposal = undefined;
    var asks: [8]q.dspine.runtime.Ask = undefined;
    var owners: [8]u32 = undefined;
    var draws: [8]Draw = undefined;
    var n: usize = 0;
    const lone = live(b) == 1;
    var costs: [lb.max_rows]f64 = undefined;
    if (lone) {
        if (b.timed < b.window) return error.UntimedDraftWindow;
        for (costs[0..b.window], b.costs[0..b.window]) |*ms, cost| ms.* = cost.ms;
    }
    for (requests) |r| {
        const slot = try b.slotFor(r.stream);
        if (!b.draftsOwn(slot)) continue;
        if (r.depth == 0) {
            b.dropTreeOf(slot);
            continue;
        }
        const g = &b.draft.?.generation;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (g.draft.* != .solospec) {
            if (b.count > 1) try absorbEarly(b, slot, r.rows orelse return error.NoKeptRows) else try b.settleRound();
        }
        if (requests.len == 1) mtl.pass_metrics.begin(b.pass_profile, "lanes", b.window, mtl.clock.seconds);
        b.dropTreeOf(slot);
        const stands = b.runner.offsets[slot] + b.early[slot];
        if ((if (slot == 0) g.draft.committedEnd() else b.contexts[slot].?.committed_end) != stands) return error.BadDraftPosition;
        const room = b.runner.capacity - stands;
        if (r.depth == 0 or room < 2) continue;
        const pending = if (r.rows != null) r.follow[r.follow.len - 1] else try b.value(r.first orelse return error.NoFirstToken);
        const nodes = @import("qwen27_window.zig").proposal(b.window, b.copies, r.depth, @intCast(room), lone);
        if (b.draft_block.enabled) if (g.draft.dflash()) |m| try m.setTreeBlock(if (lone and slot == 0) b.draft_block.rows(@intFromPtr(r.stream)) else draft_block.wide);
        if (slot == 0) if (g.proposer) |p| {
            b.trees[0] = try p.call(p.ptr, pending, nodes);
            continue;
        };
        // a lone sampled stream's tree ranks its candidates as the target's keyed race will draw them
        const drawn = drawFor(lone, r.stream, r.position, stands);
        if (g.draft.* == .dspine or g.draft.* == .solospec) {
            if (g.draft.* == .solospec) try g.draft.solospec.bindContext(if (slot == 0) null else b.contexts[slot].?, slot);
            asks[n] = buildAsk(if (slot == 0) null else b.contexts[slot].?, pending, nodes, drawn, r.position);
        }
        batch[n] = .{ .context = if (slot == 0) null else b.contexts[slot].?, .pending = pending, .nodes = nodes, .costs = if (lone) costs[0..b.window] else &.{}, .overhead_ms = if (lone) @max(0, r.stream.tree_over orelse r.stream.round_over orelse 0) else 0, .defer_price = lone };
        if (drawn) |x| {
            draws[n] = .{ .seed = x.seed };
            batch[n].noise = draws[n].noise();
            batch[n].temperature = x.temperature;
        }
        owners[n] = slot;
        n += 1;
        if (n == batch.len) {
            try proposeAll(b, batch[0..n], asks[0..n], owners[0..n]);
            n = 0;
        }
    }
    if (n > 0) try proposeAll(b, batch[0..n], asks[0..n], owners[0..n]);
    for (requests) |r| {
        const slot = b.slotOf(r.stream) orelse continue;
        if (b.trees[slot]) |*t| {
            const opening = if (r.rows == null) try b.value(r.first orelse return error.NoFirstToken) else null;
            try @import("qwen27_masks.zig").prune(b.gpa, r.stream.grammar, opening, t);
        }
    }
}

/// The batch's trees: a stream alone takes its own pass (slot 0's fused absorb and block); several share one.
fn proposeAll(b: *Metal, batch: []const Proposal, asks: []const q.dspine.runtime.Ask, owners: []const u32) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var trees: [8]Tree = undefined;
    const m = switch (b.draft.?.model) {
        .dflash2 => |m| m,
        .dspine => |m| { // DSpine: every stream's block in one pass over its own context
            try m.proposeMany(asks, trees[0..asks.len]);
            for (owners, trees[0..asks.len]) |slot, t| b.trees[slot] = t;
            return;
        },
        .solospec => |m| {
            try m.proposeMany(asks, trees[0..asks.len]);
            for (owners, trees[0..asks.len]) |slot, t| b.trees[slot] = t;
            return;
        },
    };
    if (batch.len == 1) {
        const p = batch[0];
        const x = p.context orelse {
            b.trees[owners[0]] = try m.proposeOptions(p.pending, q.dflash.runtime_model.Model.selection(p));
            return;
        };
        // the shared drafter takes the slot's context for one proposal, then hands it back
        try m.swap(x);
        const tree = m.proposeOptions(p.pending, q.dflash.runtime_model.Model.selection(p));
        m.swap(x) catch {
            m.backend.failed = true; // slot 0's context is parked in this slot's: recovery resets both
            return error.DraftContextSwap;
        };
        b.trees[owners[0]] = try tree;
        return;
    }
    try m.proposeBatch(batch, trees[0..batch.len]);
    for (owners, trees[0..batch.len]) |slot, t| b.trees[slot] = t;
}

/// A slot's kept rows of a shared round's verify, gathered from its taps for its drafter before the keep.
fn absorbEarly(b: *Metal, slot: u32, path: []const u32) !void {
    if (b.early[slot] > 0) return error.AbsorbedTwice;
    const r = b.runner;
    const w = std.mem.indexOfScalar(u32, b.windows[0..b.count], slot) orelse return error.UnknownStream;
    const first = b.round.?.firsts[w];
    const rows = b.kept.slice(u32, path.len);
    for (rows, path) |*x, row| x.* = first + row;
    const cb = r.model.queue.commandBuffer();
    const e = cb.compute(.serial);
    try r.taps.accepted(r.model.glue, e, rows, .{ .buffer = b.kept }, .{ .buffer = b.gathered_taps.? });
    e.end();
    cb.commit();
    cb.wait();
    if (q.decode_round.gpuFailed(cb, "a taps gather")) return error.DraftTapGpuFailure;
    try b.ringOf(slot).?.absorb(b.gathered_taps.?, 0, @intCast(path.len));
    b.early[slot] = path.len;
}

/// Each held node's chance of landing: its own given its parent (e^own as the prior) times its parent's.
pub fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
    const b = Metal.self(ptr);
    const slot = b.slotOf(s) orelse return false;
    const t = b.trees[slot] orelse return false;
    if (out.len > t.scores.len) return false;
    for (out, t.parents[0..out.len], 0..) |*p, parent, i| {
        p.* = b.landing.chanceFor(s.shared_round, s.sampling != null, Metal.local(t, i)) * (if (parent >= 0) out[@intCast(parent)] else 1);
    }
    return true;
}

/// A slot's held tree as host tokens; a slot that does not draft holds none (its windows verify copies or one row).
pub fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
    const b = Metal.self(ptr);
    const slot = b.slotOf(s) orelse return null;
    const t = b.trees[slot] orelse return .{ .count = 0, .tokens = try gpa.alloc(u32, 0) };
    const tokens = try gpa.dupe(u32, t.tokens);
    errdefer gpa.free(tokens);
    return .{ .count = @intCast(t.tokens.len), .tokens = tokens, .parents = try gpa.dupe(i32, t.parents) };
}

/// Streams that draft their own trees in shared rounds, while no more are live (TF_Q27_DRAFT_SLOTS; 1: slot 0 alone).
pub fn draftSlots() !u32 {
    return std.math.clamp(try @import("sys").environment.read(u32, "TF_Q27_DRAFT_SLOTS", 8), 1, q.attention_plan.max_streams);
}

/// Build an initialized Ask entry shared by DSpine and SoloSpec draft batches.
pub fn buildAsk(context: ?*q.dflash.runtime_model.Context, pending: u32, nodes: u32, sampling: @TypeOf(@as(q.dspine.runtime.Ask, undefined).sampling), position: u64) q.dspine.runtime.Ask {
    return .{ .context = context, .pending = pending, .nodes = nodes, .sampling = sampling, .position = position };
}
