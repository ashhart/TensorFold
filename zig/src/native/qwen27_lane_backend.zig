//! The 27B lane backend's stream vtable and held-tree handling.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const q = tf.qwen27;
const lanes = tf.lanes;
const be = lanes.backend;
const lb = @import("qwen27_lanes.zig");
const Metal = lb.Metal;
const self = Metal.self;
const slots = @import("qwen27_slots.zig");
const pair_mod = @import("qwen27_pair.zig");
const Round = q.round_plan.Round;
const Tree = q.dflash.selector.Tree;
const max_streams = lb.max_streams;
const batch_rows = lb.batch_rows;
const max_rows = lb.max_rows;

fn encodeArgmaxTail(ptr: *anyopaque, e: mtl.ComputeEncoder) anyerror!void {
    try self(ptr).encodeArgmaxRange(e, 0, self(ptr).rows);
}

// -- the vtable ---------------------------------------------------------------------------------------------

pub fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
    const b = self(ptr);
    try pair_mod.refuseSampling(b.link, s); // a sampled or grammar-constrained row has no pair answer: refuse before any backend call
    if (b.link != null and b.link.?.pair.rank != 0) std.log.info("q27 rank1 prefill: slot={d} prompt_len={d} streams={d}", .{ b.slotOf(s) orelse 99, s.prompt_len, b.runner.slots });
    try pair_mod.refuseFollower(b.link); // before settle, dropRound, promoteDue and bind: rank 1 touched nothing yet
    b.settle() catch {};
    b.dropRound();
    slots.promoteDue(b);
    const slot = try slots.bind(b, s);
    errdefer b.owners[slot] = null;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try b.prefillSlot(s, slot);
}

pub fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
    const b = self(ptr);
    _ = try b.slotFor(s);
    var token: [1]u32 = undefined;
    if (b.runner.reduce != null) {
        // the prompt's last chunk (head = .last) picked on both ranks: no second round, no unannounced exchange
        try b.picked(0, 1, &token);
        return b.push(token[0]);
    }
    try b.draw(s, 0, 1, &.{position}, &token, &.{}, false); // a reply's first token: no count yet
    return b.push(token[0]);
}

pub fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
    const b = self(ptr);
    _ = try b.slotFor(s);
    var token: [1]u32 = undefined;
    try b.draw(s, 0, 1, &.{position}, &token, mask, false);
    return b.push(token[0]);
}

pub fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
    const b = self(ptr);
    try b.settle();
    slots.promoteDue(b);
    const slot = try b.slotFor(s);
    const token = try b.value(feed);
    const before = b.runner.gpu_seconds;
    if (b.drafter(slot)) |d| try d.advance(token) else {
        try (q.session.Session{ .runner = b.runner, .slot = slot }).step(token);
        if (b.ringOf(slot)) |g| try b.ringChunk(g, 1);
    }
    slots.charge(b, s, before);
    var next: [1]u32 = undefined;
    b.pens.clear();
    try b.pens.stageOne(b.gpa, s, @intCast(position - 1), token, 0); // the reply before the fed token, then it
    try b.draw(s, 0, 1, &.{position}, &next, &.{}, b.pens.len() > 0);
    return b.push(next[0]);
}

pub fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
    return self(ptr).value(.{ .handle = handle });
}

/// Every stream's window (pending token, then its drafts as a chain or tree) in one forward, every row drawn.
pub fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
    const b = self(ptr);
    if (windows.len == 0 or windows.len > b.runner.slots or windows.len != out.len) return error.BadWindows;
    try b.settle();
    slots.promoteDue(b);
    const r = b.runner;
    var inputs: [max_streams]q.round_plan.Input = undefined;
    var total: usize = 0;
    b.from_tree = 0;
    var plain = b.draft == null; // every window one undrafted row: the verify keeps it, as a prompt's rows are
    for (windows, 0..) |w, i| {
        if (w.rows() != 1 or w.held != 0) plain = false;
        const slot = try b.slotFor(w.stream);
        if (w.held > 0 and w.tokens.len > 0) return error.HeldAndHostDrafts;
        if (w.held > 0 and !b.draftsOwn(slot)) return error.HeldWithoutDrafter;
        const rows = w.rows();
        const words = (r.model.config.vocab + 31) / 32;
        if (w.masks.len != 0 and w.masks.len != rows * words) return error.InvalidQwenMasks;
        if (rows > b.window or total + rows > batch_rows) return error.WindowTooWide;
        const ids = b.ids[total..][0..rows];
        ids[0] = w.pending;
        if (w.held > 0) b.heldChain(slot, ids[1..], w.pending) else @memcpy(ids[1..], w.tokens);
        if (slot == 0 and windows.len == 1) b.from_tree = b.treeRows(w);
        const parents = b.parents[total..][0..rows];
        if (w.parents) |p| @memcpy(parents, p) else for (parents, 0..) |*p, row| {
            p.* = @as(i32, @intCast(row)) - 1;
        }
        inputs[i] = .{ .slot = slot, .start = r.offsets[slot], .capacity = r.capacity, .ids = ids, .parents = parents };
        b.windows[i] = slot;
        b.widths[i] = @intCast(rows);
        total += rows;
    }
    // every tree held is spent by this round, alone or shared
    if (windows.len > 1) b.dropTree();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    // Ids are global on every rank (only the head's rows are split), so the round validates the whole vocabulary.
    b.round = try Round.init(b.gpa, inputs[0..windows.len], @intCast(r.model.config.conv_kernel), r.slots, @intCast(r.model.shard.global.vocab));
    b.count = windows.len;
    errdefer b.dropRound();
    b.rows = total;
    if (b.pass_profile and windows.len == 1) std.log.info("q27_offer width={d} rows={d} tree_nodes={d} copy_rows={d}", .{ b.window, total, b.from_tree, total - 1 - b.from_tree });
    b.pens.clear(); // each penalized window's rows: the reply, its pending token, then the row's own path
    for (windows, b.round.?.firsts) |w, first| try b.pens.stageWindow(b.gpa, w, b.ids[first + 1 ..][0 .. w.rows() - 1], first);
    // A pair's keep rides .commit with the accepted path, so its runner takes no fused tail (TailOnRank).
    const fused = b.link == null and windows.len == 1 and b.windows[0] == 0 and b.draft != null and total > 1 and windows[0].stream.sampling == null and windows[0].masks.len == 0 and b.pens.len() == 0;
    // every greedy window's rows from one argmax over the round; a sampled window draws on the host
    var greedy = false;
    for (windows) |w| greedy = greedy or (w.stream.sampling == null and w.masks.len == 0 and !w.stream.penalties.active());
    const tail_argmax = r.model.config.looped and !fused and greedy and r.reduce == null;
    std.debug.assert(r.tail == null);
    if (fused) r.tail = .{ .ptr = b, .encode = @import("qwen27_keep.zig").encodeTail } else if (tail_argmax) r.tail = .{ .ptr = b, .encode = encodeArgmaxTail };
    defer r.tail = null;
    if (b.phase_trace) |t| @import("qwen27_phase_trace.zig").begin(t, windows, r.owned.items.len);
    var trace_complete = false;
    defer if (b.phase_trace) |t| t.end(trace_complete);
    if (b.phase_trace) |t| t.kind = .target;
    const before = r.gpu_seconds;
    if (b.runner.reduce != null) {
        // one greedy row a round; a draft round's parents ride .tree, its accepted path rides .commit
        if (windows.len != 1) return error.CommandOutOfStep;
        // A follower's own local round (measure's timing windows) mirrors rank 0's on the seams alone:
        // only rank 0 commands the replay, and only rank 0's serving rounds ever reach the follower.
        if (b.link) |l| if (l.pair.rank == 0 and !b.timing) {
            // A plain round advances (no tree): it rides .step. A drafted round rides .tree with its parents.
            if (plain) {
                if (total != 1) return error.CommandOutOfStep;
                try l.step(inputs[0].slot, b.ids[0]);
                b.pair_tree = false;
            } else {
                try l.tree(inputs[0].slot, inputs[0].ids, inputs[0].parents.?);
                b.pair_tree = true;
            }
        };
    }
    if (plain) try r.advance(&b.round.?, .all) else try r.verifyHead(&b.round.?, .all);
    if (b.phase_trace) |t| t.kind = .other;
    try @import("sensenova_features.zig").recordVerify(b, windows, inputs[0..windows.len]);
    for (windows) |w| slots.charge(b, w.stream, before); // a shared round counts whole in each reply
    b.advanced = plain;
    b.rows = total;
    if (fused) try @import("qwen27_keep.zig").finishPrefetch(b) else if (greedy and !tail_argmax and b.runner.reduce == null) try b.argmaxRows(0, total);
    for (windows, out, b.round.?.firsts) |w, o, first| {
        const rows = w.rows();
        const pens = w.stream.penalties.active();
        if (w.stream.sampling != null or w.masks.len > 0 or pens) try b.draw(w.stream, first, rows, w.positions, o.sampled, w.masks, pens) else try b.picked(first, rows, o.sampled);
        @memcpy(o.drafts, b.ids[first + 1 ..][0 .. rows - 1]);
    }
    trace_complete = true;
    if (windows.len == 1) @memcpy(b.sampled[0..b.rows], out[0].sampled);
}

/// How many drafts are the held tree's first nodes with their own parents (0: copies, fills or a chain).
pub fn treeRows(b: *const Metal, w: be.Window) usize {
    const t = b.trees[0] orelse return 0;
    if (w.held > 0) return 0;
    const n = @min(w.tokens.len, t.tokens.len);
    var prefix: usize = 0;
    for (w.tokens[0..n], t.tokens[0..n], 0..) |token, draft, i| {
        const parent = if (w.parents) |ps| ps[i + 1] - 1 else @as(i32, @intCast(i)) - 1;
        if (token != draft or parent != t.parents[i]) break;
        prefix += 1;
    }
    return prefix;
}

fn isChain(parents: []const i32) bool {
    for (parents, 0..) |p, i| if (p != @as(i32, @intCast(i)) - 1) return false;
    return true;
}

/// A node's own log-probability under the drafter (its path score less its parent's).
pub fn local(t: Tree, i: usize) f64 {
    const parent = t.parents[i];
    return t.scores[i] - (if (parent >= 0) t.scores[@intCast(parent)] else 0);
}

/// Count every proposed node whose parent row was kept, and those the target drew, by own log-probability.
pub fn observe(b: *Metal, path: []const u32) void {
    const t = b.trees[0] orelse return;
    if (b.from_tree == 0) return;
    const stream = b.owners[0] orelse return;
    if (!stream.shared_round) b.draft_block.observe(@intFromPtr(stream), @import("qwen27_draft_block.zig").landed(path, b.from_tree));
    var kept: [max_rows]bool = @splat(false);
    for (path) |r| kept[r] = true;
    for (t.tokens, t.parents, 0..) |token, parent, i| {
        const parent_row: usize = @intCast(parent + 1);
        if (parent_row > b.from_tree or !kept[parent_row]) continue;
        b.landing.observeFor(stream.shared_round, stream.sampling != null, local(t, i), token == b.sampled[parent_row]);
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

pub fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
    const b = self(ptr);
    if (b.round == null or windows.len != b.count) return error.NothingToKeep;
    for (windows, paths, b.windows[0..b.count]) |w, path, slot| if (path.len == 0 or path[0] != 0 or b.slotOf(w.stream) != slot) return error.NothingToKeep;
    try b.keepPaths(paths);
    @import("sensenova_features.zig").recordKeep(b, windows, paths);
}

pub fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
    const b = self(ptr);
    if (b.slotOf(s)) |slot| b.features_state.clearSlot(slot);
    slots.endFill(b, s);
    if (b.link) |l| if (b.slotOf(s)) |slot| l.end(slot);
    b.unbind(s);
}
