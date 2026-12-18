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
const gpu_ring_mod = @import("qwen27_gpu_ring.zig");
const pair_mod = @import("qwen27_pair.zig");
const Round = q.round_plan.Round;
const Tree = q.dflash.selector.Tree;
const max_streams = lb.max_streams;
const batch_rows = lb.batch_rows;
const max_rows = lb.max_rows;

fn encodeVerifyDrawTail(ptr: *anyopaque, e: mtl.ComputeEncoder) anyerror!void {
    try gpu_ring_mod.State.encodeVerifyTail(ptr, e);
}

// -- the vtable ---------------------------------------------------------------------------------------------

pub fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
    const b = self(ptr);
    try pair_mod.refuseRequest(b.link, s); // before settle, dropRound, promoteDue and bind: nothing moved yet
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
    try b.gpu_ring.drain();
    const slot = try b.slotFor(s);
    const vocab: u32 = @intCast(b.runner.model.config.vocab);
    if (s.logprobs == null and b.runner.reduce == null and gpu_ring_mod.State.canDrawGpu(s, vocab)) {
        return try gpu_ring_mod.State.drawFirstGpu(b, s, position);
    }
    var token: [1]u32 = undefined;
    if (b.runner.reduce != null) {
        // the prompt's last chunk (head = .last) picked on both ranks: no second round, no unannounced exchange
        try b.picked(0, 1, &token);
        return b.push(token[0]);
    }
    try b.draw(s, 0, 1, &.{position}, &token, &.{}, false); // a reply's first token: no count yet
    try saveFirstRow(b, s, slot, token[0]);
    return b.push(token[0]);
}

pub fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
    const b = self(ptr);
    try b.gpu_ring.drain();
    const slot = try b.slotFor(s);
    var token: [1]u32 = undefined;
    try b.draw(s, 0, 1, &.{position}, &token, mask, false);
    try saveFirstRow(b, s, slot, token[0]);
    return b.push(token[0]);
}

/// The prompt's last row for a logprobs stream: the saved copy the first token was drawn from.
pub fn firstRowFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!lanes.LogprobRow {
    const b = self(ptr);
    if (b.runner.reduce != null) return error.LogprobsUnsupported;
    const slot = try b.slotFor(s);
    const saved = b.first_logits[slot] orelse return error.NoLogits;
    return lanes.logprob.bf16Row(saved, b.first_pick[slot], s.logprobs orelse 0);
}

/// Keep the prompt's last logits row and the drawn token on the slot (a later round overwrites the frame).
pub fn saveFirstRow(b: *Metal, s: *const lanes.Stream, slot: u32, token: u32) !void {
    if (s.logprobs == null) return;
    if (b.runner.reduce != null) return error.LogprobsUnsupported;
    const logits = b.runner.model.frame.get(.logits);
    const vocab: usize = @intCast(b.runner.model.config.vocab);
    const words: [*]const u16 = @ptrCast(@alignCast(logits.buffer.contents() + logits.offset));
    const keep = b.first_logits[slot] orelse try b.gpa.alloc(u16, vocab);
    @memcpy(keep, words[0..vocab]);
    b.first_logits[slot] = keep;
    b.first_pick[slot] = token;
}

pub fn dropFirstRow(b: *Metal, slot: u32) void {
    if (b.first_logits[slot]) |row| b.gpa.free(row);
    b.first_logits[slot] = null;
}

pub fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
    const b = self(ptr);
    try b.settleRound();
    if (b.draft) |d| try d.generation.settle();
    if (b.promote_due) {
        try b.gpu_ring.drain();
        slots.promoteDue(b);
    }
    const slot = try b.slotFor(s);
    if (gpu_ring_mod.State.canAsyncQueue(b, s, slot)) {
        const Step = struct {
            b: *Metal,
            s: *lanes.Stream,
            feed: be.Feed,
            position: u64,
            slot: u32,
            pub fn queued(c: @This()) anyerror!u64 {
                return gpu_ring_mod.State.submitQueued(c.b, c.s, c.feed, c.position, c.slot);
            }
            pub fn sync(c: @This()) anyerror!u64 {
                return stepSync(c.b, c.s, c.feed, c.position, c.slot);
            }
        };
        return q.flight_fallback.queueOrStep(Step{ .b = b, .s = s, .feed = feed, .position = position, .slot = slot });
    }
    return stepSync(b, s, feed, position, slot);
}

/// The synchronous decode step: drain the flights, feed the token, draw the next one on this thread.
fn stepSync(b: *Metal, s: *lanes.Stream, feed: be.Feed, position: u64, slot: u32) anyerror!u64 {
    try b.gpu_ring.drain();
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
    const solo = if (windows.len == 1 and windows[0].stream.drafts and b.draft != null and b.draft.?.model == .solospec and b.draftsOwn(inputs[0].slot))
        b.draft.?.model.solospec
    else
        null;
    const solo_fused = if (solo) |m| try q.solospec.onepass.prepare(m, &inputs[0], if (inputs[0].slot == 0) 0 else @intFromPtr(b.contexts[inputs[0].slot].?)) else false;
    errdefer if (solo_fused) q.solospec.onepass.abort(solo.?, null);
    // every tree held is spent by this round, alone or shared
    if (windows.len > 1) b.dropTree();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    // Ids are global on every rank (only the head's rows are split), so the round validates the whole vocabulary.
    b.round = try Round.init(b.gpa, inputs[0..windows.len], @intCast(r.model.config.conv_kernel), r.slots, @intCast(r.model.shard.global.vocab));
    b.count = windows.len;
    errdefer b.dropRound();
    errdefer if (solo_fused) q.solospec.onepass.abort(solo.?, &b.round.?);
    b.rows = total;
    if (b.pass_profile and windows.len == 1) std.log.info("q27_offer width={d} rows={d} tree_nodes={d} copy_rows={d}", .{ b.window, total, b.from_tree, total - 1 - b.from_tree });
    b.pens.clear(); // each penalized window's rows: the reply, its pending token, then the row's own path
    for (windows, b.round.?.firsts) |w, first| try b.pens.stageWindow(b.gpa, w, b.ids[first + 1 ..][0 .. w.rows() - 1], first);
    const fused = !solo_fused and b.link == null and windows.len == 1 and b.windows[0] == 0 and b.draft != null and total > 1 and windows[0].stream.sampling == null and windows[0].masks.len == 0 and b.pens.len() == 0;
    // Supported GPU draws run in the forward CB tail; masked and penalized rows stay on host draw.
    b.gpu_ring.plan = gpu_ring_mod.DrawPlan.build(windows, b.round.?.firsts, @intCast(r.model.config.vocab), total);
    const tail_draw = !solo_fused and !fused and r.reduce == null and b.gpu_ring.plan.active();
    std.debug.assert(r.tail == null);
    if (fused) r.tail = .{ .ptr = b, .encode = @import("qwen27_keep.zig").encodeTail } else if (tail_draw) r.tail = .{ .ptr = b, .encode = encodeVerifyDrawTail };
    defer r.tail = null;
    if (b.phase_trace) |t| @import("qwen27_phase_trace.zig").begin(t, windows, r.owned.items.len);
    var trace_complete = false;
    defer if (b.phase_trace) |t| t.end(trace_complete);
    if (b.phase_trace) |t| t.kind = .target;
    const before = r.gpu_seconds;
    if (b.runner.reduce != null) {
        // one greedy row a round; a draft round's parents ride .tree, its accepted path rides .commit
        if (windows.len != 1) return error.CommandOutOfStep;
        // A follower's local round (measure's timing windows) mirrors rank 0's on the seams alone.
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
    if (solo_fused) try q.solospec.onepass.forward(solo.?, &b.round.?) else if (plain) try r.advance(&b.round.?, .all) else try r.verifyHead(&b.round.?, .all);
    if (b.phase_trace) |t| t.kind = .other;
    try @import("sensenova_features.zig").recordVerify(b, windows, inputs[0..windows.len]);
    for (windows) |w| slots.charge(b, w.stream, before); // a shared round counts whole in each reply
    b.advanced = plain;
    b.rows = total;
    if (fused) try @import("qwen27_keep.zig").finishPrefetch(b) else if (b.gpu_ring.plan.greedy_any and !tail_draw and b.runner.reduce == null) try @import("qwen27_keep.zig").argmaxRows(b, 0, total);
    var any_lp = false;
    for (windows, out) |w, o| any_lp = any_lp or w.stream.logprobs != null or o.rows.len > 0;
    if (any_lp and r.reduce != null) return error.LogprobsUnsupported;
    const lp_logits = if (any_lp) blk: {
        const l = b.runner.model.frame.get(.logits);
        const words: [*]const u16 = @ptrCast(@alignCast(l.buffer.contents() + l.offset));
        break :blk words;
    } else null;
    for (windows, out, b.round.?.firsts) |w, o, first| {
        const rows = w.rows();
        const pens = w.stream.penalties.active();
        const all_gpu = (fused or tail_draw) and blk: {
            for (0..rows) |r_i| if (!b.gpu_ring.plan.gpu_row[first + r_i]) break :blk false;
            break :blk true;
        };
        if (all_gpu) try b.picked(first, rows, o.sampled) else try b.draw(w.stream, first, rows, w.positions, o.sampled, w.masks, pens);
        @memcpy(o.drafts, b.ids[first + 1 ..][0 .. rows - 1]);
        if (o.rows.len == rows) for (o.rows, 0..) |*lp, i| {
            lp.* = lanes.logprob.bf16Row(lp_logits.?[(first + i) * b.runner.model.config.vocab ..][0..@intCast(b.runner.model.config.vocab)], o.sampled[i], w.stream.logprobs orelse 0);
        };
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
    b.gpu_ring.drain() catch {};
    if (b.slotOf(s)) |slot| {
        if (b.runner.path_b) |p| if (p.audit != null) {
            b.settle() catch |err| std.log.err("Bsettle failed {s}", .{@errorName(err)});
            b.runner.auditSlot(slot) catch |err| std.log.err("Bstate failed {s}", .{@errorName(err)});
        };
        b.features_state.clearSlot(slot);
        dropFirstRow(b, slot);
    }
    slots.endFill(b, s);
    if (b.link) |l| if (b.slotOf(s)) |slot| l.end(slot);
    b.unbind(s);
}
