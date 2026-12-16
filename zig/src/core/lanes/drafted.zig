//! A target backend with an external drafter in front; deinit releases no stream, so callers release first.
const std = @import("std");
const Allocator = std.mem.Allocator;
const be = @import("backend.zig");
const Model = @import("config.zig").Model;
const Stream = @import("stream.zig").Stream;
const Held = @import("stream.zig").Held;
const dr = @import("drafter.zig");
const prop = @import("proposer.zig");

/// What the wrapper knows of a drafting stream.
const Lane = struct {
    rows: bool = false, // the drafter has absorbed the row before the next draft (it can draft)
    filler: u32 = 0, // drafts the next verify takes as fillers instead (a prompt restored whole: no row to draft from)
    tree_first: ?u32 = null, // the first token of the grown tree read back this round, until a verify carries it
    offered: u32 = 0, // the grown tree's nodes the last verify carried, told to the drafter with its kept rows
    stepped: ?u64 = null, // a prompt pass going a step at a time: the prompt rows the drafter has been given
    warmed_last: bool = false, // true when prefill take() already absorbed prompt_len - 1
};

pub const Drafted = struct {
    gpa: Allocator,
    target: be.Backend,
    drafter: dr.Drafter,
    lanes: std.AutoHashMapUnmanaged(*Stream, Lane) = .empty, // streams the drafter has opened
    // scratch kept between rounds, so a steady round allocates nothing
    windows: std.ArrayList(be.Window) = .empty, // the last verify's windows, held drafts swapped for host tokens
    tokens: std.ArrayList(u32) = .empty, // their drafts, back to back
    streams: std.ArrayList(*Stream) = .empty,
    outs: std.ArrayList([]u32) = .empty,
    absorbs: std.ArrayList(dr.Absorb) = .empty,
    holds: std.ArrayList(dr.Hold) = .empty,
    firsts: std.ArrayList(u32) = .empty,
    /// The target reads held drafts from the drafter itself (Window.held), so windows without fillers pass as they are.
    held_on_target: bool = false,
    first_rows: bool = false,
    /// Per-instance VTable populated by `backend()` so runtime target capabilities (`prefill_many`, `many_rows`) forward cleanly.
    vtable: be.Backend.VTable = undefined,

    /// The wrapper, with the target told the drafter's taps before any forward.
    pub fn init(gpa: Allocator, target: be.Backend, drafter: dr.Drafter) !Drafted {
        if (target.vtable.prepare_features) |prep| try prep(target.ptr, drafter.taps());
        return .{ .gpa = gpa, .target = target, .drafter = drafter };
    }

    pub fn deinit(x: *Drafted) void {
        x.lanes.deinit(x.gpa);
        x.windows.deinit(x.gpa);
        x.tokens.deinit(x.gpa);
        x.streams.deinit(x.gpa);
        x.outs.deinit(x.gpa);
        x.absorbs.deinit(x.gpa);
        x.holds.deinit(x.gpa);
        x.firsts.deinit(x.gpa);
    }

    const legacy_vtable: be.Backend.VTable = .{ .prefill = prefill, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .held = held, .probabilities = probabilities, .tree = tree, .release = release };
    const planned_vtable: be.Backend.VTable = blk: {
        var v = legacy_vtable;
        v.proposal_draft = draft;
        v.clear_proposals = clearProposals;
        break :blk v;
    };
    /// The same over a target that steps its prompt passes and reports their fill: the host interleaves them.
    const stepped_legacy: be.Backend.VTable = blk: {
        var v = legacy_vtable;
        v.prefill_step = prefillStep;
        v.reports_fill = true;
        break :blk v;
    };
    const stepped_planned: be.Backend.VTable = blk: {
        var v = planned_vtable;
        v.prefill_step = prefillStep;
        v.reports_fill = true;
        break :blk v;
    };
    pub fn backend(x: *Drafted) be.Backend {
        const planned = if (x.drafter.proposal_head) |service| service.mode != .legacy and x.drafter.vtable.hold_planned != null and x.drafter.vtable.clear_proposals != null else false;
        const steps = x.target.vtable.prefill_step != null and x.target.vtable.reports_fill and x.target.vtable.features != null;
        var vt = vtableFor(planned, steps, x.target.vtable.cancel_prefill != null, x.first_rows).*;
        if (x.target.vtable.prefill_many != null and x.target.vtable.features != null) {
            vt.prefill_many = prefillMany;
            vt.many_rows = x.target.vtable.many_rows;
        }
        x.vtable = vt;
        return .{ .proposal_head = x.drafter.proposal_head, .ptr = x, .round_observer = x.target.round_observer, .first_before_draft = x.target.first_before_draft, .keep_full_lone = x.target.keep_full_lone, .penalties = x.target.penalties, .chunk_invariant = x.target.chunk_invariant, .warm_images = x.target.warm_images, .vtable = &x.vtable };
    }

    const cancellable: [4]be.Backend.VTable = blk: {
        var tables = [_]be.Backend.VTable{ legacy_vtable, planned_vtable, stepped_legacy, stepped_planned };
        for (&tables) |*v| v.cancel_prefill = cancelPrefill;
        break :blk tables;
    };

    const row_tables: [8]be.Backend.VTable = blk: {
        var tables = [_]be.Backend.VTable{ legacy_vtable, planned_vtable, stepped_legacy, stepped_planned, cancellable[0], cancellable[1], cancellable[2], cancellable[3] };
        for (&tables) |*v| v.first_row = firstRow;
        break :blk tables;
    };

    fn vtableFor(planned: bool, steps: bool, cancels: bool, rows: bool) *const be.Backend.VTable {
        if (rows) return &row_tables[@as(usize, @intFromBool(cancels)) * 4 + @as(usize, @intFromBool(steps)) * 2 + @intFromBool(planned)];
        if (cancels) return &cancellable[@as(usize, @intFromBool(steps)) * 2 + @intFromBool(planned)];
        if (steps) return if (planned) &stepped_planned else &stepped_legacy;
        return if (planned) &planned_vtable else &legacy_vtable;
    }

    fn cancelPrefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const target = self(ptr).target;
        try target.vtable.cancel_prefill.?(target.ptr, s);
    }

    /// The target's facts with the drafter's depth, step cost, prior, guard, batching and copy match; chains late.
    pub fn facts(x: *const Drafted, target: Model) Model {
        const d = x.drafter.facts();
        var m = target;
        m.mtp = true;
        m.draft_kv = d.draft_kv;
        m.speculate = true;
        m.speculate_early = false;
        m.allocate_shared_drafts = true;
        m.drafts = @min(d.depth, if (target.exact_width > 1) target.exact_width - 1 else 0);
        m.mtp_step_ms = d.step_ms;
        m.fixed_draft_block = d.fixed_block;
        m.draft_prior = d.prior;
        m.plain_guard = d.plain_guard;
        m.draft_streams = d.batched;
        m.draft_probabilities = false;
        m.head_trees = d.trees;
        m.copy_first = d.copy_first;
        // Dual-SAM v2.1: when a drafter enables copy_first over a wide target verify window, widen the first copy ramp up to 32.
        if (d.copy_first and target.first_copy_rows > 0 and target.first_copy_rows < target.exact_width and prop.dualSamEnabled()) {
            m.first_copy_rows = @min(target.exact_width, @as(u32, 32));
        }
        m.hold_costs = d.hold_costs;
        if (d.chances and x.drafter.vtable.chances != null) {
            // a chain's drafts priced by the drafter's own chances; the next hold as deep as the grant and its slack
            m.draft_probabilities = d.confidence_floor == null;
            m.draft_confidence = d.confidence_floor;
            m.granted_depth = d.confidence_floor == null;
            m.draft_slack = d.slack;
        }
        if (d.tree_nodes > 0) {
            // the drafter grows its own trees, best first, and prices their nodes
            m.drafts = @min(d.tree_nodes, if (target.exact_width > 1) target.exact_width - 1 else 0);
            m.draft_probabilities = x.drafter.vtable.chances != null;
            m.head_trees = false;
        }
        if (d.shared_cap > 0) m.shared_mtp_cap = if (m.shared_mtp_cap > 0) @min(m.shared_mtp_cap, d.shared_cap) else d.shared_cap;
        if (d.shared_depth_ladder[0] > 0) m.shared_depth_ladder = d.shared_depth_ladder;
        m.uniform_shared_min_b = d.uniform_shared_min_b;
        m.limit_shared_drafts = (target.limit_shared_drafts or d.limit_shared_drafts) and
            !m.draft_probabilities and m.draft_confidence == null;
        if (d.copy_match > 0) m.copy_match = d.copy_match;
        if (d.window_costs.len > 0) m.window_costs = d.window_costs;
        if (d.lane_costs.len > 0) m.lane_costs = d.lane_costs;
        return m;
    }

    /// Device bytes an admitted stream takes: the target's own and the drafter's for the same stream.
    pub fn streamBytes(x: *const Drafted, target: usize) !usize {
        return std.math.add(usize, target, x.drafter.facts().stream_bytes) catch error.StreamSizeOverflow;
    }

    fn clearProposals(ptr: *anyopaque, s: *Stream) void {
        const x = self(ptr);
        if (x.lanes.getPtr(s)) |lane| {
            lane.filler = 0;
            lane.tree_first = null;
        }
        x.drafter.vtable.clear_proposals.?(x.drafter.ptr, s);
    }

    fn self(ptr: *anyopaque) *Drafted {
        return @ptrCast(@alignCast(ptr));
    }

    /// The target's prompt pass, then the drafter absorbs its rows but the last; a later failure releases both.
    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        prop.syncStreamHints(s.proposer, s.prompt_len, s.think_open, s.think_end);
        if (s.drafts) if (x.target.vtable.prefill_features) |streamed| { // chunk by chunk: no whole prompt's taps held
            try x.lanes.ensureUnusedCapacity(x.gpa, 1);
            try x.drafter.open(s);
            x.lanes.putAssumeCapacity(s, .{});
            errdefer x.dropStream(s);
            return streamed(x.target.ptr, s, x.drafter.taps(), .{ .ptr = x, .take = take });
        };
        try x.target.prefill(s);
        if (!s.drafts) return;
        errdefer x.dropStream(s);
        try x.lanes.ensureUnusedCapacity(x.gpa, 1); // before open: a stream opened is always one the wrapper releases
        try x.drafter.open(s);
        x.lanes.putAssumeCapacity(s, .{});
        const ids = s.prompt();
        const from: usize = s.cached;
        if (ids.len < from + 2) return;
        const n: u32 = @intCast(ids.len - 1 - from);
        const f = try x.target.features(s, x.drafter.taps(), from, n);
        try x.drafter.absorb(&.{.{ .stream = s, .features = f, .start = from, .follow = ids[from + 1 ..] }});
    }

    /// Several prompts in one target pass (`prefill_many`), then open & absorb every drafting stream's tapped features.
    fn prefillMany(ptr: *anyopaque, ss: []const *Stream) anyerror!bool {
        const x = self(ptr);
        for (ss) |s| prop.syncStreamHints(s.proposer, s.prompt_len, s.think_open, s.think_end);
        const many = x.target.vtable.prefill_many orelse return false;
        if (!try many(x.target.ptr, ss)) return false;
        errdefer for (ss) |s| x.dropStream(s);
        // Open all drafting streams first so multi-stream drafters (e.g. Q4-DSpark-16) see full batch concurrency on absorb.
        for (ss) |s| {
            if (!s.drafts) continue;
            try x.lanes.ensureUnusedCapacity(x.gpa, 1);
            try x.drafter.open(s);
            x.lanes.putAssumeCapacity(s, .{});
        }
        const warm_last = x.drafter.facts().prefill_warm_last_row;
        x.absorbs.clearRetainingCapacity();
        for (ss) |s| {
            if (!s.drafts) continue;
            const ids = s.prompt();
            const from: usize = s.cached;
            const limit: usize = if (warm_last) ids.len else ids.len -| 1;
            if (from >= limit) continue;
            const n: u32 = @intCast(limit - from);
            const f = try x.target.features(s, x.drafter.taps(), from, n);
            const follow_start: usize = @min(from + 1, ids.len);
            const follow_len: usize = @min(@as(usize, n), ids.len - follow_start);
            try x.absorbs.append(x.gpa, .{
                .stream = s,
                .features = f,
                .start = from,
                .follow = ids[follow_start..][0..follow_len],
            });
            if (warm_last and from + n == ids.len) if (x.lanes.getPtr(s)) |lane| {
                lane.warmed_last = true;
                lane.rows = true;
            };
        }
        if (x.absorbs.items.len > 0) try x.drafter.absorb(x.absorbs.items);
        return true;
    }

    /// A step of the target's prompt pass, then the drafter absorbs its rows (as `take`); it opens at the first step.
    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const x = self(ptr);
        prop.syncStreamHints(s.proposer, s.prompt_len, s.think_open, s.think_end);
        const step = x.target.vtable.prefill_step.?;
        if (!s.drafts) return step(x.target.ptr, s, max_rows);
        errdefer x.dropStream(s);
        const done = try step(x.target.ptr, s, max_rows);
        if (!x.lanes.contains(s)) { // the target's lane is open now: the drafter that keeps its stream's rows finds it
            try x.lanes.ensureUnusedCapacity(x.gpa, 1);
            try x.drafter.open(s);
            x.lanes.putAssumeCapacity(s, .{});
        }
        const lane = x.lanes.getPtr(s).?;
        const from = lane.stepped orelse s.cached; // a resumed pass starts at its kept state
        const to: u64 = if (done) s.prompt().len else s.fill_at.load(.monotonic);
        lane.stepped = if (done) null else to;
        if (to > from) try take(x, s, try x.target.features(s, x.drafter.taps(), from, @intCast(to - from)), from);
        return done;
    }

    /// A prompt chunk's rows (including the final prompt row when the drafter sets prefill_warm_last_row).
    fn take(ptr: *anyopaque, s: *Stream, f: be.Features, start: u64) anyerror!void {
        const x = self(ptr);
        const ids = s.prompt();
        const warm_last = x.drafter.facts().prefill_warm_last_row;
        const limit: u64 = if (warm_last) ids.len else ids.len - 1;
        if (start >= limit) return;
        var rows = f;
        rows.rows = @intCast(@min(@as(u64, f.rows), limit - start));
        const follow_start: usize = @min(@as(usize, @intCast(start + 1)), ids.len);
        const follow_len: usize = @min(@as(usize, rows.rows), ids.len - follow_start);
        try x.drafter.absorb(&.{.{ .stream = s, .features = rows, .start = start, .follow = ids[follow_start..][0..follow_len] }});
        if (warm_last and start + rows.rows == ids.len) if (x.lanes.getPtr(s)) |lane| {
            lane.warmed_last = true;
            lane.rows = true;
        };
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        return self(ptr).target.first(s, position);
    }

    fn firstRow(ptr: *anyopaque, s: *Stream) anyerror!@import("logprob.zig").Row {
        return self(ptr).target.firstRow(s);
    }

    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const t = self(ptr).target;
        const masked = t.vtable.first_masked orelse return error.StructuresUnsupported;
        return masked(t.ptr, s, position, mask);
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        return self(ptr).target.queue(s, feed, position);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self(ptr).target.read(handle);
    }

    /// Held drafts reach the target as host tokens, all streams read back in one call (fillers: the pending token).
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        x.windows.clearRetainingCapacity();
        try x.windows.appendSlice(x.gpa, windows);
        // a window carrying the stream's grown tree (allocation may keep only its first nodes): how many it offers
        for (windows) |w| {
            prop.syncStreamHints(w.stream.proposer, w.stream.prompt_len, w.stream.think_open, w.stream.think_end);
            if (x.lanes.getPtr(w.stream)) |lane| {
                const head = lane.tree_first orelse continue;
                lane.offered = if (w.held == 0 and w.tokens.len > 0 and w.tokens[0] == head) @intCast(w.tokens.len) else 0;
                lane.tree_first = null;
            }
        }
        var total: usize = 0;
        var through = x.held_on_target;
        for (windows) |w| {
            if (w.held > 0 and w.tokens.len != 0) return error.MixedDrafts;
            total += w.held;
            if (through and w.held > 0 and (x.lanes.getPtr(w.stream) orelse return error.NotDrafting).filler > 0) through = false;
        }
        if (total == 0 or through) return x.target.verify(x.windows.items, out);
        try x.tokens.resize(x.gpa, total);
        x.streams.clearRetainingCapacity();
        x.outs.clearRetainingCapacity();
        var at: usize = 0;
        for (windows, x.windows.items) |w, *v| {
            if (w.held == 0) continue;
            const lane = x.lanes.getPtr(w.stream) orelse return error.NotDrafting;
            const slot = x.tokens.items[at..][0..w.held];
            at += w.held;
            v.tokens = slot;
            v.held = 0;
            if (lane.filler > 0) {
                @memset(slot, w.pending);
                lane.filler = 0;
                continue;
            }
            try x.streams.append(x.gpa, w.stream);
            try x.outs.append(x.gpa, slot);
        }
        if (x.streams.items.len > 0) try x.drafter.held(x.streams.items, x.outs.items);
        return x.target.verify(x.windows.items, out);
    }

    /// One stream's held drafts as host tokens for a grammar to walk (fillers: the pending token, kept for the verify).
    fn held(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        const x = self(ptr);
        const lane = x.lanes.getPtr(s) orelse return error.NotDrafting;
        if (lane.filler > 0) {
            @memset(out, s.pending.?);
            return;
        }
        try x.drafter.held(&.{s}, &.{out});
    }

    /// The target keeps from the windows it verified (host tokens): the round loop's, position for position.
    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        if (windows.len != x.windows.items.len) return error.WindowMismatch;
        for (windows, x.windows.items) |w, v| if (w.stream != v.stream) return error.WindowMismatch;
        return x.target.keep(x.windows.items, paths);
    }

    /// One absorb for every request's kept rows, then one hold for every request that wants drafts and can draft.
    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        x.absorbs.clearRetainingCapacity();
        x.holds.clearRetainingCapacity();
        try x.firsts.resize(x.gpa, requests.len);
        var warmed_first = false;
        for (requests, x.firsts.items) |r, *tok| {
            prop.syncStreamHints(r.stream.proposer, r.stream.prompt_len, r.stream.think_open, r.stream.think_end);
            if (r.lanes != null and !x.drafter.facts().trees) return error.TreesNotBuilt;
            const lane = x.lanes.getPtr(r.stream) orelse return error.NotDrafting;
            lane.filler = 0; // a new request supersedes fillers a copy round left unused
            var pending: u32 = undefined;
            if (r.rows) |rows| {
                // a tree's kept path names the window's rows out of order: the features of all up to its last
                var prefix = true;
                for (rows, 0..) |row, i| prefix = prefix and row == i;
                const n: u32 = @intCast(if (prefix) rows.len else rows[rows.len - 1] + 1);
                const f = try x.target.features(r.stream, x.drafter.taps(), r.start, n);
                try x.absorbs.append(x.gpa, .{ .stream = r.stream, .features = f, .start = r.start, .follow = r.follow[0..rows.len], .rows = if (prefix) null else rows, .prompt = false, .propose = r.depth > 0, .offered = lane.offered });
                lane.offered = 0;
                pending = r.follow[rows.len - 1];
                lane.rows = true;
            } else {
                const feed = r.first orelse return error.NoFirstToken;
                tok.* = switch (feed) {
                    .handle => |h| try x.target.read(h),
                    .value => |v| v,
                };
                pending = tok.*;
                const last = r.stream.prompt_len - 1;
                if (lane.warmed_last) {
                    lane.warmed_last = false;
                    lane.rows = true;
                    warmed_first = true;
                } else if (r.stream.cached <= last) {
                    const f = try x.target.features(r.stream, x.drafter.taps(), last, 1);
                    try x.absorbs.append(x.gpa, .{ .stream = r.stream, .features = f, .start = last, .follow = @as(*const [1]u32, tok), .propose = r.depth > 0 });
                    lane.rows = true;
                }
            }
            if (r.depth == 0) continue;
            if (!lane.rows) { // nothing to draft from yet: fillers this round, the drafter from the next
                lane.filler = r.depth;
                continue;
            }
            try x.holds.append(x.gpa, .{ .stream = r.stream, .pending = pending, .position = r.position, .depth = r.depth, .plan = r.plan, .lanes = r.lanes, .tokens = r.stream.context.items, .sampling = r.stream.sampling });
        }
        if (warmed_first and x.absorbs.items.len == 0 and x.holds.items.len > 0)
            return x.drafter.hold(x.holds.items);
        if (x.drafter.vtable.draft_round) |f| {
            if ((x.drafter.proposal_head == null or x.drafter.proposal_head.?.mode == .legacy) and
                (x.absorbs.items.len > 0 or x.holds.items.len > 0))
            {
                return f(x.drafter.ptr, x.absorbs.items, x.holds.items);
            }
        }
        if (x.absorbs.items.len > 0) try x.drafter.absorb(x.absorbs.items);
        if (x.holds.items.len > 0) try x.drafter.hold(x.holds.items);
    }

    /// A drafter-grown tree's node chances (false: none, so the rule's per-depth rates price it).
    fn probabilities(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const x = self(ptr);
        if (!x.lanes.contains(s)) return false;
        return x.drafter.chances(s, out);
    }

    /// A drafter-grown tree as host tokens and parents; null: the drafter holds a chain or nothing grown.
    fn tree(ptr: *anyopaque, s: *Stream, gpa: Allocator) anyerror!?Held {
        const x = self(ptr);
        const lane = x.lanes.getPtr(s) orelse return null;
        if (lane.filler > 0) return null;
        const grown = try x.drafter.tree(s, gpa) orelse return null;
        lane.tree_first = if (grown.tokens) |t| (if (t.len > 0) t[0] else null) else null;
        return grown;
    }

    /// A stream another driver decoded on the drafter's own state (a lone driver): the next draft absorbs and holds.
    pub fn adopt(x: *Drafted, s: *Stream) !void {
        if (!x.lanes.contains(s)) {
            try x.lanes.ensureUnusedCapacity(x.gpa, 1);
            try x.drafter.open(s);
        }
        x.lanes.putAssumeCapacity(s, .{ .rows = true });
    }

    fn dropStream(x: *Drafted, s: *Stream) void {
        if (x.lanes.remove(s)) x.drafter.release(s);
        x.target.release(s);
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropStream(s);
    }
};

test "draft_round fuses absorb and hold" {
    const gpa = std.testing.allocator;
    const Mock = struct {
        rounds: u32 = 0,
        absorbs: u32 = 0,
        holds: u32 = 0,
        rows: [4]u32 = .{ 1, 2, 3, 4 },
        fn cast(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn taps(_: *anyopaque) []const u32 {
            return &.{0};
        }
        fn facts(_: *anyopaque) dr.Facts {
            return .{ .depth = 2, .step_ms = 0.5 };
        }
        fn open(_: *anyopaque, _: *Stream) anyerror!void {}
        fn absorb(ptr: *anyopaque, _: []const dr.Absorb) anyerror!void {
            cast(ptr).absorbs += 1;
        }
        fn hold(ptr: *anyopaque, _: []const dr.Hold) anyerror!void {
            cast(ptr).holds += 1;
        }
        fn draftRound(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!void {
            const m = cast(ptr);
            m.rounds += 1;
            try std.testing.expectEqual(@as(usize, 1), absorbs.len);
            try std.testing.expectEqual(@as(usize, 1), holds.len);
        }
        fn held(_: *anyopaque, _: []const *Stream, _: []const []u32) anyerror!void {}
        fn release(_: *anyopaque, _: *Stream) void {}
        fn prefill(_: *anyopaque, _: *Stream) anyerror!void {}
        fn prefillFeatures(ptr: *anyopaque, s: *Stream, _: []const u32, sink: be.FeatureSink) anyerror!void {
            const m = cast(ptr);
            try sink.take(sink.ptr, s, .{ .buffer = @intFromPtr(&m.rows), .rows = 4, .row_bytes = 4, .space = .host, .dtype = .u32 }, 0);
        }
        fn features(ptr: *anyopaque, _: *Stream, _: []const u32, _: u64, n: u32) anyerror!be.Features {
            return .{ .buffer = @intFromPtr(&cast(ptr).rows), .rows = n, .row_bytes = 4, .space = .host, .dtype = .u32 };
        }
        fn first(_: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
            return 0;
        }
        fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
            return 0;
        }
        fn read(_: *anyopaque, _: u64) anyerror!u32 {
            return 7;
        }
        fn verify(_: *anyopaque, _: []const be.Window, _: []be.Verified) anyerror!void {}
        fn keep(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {}
        fn draftFn(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}
    };
    var mock: Mock = .{};
    const target: be.Backend = .{ .ptr = &mock, .vtable = &.{ .prefill = Mock.prefill, .prefill_features = Mock.prefillFeatures, .features = Mock.features, .first = Mock.first, .queue = Mock.queue, .read = Mock.read, .verify = Mock.verify, .keep = Mock.keep, .draft = Mock.draftFn, .release = Mock.release } };
    const drafter: dr.Drafter = .{ .ptr = &mock, .vtable = &.{ .taps = Mock.taps, .facts = Mock.facts, .open = Mock.open, .absorb = Mock.absorb, .hold = Mock.hold, .draft_round = Mock.draftRound, .held = Mock.held, .release = Mock.release } };
    var x = try Drafted.init(gpa, target, drafter);
    defer x.deinit();
    var s = try Stream.init(gpa, .{ .id = "dr", .prompt = &.{ 10, 20, 30, 40 }, .max_new = 4 });
    defer s.deinit(gpa);
    try x.backend().prefill(&s);
    defer x.backend().release(&s);
    try std.testing.expectEqual(@as(u32, 1), mock.absorbs);
    try x.backend().draft(&.{.{ .stream = &s, .follow = &.{}, .first = .{ .value = 50 }, .rows = null, .start = 4, .position = 5, .depth = 2 }});
    try std.testing.expectEqual(@as(u32, 1), mock.rounds);
    try std.testing.expectEqual(@as(u32, 1), mock.absorbs);
    try std.testing.expectEqual(@as(u32, 0), mock.holds);
}

test "V15-C1 Drafted.backend forwards prefill_many + many_rows and absorbs tapped features cleanly" {
    const gpa = std.testing.allocator;
    const MockMany = struct {
        warm_last: bool = true,
        take_many: bool = true,
        fail_absorb: bool = false,
        many_calls: u32 = 0,
        opened_drafter: u32 = 0,
        released_drafter: u32 = 0,
        released_target: u32 = 0,
        absorb_calls: u32 = 0,
        absorbed_streams: u32 = 0,
        absorbed_rows_total: u32 = 0,
        rows: [8]u32 = .{ 1, 2, 3, 4, 5, 6, 7, 8 },

        fn cast(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn taps(_: *anyopaque) []const u32 {
            return &.{0};
        }
        fn facts(ptr: *anyopaque) dr.Facts {
            return .{ .depth = 2, .step_ms = 0.5, .prefill_warm_last_row = cast(ptr).warm_last };
        }
        fn openDrafter(ptr: *anyopaque, _: *Stream) anyerror!void {
            cast(ptr).opened_drafter += 1;
        }
        fn absorb(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
            const m = cast(ptr);
            if (m.fail_absorb) return error.OutOfMemory;
            m.absorb_calls += 1;
            m.absorbed_streams += @intCast(items.len);
            for (items) |it| m.absorbed_rows_total += it.features.rows;
        }
        fn hold(_: *anyopaque, _: []const dr.Hold) anyerror!void {}
        fn held(_: *anyopaque, _: []const *Stream, _: []const []u32) anyerror!void {}
        fn releaseDrafter(ptr: *anyopaque, _: *Stream) void {
            cast(ptr).released_drafter += 1;
        }
        fn releaseTarget(ptr: *anyopaque, _: *Stream) void {
            cast(ptr).released_target += 1;
        }
        fn prefill(_: *anyopaque, _: *Stream) anyerror!void {}
        fn prefillManyTarget(ptr: *anyopaque, _: []const *Stream) anyerror!bool {
            const m = cast(ptr);
            m.many_calls += 1;
            return m.take_many;
        }
        fn features(ptr: *anyopaque, _: *Stream, _: []const u32, _: u64, n: u32) anyerror!be.Features {
            return .{ .buffer = @intFromPtr(&cast(ptr).rows), .rows = n, .row_bytes = 4, .space = .host, .dtype = .u32 };
        }
        fn first(_: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
            return 0;
        }
        fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
            return 0;
        }
        fn read(_: *anyopaque, _: u64) anyerror!u32 {
            return 7;
        }
        fn verify(_: *anyopaque, _: []const be.Window, _: []be.Verified) anyerror!void {}
        fn keep(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {}
        fn draftFn(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}
    };

    var m: MockMany = .{ .warm_last = true };
    const target: be.Backend = .{ .ptr = &m, .vtable = &.{
        .prefill = MockMany.prefill,
        .prefill_many = MockMany.prefillManyTarget,
        .many_rows = 512,
        .features = MockMany.features,
        .first = MockMany.first,
        .queue = MockMany.queue,
        .read = MockMany.read,
        .verify = MockMany.verify,
        .keep = MockMany.keep,
        .draft = MockMany.draftFn,
        .release = MockMany.releaseTarget,
    } };
    const drafter: dr.Drafter = .{ .ptr = &m, .vtable = &.{
        .taps = MockMany.taps,
        .facts = MockMany.facts,
        .open = MockMany.openDrafter,
        .absorb = MockMany.absorb,
        .hold = MockMany.hold,
        .held = MockMany.held,
        .release = MockMany.releaseDrafter,
    } };
    var x = try Drafted.init(gpa, target, drafter);
    defer x.deinit();
    const b = x.backend();
    try std.testing.expect(b.vtable.prefill_many != null);
    try std.testing.expectEqual(@as(u32, 512), b.vtable.many_rows);

    var s0 = try Stream.init(gpa, .{ .id = "s0", .prompt = &.{ 10, 20, 30, 40 }, .max_new = 4 });
    defer s0.deinit(gpa);
    var s1 = try Stream.init(gpa, .{ .id = "s1", .prompt = &.{ 11, 21, 31, 41, 51 }, .max_new = 4 });
    defer s1.deinit(gpa);
    s1.cached = 2; // resumed prefix: only rows [2..5) = 3 rows absorbed under warm_last
    var s2 = try Stream.init(gpa, .{ .id = "s2", .prompt = &.{ 12, 22, 32 }, .max_new = 4, .drafts = false });
    defer s2.deinit(gpa);

    const ss = [_]*Stream{ &s0, &s1, &s2 };
    try std.testing.expect(try b.vtable.prefill_many.?(b.ptr, &ss));
    try std.testing.expectEqual(@as(u32, 1), m.many_calls);
    try std.testing.expectEqual(@as(u32, 2), m.opened_drafter);
    try std.testing.expectEqual(@as(u32, 1), m.absorb_calls);
    try std.testing.expectEqual(@as(u32, 2), m.absorbed_streams);
    try std.testing.expectEqual(@as(u32, 4 + 3), m.absorbed_rows_total);
    try std.testing.expect(x.lanes.get(&s0).?.warmed_last);
    try std.testing.expect(x.lanes.get(&s1).?.warmed_last);
    try std.testing.expect(x.lanes.get(&s2) == null);
    for (ss) |s| b.release(s);
    try std.testing.expectEqual(@as(u32, 2), m.released_drafter);
    try std.testing.expectEqual(@as(u32, 3), m.released_target);

    // Refusal path leaves drafter untouched; absorb failure rolls back all streams atomically.
    m.take_many = false;
    try std.testing.expect(!(try b.vtable.prefill_many.?(b.ptr, &ss)));
    try std.testing.expectEqual(@as(u32, 2), m.opened_drafter);

    m.take_many = true;
    m.fail_absorb = true;
    try std.testing.expectError(error.OutOfMemory, b.vtable.prefill_many.?(b.ptr, &ss));
    try std.testing.expectEqual(@as(u32, 4), m.released_drafter);
    try std.testing.expectEqual(@as(u32, 6), m.released_target);
}
