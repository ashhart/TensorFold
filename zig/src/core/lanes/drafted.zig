//! A target backend with an external drafter in front; deinit releases no stream, so callers release first.
const std = @import("std");
const Allocator = std.mem.Allocator;
const be = @import("backend.zig");
const Model = @import("config.zig").Model;
const Stream = @import("stream.zig").Stream;
const Held = @import("stream.zig").Held;
const dr = @import("drafter.zig");

const DraftStats = struct {
    rounds: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    draft_rounds: std.atomic.Value(u64) = std.atomic.Value(u64).init(0), // windows with held > 0
    offered: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    kept: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    held_max: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    kept_max: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
};
var draft_stats: DraftStats = .{};
var draft_stats_env: ?bool = null; // the TF_DRAFT_STATS gate, read once (the hot path must not getenv per round)
var draft_debug_env: ?bool = null; // the TF_DRAFT_DEBUG gate, read once (the hot path must not getenv per round)

/// TF_ROUND_PROFILE: one line a drafted round, its phases in host-wall ms - held (the drafts'
/// DtoH waiting on the last hold), fwd (the verify window), keep, absorb, hold (the drafter's
/// launch). A phase a round skips rides into the next line; the wall's remainder = the lane
/// host's own time. The depth buckets accumulate across the run (kept/offers by held depth).
var profile_env: ?bool = null;
var profile_round: u64 = 0;
var profile: struct {
    held: f64 = 0,
    fwd: f64 = 0,
    keep: f64 = 0,
    absorb: f64 = 0,
    hold: f64 = 0,
    rows: usize = 0,
    offers: usize = 0,
    kept: usize = 0,
} = .{};
var profile_depths: [9]u64 = @splat(0);
var profile_offers_at: [9]u64 = @splat(0);

fn profileOn() bool {
    if (profile_env == null) profile_env = std.c.getenv("TF_ROUND_PROFILE") != null;
    return profile_env.?;
}

fn profileNow() f64 {
    const c = @import("sys").c;
    var t: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &t);
    return @as(f64, @floatFromInt(t.sec)) * 1e3 + @as(f64, @floatFromInt(t.nsec)) / 1e6;
}

/// What the wrapper knows of a drafting stream.
const Lane = struct {
    rows: bool = false, // the drafter has absorbed the row before the next draft (it can draft)
    filler: u32 = 0, // drafts the next verify takes as fillers instead (a prompt restored whole: no row to draft from)
    tree_first: ?u32 = null, // the first token of the grown tree read back this round, until a verify carries it
    offered: u32 = 0, // the grown tree's nodes the last verify carried, told to the drafter with its kept rows
    stepped: ?u64 = null, // a prompt pass going a step at a time: the prompt rows the drafter has been given
    owed_from: u64 = 0, // the first kept row the drafter has not absorbed (owed_n of them, depth-0 rounds')
    owed_n: u32 = 0,
    owed_follow: [dr.owed_max]u32 = undefined, // the token after each owed row, as its round gave it
    prompt_from: ?u64 = null, // a lazy drafter's prompt chunks from here wait in the target, absorbed at the last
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
    pub fn backend(x: *Drafted) be.Backend {
        const planned = if (x.drafter.proposal_head) |service| service.mode != .legacy and x.drafter.vtable.hold_planned != null and x.drafter.vtable.clear_proposals != null else false;
        return .{ .proposal_head = x.drafter.proposal_head, .ptr = x, .round_observer = x.target.round_observer, .first_before_draft = x.target.first_before_draft or x.drafter.lazy, .keep_full_lone = x.target.keep_full_lone, .penalties = x.target.penalties, .chunk_invariant = x.target.chunk_invariant, .warm_images = x.target.warm_images, .vtable = vtableFor(planned, x.target.vtable.prefill_step != null and x.target.vtable.reports_fill and x.target.vtable.features != null, x.target.vtable.cancel_prefill != null, x.first_rows, x.target.vtable.first_masked != null) };
    }

    /// One target shape's vtable; first_masked only where the target has one (null stays null: no false grammar offer).
    fn table(comptime planned: bool, comptime steps: bool, comptime cancels: bool, comptime rows: bool, comptime masks: bool) be.Backend.VTable {
        var v = legacy_vtable;
        if (planned) {
            v.proposal_draft = draft;
            v.clear_proposals = clearProposals;
        }
        if (steps) {
            v.prefill_step = prefillStep;
            v.reports_fill = true;
        }
        if (cancels) v.cancel_prefill = cancelPrefill;
        if (rows) v.first_row = firstRow;
        if (!masks) v.first_masked = null;
        return v;
    }

    const tables: [32]be.Backend.VTable = blk: {
        var out: [32]be.Backend.VTable = undefined;
        for (&out, 0..) |*v, i| v.* = table(i & 1 != 0, i & 2 != 0, i & 4 != 0, i & 8 != 0, i & 16 != 0);
        break :blk out;
    };

    fn vtableFor(planned: bool, steps: bool, cancels: bool, rows: bool, masks: bool) *const be.Backend.VTable {
        const i = @as(usize, @intFromBool(planned)) | @as(usize, @intFromBool(steps)) << 1 | @as(usize, @intFromBool(cancels)) << 2 |
            @as(usize, @intFromBool(rows)) << 3 | @as(usize, @intFromBool(masks)) << 4;
        return &tables[i];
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
        m.shared_heads = target.shared_heads and d.shared_heads;
        m.draft_probabilities = false;
        m.head_trees = d.trees;
        m.copy_first = d.copy_first;
        m.hold_costs = d.hold_costs;
        m.absorb_ms = if (d.lazy_rows > 0) d.absorb_ms else 0;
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
            if (d.shared_cap > 0) m.shared_mtp_cap = if (m.shared_mtp_cap > 0) @min(m.shared_mtp_cap, d.shared_cap) else d.shared_cap;
            m.draft_probabilities = x.drafter.vtable.chances != null;
            m.head_trees = false;
        }
        m.limit_shared_drafts = (target.limit_shared_drafts or d.limit_shared_drafts) and
            !m.draft_probabilities and m.draft_confidence == null;
        if (d.copy_match > 0) m.copy_match = d.copy_match;
        if (d.window_costs.len > 0) m.window_costs = d.window_costs;
        if (d.lane_costs.len > 0) m.lane_costs = d.lane_costs;
        if (d.shared_costs.len > 0) m.shared_costs = d.shared_costs;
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

    /// A reply of one token is the first token alone: no draft reads its prompt, so nothing is absorbed.
    fn drafting(s: *const Stream) bool {
        return s.max_new > 1;
    }

    /// Where the target's prompt pass started: the restore, or below it where the pass re-ran the kept rows.
    fn passFrom(s: *const Stream) u32 {
        return s.rebuilt orelse s.cached;
    }

    /// A fresh_only drafter's slot holds no restored row: unless the pass re-ran its reach, holds are fillers.
    fn restored(x: *const Drafted, s: *const Stream) bool {
        const from = passFrom(s);
        if (!x.drafter.fresh_only or from == 0) return false;
        const reach = x.drafter.facts().prompt_reach; // 0: unbounded
        return reach == 0 or from > (s.prompt().len -| 1) -| reach;
    }

    /// The target's prompt pass, then the drafter absorbs its rows but the last; a later failure releases both.
    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        try refuseBusy(x, s); // admission, before any target launch: the second stream fails whole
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
        const from: usize = passFrom(s);
        if (ids.len < from + 2 or !drafting(s) or x.restored(s)) return;
        try x.absorbPrompt(s, from, ids.len - 1);
    }

    /// Prompt rows [from, to) but the last, cut to those the drafter's reach reads: before the first token is out.
    fn absorbPrompt(x: *Drafted, s: *Stream, kept: u64, to: u64) !void {
        const reach = x.drafter.facts().prompt_reach;
        const from = if (reach > 0) @max(kept, (s.prompt().len - 1) -| reach) else kept;
        if (to > from) try take(x, s, try x.target.features(s, x.drafter.taps(), from, @intCast(to - from)), from);
    }

    /// A step of the target's prompt pass, then the drafter absorbs its rows (as `take`); it opens at the first step.
    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const x = self(ptr);
        try refuseBusy(x, s); // admission, before the target's first step runs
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
        const from = lane.stepped orelse passFrom(s); // a resumed pass starts at its kept state, or re-runs it
        const to: u64 = if (done) s.prompt().len else if (s.fed > 0) s.fed else s.fill_at.load(.monotonic);
        lane.stepped = if (done) null else to;
        if (!drafting(s) or x.restored(s)) return done;
        if (to > from and !done and x.waits(s, from)) {
            if (lane.prompt_from == null) lane.prompt_from = from; // absorbed with the last chunk's rows
        } else if (to > from) {
            const kept = lane.prompt_from orelse from;
            lane.prompt_from = null;
            try x.absorbPrompt(s, kept, to);
        }
        return done;
    }

    /// A lazy drafter's earlier chunk rows wait for the last chunk's where the target holds them (prompt_held).
    fn waits(x: *Drafted, s: *Stream, from: u64) bool {
        const d = x.drafter.facts();
        if (d.lazy_rows == 0) return false;
        const query = x.target.vtable.prompt_held orelse return false;
        const kept = query(x.target.ptr, s) orelse return false;
        return d.prompt_reach > 0 and kept <= @max(from, (s.prompt().len - 1) -| d.prompt_reach);
    }

    /// A prompt chunk's rows (including the final prompt row when the drafter sets prefill_warm_last_row).
    fn take(ptr: *anyopaque, s: *Stream, f: be.Features, start: u64) anyerror!void {
        const x = self(ptr);
        const ids = s.prompt();
        const warm_last = x.drafter.facts().prefill_warm_last_row;
        const limit: u64 = if (warm_last) ids.len else ids.len - 1;
        if (start >= limit or !drafting(s)) return;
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
        if (windows.len > 0 and profileOn()) {
            profile.rows = windows[0].rows();
            profile.offers = windows[0].held;
        }
        x.windows.clearRetainingCapacity();
        try x.windows.appendSlice(x.gpa, windows);
        // a window carrying the stream's grown tree (allocation may keep only its first nodes): how many it offers
        for (windows) |w| if (x.lanes.getPtr(w.stream)) |lane| {
            const head = lane.tree_first orelse continue;
            lane.offered = if (w.held == 0 and w.tokens.len > 0 and w.tokens[0] == head) @intCast(w.tokens.len) else 0;
            lane.tree_first = null;
        };
        var total: usize = 0;
        var through = x.held_on_target;
        for (windows) |w| {
            if (w.held > 0 and w.tokens.len != 0) return error.MixedDrafts;
            total += w.held;
            if (through and w.held > 0 and (x.lanes.getPtr(w.stream) orelse return error.NotDrafting).filler > 0) through = false;
        }
        if (total == 0 or through) {
            const t0 = profileNow();
            const got = x.target.verify(x.windows.items, out);
            if (profileOn()) profile.fwd += profileNow() - t0;
            return got;
        }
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
        if (x.streams.items.len > 0) {
            const t0 = profileNow();
            try x.drafter.held(x.streams.items, x.outs.items);
            if (profileOn()) profile.held += profileNow() - t0;
        }
        const t_fwd = profileNow();
        try x.target.verify(x.windows.items, out);
        if (profileOn()) profile.fwd += profileNow() - t_fwd;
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

        // Count draft statistics if enabled (the gate reads the env ONCE, lazily)
        if (draft_stats_env == null) draft_stats_env = std.c.getenv("TF_DRAFT_STATS") != null;
        if (draft_stats_env.?) {
            // Only count when lengths match (same as existing error handling)
            if (windows.len == paths.len) {
                _ = draft_stats.rounds.fetchAdd(1, .monotonic);
                var draft_rounds_inc: u64 = 0;

                var offered_sum: u64 = 0;
                var kept_sum: u64 = 0;
                var held_max: u64 = 0;
                var kept_max: u64 = 0;

                for (windows, paths) |w, p| {
                    if (w.held > 0) {
                        draft_rounds_inc = 1;
                        offered_sum += w.held;
                        // Only count window rows > 0 as kept drafts (exclude the pending row)
                        // In the window context, p.len represents the number of kept rows including the pending row
                        // We need to subtract 1 to exclude the pending row (row 0)
                        kept_sum += if (p.len > 0) p.len - 1 else 0;
                        held_max = @max(held_max, w.held);
                        kept_max = @max(kept_max, if (p.len > 0) p.len - 1 else 0);
                    }
                }

                _ = draft_stats.draft_rounds.fetchAdd(draft_rounds_inc, .monotonic);
                _ = draft_stats.offered.fetchAdd(offered_sum, .monotonic);
                _ = draft_stats.kept.fetchAdd(kept_sum, .monotonic);
                if (held_max > 0) {
                    _ = draft_stats.held_max.store(held_max, .monotonic);
                    _ = draft_stats.kept_max.store(kept_max, .monotonic);
                }

                // Print stats every 64 rounds
                const rounds_now = draft_stats.rounds.load(.monotonic);
                if (rounds_now % 64 == 0) {
                    const draft_rounds_now = draft_stats.draft_rounds.load(.monotonic);
                    const offered_now = draft_stats.offered.load(.monotonic);
                    const kept_now = draft_stats.kept.load(.monotonic);
                    const held_max_now = draft_stats.held_max.load(.monotonic);
                    const kept_max_now = draft_stats.kept_max.load(.monotonic);
                    const acceptance = if (offered_now > 0) @as(f64, @floatFromInt(kept_now)) / @as(f64, @floatFromInt(offered_now)) else 0.0;
                    const per_cycle = @as(f64, @floatFromInt(kept_now)) / @as(f64, @floatFromInt(rounds_now));
                    std.debug.print("[draft-stats] rounds={d} draft_rounds={d} offered={d} kept={d} held_max={d} kept_max={d} acceptance={d:.3} per_cycle={d:.2}\n", .{ rounds_now, draft_rounds_now, offered_now, kept_now, held_max_now, kept_max_now, acceptance, per_cycle });
                }
            }
        }

        // Debug prints for draft proposals
        if (draft_debug_env == null) draft_debug_env = std.c.getenv("TF_DRAFT_DEBUG") != null;
        if (draft_debug_env.?) {
            for (windows, paths) |w, p| {
                if (w.held > 0) {
                    const kept_n = p.len;
                    const max_print: usize = @min(4, kept_n);
                    std.debug.print("[draft-debug-t] pending={d} kept_n={d} kept[0..{d}]=", .{ w.pending, kept_n, max_print });
                    for (0..max_print) |ki| std.debug.print("{d} ", .{p[ki]});
                    std.debug.print("\n", .{});
                }
            }
        }

        const t_keep = profileNow();
        const kept_r = x.target.keep(x.windows.items, paths);
        if (profileOn() and windows.len == paths.len and windows.len > 0) {
            profile.keep += profileNow() - t_keep;
            const w0 = windows[0];
            if (w0.held > 0) {
                const d: usize = @min(w0.held, 8);
                const k: u64 = if (paths[0].len > 0) paths[0].len - 1 else 0;
                profile.kept = @intCast(k);
                profile_offers_at[d] += w0.held;
                profile_depths[d] += k;
            }
        }
        return kept_r;
    }

    /// One absorb for every request's kept rows, then one hold for every request that wants drafts and can draft.
    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        x.absorbs.clearRetainingCapacity();
        x.holds.clearRetainingCapacity();
        try x.firsts.resize(x.gpa, requests.len);
        const d = x.drafter.facts();
        const lazy = @min(d.lazy_rows, dr.owed_max);
        var warmed_first = false;
        for (requests, x.firsts.items) |r, *tok| {
            if (r.lanes != null and !d.trees) return error.TreesNotBuilt;
            const lane = x.lanes.getPtr(r.stream) orelse return error.NotDrafting;
            lane.filler = 0; // a new request supersedes fillers a copy round left unused
            if (x.restored(r.stream)) { // no absorb or hold: fillers until a rebuilt state; the first token still read
                if (r.rows == null) tok.* = try x.firstToken(r);
                lane.filler = r.depth;
                continue;
            }
            var pending: u32 = undefined;
            if (r.rows) |rows| {
                // a tree's kept path names the window's rows out of order: the features of all up to its last
                var prefix = true;
                for (rows, 0..) |row, i| prefix = prefix and row == i;
                const next = lane.owed_from + lane.owed_n == r.start; // owed rows end where this verify began
                const defer_ = prefix and r.depth == 0 and lane.offered == 0 and lane.owed_n + rows.len <= lazy and (lane.owed_n == 0 or next);
                if (lane.owed_n > 0 and !defer_) try x.payDebt(r.stream, lane, next);
                if (defer_) { // absorbed before the stream's next hold, with the rows of that round
                    if (lane.owed_n == 0) lane.owed_from = r.start;
                    @memcpy(lane.owed_follow[lane.owed_n..][0..rows.len], r.follow[0..rows.len]);
                    lane.owed_n += @intCast(rows.len);
                    lane.rows = true;
                    continue;
                }
                const n: u32 = @intCast(if (prefix) rows.len else rows[rows.len - 1] + 1);
                const f = try x.target.features(r.stream, x.drafter.taps(), r.start, n);
                try x.absorbs.append(x.gpa, .{ .stream = r.stream, .features = f, .start = r.start, .follow = r.follow[0..rows.len], .rows = if (prefix) null else rows, .prompt = false, .propose = r.depth > 0, .offered = lane.offered });
                lane.offered = 0;
                pending = r.follow[rows.len - 1];
                lane.rows = true;
            } else {
                if (lane.owed_n > 0) try x.payDebt(r.stream, lane, true);
                tok.* = try x.firstToken(r);
                pending = tok.*;
                const last = r.stream.prompt_len - 1;
                if (lane.warmed_last) {
                    lane.warmed_last = false;
                    lane.rows = true;
                    warmed_first = true;
                } else if (r.stream.cached <= last and r.depth == 0 and lazy > 0) {
                    lane.owed_from = last;
                    lane.owed_follow[0] = tok.*;
                    lane.owed_n = 1;
                    lane.rows = true;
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
        if (x.absorbs.items.len > 0) {
            const t0 = profileNow();
            try x.drafter.absorb(x.absorbs.items);
            if (profileOn()) profile.absorb += profileNow() - t0;
        }
        if (x.holds.items.len > 0) {
            const t0 = profileNow();
            try x.drafter.hold(x.holds.items);
            if (profileOn()) profile.hold += profileNow() - t0;
        }
        if (profileOn()) {
            profile_round += 1;
            std.debug.print("[round-profile] n={d} rows={d} offers={d} kept={d} held={d:.2} fwd={d:.2} keep={d:.2} absorb={d:.2} hold={d:.2}\n", .{ profile_round, profile.rows, profile.offers, profile.kept, profile.held, profile.fwd, profile.keep, profile.absorb, profile.hold });
            if (profile_round % 128 == 0) {
                std.debug.print("[round-profile-depths] at={d}", .{profile_round});
                for (profile_offers_at, 0..) |o, i| std.debug.print(" d{d}:{d}/{d}", .{ i, profile_depths[i], o });
                std.debug.print("\n", .{});
            }
            profile = .{};
        }
    }

    /// A request's prompt-last token: read back from the target, or the value it was given.
    fn firstToken(x: *Drafted, r: be.DraftRequest) !u32 {
        const feed = r.first orelse return error.NoFirstToken;
        return switch (feed) {
            .handle => |h| try x.target.read(h),
            .value => |v| v,
        };
    }

    /// The owed rows, oldest first, ahead of this round's: one view of the target's features (at most owed_max rows).
    fn payDebt(x: *Drafted, s: *Stream, lane: *Lane, contiguous: bool) !void {
        if (!contiguous) return error.OwedRowsNotContiguous;
        const f = try x.target.features(s, x.drafter.taps(), lane.owed_from, lane.owed_n);
        try x.absorbs.append(x.gpa, .{ .stream = s, .features = f, .start = lane.owed_from, .follow = lane.owed_follow[0..lane.owed_n], .prompt = false, .propose = true });
        lane.owed_n = 0; // the slice above stays valid: no other request of this round names this stream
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

    /// Admission (PR 5102 owner round 2, ask 3): concurrent drafting is unsupported on a
    /// one-stream drafter, so its second live stream is refused here — at admission, before any
    /// target launch and before any existing-stream state is touched; the live one runs on.
    fn refuseBusy(x: *Drafted, s: *Stream) !void {
        if (!s.drafts) return; // drafts off: the drafter never enters this stream's path
        if (!x.drafter.facts().one_stream) return;
        if (x.lanes.contains(s)) return; // the stream's own pass continues (a resumed prompt)
        if (x.lanes.count() != 0) return error.DrafterBusy;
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
