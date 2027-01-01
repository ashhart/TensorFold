//! The lane round loop (Python FamilyRounds and SharedRounds): every decision and cost update in Python's order.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Config = @import("config.zig").Config;
const depth = @import("depth.zig");
const ctx = @import("ctx_bucket.zig");
const accept = @import("accept.zig");
const be = @import("backend.zig");
const sm = @import("stream.zig");
const ev = @import("events.zig");
const win = @import("windows.zig");
const shape = @import("shape.zig");
const plan_lanes = @import("plan_lanes.zig");
const fill = @import("fill.zig");
const trail = @import("trail.zig");
const lone_costs = @import("lone_costs.zig");
const open = @import("open.zig");
const handover = @import("handover.zig");
const trim = @import("trim.zig");
const stage_rounds = @import("stage_rounds.zig");
const land = @import("land.zig").land;
const Stream = sm.Stream;
const Feed = be.Feed;
const LogRow = @import("logprob.zig").Row;
const Plan = win.Plan;
const f = ev.f;
const str = trail.str;
const int = trail.int;
pub const Outcome = struct { got: []const u32, path: []const u32, cut: ?usize, follow: []const u32 };
const Result = struct { rows: u32, keep: u32, got: []const u32 };
const Unread = struct { event: usize, handle: u64 };
pub const Engine = struct {
    const pieces_ = @import("pieces.zig");
    pub const beginStream = pieces_.beginStream;
    pub const piece = pieces_.piece;
    pub const pieces = pieces_.pieces;
    pub const prepareFinals = pieces_.prepareFinals;
    pub const finishStream = pieces_.finishStream;
    pub const finishStreams = pieces_.finishStreams;
    gpa: Allocator,
    cfg: *const Config,
    backend: be.Backend,
    clock: be.Clock,
    log: ?*ev.Log = null,
    trim: ?trim.Trim = null, // a family's row policy in place of the built-in allocation (lanes/trim.zig)
    rule: depth.Rule,
    live: std.ArrayList(*Stream) = .empty, // admitted streams in admission order (Python `_live`)
    admitted: u32 = 0, // the streams its host serves at once (LaneHost.init; 0: none known), Config.streamsAtOnce
    arriving: *const usize = &@as(usize, 0), // its host's count of prompts filling: streams the next rounds share
    drafted: u64 = 0,
    accepted: u64 = 0,
    shared_rounds: u64 = 0,
    reprobe_clock: u64 = 0, // shared rounds with a stream eligible to re-probe (shared_reprobe.zig)
    reprobe_round: u64 = 0, // reprobe_clock at the last zero-grant re-probe
    reprobe_spacing: u64 = 0, // eligible shared rounds between re-probes now (0: reprobe_after / 2)
    late: @import("late_draft.zig").State = .{},
    alone: bool = true, // this step has one live stream: its copies may take their ramp
    lone_kept: [2][lone_costs.bands]?lone_costs.Kept = @splat(@splat(null)), // the newest lone calibrations, greedy then sampled, a band each
    priced_states: std.AutoHashMapUnmanaged(*Stream, @import("window_price.zig").State) = .empty,
    steps: u64 = 0,
    grammar_round: @import("grammar_time.zig").Round = .{},
    grammar_workers: @import("grammar_parallel.zig").State = .{},
    arena: std.heap.ArenaAllocator, // a round's temporaries
    unread: std.ArrayList(Unread) = .empty, // queued draws the log reads at the step's end
    price_log: ?bool = null, // TF_SHARED_PRICE_LOG, read at the first priced shared round (lanes/price_log.zig)
    preempt: @import("preempt.zig").State = .{},
    stage: stage_rounds.State = .{}, // pipelined shared rounds in flight (stage_rounds.zig)
    pub fn init(gpa: Allocator, cfg: *const Config, backend: be.Backend, clock: be.Clock) Engine {
        return .{
            .gpa = gpa,
            .cfg = cfg,
            .backend = backend,
            .clock = clock,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .rule = .{
                .gpa = gpa,
                .k = cfg.k,
                .prior = cfg.depth_prior,
                .most_drafts = cfg.most_drafts,
                .shared_cap = cfg.shared_mtp_cap,
                .family_costs = &cfg.family_costs,
                .shared_costs = &cfg.shared_costs,
                .lone_verify_costs = cfg.lone_verify_costs,
                .mtp_step_ms = cfg.mtp_step_ms,
                .draft_step_ms = cfg.draft_step_ms,
                .plain_guard = cfg.plain_guard,
                .copy_guard = cfg.copy_guard,
                .node_probabilities = cfg.node_probabilities,
                .granted_depth = cfg.granted_depth,
                .confidence_floor = cfg.draft_confidence,
                .plain_streams = cfg.plain_streams,
                .batch_rows = cfg.batch_rows,
                .batched_heads = cfg.draft_streams,
            },
        };
    }

    pub fn deinit(e: *Engine) void {
        @import("window_price.zig").deinit(e);
        e.preempt.deinit(e.gpa, e.backend);
        e.grammar_workers.deinit(e.gpa);
        e.live.deinit(e.gpa);
        e.unread.deinit(e.gpa);
        e.rule.deinit();
        for (&e.lone_kept) |*mode| for (mode) |*k| if (k.*) |*x| x.deinit(e.gpa);
        e.stage.deinit(e.gpa);
        e.arena.deinit();
    }

    /// Streams holding or about to hold a row (paused ones included).
    pub fn activeCount(e: *const Engine) usize {
        var n: usize = 0;
        for (e.live.items) |s| n += @intFromBool(!s.finished);
        return n;
    }
    pub const addStream = open.add;
    pub const addStreamCommitted = open.addCommitted;
    pub const addStreams = open.addStreams;
    pub const addStreamsBatched = open.addStreamsBatched;
    pub const batchable = open.batchable;

    /// Whether the backend prefills several prompts in one pass (addStreams batches them).
    pub fn batchesPrompts(e: *const Engine) bool {
        return e.backend.vtable.prefill_many != null;
    }
    pub const opened = open.opened;
    pub const fills = open.fills;
    pub const fillStream = open.fillStream;
    pub const fillStreamCommitted = open.fillStreamCommitted;
    pub const adopt = handover.adopt;
    pub const detach = handover.detach;
    pub const discard = handover.discard;
    pub const sweep = handover.sweep;

    /// One round for every live stream (Python `_family_step`).
    pub fn step(e: *Engine) !void {
        _ = e.arena.reset(.retain_capacity);
        const a = e.arena.allocator();
        try trail.event(e, &.{ f("ev", str("step")), f("index", int(e.steps)) });
        e.steps += 1;
        e.preempt.step_committed = 0;
        try e.stage.take(); // a settle between steps that failed fails this round
        try @import("preempt.zig").readmit(e);
        var live: std.ArrayList(*Stream) = .empty;
        for (e.live.items) |s| {
            if (!s.finished and !s.paused) try live.append(a, s);
        }
        if (live.items.len > 1 and e.cfg.family_streams) {
            // a shared round is synchronous: a stream that ran a step ahead lands its queued token first
            for (live.items) |s| if (s.inflight != null) try e.landInflight(s);
            var kept: usize = 0;
            for (live.items) |s| {
                if (s.finished) continue;
                live.items[kept] = s;
                kept += 1;
            }
            live.shrinkRetainingCapacity(kept);
        }
        e.alone = live.items.len == 1;
        if (!e.alone) for (live.items) |s| {
            s.shared_round = true;
        };
        if (live.items.len > 1 and e.cfg.family_streams) {
            const k = try e.backend.stageRounds();
            if (k > 0) try stage_rounds.shared(e, live.items, k, Engine.askDrafts) else try e.roundStreams(try e.turns(live.items, e.cfg.streamsAtOnce(e.admitted)));
        } else {
            if (e.stage.count > 0) try e.settle(); // a lone round runs with no shared round in flight
            for (live.items) |s| {
                if (s.finished or s.paused) continue;
                // logprobs and grammars take verify windows: rows' logits are read, or bits made, before a forward
                const windowed = (e.cfg.family_mtp and s.drafts) or !e.cfg.pipelined or s.logprobs != null or s.grammar != null or (s.drafts and s.draft_hint != null);
                const r = if (windowed) try e.familyRound(s, null) else try e.pipelinedRound(s);
                if (r.rows > 0) s.min_rows = if (s.min_rows == 0) r.rows else @min(s.min_rows, r.rows);
            }
        }
        if (e.preempt.step_committed > 0) e.preempt.committed_rounds += 1;
        try trail.resolve(e);
        try e.sweep();
        try trail.state(e);
    }

    /// The next shared round's streams, each marked served by it.
    pub fn turns(e: *Engine, live: []*Stream, most: usize) ![]*Stream {
        const chosen = try e.takeTurns(live, most);
        e.shared_rounds += 1;
        for (chosen) |s| s.served = e.shared_rounds;
        return chosen;
    }

    /// Least recently served streams within the stream (`most`) and row limits, never cutting pending or forced rows.
    fn takeTurns(e: *Engine, live: []*Stream, most: usize) ![]*Stream {
        const a = e.arena.allocator();
        const order = try a.alloc(usize, live.len);
        for (order, 0..) |*o, i| o.* = i;
        const Ctx = struct {
            live: []*Stream,
            fn served(c: @This(), i: usize) i64 {
                return if (c.live[i].served) |v| @intCast(v) else -1;
            }
            fn less(c: @This(), x: usize, y: usize) bool {
                const sx = c.served(x);
                const sy = c.served(y);
                return sx < sy or (sx == sy and x < y);
            }
        };
        std.mem.sort(usize, order, Ctx{ .live = live }, Ctx.less);
        var chosen: std.ArrayList(usize) = .empty;
        var rows: u64 = 0;
        for (order) |i| {
            const s = live[i];
            const need: u64 = if (s.drafts) @max(@min(e.cfg.base_width, e.cfg.batch_rows, 1 + s.force.items.len), @min(e.cfg.batch_rows, 1 + e.cfg.k.lane_depth)) else 1;
            if (chosen.items.len == most) break;
            if (chosen.items.len > 0 and rows + need > e.cfg.batch_rows) continue;
            try chosen.append(a, i);
            rows += need;
        }
        std.mem.sort(usize, chosen.items, {}, std.sort.asc(usize));
        const out = try a.alloc(*Stream, chosen.items.len);
        const ids = try a.alloc(ev.Value, chosen.items.len);
        for (out, ids, chosen.items) |*o, *id, i| {
            o.* = live[i];
            id.* = str(live[i].id);
        }
        try trail.event(e, &.{ f("ev", str("turns")), f("streams", .{ .list = ids }) });
        return out;
    }

    /// One stream's round: verify pending and drafted tokens together, keep drafts to the first mismatch.
    fn familyRound(e: *Engine, s: *Stream, copied: ?win.Copy) !Result {
        if (comptime @import("profile").round_attribution.enabled) if (e.backend.round_observer) |o| if (o.begin) |begin| begin(o.ptr, &.{s});
        errdefer if (comptime @import("profile").round_attribution.enabled) if (e.backend.round_observer) |o| if (o.abort) |abort| abort(o.ptr);
        if (comptime @import("profile").round_attribution.enabled) if (e.clock.vtable.policy != null) e.clock.policy(.round, @import("policy_clock.zig").roundKey(&.{s}));
        e.clock.start();
        try e.late.flush(e, Engine.askDrafts);
        const priced = s.priced;
        s.priced = null;
        const a, const round_ctx = .{ e.arena.allocator(), ctx.ofStream(s) };
        var plans = [_]Plan{try win.plan(e, s, copied)};
        const block = e.cfg.k.lone_chances and e.alone and plans[0].kind == .head; // its rows may all be priced away below
        if (plans[0].kind == .head and (e.cfg.node_probabilities or block or e.trim != null or lone_costs.enabled(e, plans[0]))) try win.allocate(e, &plans);
        try win.constrain(e, &plans[0]);
        try @import("window_cut.zig").applyDraftBudgetWithEntropy(a, s, &plans[0], e.cfg.k.lane_depth == 0);
        const plan = plans[0];
        const early = e.cfg.family_mtp and s.drafts and plan.kind != .forced and e.cfg.speculate_early and plan.parents == null and s.grammar == null;
        const windows = [_]be.Window{try win.build(e, plan, early)};
        const rows = windows[0].rows();
        var out = [_]be.Verified{.{ .sampled = try a.alloc(u32, rows), .drafts = try a.alloc(u32, rows - 1), .rows = if (s.logprobs != null) try a.alloc(LogRow, rows) else &.{} }};
        if (!try @import("outgrown.zig").one(e, s, plan, &windows, &out)) return .{ .rows = 0, .keep = 0, .got = &.{} };
        const tokens, const parents = .{ try win.tokens(e, windows[0], out[0]), try win.rowParents(e, windows[0]) };
        const o = try e.conclude(s, plan, out[0].sampled, out[0].rows, tokens, parents, windows[0].positions);
        if (block) {
            try @import("block_gain.zig").observe(e, s, plan, rows, o.path.len, o.cut == null);
        } else if (e.cfg.priced_windows) @import("window_price.zig").observePlan(e, s, plan, rows, o.path.len, o.cut == null);
        if (o.path.len < rows or plan.parents != null or e.backend.keep_full_lone) try e.backend.keep(&windows, &.{o.path});
        const held_levels = s.held_levels;
        const timed_copy = e.cfg.family_mtp and s.drafts and @import("lone_copy.zig").records(e, s, plan.kind);
        const verified: ?f64 = if (timed_copy) e.clock.elapsedMs(.cost) else null;
        if (e.cfg.family_mtp and s.drafts) {
            if (early and o.cut == null) {
                var w = win.who(s);
                const d = try @import("entropy_depth.zig").governHead(e, s, &w, null);
                try e.askDrafts(&.{.{ .stream = s, .follow = o.follow, .rows = o.path, .start = plan.position, .position = s.cache_len + 1, .depth = d, .early = true }});
            } else {
                if (early) if (e.backend.vtable.unspeculate) |undo| try undo(e.backend.ptr, s);
                _ = try e.draftLate(s, plan.position, o.follow, o.path, null);
            }
            if (e.cfg.timed and (plan.kind == .head or (plan.kind == .none and e.cfg.plain_guard))) {
                const ms = e.clock.elapsedMs(.cost);
                const first = s.rounds == 1; // a stream's first round carries the prefill-to-decode switch
                try trail.event(e, &.{ f("ev", str("cost")), f("stream", str(s.id)), f("drafts", int(rows - 1)), f("init", .{ .bool = first }), f("ms", ev.bits(ms)) });
                var observed_who = lone_costs.marked(win.who(s), lone_costs.enabled(e, plan));
                observed_who.ctx_bucket = round_ctx;
                try e.rule.observeCost(@intCast(rows - 1), ms, first, observed_who);
                lone_costs.observe(s, plan.cost_probe_rows, rows, ms);
            }
        }
        if (e.cfg.copy_guard) try @import("lone_copy.zig").time(e, s, plan.kind, rows, verified);
        if (e.cfg.timed and s.graft_room != null and s.rounds > 1) {
            // the stream's round time beyond its window and head levels, for the lane planner
            if (e.cfg.lane_costs.get(@intCast(rows))) |w| {
                const over = e.clock.elapsedMs(.cost) - w - e.cfg.mtp_step_ms * @as(f64, @floatFromInt(held_levels));
                const kept = if (plan.lanes != null and plan.parents != null) &s.tree_over else &s.round_over;
                kept.* = if (kept.*) |x| x + 0.25 * (over - x) else over;
            }
            // the pick that shaped this round, priced from its own measured rounds next time
            if (priced) |p| s.measured[p.choice].add(e.clock.elapsedMs(.cost) - p.ms);
        }
        if (e.cfg.timed and plan.kind == .head) {
            const ms = e.clock.elapsedMs(.overhead);
            try trail.event(e, &.{ f("ev", str("overhead")), f("streams", int(1)), f("rows", int(rows)), f("ms", ev.bits(ms)) });
            try e.rule.observeOverheadAt(1, round_ctx, rows, ms, s.sampling != null, 0.0);
        }
        if (e.backend.round_observer != null) e.backend.observed(&.{o.path});
        if (comptime @import("profile").round_attribution.enabled) if (e.clock.vtable.policy != null) {
            e.clock.policy(.commit, @import("policy_clock.zig").roundKey(&.{s}));
            e.clock.policy(.done, 0);
        };
        return .{ .rows = @intCast(rows), .keep = @intCast(o.path.len), .got = o.got };
    }

    /// The shared round lives in its own file and takes the private draft call as an argument.
    fn roundStreams(e: *Engine, entries: []*Stream) !void {
        return @import("shared_round.zig").run(e, entries, Engine.askDrafts);
    }

    /// Commit the target-sampled path (after the thinking budget's cut), each token with its path row's logprob row.
    pub fn conclude(e: *Engine, s: *Stream, p: Plan, sampled: []const u32, rows_lp: []const LogRow, tokens: []const u32, parents: []const i32, positions: []const u64) !Outcome {
        const a = e.arena.allocator();
        const rows = tokens.len;
        var path: []u32 = undefined;
        var committed: std.ArrayList(u32) = .empty;
        if (p.kind == .forced) {
            path = try a.alloc(u32, rows);
            for (path, 0..) |*r, i| r.* = @intCast(i);
            try committed.appendSlice(a, p.forced);
            try committed.append(a, s.popForce() orelse sampled[rows - 1]);
        } else {
            path = try accept.acceptPath(a, tokens, parents, sampled);
            for (path[1..]) |r| try committed.append(a, accept.targetPick(sampled, parents, r));
            try committed.append(a, sampled[path[path.len - 1]]);
            if (s.proposer) |pr| pr.round(@intCast(rows), @intCast(path.len - 1));
            if (s.draft_budget) |b| b.observe(b.ctx, @intCast(rows - 1), @intCast(path.len - 1));
            if (rows > 1) {
                const kept = path.len - 1;
                e.drafted += rows - 1;
                e.accepted += kept;
                s.drafted += rows - 1;
                s.accepted += kept;
                const own_end = @import("window_cut.zig").ownRows(p, rows);
                var own_kept: usize = 0;
                for (path[1..]) |r| own_kept += @intFromBool(r < own_end);
                const own: usize = own_end - 1;
                if (p.kind == .copy) {
                    win.observeCopied(e, s, p.recalled, own_kept, own);
                    if (e.alone or e.cfg.shared_copy_ramp) {
                        const width = s.copy_width orelse e.cfg.first_copy;
                        s.copy_width = if (own_kept == own) @min(e.cfg.max_copy, 2 * width + 1) else e.cfg.first_copy;
                    }
                } else if (p.kind == .head) {
                    if (p.lanes) |l| if (s.odds != null) s.observeLanes(l, path);
                    const ds = try accept.depths(a, parents);
                    const chain = if (p.branch_from > 0) ds[0..p.branch_from] else ds[0..own_end];
                    var chain_kept: usize = 0;
                    for (path[1..]) |r| chain_kept += @intFromBool((p.branch_from == 0 or r < p.branch_from) and r < own_end);
                    try e.rule.observeDepth(win.who(s), std.mem.max(u32, chain), @intCast(chain_kept));
                    if (win.sampledProbes(e, s)) @import("kept_probes.zig").landed(&p, chain_kept);
                }
                var kept_branch: u64 = 0; // the context's graft rows kept, then Recall's
                var kept_recall: u64 = 0;
                var recall_rows: u64 = 0;
                if (p.hint_from > 0 and p.hint_from < rows) if (s.draft_hint) |h| {
                    var hint_kept: usize = 0;
                    for (path[1..]) |r| hint_kept += @intFromBool(r >= p.hint_from);
                    h.observe(rows - p.hint_from, hint_kept);
                };
                if (p.branch_from > 0 and p.branch_from < rows) {
                    s.branch_rows += rows - p.branch_from;
                    for (@as(usize, p.branch_from)..rows) |r| recall_rows += @intFromBool(p.recallRow(r));
                    for (path[1..]) |r| if (r >= p.branch_from) {
                        if (p.recallRow(r)) kept_recall += 1 else kept_branch += 1;
                    };
                    s.branch_accepted += kept_branch + kept_recall;
                    if (p.context_copy) if (s.proposer) |pr| pr.observe(@intCast(rows - p.branch_from), @intCast(kept_branch));
                    // a copy whose anchor row landed: its kept run, and whether it broke before its end
                    const anchor = parents[p.branch_from];
                    if (p.context_copy and (anchor <= 0 or std.mem.indexOfScalar(u32, path, @intCast(anchor)) != null))
                        win.observeCopy(e, s, p.copy_trusted, kept_branch, rows - p.branch_from);
                }
                if (p.tried) {
                    // grafting nothing is the context's miss; rows Recall grafted count for Recall alone
                    const grafted: u64 = if (p.branch_from > 0) rows - p.branch_from else 0;
                    if (grafted == 0 or grafted > recall_rows) {
                        const tried: f64 = @floatFromInt(@max(1, grafted - recall_rows));
                        s.graft_hit = 0.75 * s.graft_hit + 0.25 * @as(f64, @floatFromInt(kept_branch)) / tried;
                    }
                    if (recall_rows > 0) {
                        const share = @as(f64, @floatFromInt(kept_recall)) / @as(f64, @floatFromInt(recall_rows));
                        s.recall_hit = 0.75 * s.recall_hit + 0.25 * share;
                    }
                }
            }
            if (s.recall) |r| if (p.kind != .copy) r.noteHead(path.len); // its own rounds: the bar a copy must beat
        }
        if (e.trim) |t| if (p.kind != .forced) {
            const chain = parents.len == 0 or accept.isChain(parents);
            try t.commit(.{ .stream = s, .drafted = p.kind == .head, .rows = @intCast(rows), .parents = if (chain) null else parents, .path = path, .bonus = sampled[path[path.len - 1]], .ms = e.clock.elapsedMs(.cost), .alone = e.alone });
        };
        if (e.cfg.root_copies) s.root_copy_miss = p.kind == .copy and path.len < rows;
        const budget_cut = s.thinkCut(committed.items);
        const loop_cut = sm.loopCut(s, committed.items);
        const loop_wins = if (loop_cut) |c| budget_cut == null or c < budget_cut.? else false;
        var cut: ?usize = null;
        if (loop_wins) {
            cut = loop_cut;
            path = path[0 .. loop_cut.? + 1];
            committed.shrinkRetainingCapacity(loop_cut.? + 1);
        } else if (budget_cut) |c| {
            cut = c;
            path = path[0 .. c + 1];
            committed.shrinkRetainingCapacity(c);
            try committed.append(a, try s.startClose(e.gpa));
        }
        if (comptime @import("profile").round_attribution.enabled) if (e.backend.round_observer) |o| if (o.publish) |mark| mark(o.ptr, true);
        defer if (comptime @import("profile").round_attribution.enabled) if (e.backend.round_observer) |o| if (o.publish) |mark| mark(o.ptr, false);
        s.rounds += 1;
        var committed_rows: []LogRow = &.{};
        if (rows_lp.len > 0) {
            committed_rows = try a.alloc(LogRow, committed.items.len);
            for (committed_rows, committed.items, path[0..committed.items.len]) |*r, t, row| r.* = rows_lp[row].forToken(t);
        }
        const landed = try s.commit(e.gpa, committed.items, committed_rows);
        e.preempt.step_committed += landed;
        const got = committed.items[0..landed];
        if (cut == null and landed == rows) @import("bonus_sample.zig").learn(&p, sampled, e.rule.k.depth_rate);
        if (got.len < path.len) path = path[0..if (s.finished) got.len + 1 else got.len];
        const keep = path.len;
        if ((e.cfg.k.entropy_depth or s.entropy_gov != null) and p.kind != .forced and committed_rows.len >= keep and keep > 0) @import("entropy_depth.zig").observeRows(e, s, committed_rows[0..keep]);
        s.cache_len += keep;
        s.pending = committed.items[keep - 1];
        const chain = accept.isChain(parents);
        try trail.event(e, &.{
            f("ev", str("round")),                                    f("stream", str(s.id)),
            f("kind", str(@tagName(p.kind))),                         f("window", .{ .u32s = tokens }),
            f("parents", if (chain) .null else .{ .i32s = parents }), f("positions", .{ .u64s = positions }),
            f("sampled", .{ .u32s = sampled }),                       f("forced", .{ .u32s = p.forced }),
            f("path", .{ .u32s = path }),                             f("got", .{ .u32s = got }),
            f("cut", if (cut) |c| int(c) else .null),
        });
        if (comptime @import("profile").round_attribution.enabled) if (e.backend.round_observer) |o| if (o.committed) |record| record(o.ptr, s, @tagName(p.kind), tokens.len, path, got);
        @import("round_receipt.zig").emit(s.id, @tagName(p.kind), tokens, sampled, path, got);
        return .{ .got = got, .path = path, .cut = cut, .follow = committed.items[0..keep] };
    }

    /// Ask the head for the next round's drafts; returns the resolved depth (0: a copy ahead under copy_first).
    pub fn draftLate(e: *Engine, s: *Stream, start: u64, follow: []const u32, path: []const u32, budget: ?i64) !u32 {
        var w = win.who(s);
        var d = try @import("entropy_depth.zig").governHead(e, s, &w, budget);
        if (budget == null and !try @import("block_pay.zig").payAlone(e, s, w.draft_room, d, 1 + e.arriving.*)) d = 0;
        const request: be.DraftRequest = .{ .stream = s, .follow = follow, .rows = path, .start = start, .position = s.cache_len + 1, .depth = d };
        if (!e.late.put(e.backend.defer_lone_draft and e.alone, request)) try e.askDrafts(&.{request});
        return d;
    }

    pub const testing = if (@import("builtin").is_test) struct {
        pub const askDrafts = Engine.askDrafts;
    } else struct {};

    fn askDrafts(e: *Engine, original: []const be.DraftRequest) !void {
        const requests = try @import("root_copy.zig").prepare(e, original);
        for (requests) |r| try trail.event(e, &.{ f("ev", str("draft")), f("stream", str(r.stream.id)), f("depth", int(r.depth)), f("position", int(r.position)), f("follow", .{ .u32s = r.follow }), f("rows", if (r.rows) |x| .{ .u32s = x } else .null) });
        // a lone stream's lanes: the head tree or chain + grafts with the most expected tokens a round time
        var lone: ?shape.Shape = null;
        errdefer if (lone) |l| l.deinit(e.gpa);
        var asked = requests;
        var one: [1]be.DraftRequest = undefined;
        if (e.cfg.head_trees and e.cfg.head_lanes > 0 and e.alone and requests.len == 1 and requests[0].depth > 0) {
            const s = requests[0].stream;
            if (s.odds == null) s.odds = shape.Odds.init(shape.start_odds, shape.start_weight);
            const cap: usize = @intCast(@max(1, @min(@min(shape.max_depth, e.cfg.head_depth), s.draftRoom() - 1)));
            const costs = plan_lanes.Costs{ .window = &e.cfg.lane_costs, .head_ms = e.cfg.mtp_step_ms, .over_ms = s.round_over orelse 0, .tree_over_ms = s.tree_over, .measured = if (e.cfg.own_prices and e.cfg.timed) &s.measured else null };
            // every eighth round one size wider than the best, so the odds of deeper lanes stay measured
            const p = try plan_lanes.pick(e.gpa, s.odds.?, costs, e.cfg.head_lanes, cap, try win.graftProspect(e, s), s.rounds % 8 == 4);
            s.picks[p.choice] += 1;
            s.graft_room = p.grafts;
            if (plan_lanes.tablePrice(costs, p)) |ms| s.priced = .{ .choice = p.choice, .ms = ms };
            one[0] = requests[0];
            if (p.tree) |t| {
                // a chain-shaped tree drafts and verifies as the head's chain
                lone = t;
                if (t.isChain()) one[0].depth = @intCast(t.parents.len) else one[0].lanes = &lone.?;
                s.held_levels = t.levels();
            } else {
                one[0].depth = p.depth;
                one[0].ranks = true;
                s.held_levels = p.depth;
            }
            asked = &one;
        } else if (requests.len == 1) requests[0].stream.held_levels = requests[0].depth;
        try e.backend.draftIn(e.arena.allocator(), asked);
        for (asked) |r| {
            r.stream.dropHeld(e.gpa);
            r.stream.next = .{ .count = r.heldDepth(e.backend) };
            if (r.heldDepth(e.backend) == 0 and e.backend.proposals()) {
                if (lone) |l| l.deinit(e.gpa);
                lone = null;
            } else if (lone) |l| {
                if (r.lanes != null) r.stream.next = .{ .count = @intCast(l.parents.len), .parents = try e.gpa.dupe(i32, l.parents) };
                r.stream.lanes = l;
                lone = null;
            } else if (r.heldDepth(e.backend) > 0) if (e.backend.vtable.tree) |tree| {
                if (try tree(e.backend.ptr, r.stream, e.gpa)) |held| r.stream.next = held;
            };
        }
    }

    /// One token, the next forward queued first; a copied continuation ahead switches to verify windows.
    fn pipelinedRound(e: *Engine, s: *Stream) !Result {
        const before = s.mode;
        // an adopted stream holds neither a mode nor a queued step: it starts where a drain step leaves one
        const mode: sm.Mode = s.mode orelse if (s.inflight == null) .verify else .pipe;
        var result: Result = .{ .rows = 1, .keep = 1, .got = &.{} };
        if (mode == .verify or mode == .exit) {
            const verifying = mode == .verify and e.cfg.family_width >= 2;
            const proposal: win.Copy = if (verifying) try win.copyProposal(e, s) else .{};
            if (proposal.tokens.len > 0) {
                const copied = try e.arena.allocator().dupe(u32, proposal.tokens);
                result = try e.familyRound(s, .{ .tokens = copied, .recalled = proposal.recalled });
                if (result.keep == 1 or s.force.items.len > 0) s.mode = .exit;
            } else {
                // nothing to copy: back to steps queued ahead (this one lands next round)
                s.mode = .pipe;
                try e.queueNext(s, .{ .value = s.pending.? });
            }
            try trail.pipe(e, s, before, result.got);
            return result;
        }
        const token = try land(e, s, mode != .drain); // the GPU starts the next step first; a drain queues none
        if (mode == .drain) s.mode = .verify;
        s.rounds += 1;
        const landed = try s.commit(e.gpa, &.{token}, &.{});
        e.preempt.step_committed += landed;
        s.pending = token;
        if (s.recall) |r| r.noteHead(1); // a step lands one token: the bar a copy must beat
        if (e.cfg.root_copies) s.root_copy_miss = false;
        const piping = e.cfg.family_width >= 2 and (s.mode orelse .pipe) == .pipe and !s.finished and s.drafts;
        if (piping and (try win.copyProposal(e, s)).tokens.len > 0)
            s.mode = .drain; // a copy window is ahead: land the queued step
        result.got = try e.arena.allocator().dupe(u32, s.emitted()[s.emitted().len - landed ..]);
        try trail.pipe(e, s, before, result.got);
        return result;
    }

    /// Land the queued token without queuing another (a shared round is synchronous).
    pub fn landInflight(e: *Engine, s: *Stream) !void {
        const token = try land(e, s, false);
        s.rounds += 1;
        const landed = try s.commit(e.gpa, &.{token}, &.{});
        e.preempt.step_committed += landed;
        s.pending = token;
        s.mode = .verify;
        try trail.event(e, &.{ f("ev", str("land")), f("stream", str(s.id)), f("got", .{ .u32s = s.emitted()[s.emitted().len - landed ..] }) });
    }

    /// The first token's draw: among the grammar's allowed tokens when the stream has one that constrains it.
    pub fn drawFirst(e: *Engine, s: *Stream, position: u64) !u64 {
        const g = s.grammar orelse return e.backend.first(s, position);
        const mask = try g.next(e.arena.allocator()) orelse return e.backend.first(s, position);
        const masked = e.backend.vtable.first_masked orelse return error.StructuresUnsupported;
        return masked(e.backend.ptr, s, position, mask);
    }

    /// Feed a token and queue the draw of the next at the new cache length.
    pub fn queueNext(e: *Engine, s: *Stream, feed: Feed) !void {
        s.cache_len += 1;
        const h = try e.backend.queue(s, feed, s.cache_len);
        s.inflight = h;
        if (e.log) |log| {
            const i = try log.add(&.{ f("ev", str("queue")), f("stream", str(s.id)), f("position", int(s.cache_len)), f("token", .null) });
            try e.unread.append(e.gpa, .{ .event = i, .handle = h });
        }
    }

    /// The thinking budget's or a forced fix's token at the next position instead of the draw.
    pub fn forcedNext(e: *Engine, s: *Stream) !?u32 {
        if (s.popForce()) |t| return t;
        if (s.cutsNext()) return try s.startClose(e.gpa);
        return null;
    }

    pub fn readFeed(e: *Engine, feed: Feed) !u32 {
        return switch (feed) {
            .handle => |h| try e.backend.read(h),
            .value => |v| v,
        };
    }

    /// Every pipelined round in flight concluded, oldest first: before prompt work, cancels and releases.
    pub fn settle(e: *Engine) !void {
        return stage_rounds.drain(e, Engine.askDrafts);
    }

    /// `settle` where no error can return: a failure is kept, and the next step returns it.
    pub fn settleOrKeep(e: *Engine) void {
        e.settle() catch |err| {
            e.stage.failed = e.stage.failed orelse err;
        };
    }

    pub fn release(e: *Engine, s: *Stream) void {
        e.settleOrKeep();
        @import("window_price.zig").release(e, s);
        e.preempt.dropStream(e.backend, s);
        e.late.cancel(s);
        if (e.cfg.lone_cost_tile > 0) lone_costs.keep(e.gpa, lone_costs.slot(&e.lone_kept, s), s) catch {};
        if (e.cfg.copy_guard) @import("lone_copy.zig").keep(e, s);
        if (s.inflight) |h| _ = e.backend.read(h) catch 0; // the handle frees the backend's ring slot
        s.dropRoundState(e.gpa);
        e.backend.release(s);
    }
};
