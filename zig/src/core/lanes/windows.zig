//! A round's windows (Python `_plan_window`, `_copy_proposal`, `_allocate`): forced, copied or drafted rows.
const std = @import("std");
const accept = @import("accept.zig");
const cut = @import("window_cut.zig");
const lone_costs = @import("lone_costs.zig");
const lone_copy = @import("lone_copy.zig");
const alloc = @import("allocate.zig");
const be = @import("backend.zig");
const depth = @import("depth.zig");
const trim = @import("trim.zig");
const fill = @import("fill.zig");
const shape = @import("shape.zig");
const ev = @import("events.zig");
const trail = @import("trail.zig");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const Value = ev.Value;
const f = ev.f;

pub const Kind = enum { forced, copy, head, fill, grammar, none };

/// One stream's window as planned, then as allocated (Python's plan lists).
pub const Plan = struct {
    stream: *Stream,
    position: u64, // the stream's cache length when the round started
    kind: Kind,
    held: u32 = 0, // head drafts the backend holds
    tokens: []const u32 = &.{}, // drafts known on the host (forced, copied, tree)
    forced: []const u32 = &.{},
    parents: ?[]const i32 = null, // a tree's drafts' parents
    branch_from: u32 = 0, // the first row of suffix-match branches (0: none; lanes/fill.zig)
    cost_probe_rows: ?u32 = null, // an unseen width selected for calibration, confirmed by a matching completed round
    probe_rows: ?u32 = null, // a depth probe's rows this round: a lone window keeps them
    context_copy: bool = false, // branch_from names a copied continuation appended to the head
    copy_trusted: bool = true, // the copy is priced from cfg.copy_rate's prior (trustedCopy), else from short_rate's
    deferred_copy: []const u32 = &.{}, // a full priced head may free room for this continuation
    tried: bool = false, // the planner read the head's chain back to graft branches
    lanes: ?*const shape.Shape = null, // the held drafts' tree shape (each lane's depth and rank)
    masks: []const u32 = &.{}, // structured output: the rows' allowed-token bits (constrain)
    grammar_from: u32 = 0, // the first row the grammar drafted itself (0: none)
    recalled: bool = false, // the copy came from Recall's record
    graft_recalled: []const bool = &.{}, // each row from branch_from: a Recall candidate grafted it

    pub fn count(p: Plan) usize {
        return p.held + p.tokens.len;
    }

    /// Whether window row `r` (a graft) is Recall's.
    pub fn recallRow(p: Plan, r: usize) bool {
        if (p.branch_from == 0 or r < p.branch_from) return false;
        const i = r - p.branch_from;
        return i < p.graft_recalled.len and p.graft_recalled[i];
    }
};

/// A copied continuation and its source: the stream's own context, or Recall's record.
pub const Copy = struct { tokens: []const u32 = &.{}, recalled: bool = false };

/// Forced tokens first, then a copied continuation, then the head's drafts (Python `_plan_window`).
pub fn plan(e: *Engine, s: *Stream, copied: ?Copy) !Plan {
    const a = e.arena.allocator();
    var p: Plan = .{ .stream = s, .position = s.cache_len, .kind = .none };
    if (e.backend.proposals() and s.proposal_depth == 0) s.dropHeld(e.gpa);
    const queued = s.next;
    s.next = null;
    defer if (queued) |q| {
        if (q.tokens) |t| e.gpa.free(t);
        if (q.parents) |parents| e.gpa.free(parents);
    };
    if (s.force.items.len > 0) {
        const width: usize = if (s.drafts) @min(e.cfg.base_width, e.cfg.batch_rows) else 1;
        const take = @min(width - 1, s.force.items.len);
        const forced = try a.dupe(u32, s.force.items[0..take]);
        s.force.replaceRangeAssumeCapacity(0, take, &.{});
        p.kind = .forced;
        p.forced = forced;
        p.tokens = forced;
    } else {
        var copy: Copy = .{};
        if (copied) |c| copy = c else if (s.drafts) copy = try copyProposal(e, s);
        const extend = !e.cfg.root_copies and e.alone and e.cfg.context_copies and !copy.recalled and queued != null and queued.?.count > 0;
        if (!extend and lone_copy.enabled(e, s)) {
            const keep = try lone_copy.rows(e, s, copy, true);
            copy.tokens = copy.tokens[0..keep];
        }
        if (copy.tokens.len > 0 and !extend) {
            p.kind = .copy;
            p.recalled = copy.recalled;
            p.tokens = try a.dupe(u32, copy.tokens);
        } else if (s.drafts and queued != null) {
            const q = queued.?;
            if (q.tokens) |t| {
                p.tokens = try a.dupe(u32, t);
                if (q.parents) |parents| {
                    if (!accept.isChain(parents)) p.parents = try a.dupe(i32, parents);
                }
            } else {
                p.held = q.count;
                if (s.lanes) |*l| {
                    // a held tree is a lone stream's (shared rounds verify chains); a chain's lanes are observed too
                    if (q.parents) |parents| {
                        if (e.alone) p.parents = try a.dupe(i32, parents) else p.held = 0;
                    }
                    if (p.held > 0) p.lanes = l;
                }
            }
            if (p.count() > 0) p.kind = .head;
            if (extend and copy.tokens.len > 0) {
                try @import("context_copy.zig").extend(e, &p, copy.tokens);
                if (!p.context_copy and e.cfg.node_probabilities) p.deferred_copy = try a.dupe(u32, copy.tokens);
            }
            if (p.context_copy) p.copy_trusted = trustedCopy(s);
        }
    }
    if (!p.context_copy and e.cfg.fill_lanes > 0 and s.drafts and p.kind != .forced and (p.parents == null or p.lanes != null)) try fillLanes(e, s, &p);
    // a depth probe asked one draft past the priced width: this round verifies it, so its estimate can move
    if (s.depth) |*st| if (st.probe) |rows| {
        p.probe_rows = @intCast(@min(rows, @as(i64, @intCast(p.count()))));
        st.probe = null;
    };
    try trail.event(e, &.{ f("ev", trail.str("plan")), f("stream", trail.str(s.id)), f("kind", trail.str(@tagName(p.kind))), f("n", trail.int(p.count())), f("tree", .{ .bool = p.parents != null }) });
    return p;
}

/// Suffix-match branches grafted onto the planned drafts, up to cfg.fill_lanes rows.
fn fillLanes(e: *Engine, s: *Stream, p: *Plan) !void {
    const a = e.arena.allocator();
    const first = p.count();
    const room = @min(@as(usize, e.cfg.fill_lanes) -| (1 + first), s.graft_room orelse std.math.maxInt(u32));
    if (room == 0) return;
    const found = try candidates(e, s, room, s.rounds % 8 == 0);
    if (found.len == 0) return;
    // the trunk's lanes: the drafts in order for a chain, a tree's rank-0 path from the pending row
    var trunk_lanes: [shape.max_depth * shape.ranks * 4]usize = undefined;
    const levels = if (p.lanes) |l| shape.chainLanes(l.*, &trunk_lanes) else first;
    if (p.lanes == null) {
        for (trunk_lanes[0..first], 0..) |*x, k| x.* = k;
    }
    const trunk = try headTrunk(e, s, p.*, levels) orelse return;
    p.tried = p.held > 0;
    const b = try fill.graft(a, trunk, found, room);
    if (b.tokens.len == 0) return;
    const parents = try a.alloc(i32, first + b.tokens.len);
    if (p.parents) |held| {
        @memcpy(parents[0..first], held);
    } else {
        for (parents[0..first], 0..) |*q, k| q.* = @as(i32, @intCast(k)) - 1;
    }
    // a graft's parent: the pending row, a trunk level (that level's lane), or one of its own rows (after the drafts)
    for (parents[first..], b.parents) |*q, g| q.* = if (g < 0) -1 else if (g < levels) @intCast(trunk_lanes[@intCast(g)]) else @intCast(first + @as(usize, @intCast(g)) - levels);
    p.tokens = if (p.held > 0) b.tokens else try std.mem.concat(a, u32, &.{ p.tokens, b.tokens });
    p.parents = parents;
    p.branch_from = @intCast(1 + first);
    p.graft_recalled = b.recalled;
    if (p.kind == .none) p.kind = .fill;
}

/// The rows the context's matches and Recall's would graft this round, and the share it keeps (null: none).
pub fn graftProspect(e: *Engine, s: *Stream) !?@import("plan_lanes.zig").Grafts {
    if (e.cfg.fill_lanes == 0) return null;
    const probe_round = s.rounds % 8 == 0;
    const a = e.arena.allocator();
    const room = e.cfg.fill_lanes -| 1;
    const found = try candidates(e, s, room, probe_round);
    if (found.len == 0) return null;
    const b = try fill.graft(a, .{}, found, room);
    // each source's recent share of grafted rows kept; every eighth round at least the floor, so grafts get retried
    const own_hit = if (probe_round) @max(s.graft_hit, e.cfg.fill_floor) else s.graft_hit;
    const recall_hit = if (probe_round) @max(s.recall_hit, e.cfg.fill_floor) else s.recall_hit;
    var recalled: f64 = 0;
    for (b.recalled) |x| recalled += @floatFromInt(@intFromBool(x));
    const rows: f64 = @floatFromInt(b.tokens.len);
    const hit = if (recalled == 0) own_hit else (own_hit * (rows - recalled) + recall_hit * recalled) / rows;
    return .{ .rows = @intCast(b.tokens.len), .hit = hit };
}

/// Graft candidates: the context's while its rows land, then Recall's while its do (both on a probe round); own first.
pub fn candidates(e: *Engine, s: *Stream, room: usize, probe_round: bool) ![]const fill.Proposal {
    const a = e.arena.allocator();
    const live = s.graft_hit >= e.cfg.fill_floor or probe_round;
    const own: []const fill.Proposal = if (!live) &.{} else try fill.suffixCandidates(
        a,
        s.context.items,
        longest_graft,
        e.cfg.fill_match,
        room,
        8,
    );
    const r = s.recall orelse return own;
    if (s.recall_hit < e.cfg.fill_floor and !probe_round) return own;
    return fill.merge(a, own, try r.candidates(a, s.context.items, room, @max(2, 8 -| own.len), longest_graft));
}

/// The longest suffix a graft candidate's weight counts, for the context's matches and Recall's alike.
const longest_graft = 16;

/// The drafts' trunk of `levels` lanes: host tokens or held head ranks; null means unread.
fn headTrunk(e: *Engine, s: *Stream, p: Plan, levels: usize) !?fill.Trunk {
    if (p.held == 0) return .{ .tokens = p.tokens };
    const a = e.arena.allocator();
    const read = e.backend.vtable.alternatives orelse return null;
    const alts = try a.alloc(be.Alternative, levels);
    if (try read(e.backend.ptr, s, alts) < levels) return null;
    const chain = try a.alloc(u32, levels);
    const others = try a.alloc([3]u32, levels);
    for (alts, chain, others) |x, *t, *o| {
        t.* = x.tokens[0];
        o.* = x.tokens[1..4].*;
    }
    return .{ .tokens = chain, .others = others };
}

/// A copy from the context backed by `enter_match` ids (Python `_copy_proposal`), else Recall's when it should pay.
pub fn copyProposal(e: *Engine, s: *Stream) !Copy {
    if (e.cfg.max_copy == 0 or s.force.items.len > 0 or (e.cfg.root_copies and s.root_copy_miss)) return .{};
    const width: u32 = if (e.alone) (s.copy_width orelse e.cfg.first_copy) else e.cfg.first_copy;
    const most = @min(@as(i64, width), s.draftRoom() - 1);
    if (s.proposer) |p| if (!e.alone or e.cfg.lone_copies) {
        // a priced proposer's drafts are as it gives them, its none too: no width, length or match gate, no Recall
        if (p.vtable.priced) return .{ .tokens = p.propose(s.context.items, @min(@as(i64, e.cfg.max_copy), s.draftRoom() - 1)) catch &.{} };
        const copied = p.proposeAfter(s.context.items, &.{}, most) catch &.{};
        const least: usize = if (e.alone and e.cfg.context_copies) 1 else 2;
        if (copied.len >= least and p.lastMatch() >= e.cfg.enter_match) return .{ .tokens = copied };
    };
    const r = s.recall orelse return .{};
    if (most < 2) return .{};
    const got = r.propose(s.context.items, @intCast(most), s.rounds);
    return if (got.len >= 2) .{ .tokens = got, .recalled = true } else .{};
}

pub fn copyAhead(ptr: *anyopaque, w: *const depth.Who) bool {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    const s: *Stream = @ptrCast(@alignCast(w.stream.?));
    if (e.cfg.root_copies) return false;
    const copied = copyProposal(e, s) catch return false;
    // a copy its price leaves off takes no round: the head drafts its own depth
    if (lone_copy.enabled(e, s)) return (lone_copy.rows(e, s, copied, false) catch copied.tokens.len) > 0;
    return copied.tokens.len > 0;
}

pub fn probe(e: *Engine) depth.Probe {
    return .{ .ptr = e, .copy = copyAhead };
}

pub fn who(s: *Stream) depth.Who {
    return .{ .state = &s.depth, .draft_room = s.draftRoom(), .finished = s.finished, .forced = s.force.items.len > 0, .granted = s.granted, .grant_short = s.grant_short, .gain = s.grant_gain, .stream = s, .sampled = s.sampling != null };
}

/// cfg.plain_streams: a shared round this wide drafts none, its copies included (each window its pending row).
fn plainCopies(e: *const Engine, plans: []Plan) void {
    if (e.cfg.plain_streams == 0 or plans.len < e.cfg.plain_streams) return;
    for (plans) |*p| if (p.kind == .copy) {
        p.* = .{ .stream = p.stream, .position = p.position, .kind = .none };
    };
}

/// Whether any of a round's streams draws keyed samples (its rows carry their host work).
pub fn anySampled(plans: []const Plan) bool {
    for (plans) |p| if (p.stream.sampling != null) return true;
    return false;
}

/// V15-C5 dynamic drain-tail depth escalation policy (`TF_THOR_V15_ADAPTIVE_DEPTH`).
/// Default disabled (`0`/unset) preserves exact V14 W15D `uniform_shared_min_b` + `sharedCapFor` behavior.
/// When enabled (`1` or `d8,d16,d32[,d64]`), escalates uniform per-stream depth as active streams drain
/// (`B > 32 -> c64_d`, `16 < B <= 32 -> d32`, `8 < B <= 16 -> d16`, `2 <= B <= 8 -> d8`, `B == 1` solo)
/// while keeping every active lane at 1 deterministic uniform shape per `B` (zero CUDA Graph thrash).
pub const AdaptiveDepthPolicy = struct {
    enabled: bool = false,
    /// Uniform depth for `2 <= B <= 8` (default 6).
    d8: u32 = 6,
    /// Uniform depth for `8 < B <= 16` (default 4).
    d16: u32 = 4,
    /// Optional override for `16 < B <= 32` (`0` = auto `clamp(c64_d + 1, 3, 4)` -> `3` for `c64_d=2`, `4` for `c64_d=3`).
    d32: u32 = 0,
    /// Optional override for `B > 32` (`0` = inherit `cfg.sharedCapFor(64)` / `TF_THOR_V14_DSPARK_C64_DEPTH`).
    d64: u32 = 0,
    /// Minimum batch width kept in uniform-B graph mode when adaptive depth is active (`B=1` remains dynamic solo).
    min_uniform_b: u32 = 2,

    pub fn parse(raw: ?[]const u8) AdaptiveDepthPolicy {
        const s = raw orelse return .{};
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (t.len == 0 or std.mem.eql(u8, t, "0") or std.mem.eql(u8, t, "false") or std.mem.eql(u8, t, "off")) {
            return .{};
        }
        if (std.mem.eql(u8, t, "1") or std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "on")) {
            return .{ .enabled = true };
        }
        var it = std.mem.splitScalar(u8, t, ',');
        var vals: [4]u32 = .{ 0, 0, 0, 0 };
        var n: usize = 0;
        while (it.next()) |part| {
            if (n >= 4) return .{};
            const p = std.mem.trim(u8, part, " \t");
            const v = std.fmt.parseInt(u32, p, 10) catch return .{};
            if (v == 0 or v > 15) return .{};
            vals[n] = v;
            n += 1;
        }
        if (n == 3) {
            return .{ .enabled = true, .d8 = vals[0], .d16 = vals[1], .d32 = vals[2], .d64 = 0 };
        }
        if (n == 4) {
            return .{ .enabled = true, .d8 = vals[0], .d16 = vals[1], .d32 = vals[2], .d64 = vals[3] };
        }
        return .{};
    }

    pub fn fromEnv() AdaptiveDepthPolicy {
        const raw = std.c.getenv("TF_THOR_V15_ADAPTIVE_DEPTH") orelse return .{};
        return parse(std.mem.span(raw));
    }

    pub fn effectiveUniformMinB(self: AdaptiveDepthPolicy, cfg_uniform_min_b: u32) u32 {
        if (cfg_uniform_min_b == 0) return 0;
        if (!self.enabled) return cfg_uniform_min_b;
        return @max(@as(u32, 2), @min(cfg_uniform_min_b, self.min_uniform_b));
    }

    pub fn isUniform(self: AdaptiveDepthPolicy, cfg_uniform_min_b: u32, live: usize) bool {
        const min_b = self.effectiveUniformMinB(cfg_uniform_min_b);
        return min_b > 0 and live >= min_b;
    }

    pub fn depthCapFor(self: AdaptiveDepthPolicy, cfg: *const @import("config.zig").Config, live: usize) u32 {
        return self.depthCapForWith(cfg, live, depth.c32DepthOverride(live));
    }

    pub fn depthCapForWith(self: AdaptiveDepthPolicy, cfg: *const @import("config.zig").Config, live: usize, c32_override: ?u32) u32 {
        if (live >= depth.v162_c32_min_live and live <= depth.v162_c32_max_live) {
            if (c32_override) |ov| if (ov > 0) return @min(ov, cfg.most_drafts);
        }
        if (!self.enabled or live <= 1) {
            const ladder_cap = cfg.sharedCapForWith(live, null);
            return if (ladder_cap > 0) @min(ladder_cap, cfg.most_drafts) else cfg.most_drafts;
        }
        const base_c64_raw = cfg.sharedCapForWith(64, null);
        const c64_d: u32 = if (self.d64 > 0)
            self.d64
        else if (base_c64_raw > 0)
            base_c64_raw
        else
            2;
        const target_d: u32 = if (live > 32)
            c64_d
        else if (live > 16)
            (if (self.d32 > 0) self.d32 else @max(@as(u32, 3), @min(@as(u32, 4), c64_d + 1)))
        else if (live > 8)
            self.d16
        else
            self.d8;
        return @min(target_d, cfg.most_drafts);
    }
};

/// Trim draft prefixes by landing probability to the shared width with the most expected tokens a ms.
pub fn allocate(e: *Engine, plans: []Plan) !void {
    return allocateWithPolicy(e, plans, AdaptiveDepthPolicy.fromEnv());
}

pub fn allocateWithPolicy(e: *Engine, plans: []Plan, policy: AdaptiveDepthPolicy) !void {
    plainCopies(e, plans);
    if (e.trim) |t| return trimmed(e, plans, t);
    const a = e.arena.allocator();
    const explicit = e.cfg.draft_confidence != null;
    if (policy.isUniform(e.cfg.uniform_shared_min_b, plans.len) and !explicit) {
        return allocateUniformWithPolicy(e, plans, policy);
    }
    const fixed = try a.alloc(u32, plans.len);
    const probs = try a.alloc([]const f64, plans.len);
    const cuts = try a.alloc(?usize, plans.len); // the cut each plan's chances hook marked, committed with its cache
    for (plans, fixed, probs, cuts) |p, *fx, *pr, *mark| {
        const prior = p.stream.draft_chances_cut;
        p.stream.draft_chances_cut = null;
        errdefer p.stream.draft_chances_cut = prior;
        const n = p.count();
        if (p.kind == .forced or n == 0) {
            fx.* = 1 + @as(u32, @intCast(if (p.kind == .forced) n else 0));
            pr.* = &.{};
        } else if (p.kind == .copy) {
            fx.* = 1;
            const rate = if (e.cfg.own_copy_rates) copiedRate(e, p.stream, p.recalled) else e.cfg.copy_rate;
            pr.* = try alloc.chainProbabilities(a, &.{rate}, n);
        } else {
            fx.* = 1;
            const chances = try planChances(e, p, n);
            const controls = @import("mtp_policy.zig").Controls{ .cap = e.cfg.most_drafts, .floor = e.cfg.draft_confidence };
            pr.* = if (p.kind == .head and e.cfg.draft_confidence != null) chances[0..controls.prefix(chances)] else chances;
        }
        mark.* = p.stream.draft_chances_cut;
        p.stream.draft_chances_cut = prior;
    }
    if (e.cfg.allocate_shared_drafts) for (plans, probs, cuts) |p, chances, mark| {
        if (p.kind == .copy or p.context_copy) {
            p.stream.draft_chances.clearRetainingCapacity();
            p.stream.draft_chances_cut = null;
            continue;
        }
        if (p.kind != .head or chances.len == 0) continue;
        p.stream.draft_chances.clearRetainingCapacity();
        try p.stream.draft_chances.appendSlice(e.gpa, chances);
        p.stream.draft_chances_cut = if (mark) |first| @min(first, chances.len) else null;
    };
    const untimed: @import("table.zig").Table = .{};
    const live = plans.len == 1 and lone_costs.enabled(e, plans[0]);
    if (live and !plans[0].stream.prices_seeded) {
        const s = plans[0].stream;
        s.prices_seeded = true;
        _ = try e.rule.rates(who(s));
        try lone_costs.seed(e.gpa, lone_costs.slot(&e.lone_kept, s).*, s);
    }
    const own = if (live) try lone_costs.prices(e, plans[0]) else untimed;
    const costs = if (explicit) &untimed else if (live) &own else &e.cfg.shared_costs;
    const overhead = if (explicit or live) 0 else e.rule.overheadMs(plans.len, anySampled(plans));
    const paired = if (explicit or live) null else e.rule.verifyPrice(plans.len, anySampled(plans));
    const counts = if (paired) |p|
        try alloc.allocateDrafts(a, fixed, probs, costs, p.fixed, e.rule.row_cost.capRows(plans.len, anySampled(plans), @max(plans.len, e.cfg.batch_rows)), .{ .plain_ms = p.plain, .row_ms = p.row, .least_rows = e.rule.row_cost.leastRows(plans.len, anySampled(plans)) })
    else
        try alloc.allocateDrafts(a, fixed, probs, costs, overhead, if (explicit or live) @max(plans.len, e.cfg.batch_rows) else e.rule.row_cost.capRows(plans.len, anySampled(plans), @max(plans.len, e.cfg.batch_rows)), .{ .row_ms = if (explicit or live) 0 else e.rule.row_cost.extraMs(plans.len, anySampled(plans)), .least_rows = if (explicit or live) 0 else e.rule.row_cost.leastRows(plans.len, anySampled(plans)) });
    const trial = if (live) lone_costs.probe(e, plans[0]) else null;
    if (trial) |count| {
        counts[0] = count;
        plans[0].cost_probe_rows = count + 1;
        plans[0].stream.cost_probe_trial = lone_costs.trial(plans[0].stream, probs[0], count + 1);
    }
    if (live) {
        // a depth probe asks one draft past the priced width: keep it, or the acceptance it explores never moves
        keepProbe(&plans[0], counts);
        var expected: f64 = 1;
        for (probs[0][0..counts[0]]) |chance| expected += chance;
        const ms = own.get(1 + @as(i64, counts[0]));
        try trail.event(e, &.{ f("ev", trail.str("lone-price")), f("stream", trail.str(plans[0].stream.id)), f("rows", trail.int(counts[0] + 1)), f("expected", ev.bits(expected)), f("ms", if (ms) |value| ev.bits(value) else .null), f("probe", .{ .bool = trial != null }) });
    }
    for (plans, counts, probs) |*p, c, pr| {
        if (p.kind == .head) {
            p.stream.granted = c;
            if (e.cfg.granted_depth) {
                p.stream.grant_short = c < p.count();
                var gain: f64 = 0;
                for (pr[0..@min(c, pr.len)]) |chance| gain += chance;
                p.stream.grant_gain = gain;
            }
        }
        if (p.kind == .forced or p.count() == 0 or c == p.count()) continue;
        try cut.prefix(a, p, c);
    }
    if (plans.len == 1 and plans[0].deferred_copy.len > 0) {
        const p = &plans[0];
        const copy = p.deferred_copy;
        p.deferred_copy = &.{};
        const before = p.count();
        if (before > 0) try @import("context_copy.zig").extend(e, p, copy);
        if (p.context_copy) {
            p.copy_trusted = trustedCopy(p.stream);
            return allocateWithPolicy(e, plans, policy);
        }
    }
    const rows = try a.alloc(Value, plans.len);
    for (rows, plans) |*r, p| {
        const pair = try a.alloc(Value, 2);
        pair[0] = trail.str(@tagName(p.kind));
        pair[1] = trail.int(p.count());
        r.* = .{ .list = pair };
    }
    try trail.event(e, &.{ f("ev", trail.str("alloc")), f("plans", .{ .list = rows }) });
}

/// Uniform per-stream verify depth for wide batched drafters (V14-W15B + V15-C5 adaptive drain-tail):
/// keeps every active lane at 1 deterministic uniform depth per `B` (honoring forced rows, batch_rows,
/// and per-stream held/copy lengths) so SharedKey graph cache sees 1 steady verify shape per `B` without thrash.
fn allocateUniformWithPolicy(e: *Engine, plans: []Plan, policy: AdaptiveDepthPolicy) !void {
    const a = e.arena.allocator();
    const cap_d: u32 = policy.depthCapFor(e.cfg, plans.len);
    var fixed_rows: u64 = 0;
    var n_drafted: u64 = 0;
    for (plans) |p| {
        const n = p.count();
        if (p.kind == .forced) {
            fixed_rows += 1 + @as(u64, n);
        } else {
            fixed_rows += 1;
            if (n > 0) n_drafted += 1;
        }
    }
    const max_rows: u64 = @max(@as(u64, plans.len), @as(u64, e.cfg.batch_rows));
    const budget_cap: u32 = if (n_drafted > 0)
        @intCast(@min(@as(u64, cap_d), (max_rows -| fixed_rows) / n_drafted))
    else
        0;
    for (plans) |*p| {
        if (e.cfg.allocate_shared_drafts) {
            // Clear cached per-stream chances so a later transition below uniform_shared_min_b
            // prices cleanly from empirical rates rather than stale uniform placeholders.
            p.stream.draft_chances.clearRetainingCapacity();
            p.stream.draft_chances_cut = null;
        }
        if (p.kind == .forced or p.count() == 0) continue;
        const c: u32 = @min(@as(u32, @intCast(p.count())), budget_cap);
        if (p.kind == .head) {
            p.stream.granted = c;
            if (e.cfg.granted_depth) {
                p.stream.grant_short = c < p.count();
                p.stream.grant_gain = @as(f64, @floatFromInt(c));
            }
        }
        if (c != p.count()) try cut.prefix(a, p, c);
    }
    const rows = try a.alloc(Value, plans.len);
    for (rows, plans) |*r, p| {
        const pair = try a.alloc(Value, 2);
        pair[0] = trail.str(@tagName(p.kind));
        pair[1] = trail.int(p.count());
        r.* = .{ .list = pair };
    }
    try trail.event(e, &.{ f("ev", trail.str("alloc")), f("plans", .{ .list = rows }) });
}

/// A depth probe asks one draft past the priced width: this round verifies it, so its estimate can move.
pub fn keepProbe(p: *const Plan, counts: []u32) void {
    if (p.probe_rows) |rows| {
        if (rows > counts[0]) counts[0] = rows;
    }
}

/// A family's row policy decides each head window's drafts (lanes/trim.zig); other windows run whole.
fn trimmed(e: *Engine, plans: []Plan, t: trim.Trim) !void {
    const a = e.arena.allocator();
    const asks = try a.alloc(trim.Window, plans.len);
    for (asks, plans) |*w, p| w.* = .{ .stream = p.stream, .drafted = p.kind == .head, .rows = @intCast(1 + p.count()), .parents = p.parents };
    const out = try a.alloc(trim.Choice, plans.len);
    for (out, plans) |*o, p| o.* = .{ .count = @intCast(p.count()) };
    try t.choose(asks, e.alone and plans.len == 1, a, out);
    for (plans, out) |*p, c| {
        if (p.kind != .head) continue;
        if (c.nodes) |nodes| {
            if (p.parents == null or p.held > 0) return error.TrimNodesNeedTree;
            const sub = try trim.select(a, p.tokens, p.parents.?, nodes);
            try cut.selected(a, p, nodes);
            p.tokens = sub.tokens;
            p.parents = if (accept.isChain(try accept.rowParents(a, 1 + sub.tokens.len, sub.parents))) null else sub.parents;
        } else try cut.prefix(a, p, c.count);
        if (p.count() == 0) p.kind = .none;
    }
}

/// The weight a stream's copy history keeps a round, so its copies' landing rate follows its content.
const copy_decay = 0.9;

/// A context match this long earns cfg.copy_rate's prior (Qwen3.8-27B, 134 prompts: 85% of such copies' rows landed).
pub const long_match = 20;
/// A copy out of the prompt this early in the reply earns it too (89% on code: restating the asked-for function).
pub const early_reply = 64;
/// Any other copy's prior: about the share of their rows that landed (0 to 13%).
const short_rate = 0.08;

/// A copy after a long match, or out of the prompt within the reply's first early_reply tokens.
fn trustedCopy(s: *const Stream) bool {
    const pr = s.proposer orelse return true;
    if (pr.lastMatch() >= long_match) return true;
    const at = pr.lastEnd() orelse return false;
    return at <= s.prompt_len and s.context.items.len -| s.prompt_len < early_reply;
}

/// A stream's copy history from its prior: sixteen rows' worth, cfg.copy_rate's share (trusted) or short_rate's landed.
fn copyPrime(e: *const Engine, s: *Stream, trusted: bool) void {
    const i = @intFromBool(trusted);
    if (s.copy_landed[i] >= 0) return;
    const rate = if (trusted) e.cfg.copy_rate else short_rate;
    s.copy_landed[i] = 16 * rate;
    s.copy_broke[i] = 16 * (1 - rate);
}

/// A copied row's landing rate for this stream's trusted copies or the others': landed rows over those plus breaks.
pub fn copyRate(e: *const Engine, s: *Stream, trusted: bool) f64 {
    copyPrime(e, s, trusted);
    const i = @intFromBool(trusted);
    return s.copy_landed[i] / (s.copy_landed[i] + s.copy_broke[i]);
}

/// A verified copy of `offered` rows (anchor landed), `kept` landing; a trusted one teaches both histories.
pub fn observeCopy(e: *const Engine, s: *Stream, trusted: bool, kept: u64, offered: u64) void {
    for ([_]bool{ false, true }) |which| {
        if (which and !trusted) continue;
        copyPrime(e, s, which);
        const i = @intFromBool(which);
        s.copy_landed[i] = copy_decay * s.copy_landed[i] + @as(f64, @floatFromInt(kept));
        s.copy_broke[i] = copy_decay * s.copy_broke[i] + @as(f64, @floatFromInt(@intFromBool(kept < offered)));
    }
}

/// A copy window's history weighs this many rows of cfg.copy_rate's prior before the stream's own copies teach it.
const copied_prior = 4;

/// A copy window's row landing rate for this stream and source: landed rows over those plus breaks, decayed a copy.
pub fn copiedRate(e: *const Engine, s: *Stream, recalled: bool) f64 {
    const i = @intFromBool(recalled);
    if (s.copied_landed[i] < 0) {
        s.copied_landed[i] = copied_prior * e.cfg.copy_rate;
        s.copied_broke[i] = copied_prior * (1 - e.cfg.copy_rate);
    }
    return s.copied_landed[i] / (s.copied_landed[i] + s.copied_broke[i]);
}

/// A verified copy window of `offered` rows, `kept` landing: its source's counters, then its own rate's history.
pub fn observeCopied(e: *const Engine, s: *Stream, recalled: bool, kept: usize, offered: usize) void {
    if (recalled) {
        if (s.recall) |r| r.observe(@intCast(offered), @intCast(kept), s.rounds);
    } else if (s.proposer) |pr| pr.observe(@intCast(offered), @intCast(kept));
    // a lone priced stream keeps the history its copies' chances come from (lanes/lone_copy.zig)
    if (!e.cfg.own_copy_rates and !lone_copy.enabled(e, s)) return;
    _ = copiedRate(e, s, recalled);
    const i = @intFromBool(recalled);
    s.copied_landed[i] = copy_decay * s.copied_landed[i] + @as(f64, @floatFromInt(kept));
    s.copied_broke[i] = copy_decay * s.copied_broke[i] + @as(f64, @floatFromInt(@intFromBool(kept < offered)));
}

/// A context copy's appended rows: each its parent's chance times the stream's copy rate; the drafts keep their own.
fn planChances(e: *Engine, p: Plan, n: usize) ![]const f64 {
    if (!p.context_copy or p.branch_from == 0 or p.parents == null or n < p.branch_from) return nodeChances(e, p.stream, n);
    const drafts = p.branch_from - 1;
    const out = try e.arena.allocator().alloc(f64, n);
    if (drafts > 0) @memcpy(out[0..drafts], try nodeChances(e, p.stream, drafts));
    const rate = copyRate(e, p.stream, p.copy_trusted);
    for (out[drafts..], p.parents.?[drafts..n]) |*o, parent| o.* = rate * (if (parent >= 0) out[@intCast(parent)] else 1);
    return out;
}

test "copy rows: each priced at its parent's chance times the stream's copy rate, which follows its copies" {
    const a = std.testing.allocator;
    var cfg = try @import("config.zig").Config.init(a, .{ .exact_width = 64, .drafts = 15, .batch_rows = 128 }, 64, 15);
    defer cfg.deinit(a);
    var target: @import("fake.zig").Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var s = try Stream.init(a, .{ .id = "copy", .prompt = &.{ 1, 2 }, .max_new = 64 });
    defer s.deinit(a);
    // two drafts, then a copy of two rows from the second draft (row parents -1, 0, 1, 2)
    const parents = [_]i32{ -1, 0, 1, 2 };
    const ids = [_]u32{ 5, 6, 7, 8 };
    const p: Plan = .{ .stream = &s, .position = 2, .kind = .head, .tokens = &ids, .parents = &parents, .branch_from = 3, .context_copy = true };
    const drafts = try nodeChances(&e, &s, 2);
    const out = try planChances(&e, p, 4);
    const rate = copyRate(&e, &s, true);
    try std.testing.expectApproxEqAbs(cfg.copy_rate, rate, 1e-12);
    try std.testing.expectApproxEqAbs(drafts[1], out[1], 1e-12);
    try std.testing.expectApproxEqAbs(rate * drafts[1], out[2], 1e-12);
    try std.testing.expectApproxEqAbs(rate * rate * drafts[1], out[3], 1e-12);
    // copies that land whole raise the rate toward 1; copies that break lower it below the prior
    for (0..30) |_| observeCopy(&e, &s, true, 12, 12);
    try std.testing.expect(copyRate(&e, &s, true) > 0.99);
    for (0..80) |_| observeCopy(&e, &s, true, 1, 12); // one row landed, then a miss: toward 1 / (1 + 1)
    try std.testing.expect(copyRate(&e, &s, true) < 0.55);
    // an untrusted copy starts from short_rate; trusted copies teach both histories, untrusted ones only their own
    var fresh = try Stream.init(a, .{ .id = "short", .prompt = &.{ 1, 2 }, .max_new = 64 });
    defer fresh.deinit(a);
    const short: Plan = .{ .stream = &fresh, .position = 2, .kind = .head, .tokens = &ids, .parents = &parents, .branch_from = 3, .context_copy = true, .copy_trusted = false };
    try std.testing.expectApproxEqAbs(short_rate * drafts[1], (try planChances(&e, short, 4))[2], 1e-12);
    for (0..3) |_| observeCopy(&e, &fresh, true, 12, 12);
    try std.testing.expect(copyRate(&e, &fresh, false) > 0.6);
    for (0..60) |_| observeCopy(&e, &fresh, false, 0, 12);
    try std.testing.expect(copyRate(&e, &fresh, false) < 0.1 and copyRate(&e, &fresh, true) > 0.95);
    // a window without a copy keeps the head's own chances
    const plain: Plan = .{ .stream = &s, .position = 2, .kind = .head, .tokens = ids[0..2] };
    try std.testing.expectEqualSlices(f64, try nodeChances(&e, &s, 2), try planChances(&e, plain, 2));
}

test "a copy is trusted after a long match, or out of the prompt early in the reply" {
    const a = std.testing.allocator;
    var look = try @import("proposer.zig").SuffixLookup.init(a, .{});
    defer look.deinit();
    var s = try Stream.init(a, .{ .id = "trust", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 128 });
    defer s.deinit(a);
    s.proposer = look.proposer();
    look.last_match = long_match;
    look.last_end = 9;
    try std.testing.expect(trustedCopy(&s));
    look.last_match = long_match - 1;
    try std.testing.expect(!trustedCopy(&s)); // a short match out of the reply
    look.last_end = 2;
    try std.testing.expect(trustedCopy(&s)); // out of the prompt, the reply not begun
    for (0..early_reply) |_| try s.context.append(a, 7);
    try std.testing.expect(!trustedCopy(&s)); // out of the prompt, past the reply's first tokens
}

test "V15-C5 adaptive depth policy: deterministic schedule across B=1..64, V14 fallback, and custom tuples" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");

    // 1. Default / "0" / invalid -> disabled (100% V14 W15D fallback)
    try std.testing.expect(!AdaptiveDepthPolicy.parse(null).enabled);
    try std.testing.expect(!AdaptiveDepthPolicy.parse("0").enabled);
    try std.testing.expect(!AdaptiveDepthPolicy.parse("false").enabled);
    try std.testing.expect(!AdaptiveDepthPolicy.parse("off").enabled);
    try std.testing.expect(!AdaptiveDepthPolicy.parse("bogus").enabled);
    try std.testing.expect(!AdaptiveDepthPolicy.parse("6,4").enabled);
    try std.testing.expect(!AdaptiveDepthPolicy.parse("6,4,3,2,1").enabled);
    try std.testing.expect(!AdaptiveDepthPolicy.parse("0,4,3,2").enabled);
    try std.testing.expect(!AdaptiveDepthPolicy.parse("16,4,3,2").enabled);

    // 2. Enabled ("1") + explicit tuple parsing
    const p_on = AdaptiveDepthPolicy.parse("1");
    try std.testing.expect(p_on.enabled);
    try std.testing.expectEqual(@as(u32, 6), p_on.d8);
    try std.testing.expectEqual(@as(u32, 4), p_on.d16);
    try std.testing.expectEqual(@as(u32, 0), p_on.d32);
    try std.testing.expectEqual(@as(u32, 0), p_on.d64);

    const p_custom = AdaptiveDepthPolicy.parse("7, 5, 4, 3");
    try std.testing.expect(p_custom.enabled);
    try std.testing.expectEqual(@as(u32, 7), p_custom.d8);
    try std.testing.expectEqual(@as(u32, 5), p_custom.d16);
    try std.testing.expectEqual(@as(u32, 4), p_custom.d32);
    try std.testing.expectEqual(@as(u32, 3), p_custom.d64);

    // 3. Sweep B = 1..64 with c64_d = 2 (V14 W15D default) and c64_d = 3
    for ([_]u32{ 2, 3 }) |c64_d| {
        var cfg = try Cfg.Config.init(a, .{
            .exact_width = 16,
            .drafts = 15,
            .shared_depth_ladder = .{ 15, 7, 5, 4, 4, c64_d },
            .uniform_shared_min_b = 8,
            .batch_rows = 512,
            .max_streams = 64,
        }, 16, 15);
        defer cfg.deinit(a);

        const p_off: AdaptiveDepthPolicy = .{};
        for (1..65) |b| {
            // Disabled matches cfg.sharedCapFor(b) identically
            try std.testing.expectEqual(cfg.sharedCapFor(b), p_off.depthCapFor(&cfg, b));
            try std.testing.expectEqual(b >= 8, p_off.isUniform(cfg.uniform_shared_min_b, b));

            // Enabled keeps B=2..64 uniform (zero conf_m graph churn in drain tail) and B=1 solo dynamic
            try std.testing.expectEqual(b >= 2, p_on.isUniform(cfg.uniform_shared_min_b, b));
            const got = p_on.depthCapFor(&cfg, b);
            const exp: u32 = if (b == 1)
                15
            else if (b <= 8)
                6
            else if (b <= 16)
                4
            else if (b <= 32)
                (if (c64_d == 2) @as(u32, 3) else @as(u32, 4))
            else
                c64_d;
            try std.testing.expectEqual(exp, got);
        }
    }

    // 4. Disabled uniform_shared_min_b=0 stays non-uniform even when adaptive flag is set
    try std.testing.expect(!p_on.isUniform(0, 64));
    try std.testing.expect(!p_on.isUniform(0, 8));
}

/// The head's chance for each held draft, else chain chances from the stream's per-depth acceptance.
pub fn nodeChances(e: *Engine, s: *Stream, n: usize) ![]const f64 {
    const a = e.arena.allocator();
    if (e.cfg.node_probabilities) {
        if (e.backend.vtable.probabilities) |chances| {
            const out = try a.alloc(f64, n);
            if (try chances(e.backend.ptr, s, out)) return out;
        }
    }
    if (e.cfg.draft_confidence != null) return error.NoDraftProbabilities;
    return alloc.chainProbabilities(a, try e.rule.rates(who(s)), n);
}

/// The grammar walk stays shared by serial windows and parallel per-stream jobs.
pub const constrain = @import("grammar_window.zig").constrain;

/// The window's rows, parents and keyed positions, ready for the backend.
pub fn build(e: *Engine, p: Plan, early: bool) !be.Window {
    const a = e.arena.allocator();
    const rows = 1 + p.count();
    const parents = try accept.rowParents(a, rows, p.parents);
    const ds = try accept.depths(a, parents);
    const positions = try a.alloc(u64, rows);
    for (positions, ds) |*x, d| x.* = p.position + 1 + d;
    return .{ .stream = p.stream, .pending = p.stream.pending.?, .held = p.held, .tokens = p.tokens, .parents = if (p.parents != null) parents else null, .positions = positions, .early = early, .masks = p.masks };
}

pub fn rowParents(e: *Engine, w: be.Window) ![]const i32 {
    if (w.parents) |p| return p;
    return accept.rowParents(e.arena.allocator(), w.rows(), null);
}

/// The rows' tokens: the pending one, then the drafts (held drafts as the backend read them back).
pub fn tokens(e: *Engine, w: be.Window, o: be.Verified) ![]u32 {
    const out = try e.arena.allocator().alloc(u32, w.rows());
    out[0] = w.pending;
    @memcpy(out[1 .. 1 + w.held], o.drafts[0..w.held]);
    @memcpy(out[1 + w.held ..], w.tokens);
    return out;
}
