//! The round loop's constants from the model's attributes and the engine's settings (Python _family_setup).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");
const depth = @import("depth.zig");
const Constants = depth.Constants;

pub const Cost = alloc.Cost;

pub const DraftKv = struct {
    bytes: u64,
    dtype: enum { bf16, f16, fp8, fp8_bf16 },
    scope: enum { stream, stream_limit, rank } = .stream,
};

/// The class default acceptance by depth (Python DraftDepth.depth_prior).
pub const default_prior = [_]f64{ 0.85, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };

/// What a backend reports about its loaded model: the attributes the Python engine reads at setup.
pub const Model = struct {
    draft_kv: ?DraftKv = null,
    fixed_draft_block: bool = false, // a positive draft depth runs one fixed block pass
    learn_row_costs: bool = false, // shared_costs came from another machine: learn what a row costs here
    allocate_shared_drafts: bool = false, // reserve useful shared head rows before a proposal pass
    limit_shared_drafts: bool = false, // retain the cost rule's depth cap before reserving shared rows
    root_copies: bool = false, // verified context copies precede head drafts and skip their proposal pass
    copy_drafts: bool = true, // global serving switch, independent of shared verification capacity
    own_copy_rates: bool = false, // a copy window is priced by its stream's own copies, not copy_rate's prior

    exact_width: u32 = 1, // the widest window that reproduces one-token steps bit for bit
    first_copy_rows: u32 = 0, // a lone stream's first copy window (0: the exact width)
    gpu_tokens: bool = false, // one-token rounds may run a step ahead (pipelined)
    mtp: bool = false, // a draft head is loaded
    speculate: bool = false, // the head can draft from a verify's rows
    speculate_early: bool = true, // draft every row's first draft behind the verify
    draft_prior: []const f64 = &.{}, // the head's acceptance by depth until a stream has its own
    depth_rate: f64 = 0, // the newest round's weight in a depth's acceptance estimate (0: the core's)
    plain_guard: bool = false, // plain rounds compete with drafted depths
    copy_guard: bool = false, // a lone stream's copies compete with its own plain rounds (a family opts in)
    draft_confidence: ?f64 = null,
    floor_rates: bool = false, // Constants.floor_rates: a head whose steps cost more than the floor's cut saves
    drafts: u32 = 1, // head drafts a round at most
    window_costs: []const Cost = &.{}, // forward ms by exact window width (timed at load)
    window_costs_lone: bool = false, // window_costs price a lone stream only; shared forwards use shared_costs
    shared_drafts: u32 = 0, // allocate_shared_drafts: a shared round's most head drafts a stream (0: drafts)
    shared_mtp_cap: u32 = 0, // most head drafts a stream chains in a shared round; a lone one chains `drafts` (0: off)
    shared_depth_ladder: [6]u32 = .{ 0, 0, 0, 0, 0, 0 }, // batch-scaled shared caps for [C1-2, C3-4, C5-8, C9-16, C17-32, C33+] (0: off)
    uniform_shared_min_b: u32 = 0, // >= this many live streams: hold & verify uniform per-stream depth (0: off)
    mtp_step_ms: f64 = 0.0, // one chained head step (timed at load)
    shared_step_ms: ?f64 = null, // a separate shared head step; null keeps mtp_step_ms
    draft_step_ms: f64 = 0.0, // a shared round's draft past a stream's first, as the backend's head runs it (0: priced free)
    streams_exact: bool = true, // shared forwards keep each stream's bits
    plain_share: bool = false, // width-one streams may share a forward without a wider per-stream window
    hidden_rows: bool = false, // the backend runs several streams' windows in one forward
    batch_rows: u32 = 0, // a shared forward's rows at most (0: 32)
    max_streams: u32 = 0, // a shared forward's streams at most (0: 32)
    shared_costs: []const Cost = &.{}, // shared forwards' ms by total rows (timed at load)
    draft_probabilities: bool = false, // the head gives each drafted node's chance of landing
    granted_depth: bool = false, // with draft_probabilities: every stream drafts its last grant plus a slack
    draft_slack: u32 = 0, // drafts past a stream's last grant, short or not (0: the Constants' own)
    draft_streams: bool = false, // the head drafts every stream of a shared round in one batch
    plain_streams: u32 = 0, // a shared round with this many streams or more drafts none (0: off)
    copy_first: bool = false, // a copy ahead takes the round: the head holds no drafts for it (a drafter's own pass)
    hold_costs: []const @import("hold_price.zig").HoldCost = &.{}, // a drafter's own hold pass, timed at load
    head_trees: bool = false, // the head drafts trees of lanes (DraftRequest.lanes) and holds them
    join_tail: bool = false, // a prompt in pieces leaves its last token for the next shared round's window (Backend.join)
    piece_runs: bool = false, // a round's pieces go to the backend in one call (Backend.pieces: one forward over them)
    join_drafts: bool = false, // with join_tail: a round's joined prompts' first drafts in one call (Engine.finishStreams)
    replay_runs: bool = false, // a round's finals go to the backend together first (Backend.finals)
    lane_costs: []const Cost = &.{}, // a lone stream's window ms by rows, up to its widest tree (timed at load)
    lone_cost_tile: u32 = 0, // live lone-window pricing probes at these target row boundaries (0: off)
    context_copies: bool = false, // a lone head window shares its agreeing copy path and appends the rest
    copy_match: i64 = 8, // matching history tokens a copy needs
    lone_copies: bool = true, // a lone stream proposes copies (false: only streams in shared rounds do)
};

pub const Config = struct {
    draft_kv: ?DraftKv = null,
    allocate_shared_drafts: bool = false, // reserve useful shared head rows before a proposal pass
    limit_shared_drafts: bool = false, // retain the cost rule's depth cap before reserving shared rows
    root_copies: bool = false,
    family_width: u32,
    max_copy: u32,
    own_copy_rates: bool = false, // Model.own_copy_rates
    first_copy: u32,
    base_width: u32,
    family_mtp: bool,
    speculate_early: bool,
    pipelined: bool,
    plain_guard: bool,
    copy_guard: bool = false, // Model.copy_guard: off unless the family sets it (lanes/lone_copy.zig)
    most_drafts: u32,
    draft_confidence: ?f64 = null,
    family_streams: bool,
    batch_rows: u32,
    batch_streams: u32,
    node_probabilities: bool,
    granted_depth: bool = false, // Model.granted_depth
    plain_streams: u32 = 0, // Model.plain_streams
    fill_lanes: u32 = 0, // rows a window may grow to with suffix-match branches (0: off; lanes/fill.zig)
    fill_match: u32 = 8, // context tokens a suffix-match branch must match (shorter ones are coincidental phrases)
    fill_floor: f64 = 0.35, // the share of grafted rows a stream must keep to go on reading its chain back every round
    draft_streams: bool,
    head_trees: bool,
    /// a prompt in pieces leaves its last token as the pending row of its first shared round's window
    join_tail: bool = false,
    /// a round's pieces of several streams in one backend call (Backend.pieces), which may run them as one forward
    piece_runs: bool = false,
    /// with join_tail: a round's joined prompts get their first drafts in one backend call
    join_drafts: bool = false,
    /// a round's finished prompts to the backend together before their finishes (Backend.finals)
    replay_runs: bool = false,
    head_lanes: u32 = 0, // a lone stream's lanes at most, the planner picking each round's (0: the depth rule's chain)
    head_depth: u32 = 16, // and their depth at most
    own_prices: bool = true, // the planner prices each pick from the stream's own measured rounds (seeded from the table)
    timed: bool = true, // false: rounds priced from the cost tables alone, no wall clock (a request drafts the same whatever the load or the requests before it)
    depth_prior: []f64,
    family_costs: Table,
    shared_costs: Table,
    lane_costs: Table, // window ms by rows to 64 (lanes/plan_lanes.zig)
    mtp_step_ms: f64,
    draft_step_ms: f64 = 0, // Model.draft_step_ms
    shared_drafts: u32 = 0, // Model.shared_drafts
    shared_mtp_cap: u32 = 0, // Model.shared_mtp_cap
    shared_depth_ladder: [6]u32 = .{ 0, 0, 0, 0, 0, 0 }, // Model.shared_depth_ladder
    uniform_shared_min_b: u32 = 0, // Model.uniform_shared_min_b
    lone_cost_tile: u32 = 0, // Model.lone_cost_tile
    context_copies: bool = false, // Model.context_copies, within the existing verification width
    enter_match: i64 = 8, // matching tokens a copy needs (rejects coincidental indentation)
    copy_rate: f64 = 0.94, // a copied token's chance of landing in allocation
    lone_copies: bool = true, // Model.lone_copies
    k: Constants = .{},

    pub fn init(gpa: Allocator, m: Model, max_rows: u32, max_draft: u32) !Config {
        if (max_rows < 1) return error.BadMaxRows;
        const width: u32 = @max(1, @min(@max(m.exact_width, 1), max_rows));
        if (m.draft_confidence) |floor| if (!(floor >= 0 and floor <= 1)) return error.InvalidDraftConfidence;
        if (m.head_trees and m.draft_confidence != null) return error.DraftConfidenceNeedsChain;
        const max_copy = if (m.copy_drafts) width - 1 else 0;
        const first_rows: i64 = if (m.first_copy_rows != 0) m.first_copy_rows else width;
        const first_copy: u32 = @intCast(@max(1, @min(@as(i64, max_copy), first_rows - 1)));
        const prior = if (m.draft_prior.len > 0) m.draft_prior else &default_prior;
        const streams = (width >= 2 or m.plain_share) and m.streams_exact and m.hidden_rows;
        const batch_rows: u32 = if (m.batch_rows != 0) m.batch_rows else 32;
        var family_costs: Table = .{};
        errdefer family_costs.deinit(gpa);
        for (m.window_costs) |c| {
            if (c.width >= 1 and c.width <= width) try family_costs.put(gpa, c.width, c.ms);
        }
        // shared forwards: window costs then timed shared rows (a later table overrides), extended to batch_rows
        var timed: std.ArrayList(Cost) = .empty;
        defer timed.deinit(gpa);
        for ([_][]const Cost{ if (m.window_costs_lone) &.{} else m.window_costs, m.shared_costs }) |table| {
            for (table) |c| {
                if (c.width < 1 or c.width > batch_rows) continue;
                for (timed.items) |*t| {
                    if (t.width == c.width) {
                        t.ms = c.ms;
                        break;
                    }
                } else try timed.append(gpa, c);
            }
        }
        const depth_prior = try gpa.dupe(f64, prior);
        errdefer gpa.free(depth_prior);
        return .{
            .draft_kv = m.draft_kv,
            .allocate_shared_drafts = m.allocate_shared_drafts,
            .limit_shared_drafts = m.limit_shared_drafts,
            .root_copies = m.root_copies and m.copy_drafts,
            .context_copies = m.context_copies and m.copy_drafts,
            .enter_match = @max(1, m.copy_match),
            .lone_copies = m.lone_copies,
            .lone_cost_tile = m.lone_cost_tile,
            .family_width = width,
            .max_copy = max_copy,
            .own_copy_rates = m.own_copy_rates,
            .first_copy = first_copy,
            .base_width = @min(width, first_copy + 1),
            .family_mtp = m.mtp and width >= 2 and m.speculate,
            .speculate_early = m.speculate_early and !(m.root_copies and m.copy_drafts),
            .pipelined = m.gpu_tokens,
            .plain_guard = m.plain_guard,
            .copy_guard = m.copy_guard,
            .most_drafts = @min(m.drafts, @min(width - 1, max_draft)),
            .draft_confidence = m.draft_confidence,
            .family_streams = streams,
            .batch_rows = batch_rows,
            .batch_streams = if (streams) (if (m.max_streams != 0) m.max_streams else 32) else 1,
            .node_probabilities = m.draft_probabilities or m.draft_confidence != null,
            .granted_depth = m.granted_depth and m.draft_probabilities,
            .plain_streams = m.plain_streams,
            .draft_streams = m.draft_streams,
            .head_trees = m.head_trees,
            .join_tail = m.join_tail,
            .piece_runs = m.piece_runs,
            .join_drafts = m.join_drafts,
            .replay_runs = m.replay_runs,
            .depth_prior = depth_prior,
            .family_costs = family_costs,
            .shared_costs = try alloc.extendCosts(gpa, timed.items, batch_rows),
            .lane_costs = try alloc.extendCosts(gpa, m.lane_costs, 64),
            .mtp_step_ms = m.mtp_step_ms,
            .k = .{
                .fixed_draft_block = m.fixed_draft_block,
                .shared_step_ms = m.shared_step_ms,
                .depth_rate = if (m.depth_rate > 0) m.depth_rate else (Constants{}).depth_rate,
                .learn_rows = m.learn_row_costs,
                .draft_slack = if (m.draft_slack > 0) m.draft_slack else (Constants{}).draft_slack,
                .grant_slack = if (m.draft_slack > 0) m.draft_slack else (Constants{}).grant_slack,
                .short_slack = if (m.draft_slack > 0) m.draft_slack else (Constants{}).short_slack,
                .copy_first = m.copy_first and !m.context_copies,
                .floor_rates = m.floor_rates,
                .hold_costs = m.hold_costs,
            },
            .draft_step_ms = m.draft_step_ms,
            .shared_drafts = m.shared_drafts,
            .shared_mtp_cap = m.shared_mtp_cap,
            .shared_depth_ladder = m.shared_depth_ladder,
            .uniform_shared_min_b = m.uniform_shared_min_b,
        };
    }

    /// Resolve the shared-round per-stream draft cap for `live` active streams (0: uncapped).
    pub fn sharedCap(cap: u32, ladder: [6]u32, live: usize) u32 {
        return sharedCapWith(cap, ladder, live, depth.c32DepthOverride(live));
    }

    pub fn sharedCapWith(cap: u32, ladder: [6]u32, live: usize, c32_override: ?u32) u32 {
        if (live >= depth.v162_c32_min_live and live <= depth.v162_c32_max_live) {
            if (c32_override) |ov| if (ov > 0) return ov;
        }
        const rung: usize = if (live <= 2) 0 else if (live <= 4) 1 else if (live <= 8) 2 else if (live <= 16) 3 else if (live <= 32) 4 else 5;
        const from_ladder = ladder[rung];
        if (from_ladder > 0 and cap > 0) return @min(from_ladder, cap);
        return if (from_ladder > 0) from_ladder else cap;
    }

    pub fn sharedCapForWith(c: *const Config, live: usize, c32_override: ?u32) u32 {
        const raw = sharedCapWith(c.shared_mtp_cap, c.shared_depth_ladder, live, c32_override);
        return if (raw > 0) @min(raw, c.most_drafts) else 0;
    }

    pub fn sharedCapFor(c: *const Config, live: usize) u32 {
        return c.sharedCapForWith(live, depth.c32DepthOverride(live));
    }

    pub fn deinit(c: *Config, gpa: Allocator) void {
        gpa.free(c.depth_prior);
        c.family_costs.deinit(gpa);
        c.shared_costs.deinit(gpa);
        c.lane_costs.deinit(gpa);
    }
};

test "setup derives widths like Python" {
    const gpa = std.testing.allocator;
    var c = try Config.init(gpa, .{ .exact_width = 64, .first_copy_rows = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .batch_rows = 128, .max_streams = 64 }, 64, 63);
    defer c.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 15), c.first_copy);
    try std.testing.expectEqual(@as(u32, 16), c.base_width);
    try std.testing.expectEqual(@as(u32, 4), c.most_drafts);
    try std.testing.expect(c.family_mtp and c.family_streams);
    try std.testing.expectEqual(@as(f64, 0.15), c.k.depth_rate);
    var steady = try Config.init(gpa, .{ .exact_width = 16, .mtp = true, .speculate = true, .drafts = 4, .depth_rate = 0.08 }, 16, 15);
    defer steady.deinit(gpa);
    try std.testing.expectEqual(@as(f64, 0.08), steady.k.depth_rate);
}

test "shared cost consumer: lone measured windows stay out of shared MTP prices" {
    const a = std.testing.allocator;
    const own = [_]Cost{ .{ .width = 1, .ms = 10 }, .{ .width = 32, .ms = 25 } };
    const shared = [_]Cost{ .{ .width = 1, .ms = 2 }, .{ .width = 32, .ms = 4 } };
    for ([_]bool{ false, true }) |lone| {
        var c = try Config.init(a, .{ .exact_width = 32, .mtp = true, .speculate = true, .window_costs = &own, .window_costs_lone = lone }, 32, 15);
        defer c.deinit(a);
        try std.testing.expectEqual(@as(?f64, 25), c.family_costs.get(32));
        try std.testing.expectEqual(lone, c.shared_costs.empty());
        var explicit = try Config.init(a, .{ .exact_width = 32, .mtp = true, .speculate = true, .window_costs = &own, .window_costs_lone = lone, .shared_costs = &shared }, 32, 15);
        defer explicit.deinit(a);
        for (shared) |cost| try std.testing.expectEqual(@as(?f64, cost.ms), explicit.shared_costs.get(cost.width));
    }
}
