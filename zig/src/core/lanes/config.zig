//! The round loop's constants from the model's attributes and the engine's settings (Python _family_setup).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");
const Constants = @import("depth.zig").Constants;

pub const Cost = alloc.Cost;

/// A shared forward's streams when neither the backend nor its host names a count (and the floor when the host does).
pub const legacy_streams: u32 = 64;

pub const SharedPricePolicy = enum { require_table, flashnext_cuda_mtp };

pub const DraftKv = struct {
    bytes: u64,
    dtype: enum { bf16, f16, fp8, fp8_bf16, f32 },
    scope: enum { stream, stream_limit, rank } = .stream,
};

/// The class default acceptance by depth (Python DraftDepth.depth_prior).
pub const default_prior = [_]f64{ 0.85, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };

/// What a backend reports about its loaded model: the attributes the Python engine reads at setup.
pub const Model = struct {
    shared_price_policy: SharedPricePolicy = .require_table,
    draft_kv: ?DraftKv = null,
    priced_windows: bool = false, // post-block chain calibration and surplus pricing; false keeps existing policies
    fixed_draft_block: bool = false, // a positive draft depth runs one fixed block pass
    learn_row_costs: bool = false, // shared_costs came from another machine: learn what a row costs here
    allocate_shared_drafts: bool = false, // reserve useful shared head rows before a proposal pass
    limit_shared_drafts: bool = false, // retain the cost rule's depth cap before reserving shared rows
    shared_heads: bool = true, // a shared round's streams may take head drafts (false: lone rounds alone draft)
    shared_most: u32 = 0, // a shared round of more streams takes no head drafts; its copies stay (0: any count)
    root_copies: bool = false, // verified context copies precede head drafts and skip their proposal pass
    copy_drafts: bool = true, // global serving switch, independent of shared verification capacity
    own_copy_rates: bool = false, // a copy window is priced by its stream's own copies, not copy_rate's prior

    exact_width: u32 = 1, // the widest window that reproduces one-token steps bit for bit
    first_copy_rows: u32 = 0, // a lone stream's first copy window (0: the exact width)
    pattern_rows: u32 = 0, // a lone greedy stream's window for a long-held pattern (0: 16 rows; tail_pattern.zig)
    shared_copy_ramp: bool = false, // a shared round's copy takes the lone ramp too, to its stream's share of the rows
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
    opening_costs: []const Cost = &.{}, // opening prices for streams outside a shared forward
    window_costs_lone: bool = false, // window_costs price a lone stream only; shared forwards use shared_costs
    lone_verify_costs: bool = false, // use the window table for single-stream grants too
    shared_drafts: u32 = 0, // allocate_shared_drafts: a shared round's most head drafts a stream (0: drafts)
    shared_mtp_cap: u32 = 0, // most head drafts a stream chains in a shared round; a lone one chains `drafts` (0: off)
    pair_drafts: u32 = 0, // most head drafts a reader in a shared round of exactly two drafting readers (0: off)
    mtp_step_ms: f64 = 0.0, // one chained head step (timed at load)
    shared_step_ms: ?f64 = null, // a separate shared head step; null keeps mtp_step_ms
    draft_step_ms: f64 = 0.0, // a shared round's draft past a stream's first, as the backend's head runs it (0: priced free)
    streams_exact: bool = true, // shared forwards keep each stream's bits
    plain_share: bool = false, // width-one streams may share a forward without a wider per-stream window
    hidden_rows: bool = false, // the backend runs several streams' windows in one forward
    batch_rows: u32 = 0, // a shared forward's rows at most (0: 32)
    max_streams: u32 = 0, // a shared forward's streams at most (0: 64, or the host's count by Config.streamsAtOnce)
    shared_costs: []const Cost = &.{}, // shared forwards' ms by total rows (timed at load)
    draft_probabilities: bool = false, // the head gives each drafted node's chance of landing
    lone_chances: bool = false, // alone: priced_windows, a block or none (block_gain.zig); shared: hold_price.zig
    granted_depth: bool = false, // with draft_probabilities: every stream drafts its last grant plus a slack
    draft_slack: u32 = 0, // drafts past a stream's last grant, short or not (0: the Constants' own)
    keep_probes: bool = false, // granted_depth: a due probe after a grant or reservation of none keeps its drafts
    draft_streams: bool = false, // the head drafts every stream of a shared round in one batch
    zero_streams: bool = false, // draft() takes a shared round's heads granted no drafts in one call
    plain_streams: u32 = 0, // a shared round with this many streams or more drafts none (0: off)
    lane_depth: u32 = 0, // every drafting lane drafts this deep each round, whatever its cohort (0: priced)
    copy_first: bool = false, // a copy ahead takes the round: the head holds no drafts for it (a drafter's own pass)
    hold_costs: []const @import("hold_price.zig").HoldCost = &.{}, // a drafter's own hold pass, timed at load
    hold_row_ms: f64 = 0, // and what each context row its blocks read adds (Facts.hold_row_ms)
    verify_row_ms: f64 = 0, // what each context row behind a verified row adds to the round (Facts.verify_row_ms)
    absorb_ms: f64 = 0, // a lazy drafter's absorb pass (Facts.absorb_ms): paid by rounds that hold drafts
    head_trees: bool = false, // the head drafts trees of lanes (DraftRequest.lanes) and holds them
    shared_trees: bool = true, // shared forwards accept trees (false: lone trees, shared chains)
    shared_tree_chances: bool = false, // a shared round prices a held tree by Backend.probabilities; lone rounds never do
    join_tail: bool = false, // a prompt in pieces leaves its last token for the next shared round's window (Backend.join)
    piece_runs: bool = false, // a round's pieces go to the backend in one call (Backend.pieces: one forward over them)
    join_drafts: bool = false, // with join_tail: a round's joined prompts' first drafts in one call (Engine.finishStreams)
    replay_runs: bool = false, // a round's finals go to the backend together first (Backend.finals)
    lane_costs: []const Cost = &.{}, // a lone stream's window ms by rows, up to its widest tree (timed at load)
    lone_cost_tile: u32 = 0, // live lone-window pricing probes at these target row boundaries (0: off)
    context_copies: bool = false, // a lone head window shares its agreeing copy path and appends the rest
    copy_match: i64 = 8, // matching history tokens a copy needs
    lone_copies: bool = true, // a lone stream proposes copies (false: only streams in shared rounds do)

    /// Served facts: untimed CUDA MTP needs one rank and lanes != 1, else shared heads stay off.
    pub fn servedBy(m: Model, ranks: usize, lanes: usize) Model {
        return m.servedByWith(ranks, lanes, false);
    }

    /// Served facts: untimed CUDA MTP allows one rank (or two when `tp2_shared_mtp` is true) and lanes != 1.
    pub fn servedByWith(m: Model, ranks: usize, lanes: usize, tp2_shared_mtp: bool) Model {
        const ranks_ok = ranks == 1 or (tp2_shared_mtp and ranks == 2);
        if (m.shared_price_policy != .flashnext_cuda_mtp or (ranks_ok and lanes != 1)) return m;
        var out = m;
        out.shared_heads = false;
        out.shared_price_policy = .require_table;
        return out;
    }
};

pub const Config = struct {
    shared_price_policy: SharedPricePolicy = .require_table,
    draft_kv: ?DraftKv = null,
    priced_windows: bool = false,
    measured_shared_verify: bool = false,
    allocate_shared_drafts: bool = false, // reserve useful shared head rows before a proposal pass
    limit_shared_drafts: bool = false, // retain the cost rule's depth cap before reserving shared rows
    shared_heads: bool = true, // Model.shared_heads
    shared_most: u32 = 0, // Model.shared_most
    root_copies: bool = false,
    edit_cache: bool = false,
    suffix_vote: bool = false,
    indexed_suffix: bool = false,
    edit_copy_draft: bool = false,
    copy_cap: ?usize = null, // TF_X3_COPY_CAP: unset keeps the complete copied continuation
    shared_grammar: bool = false,
    grammar_history: bool = false,
    family_width: u32,
    max_copy: u32,
    own_copy_rates: bool = false, // Model.own_copy_rates
    first_copy: u32,
    pattern_rows: u32 = 0, // Model.pattern_rows, off when the exact width cannot verify it whole
    shared_copy_ramp: bool = false, // Model.shared_copy_ramp, with shared rounds (family_streams)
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
    host_streams: bool = false, // the backend named no count: `streamsAtOnce` may widen to the host's admitted streams
    node_probabilities: bool,
    granted_depth: bool = false, // Model.granted_depth
    plain_streams: u32 = 0, // Model.plain_streams
    fill_lanes: u32 = 0, // rows a window may grow to with suffix-match branches (0: off; lanes/fill.zig)
    fill_match: u32 = 8, // context tokens a suffix-match branch must match (shorter ones are coincidental phrases)
    fill_floor: f64 = 0.35, // the share of grafted rows a stream must keep to go on reading its chain back every round
    draft_streams: bool,
    zero_streams: bool,
    head_trees: bool,
    shared_trees: bool = true, // Model.shared_trees
    shared_tree_chances: bool = false, // Model.shared_tree_chances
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
    opening_costs: Table = .{},
    shared_costs: Table,
    lone_verify_costs: bool = false,
    lane_costs: Table, // window ms by rows to 64 (lanes/plan_lanes.zig)
    mtp_step_ms: f64,
    draft_step_ms: f64 = 0, // Model.draft_step_ms
    shared_drafts: u32 = 0, // Model.shared_drafts
    shared_mtp_cap: u32 = 0, // Model.shared_mtp_cap
    pair_drafts: u32 = 0, // Model.pair_drafts
    lone_cost_tile: u32 = 0, // Model.lone_cost_tile
    context_copies: bool = false, // Model.context_copies, within the existing verification width
    enter_match: i64 = 8, // matching tokens a copy needs (rejects coincidental indentation)
    copy_rate: f64 = 0.94, // a copied token's chance of landing in allocation
    lone_copies: bool = true, // Model.lone_copies
    k: Constants = .{},

    pub fn init(gpa: Allocator, m: Model, max_rows: u32, max_draft: u32) !Config {
        if (max_rows < 1) return error.BadMaxRows;
        const adaptive_depth = try @import("sys").environment.read(bool, "TF_ADAPTIVE_DEPTH", false);
        const entropy_depth = try @import("sys").environment.read(bool, "TF_ENTROPY_DRAFT_GOV", false);
        const measured_shared_verify = try @import("sys").environment.read(bool, "TF_SHARED_VERIFY_MEASURED_RATE", false);
        const edit_cache = try @import("sys").environment.read(bool, "TF_EDIT_CACHE", false);
        const suffix_vote = try @import("sys").environment.read(bool, "TF_SUFFIX_VOTE", false);
        const indexed_suffix = try @import("sys").environment.read(bool, "TF_INDEXED_SUFFIX", false);
        const edit_copy_draft = try @import("sys").environment.read(bool, "TF_EDIT_COPY_DRAFT", false);
        const copy_cap = try @import("sys").environment.read(?usize, "TF_X3_COPY_CAP", null);
        const width: u32 = @max(1, @min(@max(m.exact_width, 1), max_rows));
        if (m.draft_confidence) |floor| if (!(floor >= 0 and floor <= 1)) return error.InvalidDraftConfidence;
        if (m.head_trees and m.draft_confidence != null) return error.DraftConfidenceNeedsChain;
        const max_copy = if (m.copy_drafts) width - 1 else 0;
        const first_rows: i64 = if (m.first_copy_rows != 0) m.first_copy_rows else width;
        const first_copy: u32 = @intCast(@max(1, @min(@as(i64, max_copy), first_rows - 1)));
        const prior = if (m.draft_prior.len > 0) m.draft_prior else &default_prior;
        const streams = (width >= 2 or m.plain_share) and m.streams_exact and m.hidden_rows;
        const batch_rows: u32 = if (m.batch_rows != 0) m.batch_rows else 32;
        var family_costs = try windowTable(gpa, m.window_costs, width);
        errdefer family_costs.deinit(gpa);
        var opening_costs = try windowTable(gpa, m.opening_costs, width);
        errdefer opening_costs.deinit(gpa);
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
        const lane_depth: u32 = if (m.mtp and m.speculate and m.shared_heads and !m.head_trees) @min(m.lane_depth, m.drafts, width - 1, max_draft) else 0;
        return .{
            .draft_kv = m.draft_kv,
            .priced_windows = m.priced_windows or m.lone_chances,
            .measured_shared_verify = measured_shared_verify and m.fixed_draft_block and m.plain_guard and m.allocate_shared_drafts,
            .allocate_shared_drafts = m.allocate_shared_drafts,
            .limit_shared_drafts = m.limit_shared_drafts,
            .shared_heads = m.shared_heads,
            .shared_most = if (lane_depth > 0) 0 else m.shared_most, // a fixed lane depth drafts whatever the count
            .shared_price_policy = m.shared_price_policy,
            .root_copies = (m.root_copies or indexed_suffix or edit_copy_draft) and m.copy_drafts,
            .indexed_suffix = indexed_suffix and m.copy_drafts,
            .edit_copy_draft = edit_copy_draft and m.copy_drafts,
            .edit_cache = edit_cache,
            .copy_cap = copy_cap,
            .suffix_vote = suffix_vote,
            .context_copies = m.context_copies and m.copy_drafts,
            .enter_match = @max(1, m.copy_match),
            .lone_copies = m.lone_copies,
            .lone_cost_tile = m.lone_cost_tile,
            .family_width = width,
            .max_copy = max_copy,
            .own_copy_rates = m.own_copy_rates,
            .first_copy = first_copy,
            .pattern_rows = if (m.pattern_rows <= max_copy + 1) m.pattern_rows else 0,
            .shared_copy_ramp = m.shared_copy_ramp and streams,
            .base_width = @min(width, first_copy + 1),
            .family_mtp = m.mtp and width >= 2 and m.speculate,
            .speculate_early = m.speculate_early and !((m.root_copies or indexed_suffix or edit_copy_draft) and m.copy_drafts),
            .pipelined = m.gpu_tokens,
            .plain_guard = m.plain_guard,
            .copy_guard = m.copy_guard,
            .most_drafts = @min(m.drafts, @min(width - 1, max_draft)),
            .draft_confidence = m.draft_confidence,
            .family_streams = streams,
            .batch_rows = batch_rows,
            .batch_streams = if (streams) (if (m.max_streams != 0) m.max_streams else legacy_streams) else 1,
            .host_streams = streams and m.max_streams == 0,
            .node_probabilities = m.draft_probabilities or m.draft_confidence != null,
            .granted_depth = m.granted_depth and m.draft_probabilities,
            .plain_streams = m.plain_streams,
            .draft_streams = m.draft_streams,
            .zero_streams = m.zero_streams,
            .head_trees = m.head_trees,
            .shared_trees = m.shared_trees,
            .shared_tree_chances = m.shared_tree_chances,
            .join_tail = m.join_tail,
            .piece_runs = m.piece_runs,
            .join_drafts = m.join_drafts,
            .replay_runs = m.replay_runs,
            .depth_prior = depth_prior,
            .family_costs = family_costs,
            .opening_costs = opening_costs,
            .shared_costs = try alloc.extendCosts(gpa, timed.items, batch_rows),
            .lone_verify_costs = m.lone_verify_costs,
            .lane_costs = try alloc.extendCosts(gpa, m.lane_costs, 64),
            .mtp_step_ms = m.mtp_step_ms,
            .k = .{
                .fixed_draft_block = m.fixed_draft_block,
                .shared_step_ms = m.shared_step_ms,
                .adaptive_depth = adaptive_depth,
                .entropy_depth = entropy_depth,
                .depth_rate = if (m.depth_rate > 0) m.depth_rate else (Constants{}).depth_rate,
                .learn_rows = m.learn_row_costs,
                .keep_probes = m.keep_probes,
                .lone_chances = m.lone_chances,
                .draft_slack = if (m.draft_slack > 0) m.draft_slack else (Constants{}).draft_slack,
                .grant_slack = if (m.draft_slack > 0) m.draft_slack else (Constants{}).grant_slack,
                .short_slack = if (m.draft_slack > 0) m.draft_slack else (Constants{}).short_slack,
                // A zero cap drops the copy at planning, so keep the drafter's fallback.
                .copy_first = m.copy_first and !m.context_copies and copy_cap != 0,
                .floor_rates = m.floor_rates,
                .hold_costs = m.hold_costs,
                .hold_row_ms = m.hold_row_ms,
                .verify_row_ms = m.verify_row_ms,
                .absorb_ms = m.absorb_ms,
                .lane_depth = lane_depth,
            },
            .draft_step_ms = m.draft_step_ms,
            .shared_drafts = m.shared_drafts,
            .shared_mtp_cap = m.shared_mtp_cap,
            .pair_drafts = m.pair_drafts,
        };
    }

    fn windowTable(gpa: Allocator, costs: []const Cost, width: u32) !Table {
        var table: Table = .{};
        errdefer table.deinit(gpa);
        for (costs) |c| {
            if (c.width >= 1 and c.width <= width) try table.put(gpa, c.width, c.ms);
        }
        return table;
    }

    pub fn verifyCosts(c: *const Config, live: usize) *const Table {
        return if (live == 1 and c.lone_verify_costs) &c.family_costs else &c.shared_costs;
    }

    pub fn deinit(c: *Config, gpa: Allocator) void {
        gpa.free(c.depth_prior);
        c.family_costs.deinit(gpa);
        c.opening_costs.deinit(gpa);
        c.shared_costs.deinit(gpa);
        c.lane_costs.deinit(gpa);
    }

    /// Whether a shared round of `streams` may hold head drafts.
    pub fn headsAt(c: *const Config, streams: usize) bool {
        return c.shared_heads and (c.shared_most == 0 or streams <= c.shared_most);
    }

    /// Shared-forward streams: backend count, else admitted streams within batch_rows (64 at least).
    pub fn streamsAtOnce(c: *const Config, admitted: u32) u32 {
        if (!c.host_streams) return c.batch_streams;
        return @max(c.batch_streams, @min(admitted, c.batch_rows)); // up to 64 streams round together
    }

    /// Shared heads need measured prices unless the loader explicitly selects the untimed CUDA MTP profile.
    pub fn checkSharedPrices(c: *const Config) error{UnpricedSharedDrafts}!void {
        if (!c.family_mtp or !c.shared_heads or !c.family_streams or c.most_drafts == 0) return;
        if (!c.shared_costs.empty()) return;
        if (c.shared_price_policy == .flashnext_cuda_mtp and c.node_probabilities and
            !c.allocate_shared_drafts and !c.granted_depth and c.draft_confidence == null)
        {
            std.log.info("flashnext: shared CUDA MTP uses node chances without a price table", .{});
            return;
        }
        return error.UnpricedSharedDrafts;
    }
};

test "one active stream prices its own window when the family asks" {
    const a = std.testing.allocator;
    const own = [_]Cost{ .{ .width = 1, .ms = 2 }, .{ .width = 2, .ms = 5 } };
    const shared = [_]Cost{ .{ .width = 1, .ms = 8 }, .{ .width = 2, .ms = 9 } };
    for ([_]bool{ false, true }) |separate| {
        var cfg = try Config.init(a, .{ .exact_width = 2, .window_costs = &own, .shared_costs = &shared, .lone_verify_costs = separate }, 2, 1);
        defer cfg.deinit(a);
        try std.testing.expectEqual(@as(?f64, 9), cfg.verifyCosts(2).get(2));
        try std.testing.expectEqual(@as(?f64, if (separate) 5 else 9), cfg.verifyCosts(1).get(2));
    }
}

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

test "a pattern window is off without copies or where the exact width cannot verify it whole" {
    const a = std.testing.allocator;
    const Cell = struct { width: u32, copies: bool = true, want: u32 };
    for ([_]Cell{ .{ .width = 128, .want = 64 }, .{ .width = 64, .want = 64 }, .{ .width = 63, .want = 0 }, .{ .width = 16, .want = 0 }, .{ .width = 128, .copies = false, .want = 0 } }) |cell| {
        var c = try Config.init(a, .{ .exact_width = cell.width, .copy_drafts = cell.copies, .pattern_rows = 64 }, 128, 127);
        defer c.deinit(a);
        try std.testing.expectEqual(cell.want, c.pattern_rows);
    }
    var unset = try Config.init(a, .{ .exact_width = 128 }, 128, 127);
    defer unset.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), unset.pattern_rows);
}

test "checkSharedPrices: an unpriced shared-drafting setup is refused, every other shape passes" {
    const a = std.testing.allocator;
    const shared = [_]Cost{ .{ .width = 1, .ms = 2 }, .{ .width = 32, .ms = 4 } };
    const drafting: Model = .{ .exact_width = 32, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .batch_rows = 128 };
    var unpriced = try Config.init(a, drafting, 32, 15);
    defer unpriced.deinit(a);
    try std.testing.expectError(error.UnpricedSharedDrafts, unpriced.checkSharedPrices());
    var priced = try Config.init(a, .{ .exact_width = 32, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .batch_rows = 128, .shared_costs = &shared }, 32, 15);
    defer priced.deinit(a);
    try priced.checkSharedPrices();
    var timed_windows = try Config.init(a, .{ .exact_width = 32, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .batch_rows = 128, .window_costs = &shared }, 32, 15);
    defer timed_windows.deinit(a);
    try timed_windows.checkSharedPrices();
    var lone_only = try Config.init(a, .{ .exact_width = 32, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .batch_rows = 128, .shared_heads = false }, 32, 15);
    defer lone_only.deinit(a);
    try lone_only.checkSharedPrices();
    var copies_only = try Config.init(a, .{ .exact_width = 32, .hidden_rows = true, .batch_rows = 128 }, 32, 15);
    defer copies_only.deinit(a);
    try copies_only.checkSharedPrices();
    var no_sharing = try Config.init(a, .{ .exact_width = 32, .mtp = true, .speculate = true, .drafts = 4 }, 32, 15);
    defer no_sharing.deinit(a);
    try no_sharing.checkSharedPrices();
    var no_drafts = try Config.init(a, .{ .exact_width = 32, .mtp = true, .speculate = true, .drafts = 0, .hidden_rows = true, .batch_rows = 128 }, 32, 15);
    defer no_drafts.deinit(a);
    try no_drafts.checkSharedPrices();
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
