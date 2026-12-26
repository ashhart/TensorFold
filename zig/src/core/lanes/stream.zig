//! One stream (Python LaneStream) and the round loop's state for it (Python's dicts keyed by stream id).
const std = @import("std");
const grammar = @import("grammar.zig");
const draft_hint = @import("draft_hint.zig");
const shape = @import("shape.zig");
const plan_lanes = @import("plan_lanes.zig");
const Allocator = std.mem.Allocator;
const Proposer = @import("proposer.zig").Proposer;
const Reader = @import("recall.zig").Reader;
const Sampling = @import("sampling.zig").Sampling;
const Penalties = @import("sampling.zig").Penalties;
const State = @import("depth.zig").State;
const Row = @import("logprob.zig").Row;
const long_loop = @import("long_loop.zig");
pub const Reason = enum {
    none,
    stop,
    length,
    @"error",
    cancelled,
    pub fn name(r: Reason) []const u8 {
        return if (r == .none) "" else @tagName(r);
    }
};

pub const Mode = enum { pipe, drain, verify, exit };
pub const loop_max_period = long_loop.loop_max_period;
pub const loop_min_run = long_loop.loop_min_run;
pub const loop_warm_in = long_loop.loop_warm_in;
pub const answer_short_min_run = long_loop.answer_short_min_run;
pub const answer_warm_in = long_loop.answer_warm_in;
pub const answer_long_min_repeat = long_loop.answer_long_min_repeat;
pub fn loopCut(s: *const Stream, tokens: []const u32) ?usize {
    return long_loop.loopCut(s, tokens);
}
pub const detectLoop = long_loop.detectLoop;
pub const detectAnswerLoop = long_loop.detectAnswerLoop;

/// A stop-string check over the emitted tokens (the server's StopPolicy decodes their tail).
pub const StopCheck = struct {
    ptr: *anyopaque,
    check: *const fn (ptr: *anyopaque, emitted: []const u32) bool,
};

/// The host's answer to whether the stream's request was cancelled, asked between prompt chunks.
pub const CancelCheck = struct {
    ptr: *anyopaque,
    check: *const fn (ptr: *anyopaque) bool,
};

/// Per-stream speculative draft ceiling applied at final window assembly (test-only .forced tokens exempt).
pub const DraftBudget = struct {
    ctx: *anyopaque,
    max_drafts: *const fn (ctx: *anyopaque) u16,
    observe: *const fn (ctx: *anyopaque, proposed: u16, accepted: u16) void,
};

/// Immutable checkpoint provenance metadata stamped on a stream from the host model and KV layout.
pub const CheckpointMeta = struct {
    weight_revision_hash: [32]u8 = @splat(0),
    kv_layout_tag: u64 = 0,
    tenant_salt_hash: u64 = 0,
    reasoning_boundary_tag: u64 = 0,
    recurrent_only: bool = false,
    stamped: bool = false,
};

/// A kept prompt state to restore before prefill, and destinations for new states.
pub const Reuse = struct {
    saved: ?*anyopaque = null, // the backend's copy of the state after `at` prompt tokens (null: start at 0)
    at: u32 = 0,
    marks: []const u32 = &.{}, // ascending: the pass cuts a chunk at each and calls `hook` there
    hook: ?MarkHook = null,
    generation: u64 = 0, // prompt-cache request generation shared by prompt and reply-end keeps
    remote: bool = false, // built on another machine's prefix, pulled or kept (#1594 step 2b): not the engine's own
    pulled: bool = false, // pulled for this stream just now (a fresh remote prefix), not a kept remote state restored
    spliced: bool = false, // restored from a zero-RoPE KV-spliced prefix: descendant keeps stay non-shared
};

/// Called between prompt chunks, the pass standing at `at` (the GPU done with the chunk that ends there).
pub const MarkHook = struct {
    ptr: *anyopaque,
    at: *const fn (ptr: *anyopaque, s: *Stream, at: u32) void,
    interrupted: ?*const fn (ptr: *anyopaque, s: *Stream, at: u32) void = null,
};

/// Drafts the backend holds for the stream's next round; a tree keeps its tokens and parents on the host.
pub const Held = struct {
    count: u32,
    tokens: ?[]u32 = null,
    parents: ?[]i32 = null,
};

/// One image of a prompt: tower input (patches [gh * gw, width]) for the `tokens` placeholder rows from `at`.
pub const Image = struct {
    pixels: []const f32,
    gh: u32,
    gw: u32,
    at: u32,
    tokens: u32,
    /// Visible pixel height and width before padding, for towers with content-normalized positions.
    content_size: ?[2]u32 = null,
    hash: u64 = 0, // core/picture/identity.zig's: the bytes and the grid, as the prompt cache's key names the image
};

/// One audio clip of a prompt: 16 kHz mono samples for the `tokens` placeholder rows from `at`; `hash` keys the cache.
pub const Audio = struct { samples: []const f32, at: u32, tokens: u32, hash: u64 = 0 };

/// Request-local external BF16 KV/state splice and exact-state capture controls.
pub const ExternalSplice = struct {
    splice_path: []const u8 = "",
    capture_path: []const u8 = "",
    capture_begin: u32 = 0,
    capture_cnt: u32 = 0,
    capture_flags: u32 = 0,
};

pub const Spec = struct {
    id: []const u8,
    prompt: []const u32,
    embedding: ?@import("embedding.zig").Batch = null,
    readout: ?*const @import("readout.zig").Spec = null,
    max_new: u32,
    eos: []const u32 = &.{},
    sampling: ?Sampling = null,
    penalties: Penalties = .{}, // where the backend applies them (Backend.VTable.penalties)
    drafts: bool = true,
    proposer: ?Proposer = null,
    recall: ?*Reader = null, // copies and grafts from the record of earlier requests (lanes/recall.zig)
    stop_check: ?StopCheck = null,
    cancel_check: ?CancelCheck = null,
    yield_check: ?CancelCheck = null, // a background prompt pass: real work waits, so it keeps what it has and stops
    think_budget: u32 = 0,
    think_close: []const u32 = &.{},
    think_end: i64 = -1,
    think_prefix: []const u32 = &.{}, // the header a thought opens with (api.Request.think_prefix)
    think_open: ?bool = null, // null: open when a budget is set (the server's rule)
    answer_max: u32 = 0, // reply tokens after `think_end` at most, within `max_new` (0: `max_new` alone)
    loop_guard: bool = false,
    loop_stop: bool = false, // with loop_guard: finish where it fires instead of forcing the close
    chunks: []const u32 = &.{}, // where prefill chunks start after 0 (Python's PrefillPlan); empty: the backend's step
    message_starts: []const u32 = &.{}, // where each templated message begins (api.Request.message_starts); not a cut
    history_len: u32 = 0, // prompt prefix lengths a backend may keep for a later turn: the rendered history,
    shared_prefixes: []const u32 = &.{}, // then shared system blocks
    reuse: Reuse = .{},
    decide: ?u32 = null, // the prompt row where living lessons decide whether they act on the reply
    untaught: bool = false, // no learned neuron acts on its rows: the model as shipped (Request.untaught)
    logprobs: ?u8 = null, // the target's log probabilities for each committed token, with this many best tokens
    prompt_logprobs: ?u8 = null, // and for each prompt token after the first, with ranks (the prompt pass starts at 0)
    grammar: ?*grammar.Constraint = null, // structured output: the reply stays in it (the creator frees it)
    draft_hint: ?*draft_hint.Hint = null, // non-binding draft hint: proposes drafts without masking draws
    decode_spans: []const [2]u32 = &.{}, // prompt rows an earlier reply decoded (Request.decode_spans), for backends that keep their bits
    images: []const Image = &.{}, // in prompt order; the backend's tower fills their rows
    audios: []const Audio = &.{}, // in prompt order; the backend's audio encoder fills their rows
    key: []const u32 = &.{},
    cache_salt: ?u64 = null, // effective cache key and its exact optional salt
    memory_active: bool = false, // Folded Memory Weights v3 state injected as virtual prefix
    external_splice: ExternalSplice = .{},
};
pub const Stream = struct {
    embedding: ?@import("embedding.zig").Batch = null,
    readout: ?*const @import("readout.zig").Spec = null, // the request's; the backend writes its logits
    memory_active: bool = false,
    external_splice: ExternalSplice = .{},
    id: []const u8,
    prompt_len: usize,
    max_new: u32,
    eos: []const u32,
    sampling: ?Sampling,
    penalties: Penalties = .{},
    drafts: bool,
    proposer: ?Proposer,
    recall: ?*Reader,
    stop_check: ?StopCheck,
    cancel_check: ?CancelCheck,
    yield_check: ?CancelCheck,
    think_budget: u32,
    think_close: []const u32,
    think_end: i64,
    think_prefix: []const u32 = &.{},
    think_open: bool,
    initial_think_open: bool = false,
    answer_max: u32,
    answer_from: ?usize = null, // emitted() index after the first `think_end`: the answer starts there
    think_seen: bool = false, // the think block's length is in srpt's estimate of how long reasoning runs
    loop_guard: bool,
    loop_stop: bool = false,
    loop_period: ?u32 = null,
    answer_loop_period: ?u32 = null,
    long_loop: long_loop.Index = .{}, // the reasoning's runs, for passages repeated verbatim (long_loop.zig)
    answer_long_loop: long_loop.Index = .{}, // answer-phase runs after think_end (never trips on think->answer copy)
    chunks: []const u32,
    message_starts: []const u32,
    history_len: u32,
    shared_prefixes: []const u32,
    logprobs: ?u8 = null,
    grammar: ?*grammar.Constraint = null, // follows each committed token; its masks keep the draws inside it
    draft_hint: ?*draft_hint.Hint = null, // follows committed tokens; proposes drafts without masking
    draft_budget: ?DraftBudget = null,
    checkpoint_meta: CheckpointMeta = .{},
    problem: []const u8 = "", // why a stream finished with `error` (static text)
    rows: std.ArrayList(Row) = .empty, // with `logprobs`: one a token of emitted(), in order
    prompt_logprobs: ?u8 = null,
    prompt_rows: std.ArrayList(Row) = .empty, // with `prompt_logprobs`: one a prompt token after the first, in order
    prefill_widths: std.ArrayList(u32) = .empty, // completed target prompt passes, reported by an instrumented backend
    prefill_widths_failed: bool = false, // an allocation failure invalidates this observation without failing the reply
    reuse: Reuse = .{},
    decode_spans: []const [2]u32 = &.{},
    decide: ?u32 = null,
    untaught: bool = false,
    pocket_usage: ?@import("pocket_usage.zig").Masks = null,
    images: []const Image = &.{},
    audios: []const Audio = &.{},
    key: []const u32 = &.{},
    cache_salt: ?u64 = null,
    scope: u64 = 0, // the handover scope whose own store keeps its states (Request.scope; 0: the shared cache)
    cached: u32 = 0, // prompt tokens the backend restored from `reuse` (its prompt pass started there)
    rebuilt: ?u32 = null, // a restored stream's pass re-ran the kept rows from here: a fresh_only drafter's taps
    cache_why: ?@import("why.zig").Why = null, // the backend's account of why it resumed no deeper (#3686)
    fill_at: std.atomic.Value(u32) = .init(0), // prompt tokens the pass has prefilled; the engine thread writes
    fed: u32 = 0, // the pass's replay frontier: rows its forward has computed (0: none reported; a drafter reads fill_at)
    reuse_failed: bool = false, // the backend's restore of `reuse` failed: it prefilled from 0
    reuse_error: ?anyerror = null, // the rejected restore's reason, logged once when its cache borrow is reported
    context: std.ArrayList(u32) = .empty,
    pending: ?u32 = null,
    force: std.ArrayList(u32) = .empty,
    cache_len: u64 = 0,
    finished: bool = false,
    reason: Reason = .none,
    rounds: u64 = 0,
    root_copy_miss: bool = false, // one neural round follows a rejected root copy
    cost_probe_after: u64 = 8, // completed rounds before the next calibration trial is owed
    cost_probe_spacing: u64 = 8, // the latest trial interval, including its expected repayment bound
    cost_probes: [129]@import("lone_costs.zig").Cooldown = @splat(.{}), // per-width losing-trial retry deadlines
    cost_probe_trial: ?@import("lone_costs.zig").Trial = null, // priced selection, consumed only by its completed width
    shared_round: bool = false, // a round beside another stream: its times are not this stream's alone
    settle_step: bool = false, // the lane host bills this prompt step's time to decoders: end it on the device
    prices_seeded: bool = false, // its own prices started from the engine's kept calibration
    lone_cold: u32 = 0, // a lone tree's band had no kept calibration: its prior nodes, drawn until the stream ends
    copy_landed: [2]f64 = .{ -1, -1 }, // a lone context copy's rows that landed, decayed, by short and long match (-1: unprimed)
    copy_broke: [2]f64 = .{ 0, 0 }, // and its chains that broke before their end: their ratio is a copied row's landing rate
    copied_landed: [2]f64 = .{ -1, -1 }, // a copy window's rows that landed, decayed, by source: context, Recall (-1: unprimed)
    copied_broke: [2]f64 = .{ 0, 0 }, // and its copies that broke before their end
    drafted: u64 = 0,
    accepted: u64 = 0,
    branch_rows: u64 = 0, // suffix-match branch rows verified (lanes/fill.zig)
    branch_accepted: u64 = 0, // of those, rows on the accepted path
    graft_hit: f64 = 1, // recent share of grafted rows kept; a read of the chain that grafted none counts as a miss
    recall_hit: f64 = 1, // the same for rows Recall's candidates grafted, kept apart
    odds: ?shape.Odds = null, // how often the target took the head's rank-r lane at each depth (head trees)
    lanes: ?shape.Shape = null, // the shape of the held tree drafts
    landed: [shape.max_depth][shape.ranks][2]u32 = @splat(@splat(.{ 0, 0 })), // tree lanes verified and taken
    picks: [plan_lanes.sizes.len + 1]u32 = @splat(0), // the planner's picks: each tree size, then chain + grafts
    graft_room: ?u32 = null, // grafted rows the planner left this round's window (null: no planner)
    held_levels: u32 = 0, // head levels drafted for the held window
    round_over: ?f64 = null, // the stream's round time beyond its window and head levels (ms, recent): chains
    tree_over: ?f64 = null, // and trees
    measured: [plan_lanes.sizes.len + 1]plan_lanes.Measured = @splat(.{}), // each pick's round times past its table price
    priced: ?struct { choice: usize, ms: f64 } = null, // the pick that shaped the held window, at its table price
    min_rows: u32 = 0,
    grammar_time: @import("grammar_time.zig").Sum = .{},
    grammar_round: @import("grammar_time.zig").Round = .{},
    gpu_seconds: ?f64 = null, // a timed backend's passes this stream ran in; null: untimed
    paused: bool = false,
    depth: ?State = null,
    entropy_gov: ?@import("entropy_depth.zig").Governor = null,
    adjusted_estimates: u64 = 0, // depth forecasts of round states already dropped (adjustedEstimates adds live)
    mode: ?Mode = null,
    next: ?Held = null,
    inflight: ?u64 = null,
    served: ?u64 = null,
    proposal_depth: ?u32 = null, // null: legacy; otherwise the last routed request, zero until it succeeds
    granted: ?u32 = null,
    grant_short: bool = false, // the last grant verified fewer drafts than the stream held
    grant_gain: ?f64 = null, // the drafts its last grant expected to keep (the chances it was priced by)
    draft_chances: std.ArrayList(f64) = .empty, // last full head prices, retained through zero-row rounds
    draft_chances_cut: ?usize = null, // first chance a cut left unknown (null: measured); a chances hook marks it
    copy_width: ?u32 = null,
    pub fn init(gpa: Allocator, spec: Spec) !Stream {
        const init_think_open = spec.think_open orelse (spec.think_budget > 0 or (spec.loop_guard and spec.think_end >= 0));
        var s: Stream = .{
            .id = spec.id,
            .prompt_len = spec.prompt.len,
            .embedding = spec.embedding,
            .readout = spec.readout,
            .max_new = spec.max_new,
            .eos = spec.eos,
            .sampling = spec.sampling,
            .penalties = spec.penalties,
            .drafts = spec.drafts,
            .proposer = if (spec.drafts) spec.proposer else null,
            .recall = if (spec.drafts) spec.recall else null,
            .stop_check = spec.stop_check,
            .cancel_check = spec.cancel_check,
            .yield_check = spec.yield_check,
            .think_budget = spec.think_budget,
            .think_close = spec.think_close,
            .think_end = spec.think_end,
            .think_prefix = spec.think_prefix,
            .think_open = init_think_open,
            .initial_think_open = init_think_open,
            .answer_max = spec.answer_max,
            .loop_guard = spec.loop_guard,
            .loop_stop = spec.loop_stop,
            .chunks = spec.chunks,
            .message_starts = spec.message_starts,
            .history_len = spec.history_len,
            .shared_prefixes = spec.shared_prefixes,
            .reuse = spec.reuse,
            .fill_at = .init(if (spec.reuse.saved != null) spec.reuse.at else 0), // a kept prefix is filled from the start
            .decide = spec.decide,
            .untaught = spec.untaught,
            .logprobs = spec.logprobs,
            .prompt_logprobs = spec.prompt_logprobs,
            .grammar = spec.grammar,
            .draft_hint = if (spec.drafts) spec.draft_hint else null,
            .decode_spans = spec.decode_spans,
            .images = spec.images,
            .audios = spec.audios,
            .key = spec.key,
            .cache_salt = spec.cache_salt,
            .memory_active = spec.memory_active,
            .external_splice = spec.external_splice,
        };
        // under a grammar a forced close ends at the think end: the grammar takes the reply from the next token
        if (spec.grammar) |g| if (g.after) |end| if (std.mem.indexOfScalar(u32, s.think_close, end)) |at| {
            s.think_close = s.think_close[0 .. at + 1];
        };
        // grammar_budget counts the reply's tokens against the limits budgetLeft reads
        if (spec.grammar) |g| if (g.budget) |*b| {
            b.* = .{ .max_new = spec.max_new, .answer_max = spec.answer_max, .think_end = spec.think_end };
        };
        try s.context.appendSlice(gpa, spec.prompt);
        return s;
    }

    pub fn deinit(s: *Stream, gpa: Allocator) void {
        s.context.deinit(gpa);
        s.rows.deinit(gpa);
        s.prompt_rows.deinit(gpa);
        s.prefill_widths.deinit(gpa);
        s.force.deinit(gpa);
        s.long_loop.deinit(gpa);
        s.answer_long_loop.deinit(gpa);
        s.dropRoundState(gpa);
    }

    /// Feed a target concentration signal directly into this stream's entropy draft-depth governor.
    pub fn observeEntropy(s: *Stream, sig: @import("entropy_depth.zig").Signal) u32 {
        const ed = @import("entropy_depth.zig");
        if (s.entropy_gov == null) s.entropy_gov = ed.Governor.init(1, 8, 2, .{});
        return s.entropy_gov.?.observe(sig);
    }

    /// #8034: TF_ADAPTIVE_DEPTH's adjusted depth estimates over the stream's life, its dropped round states' too.
    pub fn adjustedEstimates(s: *const Stream) u64 {
        return s.adjusted_estimates + if (s.depth) |d| d.adjusted else 0;
    }

    /// Forget the round loop's state (Python `_release_stream_state`).
    pub fn dropRoundState(s: *Stream, gpa: Allocator) void {
        s.adjusted_estimates = s.adjustedEstimates();
        if (s.depth) |*d| d.deinit(gpa);
        s.dropHeld(gpa);
        s.depth = null;
        if (s.entropy_gov) |*g| g.reset();
        s.mode = null;
        s.inflight = null;
        s.served = null;
        s.granted = null;
        s.grant_short = false;
        s.grant_gain = null;
        s.draft_chances.deinit(gpa);
        s.draft_chances = .empty;
        s.draft_chances_cut = null;
        s.copy_width = null;
        s.proposal_depth = null;
    }

    pub fn dropHeld(s: *Stream, gpa: Allocator) void {
        if (s.next) |h| {
            if (h.tokens) |t| gpa.free(t);
            if (h.parents) |p| gpa.free(p);
        }
        s.next = null;
        if (s.lanes) |l| l.deinit(gpa);
        s.lanes = null;
    }

    pub fn prompt(s: *const Stream) []const u32 {
        return s.context.items[0..s.prompt_len];
    }

    /// A stream whose answer is a function of its prompt rows alone (an embedding or a readout): no token is drawn.
    pub fn promptOnly(s: *const Stream) bool {
        return s.embedding != null or s.readout != null;
    }

    pub fn emitted(s: *const Stream) []const u32 {
        return s.context.items[s.prompt_len..];
    }

    /// A timed pass this stream ran in, counted whole toward its reply's `gpu_seconds`.
    pub fn chargeGpu(s: *Stream, seconds: f64) void {
        s.gpu_seconds = (s.gpu_seconds orelse 0) + seconds;
    }

    /// A long cycle ending at the last committed token (the runs before it indexed), then that token's run indexed.
    fn longCycle(s: *Stream) ?u32 {
        const e = s.emitted();
        const period = s.long_loop.cycleAt(e, &.{}, e.len);
        s.long_loop.addAssumeCapacity(e);
        return period;
    }

    /// A long cycle ending at the last committed answer-phase token (indexed strictly within the answer slice).
    fn answerLongCycle(s: *Stream, answer_emitted: []const u32) ?u32 {
        const period = s.answer_long_loop.cycleAtMin(answer_emitted, &.{}, answer_emitted.len, long_loop.answer_long_min_repeat);
        s.answer_long_loop.addAssumeCapacity(answer_emitted);
        return period;
    }

    /// Tokens the reply may still add: within `max_new`, and after the think block within `answer_max` (`commit` cuts).
    pub fn budgetLeft(s: *const Stream) i64 {
        const left = @as(i64, s.max_new) - @as(i64, @intCast(s.emitted().len));
        const at = s.answer_from orelse return left;
        if (s.answer_max == 0) return left;
        return @min(left, @as(i64, s.answer_max) - @as(i64, @intCast(s.emitted().len - at)));
    }

    /// Whether the request was cancelled (false with no hook); a prompt pass asks before each chunk.
    pub fn isCancelled(s: *const Stream) bool {
        const c = s.cancel_check orelse return false;
        return c.check(c.ptr);
    }

    /// Keep a completed, resumable prompt prefix before cancellation releases the backend's state.
    pub fn keepInterruptedPrefill(s: *Stream, at: u32) void {
        if (at <= s.cached or at >= s.prompt_len) return;
        if (s.reuse.hook) |hook| (hook.interrupted orelse hook.at)(hook.ptr, s, at);
    }

    /// Whether a background prompt pass should step aside now (false with no hook); asked before each chunk.
    pub fn yields(s: *const Stream) bool {
        const c = s.yield_check orelse return false;
        return c.check(c.ptr);
    }

    fn budgetActive(s: *const Stream) bool {
        return s.think_open and s.think_budget > 0 and s.think_close.len > 0;
    }

    /// The index the thinking budget replaces with `think_close[0]`, or null if the block closed first.
    pub fn thinkCut(s: *const Stream, tokens: anytype) ?usize {
        if (!s.budgetActive()) return null;
        const done = s.emitted().len;
        for (tokens, 0..) |t, i| {
            if (done + i < s.think_prefix.len) {
                if (long_loop.prefixMiss(s.think_prefix, done + i, t)) return null;
                continue;
            }
            if (done + i + 1 >= s.think_prefix.len +| s.think_budget) return i;
            if (@as(i64, t) == s.think_end) return null;
        }
        return null;
    }

    /// The thinking budget's cut falls within the next `rows` tokens.
    pub fn budgetWithin(s: *const Stream, rows: usize) bool {
        return s.budgetActive() and s.emitted().len + rows >= s.think_prefix.len +| s.think_budget;
    }

    /// Python `think_cut([-1]) == 0`: the next position is the budget's cut.
    pub fn cutsNext(s: *const Stream) bool {
        return s.budgetActive() and s.emitted().len + 1 >= s.think_prefix.len +| s.think_budget;
    }

    /// Begin the thinking budget's close: its first token now, the rest forced after it.
    pub fn startClose(s: *Stream, gpa: Allocator) !u32 {
        try s.force.ensureTotalCapacity(gpa, s.think_close.len - 1);
        s.think_open = false;
        s.force.clearRetainingCapacity();
        s.force.appendSliceAssumeCapacity(s.think_close[1..]);
        return s.think_close[0];
    }

    /// Tokens a round may commit before the length limit or the thinking budget's cut.
    pub fn draftRoom(s: *const Stream) i64 {
        var room = s.budgetLeft();
        const cut: i64 = @intCast(s.think_prefix.len +| s.think_budget);
        if (s.budgetActive()) room = @min(room, cut - @as(i64, @intCast(s.emitted().len)));
        return room;
    }

    pub fn isEos(s: *const Stream, token: u32) bool {
        return std.mem.indexOfScalar(u32, s.eos, token) != null;
    }

    /// Each held tree lane whose parent row the round reached: the target took it or not (its depth and rank).
    pub fn observeLanes(s: *Stream, l: *const shape.Shape, path: []const u32) void {
        var on: [256]bool = @splat(false);
        for (path) |r| if (r < on.len) {
            on[r] = true;
        };
        for (l.parents, l.depths, l.ranks, 0..) |par, d, r, i| {
            const parent_row: usize = if (par < 0) 0 else 1 + @as(usize, @intCast(par));
            if (!on[parent_row]) continue;
            const took = on[1 + i];
            s.odds.?.observe(d, r, took);
            if (d < shape.max_depth and r < shape.ranks) {
                s.landed[d][r][0] += 1;
                s.landed[d][r][1] += @intFromBool(took);
            }
        }
    }

    /// Append tokens, and with `logprobs` their rows, until the stream finishes; how many landed.
    pub fn commit(s: *Stream, gpa: Allocator, tokens: []const u32, rows: []const Row) !usize {
        if (rows.len != if (s.logprobs != null) tokens.len else 0) return error.LogprobRowsMismatch;
        if (s.finished or tokens.len == 0) return 0;
        try s.context.ensureUnusedCapacity(gpa, tokens.len);
        if (rows.len > 0) try s.rows.ensureUnusedCapacity(gpa, rows.len);
        try long_loop.reserveBatch(s, gpa, tokens);
        var landed: usize = 0;
        for (tokens, 0..) |t, i| {
            if (s.finished) break;
            if (s.grammar) |g| {
                if (!try g.follow(t)) {
                    s.finished = true;
                    s.reason = .@"error";
                    s.problem = "the reply's grammar rejected a chosen token";
                    break;
                }
            }
            s.context.appendAssumeCapacity(t);
            if (s.draft_hint) |h| h.follow(t);
            if (rows.len > 0) s.rows.appendAssumeCapacity(rows[i]);
            landed += 1;
            if (@as(i64, t) == s.think_end) {
                s.think_open = false;
                if (s.answer_from == null) {
                    s.answer_from = s.emitted().len;
                    s.answer_long_loop.reset();
                }
            }
            if (long_loop.prefixMiss(s.think_prefix, s.emitted().len - 1, t)) {
                s.think_open = false;
                if (s.answer_from == null) s.answer_from = 0;
            }
            if (s.grammar) |g| {
                if (g.finished() and !s.isEos(t)) { // the grammar's stop token ends the reply (eos ignored or not)
                    s.finished = true;
                    s.reason = .stop;
                    break;
                }
            }
            const think_guarded = s.loop_guard and s.think_open and s.think_end >= 0 and s.loop_period == null;
            const think_fire = if (think_guarded) detectLoop(s.emitted()) orelse s.longCycle() else null;
            const ans_guarded = s.loop_guard and !s.think_open and long_loop.guardAnswer(s) and @as(i64, t) != s.think_end;
            const ans_fire = if (ans_guarded) blk: {
                const ans_start = s.answer_from orelse 0;
                if (s.emitted().len <= ans_start) break :blk null;
                const ans = s.emitted()[ans_start..];
                break :blk detectAnswerLoop(ans) orelse s.answerLongCycle(ans);
            } else null;
            if (s.isEos(t) or s.stopped()) {
                s.finished = true;
                s.reason = .stop;
            } else if (think_fire) |period| {
                s.loop_period = period;
                if (s.budgetLeft() <= 0) {
                    s.finished = true;
                    s.reason = .length;
                } else if (s.think_close.len == 0 or s.loop_stop) {
                    s.finished = true;
                    s.reason = .stop;
                } else {
                    s.think_open = false;
                    s.force.clearRetainingCapacity();
                    s.force.appendSliceAssumeCapacity(s.think_close);
                }
                break;
            } else if (ans_fire) |period| {
                s.answer_loop_period = period;
                if (s.loop_period == null) s.loop_period = period;
                s.finished = true;
                s.reason = if (s.budgetLeft() <= 0) .length else .stop;
                break;
            } else if (s.budgetLeft() <= 0) {
                s.finished = true;
                s.reason = .length;
            }
        }
        return landed;
    }

    fn stopped(s: *const Stream) bool {
        const c = s.stop_check orelse return false;
        return c.check(c.ptr, s.emitted());
    }

    pub fn popForce(s: *Stream) ?u32 {
        if (s.force.items.len == 0) return null;
        return s.force.orderedRemove(0);
    }
};

test {
    _ = @import("commit_storage_test.zig");
    _ = @import("stream_test.zig");
}
