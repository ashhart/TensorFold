//! Backend operations for shared rounds; drawn tokens remain on the GPU behind handles.
const std = @import("std");
const Stream = @import("stream.zig").Stream;
const Shape = @import("shape.zig").Shape;
const Held = @import("stream.zig").Held;
const Row = @import("logprob.zig").Row;

/// A token to feed: one the backend drew and holds (a handle), or a host value (forced or pending).
pub const Feed = union(enum) { handle: u64, value: u32 };

/// One stream's verify window: its pending row, then its drafts, each row drawn at its own keyed position.
pub const Window = struct {
    stream: *Stream,
    pending: u32,
    held: u32, // rows after the pending one taken from the drafts the backend holds for the stream
    tokens: []const u32, // drafts known on the host (forced, copied, tree); empty when held > 0
    parents: ?[]const i32, // each row's parent row (row 0: -1) for a tree; null for a chain
    positions: []const u64, // the absolute position each row's draw is keyed at
    early: bool = false, // also draft each row's first head draft behind the verify (speculate_early)
    masks: []const u32 = &.{}, // structured output: each row's allowed-token bits (rows x words, lanes/grammar.zig); empty: none

    pub fn rows(w: Window) usize {
        return 1 + @as(usize, w.held) + w.tokens.len;
    }
};

/// A drafted level's best tokens by the head (the first is the held draft) and the head's probability for each.
pub const Alternative = struct { tokens: [4]u32, probs: [4]f64 };

/// A window's results: each row's drawn token, the held drafts the forward verified, and logprob rows when asked.
pub const Verified = struct { sampled: []u32, drafts: []u32, rows: []Row = &.{} };

/// Tapped cache rows for a drafter: the prompt's until the first verify, then each verify's kept rows until the next.
pub const Features = struct {
    pub const Space = enum { host, device };
    pub const Dtype = enum { bf16, f16, f32, u32 };
    pub const Fence = union(enum) { none, cuda_event: u64, metal_event: u64 };
    /// A short-lived normalized row view; keep its bytes valid until reads are queued on the same ordered stream.
    pub const Normalized = struct {
        buffer: u64,
        byte_offset: u64 = 0,
        start: u64,
        rows: u32,
        row_bytes: u32,
    };
    buffer: u64, // a host pointer, or a device pointer on `device`
    offset: u64 = 0, // bytes into `buffer` where the first row starts
    rows: u32, // packed rows, row-major
    row_bytes: u32, // a row is the drafter's taps in its `taps` order, each the hidden width of `dtype`
    space: Space,
    device: i32 = 0, // the drafter must run on this device
    dtype: Dtype,
    ready: Fence = .none, // .none: written; else the fence to wait on before reading, kind naming the backend
    normalized: ?Normalized = null, // optional already-normalized view of some or all rows in this request
};

/// Takes a prompt chunk's tapped rows, the first at position `start`, while they are still held.
pub const FeatureSink = struct {
    ptr: *anyopaque,
    take: *const fn (ptr: *anyopaque, s: *Stream, f: Features, start: u64) anyerror!void,
};

/// Absorb a stream's kept rows into its draft head and hold `depth` drafts for its next round.
pub const DraftRequest = struct {
    stream: *Stream,
    follow: []const u32, // the token after each kept row (the last is the stream's pending token)
    first: ?Feed = null, // the prompt's first token when it is still on the device (follow is then empty)
    rows: ?[]const u32, // the kept rows of the last verify; null: the prompt's last row
    start: u64, // the cache length the last verify started from
    position: u64, // where the first draft lands (the new cache length + 1)
    depth: u32, // drafts to hold (0: absorb only)
    early: bool = false, // settle the drafts the verify began (speculate_early) instead of drafting late
    lanes: ?*const Shape = null, // a tree of drafts to hold, each lane its parent's rank-r head token (depth unused)
    plan: ?*const @import("proposal_head.zig").Plan = null,
    ranks: bool = false, // also keep each chained level's best tokens (alternatives(), for grafts)
    early_flush: bool = false, // held draft flushed by Engine.settle or shared_round.open before its next lone round
    pub fn heldDepth(r: DraftRequest, b: Backend) u32 {
        return if (b.proposals()) r.stream.proposal_depth orelse r.depth else r.depth;
    }
};

/// Free and total page counts in a paged KV pool for preemption decisions.
pub const PoolStats = struct { free_pages: u32, total_pages: u32 };

/// An opaque evicted lane snapshot paired with its SHA-256 content digest and page count.
pub const SwapHandle = struct { ptr: *anyopaque, digest: [32]u8, pages: u32 };

pub const Committed = struct { ptr: *anyopaque, call: *const fn (*anyopaque) void };
pub const RoundObserver = struct {
    ptr: *anyopaque,
    done: *const fn (*anyopaque, []const []const u32) void,
    begin: ?*const fn (*anyopaque, []const *Stream) void = null,
    abort: ?*const fn (*anyopaque) void = null,
    publish: ?*const fn (*anyopaque, bool) void = null,
    committed: ?*const fn (*anyopaque, *Stream, []const u8, usize, []const u32, []const u32) void = null,
};

pub const Backend = struct {
    proposal_head: ?*const @import("proposal_head.zig").Service = null,
    round_observer: ?RoundObserver = null,
    first_before_draft: bool = false,
    /// A single-slot target lets its asynchronous keep progress between host steps before drafting again.
    defer_lone_draft: bool = false,
    /// Commit a fully accepted lone chain; Inkling 2 Mini needs this transaction commit.
    keep_full_lone: bool = false,
    /// Every draw (first, queue and verify rows) takes `Stream.penalties` from the reply's tokens; wrappers copy it.
    penalties: bool = false,
    /// Prompt fill gives the same tokens at any chunk cut, so --decode-share may cap its chunk rows; wrappers copy it.
    chunk_invariant: bool = false,
    /// Whether image requests may run a background warm prefill; wrappers preserve the target policy.
    warm_images: bool = true,
    /// Shared rounds in flight at once (k) with `verify_issue` and `verify_complete`; 1 runs one round at a time.
    rounds_in_flight: u32 = 1,
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// After prompt work, synchronously write full-width vectors into the caller's host output before release.
        embedding: ?*const fn (*anyopaque, *Stream, []f32) anyerror!void = null,
        /// After a readout's prompt work, write its BF16 logits into the request's slice; its state goes at release.
        readout_finish: ?*const fn (*anyopaque, *Stream, []u16) anyerror!void = null,
        /// Prefill the stream's prompt into its caches (and its draft head's).
        prefill: *const fn (ptr: *anyopaque, s: *Stream) anyerror!void,
        /// One prompt-pass chunk of at most `max_rows` rows when capped (0: uncapped); null: the pass runs whole.
        prefill_step: ?*const fn (ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool = null,
        /// Image prompts finish in one step; a drafter uses prefill_features to receive their taps as they are filled.
        prefill_whole_images: bool = false,
        /// Keep a cancelled partial prompt before release, between prefill_step calls; no prompt work may run.
        cancel_prefill: ?*const fn (ptr: *anyopaque, s: *Stream) anyerror!void = null,
        /// Several prompts in one pass, each as after `prefill`; false or an error leaves none prefilled.
        prefill_many: ?*const fn (ptr: *anyopaque, ss: []const *Stream) anyerror!bool = null,
        /// Prompts of at most this many tokens prefill_many takes while prompts otherwise fill by chunks (0: none).
        many_rows: u32 = 0,
        /// Streams one prefill_many pass takes at most (0: all it is given; past its own limit it says false).
        many_streams: u32 = 0,
        /// prefill_many also takes prompts resuming a kept state (TF_GLM_MULTI_FILL); false: they fill by chunks.
        many_resumed: bool = false,
        /// Streams one prefill_many call takes at most, the rest left queued for the next (0: max_together).
        many_max: u8 = 0,
        /// Draw the first token from the prompt's last row at `position`; a handle to it.
        first: *const fn (ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64,
        /// Feed one token and queue the draw of the next at `position` (a one-token round); a handle to it.
        queue: *const fn (ptr: *anyopaque, s: *Stream, feed: Feed, position: u64) anyerror!u64,
        /// The value of a drawn token (waits for the GPU).
        read: *const fn (ptr: *anyopaque, handle: u64) anyerror!u32,
        /// One forward over every window, each row drawn with its stream's sampling at its position.
        verify: *const fn (ptr: *anyopaque, windows: []const Window, out: []Verified) anyerror!void,
        /// `verify` in two halves, both or neither (stage_rounds.zig): issue starts one, `rounds_in_flight` at most.
        verify_issue: ?*const fn (ptr: *anyopaque, windows: []const Window) anyerror!void = null,
        /// The oldest issued verify (these windows) finished into `out`; other rounds' calls may come in between.
        verify_complete: ?*const fn (ptr: *anyopaque, windows: []const Window, out: []Verified) anyerror!void = null,
        /// Before a verify: false when the stream's caches find no memory for `w`'s rows; it ends with `length`.
        grow: ?*const fn (ptr: *anyopaque, w: Window) bool = null,
        /// Roll each stream's caches back to its kept rows (a prefix count, or a tree's path).
        keep: *const fn (ptr: *anyopaque, windows: []const Window, paths: []const []const u32) anyerror!void,
        /// Absorb kept rows and hold drafts for the next round (one batch for a shared round).
        draft: *const fn (ptr: *anyopaque, requests: []const DraftRequest) anyerror!void,
        /// True when a lone stream's pass for `r` runs already: `draft` may then wait for the next round or other work.
        draft_begun: ?*const fn (ptr: *anyopaque, r: DraftRequest, timed: bool) anyerror!bool = null,
        /// Optional predicate: whether a shared round's keep may overlap before draft (null: keep after draft).
        keep_before_draft: ?*const fn (ptr: *anyopaque, windows: []const Window, paths: []const []const u32) bool = null,
        draft_capacity: ?*const fn (*anyopaque, *Stream) u32 = null, // current per-stream proposal capacity
        proposal_draft: ?*const fn (*anyopaque, []const DraftRequest) anyerror!void = null,
        clear_proposals: ?*const fn (*anyopaque, *Stream) void = null,
        /// Undo an early speculation whose round was cut (the drafts come from a late request instead).
        unspeculate: ?*const fn (ptr: *anyopaque, s: *Stream) anyerror!void = null,
        /// Each held draft's chance, or false; also marks s.draft_chances_cut at the first unmeasured chance.
        probabilities: ?*const fn (ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool = null,
        /// A tree head's held drafts as host tokens and parents (gpa-owned), read where Python reads them.
        tree: ?*const fn (ptr: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?Held = null,
        /// The head's best tokens and probabilities at each level it drafted for the stream (waits for the drafts).
        alternatives: ?*const fn (ptr: *anyopaque, s: *Stream, out: []Alternative) anyerror!usize = null,
        /// The drafter's layers, told once before any forward so the target keeps only those (null: built with them).
        prepare_features: ?*const fn (ptr: *anyopaque, taps: []const u32) anyerror!void = null,
        /// Cache rows [start, start + count) of the prepared taps, within what `Features` says is held (null: none).
        features: ?*const fn (ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!Features = null,
        /// The first prompt position whose taps the target keeps for the stream's first draft, past its last chunk's.
        prompt_held: ?*const fn (ptr: *anyopaque, s: *Stream) ?u64 = null,
        /// The prompt pass handing `sink` each chunk's tapped rows as it makes them (null: features() after the pass).
        prefill_features: ?*const fn (ptr: *anyopaque, s: *Stream, taps: []const u32, sink: FeatureSink) anyerror!void = null,
        /// Like `prefill_many`, handing `sink` each chunk's tapped rows per stream as they are computed.
        prefill_many_features: ?*const fn (ptr: *anyopaque, ss: []const *Stream, taps: []const u32, sink: FeatureSink) anyerror!bool = null,
        /// The first token's logprob row (the prompt's last row) for a stream with `logprobs`; null: not given.
        first_row: ?*const fn (ptr: *anyopaque, s: *Stream) anyerror!Row = null,
        /// One logit per label at the row after `prompt` and, when `mass`, the vocabulary's logsumexp (decisions).
        score: ?*const fn (ptr: *anyopaque, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) anyerror!f64 = null,
        /// Each branch's label logits at trunk ++ branch's last row (Engine.decide); Refused names its `problem`.
        decide: ?*const fn (ptr: *anyopaque, trunk: []const u32, branches: []const []const u32, counts: []const usize, labels: []const u32, logits: []f64, problem: *[]const u8) anyerror!void = null,
        /// `first` with the first token drawn among `mask`'s allowed tokens (structured output).
        first_masked: ?*const fn (ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 = null,
        /// The stream's held drafts as host tokens in window order, waiting for the draft (a grammar walks them).
        held: ?*const fn (ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void = null,
        /// `prefill` fills `Stream.prompt_rows` for a stream with `prompt_logprobs` (it then starts from 0).
        prompt_rows: bool = false,
        /// The backend stores `Stream.fill_at` as its pass runs: the status reader may count its fill totals.
        reports_fill: bool = false,
        /// The stream left the rounds: free its caches and held drafts.
        release: *const fn (ptr: *anyopaque, s: *Stream) void,
        /// A prompt in pieces between rounds (`Rounds`) instead of `prefill`: begin, pieces, finish; null: whole only.
        begin: ?*const fn (ptr: *anyopaque, s: *Stream) anyerror!Begun = null,
        piece: ?*const fn (ptr: *anyopaque, s: *Stream, start: u64, end: u64, save: bool) anyerror!void = null,
        finish: ?*const fn (ptr: *anyopaque, s: *Stream) anyerror!void = null,
        /// `finish` minus the last row (Config.join_tail): true when that token is left for the first round.
        join: ?*const fn (ptr: *anyopaque, s: *Stream) anyerror!bool = null,
        /// A round's pieces in one call (Config.piece_runs), maybe one forward; a failure fails them all.
        pieces: ?*const fn (ptr: *anyopaque, list: []const Piece) anyerror!void = null,
        /// Before a round's `finish` / `join` calls (Config.replay_runs): their shared work in one go.
        finals: ?*const fn (ptr: *anyopaque, streams: []const *Stream) anyerror!void = null,
        /// Free and total pages in the KV page pool (null: preemption disabled).
        pool_stats: ?*const fn (ptr: *anyopaque) PoolStats = null,
        /// Pages currently held on device by `s` (null: preemption disabled).
        stream_pages: ?*const fn (ptr: *anyopaque, s: *Stream) u32 = null,
        /// Export `s`'s KV and recurrent state with a SHA-256 digest and free its device pages.
        evict_lane: ?*const fn (ptr: *anyopaque, s: *Stream) anyerror!SwapHandle = null,
        /// Verify `swap.digest` and restore `s` onto device pages (consumes `swap` on success; caller drops on error).
        restore_lane: ?*const fn (ptr: *anyopaque, s: *Stream, swap: SwapHandle) anyerror!void = null,
        /// Free an unconsumed swap handle (cancelled stream, failed restore, or engine shutdown).
        drop_swap: ?*const fn (ptr: *anyopaque, swap: SwapHandle) void = null,
    };

    /// One stream's prompt rows [start, end) of a round (`save`: the prompt's snapshot right after them).
    pub const Piece = struct { stream: *Stream, start: u64, end: u64, save: bool };

    /// `begin`'s outcome: restored prefix tokens, damaged (saved entry failed), `why` its miss account (#3686).
    pub const Begun = struct { cached: u64 = 0, damaged: bool = false, why: ?@import("why.zig").Why = null };

    pub fn canPreempt(b: Backend) bool {
        return b.vtable.pool_stats != null and b.vtable.stream_pages != null and
            b.vtable.evict_lane != null and b.vtable.restore_lane != null and b.vtable.drop_swap != null;
    }

    /// k with the verify pair, else 0; refused by name: half a pair, k = 0, a grow or preemption hook (moves a flier).
    pub fn stageRounds(b: Backend) !u32 {
        const issue = b.vtable.verify_issue != null;
        if (issue != (b.vtable.verify_complete != null)) return error.StageVerifyHalf;
        if (!issue) return 0;
        if (b.rounds_in_flight == 0) return error.StageVerifyDepth;
        if (b.vtable.grow != null or b.canPreempt()) return error.StageVerifyGrow;
        if (comptime @import("profile").round_attribution.enabled) if (b.rounds_in_flight > 1) return error.StageVerifyAttribution;
        return b.rounds_in_flight;
    }

    pub fn pieces(b: Backend) bool {
        return b.vtable.begin != null and b.vtable.piece != null and b.vtable.finish != null;
    }

    pub fn prefill(b: Backend, s: *Stream) !void {
        return b.vtable.prefill(b.ptr, s);
    }
    pub fn first(b: Backend, s: *Stream, position: u64) !u64 {
        return b.vtable.first(b.ptr, s, position);
    }
    pub fn queue(b: Backend, s: *Stream, feed: Feed, position: u64) !u64 {
        return b.vtable.queue(b.ptr, s, feed, position);
    }
    pub fn read(b: Backend, handle: u64) !u32 {
        return b.vtable.read(b.ptr, handle);
    }
    pub fn verify(b: Backend, windows: []const Window, out: []Verified) !void {
        return b.vtable.verify(b.ptr, windows, out);
    }
    pub fn keep(b: Backend, windows: []const Window, paths: []const []const u32) !void {
        return b.vtable.keep(b.ptr, windows, paths);
    }
    pub fn observed(b: Backend, paths: []const []const u32) void {
        if (b.round_observer) |observer| observer.done(observer.ptr, paths);
    }
    pub fn proposals(b: Backend) bool {
        return if (b.proposal_head) |service| service.mode != .legacy else false;
    }
    pub fn draft(b: Backend, requests: []const DraftRequest) !void {
        if (b.proposals()) return error.ProposalWorkspaceRequired;
        return b.vtable.draft(b.ptr, requests);
    }
    /// Opt-in routing borrows round storage; the legacy callback receives the original requests unchanged.
    pub fn draftIn(b: Backend, arena: std.mem.Allocator, requests: []const DraftRequest) !void {
        if (!b.proposals()) return b.draft(requests);
        return @import("proposal_head.zig").draft(b.proposal_head.?, b, arena, requests);
    }
    pub fn features(b: Backend, s: *Stream, taps: []const u32, start: u64, count: u32) !Features {
        const f = b.vtable.features orelse return error.NoFeatures;
        return f(b.ptr, s, taps, start, count);
    }
    pub fn firstRow(b: Backend, s: *Stream) !Row {
        const f = b.vtable.first_row orelse return error.LogprobsUnsupported;
        return f(b.ptr, s);
    }
    pub fn release(b: Backend, s: *Stream) void {
        b.vtable.release(b.ptr, s);
    }

    /// Start a stream and commit its first token; cancellation or failure releases it.
    pub fn opening(b: Backend, gpa: std.mem.Allocator, s: *Stream) !u32 {
        errdefer b.release(s);
        try b.prefill(s);
        const token = try b.read(try b.first(s, s.prompt_len));
        _ = try s.commit(gpa, &.{token}, &.{});
        return token;
    }
};

/// Where the round loop reads time: the depth rule's costs and a shared round's overhead.
pub const Mark = enum { cost, overhead };

pub const PolicyMark = enum { round, verify, commit, done };
pub const Clock = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        start: *const fn (ptr: *anyopaque) void,
        elapsed_ms: *const fn (ptr: *anyopaque, mark: Mark) f64,
        host_ns: ?*const fn (ptr: *anyopaque) i128 = null,
        /// The optional host reader can be called by independent grammar workers.
        parallel_host_ns: bool = false,
        policy: ?*const fn (*anyopaque, PolicyMark, u64) void = null,
    };

    pub fn policy(c: Clock, mark: PolicyMark, key: u64) void {
        if (c.vtable.policy) |read| read(c.ptr, mark, key);
    }
    pub fn start(c: Clock) void {
        c.vtable.start(c.ptr);
    }
    pub fn elapsedMs(c: Clock, mark: Mark) f64 {
        return c.vtable.elapsed_ms(c.ptr, mark);
    }
};

/// The monotonic clock production rounds read (Python time.perf_counter: CLOCK_UPTIME_RAW on macOS).
pub const WallClock = struct {
    io: std.Io,
    started: std.Io.Timestamp = .zero,

    pub fn clock(w: *WallClock) Clock {
        return .{ .ptr = w, .vtable = &.{ .start = startFn, .elapsed_ms = elapsedFn, .host_ns = hostNs, .parallel_host_ns = true } };
    }

    pub fn hostNs(ptr: *anyopaque) i128 {
        const w: *WallClock = @ptrCast(@alignCast(ptr));
        return std.Io.Clock.awake.now(w.io).toNanoseconds();
    }

    fn startFn(ptr: *anyopaque) void {
        const w: *WallClock = @ptrCast(@alignCast(ptr));
        w.started = std.Io.Timestamp.now(w.io, .awake);
    }

    fn elapsedFn(ptr: *anyopaque, _: Mark) f64 {
        const w: *WallClock = @ptrCast(@alignCast(ptr));
        const d = w.started.durationTo(std.Io.Timestamp.now(w.io, .awake));
        return @as(f64, @floatFromInt(d.nanoseconds)) / 1e6;
    }
};
