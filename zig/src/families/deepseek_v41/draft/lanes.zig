//! DeepSeek-V4.1's lane backend over a `Target` and a DSpark `Pass`, the DSpark depth as the round's row policy.
const std = @import("std");
const Allocator = std.mem.Allocator;
const lanes = @import("lanes");
const be = lanes.backend;
const Stream = lanes.Stream;
const iface = @import("iface.zig");
const dspark = @import("dspark.zig");
const tree = @import("tree.zig");
const depth = @import("depth.zig");
const calib = @import("calib.zig");
const costs_mod = @import("costs.zig");
const Policy = @import("policy.zig").Policy;
const spec_mod = @import("spec.zig");
const first_mask = @import("lanes_first.zig");
pub const max_block = 16;
pub const Options = struct {
    shape: dspark.Shape,
    depth: depth.Settings = .{},
    siblings: u32 = 0, // first-position siblings (TF_DSV41_TREE - 1; 0: chains only)
    sib_rows: u32 = 4, // a sibling branch's rows at most (TF_DSV41_TREE_ROWS)
    dup: tree.Dup = .{}, // sibling pricing: TF_DSV41_TREE_DUP_MS a sibling, its pending row counted
    slots: u32 = 4, // streams at once
    spec: spec_mod.Settings = .{}, // the speculative pass (TF_DSV41_SPEC_DRAFT / _SPEC_NUCLEUS)
    draft_temp_scale: f64 = 1.0, // TF_DSV41_DRAFT_TEMP_SCALE: scale for draft proposal temperature
    draft_temp_adapt: bool = false, // TF_DSV41_DRAFT_TEMP_ADAPT: relax scale on high-confidence slots
    plain_streams_default: usize = 0, // depth.plain_streams when TF_DSV41_DRAFT_PLAIN_STREAMS is unset
    lane_alloc: bool = false, // measured width and priced copy windows (TF_DSV41_LANE_ALLOC, CUDA serving)
    steps: bool = false, // prompts a step at a time between rounds (lane_steps.zig), for a target with pieces
    step_rows: u32 = 0, // a step's rows when the host sets no cap (the target's prompt chunk)
    solo_step_rows: u32 = 0, // wider step's rows when a single stream is open (0: keep step_rows)
};
/// A stream's slot and what the backend holds for it between rounds.
pub const St = struct {
    slot: u32,
    len: u64 = 0, // rows the target holds (provisional after a window until keep)
    base: u64 = 0, // the last window's start
    first: u32 = 0, // the prompt's choice (for `first`)
    first_bits: std.ArrayList(u32) = .empty, // the grammar bits the pass drew `first` under (lanes_first.zig)
    first_row: lanes.logprob.Row = undefined,
    held: [@import("hybrid_spark.zig").max_linear]u32 = undefined, // the last pass's drafts + optional copy tail
    conf: [@import("hybrid_spark.zig").max_linear]f64 = undefined,
    mtp_n: u32 = 0,
    hybrid: @import("hybrid_spark.zig").State = .{},
    n: u32 = 0, // drafts held (0: none this round)
    start: u64 = 0, // the pending token's position when they were drafted
    sib: [tree.max_siblings]tree.Sibling = undefined,
    sib_tokens: [tree.max_siblings][max_block]u32 = undefined, // each sibling's root then its continuation
    sib_len: [tree.max_siblings]u32 = @splat(0),
    n_sib: u32 = 0,
    shown: std.ArrayList(u32) = .empty, // the drafts this round's window verifies (node indices, window order)
    shown_set: bool = false,
    ring_end: ?u64 = null, // the drafter holds the committed rows before this position (null: none yet)
    conf_ema: ?f64 = null, // running EMA of mean draft confidence for TF_DSV41_DRAFT_TEMP_ADAPT
    autoskip: @import("autoskip.zig").State = .{},
    q_block: @import("block_verify.zig").DraftBlock = .{},
    window_open: bool = false,
    /// Node i of the held tree: the main chain's drafts, then each sibling's rows.
    pub fn nodes(st: *const St) u32 {
        var n = st.n;
        for (st.sib_len[0..st.n_sib]) |l| n += l;
        return n;
    }
};
pub const Lanes = struct {
    gpa: Allocator,
    target: iface.Target,
    pass: iface.Pass,
    opts: Options,
    streams: std.AutoHashMapUnmanaged(*Stream, *St) = .empty,
    free: std.ArrayList(u32) = .empty,
    drawn: std.ArrayList(u32) = .empty, // handle -> token
    policy: Policy,
    scratch: std.heap.ArenaAllocator,
    // a pass's buffers, sized for opts.slots
    drafts: []u32,
    conf: []f32,
    cand: []i32,
    base: []f32,
    draft_temp_scale: f64 = 1.0,
    draft_temp_adapt: bool = false,
    /// the speculative pass (null: off)
    spec: ?spec_mod.Spec = null,
    /// each slot's stream state (null: free)
    by_slot: []?*St,
    retired: [iface.max_slots]bool = @splat(false),
    release_requested: [iface.max_slots]bool = @splat(false),
    warm_stats: @import("warm_turns.zig").Accounting = .{},
    autoskip: u8 = 0,
    autoskip_measured: bool = false, // the trim commit supplies the round time
    block_verify: bool = false,
    pub const init = @import("lane_owner.zig").init;
    pub const deinit = @import("lane_owner.zig").deinit;
    pub fn drop(x: *Lanes, st: *St) void {
        st.shown.deinit(x.gpa);
        st.first_bits.deinit(x.gpa);
        st.hybrid.deinit(x.gpa);
        x.gpa.destroy(st);
    }
    pub fn backend(x: *Lanes) be.Backend {
        const pieces = x.target.pieces();
        if (pieces and x.opts.steps) return .{ .ptr = x, .vtable = if (x.target.vtable.prompt_rows != null) &vtable_steps_rows else &vtable_steps, .chunk_invariant = true };
        if (x.target.vtable.prompt_rows != null) return .{ .ptr = x, .vtable = if (pieces) &vtable_pieces_rows else &vtable_rows };
        return .{ .ptr = x, .vtable = if (pieces) &vtable_pieces else &vtable };
    }
    const vtable: be.Backend.VTable = .{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .probabilities = probabilities, .tree = heldTree, .held = heldChain, .release = release, .first_masked = firstMasked, .first_row = firstRow };
    /// a target that runs prompts in pieces (iface.Target begin / piece / finish): the round planner may use them
    const vtable_pieces: be.Backend.VTable = blk: {
        var v = vtable;
        v.begin = begin;
        v.piece = piece;
        v.finish = finish;
        v.join = join;
        v.pieces = roundPieces;
        v.finals = roundFinals;
        break :blk v;
    };
    /// Options.steps: the lane host fills prompts a step at a time over the pieces, other streams' rounds between
    const vtable_steps: be.Backend.VTable = blk: {
        var v = vtable_pieces;
        v.prefill_step = @import("lane_steps.zig").prefillStep;
        v.reports_fill = true;
        break :blk v;
    };
    const vtable_rows: be.Backend.VTable = withRows(vtable);
    const vtable_pieces_rows: be.Backend.VTable = withRows(vtable_pieces);
    const vtable_steps_rows: be.Backend.VTable = withRows(vtable_steps); // their prompts whole (lane_steps.zig)
    fn withRows(v: be.Backend.VTable) be.Backend.VTable {
        var out = v;
        out.prompt_rows = true;
        return out;
    }
    /// The speculative pass's counts on stderr when it is on (the gates' and the server's line).
    pub fn reportSpec(x: *const Lanes) void {
        const sp = x.spec orelse return;
        var buf: [256]u8 = undefined;
        std.debug.print("dsv41 spec: {s}\n", .{sp.describe(&buf)});
    }
    /// Put the DSpark depth in charge of the engine's rows, unless the core's measured allocator is opted in.
    pub fn attach(x: *Lanes, e: *lanes.Engine) void {
        if (!x.opts.lane_alloc) {
            e.trim = x.policy.rows();
            x.autoskip_measured = true;
        }
    }
    /// What the engine's Config reads of this model: 16 rows a slot, `batch_rows` a shared forward, the table's costs.
    pub fn model(x: *Lanes, arena: Allocator, batch_rows: u32) !lanes.Model {
        x.policy.depth.forward_rows = batch_rows;
        const v = x.policy.depth.costs.verify;
        const max_r: usize = if (x.policy.depth.set.hybrid.enabled) x.policy.depth.set.hybrid.max_rows else costs_mod.slot_rows;
        const window = try arena.alloc(lanes.config.Cost, @min(v.len, max_r));
        for (window, 0..) |*w, i| w.* = .{ .width = @intCast(i + 1), .ms = v[i] };
        const shared = try arena.alloc(lanes.config.Cost, @min(v.len, batch_rows));
        for (shared, 0..) |*w, i| w.* = .{ .width = @intCast(i + 1), .ms = v[i] };
        const alloc = x.opts.lane_alloc;
        return .{ .fixed_draft_block = alloc, .learn_row_costs = alloc, .allocate_shared_drafts = alloc, .root_copies = alloc, .own_copy_rates = alloc, .lone_cost_tile = if (alloc) 4 else 0, .plain_guard = alloc, .exact_width = @intCast(max_r), .mtp = true, .speculate = true, .speculate_early = false, .drafts = if (x.policy.depth.set.hybrid.enabled) @intCast(max_r - 1) else x.opts.shape.block, .window_costs = window, .mtp_step_ms = 0.0, .hidden_rows = true, .batch_rows = batch_rows, .max_streams = x.opts.slots, .shared_costs = shared, .draft_probabilities = true, .draft_streams = true, .plain_streams = @intCast(x.opts.depth.plain_streams), .join_tail = x.target.vtable.tail != null and try envOn("TF_DSV41_TAIL_JOIN"), .piece_runs = try envOn("TF_DSV41_PIECE_RUNS"), .join_drafts = try envOn("TF_DSV41_JOIN_DRAFTS"), .replay_runs = try envOn("TF_DSV41_REPLAY_RUNS") };
    }
    /// TF_DSV41_PIECE_RUNS=1: a round's prompt pieces of several slots in one forward (default off).
    fn envOn(name: [:0]const u8) !bool {
        return @import("sys").environment.read(bool, name, false);
    }
    pub fn state(x: *Lanes, s: *Stream) ?*St {
        return x.streams.get(s);
    }
    fn self(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }
    fn get(x: *Lanes, s: *Stream) !*St {
        return x.streams.get(s) orelse error.UnknownStream;
    }
    fn value(x: *Lanes, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| x.drawn.items[h],
            .value => |v| v,
        };
    }
    const ingest = @import("lane_ingest.zig").ingest;
    pub fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        if (x.streams.get(s) != null) return error.StreamLive;
        if (@import("warm_turns.zig").isWarmPass(s)) return @import("warm_turns.zig").prefill(x, s, &x.warm_stats);
        @import("lane_retire.zig").recover(x);
        const slot = x.free.pop() orelse return error.NoSlot;
        const st = x.gpa.create(St) catch |e| {
            x.free.appendAssumeCapacity(slot);
            return e;
        };
        st.* = .{ .slot = slot };
        x.by_slot[slot] = st;
        errdefer {
            x.retired[slot] = true;
            _ = @import("lane_retire.zig").retire(x, st);
        }
        try x.settle();
        if (x.spec) |*sp| sp.forget(slot);
        x.pass.reset(slot);
        x.policy.depth.reset(slot);
        const ids = s.prompt();
        x.target.admit(slot, s.max_new);
        if (s.images.len > 0) try x.target.setImages(slot, s.images);
        try x.target.firstMask(slot, try first_mask.take(x, st, s));
        if (s.prompt_logprobs) |k| {
            try s.prompt_rows.ensureTotalCapacity(x.gpa, ids.len -| 1);
            st.first = try x.target.promptRows(slot, ids, s.sampling, ids.len, k, &s.prompt_rows, if (s.logprobs != null) &st.first_row else null, s.logprobs orelse 0);
        } else st.first = if (s.logprobs) |k| try x.target.scoredPrompt(slot, ids, s.sampling, ids.len, k, &st.first_row, false) else try x.target.prefill(slot, ids, s.sampling, ids.len);
        s.cached = @intCast(x.target.resumedRows(slot));
        if (x.target.lastMiss(slot)) |m| s.cache_why = iface.Target.missWhy(m);
        st.len = ids.len;
        _ = x.scratch.reset(.retain_capacity);
        // the taps hold the prompt's last rows (after a verify-tail prompt only that row), at their positions
        const tr: usize = @min(x.target.taps(slot).rows, ids.len);
        const rows = try x.scratch.allocator().alloc(u32, tr);
        for (rows, 0..) |*r, i| r.* = @intCast(i);
        try x.ingest(st, ids.len - tr, rows);
        try x.streams.put(x.gpa, s, st);
        x.by_slot[slot] = st;
    }
    /// A prompt in pieces (lane_host.zig `Rounds`): new slot, drafter context and depth reset, target admits/restores.
    pub fn begin(ptr: *anyopaque, s: *Stream) anyerror!be.Backend.Begun {
        const x = self(ptr);
        if (x.streams.get(s) != null) return error.StreamLive;
        @import("lane_retire.zig").recover(x);
        const slot = x.free.pop() orelse return error.NoSlot;
        const st = x.gpa.create(St) catch |e| {
            x.free.appendAssumeCapacity(slot);
            return e;
        };
        st.* = .{ .slot = slot };
        x.by_slot[slot] = st;
        errdefer {
            x.retired[slot] = true;
            _ = @import("lane_retire.zig").retire(x, st);
        }
        try x.settle();
        if (x.spec) |*sp| sp.forget(slot);
        x.pass.reset(slot);
        x.policy.depth.reset(slot);
        x.target.admit(slot, s.max_new);
        if (s.images.len > 0) try x.target.setImages(slot, s.images);
        const b = try x.target.begin(slot, s.prompt());
        try x.streams.put(x.gpa, s, st);
        x.by_slot[slot] = st;
        return .{ .cached = b.at, .damaged = b.damaged, .why = if (b.miss) |m| iface.Target.missWhy(m) else null };
    }
    fn piece(ptr: *anyopaque, s: *Stream, start: u64, end: u64, save: bool) anyerror!void {
        const x = self(ptr);
        const st = try x.get(s);
        try x.settle();
        return x.target.piece(st.slot, s.prompt(), start, end, save);
    }
    /// A round's pieces of several streams: the target's (one forward over their slots' rows where it can).
    fn roundPieces(ptr: *anyopaque, list: []const be.Backend.Piece) anyerror!void {
        const x = self(ptr);
        try x.settle();
        var ps: [iface.max_slots]iface.Target.Piece = undefined;
        if (list.len > ps.len) return error.TooManySlots;
        for (list, ps[0..list.len]) |p, *q| {
            const st = try x.get(p.stream);
            q.* = .{ .slot = st.slot, .ids = p.stream.prompt(), .start = p.start, .end = p.end, .save = p.save };
        }
        return x.target.runPieces(ps[0..list.len]);
    }
    /// A round's finished prompts before their finishes: the target's shared work (their decoder replays in one run).
    fn roundFinals(ptr: *anyopaque, streams: []const *Stream) anyerror!void {
        const x = self(ptr);
        try x.settle();
        var fs: [iface.max_slots]iface.Target.Final = undefined;
        if (streams.len > fs.len) return error.TooManySlots;
        for (streams, fs[0..streams.len]) |s, *q| q.* = .{ .slot = (try x.get(s)).slot, .ids = s.prompt() };
        return x.target.runReplays(fs[0..streams.len]);
    }
    /// The prompt's rows are in: its last token's window (the first choice), its taps to the drafter as `prefill`'s.
    fn finish(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const st = try x.get(s);
        try x.settle();
        const ids = s.prompt();
        try x.target.firstMask(st.slot, try first_mask.take(x, st, s));
        const pick = if (s.logprobs) |k| try x.target.scoredPrompt(st.slot, ids, s.sampling, ids.len, k, &st.first_row, true) else try x.target.finish(st.slot, ids, s.sampling, ids.len);
        return x.finished(st, ids, pick);
    }
    /// `finish` without the last token's window (TF_DSV41_TAIL_JOIN); true when the target ran the row anyway.
    fn join(ptr: *anyopaque, s: *Stream) anyerror!bool {
        const x = self(ptr);
        const st = try x.get(s);
        try x.settle();
        const ids = s.prompt();
        try x.target.firstMask(st.slot, try first_mask.take(x, st, s));
        if (try x.target.tail(st.slot, ids, s.sampling, ids.len)) |first_| {
            try x.finished(st, ids, first_);
            return false;
        }
        st.len = ids.len - 1;
        st.base = st.len;
        return true;
    }
    pub fn finished(x: *Lanes, st: *St, ids: []const u32, first_: u32) !void {
        st.first = first_;
        st.len = ids.len;
        _ = x.scratch.reset(.retain_capacity);
        const tr: usize = @min(x.target.taps(st.slot).rows, ids.len);
        const rows = try x.scratch.allocator().alloc(u32, tr);
        for (rows, 0..) |*r, i| r.* = @intCast(i);
        try x.ingest(st, ids.len - tr, rows);
    }
    fn firstRow(ptr: *anyopaque, s: *Stream) anyerror!lanes.logprob.Row {
        return (try self(ptr).get(s)).first_row;
    }
    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const st = try x.get(s);
        if (position != st.len) return error.PositionMismatch;
        try x.drawn.append(x.gpa, st.first);
        return x.drawn.items.len - 1;
    }
    /// Backend.first_masked: `first`, the pass's pick under these same bits; no forward, KV row or draft runs.
    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        try first_mask.check(try self(ptr).get(s), mask);
        return first(ptr, s, position);
    }
    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const st = try x.get(s);
        if (position != st.len + 1) return error.PositionMismatch;
        const token = [_]u32{x.value(feed)};
        try x.settle();
        if (x.spec) |*sp| sp.clear(); // an undrafted window: no speculation
        var choice: [1]u32 = undefined;
        var out = [_][]u32{&choice};
        try x.target.window(&.{.{ .slot = st.slot, .start = st.len, .tokens = &token, .parents = null, .draws = &.{position}, .sampling = s.sampling }}, &out);
        st.base = st.len;
        st.len += 1;
        try x.ingest(st, st.base, &.{0});
        try x.drawn.append(x.gpa, choice[0]);
        return x.drawn.items.len - 1;
    }
    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self(ptr).drawn.items[handle];
    }
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        try x.settle();
        _ = x.scratch.reset(.retain_capacity);
        const a = x.scratch.allocator();
        const segs = try a.alloc(iface.Segment, windows.len);
        const choices = try a.alloc([]u32, windows.len);
        for (windows, segs, choices, out) |w, *g, *c, o| {
            const st = try x.get(w.stream);
            if (w.positions[0] != st.len + 1) return error.PositionMismatch;
            const tokens = try a.alloc(u32, w.rows());
            tokens[0] = w.pending;
            if (w.held > st.n) return error.HeldMismatch;
            @memcpy(tokens[1 .. 1 + w.held], st.held[0..w.held]);
            @memcpy(tokens[1 + w.held ..], w.tokens);
            const parents = w.parents; // each row's parent row (row 0: -1)
            if (w.masks.len > 0 and !x.target.masks()) return error.StructuresUnsupported;
            const bv_q: ?*const @import("block_verify.zig").DraftBlock = if (x.block_verify and parents == null and tokens.len >= 2 and st.q_block.len >= tokens.len - 1 and w.stream.sampling != null and w.stream.sampling.?.temperature > 0.0) &st.q_block else null;
            g.* = .{ .slot = st.slot, .start = st.len, .tokens = tokens, .parents = parents, .draws = w.positions, .sampling = w.stream.sampling, .masks = w.masks, .logprobs = w.stream.logprobs, .logrows = o.rows, .draft_q = bv_q };
            c.* = o.sampled;
            @memcpy(o.drafts, tokens[1..]);
            if (x.policy.depth.set.hybrid.enabled) st.hybrid.recordWindow(tokens.len, parents, st.mtp_n);
        }
        if (x.spec != null) x.armSpec(windows, segs);
        var began: ?i96 = null;
        if (x.autoskip == 1 and !x.autoskip_measured) began = std.Io.Clock.awake.now(std.Options.debug_io).nanoseconds;
        try x.target.window(segs, choices);
        const win_ms: f64 = if (began) |start| @as(f64, @floatFromInt(std.Io.Clock.awake.now(std.Options.debug_io).nanoseconds - start)) / 1_000_000.0 else 0.0;
        try @import("lanes_autoskip.zig").observe(x, windows, segs, choices, win_ms);
        for (windows) |w| {
            const st = try x.get(w.stream);
            st.base = st.len;
            st.len += w.rows();
            st.window_open = true;
        }
        if (x.spec != null) try x.speculate(a, windows, segs, choices);
    }

    /// Before the window: arm the slots `speculate` would launch, so passes start from the device pick (Pass.arm).
    fn armSpec(x: *Lanes, windows: []const be.Window, segs: []const iface.Segment) void {
        const arm = x.pass.vtable.arm orelse return;
        const sp = &x.spec.?;
        var tree_round = false;
        var nucleus = false;
        for (windows, segs) |w, g| {
            tree_round = tree_round or @import("lanes_siblings.zig").nonChainParents(g.parents);
            nucleus = nucleus or spec_mod.isNucleus(w.stream.sampling);
        }
        if (!sp.roundAllowed(tree_round, nucleus)) return;
        if (x.plainRound(windows)) return; // the plain switch: no pass runs for a round this wide
        for (windows, segs) |w, g| {
            const st = x.get(w.stream) catch continue;
            if (!dsparkRound(st, w, g.parents) or !sp.wouldWant(st.slot) or st.autoskip.blocks(x.autoskip, windows.len)) continue;
            // keyed rows: the sampler's device choice (vsample.choose); a nucleus row's statistics stay on the host
            const sampled = if (w.stream.sampling) |smp| smp.temperature > 0 else false;
            if (sampled and spec_mod.isNucleus(w.stream.sampling) and !sp.settings.nucleus) continue;
            arm(x.pass.ptr, st.slot, g.start, @intCast(g.tokens.len), sampled);
        }
    }

    /// The plain switch fired: every drafted window of the round was cut to the pending row alone.
    fn plainRound(x: *Lanes, windows: []const be.Window) bool {
        return x.opts.depth.plain_streams > 0 and windows.len >= x.opts.depth.plain_streams;
    }

    /// A DSpark round: the window verifies the pass's drafts only (a prefix of the held chain counts too).
    pub fn dsparkRound(st: *const St, w: be.Window, parents: ?[]const i32) bool {
        if (st.n == 0) return false;
        const branch = @import("lanes_siblings.zig").nonChainParents(parents);
        if (w.tokens.len == 0) return !branch;
        return w.held == 0 and !branch and w.tokens.len <= st.n and std.mem.eql(u32, w.tokens, st.held[0..w.tokens.len]);
    }

    /// Collects a speculative pass still running (before any other pass, target or ingest work).
    pub fn settle(x: *Lanes) !void {
        if (x.spec) |*sp| try sp.settle(x.pass);
    }

    pub fn dsparkTreeRound(st: *const St, w: be.Window, parents: ?[]const i32) bool {
        return st.n > 0 and w.held == 0 and @import("lanes_siblings.zig").nonChainParents(parents) and w.tokens.len <= st.nodes();
    }

    /// After a window: the next round's pass for its DSpark windows (spec.zig), their kept rows ingested first.
    fn speculate(x: *Lanes, a: Allocator, windows: []const be.Window, segs: []const iface.Segment, choices: []const []u32) !void {
        const sp = &x.spec.?;
        var nucleus = false;
        for (windows) |w| nucleus = nucleus or spec_mod.isNucleus(w.stream.sampling);
        if (!sp.speculateAllowed(nucleus)) return sp.clear();
        if (x.plainRound(windows)) return sp.clear(); // the plain switch: this round drafted none, the next won't
        const cands = try a.alloc(spec_mod.Candidate, windows.len);
        const path_pool = try a.alloc([spec_mod.max_path]u32, windows.len);
        var n: usize = 0;
        for (windows, segs, choices) |w, g, c| {
            const st = try x.get(w.stream);
            if ((!dsparkRound(st, w, g.parents) and !dsparkTreeRound(st, w, g.parents)) or st.autoskip.blocks(x.autoskip, windows.len)) continue;
            const ts = dspark.adaptiveScale(x.draft_temp_scale, x.draft_temp_adapt, st.conf_ema);
            if (g.parents) |ps| {
                const wp = @import("lanes_siblings.zig").treeWinPath(g.tokens, ps, c, &path_pool[n]);
                if (!@import("lane_ingest.zig").tapsReady(x, st.slot, wp)) continue;
                cands[n] = .{ .slot = st.slot, .start = g.start, .accepted = @intCast(wp.len - 1), .bonus = c[wp[wp.len - 1]], .sampling = g.sampling, .temp_scale = ts, .path = wp };
            } else {
                var acc: u32 = 0;
                while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == c[acc]) acc += 1;
                cands[n] = .{ .slot = st.slot, .start = g.start, .accepted = acc, .bonus = c[acc], .sampling = g.sampling, .temp_scale = ts };
            }
            n += 1;
        }
        const asks = sp.launch(cands[0..n]);
        if (asks.len == 0) return;
        const rows = try a.alloc(u32, lanes_max_rows);
        for (rows, 0..) |*r, i| r.* = @intCast(i);
        for (asks) |ask| {
            const st = x.by_slot[ask.slot] orelse return error.UnknownStream;
            try x.ingest(st, st.base, sp.winPath(ask.slot) orelse rows[0 .. ask.start - st.base]);
        }
        var any_bv_s = false;
        if (x.block_verify) for (asks) |ak| if (ak.params.sampling() != null) {
            any_bv_s = true;
        };
        try sp.run(x.pass, (x.opts.siblings > 0 and asks.len == 1) or any_bv_s);
    }

    const lanes_max_rows = 64;

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const st = try x.get(w.stream);
            if (x.policy.depth.set.hybrid.enabled) st.hybrid.consumeLast(path.len);
            try @import("lane_ingest.zig").keepWindow(x, st, path);
        }
    }

    /// The plain switch: plain_streams or more streams decoding (past their prompts), so the round's windows are plain.
    fn wideRound(x: *const Lanes) bool {
        const at = x.opts.depth.plain_streams;
        if (at == 0) return false;
        var n: usize = 0;
        for (x.by_slot) |o| if (o) |st| {
            n += @intFromBool(st.len > 0);
        };
        return n >= at;
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        try x.settle();
        _ = x.scratch.reset(.retain_capacity);
        const a = x.scratch.allocator();
        const wide = x.wideRound();
        const asks = try a.alloc(iface.Ask, requests.len);
        const whose = try a.alloc(*St, requests.len);
        const req_s = try a.alloc(*Stream, requests.len);
        const depths = try a.alloc(u32, requests.len);
        const row0 = try a.alloc(iface.Warm, requests.len);
        const row0_ids = try a.alloc(u32, requests.len);
        var n_row0: usize = 0;
        var n: usize = 0;
        for (requests) |r| {
            const st = try x.get(r.stream);
            const asks_now = r.depth > 0 and !wide and !st.autoskip.takeSkip(x.autoskip, requests.len);
            var at = st.len;
            if (r.rows) |path| {
                if (r.start != st.base) return error.PositionMismatch;
                if (x.policy.depth.set.hybrid.enabled) st.hybrid.consumeLast(path.len);
                const done = if (x.spec) |*sp| sp.ingested(st.slot, r.start, path) else false;
                // the speculation ingested another path of this window than the commit kept: the kept one lands now
                const redo = !done and if (x.spec) |*sp| sp.differs(st.slot, r.start) else false;
                // a shared round drafts before its keep: the path, not st.len; no ask: the next ingest catches it up
                if (!done and (asks_now or redo or !@import("lane_ingest.zig").deferred(x))) {
                    try @import("lane_ingest.zig").ensureTaps(x, st, path);
                    try x.ingest(st, r.start, path);
                }
                at = r.start + path.len;
            }
            if (r.position != at + 1) return error.PositionMismatch;
            const anchor = if (r.first) |f| x.value(f) else r.follow[r.follow.len - 1];
            // commit warm: the next window's pending row, before the pass
            if (x.target.vtable.warm != null and n_row0 < row0.len) {
                row0_ids[n_row0] = anchor;
                row0[n_row0] = .{ .slot = st.slot, .start = at, .ids = row0_ids[n_row0..][0..1] };
                n_row0 += 1;
            }
            st.n = 0;
            st.n_sib = 0;
            st.start = at;
            if (!asks_now) continue; // no drafts asked, or the plain switch: a round this wide drafts none
            if (n == x.opts.slots) return error.TooManySlots;
            asks[n] = .{ .slot = st.slot, .anchor = anchor, .start = at, .params = dspark.Params.ofScaled(r.stream.sampling, at, dspark.adaptiveScale(x.draft_temp_scale, x.draft_temp_adapt, st.conf_ema)) };
            whose[n] = st;
            req_s[n] = r.stream;
            depths[n] = r.depth;
            n += 1;
        }
        x.target.warm(row0[0..n_row0]);
        if (n == 0) return;
        const b = x.opts.shape.block;
        const c = x.opts.shape.candidates;
        const bv = @import("block_verify.zig");
        const want_sib = x.opts.siblings > 0 and n == 1;
        var any_bv = false;
        if (x.block_verify) for (asks[0..n]) |ak| if (ak.params.sampling() != null) {
            any_bv = true;
        };
        const markov = if (want_sib or any_bv) x.pass.markov() else null;
        const props = try a.alloc(iface.Proposal, n);
        for (props, 0..) |*p, i| {
            const cb = markov != null and (want_sib or (x.block_verify and asks[i].params.sampling() != null));
            p.* = .{ .drafts = x.drafts[i * b ..][0..b], .conf = x.conf[i * b ..][0..b], .cand = if (cb) x.cand[i * b * c ..][0 .. b * c] else null, .base = if (cb) x.base[i * b * c ..][0 .. b * c] else null };
        }
        const took = if (x.spec) |*sp| sp.take(asks[0..n], props) else false;
        if (!took) try x.pass.propose(asks[0..n], props);
        const z_buf: []f32 = if (any_bv and markov != null) try a.alloc(f32, c) else &.{};
        for (props, whose[0..n], req_s[0..n], depths[0..n], asks[0..n]) |p, st, stream, d, ask| {
            st.n = @min(d, b);
            st.mtp_n = st.n;
            st.q_block.len = 0;
            @memcpy(st.held[0..st.n], p.drafts[0..st.n]);
            for (st.conf[0..st.n], p.conf[0..st.n]) |*q, f| q.* = f;
            st.conf_ema = dspark.updateConfEma(st.conf_ema, p.conf[0..st.n]);
            if (x.block_verify) if (markov) |m| if (p.cand) |cd| if (p.base) |bs| if (ask.params.sampling()) |ds|
                bv.fillDraftBlock(@TypeOf(m), m, cd, bs, c, ask.anchor, ds.temperature, ds.top_k, ds.top_p, ds.min_p, ds.seed, ask.params.pos0, st.mtp_n, z_buf, &st.held, &st.q_block, dspark.markovZ);
            st.hybrid.extendIndexed(x.gpa, x.policy.depth.set.hybrid, stream.context.items, ask.anchor, &st.held, &st.conf, &st.n, d, x.policy.depth.calForConst(if (stream.sampling) |sm| sm.temperature > 0.0 else false));
            if (x.block_verify) bv.extendPointRows(&st.held, st.mtp_n, st.n, &st.q_block);
            if (want_sib) if (markov) |m| if (!st.hybrid.last_from_ctx) try @import("lanes_siblings.zig").siblings(x.opts, a, st, m, p, ask);
        }
        try @import("lanes_siblings.zig").warmDraftEnd(x.target, a, whose[0..n], asks[0..n]);
    }

    /// The held drafts as host tokens: the main chain, then each sibling's root and its chain (gpa-owned).
    fn heldTree(ptr: *anyopaque, s: *Stream, gpa: Allocator) anyerror!?lanes.stream.Held {
        return @import("lanes_siblings.zig").heldTree(try self(ptr).get(s), gpa);
    }

    /// Backend.held: the held chain's drafts as host tokens, the ones `verify` puts in a window's held rows.
    fn heldChain(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        const st = try self(ptr).get(s);
        if (out.len > st.n) return error.HeldMismatch;
        @memcpy(out, st.held[0..out.len]);
    }

    /// Each held draft's chance of landing from the raw confidences (the engine's own allocation, without the policy).
    fn probabilities(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const x = self(ptr);
        const st = try x.get(s);
        var run: f64 = 1.0;
        for (out, 0..) |*o, i| {
            run *= if (i < st.n) st.conf[i] else 0.0;
            o.* = run;
        }
        return st.n > 0;
    }

    pub fn release(ptr: *anyopaque, s: *Stream) void {
        const x = self(ptr);
        const kv = x.streams.fetchRemove(s) orelse return;
        const st = kv.value;
        x.retired[st.slot] = true;
        _ = @import("lane_retire.zig").retire(x, st);
    }
};
