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
    copy_first: bool = false, // skip DSpark draft pass when a priced copy hit is ready (TF_DSV41_COPY_FIRST)
    steps: bool = false, // prompts a step at a time between rounds (lane_steps.zig), for a target with pieces
    step_rows: u32 = 0, // a step's rows when the host sets no cap (the target's prompt chunk)
};
/// A stream's slot and what the backend holds for it between rounds.
pub const St = struct {
    slot: u32,
    len: u64 = 0, // rows the target holds (provisional after a window until keep)
    base: u64 = 0, // the last window's start
    first: u32 = 0, // the prompt's choice (for `first`)
    first_bits: std.ArrayList(u32) = .empty, // the grammar bits the pass drew `first` under (lanes_first.zig)
    first_row: lanes.logprob.Row = undefined,
    held: [max_block]u32 = undefined, // the last pass's drafts (the main chain)
    held_emc: [max_block]iface.EmcProposal = @splat(.{}),
    held_anchor: u32 = 0, // anchor token that generated held_emc
    held_start: u64 = std.math.maxInt(u64), // position that generated held_emc
    conf: [max_block]f64 = undefined,
    margin: [max_block]f64 = @splat(-1.0), // coupled-Gumbel score margin s_(1) - s_(2) for T>0; <0 if unavailable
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
    margin: []f32,
    emc: []iface.EmcProposal,
    cand: []i32,
    base: []f32,
    draft_temp_scale: f64 = 1.0,
    draft_temp_adapt: bool = false,
    /// the speculative pass (null: off)
    spec: ?spec_mod.Spec = null,
    /// each slot's stream state (null: free)
    by_slot: []?*St,
    retired: [16]bool = @splat(false),
    release_requested: [16]bool = @splat(false),
    pub const init = @import("lane_owner.zig").init;
    pub const deinit = @import("lane_owner.zig").deinit;

    pub fn drop(x: *Lanes, st: *St) void {
        st.shown.deinit(x.gpa);
        st.first_bits.deinit(x.gpa);
        x.gpa.destroy(st);
    }

    pub fn backend(x: *Lanes) be.Backend {
        const pieces = x.target.pieces();
        if (pieces and x.opts.steps) return .{ .ptr = x, .vtable = &vtable_steps, .chunk_invariant = true };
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

    /// The speculative pass's counts on stderr when it is on (the gates' and the server's line).
    pub fn reportSpec(x: *const Lanes) void {
        const sp = x.spec orelse return;
        var buf: [256]u8 = undefined;
        std.debug.print("dsv41 spec: {s}\n", .{sp.describe(&buf)});
    }

    /// Put the DSpark depth in charge of the engine's rows, unless the core's measured allocator is opted in.
    pub fn attach(x: *Lanes, e: *lanes.Engine) void {
        if (!x.opts.lane_alloc) e.trim = x.policy.rows();
    }
    /// What the engine's Config reads of this model: 16 rows a slot, `batch_rows` a shared forward, the table's costs.
    pub fn model(x: *Lanes, arena: Allocator, batch_rows: u32) !lanes.Model {
        x.policy.depth.forward_rows = batch_rows;
        const v = x.policy.depth.costs.verify;
        const window = try arena.alloc(lanes.config.Cost, @min(v.len, costs_mod.slot_rows));
        for (window, 0..) |*w, i| w.* = .{ .width = @intCast(i + 1), .ms = v[i] };
        const shared = try arena.alloc(lanes.config.Cost, @min(v.len, batch_rows));
        for (shared, 0..) |*w, i| w.* = .{ .width = @intCast(i + 1), .ms = v[i] };
        const alloc = x.opts.lane_alloc;
        return .{ .fixed_draft_block = alloc, .learn_row_costs = alloc, .allocate_shared_drafts = alloc, .root_copies = alloc, .own_copy_rates = alloc, .lone_cost_tile = if (alloc) 4 else 0, .plain_guard = alloc, .copy_first = x.opts.copy_first, .exact_width = costs_mod.slot_rows, .mtp = true, .speculate = true, .speculate_early = false, .drafts = x.opts.shape.block, .window_costs = window, .mtp_step_ms = 0.0, .hidden_rows = true, .batch_rows = batch_rows, .max_streams = x.opts.slots, .shared_costs = shared, .draft_probabilities = true, .draft_streams = true, .plain_streams = @intCast(x.opts.depth.plain_streams), .join_tail = x.target.vtable.tail != null and try joinTail(), .piece_runs = try envOn("TF_DSV41_PIECE_RUNS"), .join_drafts = try envOn("TF_DSV41_JOIN_DRAFTS"), .replay_runs = try envOn("TF_DSV41_REPLAY_RUNS") };
    }

    /// TF_DSV41_TAIL_JOIN=1: a prompt in pieces leaves its last token to its first round's shared window (default off).
    fn joinTail() !bool {
        return try envOn("TF_DSV41_TAIL_JOIN");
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
    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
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
        const ids = s.prompt();
        x.target.admit(slot, s.max_new);
        if (s.images.len > 0) try x.target.setImages(slot, s.images);
        try x.target.firstMask(slot, try first_mask.take(x, st, s));
        st.first = if (s.logprobs) |k| try x.target.scoredPrompt(slot, ids, s.sampling, ids.len, k, &st.first_row, false) else try x.target.prefill(slot, ids, s.sampling, ids.len);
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
        var ps: [16]iface.Target.Piece = undefined;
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
        var fs: [16]iface.Target.Final = undefined;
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
            var seg_emc: ?[]const iface.EmcProposal = null;
            if (parents == null and w.masks.len == 0 and w.held > 0 and w.tokens.len == 0 and st.n > 0 and st.len == st.held_start and w.pending == st.held_anchor) {
                var any_emc = false;
                const emc_arr = try a.alloc(iface.EmcProposal, tokens.len);
                @memset(emc_arr, .{});
                for (0..w.held) |ri| {
                    if (ri >= st.n or tokens[ri + 1] != st.held[ri] or st.held_emc[ri].draft_tok != @as(i32, @intCast(tokens[ri + 1])) or st.held_emc[ri].keep <= 0) break;
                    emc_arr[ri] = st.held_emc[ri];
                    any_emc = true;
                }
                if (any_emc) seg_emc = emc_arr;
            }
            g.* = .{ .slot = st.slot, .start = st.len, .tokens = tokens, .parents = parents, .draws = w.positions, .sampling = w.stream.sampling, .masks = w.masks, .logprobs = w.stream.logprobs, .logrows = o.rows, .emc = seg_emc };
            c.* = o.sampled;
            @memcpy(o.drafts, tokens[1..]);
        }
        if (x.spec != null) x.armSpec(windows, segs);
        try x.target.window(segs, choices);
        for (windows) |w| {
            const st = try x.get(w.stream);
            st.base = st.len;
            st.len += w.rows();
        }
        if (x.spec != null) try x.speculate(a, windows, segs, choices);
    }

    /// Before the window: arm the slots `speculate` would launch, so passes start from the device pick (Pass.arm).
    fn armSpec(x: *Lanes, windows: []const be.Window, segs: []const iface.Segment) void {
        const arm = x.pass.vtable.arm orelse return;
        const sp = &x.spec.?;
        var tree_round = false;
        var nucleus = false;
        for (windows) |w| {
            tree_round = tree_round or w.parents != null;
            nucleus = nucleus or spec_mod.isNucleus(w.stream.sampling);
        }
        if (!sp.roundAllowed(tree_round, nucleus)) return;
        if (x.plainRound(windows)) return; // the plain switch: no pass runs for a round this wide
        const Elig = struct { slot: u32, start: u64, n_rows: u32, sampled: bool };
        var elig: [16]Elig = undefined;
        var slot_ids: [16]u32 = undefined;
        var sm_flags: [16]bool = undefined;
        var n_elig: usize = 0;
        for (windows, segs) |w, g| {
            const st = x.get(w.stream) catch continue;
            if (!dsparkRound(st, w) or !sp.wouldWant(st.slot)) continue;
            // keyed rows: the sampler's device choice (vsample.choose); a nucleus row's statistics stay on the host
            const sampled = if (w.stream.sampling) |smp| smp.temperature > 0 else false;
            if (sampled and spec_mod.isNucleus(w.stream.sampling) and !sp.settings.nucleus) continue;
            if (n_elig < elig.len) {
                elig[n_elig] = .{ .slot = st.slot, .start = g.start, .n_rows = @intCast(g.tokens.len), .sampled = sampled };
                slot_ids[n_elig] = st.slot;
                sm_flags[n_elig] = sampled;
                n_elig += 1;
            }
        }
        if (n_elig == 0) return;
        if (x.opts.depth.narrow_width > 0 or x.opts.depth.w2_on or x.opts.depth.w1_on or x.opts.depth.force_w > 0) {
            const block_u32: u32 = @intCast(x.opts.shape.block);
            const max_wg: u32 = @max(1, 16 / block_u32);
            const common_w = x.policy.depth.chooseDraftWidth(slot_ids[0..n_elig], sm_flags[0..n_elig], @intCast(x.opts.depth.narrow_width), block_u32, max_wg);
            x.pass.setWidth(common_w);
        }
        for (elig[0..n_elig]) |e| arm(x.pass.ptr, e.slot, e.start, e.n_rows, e.sampled);
    }

    /// The plain switch (static or adaptive bypass) fired: every drafted window of the round was cut to the pending row alone.
    fn plainRound(x: *Lanes, windows: []const be.Window) bool {
        if (x.opts.depth.plain_streams > 0 and windows.len >= x.opts.depth.plain_streams) return true;
        return x.policy.depth.shouldBypass(windows.len);
    }

    /// A DSpark round: the window verifies the pass's drafts only (a prefix of the held chain counts too).
    fn dsparkRound(st: *const St, w: be.Window) bool {
        if (st.n == 0) return false;
        if (w.tokens.len == 0) return true;
        return w.held == 0 and w.parents == null and w.tokens.len <= st.n and std.mem.eql(u32, w.tokens, st.held[0..w.tokens.len]);
    }

    /// Collects a speculative pass still running (before any other pass, target or ingest work).
    pub fn settle(x: *Lanes) !void {
        if (x.spec) |*sp| try sp.settle(x.pass);
    }

    /// After a window: the next round's pass for its DSpark windows (spec.zig), their kept rows ingested first.
    fn speculate(x: *Lanes, a: Allocator, windows: []const be.Window, segs: []const iface.Segment, choices: []const []u32) !void {
        const sp = &x.spec.?;
        var tree_round = false;
        var nucleus = false;
        for (windows) |w| {
            tree_round = tree_round or w.parents != null;
            nucleus = nucleus or spec_mod.isNucleus(w.stream.sampling);
        }
        if (!sp.roundAllowed(tree_round, nucleus)) return sp.clear();
        if (x.plainRound(windows)) return sp.clear(); // the plain switch: this round drafted none, the next will not want the drafts
        const cands = try a.alloc(spec_mod.Candidate, windows.len);
        var n: usize = 0;
        for (windows, segs, choices) |w, g, c| {
            const st = try x.get(w.stream);
            // a DSpark round only (dsparkRound counts chain rounds read back as host tokens)
            if (!dsparkRound(st, w)) continue;
            var acc: u32 = 0;
            while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == c[acc]) acc += 1;
            cands[n] = .{ .slot = st.slot, .start = g.start, .accepted = acc, .bonus = c[acc], .sampling = g.sampling, .temp_scale = dspark.adaptiveScale(x.draft_temp_scale, x.draft_temp_adapt, st.conf_ema) };
            n += 1;
        }
        const asks = sp.launch(cands[0..n]);
        if (asks.len == 0) return;
        const rows = try a.alloc(u32, lanes_max_rows);
        for (rows, 0..) |*r, i| r.* = @intCast(i);
        for (asks) |ask| {
            const st = x.by_slot[ask.slot] orelse return error.UnknownStream;
            try x.ingest(st, st.base, rows[0 .. ask.start - st.base]);
        }
        try sp.run(x.pass, x.opts.siblings > 0);
    }

    const lanes_max_rows = 64;

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const st = try x.get(w.stream);
            try x.target.keep(st.slot, path);
            st.len = st.base + path.len;
        }
    }

    /// The plain switch (static or adaptive bypass): streams decoding (past their prompts), so the round's windows are plain.
    fn wideRound(x: *const Lanes) bool {
        const at = x.opts.depth.plain_streams;
        const ad = x.opts.depth.adapt_bypass_streams;
        if (at == 0 and ad == 0) return false;
        var n: usize = 0;
        for (x.by_slot) |o| if (o) |st| {
            n += @intFromBool(st.len > 0);
        };
        if (at > 0 and n >= at) return true;
        return x.policy.depth.shouldBypass(n);
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        try x.settle();
        _ = x.scratch.reset(.retain_capacity);
        const a = x.scratch.allocator();
        const wide = x.wideRound();
        const asks = try a.alloc(iface.Ask, requests.len);
        const whose = try a.alloc(*St, requests.len);
        const depths = try a.alloc(u32, requests.len);
        const row0 = try a.alloc(iface.Warm, requests.len);
        const row0_ids = try a.alloc(u32, requests.len);
        var n_row0: usize = 0;
        var n: usize = 0;
        for (requests) |r| {
            const st = try x.get(r.stream);
            const asks_now = r.depth > 0 and !wide;
            var at = st.len;
            if (r.rows) |path| {
                if (r.start != st.base) return error.PositionMismatch;
                const done = if (x.spec) |*sp| sp.ingested(st.slot, r.start, path) else false;
                // the speculation ingested another path of this window than the commit kept: the kept one lands now
                const redo = !done and if (x.spec) |*sp| sp.differs(st.slot, r.start) else false;
                // a shared round drafts before its keep: the path, not st.len; no ask: the next ingest catches it up
                if (!done and (asks_now or redo or !@import("lane_ingest.zig").deferred(x))) try x.ingest(st, r.start, path);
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
            st.held_start = std.math.maxInt(u64);
            st.start = at;
            if (!asks_now) continue; // no drafts asked, or the plain switch: a round this wide drafts none
            if (n == x.opts.slots) return error.TooManySlots;
            asks[n] = .{ .slot = st.slot, .anchor = anchor, .start = at, .params = dspark.Params.ofScaled(r.stream.sampling, at, dspark.adaptiveScale(x.draft_temp_scale, x.draft_temp_adapt, st.conf_ema)) };
            whose[n] = st;
            depths[n] = r.depth;
            n += 1;
        }
        x.target.warm(row0[0..n_row0]);
        if (n == 0) return;
        const b = x.opts.shape.block;
        const c = x.opts.shape.candidates;
        const markov = if (x.opts.siblings > 0) x.pass.markov() else null;
        const props = try a.alloc(iface.Proposal, n);
        for (props, 0..) |*p, i| {
            @memset(x.margin[i * b ..][0..b], -1.0);
            @memset(x.emc[i * b ..][0..b], .{});
            p.* = .{
                .drafts = x.drafts[i * b ..][0..b],
                .conf = x.conf[i * b ..][0..b],
                .margin = x.margin[i * b ..][0..b],
                .emc = x.emc[i * b ..][0..b],
                .cand = if (markov != null) x.cand[i * b * c ..][0 .. b * c] else null,
                .base = if (markov != null) x.base[i * b * c ..][0 .. b * c] else null,
            };
        }
        const took = if (x.spec) |*sp| sp.take(asks[0..n], props) else false;
        if (!took) {
            if (x.opts.depth.narrow_width > 0 or x.opts.depth.w2_on or x.opts.depth.w1_on or x.opts.depth.force_w > 0) {
                var slot_ids: [16]u32 = undefined;
                var sm_flags: [16]bool = undefined;
                const nn = @min(n, 16);
                for (asks[0..nn], 0..) |ask, ii| {
                    slot_ids[ii] = ask.slot;
                    sm_flags[ii] = ask.params.sampled;
                }
                const block_u32: u32 = @intCast(x.opts.shape.block);
                const max_wg: u32 = @max(1, 16 / block_u32);
                const common_w = x.policy.depth.chooseDraftWidth(slot_ids[0..nn], sm_flags[0..nn], @intCast(x.opts.depth.narrow_width), block_u32, max_wg);
                x.pass.setWidth(common_w);
            }
            try x.pass.propose(asks[0..n], props);
        }
        // draft-end warm: the pending row and only effective drafted tokens (skipping FULL3 zero-conf padding).
        if (x.target.vtable.warm != null) {
            const ws = try a.alloc(iface.Warm, n);
            for (ws, props, depths[0..n], asks[0..n]) |*w, p, d, ask| {
                var eff_n = @min(d, b);
                while (eff_n > 1 and p.conf[eff_n - 1] == 0.0) eff_n -= 1;
                const ids = try a.alloc(u32, 1 + eff_n);
                ids[0] = ask.anchor;
                @memcpy(ids[1..], p.drafts[0..eff_n]);
                w.* = .{ .slot = ask.slot, .start = ask.start, .ids = ids };
            }
            x.target.warm(ws);
        }
        for (props, whose[0..n], depths[0..n], asks[0..n]) |p, st, d, ask| {
            var eff_n = @min(d, b);
            while (eff_n > 1 and p.conf[eff_n - 1] == 0.0) eff_n -= 1;
            st.n = eff_n;
            @memcpy(st.held[0..st.n], p.drafts[0..st.n]);
            for (st.conf[0..st.n], p.conf[0..st.n]) |*q, f| q.* = f;
            if (p.margin) |mg| {
                for (st.margin[0..st.n], mg[0..st.n]) |*q, f| q.* = f;
            } else @memset(st.margin[0..st.n], -1.0);
            if (p.emc) |em| {
                @memcpy(st.held_emc[0..st.n], em[0..st.n]);
                st.held_anchor = ask.anchor;
                st.held_start = ask.start;
            } else {
                @memset(st.held_emc[0..st.n], .{});
                st.held_start = std.math.maxInt(u64);
            }
            st.conf_ema = dspark.updateConfEma(st.conf_ema, p.conf[0..st.n]);
            if (markov) |m| try @import("lanes_siblings.zig").siblings(x.opts, a, st, m, p, ask);
        }
    }

    /// The held drafts as host tokens: the main chain, then each sibling's root and its chain (gpa-owned).
    fn heldTree(ptr: *anyopaque, s: *Stream, gpa: Allocator) anyerror!?lanes.stream.Held {
        const x = self(ptr);
        const st = try x.get(s);
        if (st.n == 0) return .{ .count = 0 }; // no ask this round (the plain switch): the engine plans a plain window
        const total = st.nodes();
        const tokens = try gpa.alloc(u32, total);
        errdefer gpa.free(tokens);
        @memcpy(tokens[0..st.n], st.held[0..st.n]);
        if (st.n_sib == 0) return .{ .count = total, .tokens = tokens };
        const parents = try gpa.alloc(i32, total);
        for (parents[0..st.n], 0..) |*q, i| q.* = @as(i32, @intCast(i)) - 1;
        var at: usize = st.n;
        for (st.sib_tokens[0..st.n_sib], st.sib_len[0..st.n_sib]) |toks, len| {
            for (0..len) |i| {
                tokens[at + i] = toks[i];
                parents[at + i] = if (i == 0) -1 else @intCast(at + i - 1);
            }
            at += len;
        }
        return .{ .count = total, .tokens = tokens, .parents = parents };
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
