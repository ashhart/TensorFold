//! The XPU Qwen27 DFlash2 drafter behind the core Drafter VTable: lanes.drafted.Drafted puts it in front of the lanes.
const std = @import("std");
const lanes = @import("lanes");
const dr = lanes.drafter;
const Stream = lanes.Stream;
const Held = lanes.stream.Held;
const Allocator = std.mem.Allocator;

const lone_costs = lanes.lone_costs;
const Landing = lanes.draft_tree.Landing;

pub const TREE_MIN = 5; // drafts from which a stream's window is a DFlash2 tree (below: its chain)

/// The round loop's facts through Drafted as the lane target gave them alone (its own rule shares a round's rows).
pub fn facts(wrap: *const lanes.drafted.Drafted, target: lanes.Model) lanes.Model {
    var m = wrap.facts(target);
    m.allocate_shared_drafts = target.allocate_shared_drafts;
    return m;
}

/// Calibration probes every 4 rows, from row 2: 1, 5, 9, 13 and 15 drafts.
pub const lone_tile = 4;

/// The drafts a lone tree grows under the `XPU_TREE` cap, 15 at most; null: under 2 there is no width to choose.
pub fn priced(cap: u32) ?u32 {
    const n = @min(cap, 15);
    return if (n >= 2) n else null;
}

/// A grown tree's node chances: each its landing chance under its parent times its parent's, as the CUDA drafter's.
pub fn chances(landing: *const Landing, sampled: bool, parents: []const i32, own: []const f64, out: []f64) void {
    for (out, parents[0..out.len], own[0..out.len]) |*o, parent, x| o.* = landing.chance(sampled, x) * (if (parent >= 0) out[@intCast(parent)] else 1);
}

/// Prompt rows from which a cold band's prior narrows: the drafter's window plus one (xpu/drafter.zig WIN + 1).
pub const cold_context = 2048;

/// A cold band's fixed nodes by prompt rows: the full tree, then 7 in band 0, then 3 (the receipt's best fixed trees).
pub fn prior(rows: usize) u32 {
    return if (rows < cold_context) 15 else if (lone_costs.band(rows) == 0) 7 else 3;
}

/// A lone round's drafts to verify, and the rows of a calibration trial when the rule asks for one.
pub const Width = struct { nodes: u32, trial: ?u32 = null };

/// A stream's first lone round seeds its band's prices, or its prior when cold (no trial: it files the prior's times).
pub fn seed(e: *lanes.Engine, s: *Stream) !void {
    if (s.prices_seeded and s.depth != null) return; // a detach drops the round state: the reclaim seeds again
    s.prices_seeded = true;
    _ = try e.rule.rates(lanes.windows.who(s));
    const kept = lone_costs.slot(&e.lone_kept, s).*;
    s.lone_cold = if (kept == null) prior(s.prompt_len) else 0; // the prompt's rows: the first token is committed
    try lone_costs.seed(e.gpa, kept, s);
}

/// A lone round's drafts: the most expected tokens a ms over its band's priced rounds; untimed, it takes no trial.
pub fn width(e: *lanes.Engine, s: *Stream, chance: []const f64, timed: bool) !Width {
    const tokens: [16]u32 = @splat(0);
    const p: lanes.windows.Plan = .{ .stream = s, .position = s.cache_len, .kind = .head, .tokens = tokens[0..chance.len] };
    try seed(e, s);
    if (s.lone_cold > 0) return .{ .nodes = @min(s.lone_cold, @as(u32, @intCast(chance.len))) }; // the cap wins
    // the prices and the counts are the round's temporaries: a lone tree prices at most 17 widths, 16 bytes each
    var buf: [2048]u8 align(16) = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&buf);
    const due = s.cost_probe_after;
    if (!timed) s.cost_probe_after = std.math.maxInt(u64); // no time would close a trial: the next timed round takes it
    defer s.cost_probe_after = due;
    // least_rows 2: a lone tree drafts at least one node; a line through its sampled widths, not one timing
    const pick = try lone_costs.choose(e, fixed.allocator(), p, chance, 2, true);
    return .{ .nodes = pick.counts[0], .trial = pick.trial };
}

/// A lone prompt chunk's `n` tapped rows into `d`: its first `skip.*` rows are further than WIN from the prompt's end.
pub fn feedPrompt(d: anytype, taps: *anyopaque, n: u32, skip: *u32, row_bytes: usize) !void {
    const k = @min(n, skip.*);
    skip.* -= k;
    if (k > 0) d.skip(k); // skip(0) would drop the window the earlier chunks left
    if (k < n) try d.addTaps(@ptrFromInt(@intFromPtr(taps) + @as(usize, k) * row_bytes), n - k);
}

/// A finished lone stream files its calibration under its prompt's band, so the next stream starts priced.
pub fn retain(e: *lanes.Engine, s: *Stream) void {
    lone_costs.keep(e.gpa, lone_costs.slot(&e.lone_kept, s), s) catch {};
}

/// A complete lone round of `drafts` took `ms`: the rule blends it into the stream's table, and the trial's result.
pub fn measured(e: *lanes.Engine, s: *Stream, trial: ?u32, drafts: u32, ms: f64) !void {
    try e.rule.observeCost(drafts, ms, false, lone_costs.marked(lanes.windows.who(s), true));
    lone_costs.observe(s, trial, drafts + 1, ms);
}

/// One lone round of `s` from `pending`: a tree grown at the cap and cut to the width `e` prices (none: a fixed tree).
pub fn lone(comptime D: type, comptime now: fn () f64, b: anytype, d: *D.Drafter, e: ?*lanes.Engine, s: *Stream, pending: u32, skip: *bool, drawer: ?D.Draw, note: ?D.Note, out: *[16]u32) !D.Round {
    const x = e orelse {
        const round = try D.treeRound(d, pending, b.block - 1, b.nodes, drawer, note, out);
        s.rounds += 1;
        return round;
    };
    const t0 = now();
    try seed(x, s); // before the first grow: a new cold stream grows its prior, not the cap
    // a cold band draws its prior alone: the host grows no node that no round will verify
    const cap = priced(b.nodes).?;
    const g = try D.grow(d, pending, b.block - 1, if (s.lone_cold > 0) @min(s.lone_cold, cap) else cap, drawer);
    var chance: [15]f64 = undefined;
    chances(&b.landing, s.sampling != null, g.par[1..], g.own[1..], chance[0..g.n]);
    // the first round has the prefill switch, the one after a cold restart no drafter context: neither is timed
    const timed = s.rounds > 0 and !skip.*;
    const pick = try width(x, s, chance[0..g.n], timed);
    const round = try D.settle(d, &g, pick.nodes, drawer, note, out);
    try b.runner.d.sync(); // the round as the stream pays it, taps included
    const ms = (now() - t0) * 1e3;
    s.rounds += 1;
    b.landing.observeTree(s.sampling != null, g.par[1..], g.own[1..], round.drafted, round.path[0..round.rows]);
    if (timed) try measured(x, s, pick.trial, round.drafted, ms);
    skip.* = false;
    return round;
}

/// A lone round's accepted drafts and its terminal token, committed to `s` with their logprob rows (none: no logprobs).
pub fn land(gpa: Allocator, s: *Stream, round: anytype, rows: []const lanes.LogprobRow) !void {
    s.drafted += round.drafted;
    s.accepted += round.accepted;
    var landed: [17]u32 = undefined;
    const n = round.tokens.len - 1;
    @memcpy(landed[0..n], round.tokens[1..]);
    landed[n] = round.terminal;
    _ = try s.commit(gpa, landed[0 .. n + 1], rows);
}

/// `M`: the drafter's module (Drafter, Block, Absorb, TOPK, WIN); `H`: the lane target it reads slots and taps from.
pub fn Adapter(comptime M: type, comptime H: type) type {
    return struct {
        const Self = @This();
        d: *M.Drafter,
        host: *H,
        chain: [H.max_slots][16]u32 = undefined, // each slot's drafts for its next window (a chain or a tree)
        chain_par: [H.max_slots][16]i32 = undefined, // and each one's parent (-1: the pending token)
        chain_n: [H.max_slots]u32 = @splat(0),

        pub fn drafter(a: *Self) dr.Drafter {
            return .{ .kind = "DFlash2", .ptr = a, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .tree = treeFn } };
        }

        fn cast(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }

        fn slot(a: *const Self, s: *const Stream) !u32 {
            return a.host.slotOf(s) orelse error.UnknownStream;
        }

        fn tapsFn(_: *anyopaque) []const u32 {
            return &H.tap_layers;
        }

        /// The lane target's own drafting facts before the move: a block's drafts, every stream in one batch.
        fn factsFn(ptr: *anyopaque) dr.Facts {
            const a = cast(ptr);
            return .{ .depth = a.host.block - 1, .step_ms = H.draft_step_ms, .plain_guard = true, .batched = true, .draft_kv = .{ .bytes = M.Drafter.ctxBytes(), .dtype = .bf16 } };
        }

        /// The slot's context is the target's: its prompt pass resets it or restores a kept one.
        fn openFn(_: *anyopaque, _: *Stream) anyerror!void {}

        fn releaseFn(ptr: *anyopaque, s: *Stream) void {
            const a = cast(ptr);
            if (a.host.slotOf(s)) |sl| a.chain_n[sl] = 0;
        }

        /// Prompt rows a call at a time as the prompt pass made them, kept rows of a round in one batched pass.
        fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
            const a = cast(ptr);
            var multi: [16]M.Absorb = undefined;
            var n: usize = 0;
            for (items) |it| {
                const sl = try a.slot(it.stream);
                a.chain_n[sl] = 0;
                const f = it.features;
                if (f.space != .device or f.dtype != .bf16 or f.row_bytes != H.tap_row) return error.DraftFeaturesUnsupported;
                const taps: *anyopaque = @ptrFromInt(f.buffer + f.offset);
                if (it.prompt) {
                    try a.prompt(sl, it.stream, it.start, f.rows, taps);
                    continue;
                }
                if (n == multi.len) return error.TooManyBlocks;
                multi[n] = .{ .slot = sl, .taps = taps, .n = if (it.rows) |r| @intCast(r.len) else f.rows, .rows = it.rows };
                n += 1;
            }
            try a.d.absorbMulti(multi[0..n]);
        }

        /// Prompt rows [from, from + rows); the last prompt row goes with its chunk, rows further than WIN are skipped.
        fn prompt(a: *Self, sl: u32, s: *const Stream, from: u64, rows: u32, taps: *anyopaque) !void {
            const d = a.d;
            try d.use(sl);
            const len: u64 = s.prompt_len;
            var n: u64 = rows;
            if (from + n <= d.end()) return; // the prompt's last row, taken with its chunk
            if (from != d.end()) return error.DraftContextGap;
            if (from + n + 1 == len) if (a.host.promptTail(sl)) |t| {
                if (t.start <= from and t.start + t.rows == len) n += 1; // that chunk's taps hold the last row too
            };
            const k = @min(n, (len -| M.WIN) -| from);
            if (k > 0) d.skip(@intCast(k)); // skip(0) would drop the window the earlier chunks left
            if (k < n) try d.addTaps(@ptrFromInt(@intFromPtr(taps) + k * H.tap_row), @intCast(n - k));
        }

        /// Every stream's lattice in one drafter pass, then its chain (few drafts) or tree, keyed if sampled.
        fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
            const a = cast(ptr);
            const d = a.d;
            const block = a.host.block;
            var blocks: [16]M.Block = undefined;
            var asked: [16]u32 = undefined;
            var holds: [16]*const dr.Hold = undefined;
            var ni: usize = 0;
            var depth: u32 = 0;
            for (items) |*it| {
                const sl = try a.slot(it.stream);
                a.chain_n[sl] = 0;
                if (it.depth == 0 or ni == blocks.len) continue;
                blocks[ni] = .{ .slot = sl, .pending = it.pending };
                asked[ni] = @min(it.depth, a.host.nodes);
                holds[ni] = it;
                depth = @max(depth, @min(asked[ni], block - 1));
                ni += 1;
            }
            if (ni == 0) return;
            for (items) |it| if (it.depth > 0) {
                try d.use(try a.slot(it.stream));
                if (d.end() + 1 != it.position) return error.BadDraftPosition;
            };
            try d.latticeMulti(blocks[0..ni], depth);
            for (blocks[0..ni], asked[0..ni], holds[0..ni], 0..) |b, n, h, i| {
                d.take(i);
                var noise: [16][M.TOPK]f64 = undefined;
                const sp = h.sampling;
                if (sp) |x| for (0..depth) |dd| for (0..M.TOPK) |j| {
                    noise[dd][j] = -@log(-@log(lanes.sampling.uniform(x.seed, h.position + dd, d.cand[dd][j])));
                };
                if (n < TREE_MIN) { // few drafts: a chain goes deeper than a tree of siblings
                    d.chain(b.pending, n, a.chain[b.slot][0..n]);
                    for (a.chain_par[b.slot][0..n], 0..) |*x, j| x.* = @as(i32, @intCast(j)) - 1;
                    a.chain_n[b.slot] = n;
                    continue;
                }
                a.chain_n[b.slot] = d.tree(b.pending, n, if (sp != null) &noise else null, if (sp) |x| x.temperature else 1.0, a.chain[b.slot][0..n], a.chain_par[b.slot][0..n]);
            }
        }

        fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
            const a = cast(ptr);
            for (streams, out) |s, o| {
                const sl = try a.slot(s);
                if (o.len > a.chain_n[sl]) return error.DraftHeldFewer;
                @memcpy(o, a.chain[sl][0..o.len]);
            }
        }

        /// A slot's held drafts as host tokens and parents (taken: the next window spends them).
        fn treeFn(ptr: *anyopaque, s: *Stream, gpa: Allocator) anyerror!?Held {
            const a = cast(ptr);
            const sl = a.host.slotOf(s) orelse return null;
            const n = a.chain_n[sl];
            a.chain_n[sl] = 0;
            const tokens = try gpa.dupe(u32, a.chain[sl][0..n]);
            errdefer gpa.free(tokens);
            const parents = try gpa.dupe(i32, a.chain_par[sl][0..n]);
            return .{ .count = n, .tokens = tokens, .parents = parents };
        }
    };
}
