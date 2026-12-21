//! A DFlash2 drafter on the lanes seam: it reads the target's tapped rows, proposes through op.Ops, never commits.
const std = @import("std");
const op = @import("operators.zig");
const execution = @import("execution.zig");
const Span = std.meta.Elem(@FieldType(execution.Stacked, "spans"));
const selector = @import("selector.zig");
const dw = @import("weights.zig");

/// A stream's committed tap rows and its draft caches, both owned by the target side.
pub fn Source(comptime L: type) type {
    return struct {
        ptr: *anyopaque,
        /// Positions [start, start + count) as rows of every tap in id order (`tapWidth` columns).
        taps: *const fn (ptr: *anyopaque, s: *L.Stream, start: u64, count: u32) anyerror!op.View,
        /// The stream's draft key/value caches (a nonzero handle), empty for a new stream.
        cache: *const fn (ptr: *anyopaque, s: *L.Stream) anyerror!u64,
        /// Optional multi-stream stacked tap copy into one contiguous view for batched absorb+block frames.
        taps_stacked: ?*const fn (ptr: *anyopaque, streams: []const *L.Stream, starts: []const u64, counts: []const u32) anyerror!op.View = null,
        /// Optional non-prefix tree path tap gather for single-stream absorb+block frames.
        taps_rows: ?*const fn (ptr: *anyopaque, s: *L.Stream, start: u64, rows: []const u32) anyerror!op.View = null,
        /// Optional multi-stream stacked tap copy with per-stream optional non-prefix tree rows.
        taps_stacked_rows: ?*const fn (ptr: *anyopaque, streams: []const *L.Stream, starts: []const u64, counts: []const u32, rows_list: []const ?[]const u32) anyerror!op.View = null,
    };
}

fn mix64(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn uniform24(seed: u64, stream_id: u64, abs_pos: u32, vocab_id: u32) f32 {
    @setFloatMode(.strict);
    var h = mix64(seed +% 0x9E3779B97F4A7C15);
    if (stream_id != 0) h = mix64(h ^ (stream_id *% 0x9E3779B97F4A7C15 +% 0x2545F4914F6CDD1D));
    const x = mix64(mix64(h ^ (@as(u64, abs_pos) *% 0xD1B54A32D192ED03)) ^ @as(u64, vocab_id));
    const u: f32 = (@as(f32, @floatFromInt(@as(u32, @intCast(x >> 40)))) + 0.5) * (1.0 / 16777216.0);
    return @min(u, @as(f32, @bitCast(@as(u32, 0x3F7F_FFFF))));
}

/// Rows one append takes (the device absorb pass's limit); longer spans go in pieces.
pub const chunk = 256;
/// Streams batched into one stacked DFlash2 absorb+block frame.
pub const max_batch = 4;
/// TF_QWEN4_DFLASH_SHARED_2=1: block rows a reader takes in a shared pass of exactly two (8 rows in all).
pub const pair_rows = 4;
pub fn Drafter(comptime L: type) type {
    return drafterType(L, null);
}

/// Bound request storage while keeping the same four-reader microbatches and per-stream arithmetic.
pub fn BoundedDrafter(comptime L: type, comptime capacity: usize) type {
    return drafterType(L, capacity);
}

fn drafterType(comptime L: type, comptime capacity: ?usize) type {
    const round_capacity = capacity orelse 32;
    if (round_capacity == 0) @compileError("drafter capacity must be positive");
    const dr = L.drafter;
    return struct {
        const Self = @This();
        /// A stream's draft context: committed taps [begin, end); its pending token sits at `end`.
        const Entry = struct {
            stream: ?*L.Stream = null,
            context: op.Context = .{ .cache = 0, .begin = 0, .end = 0 },
            held: [63]u32 = undefined,
            parents: [63]i32 = @splat(-1),
            chances: [63]f64 = @splat(0),
            count: u32 = 0,
            is_tree: bool = false,
        };
        gpa: std.mem.Allocator,
        ops: op.Ops,
        graph: *const dw.Graph,
        source: Source(L),
        depth: u32,
        step_ms: f64,
        /// Draft only in rounds of one live stream (shared Qwen4 MoE rounds run faster plain, as default MTP).
        lone_only: bool = false,
        /// Ops supports batched `encodeStacked` + `encodeStreams` + `lattices` in one frame.
        batched: bool = false,
        /// Rows a reader in a round of exactly two drafting readers (0: off, every round keeps the stock block).
        pair_block: u32 = 0,
        pair_rounds: u64 = 0, // rounds drafted in one shared pass of 2 x `pair_block` rows
        coupled_verify: bool = false,
        stream_bytes: usize = 0, // per-slot draft cache device bytes once opened (Facts.stream_bytes)
        window_costs: []const L.config.Cost = &.{},
        shared_costs: []const L.config.Cost = &.{},
        /// When > 0, propose best-first coupled Gumbel trees of up to `tree_nodes` nodes and expose tree()/chances().
        tree_nodes: u32 = 0,
        shared_cap: u32 = 0,
        c4_cap: u32 = 0,
        shared_blk_c2: u32 = 0,
        shared_blk_c4: u32 = 0,
        block_sampled: u32 = 0,
        tree_children: u32 = 4,
        tree_tau: f64 = 1.6,
        tree_edge: f64 = 1.0,
        tree_edge0: f64 = 1.0,
        tree_tau_slope: f64 = 0.0,
        tree_soft_p: f64 = 0.0,
        tree_depth_decay: f64 = 1.0,
        tree_noise: f64 = 1.0,
        tree_noise_slope: f64 = 0.0,
        tree_chance_scale: f64 = 1.0,
        top_p_slack: f64 = 0.01,
        preparation: op.Preparation = .{ .mode = .bf16_reference },
        entries: []Entry, // one a target slot: every admitted stream can draft at once

        pub fn init(gpa: std.mem.Allocator, ops: op.Ops, graph: *const dw.Graph, source: Source(L), depth: u32, step_ms: f64, streams: usize) !Self {
            try graph.config.check();
            if (depth == 0 or depth > graph.config.depth()) return error.DFlash2Depth;
            if (streams == 0 or (capacity != null and streams > capacity.?)) return error.DFlash2Streams;
            const entries = try gpa.alloc(Entry, streams);
            @memset(entries, .{});
            return .{ .gpa = gpa, .ops = ops, .graph = graph, .source = source, .depth = depth, .step_ms = step_ms, .entries = entries };
        }
        pub fn deinit(d: *Self) void {
            d.gpa.free(d.entries);
        }
        pub fn drafter(d: *Self) dr.Drafter {
            return .{ .kind = "DFlash2", .ptr = d, .vtable = &vtable };
        }
        const vtable: dr.Drafter.VTable = .{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .draft_round = draftRound, .held = held, .release = release, .tree = treeFn, .chances = chancesFn };
        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        fn taps(p: *anyopaque) []const u32 {
            return of(p).graph.config.tapIds();
        }
        fn facts(p: *anyopaque) dr.Facts {
            const d = of(p);
            return .{
                .fixed_block = true,
                .depth = d.depth,
                .step_ms = d.step_ms,
                .stream_bytes = d.stream_bytes,
                .plain_guard = false,
                .batched = d.batched,
                .shared_heads = !d.lone_only,
                .prompt_reach = d.graph.config.span() - 1,
                .window_costs = d.window_costs,
                .shared_costs = d.shared_costs,
                .tree_nodes = d.tree_nodes,
                .shared_cap = d.shared_cap,
            };
        }
        fn entry(d: *Self, s: *const L.Stream) !*Entry {
            for (d.entries) |*e| if (e.stream == s) return e;
            return error.DFlash2UnknownStream;
        }
        fn open(p: *anyopaque, s: *L.Stream) !void {
            const d = of(p);
            const e = d.entry(s) catch for (d.entries) |*e| {
                if (e.stream == null) break e;
            } else return error.DFlash2TooManyStreams;
            const cache = try d.source.cache(d.source.ptr, s);
            if (cache == 0) return error.DFlash2Cache;
            e.* = .{ .stream = s, .context = .{ .cache = cache, .begin = 0, .end = 0 } };
        }
        /// Committed rows in order; rows already held are skipped, a gap is refused.
        fn absorb(p: *anyopaque, items: []const dr.Absorb) !void {
            const d = of(p);
            for (items) |item| {
                const e = try d.entry(item.stream);
                e.count = 0;
                e.is_tree = false;
                const span: u64 = d.graph.config.span();
                if (item.rows) |rs| {
                    const gather = d.source.taps_rows orelse return error.DFlash2TreeRows;
                    if (rs.len == 0 or rs.len > chunk) return error.DFlash2TreeRows;
                    const end = item.start + rs.len;
                    if (end <= e.context.end) continue;
                    if (item.start != e.context.end) return error.DFlash2ContextGap;
                    var positions: [chunk]u64 = undefined;
                    for (positions[0..rs.len], 0..) |*q, i| q.* = e.context.end + i;
                    const view = try gather(d.source.ptr, item.stream, item.start, rs);
                    const next: op.Context = .{ .cache = e.context.cache, .begin = @max(e.context.begin, end -| (span - 1)), .end = end };
                    try execution.append(d.ops, d.graph, d.preparation, e.context, view, positions[0..rs.len], next);
                    e.context = next;
                    continue;
                }
                const end = item.start + item.features.rows;
                if (end <= e.context.end) continue;
                // nothing kept yet (new or resumed stream): start at its first row or last window's if later
                const first = @max(item.start, end -| (span - 1));
                if (e.context.begin == e.context.end and first > e.context.end) e.context = .{ .cache = e.context.cache, .begin = first, .end = first };
                if (item.start > e.context.end) return error.DFlash2ContextGap;
                var positions: [chunk]u64 = undefined;
                while (e.context.end < end) {
                    const n: u32 = @intCast(@min(chunk, end - e.context.end));
                    for (positions[0..n], 0..) |*q, i| q.* = e.context.end + i;
                    const view = try d.source.taps(d.source.ptr, item.stream, e.context.end, n);
                    const last = e.context.end + n;
                    const next: op.Context = .{ .cache = e.context.cache, .begin = @max(e.context.begin, last -| (span - 1)), .end = last };
                    try execution.append(d.ops, d.graph, d.preparation, e.context, view, positions[0..n], next);
                    e.context = next;
                }
            }
        }
        fn makeSelectReq(d: *Self, pending: u32, position: u64, n: u32, sampling: ?L.Sampling) op.SelectReq {
            const is_sampled = if (sampling) |s| (std.math.isFinite(s.temperature) and s.temperature > 0) else false;
            const use_tree = d.tree_nodes > 0 and is_sampled and d.tree_children > 1;
            const max_n: u32 = if (use_tree) @min(n, d.tree_nodes) else @min(n, d.depth);
            var req: op.SelectReq = .{
                .anchor = pending,
                .first_position = position,
                .seed = 0,
                .nodes = @min(max_n, 63),
                .children = if (use_tree) d.tree_children else 1,
                .top_k = 0,
                .is_sampled = is_sampled,
                .use_tree = use_tree,
                .temperature = 1.0,
                .top_p = 1.0,
                .min_p = 0.0,
                .tau = @floatCast(if (is_sampled) d.tree_tau else 1.0),
                .edge = @floatCast(d.tree_edge),
                .noise_weight = @floatCast(d.tree_noise),
                .top_p_slack = @floatCast(d.top_p_slack),
                .edge0 = @floatCast(d.tree_edge0),
                .tau_slope = @floatCast(if (is_sampled) d.tree_tau_slope else 0.0),
                .soft_p = @floatCast(if (is_sampled) d.tree_soft_p else 0.0),
                .depth_decay = @floatCast(if (is_sampled) d.tree_depth_decay else 1.0),
                .noise_slope = @floatCast(if (is_sampled) d.tree_noise_slope else 0.0),
                .chance_scale = @floatCast(if (is_sampled) d.tree_chance_scale else 1.0),
            };
            if (is_sampled) {
                const s = sampling.?;
                req.seed = s.seed;
                req.temperature = @floatCast(@max(s.temperature, 1e-6));
                req.top_k = s.top_k;
                req.top_p = @floatCast(s.top_p);
                req.min_p = @floatCast(s.min_p);
            }
            return req;
        }
        fn applySelectOut(e: *Entry, out: op.SelectOut, use_tree: bool) void {
            const k: usize = @min(out.count, 63);
            @memcpy(e.held[0..k], out.tokens[0..k]);
            @memcpy(e.parents[0..k], out.parents[0..k]);
            for (0..k) |i| e.chances[i] = @as(f64, out.chances[i]);
            e.count = @intCast(k);
            e.is_tree = use_tree and k > 0;
        }
        fn select(d: *Self, e: *Entry, lattice: op.Lattice, pending: u32, position: u64, n: u32, sampling: ?L.Sampling) !void {
            const KeyedNoise = struct {
                seed: u64,
                coupled: bool,
                fn draw(ptr: *anyopaque, pos: u64, tok: u32) anyerror!f64 {
                    const self: *const @This() = @ptrCast(@alignCast(ptr));
                    const u: f64 = if (self.coupled)
                        @as(f64, uniform24(self.seed, 0, @intCast(pos), tok))
                    else
                        @as(f64, L.gpu_full.raceUniform(self.seed, @intCast(pos), tok));
                    return -@log(-@log(u));
                }
            };
            const is_sampled = if (sampling) |s| (std.math.isFinite(s.temperature) and s.temperature > 0) else false;
            const use_tree = d.tree_nodes > 0 and is_sampled and d.tree_children > 1;
            var noise_ctx: KeyedNoise = .{ .seed = 0, .coupled = d.coupled_verify };
            var opts: selector.Options = if (use_tree) .{
                .nodes = @min(n, d.tree_nodes),
                .children = d.tree_children,
                .tau = d.tree_tau,
                .edge = d.tree_edge,
                .noise_weight = d.tree_noise,
            } else .{ .nodes = @min(n, d.depth), .children = 1, .tau = if (is_sampled) d.tree_tau else 1.0, .edge = d.tree_edge, .noise_weight = d.tree_noise };
            if (is_sampled) {
                const s = sampling.?;
                noise_ctx.seed = s.seed;
                opts.temperature = @max(s.temperature, 1e-6);
                opts.top_k = s.top_k;
                opts.top_p = s.top_p;
                opts.min_p = s.min_p;
                opts.noise = .{ .ptr = &noise_ctx, .draw = KeyedNoise.draw };
            }
            var tree = try selector.propose(d.gpa, d.graph, lattice, pending, position, opts);
            defer tree.deinit();
            e.count = 0;
            if (use_tree) {
                const k = @min(tree.tokens.len, 63);
                @memcpy(e.held[0..k], tree.tokens[0..k]);
                @memcpy(e.parents[0..k], tree.parents[0..k]);
                for (0..k) |i| e.chances[i] = std.math.clamp(@exp(tree.scores[i]), 0.0, 0.999);
                e.count = @intCast(k);
                e.is_tree = true;
            } else {
                // one child a node: a chain, each draft under the one before it
                for (tree.tokens, tree.parents, 0..) |token, parent, i| {
                    if (parent != @as(i32, @intCast(i)) - 1) break;
                    e.held[i] = token;
                    e.parents[i] = parent;
                    e.chances[i] = @exp(tree.scores[i]);
                    e.count += 1;
                }
                e.is_tree = false;
            }
        }
        /// Single-stream or batched decode round: absorb committed rows and run draft blocks in one frame.
        fn draftRound(p: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) !void {
            const d = of(p);
            const max_cap = @max(d.depth, d.tree_nodes);
            if (absorbs.len == 1 and holds.len == 1 and absorbs[0].stream == holds[0].stream and (absorbs[0].rows == null or d.source.taps_rows != null) and holds[0].depth > 0 and holds[0].lanes == null) {
                const a_item = absorbs[0];
                const h_item = holds[0];
                const e = try d.entry(a_item.stream);
                const keep_n: u32 = if (a_item.rows) |rs| @intCast(rs.len) else a_item.features.rows;
                const end = a_item.start + keep_n;
                const aligned = if (a_item.rows != null) a_item.start == e.context.end else a_item.start <= e.context.end;
                if (end > e.context.end and aligned and end - e.context.end <= chunk and h_item.position == end + 1) {
                    e.count = 0;
                    const n: u32 = @intCast(end - e.context.end);
                    var positions: [chunk]u64 = undefined;
                    for (positions[0..n], 0..) |*q, i| q.* = e.context.end + i;
                    const view = if (a_item.rows) |rs|
                        try d.source.taps_rows.?(d.source.ptr, a_item.stream, a_item.start, rs)
                    else
                        try d.source.taps(d.source.ptr, a_item.stream, e.context.end, n);
                    const span: u64 = d.graph.config.span();
                    const next: op.Context = .{ .cache = e.context.cache, .begin = @max(e.context.begin, end -| (span - 1)), .end = end };
                    const is_sampled = if (h_item.sampling) |s| (std.math.isFinite(s.temperature) and s.temperature > 0) else false;
                    const use_tree = d.tree_nodes > 0 and is_sampled and d.tree_children > 1;
                    const run_blk: u32 = if (use_tree and d.block_sampled >= 2 and d.block_sampled < d.graph.config.block) d.block_sampled else d.graph.config.block;
                    if (d.ops.vtable.select_trees) |sel_fn| {
                        const frame = try d.ops.vtable.begin(d.ops.ptr);
                        defer d.ops.vtable.release(d.ops.ptr, frame);
                        const tx = try d.ops.vtable.context_begin(d.ops.ptr, e.context);
                        errdefer d.ops.vtable.context_abort(d.ops.ptr, tx);
                        try execution.encodeStacked(d.ops, d.graph, d.preparation, frame, .{ .taps = view, .positions = positions[0..n], .spans = &.{.{ .stream = 0, .first = 0, .rows = n }} });
                        try d.ops.vtable.context_stage(d.ops.ptr, tx, frame, next);
                        const output = try execution.encodeStreams(d.ops, d.graph, d.preparation, &.{.{ .context = next, .anchor = h_item.pending }}, frame, run_blk, &.{});
                        const reqs = [1]op.SelectReq{d.makeSelectReq(h_item.pending, h_item.position, @min(h_item.depth, max_cap), h_item.sampling)};
                        var outs: [1]op.SelectOut = .{.{}};
                        try sel_fn(d.ops.ptr, frame, output.head, output.projected, d.graph.config, run_blk, &reqs, &outs);
                        d.ops.vtable.context_abort(d.ops.ptr, tx);
                        e.context = next;
                        applySelectOut(e, outs[0], reqs[0].use_tree);
                        return;
                    }
                    var lattice = try execution.appendBlock(d.ops, d.graph, d.preparation, e.context, view, positions[0..n], next, h_item.pending, run_blk);
                    defer lattice.deinit();
                    e.context = next;
                    return d.select(e, lattice, h_item.pending, h_item.position, @min(h_item.depth, max_cap), h_item.sampling);
                }
            }
            const pair = pairBlock(d.pair_block, d.graph.config.block, holds);
            var all_tree_sampled = d.tree_nodes > 0 and d.tree_children > 1 and holds.len > 0;
            for (holds) |h| {
                const sm = if (h.sampling) |s| (std.math.isFinite(s.temperature) and s.temperature > 0) else false;
                if (!sm) all_tree_sampled = false;
            }
            const stream_cap: u32 = if (all_tree_sampled and holds.len >= 4 and d.c4_cap > 0) d.c4_cap else if (holds.len >= 2 and d.shared_cap > 0) d.shared_cap else max_cap;
            const shared_blk: u32 = if (pair) |pb| pb else blk: {
                if (all_tree_sampled and holds.len == 2 and d.shared_blk_c2 >= 2 and d.shared_blk_c2 <= d.graph.config.block) {
                    break :blk d.shared_blk_c2;
                }
                if (all_tree_sampled and holds.len >= 4 and d.shared_blk_c4 >= 2 and d.shared_blk_c4 <= d.graph.config.block) {
                    break :blk d.shared_blk_c4;
                }
                if (stream_cap < d.graph.config.block and holds.len >= 2) {
                    var max_d: u32 = 0;
                    for (holds) |h| max_d = @max(max_d, @min(h.depth, stream_cap));
                    break :blk @min(d.graph.config.block, @max(@as(u32, 2), max_d + 1));
                }
                break :blk d.graph.config.block;
            };
            if (d.batched and (d.source.taps_stacked != null or d.source.taps_stacked_rows != null) and holds.len >= 2 and absorbs.len <= 32 and holds.len <= 32) {
                if (try d.draftRoundBatched(absorbs, holds, shared_blk, stream_cap)) return;
            }
            if (absorbs.len > 0) try absorb(p, absorbs);
            if (holds.len > 0) try hold(p, holds);
        }
        /// The shared pass's rows a reader: `pair` only for exactly two readers each drafting fewer than `pair`.
        pub fn pairBlock(pair: u32, stock: u32, holds: []const dr.Hold) ?u32 {
            if (pair == 0 or pair >= stock or holds.len != 2) return null;
            for (holds) |h| if (h.depth == 0 or h.depth >= pair) return null;
            return pair;
        }
        fn draftRoundBatched(d: *Self, absorbs: []const dr.Absorb, holds: []const dr.Hold, block: u32, stream_cap: u32) anyerror!bool {
            const span: u64 = d.graph.config.span();
            if (block < 2 or block > 16 or max_batch * block > chunk) return false;
            var matched: [round_capacity]bool = @splat(false);
            var hold_abs: [round_capacity]?usize = @splat(null);
            for (holds, 0..) |h_item, hi| {
                if (h_item.depth == 0 or h_item.lanes != null) return false;
                const e = try d.entry(h_item.stream);
                for (absorbs, 0..) |a_item, ai| {
                    if (a_item.stream != h_item.stream) continue;
                    if (matched[ai] or (a_item.rows != null and d.source.taps_stacked_rows == null)) return false;
                    const keep_n: u32 = if (a_item.rows) |rs| @intCast(rs.len) else a_item.features.rows;
                    const end = a_item.start + keep_n;
                    const bad_start = if (a_item.rows != null) a_item.start != e.context.end else a_item.start > e.context.end;
                    if (end > e.context.end and (bad_start or end - e.context.end > chunk)) return false;
                    matched[ai] = true;
                    hold_abs[hi] = ai;
                    break;
                }
            }
            // Any absorb without a matching batched hold runs first via the standard absorb path.
            for (absorbs, 0..) |a_item, ai| {
                if (!matched[ai]) try absorb(d, &.{a_item});
            }
            var off: usize = 0;
            while (off < holds.len) {
                const take = @min(max_batch, holds.len - off);
                if (take == 1) {
                    const hi = off;
                    if (hold_abs[hi]) |ai| {
                        try draftRound(d, &.{absorbs[ai]}, &.{holds[hi]});
                    } else {
                        try hold(d, &.{holds[hi]});
                    }
                    off += 1;
                    continue;
                }
                var entries_b: [max_batch]*Entry = undefined;
                var nexts: [max_batch]op.Context = undefined;
                var streams_b: [max_batch]execution.Stream = undefined;
                var abs_streams: [max_batch]*L.Stream = undefined;
                var abs_starts: [max_batch]u64 = undefined;
                var abs_counts: [max_batch]u32 = undefined;
                var abs_rows: [max_batch]?[]const u32 = @splat(null);
                var spans_b: [max_batch]Span = undefined;
                var positions: [chunk]u64 = undefined;
                var abs_n: usize = 0;
                var total_abs: u32 = 0;
                var can_batch = true;
                for (0..take) |k| {
                    const hi = off + k;
                    const h_item = holds[hi];
                    const e = try d.entry(h_item.stream);
                    entries_b[k] = e;
                    var next = e.context;
                    if (hold_abs[hi]) |ai| {
                        const a_item = absorbs[ai];
                        const keep_n: u32 = if (a_item.rows) |rs| @intCast(rs.len) else a_item.features.rows;
                        const end = a_item.start + keep_n;
                        if (end > e.context.end) {
                            const add_n: u32 = @intCast(end - e.context.end);
                            if (total_abs + add_n > chunk) {
                                can_batch = false;
                                break;
                            }
                            abs_streams[abs_n] = h_item.stream;
                            abs_starts[abs_n] = e.context.end;
                            abs_counts[abs_n] = add_n;
                            abs_rows[abs_n] = a_item.rows;
                            spans_b[abs_n] = .{ .stream = @intCast(k), .first = total_abs, .rows = add_n };
                            for (positions[total_abs..][0..add_n], 0..) |*q, i| q.* = e.context.end + i;
                            total_abs += add_n;
                            abs_n += 1;
                            next = .{ .cache = e.context.cache, .begin = @max(e.context.begin, end -| (span - 1)), .end = end };
                        }
                    }
                    if (next.end == 0 or h_item.position != next.end + 1 or h_item.pending >= d.graph.config.vocab or next.end - next.begin > span - 1) {
                        can_batch = false;
                        break;
                    }
                    nexts[k] = next;
                    streams_b[k] = .{ .context = next, .anchor = h_item.pending };
                }
                if (!can_batch) {
                    for (0..take) |k| {
                        const hi = off + k;
                        if (hold_abs[hi]) |ai| {
                            try draftRound(d, &.{absorbs[ai]}, &.{holds[hi]});
                        } else {
                            try hold(d, &.{holds[hi]});
                        }
                    }
                    off += take;
                    continue;
                }
                for (0..take) |k| entries_b[k].count = 0;
                const frame = try d.ops.vtable.begin(d.ops.ptr);
                defer d.ops.vtable.release(d.ops.ptr, frame);
                var txs: [max_batch]u64 = undefined;
                var tx_made: usize = 0;
                errdefer for (0..tx_made) |k| d.ops.vtable.context_abort(d.ops.ptr, txs[k]);
                for (0..take) |k| {
                    txs[k] = try d.ops.vtable.context_begin(d.ops.ptr, entries_b[k].context);
                    tx_made += 1;
                }
                if (abs_n > 0) {
                    const taps_view = if (d.source.taps_stacked_rows) |fn_sr|
                        try fn_sr(d.source.ptr, abs_streams[0..abs_n], abs_starts[0..abs_n], abs_counts[0..abs_n], abs_rows[0..abs_n])
                    else
                        try d.source.taps_stacked.?(d.source.ptr, abs_streams[0..abs_n], abs_starts[0..abs_n], abs_counts[0..abs_n]);
                    try execution.encodeStacked(d.ops, d.graph, d.preparation, frame, .{ .taps = taps_view, .positions = positions[0..total_abs], .spans = spans_b[0..abs_n] });
                }
                for (0..take) |k| try d.ops.vtable.context_stage(d.ops.ptr, txs[k], frame, nexts[k]);
                const output = try execution.encodeStreams(d.ops, d.graph, d.preparation, streams_b[0..take], frame, block, &.{});
                d.pair_rounds += @intFromBool(block != d.graph.config.block);
                if (d.ops.vtable.select_trees) |sel_fn| {
                    var reqs: [max_batch]op.SelectReq = undefined;
                    var outs: [max_batch]op.SelectOut = @splat(.{});
                    const max_cap = @max(d.depth, d.tree_nodes);
                    for (0..take) |k| {
                        const h_item = holds[off + k];
                        reqs[k] = d.makeSelectReq(h_item.pending, h_item.position, @min(@min(h_item.depth, max_cap), stream_cap), h_item.sampling);
                    }
                    try sel_fn(d.ops.ptr, frame, output.head, output.projected, d.graph.config, block, reqs[0..take], outs[0..take]);
                    for (0..take) |k| {
                        d.ops.vtable.context_abort(d.ops.ptr, txs[k]); // frame completed: clears stage mark
                        entries_b[k].context = nexts[k];
                        applySelectOut(entries_b[k], outs[k], reqs[k].use_tree);
                    }
                } else {
                    var out_lattices: [max_batch]op.Lattice = undefined;
                    try d.ops.vtable.lattices(d.ops.ptr, frame, output.head, output.projected, d.graph.config, block, out_lattices[0..take]);
                    defer for (out_lattices[0..take]) |*l| l.deinit();
                    for (out_lattices[0..take]) |l| try l.check(d.graph.config);
                    const max_cap = @max(d.depth, d.tree_nodes);
                    for (0..take) |k| {
                        d.ops.vtable.context_abort(d.ops.ptr, txs[k]); // frame completed: clears stage mark
                        entries_b[k].context = nexts[k];
                        const h_item = holds[off + k];
                        try d.select(entries_b[k], out_lattices[k], h_item.pending, h_item.position, @min(@min(h_item.depth, max_cap), stream_cap), h_item.sampling);
                    }
                }
                off += take;
            }
            return true;
        }
        /// One block a stream: its lattice's best chain past the pending token, `depth` drafts at most.
        fn hold(p: *anyopaque, items: []const dr.Hold) !void {
            const d = of(p);
            const max_cap = @max(d.depth, d.tree_nodes);
            for (items) |item| {
                const e = try d.entry(item.stream);
                e.count = 0;
                if (item.depth == 0) continue;
                if (item.lanes != null) return error.DFlash2TreeRows;
                if (e.context.end == 0 or item.position != e.context.end + 1) return error.DFlash2Position;
                const n = @min(item.depth, max_cap);
                if (d.ops.vtable.select_trees) |sel_fn| {
                    const frame = try d.ops.vtable.begin(d.ops.ptr);
                    defer d.ops.vtable.release(d.ops.ptr, frame);
                    const output = try execution.encodeStreams(d.ops, d.graph, d.preparation, &.{.{ .context = e.context, .anchor = item.pending }}, frame, d.graph.config.block, &.{});
                    const reqs = [1]op.SelectReq{d.makeSelectReq(item.pending, item.position, n, item.sampling)};
                    var outs: [1]op.SelectOut = .{.{}};
                    try sel_fn(d.ops.ptr, frame, output.head, output.projected, d.graph.config, d.graph.config.block, &reqs, &outs);
                    applySelectOut(e, outs[0], reqs[0].use_tree);
                    continue;
                }
                var lattice = try execution.forwardBlock(d.ops, d.graph, d.preparation, e.context, item.pending, d.graph.config.block);
                defer lattice.deinit();
                try d.select(e, lattice, item.pending, item.position, n, item.sampling);
            }
        }
        fn held(p: *anyopaque, streams: []const *L.Stream, out: []const []u32) !void {
            const d = of(p);
            for (streams, out) |s, o| {
                const e = try d.entry(s);
                if (o.len > e.count) return error.DFlash2HeldFewer;
                @memcpy(o, e.held[0..o.len]);
            }
        }
        fn treeFn(p: *anyopaque, s: *L.Stream, gpa: std.mem.Allocator) anyerror!?L.stream.Held {
            const d = of(p);
            if (d.tree_nodes == 0) return null;
            const e = d.entry(s) catch return null;
            if (e.count == 0) return null;
            const toks = try gpa.dupe(u32, e.held[0..e.count]);
            errdefer gpa.free(toks);
            if (!e.is_tree) return .{ .count = e.count, .tokens = toks, .parents = null };
            const pars = try gpa.dupe(i32, e.parents[0..e.count]);
            return .{ .count = e.count, .tokens = toks, .parents = pars };
        }
        fn chancesFn(p: *anyopaque, s: *L.Stream, out: []f64) anyerror!bool {
            const d = of(p);
            if (d.tree_nodes == 0) return false;
            const e = d.entry(s) catch return false;
            if (e.count == 0 or out.len > e.count) return false;
            @memcpy(out, e.chances[0..out.len]);
            return true;
        }
        fn release(p: *anyopaque, s: *L.Stream) void {
            const e = of(p).entry(s) catch return;
            e.* = .{};
        }
    };
}
