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
        /// Optional stacked taps for a batched frame. Without them, absorb first and stack only the blocks.
        taps_stacked: ?*const fn (ptr: *anyopaque, streams: []const *L.Stream, starts: []const u64, counts: []const u32) anyerror!op.View = null,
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

/// Rows one append takes unless the target's ops take more (`absorb_rows`); longer spans go in pieces.
pub const chunk = 128;
/// The most any target's append takes.
pub const most_absorb = 512;
/// Streams batched into one stacked DFlash2 absorb+block frame, unless the target's ops take more (`stack`).
pub const max_batch = 4;
const most_stack = execution.max_streams;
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
        const Entry = struct { stream: ?*L.Stream = null, context: op.Context = .{ .cache = 0, .begin = 0, .end = 0 }, held: [15]u32 = undefined, scores: [15]f64 = undefined, count: u32 = 0 };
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
        stack: u32 = max_batch, // streams a batched frame stacks at most
        absorb_rows: u32 = chunk, // rows one append takes at most
        absorb_streams: u32 = 1, // streams whose rows one append stacks at most, ahead of their blocks (`taps_stacked`)
        /// Rows a reader in a round of exactly two drafting readers (0: off, every round keeps the stock block).
        pair_block: u32 = 0,
        pair_rounds: u64 = 0, // rounds drafted in one shared pass of 2 x `pair_block` rows
        coupled_verify: bool = false,
        stream_bytes: usize = 0, // per-slot draft cache device bytes once opened (Facts.stream_bytes)
        lazy_rows: u32 = 0, // rows a round without drafts may owe, where the target keeps them (Facts.lazy_rows)
        shared_costs: []const L.config.Cost = &.{}, // the target's round ms by rows, timed at load (Facts.shared_costs)
        hold_costs: []const L.hold_price.HoldCost = &.{}, // blocks' ms by how many share a pass (Facts.hold_costs)
        hold_row_ms: f64 = 0, // and a context row's (Facts.hold_row_ms)
        verify_row_ms: f64 = 0, // the target's own, behind each verified row (Facts.verify_row_ms)
        shared_most: u32 = 0, // the most streams a shared round holds blocks for (Facts.shared_most)
        copy_first: bool = false, // a stream with a copy ahead holds no block (Facts.copy_first)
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
            return .{ .kind = "DFlash2", .lazy = d.lazy_rows > 0, .ptr = d, .vtable = &vtable };
        }
        const vtable: dr.Drafter.VTable = .{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .draft_round = draftRound, .held = held, .chances = chances, .release = release };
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
                .lazy_rows = d.lazy_rows,
                .shared_costs = d.shared_costs,
                .hold_costs = d.hold_costs,
                .hold_row_ms = d.hold_row_ms,
                .verify_row_ms = d.verify_row_ms,
                .shared_most = d.shared_most,
                .copy_first = d.copy_first,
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
        /// The next rows of several streams, on their way into one append.
        const Pass = struct {
            entries: [most_stack]*Entry = undefined,
            spans: [most_stack]Span = undefined,
            positions: [most_absorb]u64 = undefined,
            n: u32 = 0,
            rows: u32 = 0,

            fn add(x: *Pass, e: *Entry, rows: u32) void {
                x.entries[x.n] = e;
                x.spans[x.n] = .{ .stream = x.n, .first = x.rows, .rows = rows };
                for (x.positions[x.rows..][0..rows], e.context.end..) |*q, at| q.* = at;
                x.n += 1;
                x.rows += rows;
            }
            fn run(x: *Pass, d: *Self) !void {
                const n = x.n;
                const positions = x.positions[0..x.rows];
                var streams: [most_stack]*L.Stream = undefined;
                var starts: [most_stack]u64 = undefined;
                var counts: [most_stack]u32 = undefined;
                var contexts: [most_stack]op.Context = undefined;
                var nexts: [most_stack]op.Context = undefined;
                for (x.entries[0..n], x.spans[0..n], 0..) |e, s, k| {
                    streams[k], starts[k], counts[k], contexts[k] = .{ e.stream.?, e.context.end, s.rows, e.context };
                    const end = e.context.end + s.rows;
                    nexts[k] = .{ .cache = e.context.cache, .begin = @max(e.context.begin, end -| (d.graph.config.span() - 1)), .end = end };
                }
                if (n == 1) {
                    const view = try d.source.taps(d.source.ptr, streams[0], starts[0], counts[0]);
                    try execution.append(d.ops, d.graph, d.preparation, contexts[0], view, positions, nexts[0]);
                } else if (n > 1) {
                    const view = try d.source.taps_stacked.?(d.source.ptr, streams[0..n], starts[0..n], counts[0..n]);
                    try execution.appendStacked(d.ops, d.graph, d.preparation, contexts[0..n], .{ .taps = view, .positions = positions, .spans = x.spans[0..n] }, nexts[0..n]);
                }
                for (x.entries[0..n], nexts[0..n]) |e, next| e.context = next;
                x.n = 0;
                x.rows = 0;
            }
        };
        /// Committed rows in order, a stream's back-to-back items as one; held rows are skipped, a gap is refused.
        fn absorb(p: *anyopaque, items: []const dr.Absorb) !void {
            const d = of(p);
            const most = std.math.clamp(d.absorb_rows, 1, most_absorb);
            const among = if (d.source.taps_stacked == null) 1 else std.math.clamp(d.absorb_streams, 1, most_stack);
            var pass: Pass = .{};
            var joined: ?u64 = null; // where a run of one stream's back-to-back items began
            for (items, 1..) |item, after| {
                const e = try d.entry(item.stream);
                e.count = 0;
                if (item.rows != null) return error.DFlash2TreeRows;
                if (std.mem.indexOfScalar(*Entry, pass.entries[0..pass.n], e) != null) try pass.run(d);
                const start = joined orelse item.start;
                joined = null;
                if (after < items.len and items[after].stream == item.stream and items[after].rows == null and items[after].start == item.start + item.features.rows) {
                    joined = start;
                    continue;
                }
                const end = item.start + item.features.rows;
                if (end <= e.context.end) continue;
                const span: u64 = d.graph.config.span();
                // nothing kept yet (new or resumed stream): start at its first row or last window's if later
                const first = @max(start, end -| (span - 1));
                if (e.context.begin == e.context.end and first > e.context.end) e.context = .{ .cache = e.context.cache, .begin = first, .end = first };
                if (start > e.context.end) return error.DFlash2ContextGap;
                var from = e.context.end;
                while (from < end) {
                    const n: u32 = @intCast(@min(most - pass.rows, end - from));
                    pass.add(e, n);
                    from += n;
                    if (pass.rows == most or pass.n == among) try pass.run(d);
                }
            }
            try pass.run(d);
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
            var noise_ctx: KeyedNoise = .{ .seed = 0, .coupled = d.coupled_verify };
            var opts: selector.Options = .{ .nodes = n, .children = 1, .edge = 1, .noise_weight = 1 };
            if (sampling) |s| if (std.math.isFinite(s.temperature) and s.temperature > 0) {
                noise_ctx.seed = s.seed;
                opts.temperature = @max(s.temperature, 1e-6);
                opts.noise = .{ .ptr = &noise_ctx, .draw = KeyedNoise.draw };
            };
            var tree = try selector.propose(d.gpa, d.graph, lattice, pending, position, opts);
            defer tree.deinit();
            // one child a node: a chain, each draft under the one before it
            for (tree.tokens, tree.parents, tree.scores, 0..) |token, parent, score, i| {
                if (parent != @as(i32, @intCast(i)) - 1) break;
                e.held[i] = token;
                e.scores[i] = score;
                e.count += 1;
            }
        }
        /// Single-stream or batched decode round: absorb committed rows and run draft blocks in one frame.
        fn draftRound(p: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) !void {
            const d = of(p);
            if (absorbs.len == 1 and holds.len == 1 and absorbs[0].stream == holds[0].stream and absorbs[0].rows == null and holds[0].depth > 0 and holds[0].lanes == null) {
                const a_item = absorbs[0];
                const h_item = holds[0];
                const e = try d.entry(a_item.stream);
                const end = a_item.start + a_item.features.rows;
                if (end > e.context.end and a_item.start <= e.context.end and end - e.context.end <= chunk and h_item.position == end + 1) {
                    e.count = 0;
                    const n: u32 = @intCast(end - e.context.end);
                    var positions: [chunk]u64 = undefined;
                    for (positions[0..n], 0..) |*q, i| q.* = e.context.end + i;
                    const view = try d.source.taps(d.source.ptr, a_item.stream, e.context.end, n);
                    const span: u64 = d.graph.config.span();
                    const next: op.Context = .{ .cache = e.context.cache, .begin = @max(e.context.begin, end -| (span - 1)), .end = end };
                    var lattice = try execution.appendBlock(d.ops, d.graph, d.preparation, e.context, view, positions[0..n], next, h_item.pending, d.graph.config.block);
                    defer lattice.deinit();
                    e.context = next;
                    return d.select(e, lattice, h_item.pending, h_item.position, @min(h_item.depth, d.depth), h_item.sampling);
                }
            }
            const pair = pairBlock(d.pair_block, d.graph.config.block, holds);
            // rows that share no frame with their blocks: absorbed first, then the blocks stacked alone
            const left: []const dr.Absorb = if (d.batched and (d.source.taps_stacked == null or d.absorb_streams > 1)) &.{} else absorbs;
            if (left.len < absorbs.len) try absorb(p, absorbs);
            if (d.batched and holds.len >= 2 and left.len <= round_capacity and holds.len <= round_capacity) {
                if (try d.draftRoundBatched(left, holds, pair orelse d.graph.config.block)) return;
            }
            if (left.len > 0) try absorb(p, left);
            if (holds.len > 0) try hold(p, holds);
        }
        /// The shared pass's rows a reader: `pair` only for exactly two readers each drafting fewer than `pair`.
        pub fn pairBlock(pair: u32, stock: u32, holds: []const dr.Hold) ?u32 {
            if (pair == 0 or pair >= stock or holds.len != 2) return null;
            for (holds) |h| if (h.depth == 0 or h.depth >= pair) return null;
            return pair;
        }
        fn draftRoundBatched(d: *Self, absorbs: []const dr.Absorb, holds: []const dr.Hold, block: u32) anyerror!bool {
            const span: u64 = d.graph.config.span();
            if (block < 2 or block > 16 or d.stack > most_stack or d.stack * block > chunk) return false;
            var matched: [round_capacity]bool = @splat(false);
            var hold_abs: [round_capacity]?usize = @splat(null);
            for (holds, 0..) |h_item, hi| {
                if (h_item.depth == 0 or h_item.lanes != null) return false;
                const e = try d.entry(h_item.stream);
                for (absorbs, 0..) |a_item, ai| {
                    if (a_item.stream != h_item.stream) continue;
                    if (matched[ai] or a_item.rows != null) return false;
                    const end = a_item.start + a_item.features.rows;
                    if (end > e.context.end and (a_item.start > e.context.end or end - e.context.end > chunk)) return false;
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
                const take = @min(d.stack, holds.len - off);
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
                var entries_b: [most_stack]*Entry = undefined;
                var nexts: [most_stack]op.Context = undefined;
                var streams_b: [most_stack]execution.Stream = undefined;
                var abs_streams: [most_stack]*L.Stream = undefined;
                var abs_starts: [most_stack]u64 = undefined;
                var abs_counts: [most_stack]u32 = undefined;
                var spans_b: [most_stack]Span = undefined;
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
                        const end = a_item.start + a_item.features.rows;
                        if (end > e.context.end) {
                            const add_n: u32 = @intCast(end - e.context.end);
                            if (total_abs + add_n > chunk) {
                                can_batch = false;
                                break;
                            }
                            abs_streams[abs_n] = h_item.stream;
                            abs_starts[abs_n] = e.context.end;
                            abs_counts[abs_n] = add_n;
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
                var txs: [most_stack]u64 = undefined;
                var tx_made: usize = 0;
                errdefer for (0..tx_made) |k| d.ops.vtable.context_abort(d.ops.ptr, txs[k]);
                for (0..take) |k| {
                    txs[k] = try d.ops.vtable.context_begin(d.ops.ptr, entries_b[k].context);
                    tx_made += 1;
                }
                if (abs_n > 0) {
                    const taps_view = try d.source.taps_stacked.?(d.source.ptr, abs_streams[0..abs_n], abs_starts[0..abs_n], abs_counts[0..abs_n]);
                    try execution.encodeStacked(d.ops, d.graph, d.preparation, frame, .{ .taps = taps_view, .positions = positions[0..total_abs], .spans = spans_b[0..abs_n] });
                }
                for (0..take) |k| try d.ops.vtable.context_stage(d.ops.ptr, txs[k], frame, nexts[k]);
                const output = try execution.encodeStreams(d.ops, d.graph, d.preparation, streams_b[0..take], frame, block, &.{});
                d.pair_rounds += @intFromBool(block != d.graph.config.block);
                var out_lattices: [most_stack]op.Lattice = undefined;
                try d.ops.vtable.lattices(d.ops.ptr, frame, output.head, output.projected, d.graph.config, block, out_lattices[0..take]);
                defer for (out_lattices[0..take]) |*l| l.deinit();
                for (out_lattices[0..take]) |l| try l.check(d.graph.config);
                for (0..take) |k| {
                    d.ops.vtable.context_abort(d.ops.ptr, txs[k]); // frame completed: clears stage mark
                    entries_b[k].context = nexts[k];
                    const h_item = holds[off + k];
                    try d.select(entries_b[k], out_lattices[k], h_item.pending, h_item.position, @min(h_item.depth, d.depth), h_item.sampling);
                }
                off += take;
            }
            return true;
        }
        /// One block a stream: its lattice's best chain past the pending token, `depth` drafts at most.
        fn hold(p: *anyopaque, items: []const dr.Hold) !void {
            const d = of(p);
            for (items) |item| {
                const e = try d.entry(item.stream);
                e.count = 0;
                if (item.depth == 0) continue;
                if (item.lanes != null) return error.DFlash2TreeRows;
                if (e.context.end == 0 or item.position != e.context.end + 1) return error.DFlash2Position;
                const n = @min(item.depth, d.depth);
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
        /// Each held draft's chance to land with every one before it, as the selector scored the chain.
        fn chances(p: *anyopaque, s: *L.Stream, out: []f64) !bool {
            const e = try of(p).entry(s);
            if (out.len > e.count) return false;
            for (out, e.scores[0..out.len]) |*o, score| o.* = @exp(score);
            return true;
        }
        fn release(p: *anyopaque, s: *L.Stream) void {
            const e = of(p).entry(s) catch return;
            e.* = .{};
        }
    };
}
