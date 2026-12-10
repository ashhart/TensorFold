//! A DFlash2 drafter on the lanes seam: it reads the target's tapped rows, proposes through op.Ops, never commits.
const std = @import("std");
const op = @import("qwen27_dflash").operators;
const execution = @import("qwen27_dflash").execution;
const Span = std.meta.Elem(@FieldType(execution.Stacked, "spans"));
const selector = @import("qwen27_dflash").selector;
const dw = @import("qwen27_dflash").weights;
const tree_sel = @import("dflash2_tree.zig");

/// A stream's committed tap rows and its draft caches, both owned by the target side.
pub fn Source(comptime L: type) type {
    return struct {
        ptr: *anyopaque,
        /// Positions [start, start + count) as rows of every tap in id order (`tapWidth` columns).
        taps: *const fn (ptr: *anyopaque, s: *L.Stream, start: u64, count: u32) anyerror!op.View,
        /// Scattered tree-kept tap rows `start + rows[i]` in path order; null if target has no tree gather.
        taps_rows: ?*const fn (ptr: *anyopaque, s: *L.Stream, start: u64, rows: []const u32) anyerror!op.View = null,
        /// Whether a tree this deep (pending row at depth 0) verifies exactly now; set with taps_rows.
        tree_ok: ?*const fn (ptr: *anyopaque, s: *L.Stream, max_depth: u32) bool = null,
        /// The stream's draft key/value caches (a nonzero handle), empty for a new stream.
        cache: *const fn (ptr: *anyopaque, s: *L.Stream) anyerror!u64,
        /// Optional multi-stream stacked tap copy into one contiguous view for batched absorb+block frames.
        taps_stacked: ?*const fn (ptr: *anyopaque, streams: []const *L.Stream, starts: []const u64, counts: []const u32) anyerror!op.View = null,
    };
}

/// Rows one append takes (the device absorb pass's limit); longer spans go in pieces.
pub const chunk = 128;
/// Streams batched into one stacked DFlash2 absorb+block frame.
pub const max_batch = 4;
pub fn Drafter(comptime L: type) type {
    const dr = L.drafter;
    const Cost = std.meta.Child(@TypeOf((dr.Facts{ .depth = 1, .step_ms = 0 }).window_costs));
    const default_window_costs = tree_sel.windowCosts(Cost);
    return struct {
        const Self = @This();
        /// A stream's draft context: committed taps [begin, end); its pending token sits at `end`.
        const Entry = struct {
            stream: ?*L.Stream = null,
            context: op.Context = .{ .cache = 0, .begin = 0, .end = 0 },
            held: [15]u32 = undefined,
            parents: [15]i32 = @splat(-1),
            probs: [15]f64 = @splat(0),
            probs_valid: bool = false,
            is_tree: bool = false,
            count: u32 = 0,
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
        preparation: op.Preparation = .{ .mode = .bf16_reference },
        entries: []Entry, // one a target slot: every admitted stream can draft at once

        pub fn init(gpa: std.mem.Allocator, ops: op.Ops, graph: *const dw.Graph, source: Source(L), depth: u32, step_ms: f64, streams: usize) !Self {
            try graph.config.check();
            if (depth == 0 or depth > graph.config.depth()) return error.DFlash2Depth;
            if (streams == 0) return error.DFlash2Streams;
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
        const vtable: dr.Drafter.VTable = .{
            .taps = taps,
            .facts = facts,
            .open = open,
            .absorb = absorb,
            .hold = hold,
            .draft_round = draftRound,
            .held = held,
            .release = release,
            .tree = tree,
            .chances = chances,
        };
        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        fn taps(p: *anyopaque) []const u32 {
            return of(p).graph.config.tapIds();
        }
        fn facts(p: *anyopaque) dr.Facts {
            const d = of(p);
            if (d.source.taps_rows != null) {
                return .{
                    .fixed_block = true,
                    .depth = d.depth,
                    .tree_nodes = tree_sel.default_tree_nodes,
                    .step_ms = 0.01,
                    .prior = &tree_sel.fixed_prior,
                    .plain_guard = false,
                    .shared_heads = !d.lone_only,
                    .batched = d.batched,
                    .prompt_reach = d.graph.config.span() - 1,
                    .copy_first = true,
                    .window_costs = &default_window_costs,
                };
            }
            return .{ .fixed_block = true, .depth = d.depth, .step_ms = d.step_ms, .plain_guard = false, .batched = d.batched, .prompt_reach = d.graph.config.span() - 1, .shared_heads = !d.lone_only };
        }
        fn chances(p: *anyopaque, s: *L.Stream, out: []f64) !bool {
            const d = of(p);
            const e = d.entry(s) catch return false;
            if (!e.probs_valid or e.count == 0 or out.len > e.count) return false;
            if (e.is_tree) {
                @memset(out, 0.99);
                return true;
            }
            @memcpy(out, e.probs[0..out.len]);
            return true;
        }
        fn tree(p: *anyopaque, s: *L.Stream, gpa: std.mem.Allocator) !?L.stream.Held {
            const d = of(p);
            const e = d.entry(s) catch return null;
            if (!e.is_tree or e.count == 0) return null;
            const toks = try gpa.alloc(u32, e.count);
            errdefer gpa.free(toks);
            const pars = try gpa.alloc(i32, e.count);
            @memcpy(toks, e.held[0..e.count]);
            @memcpy(pars, e.parents[0..e.count]);
            return .{ .count = e.count, .tokens = toks, .parents = pars };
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
        /// Committed rows in order; supports scattered tree paths when `source.taps_rows` is wired.
        fn absorb(p: *anyopaque, items: []const dr.Absorb) !void {
            const d = of(p);
            for (items) |item| {
                const e = try d.entry(item.stream);
                e.count = 0;
                e.probs_valid = false;
                e.is_tree = false;
                if (item.rows) |rows| {
                    const tr_fn = d.source.taps_rows orelse return error.DFlash2TreeRows;
                    const end = item.start + rows.len;
                    if (end <= e.context.end) continue;
                    const span: u64 = d.graph.config.span();
                    const first = @max(item.start, end -| (span - 1));
                    if (e.context.begin == e.context.end and first > e.context.end) e.context = .{ .cache = e.context.cache, .begin = first, .end = first };
                    if (item.start > e.context.end) return error.DFlash2ContextGap;
                    const skip: usize = @intCast(e.context.end - item.start);
                    const sub = rows[skip..];
                    const n: u32 = @intCast(sub.len);
                    var positions: [16]u64 = undefined;
                    for (positions[0..n], 0..) |*q, i| q.* = e.context.end + i;
                    const view = try tr_fn(d.source.ptr, item.stream, item.start, sub);
                    const next: op.Context = .{ .cache = e.context.cache, .begin = @max(e.context.begin, end -| (span - 1)), .end = end };
                    try execution.append(d.ops, d.graph, d.preparation, e.context, view, positions[0..n], next);
                    e.context = next;
                    continue;
                }
                const end = item.start + item.features.rows;
                if (end <= e.context.end) continue;
                const span: u64 = d.graph.config.span();
                // nothing kept yet (a new or resumed stream): start at its first row, or the last window's if later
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
        fn select(d: *Self, e: *Entry, lattice: op.Lattice, pending: u32, position: u64, n: u32, sampling: ?L.Sampling) !void {
            if (d.source.taps_rows == null) return d.selectChain(e, lattice, pending, position, n, sampling);
            const sel = try tree_sel.select(L, d.gpa, d.graph, lattice, pending, position, n, d.depth, sampling, true, &e.held, &e.parents, &e.probs);
            var depths: [15]u32 = undefined;
            var deepest: u32 = 0;
            for (e.parents[0..sel.count], 0..) |parent, i| {
                depths[i] = if (parent < 0) 1 else depths[@intCast(parent)] + 1;
                deepest = @max(deepest, depths[i]);
            }
            const ok = if (d.source.tree_ok) |f| f(d.source.ptr, e.stream.?, deepest) else false;
            if (!ok) return d.selectChain(e, lattice, pending, position, n, sampling);
            e.count = sel.count;
            e.is_tree = sel.is_tree;
            e.probs_valid = sel.probs_valid;
        }
        fn selectChain(d: *Self, e: *Entry, lattice: op.Lattice, pending: u32, position: u64, n: u32, sampling: ?L.Sampling) !void {
            e.count = 0;
            e.probs_valid = false;
            e.is_tree = false;
            const KeyedNoise = struct {
                seed: u64,
                fn draw(ptr: *anyopaque, pos: u64, tok: u32) anyerror!f64 {
                    const self: *const @This() = @ptrCast(@alignCast(ptr));
                    const u: f64 = @as(f64, L.gpu_full.raceUniform(self.seed, @intCast(pos), tok));
                    return -@log(-@log(u));
                }
            };
            var noise_ctx: KeyedNoise = .{ .seed = 0 };
            var opts: selector.Options = .{ .nodes = n, .children = 1 };
            if (sampling) |s| if (std.math.isFinite(s.temperature) and s.temperature > 0) {
                noise_ctx.seed = s.seed;
                opts.temperature = @max(s.temperature, 1e-6);
                opts.noise = .{ .ptr = &noise_ctx, .draw = KeyedNoise.draw };
            };
            var chain = try selector.propose(d.gpa, d.graph, lattice, pending, position, opts);
            defer chain.deinit();
            // one child a node: a chain, each draft under the one before it
            for (chain.tokens, chain.parents, 0..) |token, parent, i| {
                if (parent != @as(i32, @intCast(i)) - 1) break;
                e.held[i] = token;
                e.count += 1;
            }
        }
        /// Single-stream or batched multi-stream decode round: absorb committed rows and run draft blocks in one frame.
        fn draftRound(p: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) !void {
            const d = of(p);
            if (absorbs.len == 1 and holds.len == 1 and absorbs[0].stream == holds[0].stream and holds[0].depth > 0 and holds[0].lanes == null) {
                const a_item = absorbs[0];
                const h_item = holds[0];
                const can_rows = a_item.rows == null or d.source.taps_rows != null;
                if (can_rows) {
                    const e = try d.entry(a_item.stream);
                    const logical_rows: usize = if (a_item.rows) |rs| rs.len else a_item.features.rows;
                    const end = a_item.start + logical_rows;
                    if (end > e.context.end and a_item.start <= e.context.end and end - e.context.end <= chunk and h_item.position == end + 1) {
                        e.count = 0;
                        e.probs_valid = false;
                        e.is_tree = false;
                        const skip: usize = @intCast(e.context.end - a_item.start);
                        const n: u32 = @intCast(end - e.context.end);
                        var positions: [chunk]u64 = undefined;
                        for (positions[0..n], 0..) |*q, i| q.* = e.context.end + i;
                        const view = if (a_item.rows) |rs|
                            try d.source.taps_rows.?(d.source.ptr, a_item.stream, a_item.start, rs[skip..])
                        else
                            try d.source.taps(d.source.ptr, a_item.stream, e.context.end, n);
                        const span: u64 = d.graph.config.span();
                        const next: op.Context = .{ .cache = e.context.cache, .begin = @max(e.context.begin, end -| (span - 1)), .end = end };
                        var lattice = try execution.appendBlock(d.ops, d.graph, d.preparation, e.context, view, positions[0..n], next, h_item.pending, d.graph.config.block);
                        defer lattice.deinit();
                        e.context = next;
                        return d.select(e, lattice, h_item.pending, h_item.position, @min(h_item.depth, d.depth), h_item.sampling);
                    }
                }
            }
            if (d.batched and d.source.taps_stacked != null and holds.len >= 2 and absorbs.len <= 32 and holds.len <= 32) {
                if (try d.draftRoundBatched(absorbs, holds)) return;
            }
            if (absorbs.len > 0) try absorb(p, absorbs);
            if (holds.len > 0) try hold(p, holds);
        }
        fn draftRoundBatched(d: *Self, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!bool {
            const span: u64 = d.graph.config.span();
            const block = d.graph.config.block;
            if (block < 2 or block > 16 or max_batch * block > chunk) return false;
            var matched: [32]bool = @splat(false);
            var hold_abs: [32]?usize = @splat(null);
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
                var txs: [max_batch]u64 = undefined;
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
                var out_lattices: [max_batch]op.Lattice = undefined;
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
                e.probs_valid = false;
                e.is_tree = false;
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
        fn release(p: *anyopaque, s: *L.Stream) void {
            const e = of(p).entry(s) catch return;
            e.* = .{};
        }
    };
}
