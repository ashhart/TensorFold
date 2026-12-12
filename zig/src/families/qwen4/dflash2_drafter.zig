//! A DFlash2 drafter on the lanes seam: it reads the target's tapped rows, proposes through op.Ops, never commits.
const std = @import("std");
const op = @import("qwen27_dflash").operators;
const execution = @import("qwen27_dflash").execution;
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
    };
}

/// Rows one append takes (the device absorb pass's limit); longer spans go in pieces.
pub const chunk = 128;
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
                    .copy_first = true,
                    .window_costs = &default_window_costs,
                };
            }
            return .{ .fixed_block = true, .depth = d.depth, .step_ms = d.step_ms, .plain_guard = false, .shared_heads = !d.lone_only };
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
            if (d.source.taps_rows == null) return d.selectChain(e, lattice, pending, position, n);
            const sel = try tree_sel.select(L, d.gpa, d.graph, lattice, pending, position, n, d.depth, sampling, true, &e.held, &e.parents, &e.probs);
            var depths: [15]u32 = undefined;
            var deepest: u32 = 0;
            for (e.parents[0..sel.count], 0..) |parent, i| {
                depths[i] = if (parent < 0) 1 else depths[@intCast(parent)] + 1;
                deepest = @max(deepest, depths[i]);
            }
            const ok = if (d.source.tree_ok) |f| f(d.source.ptr, e.stream.?, deepest) else false;
            if (!ok) return d.selectChain(e, lattice, pending, position, n);
            e.count = sel.count;
            e.is_tree = sel.is_tree;
            e.probs_valid = sel.probs_valid;
        }
        /// Main's chain: one child a node, each draft under the one before. Also the fallback for a refused tree.
        fn selectChain(d: *Self, e: *Entry, lattice: op.Lattice, pending: u32, position: u64, n: u32) !void {
            e.count = 0;
            e.probs_valid = false;
            e.is_tree = false;
            var chain = try selector.propose(d.gpa, d.graph, lattice, pending, position, .{ .nodes = n, .children = 1 });
            defer chain.deinit();
            for (chain.tokens, chain.parents, 0..) |token, parent, i| {
                if (parent != @as(i32, @intCast(i)) - 1) break;
                e.held[i] = token;
                e.count += 1;
            }
        }
        /// Single-stream steady decode round: absorb committed rows and run the next block in one frame.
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
                        return d.select(e, lattice, h_item.pending, h_item.position, @min(h_item.depth, d.depth), h_item.stream.sampling);
                    }
                }
            }
            if (absorbs.len > 0) try absorb(p, absorbs);
            if (holds.len > 0) try hold(p, holds);
        }
        /// One block a stream: its lattice's best drafts past the pending token, `depth` drafts at most.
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
                try d.select(e, lattice, item.pending, item.position, n, item.stream.sampling);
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
