//! A DFlash2 drafter on the lanes seam: it reads the target's tapped rows, proposes through op.Ops, never commits.
const std = @import("std");
const op = @import("qwen27_dflash").operators;
const execution = @import("qwen27_dflash").execution;
const selector = @import("qwen27_dflash").selector;
const dw = @import("qwen27_dflash").weights;

/// A stream's committed tap rows and its draft caches, both owned by the target side.
pub fn Source(comptime L: type) type {
    return struct {
        ptr: *anyopaque,
        /// Positions [start, start + count) as rows of every tap in id order (`tapWidth` columns).
        taps: *const fn (ptr: *anyopaque, s: *L.Stream, start: u64, count: u32) anyerror!op.View,
        /// The stream's draft key/value caches (a nonzero handle), empty for a new stream.
        cache: *const fn (ptr: *anyopaque, s: *L.Stream) anyerror!u64,
    };
}

/// Rows one append takes (the device absorb pass's limit); longer spans go in pieces.
pub const chunk = 128;
pub fn Drafter(comptime L: type) type {
    const dr = L.drafter;
    return struct {
        const Self = @This();
        /// A stream's draft context: committed taps [begin, end); its pending token sits at `end`.
        const Entry = struct { stream: ?*L.Stream = null, context: op.Context = .{ .cache = 0, .begin = 0, .end = 0 }, held: [15]u32 = undefined, count: u32 = 0 };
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
        const vtable: dr.Drafter.VTable = .{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .draft_round = draftRound, .held = held, .release = release };
        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        fn taps(p: *anyopaque) []const u32 {
            return of(p).graph.config.tapIds();
        }
        fn facts(p: *anyopaque) dr.Facts {
            const d = of(p);
            return .{ .fixed_block = true, .depth = d.depth, .step_ms = d.step_ms, .plain_guard = false, .shared_heads = !d.lone_only };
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
                if (item.rows != null) return error.DFlash2TreeRows;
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
            var tree = try selector.propose(d.gpa, d.graph, lattice, pending, position, opts);
            defer tree.deinit();
            // one child a node: a chain, each draft under the one before it
            for (tree.tokens, tree.parents, 0..) |token, parent, i| {
                if (parent != @as(i32, @intCast(i)) - 1) break;
                e.held[i] = token;
                e.count += 1;
            }
        }
        /// Single-stream steady decode round: absorb committed rows and run the next block in one frame.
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
            if (absorbs.len > 0) try absorb(p, absorbs);
            if (holds.len > 0) try hold(p, holds);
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
        fn release(p: *anyopaque, s: *L.Stream) void {
            const e = of(p).entry(s) catch return;
            e.* = .{};
        }
    };
}
