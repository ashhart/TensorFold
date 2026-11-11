const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Drafted windows' passes (one GPU), the draft head's pieces and rollback replays (any rank) as CUDA graphs.
        const std = @import("std");
        const cuda = @import("cuda");
        const parts = @import("cuda_batch_state.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);

        // A key holds every host value its kernels take; uploads stay outside.

        /// Graphs a cache holds at most; past it the cache starts over (finished sequences' graphs stay until then).
        pub const max_graphs = 256;

        var gens = std.atomic.Value(u64).init(1);

        /// A sequence's or a draft's own number for the keys.
        pub fn nextGen() u64 {
            return gens.fetchAdd(1, .monotonic);
        }

        /// On by default (the same kernels, launched from a graph); TF_FLASHNEXT_WINDOW_GRAPH=0: every pass eagerly.
        pub fn enabled() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_GRAPH", true) catch true;
        }

        /// TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1: retain both whole-accept state/spare pointer directions.
        pub fn retainSettleGraphs() bool {
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_GRAPH_PARITY", false) catch false;
        }

        /// attnRows' host values for rows ending at `ends` in a `cap`-token cache.
        pub const Geometry = struct {
            chunks: u32,
            score_grid: u32,
            /// Past the cluster select's complete blocks: with the key's rows, the select kernel a block launches.
            long: u32 = 0,

            pub fn at(ends: usize, cap: usize) Geometry {
                const ratio = wt.index_ratio;
                const nb = parts.scoreStride(cap);
                const scored = ends / ratio > wt.index_top;
                return .{
                    .chunks = @intCast((@min(ends, wt.dense_keys) + 511) / 512),
                    .score_grid = if (scored) @intCast((@min(nb, (ends + ratio - 1) / ratio) + 63) / 64) else 0,
                    .long = @intFromBool(ends / ratio >= @import("cuda_qsa_select.zig").NS(S).cluster_blocks),
                };
            }
        };

        /// A key's two hashes: `shape` decides kernels, `moving` holds host values.
        const Hash = struct {
            shape: std.hash.Wyhash = .init(0),
            moving: std.hash.Wyhash = .init(0),

            fn fixed(h: *Hash, v: u64) void {
                h.shape.update(std.mem.asBytes(&v));
            }

            /// Values a held graph takes in place (buffers, lengths, the number).
            fn values(h: *Hash, vs: []const u64) void {
                for (vs) |v| {
                    h.moving.update(std.mem.asBytes(&v));
                    h.fixed(@intFromBool(v != 0));
                }
            }

            /// The length's host values: the score grid on or off, and the select's form, launch kernels.
            fn geometry(h: *Hash, g: Geometry) void {
                h.values(&[_]u64{ g.chunks, g.score_grid, g.long });
            }

            fn keep(h: *Hash, k: ?*const parts.Keep) void {
                const kept = k orelse return h.fixed(0);
                h.fixed(1);
                h.values(std.mem.bytesAsSlice(u64, std.mem.asBytes(kept)));
            }
        };

        /// Page table descriptor of a sequence or view.
        fn seqPg(seq: anytype) @import("cuda_glue.zig").NS(S).Pg {
            const SeqT = switch (@typeInfo(@TypeOf(seq))) {
                .pointer => |p| p.child,
                else => @TypeOf(seq),
            };
            return if (@hasField(SeqT, "pg")) seq.pg else seq.pg();
        }

        /// Page table descriptor of a draft or test fixture.
        fn draftPg(d: anytype) @import("cuda_glue.zig").NS(S).Pg {
            const DraftT = switch (@typeInfo(@TypeOf(d))) {
                .pointer => |p| p.child,
                else => @TypeOf(d),
            };
            return if (@hasField(DraftT, "pg")) d.pg else .{};
        }

        /// Every attention cache buffer and page descriptor a draft head reads as one value.
        fn draftPieces(d: anytype) u64 {
            const DraftT = switch (@typeInfo(@TypeOf(d))) {
                .pointer => |p| p.child,
                else => @TypeOf(d),
            };
            var dig: Digest = .{};
            dig.add(d.kc.ptr);
            if (@hasField(DraftT, "vc")) dig.add(d.vc.ptr);
            if (@hasField(DraftT, "ikc")) dig.add(d.ikc.ptr);
            if (@hasField(DraftT, "pooled")) dig.add(d.pooled.ptr);
            const pg = draftPg(d);
            for ([_]u64{ pg.pt, @bitCast(pg.ps), @as(u32, @bitCast(pg.ptok)) }) |v| dig.add(v);
            return dig.final();
        }

        /// Every buffer a pass takes from a sequence's tables as one value.
        pub fn pieces(seq: anytype) u64 {
            var d: Digest = .{};
            inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
                for (@field(seq, f)) |b| d.add(b.ptr);
            }
            const pg = seqPg(seq);
            for ([_]u64{ seq.tail.ptr, pg.pt, @bitCast(pg.ps), @as(u32, @bitCast(pg.ptok)) }) |v| d.add(v);
            return d.final();
        }

        /// Values hashed in blocks (one update a block, not one a value).
        const Digest = struct {
            h: std.hash.Wyhash = .init(0),
            buf: [64]u64 = undefined,
            n: usize = 0,

            fn add(d: *Digest, v: u64) void {
                if (d.n == d.buf.len) {
                    d.h.update(std.mem.sliceAsBytes(&d.buf));
                    d.n = 0;
                }
                d.buf[d.n] = v;
                d.n += 1;
            }

            fn final(d: *Digest) u64 {
                d.h.update(std.mem.sliceAsBytes(d.buf[0..d.n]));
                return d.h.final();
            }
        };

        /// A verify window's pass (Engine.forward): rows, hooks, buffers, length.
        pub const Key = struct {
            rows: u32,
            shape: u64,
            moving: u64,

            pub fn init(seq: anytype, pos0: usize, rows: usize, s: *const parts.Scratch, scores: u64, model: u64, hooks: parts.Hooks) Key {
                var h: Hash = .{};
                h.fixed(@intFromBool(seqPg(seq).pt != 0));
                h.geometry(.at(pos0 + rows, seq.cap));
                h.values(&[_]u64{ seq.gen, seq.cap, pieces(seq), s.h, s.cap, scores, model, hooks.logits_out, hooks.streams });
                if (retainSettleGraphs()) {
                    var parity: u64 = 0;
                    if (hooks.keep) |keep| if (seq.state.len != 0) {
                        for (keep.layers) |layer| {
                            if (layer.state_out == 0) continue;
                            parity = @intFromBool(seq.state[0].ptr < layer.state_out);
                            break;
                        }
                    };
                    h.fixed(parity); // a shape bucket: the full pointers still move in place below
                }
                h.keep(hooks.keep);
                if (hooks.tail) |tail| { // absent (the switch off): the key hashes as before
                    h.fixed(1);
                    const tv = tail.values();
                    h.values(&tv);
                }
                if (hooks.taps.count > 0) {
                    h.fixed(hooks.taps.count);
                    for (hooks.taps.layers[0..hooks.taps.count]) |layer| h.fixed(layer);
                    h.values(&[_]u64{hooks.taps.dst});
                }
                return .{ .rows = @intCast(rows), .shape = h.shape.final(), .moving = h.moving.final() };
            }
        };

        /// One piece of the draft head's pass (forwardHead).
        pub const HeadKey = struct {
            rows: u32,
            last: bool,
            scores: bool,
            shape: u64,
            moving: u64,

            pub fn init(d: anytype, rows: usize, last: bool, scores: bool, input: u64, s: *const parts.Scratch, score_rows: u64) HeadKey {
                var h: Hash = .{};
                h.fixed(@intFromBool(draftPg(d).pt != 0));
                h.geometry(.at(d.len + rows, d.cap));
                h.values(&[_]u64{ d.gen, d.cap, draftPieces(d), input, d.out.ptr, d.dlogits.ptr, s.h, s.cap, score_rows });
                return .{ .rows = @intCast(rows), .last = last, .scores = scores, .shape = h.shape.final(), .moving = h.moving.final() };
            }
        };

        /// Several streams' drafted windows in one pass (Engine.windows).
        pub const SharedKey = struct {
            lanes: u32,
            rows: u32,
            /// The round's attention in one launch (cuda_batch_lanes.useAttn), other kernels than the per-lane ones.
            attn: bool,
            shape: u64,
            moving: u64,

            pub fn init(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool) SharedKey {
                return initTapsBest(lanes, s, scores, model, out, 0, attn, .{});
            }

            pub fn initTaps(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool, taps: parts.Taps) SharedKey {
                return initTapsBest(lanes, s, scores, model, out, 0, attn, taps);
            }

            pub fn initTapsBest(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, best_out: u64, attn: bool, taps: parts.Taps) SharedKey {
                var h: Hash = .{};
                var rows: usize = 0;
                for (lanes) |l| {
                    h.fixed(l.rows);
                    h.fixed(@intFromBool(seqPg(l.seq).pt != 0));
                    h.geometry(.at(l.pos + l.rows, l.seq.cap));
                    h.values(&[_]u64{ l.seq.gen, pieces(l.seq), l.seq.cap, l.streams, l.logits });
                    if (taps.count > 0) h.values(&[_]u64{l.taps});
                    if (l.logit_rows.len > 0) {
                        h.fixed(l.logit_rows.len); // a copy a row: other launches than one lane copy
                        h.values(l.logit_rows);
                    }
                    h.keep(l.keep);
                    rows += l.rows;
                }
                if (taps.count > 0) {
                    h.fixed(taps.count);
                    for (taps.layers[0..taps.count]) |layer| h.fixed(layer);
                }
                h.values(&[_]u64{ s.h, s.cap, scores, model, out, best_out });
                return .{ .lanes = @intCast(lanes.len), .rows = @intCast(rows), .attn = attn, .shape = h.shape.final(), .moving = h.moving.final() };
            }

            /// Slot-agnostic key when attn, GDN, PLE, and taps are staged with no per-lane stream/logit copies.
            pub fn initStaged(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, taps: parts.Taps, keeps_mask: u64) SharedKey {
                return initStagedBest(lanes, s, scores, model, out, 0, taps, keeps_mask);
            }

            pub fn initStagedBest(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, best_out: u64, taps: parts.Taps, keeps_mask: u64) SharedKey {
                var h: Hash = .{};
                h.fixed(0x57A6_ED01); // distinct namespace from per-lane SharedKey.initTaps
                var rows: usize = 0;
                var max_rows: usize = 0;
                var max_blocks: usize = 0;
                var chunks: usize = 0;
                var cap: usize = 0;
                for (lanes) |l| {
                    const ends = l.pos + l.rows;
                    rows += l.rows;
                    max_rows = @max(max_rows, l.rows);
                    if (ends / wt.index_ratio > wt.index_top) {
                        const nb_l = parts.scoreStride(l.seq.cap);
                        max_blocks = @max(max_blocks, @min(nb_l, (ends + wt.index_ratio - 1) / wt.index_ratio));
                    }
                    chunks = @max(chunks, (@min(ends, wt.dense_keys) + 511) / 512);
                    cap = @max(cap, l.seq.cap);
                }
                const grid_rows: u64 = if (max_rows <= 8) 8 else max_rows;
                const nb: u64 = parts.scoreStride(cap);
                const score_grid_y: u64 = if (max_blocks > 0) (max_blocks + 255) / 256 else 0;
                h.fixed(grid_rows);
                h.fixed(taps.count);
                for (taps.layers[0..taps.count]) |layer| h.fixed(layer);
                h.fixed(keeps_mask);
                h.values(&[_]u64{ chunks, score_grid_y, nb, s.h, s.cap, scores, model, out, best_out });
                return .{ .lanes = @intCast(lanes.len), .rows = @intCast(rows), .attn = true, .shape = h.shape.final(), .moving = h.moving.final() };
            }
        };

        /// A group of streams' draft-head pieces in one pass (Ops.headGroup): each lane's rows, then its buffers.
        pub const HeadManyKey = struct {
            lanes: u32,
            rows: u32,
            scores: bool,
            attn: bool = false,
            shape: u64,
            moving: u64,

            pub fn init(ds: anytype, nexts: anytype, inputs: []const u64, total: usize, scores: bool, s: *const parts.Scratch, score_rows: u64) HeadManyKey {
                return initWithAttn(ds, nexts, inputs, total, scores, s, score_rows, false);
            }

            pub fn initWithAttn(ds: anytype, nexts: anytype, inputs: []const u64, total: usize, scores: bool, s: *const parts.Scratch, score_rows: u64, attn: bool) HeadManyKey {
                var h: Hash = .{};
                for (ds, nexts, inputs) |d, nx, input| {
                    h.fixed(nx.len);
                    h.fixed(@intFromBool(draftPg(d).pt != 0));
                    h.geometry(.at(d.len + nx.len, d.cap));
                    h.values(&[_]u64{ d.gen, draftPieces(d), d.cap, input, d.out.ptr, d.dlogits.ptr });
                }
                h.values(&[_]u64{ s.h, s.cap, score_rows });
                return .{ .lanes = @intCast(ds.len), .rows = @intCast(total), .scores = scores, .attn = attn, .shape = h.shape.final(), .moving = h.moving.final() };
            }
        };

        /// A partial keep's replay over the DeltaNet layers (Ops.rollback): rows kept, then every buffer it touches.
        pub const RollbackKey = struct {
            keep: u32,
            shape: u64,
            moving: u64,

            pub fn init(seq: anytype, d: anytype, keep: usize, s: *const parts.Scratch) RollbackKey {
                var h: Hash = .{};
                h.values(&[_]u64{ seq.gen, d.gen, seq.tail.ptr, d.saved.ptr, d.saved_tail, d.saved_nrow, s.h, s.cap });
                for (seq.conv) |b| h.values(&[_]u64{b.ptr});
                for (seq.state) |b| h.values(&[_]u64{b.ptr});
                h.keep(&d.keep);
                return .{ .keep = @intCast(keep), .shape = h.shape.final(), .moving = h.moving.final() };
            }
        };

        /// A key without what moves between runs of one held graph (`moving`): the graph's slot.
        pub fn slotOf(key: anytype) @TypeOf(key) {
            var slot = key;
            slot.moving = 0;
            return slot;
        }

        pub fn Cache(comptime K: type) type {
            return CacheBounded(K, max_graphs);
        }

        pub fn CacheBounded(comptime K: type, comptime limit: usize) type {
            return struct {
                const Self = @This();
                /// A held graph and the whole key it was last recorded for; the map holds it under its slot (slotOf).
                const Held = struct { key: K, exec: cuda.graph.Exec };
                map: std.AutoHashMapUnmanaged(K, Held) = .empty,
                /// Slots run once eagerly and are captured the second time.
                seen: std.AutoHashMapUnmanaged(K, void) = .empty,
                /// Every run, including eager warm-ups and disabled-graph fallbacks.
                calls: u64 = 0,
                captures: u64 = 0,
                replays: u64 = 0,
                /// Held graphs re-recorded at a new length, for a new sequence.
                updates: u64 = 0,
                /// A capture failed: every later pass runs eagerly (logged once).
                off: bool = false,
                pending: ?cuda.graph.Exec = null,
                needs_drain: bool = false,

                pub fn clear(c: *Self, gpa: std.mem.Allocator) void {
                    if (c.pending) |*exec| exec.deinit();
                    c.pending = null;
                    c.needs_drain = false;
                    var it = c.map.valueIterator();
                    while (it.next()) |h| h.exec.deinit();
                    c.map.clearAndFree(gpa);
                    c.seen.clearAndFree(gpa);
                }

                pub fn hasHeld(c: *const Self) bool {
                    return c.map.count() > 0 or c.pending != null or c.needs_drain;
                }

                /// clear once `stream` drains, so no held executable is destroyed while a launch of it may run.
                pub fn clearOn(c: *Self, gpa: std.mem.Allocator, stream: cuda.Stream) !void {
                    const d: cuda.keyed_graph.Drain = if (!c.hasHeld()) .{ .drained = true } else cuda.keyed_graph.drain(stream);
                    if (d.drained) c.clear(gpa);
                    if (d.err) |err| return err;
                }

                /// `pass.run()` (kernels only: its uploads already queued) as `key`'s graph, captured first when new.
                pub fn run(c: *Self, gpa: std.mem.Allocator, stream: cuda.Stream, key: K, pass: anytype) !void {
                    c.calls += 1;
                    if (c.needs_drain) {
                        const d = cuda.keyed_graph.drain(stream);
                        if (d.drained) {
                            if (c.pending) |*exec| exec.deinit();
                            c.pending = null;
                        }
                        if (d.err) |err| return err;
                        c.needs_drain = false;
                    }
                    if (c.off) return pass.run();
                    const slot = slotOf(key);
                    if (c.map.getPtr(slot)) |h| {
                        if (std.meta.eql(h.key, key)) {
                            c.replays += 1;
                            return h.exec.launchOn(stream);
                        }
                        // the same pass at another length, sequence or lane: recorded again
                        switch (refresh(stream, pass, &h.exec, &c.pending)) {
                            .ok => {},
                            .capture_err => |err| return c.fail(err, pass),
                            .sync_err => |err| {
                                c.needs_drain = true;
                                return err;
                            },
                        }
                        h.key = key;
                        c.updates += 1;
                        return h.exec.launchOn(stream);
                    }
                    if (c.map.count() >= limit or c.seen.count() >= 4 * limit) try c.clearOn(gpa, stream);
                    if (!c.seen.contains(slot)) {
                        try c.seen.put(gpa, slot, {});
                        return pass.run();
                    }
                    try c.map.ensureUnusedCapacity(gpa, 1);
                    c.pending = capture(stream, pass) catch |err| return c.fail(err, pass);
                    switch (upload(stream, &c.pending)) {
                        .ok => {},
                        .capture_err => |err| return c.fail(err, pass),
                        .sync_err => |err| {
                            c.needs_drain = true;
                            return err;
                        },
                    }
                    const exec = c.pending.?;
                    c.pending = null;
                    c.map.putAssumeCapacityNoClobber(slot, .{ .key = key, .exec = exec });
                    c.captures += 1;
                    if (c.captures % 64 == 1) std.log.info("{s} graphs: {d} calls, {d} captured, {d} updated, {d} replayed, {d} held", .{ @typeName(K), c.calls, c.captures, c.updates, c.replays, c.map.count() });
                    // the map owns exec: a failed first launch frees it and its entry only once the stream drains
                    exec.launchOn(stream) catch |err| {
                        const d = cuda.keyed_graph.drain(stream);
                        if (d.drained) {
                            if (c.map.fetchRemove(slot)) |kv| {
                                var gone = kv.value.exec;
                                gone.deinit();
                            }
                        }
                        if (d.err) |sync_err| {
                            c.needs_drain = true;
                            return sync_err;
                        }
                        return err;
                    };
                }

                /// The stream is out of capture again: this pass eagerly, and the ones after it.
                fn fail(c: *Self, err: anyerror, pass: anytype) !void {
                    std.log.warn("{s} graphs off: capture failed ({s}), eager from here", .{ @typeName(K), @errorName(err) });
                    c.off = true;
                    return pass.run();
                }
            };
        }

        /// The engine's graph caches, one per kind of pass.
        pub const Graphs = struct {
            window: Cache(Key) = .{},
            head: Cache(HeadKey) = .{},
            rollback: Cache(RollbackKey) = .{},
            shared: Cache(SharedKey) = .{},
            head_many: Cache(HeadManyKey) = .{},

            pub fn hasHeld(g: *const Graphs) bool {
                return g.window.hasHeld() or g.head.hasHeld() or g.rollback.hasHeld() or g.shared.hasHeld() or g.head_many.hasHeld();
            }

            pub fn clear(g: *Graphs, gpa: std.mem.Allocator) void {
                g.window.clear(gpa);
                g.head.clear(gpa);
                g.rollback.clear(gpa);
                g.shared.clear(gpa);
                g.head_many.clear(gpa);
            }

            /// Drains `stream` once before releasing any held executables across all five graph caches.
            pub fn clearOn(g: *Graphs, gpa: std.mem.Allocator, stream: cuda.Stream) !void {
                if (!g.hasHeld()) {
                    g.clear(gpa);
                    return;
                }
                const d = cuda.keyed_graph.drain(stream);
                if (d.drained) g.clear(gpa);
                if (d.err) |err| return err;
            }
        };

        /// The pass's kernels recorded into a graph, nothing launched; the stream left uncaptured.
        fn record(stream: cuda.Stream, pass: anytype) !cuda.graph.Graph {
            try cuda.graph.beginCapture(stream, .thread_local);
            pass.run() catch |err| {
                if (cuda.graph.endCapture(stream)) |g| {
                    var discarded = g;
                    discarded.deinit();
                } else |_| {}
                return err;
            };
            return cuda.graph.endCapture(stream);
        }

        /// The pass's kernels captured and instantiated; the caller owns it before asynchronous upload.
        fn capture(stream: cuda.Stream, pass: anytype) !cuda.graph.Exec {
            var graph = try record(stream, pass);
            defer graph.deinit();
            return graph.instantiate();
        }

        /// How refresh ended: a capture error turns graphs off; a failed drain keeps the old executable held.
        const Refresh = union(enum) { ok, capture_err: anyerror, sync_err: anyerror };

        /// Failed uploads stay owned until completion; synchronization errors forbid eager retry.
        fn upload(stream: cuda.Stream, pending: *?cuda.graph.Exec) Refresh {
            pending.*.?.upload(stream) catch |err| {
                const d = cuda.keyed_graph.drain(stream);
                if (d.drained) {
                    pending.*.?.deinit();
                    pending.* = null;
                }
                if (d.err) |sync_err| return .{ .sync_err = sync_err };
                return .{ .capture_err = err };
            };
            return .ok;
        }

        /// `exec` with the pass's values now; other launches get a new executable, the old one freed once drained.
        fn refresh(stream: cuda.Stream, pass: anytype, exec: *cuda.graph.Exec, pending: *?cuda.graph.Exec) Refresh {
            var graph = record(stream, pass) catch |err| return .{ .capture_err = err };
            defer graph.deinit();
            const verdict = exec.update(graph) catch |err| return .{ .capture_err = err };
            if (verdict == .success) return .ok;
            // a launch of the held executable may still run: the stream drains before it is destroyed below
            if (cuda.keyed_graph.drain(stream).err) |err| return .{ .sync_err = err };
            pending.* = graph.instantiate() catch |err| return .{ .capture_err = err };
            const result = upload(stream, pending);
            if (result != .ok) return result;
            exec.deinit();
            exec.* = pending.*.?;
            pending.* = null;
            return .ok;
        }

        /// A window's uploads ahead of its pass: ids, positions, n-gram rows.
        pub fn stageWindow(p: anytype, ids: []const u32, pos0: usize) !void {
            const s = p.s;
            const n = ids.len;
            if (n == 0 or n > s.cap) return error.UnexpectedTensor;
            try s.ready();
            p.pos0 = pos0;
            const was = p.prepared;
            p.prepared = true;
            defer p.prepared = was;
            try p.stage(ids);
            const emb = s.hostEmb(n);
            const xs = s.hostXs(n);
            var gather: parts.Gather = .{ .ngram = p.m.ngram, .history = p.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = p.io, .lanes = p.lanes };
            gather.main();
            if (gather.failed) |err| return err;
            try p.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
            try p.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
            try s.uploaded();
            p.staged = true;
        }

        /// A pass over a window whose uploads stageWindow queued: Pass.chunk launches its kernels alone.
        pub fn Chunk(comptime P: type) type {
            return struct {
                p: *P,
                ids: []const u32,
                pos0: usize,

                pub fn run(r: @This()) !void {
                    const tail = r.p.hooks.tail;
                    if (tail) |t| try t.first(r.p.stream);
                    try r.p.chunk(r.ids, r.pos0, null);
                    if (tail) |t| try t.last(r.p.stream, r.p.s.ple_nrow);
                }
            };
        }

        test {
            _ = @import("cuda_window_graph_test.zig").NS(S);
            _ = @import("cuda_long_context_test.zig").NS(S);
            _ = @import("cuda_window_graph_drain_test.zig").NS(S);
        }
    };
}
