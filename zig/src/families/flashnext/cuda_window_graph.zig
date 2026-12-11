//! Drafted windows' passes (one GPU), the draft head's pieces and rollback replays (any rank) as CUDA graphs.
const std = @import("std");
const cuda = @import("cuda");
const parts = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");

// A key holds every host value its kernels take; uploads stay outside the graph (stageWindow); caches clear on realloc.

/// Graphs a cache holds at most; past it the cache starts over (finished sequences' graphs stay until then).
const max_graphs = 128;

var gens = std.atomic.Value(u64).init(1);

/// A sequence's or a draft's own number for the keys: a freed one's graphs never match a new one at its addresses.
pub fn nextGen() u64 {
    return gens.fetchAdd(1, .monotonic);
}

/// On by default (the same kernels, launched from a graph); TF_FLASHNEXT_WINDOW_GRAPH=0: every pass eagerly.
pub fn enabled() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_GRAPH", true) catch true;
}

/// TF_FLASHNEXT_WINDOW_GRAPH_PARITY: explicit override, or null when unset.
pub fn retainSettleGraphsDefault(default: bool) bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_GRAPH_PARITY", default) catch default;
}

/// TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1: retain both whole-accept state/spare pointer directions.
pub fn retainSettleGraphs() bool {
    return retainSettleGraphsDefault(false);
}

/// TF_THOR_ZERO_BUBBLE_GRAPH=1: opt-in zero-bubble verify/rollback graph chaining on Thor
/// (graphs tail copies + direct Head2/Head1b best_out + pinned ring lateCtl + device-scalar lateRollDev + flushLate).
pub fn zeroBubbleOn() bool {
    const v = std.c.getenv("TF_THOR_ZERO_BUBBLE_GRAPH") orelse return false;
    const s = std.mem.span(v);
    return s.len > 0 and !std.mem.eql(u8, s, "0") and !std.mem.eql(u8, s, "false");
}

/// Standard multi-row verify window widths (M = 1, 4, 8, 12, 16) captured cleanly by window graphs.
pub const verify_window_buckets = [_]usize{ 1, 4, 8, 12, 16 };

/// True when `ngram` holds a GPU-resident PLE table (Track A2 `hasGpuPle4` compatibility via comptime introspection).
pub fn hasGpuPle(ngram: anytype) bool {
    const T = switch (@typeInfo(@TypeOf(ngram))) {
        .pointer => |p| p.child,
        else => @TypeOf(ngram),
    };
    if (comptime @hasDecl(T, "hasGpuPle4")) return ngram.hasGpuPle4();
    if (comptime @hasDecl(T, "hasGpu")) return ngram.hasGpu();
    if (comptime @hasField(T, "gpu")) return ngram.gpu != null;
    return false;
}

/// attnRows' host values for rows ending at `ends` in a `cap`-token cache: dense chunks, the score grid (0: none).
pub const Geometry = struct {
    chunks: u32,
    score_grid: u32,

    pub fn at(ends: usize, cap: usize) Geometry {
        const ratio = wt.index_ratio;
        const nb = parts.scoreStride(cap);
        const scored = ends / ratio > wt.index_top;
        return .{
            .chunks = @intCast((@min(ends, wt.dense_keys) + 511) / 512),
            .score_grid = if (scored) @intCast((@min(nb, (ends + ratio - 1) / ratio) + 63) / 64) else 0,
        };
    }
};

/// A key's two hashes: `shape` decides which kernels launch (the graph's slot), `moving` holds every other host value.
const Hash = struct {
    shape: std.hash.Wyhash = .init(0),
    moving: std.hash.Wyhash = .init(0),

    fn fixed(h: *Hash, v: u64) void {
        h.shape.update(std.mem.asBytes(&v));
    }

    /// Values a held graph takes in place (buffers, lengths, the sequence's number); whether each is 0 stays a shape.
    fn values(h: *Hash, vs: []const u64) void {
        for (vs) |v| {
            h.moving.update(std.mem.asBytes(&v));
            h.fixed(@intFromBool(v != 0));
        }
    }

    /// The length's host values: the score grid on or off launches other kernels, its size and the chunks do not.
    fn geometry(h: *Hash, g: Geometry) void {
        h.values(&[_]u64{ g.chunks, g.score_grid });
    }

    fn keep(h: *Hash, k: ?*const parts.Keep) void {
        const kept = k orelse return h.fixed(0);
        h.fixed(1);
        h.values(std.mem.bytesAsSlice(u64, std.mem.asBytes(kept)));
    }
};

/// Every buffer a pass takes from a sequence's tables (conv windows, states, caches, tail, page table) as one value.
pub fn pieces(seq: anytype) u64 {
    const S = switch (@typeInfo(@TypeOf(seq))) {
        .pointer => |p| p.child,
        else => @TypeOf(seq),
    };
    var d: Digest = .{};
    inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
        for (@field(seq, f)) |b| d.add(b.ptr);
    }
    const pg = if (@hasField(S, "pg")) seq.pg else seq.pg();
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

/// A verify window's pass (Engine.forward): its rows and `hooks`' outputs, then the sequence's buffers and length.
pub const Key = struct {
    rows: u32,
    shape: u64,
    moving: u64,

    pub fn init(seq: anytype, pos0: usize, rows: usize, s: *const parts.Scratch, scores: u64, model: u64, hooks: parts.Hooks) Key {
        return initParity(seq, pos0, rows, s, scores, model, hooks, retainSettleGraphs());
    }

    pub fn initParity(seq: anytype, pos0: usize, rows: usize, s: *const parts.Scratch, scores: u64, model: u64, hooks: parts.Hooks, retain_parity: bool) Key {
        var h: Hash = .{};
        h.geometry(.at(pos0 + rows, seq.cap));
        h.values(&[_]u64{ seq.gen, seq.cap, pieces(seq), s.h, s.cap, scores, model, hooks.logits_out, hooks.streams });
        if (retain_parity) {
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
        if (hooks.head2_best != 0) { // absent: key hashes identically to v0.6.1
            h.fixed(1);
            h.values(&[_]u64{hooks.head2_best});
        }
        h.fixed(hooks.head_k);
        h.fixed(@intFromBool(s.part_zero));
        return .{ .rows = @intCast(rows), .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// One piece of the draft head's pass (forwardHead): its rows, whether it is the last and scores, then its buffers.
pub const HeadKey = struct {
    rows: u32,
    last: bool,
    scores: bool,
    shape: u64,
    moving: u64,

    pub fn init(d: anytype, rows: usize, last: bool, scores: bool, input: u64, s: *const parts.Scratch, score_rows: u64) HeadKey {
        var h: Hash = .{};
        h.fixed(@intFromBool(s.part_zero));
        h.geometry(.at(d.len + rows, d.cap));
        h.values(&[_]u64{ d.gen, d.cap, d.kc.ptr, input, d.out.ptr, d.dlogits.ptr, s.h, s.cap, score_rows });
        return .{ .rows = @intCast(rows), .last = last, .scores = scores, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// Several streams' drafted windows in one pass (Engine.windows): each lane's rows and outputs, then its buffers.
pub const SharedKey = struct {
    lanes: u32,
    rows: u32,
    /// The round's attention in one launch (cuda_batch_lanes.useAttn), other kernels than the per-lane ones.
    attn: bool,
    shape: u64,
    moving: u64,

    pub fn init(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool, head_k: u8) SharedKey {
        return initEx(lanes, s, scores, model, out, attn, head_k, 0);
    }

    pub fn initEx(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool, head_k: u8, head2_best: u64) SharedKey {
        var h: Hash = .{};
        h.fixed(head_k);
        h.fixed(@intFromBool(head2_best != 0));
        h.fixed(@intFromBool(s.part_zero));
        var rows: usize = 0;
        for (lanes) |l| {
            h.fixed(l.rows);
            h.geometry(.at(l.pos + l.rows, l.seq.cap));
            h.values(&[_]u64{ l.seq.gen, pieces(l.seq), l.seq.cap, l.streams, l.logits });
            h.keep(l.keep);
            rows += l.rows;
        }
        h.values(&[_]u64{ s.h, s.cap, s.lanes_dev, scores, model, out, head2_best });
        return .{ .lanes = @intCast(lanes.len), .rows = @intCast(rows), .attn = attn, .shape = h.shape.final(), .moving = h.moving.final() };
    }

    /// Shape-invariant SharedKey when device lane tables (PLE + GDN + attn64 + streams) hold all per-lane state:
    /// replays identical CUDA graph across rounds regardless of per-lane row counts or buffer movements.
    pub fn initPooled(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool, dev_ok: bool, head_k: u8, head2_best: u64) SharedKey {
        if (!dev_ok) return initEx(lanes, s, scores, model, out, attn, head_k, head2_best);
        var h: Hash = .{};
        h.fixed(1); // pooled dev-table key namespace
        h.fixed(head_k);
        h.fixed(@intFromBool(head2_best != 0));
        h.fixed(@intFromBool(s.part_zero));
        var rows: usize = 0;
        var widest: usize = 0;
        var any_logits = false;
        var max_blocks: usize = 0;
        var max_chunks: usize = 0;
        var max_cap: usize = 0;
        for (lanes) |l| {
            rows += l.rows;
            widest = @max(widest, l.rows);
            if (l.logits != 0) any_logits = true;
            const ends = l.pos + l.rows;
            if (ends / wt.index_ratio > wt.index_top) {
                const nb = parts.scoreStride(l.seq.cap);
                max_blocks = @max(max_blocks, @min(nb, (ends + wt.index_ratio - 1) / wt.index_ratio));
            }
            max_chunks = @max(max_chunks, (@min(ends, wt.dense_keys) + 511) / 512);
            max_cap = @max(max_cap, l.seq.cap);
        }
        const sg_bucket: usize = if (max_blocks > 0) (max_blocks + 63) / 64 else 0;
        const nb_max: usize = parts.scoreStride(max_cap);
        h.fixed(widest);
        h.fixed(sg_bucket);
        h.fixed(max_chunks);
        h.fixed(nb_max);
        h.fixed(@intFromBool(any_logits));
        h.fixed(s.h);
        h.fixed(s.cap);
        h.fixed(s.lanes_dev);
        h.fixed(scores);
        h.fixed(model);
        h.fixed(out);
        h.fixed(head2_best);
        if (any_logits) {
            for (lanes) |l| h.values(&[_]u64{ l.rows, l.logits });
        }
        return .{ .lanes = @intCast(lanes.len), .rows = @intCast(rows), .attn = attn, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A group of streams' draft-head pieces in one pass (Ops.headGroup): each lane's rows, then its buffers.
pub const HeadManyKey = struct {
    lanes: u32,
    rows: u32,
    scores: bool,
    shape: u64,
    moving: u64,

    pub fn init(ds: anytype, nexts: anytype, inputs: []const u64, total: usize, scores: bool, s: *const parts.Scratch, score_rows: u64) HeadManyKey {
        return initReduce(ds, nexts, inputs, total, scores, s, score_rows, null);
    }

    pub fn initReduce(ds: anytype, nexts: anytype, inputs: []const u64, total: usize, scores: bool, s: *const parts.Scratch, score_rows: u64, reduce_k: ?usize) HeadManyKey {
        var h: Hash = .{};
        h.fixed(@intFromBool(s.part_zero));
        h.fixed(if (reduce_k) |rk| @as(u64, rk) + 1 else 0);
        for (ds, nexts, inputs) |d, nx, input| {
            h.fixed(nx.len);
            h.geometry(.at(d.len + nx.len, d.cap));
            h.values(&[_]u64{ d.gen, d.kc.ptr, d.cap, input, d.out.ptr, d.dlogits.ptr });
        }
        h.values(&[_]u64{ s.h, s.cap, score_rows });
        return .{ .lanes = @intCast(ds.len), .rows = @intCast(total), .scores = scores, .shape = h.shape.final(), .moving = h.moving.final() };
    }

    pub fn initPooled(ds: anytype, nexts: anytype, inputs: []const u64, total: usize, scores: bool, s: *const parts.Scratch, score_rows: u64, reduce_k: ?usize, dev_ok: bool, best_dev: u64) HeadManyKey {
        if (!dev_ok) return initReduce(ds, nexts, inputs, total, scores, s, score_rows, reduce_k);
        var h: Hash = .{};
        h.fixed(1); // pooled dev-table namespace
        h.fixed(@intFromBool(s.part_zero));
        h.fixed(if (reduce_k) |rk| @as(u64, rk) + 1 else 0);
        h.fixed(@intFromBool(scores and total > ds.len));
        var widest: usize = 0;
        var max_blocks: usize = 0;
        var max_chunks: usize = 0;
        var max_cap: usize = 0;
        for (ds, nexts) |d, nx| {
            widest = @max(widest, nx.len);
            const ends = d.len + nx.len;
            if (ends / wt.index_ratio > wt.index_top) {
                const nb = parts.scoreStride(d.cap);
                max_blocks = @max(max_blocks, @min(nb, (ends + wt.index_ratio - 1) / wt.index_ratio));
            }
            max_chunks = @max(max_chunks, (@min(ends, wt.dense_keys) + 511) / 512);
            max_cap = @max(max_cap, d.cap);
        }
        const sg_bucket: usize = if (max_blocks > 0) (max_blocks + 63) / 64 else 0;
        const nb_max: usize = parts.scoreStride(max_cap);
        h.fixed(widest);
        h.fixed(sg_bucket);
        h.fixed(max_chunks);
        h.fixed(nb_max);
        h.fixed(s.h);
        h.fixed(s.cap);
        h.fixed(s.lanes_dev);
        h.fixed(score_rows);
        if (reduce_k != null) h.fixed(best_dev);
        return .{ .lanes = @intCast(ds.len), .rows = @intCast(total), .scores = scores, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A partial keep's replay over the DeltaNet layers (Ops.rollback): rows kept, then every buffer it touches.
pub const RollbackKey = struct {
    keep: u32,
    shape: u64,
    moving: u64,

    pub fn init(seq: anytype, d: anytype, keep: usize, s: *const parts.Scratch) RollbackKey {
        var h: Hash = .{};
        h.values(&[_]u64{ seq.gen, d.gen, seq.tail.ptr, d.saved.ptr, s.h, s.cap });
        for (seq.conv) |b| h.values(&[_]u64{b.ptr});
        for (seq.state) |b| h.values(&[_]u64{b.ptr});
        h.keep(&d.keep);
        return .{ .keep = @intCast(keep), .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A device-scalar-driven late rollback (tf_thor_late_roll_dev_k): invariant to runtime `keep`, so 1 graph covers all keep in 1..max_rows.
pub const LateRollKey = struct {
    n_jobs: u32,
    max_rows: u32,
    shape: u64,
    moving: u64,

    pub fn init(seq_gen: u64, draft_gen: u64, n_jobs: usize, max_rows: usize, jobs_dev: u64, kept_dev: u64, dst_ctl: u64) LateRollKey {
        var h: Hash = .{};
        h.values(&[_]u64{ seq_gen, draft_gen, jobs_dev, kept_dev, dst_ctl });
        return .{
            .n_jobs = @intCast(n_jobs),
            .max_rows = @intCast(max_rows),
            .shape = h.shape.final(),
            .moving = h.moving.final(),
        };
    }
};

/// A graphed RecoverSSM flushLate pass: commits all pending journal rows across all DeltaNet layers in 1 graph replay.
pub const FlushLateKey = struct {
    layers: u32,
    shape: u64,
    moving: u64,

    pub fn init(seq: anytype, d: anytype, n_linear: usize) FlushLateKey {
        var h: Hash = .{};
        h.values(&[_]u64{ seq.gen, d.gen, if (d.log) |b| b.ptr else 0 });
        for (seq.state) |b| h.values(&[_]u64{b.ptr});
        h.keep(&d.keep);
        return .{ .layers = @intCast(n_linear), .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A key without what moves between runs of one held graph (`moving`): the graph's slot.
pub fn slotOf(key: anytype) @TypeOf(key) {
    var slot = key;
    slot.moving = 0;
    return slot;
}

pub fn Cache(comptime K: type) type {
    return struct {
        const Self = @This();
        /// A held graph and the whole key it was last recorded for; the map holds it under its slot (slotOf).
        const Held = struct { key: K, exec: cuda.graph.Exec };
        map: std.AutoHashMapUnmanaged(K, Held) = .empty,
        /// Slots run eagerly until seen enough times to pay back capture (SharedKey waits 4 hits to avoid transient shape thrash).
        seen: std.AutoHashMapUnmanaged(K, u8) = .empty,
        /// Every run, including eager warm-ups and disabled-graph fallbacks; updates and replays split graph launches.
        calls: u64 = 0,
        captures: u64 = 0,
        replays: u64 = 0,
        /// Held graphs re-recorded at a new length, for a new sequence or on other buffers and updated in place.
        updates: u64 = 0,
        /// A capture failed: every later pass runs eagerly (logged once).
        off: bool = false,

        pub fn clear(c: *Self, gpa: std.mem.Allocator) void {
            var it = c.map.valueIterator();
            while (it.next()) |h| h.exec.deinit();
            c.map.clearAndFree(gpa);
            c.seen.clearAndFree(gpa);
        }

        /// `pass.run()` (kernels only: its uploads already queued) as `key`'s graph, captured first when new.
        pub fn run(c: *Self, gpa: std.mem.Allocator, stream: cuda.Stream, key: K, pass: anytype) !void {
            c.calls += 1;
            if (c.off) return pass.run();
            const slot = slotOf(key);
            if (c.map.getPtr(slot)) |h| {
                if (std.meta.eql(h.key, key)) {
                    c.replays += 1;
                    return h.exec.launchOn(stream);
                }
                // the same pass at another length, sequence or lane: recorded again, the held graph updated in place
                refresh(stream, pass, &h.exec) catch |err| return c.fail(err, pass);
                h.key = key;
                c.updates += 1;
                return h.exec.launchOn(stream);
            }
            const limit: usize = if (K == HeadManyKey or K == SharedKey) 512 else max_graphs;
            if (c.map.count() >= limit) c.clear(gpa) else if (c.seen.count() >= 4 * limit) c.seen.clearRetainingCapacity();
            const capture_after: u8 = if (K == SharedKey) 2 else if (K == LateRollKey or K == FlushLateKey) 0 else 1;
            if (capture_after > 0) {
                const entry = try c.seen.getOrPut(gpa, slot);
                if (!entry.found_existing) {
                    entry.value_ptr.* = 1;
                    return pass.run();
                }
                if (entry.value_ptr.* < capture_after) {
                    entry.value_ptr.* += 1;
                    return pass.run();
                }
            }
            var exec = capture(stream, pass) catch |err| return c.fail(err, pass);
            errdefer exec.deinit();
            try c.map.put(gpa, slot, .{ .key = key, .exec = exec });
            c.captures += 1;
            if (c.captures % 64 == 1) std.log.info("{s} graphs: {d} calls, {d} captured, {d} updated, {d} replayed, {d} held", .{ @typeName(K), c.calls, c.captures, c.updates, c.replays, c.map.count() });
            try exec.launchOn(stream);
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
    window_pre: Cache(Key) = .{},
    window_post: Cache(Key) = .{},
    head: Cache(HeadKey) = .{},
    rollback: Cache(RollbackKey) = .{},
    late_roll: Cache(LateRollKey) = .{},
    flush_late: Cache(FlushLateKey) = .{},
    shared: Cache(SharedKey) = .{},
    shared_pre: Cache(SharedKey) = .{},
    shared_post: Cache(SharedKey) = .{},
    head_many: Cache(HeadManyKey) = .{},

    pub fn clear(g: *Graphs, gpa: std.mem.Allocator) void {
        g.window.clear(gpa);
        g.window_pre.clear(gpa);
        g.window_post.clear(gpa);
        g.head.clear(gpa);
        g.rollback.clear(gpa);
        g.late_roll.clear(gpa);
        g.flush_late.clear(gpa);
        g.shared.clear(gpa);
        g.shared_pre.clear(gpa);
        g.shared_post.clear(gpa);
        g.head_many.clear(gpa);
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

/// The pass's kernels captured and instantiated (uploaded to the device), nothing launched.
fn capture(stream: cuda.Stream, pass: anytype) !cuda.graph.Exec {
    var graph = try record(stream, pass);
    defer graph.deinit();
    var exec = try graph.instantiate();
    errdefer exec.deinit();
    try exec.upload(stream);
    return exec;
}

/// `exec` with the pass's values recorded now; a pass of other launches (another topology) gets a new executable.
fn refresh(stream: cuda.Stream, pass: anytype, exec: *cuda.graph.Exec) !void {
    var graph = try record(stream, pass);
    defer graph.deinit();
    if (try exec.update(graph) == .success) return;
    var fresh = try graph.instantiate();
    errdefer fresh.deinit();
    try fresh.upload(stream);
    exec.deinit();
    exec.* = fresh;
}

/// A window's uploads ahead of its pass: ids and positions, then its n-gram rows gathered and queued behind one fence.
/// Compatible with both CPU PLE and A2's GPU-resident PLE (which avoids host gather/upload when present).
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
    const NgramT = @typeInfo(@TypeOf(p.m.ngram)).pointer.child;
    if (hasGpuPle(p.m.ngram)) {
        if (comptime @hasDecl(NgramT, "gatherGpuTokens") and @TypeOf(s.ids) == u64) {
            if (p.lanes.len == 0) {
                try s.uploaded();
                try p.m.ngram.gatherGpuTokens(
                    p.stream,
                    s.ids,
                    0,
                    @intCast(p.seq.history[0]),
                    @intCast(p.seq.history[1]),
                    s.ple_emb,
                    s.ple_xs,
                    n,
                );
                if (comptime @hasDecl(NgramT, "advanceHistory")) {
                    NgramT.advanceHistory(p.seq.history[0..], ids);
                }
                p.staged = true;
                return;
            }
        }
        if (comptime @hasDecl(NgramT, "stageGpu")) {
            try p.m.ngram.stageGpu(p, ids);
            try s.uploaded();
            p.staged = true;
            return;
        }
        if (comptime @hasDecl(NgramT, "skipsHostGather")) {
            if (p.m.ngram.skipsHostGather()) {
                try s.uploaded();
                p.staged = true;
                return;
            }
        }
    }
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

/// TF_THOR_PLE_OVERLAP=0 disables Layer-0 split-graph overlap with O_DIRECT AIO (default ON when direct != null and GPU PLE inactive).
pub fn pleOverlapOn(p: anytype) bool {
    if (p.m.layers.len <= wt.ple_layer or hasGpuPle(p.m.ngram) or p.m.ngram.direct == null) return false;
    if (std.c.getenv("TF_THOR_PLE_OVERLAP")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return true;
}

/// Stage ids/pos/lanes_tab only so GPU can start Embed + Layer 0 while CPU gathers PLE via O_DIRECT Linux AIO.
pub fn stagePre(p: anytype, ids: []const u32, pos0: usize) !void {
    const s = p.s;
    const n = ids.len;
    if (n == 0 or n > s.cap) return error.UnexpectedTensor;
    try s.ready();
    p.pos0 = pos0;
    const was = p.prepared;
    p.prepared = true;
    defer p.prepared = was;
    try p.stage(ids);
    p.staged = true;
}

/// Gather PLE embeddings via O_DIRECT AIO (overlapped with GPU Layer 0), then upload ple_emb/ple_xs and fence.
pub fn stagePle(p: anytype, ids: []const u32) !void {
    const s = p.s;
    const n = ids.len;
    const emb = s.hostEmb(n);
    const xs = s.hostXs(n);
    var gather: parts.Gather = .{ .ngram = p.m.ngram, .history = p.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = p.io, .lanes = p.lanes };
    gather.main();
    if (gather.failed) |err| return err;
    try p.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
    try p.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
    try s.uploaded();
}

pub fn SplitChunk(comptime P: type, comptime pre: bool) type {
    return struct {
        p: *P,
        ids: []const u32,
        pos0: usize,

        pub fn run(r: @This()) !void {
            const tail = r.p.hooks.tail;
            if (pre) {
                if (tail) |t| try t.first(r.p.stream);
                r.p.split = .pre_ple;
                defer r.p.split = .full;
                try r.p.chunk(r.ids, r.pos0, null);
            } else {
                r.p.split = .post_ple;
                defer r.p.split = .full;
                try r.p.chunk(r.ids, r.pos0, null);
                if (tail) |t| try t.last(r.p.stream, r.p.s.ple_nrow);
            }
        }
    };
}

/// Run graphed pass split at ple_layer so O_DIRECT Linux AIO PLE gather overlaps behind BOTH stagePre AND GPU Embed + Layer 0.
pub fn runOverlap(e: anytype, key: anytype, p: anytype, ids: []const u32, pos0: usize, comptime is_shared: bool) !void {
    const P = @typeInfo(@TypeOf(p)).pointer.child;
    const s = p.s;
    const n = ids.len;
    if (n == 0 or n > s.cap) return error.UnexpectedTensor;
    try s.ready();
    const emb = s.hostEmb(n);
    const xs = s.hostXs(n);
    var gather: parts.Gather = .{ .ngram = p.m.ngram, .history = p.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = p.io, .lanes = p.lanes };
    const GatherRunner = struct {
        fn call(ctx: *anyopaque) void {
            const g: *parts.Gather = @ptrCast(@alignCast(ctx));
            g.main();
        }
    };
    const direct_opt = p.m.ngram.direct;
    const used_worker = if (direct_opt) |d| d.submitGather(&gather, GatherRunner.call) else false;
    var thread: ?std.Thread = if (!used_worker)
        (std.Thread.spawn(.{}, parts.Gather.main, .{&gather}) catch blk: {
            gather.main();
            break :blk null;
        })
    else
        null;
    errdefer {
        if (used_worker) direct_opt.?.joinGather();
        if (thread) |th| th.join();
    }
    p.pos0 = pos0;
    const was = p.prepared;
    p.prepared = true;
    {
        defer p.prepared = was;
        try p.stage(ids);
    }
    p.staged = true;
    var fenced = false;
    errdefer if (!fenced) s.uploaded() catch {};
    const pre_cache = if (is_shared) &e.graphs.shared_pre else &e.graphs.window_pre;
    const post_cache = if (is_shared) &e.graphs.shared_post else &e.graphs.window_post;
    try pre_cache.run(e.gpa, e.stream.*, key, SplitChunk(P, true){ .p = p, .ids = ids, .pos0 = pos0 });
    if (used_worker) direct_opt.?.joinGather();
    if (thread) |th| th.join();
    thread = null;
    if (gather.failed) |err| return err;
    try p.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
    try p.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
    try s.uploaded();
    fenced = true;
    try post_cache.run(e.gpa, e.stream.*, key, SplitChunk(P, false){ .p = p, .ids = ids, .pos0 = pos0 });
}

test "LateRollKey is keep-invariant and isolates jobs/kept/ctl buffer changes" {
    const a = LateRollKey.init(1, 2, 31, 8, 0x1000, 0x2000, 0);
    const b = LateRollKey.init(1, 2, 31, 8, 0x1000, 0x2000, 0);
    try std.testing.expectEqual(a, b);
    // Moving buffers share the same slot so cuGraphExecUpdate updates in place.
    const moved = LateRollKey.init(1, 2, 31, 8, 0x1100, 0x2000, 0);
    try std.testing.expect(!std.meta.eql(a, moved));
    try std.testing.expectEqual(slotOf(a), slotOf(moved));
    // Enabling fused ctl advance (dst_ctl != 0) gets its own topology slot.
    const fused = LateRollKey.init(1, 2, 31, 8, 0x1000, 0x2000, 0x3000);
    try std.testing.expect(!std.meta.eql(slotOf(a), slotOf(fused)));
    // Different max_rows (e.g. M=8 vs M=16 verify window) gets its own slot.
    const m16 = LateRollKey.init(1, 2, 31, 16, 0x1000, 0x2000, 0);
    try std.testing.expect(!std.meta.eql(slotOf(a), slotOf(m16)));
}

test "hasGpuPle detects A2 GPU PLE interfaces without breaking CPU-only Ngram" {
    const CpuOnly = struct { direct: ?*anyopaque = null };
    const WithHasGpuPle4 = struct {
        on: bool,
        pub fn hasGpuPle4(self: *const @This()) bool {
            return self.on;
        }
    };
    const WithHasGpu = struct {
        on: bool,
        pub fn hasGpu(self: *const @This()) bool {
            return self.on;
        }
    };
    const WithField = struct { gpu: ?*anyopaque = null };
    var cpu: CpuOnly = .{};
    try std.testing.expect(!hasGpuPle(&cpu));
    var p4_off: WithHasGpuPle4 = .{ .on = false };
    var p4_on: WithHasGpuPle4 = .{ .on = true };
    try std.testing.expect(!hasGpuPle(&p4_off));
    try std.testing.expect(hasGpuPle(&p4_on));
    var g_off: WithHasGpu = .{ .on = false };
    var g_on: WithHasGpu = .{ .on = true };
    try std.testing.expect(!hasGpuPle(&g_off));
    try std.testing.expect(hasGpuPle(&g_on));
    var f_off: WithField = .{ .gpu = null };
    var f_on: WithField = .{ .gpu = @ptrFromInt(0x1000) };
    try std.testing.expect(!hasGpuPle(&f_off));
    try std.testing.expect(hasGpuPle(&f_on));
}

test {
    _ = @import("cuda_window_graph_test.zig");
    _ = @import("cuda_prompt_windows.zig");
    _ = @import("cuda_mtp_roll.zig");
    _ = @import("cuda_mtp_ops.zig");
    _ = @import("cuda_head2.zig");
}
