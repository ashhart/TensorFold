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

/// V16-C3: Bucketed drain-tail graph gating (`{256, 192, 128, 64, 32}`) & in-place `max_chunks`/`sg_bucket` updates
/// eliminating 11.7-14.1 ms `cuGraphInstantiateWithFlags` drain capture stalls (`TF_THOR_V16_DRAIN_BUCKETS=1`, default OFF).
pub const v16_drain_buckets_env = "TF_THOR_V16_DRAIN_BUCKETS";
pub const v16_drain_row_buckets = [_]u32{ 32, 64, 128, 192, 256 };
pub const v16_transient_capture_after: u8 = 8;

pub fn v16DrainBucketsEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn v16DrainBucketsEnabled() bool {
    const v = if (std.c.getenv(v16_drain_buckets_env)) |p| std.mem.span(p) else null;
    return v16DrainBucketsEnabledFor(v);
}

/// True iff `(rows, lanes)` is a canonical steady-state bucket (`rows in {32, 64, 128, 192, 256}`
/// or `lanes in {2, 4, 8, 16, 24, 32, 48, 64}`) that merits eager CUDA graph capture after 2 hits.
/// Transient drain-tail shapes (`lanes = 63, 61, 57, ...`) live 1-4 rounds and wait for `v16_transient_capture_after` (8)
/// hits so they never trigger 11.7-14.1 ms `cuGraphInstantiateWithFlags` stalls.
pub fn isDrainCanonicalBucket(rows: u32, lanes: u32) bool {
    for (v16_drain_row_buckets) |b| if (rows == b) return true;
    return lanes == 2 or lanes == 4 or lanes == 8 or lanes == 16 or lanes == 24 or lanes == 32 or lanes == 48 or lanes == 64;
}

pub fn sharedCaptureAfter(rows: u32, lanes: u32, v16_drain_on: bool) u8 {
    if (!v16_drain_on) return 2;
    return if (isDrainCanonicalBucket(rows, lanes)) 2 else v16_transient_capture_after;
}

/// V18: Split `SharedKey` graph at `ple_layer` (`shared_pre` = Embed+L0 ~31 nodes/~35us launch -> ~2.2ms GPU;
/// `shared_post` = L1..L39+Head ~1,239 nodes/~1.38ms CPU launch 100% hidden behind Layer 0 on GPU!).
/// Strictly default OFF (`0`) = exact V17 monolithic `shared` graph; `+0.000000` bit-exact kernel order.
pub const v18_shared_graph_split_env = "TF_THOR_V18_SHARED_GRAPH_SPLIT";

pub fn v18SharedGraphSplitEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    const t = std.mem.trim(u8, s, " \t\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn v18SharedGraphSplitEnabled() bool {
    const v = if (std.c.getenv(v18_shared_graph_split_env)) |p| std.mem.span(p) else null;
    return v18SharedGraphSplitEnabledFor(v);
}

/// V18: Defer solo (`B=1`) `Key` graph capture for sequences that already participated in a multi-lane
/// `SharedKey` pass (drain-tail stragglers with only a few rounds left!), avoiding `4 x 10 ms` wasted
/// `cuGraphInstantiateWithFlags` churn while leaving pure solo C1/Voice streams untouched (`capture_after=1`).
/// Default `0` = OFF (exact V17); value in `2..32` sets `capture_after` for drain-tail solo stragglers.
pub const v18_drain_solo_capture_env = "TF_THOR_V18_DRAIN_SOLO_CAPTURE";
/// V19.1: Include paged vs contiguous (`pg.pt != 0`) in `Key.shape` so mixed solo/drain transitions
/// never trigger `CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE` (error 910) + ~15 ms re-instantiation.
pub const v191_key_shape_fix_env = "TF_THOR_V191_KEY_SHAPE_FIX";
pub fn v191KeyShapeFixEnabledFor(v: ?[]const u8) bool {
    const str = v orelse return false;
    const t = std.mem.trim(u8, str, " \t\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}
pub fn v191KeyShapeFixEnabled() bool {
    const v = if (std.c.getenv(v191_key_shape_fix_env)) |p| std.mem.span(p) else null;
    return v191KeyShapeFixEnabledFor(v);
}

pub fn v18DrainSoloCaptureFor(v: ?[]const u8) u8 {
    const s = v orelse return 0;
    const t = std.mem.trim(u8, s, " \t\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
        return 0;
    }
    const n = std.fmt.parseInt(u8, t, 10) catch return 0;
    if (n < 2) return 0;
    return @min(n, 32);
}

pub fn v18DrainSoloCapture() u8 {
    const v = if (std.c.getenv(v18_drain_solo_capture_env)) |p| std.mem.span(p) else null;
    return v18DrainSoloCaptureFor(v);
}

/// V16.5: Cap `SharedKey` CUDA graph capture/replay at total verify/decode rows `M <= max_m`
/// (`TF_THOR_V165_SHARED_GRAPH_MAX_M=<u32>`, default `0` = unlimited / exact V16.4).
/// When `> 0` and `rows > max_m` (e.g. `127` skips `SharedKey` graphs at `M >= 128` where `cuGraphLaunch`
/// CPU overhead + capture stalls exceed eager launch cost), bypasses `SharedKey` graph capture/replay and
/// runs the bit-exact eager path instead, while keeping `SharedKey` graphs active for `M <= max_m` (low-concurrency).
pub const v165_shared_graph_max_m_env = "TF_THOR_V165_SHARED_GRAPH_MAX_M";

pub fn sharedGraphMaxMFor(raw: ?[]const u8) u32 {
    const s = raw orelse return 0;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
        return 0;
    }
    return std.fmt.parseInt(u32, t, 10) catch 0;
}

pub fn sharedGraphMaxM() u32 {
    const raw = if (std.c.getenv(v165_shared_graph_max_m_env)) |p| std.mem.span(p) else null;
    return sharedGraphMaxMFor(raw);
}

pub fn sharedGraphAllowedFor(rows: usize, max_m: u32) bool {
    return max_m == 0 or rows <= @as(usize, max_m);
}

pub fn sharedGraphAllowed(rows: usize) bool {
    return sharedGraphAllowedFor(rows, sharedGraphMaxM());
}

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
        if (v191KeyShapeFixEnabled()) {
            const S = switch (@typeInfo(@TypeOf(seq))) {
                .pointer => |p| p.child,
                else => @TypeOf(seq),
            };
            const pg = if (@hasField(S, "pg")) seq.pg else seq.pg();
            h.fixed(@intFromBool(pg.pt != 0));
        }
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

    /// Shape-invariant SharedKey when device lane tables (PLE + GDN + attn64 + streams + optional device-table taps)
    /// hold all per-lane state: replays identical CUDA graph across rounds regardless of per-lane row counts or buffer movements.
    pub fn initPooled(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool, dev_ok: bool, head_k: u8, head2_best: u64) SharedKey {
        return initPooledTaps(lanes, s, scores, model, out, attn, dev_ok, head_k, head2_best, 0);
    }

    pub fn initPooledTaps(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool, dev_ok: bool, head_k: u8, head2_best: u64, taps_tag: u8) SharedKey {
        return initPooledTapsEx(lanes, s, scores, model, out, attn, dev_ok, head_k, head2_best, taps_tag, v16DrainBucketsEnabled());
    }

    pub fn initPooledTapsEx(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool, dev_ok: bool, head_k: u8, head2_best: u64, taps_tag: u8, v16_drain_on: bool) SharedKey {
        if (!dev_ok) {
            if (taps_tag == 0) return initEx(lanes, s, scores, model, out, attn, head_k, head2_best);
            var key = initEx(lanes, s, scores, model, out, attn, head_k, head2_best);
            var extra: std.hash.Wyhash = .init(key.shape);
            const tag64: u64 = taps_tag;
            extra.update(std.mem.asBytes(&tag64));
            key.shape = extra.final();
            return key;
        }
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
        if (v16_drain_on) {
            // V16-C3: `sg_bucket != 0` toggles whether `scores` launches (topology), while `max_chunks` and
            // nonzero `sg_bucket` only change grid dimensions -> <0.3 ms in-place cuGraphExecUpdate instead of 14 ms capture!
            h.fixed(@intFromBool(sg_bucket != 0));
            h.values(&[_]u64{ sg_bucket, max_chunks });
        } else {
            h.fixed(sg_bucket);
            h.fixed(max_chunks);
        }
        h.fixed(nb_max);
        h.fixed(@intFromBool(any_logits));
        h.fixed(s.h);
        h.fixed(s.cap);
        h.fixed(s.lanes_dev);
        h.fixed(scores);
        h.fixed(model);
        h.fixed(out);
        h.fixed(head2_best);
        if (taps_tag != 0) {
            const taps = @import("cuda_batch_taps.zig");
            h.fixed(taps_tag);
            h.fixed(taps.plan.n);
            h.fixed(taps.plan.ring_rows);
            h.fixed(@intFromEnum(taps.plan.mode));
            for (taps.plan.layers[0..taps.plan.n]) |ly| h.fixed(ly);
        }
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
            return c.runCaptureAfter(gpa, stream, key, pass, null);
        }

        pub fn runCaptureAfter(c: *Self, gpa: std.mem.Allocator, stream: cuda.Stream, key: K, pass: anytype, capture_after_override: ?u8) !void {
            c.calls += 1;
            if (c.off) return pass.run();
            if (comptime K == SharedKey) {
                if (!sharedGraphAllowed(key.rows)) return pass.run();
            }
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
            const capture_after: u8 = capture_after_override orelse if (K == SharedKey)
                sharedCaptureAfter(key.rows, key.lanes, v16DrainBucketsEnabled())
            else if (K == LateRollKey or K == FlushLateKey)
                0
            else
                1;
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
    /// V18: Fixed-size ring of `seq.gen` values observed in multi-lane `SharedKey` passes (zero allocs).
    shared_gens: [128]u64 = @splat(0),
    shared_gens_next: u8 = 0,

    pub fn noteSharedGen(g: *Graphs, gen: u64) void {
        if (gen == 0) return;
        for (g.shared_gens) |x| if (x == gen) return;
        g.shared_gens[g.shared_gens_next & 127] = gen;
        g.shared_gens_next +%= 1;
    }

    pub fn wasSharedGen(g: *const Graphs, gen: u64) bool {
        if (gen == 0) return false;
        for (g.shared_gens) |x| if (x == gen) return true;
        return false;
    }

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
        g.shared_gens = @splat(0);
        g.shared_gens_next = 0;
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

/// Staging layout for multi-lane GPU PLE4 metadata (`lane_of_row`, `row_in_lane`, `lane_prev`)
/// inside `s.lanes_dev` immediately past the reserved `DevTapJob` region (`dev_roll_off + 1024`).
/// Strictly disjoint from `dev_ple_off..dev_roll_off` and `DevTapJob[0..dev_max_lanes]`.
pub const ple_lanes_meta_off: usize = parts.dev_roll_off + parts.dev_max_lanes * @sizeOf(@import("cuda_batch_taps.zig").DevTapJob);

comptime {
    if (ple_lanes_meta_off % 16 != 0) @compileError("ple_lanes_meta_off must be 16-byte aligned");
    if (ple_lanes_meta_off >= parts.lanes_dev_bytes) @compileError("ple_lanes_meta_off exceeds lanes_dev_bytes");
}

pub const PleLanesMetaLayout = struct {
    lane_of_row_off: usize,
    row_in_lane_off: usize,
    lane_prev_off: usize,
    end_off: usize,

    pub fn compute(n_rows: usize, n_lanes: usize) ?PleLanesMetaLayout {
        if (n_rows == 0 or n_lanes == 0) return null;
        const lor_off = ple_lanes_meta_off;
        const lor_bytes = std.mem.alignForward(usize, n_rows * @sizeOf(i32), 16);
        const ril_off = lor_off + lor_bytes;
        const ril_bytes = std.mem.alignForward(usize, n_rows * @sizeOf(i32), 16);
        const lp_off = ril_off + ril_bytes;
        const lp_bytes = std.mem.alignForward(usize, n_lanes * 2 * @sizeOf(i32), 16);
        const end_off = lp_off + lp_bytes;
        if (end_off > parts.lanes_dev_bytes) return null;
        return .{
            .lane_of_row_off = lor_off,
            .row_in_lane_off = ril_off,
            .lane_prev_off = lp_off,
            .end_off = end_off,
        };
    }
};

/// Pack `lane_of_row [n_rows]i32`, `row_in_lane [n_rows]i32`, and `lane_prev [n_lanes * 2]i32`
/// into pinned `dev` buffer for `tf_thor_ple4_gather_lanes` / `tf_thor_ple4_exl3_gather_lanes`.
pub fn packPleLanesMeta(dev: []u8, lanes: anytype, n_rows: usize) ?PleLanesMetaLayout {
    const lay = PleLanesMetaLayout.compute(n_rows, lanes.len) orelse return null;
    if (dev.len < lay.end_off) return null;
    const lane_of_row: []i32 = @alignCast(std.mem.bytesAsSlice(i32, dev[lay.lane_of_row_off .. lay.lane_of_row_off + n_rows * @sizeOf(i32)]));
    const row_in_lane: []i32 = @alignCast(std.mem.bytesAsSlice(i32, dev[lay.row_in_lane_off .. lay.row_in_lane_off + n_rows * @sizeOf(i32)]));
    const lane_prev: []i32 = @alignCast(std.mem.bytesAsSlice(i32, dev[lay.lane_prev_off .. lay.lane_prev_off + lanes.len * 2 * @sizeOf(i32)]));
    var row0: usize = 0;
    for (lanes, 0..) |l, li| {
        if (row0 + l.rows > n_rows) return null;
        lane_prev[li * 2 + 0] = @intCast(l.seq.history[0]);
        lane_prev[li * 2 + 1] = @intCast(l.seq.history[1]);
        for (0..l.rows) |rl| {
            lane_of_row[row0 + rl] = @intCast(li);
            row_in_lane[row0 + rl] = @intCast(rl);
        }
        row0 += l.rows;
    }
    if (row0 != n_rows) return null;
    return lay;
}

/// Stage multi-lane GPU PLE4 metadata into `s.lanes_dev + ple_lanes_meta_off`, fence pinned uploads,
/// launch `gatherGpuLanes` on `p.stream`, and advance every lane's n-gram history. Returns true if handled on GPU.
pub fn stageGpuPleLanes(p: anytype, ids: []const u32) !bool {
    const s = p.s;
    const n = ids.len;
    const NgramT = @typeInfo(@TypeOf(p.m.ngram)).pointer.child;
    const ScratchT = switch (@typeInfo(@TypeOf(s))) {
        .pointer => |ptr| ptr.child,
        else => @TypeOf(s),
    };
    if (!hasGpuPle(p.m.ngram)) return false;
    if (comptime !(@hasDecl(NgramT, "gatherGpuLanes") and @TypeOf(s.ids) == u64 and @hasField(ScratchT, "lanes_dev") and @hasDecl(ScratchT, "hostLanesDev"))) {
        return false;
    }
    if (p.lanes.len == 0 or s.lanes_dev == 0) return false;
    const dev = s.hostLanesDev();
    const lay = packPleLanesMeta(dev, p.lanes, n) orelse return false;
    try p.upload(s.lanes_dev + lay.lane_of_row_off, dev[lay.lane_of_row_off..lay.end_off]);
    try s.uploaded();
    try p.m.ngram.gatherGpuLanes(
        p.stream,
        s.ids,
        s.lanes_dev + lay.lane_of_row_off,
        s.lanes_dev + lay.row_in_lane_off,
        s.lanes_dev + lay.lane_prev_off,
        s.ple_emb,
        s.ple_xs,
        n,
    );
    if (comptime @hasDecl(NgramT, "advanceHistory")) {
        var row0: usize = 0;
        for (p.lanes) |l| {
            NgramT.advanceHistory(l.seq.history[0..], ids[row0..][0..l.rows]);
            row0 += l.rows;
        }
    }
    p.staged = true;
    return true;
}

/// A window's uploads ahead of its pass: ids and positions, then its n-gram rows gathered and queued behind one fence.
/// Compatible with both CPU PLE and A2's GPU-resident PLE (solo `gatherGpuTokens` and multi-lane `gatherGpuLanes`).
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
    try @import("cuda_batch_taps.zig").stageDev(p);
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
        if (try stageGpuPleLanes(p, ids)) return;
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
    try @import("cuda_batch_taps.zig").stageDev(p);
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
        try @import("cuda_batch_taps.zig").stageDev(p);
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

test "V14-P1 SharedKey.initPooledTaps stays shape-invariant across stream rotation and isolates taps_tag" {
    const t = std.testing;
    const taps = @import("cuda_batch_taps.zig");
    const saved_plan = taps.plan;
    defer taps.plan = saved_plan;
    taps.plan = .{ .layers = .{ 19, 23, 27, 31, 35, 0, 0, 0 }, .n = 5, .ring_rows = 2048, .mode = .mean };

    var d: cuda.Driver = undefined;
    var bufs_a: [2 * wt.linear_n + 4 * wt.attn_n]cuda.DeviceBuffer = undefined;
    var bufs_b: [2 * wt.linear_n + 4 * wt.attn_n]cuda.DeviceBuffer = undefined;
    for (&bufs_a, 0..) |*b, i| b.* = .{ .d = &d, .ptr = 0x1000_0000 + i * 0x1000, .len = 0, .borrowed = true };
    for (&bufs_b, 0..) |*b, i| b.* = .{ .d = &d, .ptr = 0x2000_0000 + i * 0x1000, .len = 0, .borrowed = true };
    var hist: [2]i64 = .{ 0, 0 };
    const ln = wt.linear_n;
    const an = wt.attn_n;
    const mkLane = struct {
        fn make(gen: u64, bufs: []cuda.DeviceBuffer, rows: usize, pos: usize, streams_ptr: u64, h: *[2]i64, drv: *const cuda.Driver) parts.Lane {
            return .{
                .seq = .{
                    .gen = gen,
                    .conv = bufs[0..ln],
                    .state = bufs[ln .. 2 * ln],
                    .kc = bufs[2 * ln .. 2 * ln + an],
                    .vc = bufs[2 * ln + an .. 2 * ln + 2 * an],
                    .ikc = bufs[2 * ln + 2 * an .. 2 * ln + 3 * an],
                    .pooled = bufs[2 * ln + 3 * an .. 2 * ln + 4 * an],
                    .tail = .{ .d = drv, .ptr = bufs[0].ptr + 0x90000, .len = 0, .borrowed = true },
                    .history = h,
                    .cap = 4096,
                    .scores = 0,
                    .pg = .{},
                },
                .pos = pos,
                .rows = rows,
                .streams = streams_ptr,
            };
        }
    }.make;

    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 256;
    s.lanes_dev = 0x9000_0000;
    s.part_zero = true;

    const round1 = [_]parts.Lane{
        mkLane(101, &bufs_a, 4, 128, 0x4000_0000, &hist, &d),
        mkLane(102, &bufs_b, 2, 256, 0x4001_0000, &hist, &d),
    };
    // Round 2: streams rotate gens, swap/move buffers, change per-lane row split (3+3 vs 4+2 -> same total=6, wait widest changed -> test same widest=4!)
    const round2_same_shape = [_]parts.Lane{
        mkLane(205, &bufs_b, 2, 180, 0x5000_0000, &hist, &d),
        mkLane(206, &bufs_a, 4, 300, 0x5002_0000, &hist, &d),
    };
    const k1_mtp = SharedKey.initPooledTaps(&round1, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 0);
    const k2_mtp = SharedKey.initPooledTaps(&round2_same_shape, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 0);
    try t.expectEqual(k1_mtp, k2_mtp);
    try t.expectEqual(k1_mtp, SharedKey.initPooled(&round1, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000));

    // Device-table taps active (taps_tag = 1): ALSO 100% invariant across rotating streams & per-lane buffer moves!
    const k1_taps = SharedKey.initPooledTaps(&round1, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 1);
    const k2_taps = SharedKey.initPooledTaps(&round2_same_shape, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 1);
    try t.expectEqual(k1_taps, k2_taps);

    // taps_tag = 0 (Phase 1A MTP no-taps graph) and taps_tag = 1 (Phase 1B dev-taps graph) never collide!
    try t.expect(!std.meta.eql(slotOf(k1_mtp), slotOf(k1_taps)));

    // V16-C3 drain bucket gating & in-place max_chunks/sg_bucket updates:
    try t.expect(!v16DrainBucketsEnabledFor(null));
    try t.expect(!v16DrainBucketsEnabledFor("0"));
    try t.expect(v16DrainBucketsEnabledFor("1"));
    try t.expect(v16DrainBucketsEnabledFor("true"));

    // Default OFF preserves capture_after=2 for every shape.
    try t.expectEqual(@as(u8, 2), sharedCaptureAfter(252, 63, false));
    // ON: canonical buckets {32, 64, 128, 192, 256} and power-of-2 lanes stay eager (2); transient drain shapes wait (8).
    for (v16_drain_row_buckets) |b| try t.expectEqual(@as(u8, 2), sharedCaptureAfter(b, 53, true));
    try t.expectEqual(@as(u8, 2), sharedCaptureAfter(256, 64, true));
    try t.expectEqual(@as(u8, 2), sharedCaptureAfter(192, 48, true));
    try t.expectEqual(@as(u8, 8), sharedCaptureAfter(252, 63, true));
    try t.expectEqual(@as(u8, 8), sharedCaptureAfter(228, 57, true));
    try t.expectEqual(@as(u8, 8), sharedCaptureAfter(164, 41, true));

    // Under V16-C3 ON, crossing pos=512 (max_chunks 1 -> 2) shares slotOf for <0.3 ms cuGraphExecUpdate!
    const round_pos480 = [_]parts.Lane{
        mkLane(301, &bufs_a, 4, 480, 0x4000_0000, &hist, &d),
        mkLane(302, &bufs_b, 4, 480, 0x4001_0000, &hist, &d),
    };
    const round_pos520 = [_]parts.Lane{
        mkLane(301, &bufs_a, 4, 520, 0x4000_0000, &hist, &d),
        mkLane(302, &bufs_b, 4, 520, 0x4001_0000, &hist, &d),
    };
    const k_v15_480 = SharedKey.initPooledTapsEx(&round_pos480, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 1, false);
    const k_v15_520 = SharedKey.initPooledTapsEx(&round_pos520, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 1, false);
    try t.expect(!std.meta.eql(slotOf(k_v15_480), slotOf(k_v15_520)));
    const k_v16_480 = SharedKey.initPooledTapsEx(&round_pos480, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 1, true);
    const k_v16_520 = SharedKey.initPooledTapsEx(&round_pos520, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 1, true);
    try t.expectEqual(slotOf(k_v16_480), slotOf(k_v16_520));
    try t.expect(!std.meta.eql(k_v16_480, k_v16_520));
}

test "V14-D1 packPleLanesMeta packs multi-lane GPU PLE4 metadata disjoint from DevTapJob and stageWindow dispatches gatherGpuLanes" {
    const t = std.testing;
    const taps = @import("cuda_batch_taps.zig");
    try t.expect(ple_lanes_meta_off >= parts.dev_roll_off + parts.dev_max_lanes * @sizeOf(taps.DevTapJob));
    try t.expectEqual(@as(usize, 0), ple_lanes_meta_off % 16);

    // Steady C64 d=2 (192 rows, 64 lanes) and wide C64 d=15 (1024 rows, 64 lanes) fit with massive headroom.
    const c64_d2 = PleLanesMetaLayout.compute(192, 64) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 2048), c64_d2.end_off - c64_d2.lane_of_row_off);
    try t.expect(c64_d2.end_off <= parts.lanes_dev_bytes);
    const c64_d15 = PleLanesMetaLayout.compute(1024, 64) orelse return error.TestUnexpectedResult;
    try t.expect(c64_d15.end_off <= parts.lanes_dev_bytes);
    try t.expectEqual(@as(?PleLanesMetaLayout, null), PleLanesMetaLayout.compute(0, 64));
    try t.expectEqual(@as(?PleLanesMetaLayout, null), PleLanesMetaLayout.compute(16, 0));
    try t.expectEqual(@as(?PleLanesMetaLayout, null), PleLanesMetaLayout.compute(32768, 64));

    const FakeSeq = struct { history: *[2]i64 };
    const FakeLane = struct { seq: FakeSeq, rows: usize };
    var h0: [2]i64 = .{ 10, 11 };
    var h1: [2]i64 = .{ 20, 21 };
    var h2: [2]i64 = .{ 30, 31 };
    const lanes = [_]FakeLane{
        .{ .seq = .{ .history = &h0 }, .rows = 3 },
        .{ .seq = .{ .history = &h1 }, .rows = 2 },
        .{ .seq = .{ .history = &h2 }, .rows = 1 },
    };

    const dev_buf = try t.allocator.alignedAlloc(u8, .@"16", parts.lanes_dev_bytes);
    defer t.allocator.free(dev_buf);
    @memset(dev_buf, 0xAA);

    const lay = packPleLanesMeta(dev_buf, &lanes, 6) orelse return error.TestUnexpectedResult;
    // DevTapJob region [dev_roll_off .. ple_lanes_meta_off) must remain untouched!
    for (dev_buf[parts.dev_roll_off..ple_lanes_meta_off]) |b| try t.expectEqual(@as(u8, 0xAA), b);

    const lor: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, dev_buf[lay.lane_of_row_off .. lay.lane_of_row_off + 6 * 4]));
    const ril: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, dev_buf[lay.row_in_lane_off .. lay.row_in_lane_off + 6 * 4]));
    const lp: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, dev_buf[lay.lane_prev_off .. lay.lane_prev_off + 6 * 4]));
    try t.expectEqualSlices(i32, &.{ 0, 0, 0, 1, 1, 2 }, lor);
    try t.expectEqualSlices(i32, &.{ 0, 1, 2, 0, 1, 0 }, ril);
    try t.expectEqualSlices(i32, &.{ 10, 11, 20, 21, 30, 31 }, lp);

    // Mismatched row count safely declines packing.
    try t.expectEqual(@as(?PleLanesMetaLayout, null), packPleLanesMeta(dev_buf, &lanes, 5));

    // End-to-end stageGpuPleLanes mock: verifies gatherGpuLanes is called (not CPU gather), upload precedes fence, and every lane's history advances.
    const MockNgram = struct {
        called_lanes: bool = false,
        got_m: usize = 0,
        got_lor: u64 = 0,
        got_ril: u64 = 0,
        got_lp: u64 = 0,
        fenced_before_launch: bool = false,
        fence_flag: *bool,
        pub fn hasGpuPle4(_: *const @This()) bool {
            return true;
        }
        pub fn gatherGpuLanes(
            self: *@This(),
            _: u32,
            _: u64,
            d_lor: u64,
            d_ril: u64,
            d_lp: u64,
            _: u64,
            _: u64,
            m: usize,
        ) !void {
            self.called_lanes = true;
            self.got_m = m;
            self.got_lor = d_lor;
            self.got_ril = d_ril;
            self.got_lp = d_lp;
            self.fenced_before_launch = self.fence_flag.*;
        }
        pub fn advanceHistory(history: []i64, tokens: []const u32) void {
            for (tokens) |tok| {
                for (0..history.len - 1) |i| history[i] = history[i + 1];
                history[history.len - 1] = @intCast(tok);
            }
        }
    };
    const MockScratch = struct {
        ids: u64 = 0x1000,
        ple_emb: u64 = 0x2000,
        ple_xs: u64 = 0x3000,
        lanes_dev: u64 = 0x4000_0000,
        dev: []u8,
        fenced: bool = false,
        pub fn uploaded(self: *@This()) !void {
            self.fenced = true;
        }
        pub fn hostLanesDev(self: *const @This()) []u8 {
            return self.dev;
        }
    };
    const MockModel = struct { ngram: *MockNgram };
    const MockPass = struct {
        s: *MockScratch,
        m: MockModel,
        stream: u32 = 0,
        staged: bool = false,
        lanes: []const FakeLane,
        uploaded_dst: u64 = 0,
        uploaded_len: usize = 0,
        uploaded_before_fence: bool = false,
        pub fn upload(self: *@This(), dst: u64, bytes: []const u8) !void {
            self.uploaded_dst = dst;
            self.uploaded_len = bytes.len;
            self.uploaded_before_fence = !self.s.fenced;
        }
    };

    var sc: MockScratch = .{ .dev = dev_buf };
    var ng: MockNgram = .{ .fence_flag = &sc.fenced };
    var pass: MockPass = .{ .s = &sc, .m = .{ .ngram = &ng }, .lanes = &lanes };
    const ids = [_]u32{ 101, 102, 103, 201, 202, 301 };
    const handled = try stageGpuPleLanes(&pass, &ids);

    try t.expect(handled);
    try t.expect(pass.staged);
    try t.expect(sc.fenced);
    try t.expect(pass.uploaded_before_fence);
    try t.expect(ng.fenced_before_launch);
    try t.expect(ng.called_lanes);
    try t.expectEqual(@as(usize, 6), ng.got_m);
    try t.expectEqual(sc.lanes_dev + lay.lane_of_row_off, pass.uploaded_dst);
    try t.expectEqual(lay.end_off - lay.lane_of_row_off, pass.uploaded_len);
    try t.expectEqual(sc.lanes_dev + lay.lane_of_row_off, ng.got_lor);
    try t.expectEqual(sc.lanes_dev + lay.row_in_lane_off, ng.got_ril);
    try t.expectEqual(sc.lanes_dev + lay.lane_prev_off, ng.got_lp);
    // Every lane's history advanced identically to Ngram.rows:
    try t.expectEqual([2]i64{ 102, 103 }, h0);
    try t.expectEqual([2]i64{ 201, 202 }, h1);
    try t.expectEqual([2]i64{ 31, 301 }, h2);
}

test "V16.5 TF_THOR_V165_SHARED_GRAPH_MAX_M bypasses SharedKey capture/replay for M > max_m while keeping M <= max_m and solo Key graphed" {
    const t = std.testing;
    const a = t.allocator;
    const env = @import("sys").env;
    const abi = cuda.abi;

    // 1. Parser invariance + boundary policy checks
    for ([_]?[]const u8{ null, "", "   ", "0", " 0 \n", "false", "FALSE", "off", "-1", "abc" }) |raw| {
        try t.expectEqual(@as(u32, 0), sharedGraphMaxMFor(raw));
    }
    try t.expectEqual(@as(u32, 1), sharedGraphMaxMFor("1"));
    try t.expectEqual(@as(u32, 64), sharedGraphMaxMFor(" 64 \n"));
    try t.expectEqual(@as(u32, 127), sharedGraphMaxMFor("127"));

    // Default 0 = unlimited (exact V16.4)
    for ([_]usize{ 1, 64, 127, 128, 192, 256, 512 }) |m| {
        try t.expect(sharedGraphAllowedFor(m, 0));
    }
    // Cap 127: M <= 127 graphed, M >= 128 eager
    try t.expect(sharedGraphAllowedFor(1, 127));
    try t.expect(sharedGraphAllowedFor(64, 127));
    try t.expect(sharedGraphAllowedFor(127, 127));
    try t.expect(!sharedGraphAllowedFor(128, 127));
    try t.expect(!sharedGraphAllowedFor(192, 127));
    try t.expect(!sharedGraphAllowedFor(256, 127));

    // Save/restore env var cleanly
    const old_env = if (std.c.getenv(v165_shared_graph_max_m_env)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old_env) |v| {
            _ = env.setenv(v165_shared_graph_max_m_env, v.ptr, 1);
            a.free(v);
        } else _ = env.unsetenv(v165_shared_graph_max_m_env);
    }

    const Fake = struct {
        var capturing = false;
        var instantiates: usize = 0;
        var launches: usize = 0;
        var eager: usize = 0;
        var destroyed: usize = 0;

        fn reset() void {
            capturing = false;
            instantiates = 0;
            launches = 0;
            eager = 0;
            destroyed = 0;
        }
        fn install(d: *cuda.Driver) void {
            d.api.cuStreamBeginCapture_v2 = begin;
            d.api.cuStreamEndCapture = end;
            d.api.cuStreamIsCapturing = status;
            d.api.cuGraphInstantiateWithFlags = instantiate;
            d.api.cuGraphExecUpdate_v2 = update;
            d.api.cuGraphDestroy = graphDestroy;
            d.api.cuGraphUpload = upload;
            d.api.cuGraphLaunch = launch;
            d.api.cuGraphExecDestroy = execDestroy;
        }
        fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
            capturing = true;
            return 0;
        }
        fn end(_: abi.Stream, out_graph: *abi.Graph) callconv(.c) abi.Result {
            capturing = false;
            out_graph.* = @ptrFromInt(1);
            return 0;
        }
        fn status(_: abi.Stream, s: *abi.CaptureStatus) callconv(.c) abi.Result {
            s.* = if (capturing) .active else .none;
            return 0;
        }
        fn instantiate(e: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) abi.Result {
            instantiates += 1;
            e.* = @ptrFromInt(instantiates);
            return 0;
        }
        fn update(_: abi.GraphExec, _: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
            info.result = .success;
            return 0;
        }
        fn graphDestroy(_: abi.Graph) callconv(.c) abi.Result {
            return 0;
        }
        fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn launch(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
            launches += 1;
            return 0;
        }
        fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
            destroyed += 1;
            return 0;
        }
    };
    const Pass = struct {
        pub fn run(_: @This()) !void {
            if (!Fake.capturing) Fake.eager += 1;
        }
    };

    Fake.reset();
    var d: cuda.Driver = undefined;
    Fake.install(&d);
    const previous = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
    defer cuda.copy_source.setCurrent(previous);
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };

    var g: Graphs = .{};
    defer g.clear(a);

    // 2. With TF_THOR_V165_SHARED_GRAPH_MAX_M=127:
    //    - M = 128 and M = 192 bypass capture/replay across shared, shared_pre, and shared_post (0 allocations, 0 captures).
    try t.expectEqual(@as(c_int, 0), env.setenv(v165_shared_graph_max_m_env, "127", 1));
    const sk_128: SharedKey = .{ .lanes = 32, .rows = 128, .attn = true, .shape = 11, .moving = 1 };
    const sk_192: SharedKey = .{ .lanes = 64, .rows = 192, .attn = true, .shape = 12, .moving = 1 };
    for (0..4) |_| {
        try g.shared.run(a, stream, sk_128, Pass{});
        try g.shared_pre.run(a, stream, sk_192, Pass{});
        try g.shared_post.run(a, stream, sk_192, Pass{});
    }
    try t.expectEqual(@as(usize, 0), Fake.instantiates);
    try t.expectEqual(@as(usize, 0), Fake.launches);
    try t.expectEqual(@as(usize, 12), Fake.eager);
    try t.expectEqual(@as(usize, 0), g.shared.map.count());
    try t.expectEqual(@as(usize, 0), g.shared.seen.count());
    try t.expectEqual(@as(usize, 0), g.shared_pre.map.count());
    try t.expectEqual(@as(usize, 0), g.shared_post.map.count());
    try t.expect(!g.shared.off);

    //    - M = 127 (at boundary) and M = 64 still capture and replay cleanly in shared!
    const sk_127: SharedKey = .{ .lanes = 32, .rows = 127, .attn = true, .shape = 13, .moving = 1 };
    for (0..4) |_| try g.shared.run(a, stream, sk_127, Pass{});
    try t.expectEqual(@as(u64, 1), g.shared.captures);
    try t.expectEqual(@as(u64, 1), g.shared.replays);
    try t.expectEqual(@as(usize, 1), Fake.instantiates);
    try t.expectEqual(@as(usize, 2), Fake.launches); // capture launch + replay launch

    //    - Solo verify window Cache(Key) is NEVER affected even if SHARED_GRAPH_MAX_M=1!
    try t.expectEqual(@as(c_int, 0), env.setenv(v165_shared_graph_max_m_env, "1", 1));
    const wk_16: Key = .{ .rows = 16, .shape = 21, .moving = 1 };
    for (0..3) |_| try g.window.run(a, stream, wk_16, Pass{});
    try t.expectEqual(@as(u64, 1), g.window.captures);
    try t.expectEqual(@as(u64, 1), g.window.replays);

    // 3. Default OFF / "0" (exact V16.4): M = 192 captures and replays normally!
    try t.expectEqual(@as(c_int, 0), env.setenv(v165_shared_graph_max_m_env, "0", 1));
    for (0..4) |_| try g.shared.run(a, stream, sk_192, Pass{});
    try t.expectEqual(@as(u64, 2), g.shared.captures);
    try t.expectEqual(@as(u64, 2), g.shared.replays);

    // Leak-free teardown check: every instantiated executable is destroyed by Graphs.clear().
    const inst_before_clear = Fake.instantiates;
    g.clear(a);
    try t.expectEqual(inst_before_clear, Fake.destroyed);
}

test "V18 shared graph split + drain solo capture deferral: default OFF, ring tracking, and capture_after override" {
    const t = std.testing;
    const a = t.allocator;

    // Default OFF & parsing
    try t.expect(!v18SharedGraphSplitEnabledFor(null));
    try t.expect(!v18SharedGraphSplitEnabledFor("0"));
    try t.expect(v18SharedGraphSplitEnabledFor("1"));
    try t.expect(v18SharedGraphSplitEnabledFor("true"));

    try t.expectEqual(@as(u8, 0), v18DrainSoloCaptureFor(null));
    try t.expectEqual(@as(u8, 0), v18DrainSoloCaptureFor("0"));
    try t.expectEqual(@as(u8, 0), v18DrainSoloCaptureFor("1"));
    try t.expectEqual(@as(u8, 6), v18DrainSoloCaptureFor("6"));
    try t.expectEqual(@as(u8, 32), v18DrainSoloCaptureFor("99"));

    // Zero-alloc shared_gens ring tracking + clear
    var g: Graphs = .{};
    defer g.clear(a);
    try t.expect(!g.wasSharedGen(0));
    try t.expect(!g.wasSharedGen(42));
    g.noteSharedGen(42);
    g.noteSharedGen(42); // deduped
    try t.expect(g.wasSharedGen(42));
    try t.expect(!g.wasSharedGen(43));
    g.clear(a);
    try t.expect(!g.wasSharedGen(42));
}

test {
    _ = @import("cuda_window_graph_test.zig");
    _ = @import("cuda_prompt_windows.zig");
    _ = @import("cuda_batch_taps.zig");
    _ = @import("cuda_lanes_draft.zig");
    _ = @import("cuda_dspark16.zig");
    _ = @import("cuda_mtp_roll.zig");
    _ = @import("cuda_mtp_ops.zig");
    _ = @import("cuda_head2.zig");
}
