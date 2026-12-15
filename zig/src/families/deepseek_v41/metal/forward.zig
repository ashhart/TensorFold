//! The decode forward on Metal: embed into four streams, every layer (Engram lookups, DSpark taps), hc head, logits.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const layer = @import("layer.zig");
const segs = @import("segs.zig");

const Config = host.config.Config;
const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const g = pipelines.glue;
const cl = @import("calls.zig");
const round_prof = @import("round_prof.zig");
const round_clock_prof = @import("round_clock_prof.zig");
const eng = pipelines.engram;
const cv = ctx_.cv;
const R = pipelines.max_rows;

/// The weights a forward reads: the model's top tensors and the backbone layers starting at `first_layer`.
pub const Model = struct { top: *const weights.Top, layers: []const weights.Layer, first_layer: u32 = 0 };

/// Where Engram rows come from: the family's hashes over the token history, then a row source (null: index rows).
pub const Lookup = struct { a: std.mem.Allocator, host: *const host.engram_host.Host, source: ?host.engram_host.Source, stats: ?*const host.engram_rows.Stats = null };

/// The Engram call of a launch's rows: hash columns of 256 values in, a key per stream and one value out.
pub fn engramCall(c: *const Config, rows: u32) eng.Call {
    return .{ .rows = rows, .cols = c.hashCols(), .n = (c.hc_mult + 1) * c.hidden, .dim = c.hidden, .eps = c.eps };
}

/// A launch's buffers beside the layer scratch: ids, the ping-pong streams, the Engram stages and the head's.
pub const Bufs = struct {
    buf: mtl.Buffer = undefined,
    ids: Ref = undefined,
    streams: [2]Ref = undefined,
    pres: [2]Ref = undefined,
    /// each Engram layer's rows [rows][cols * 256] bf16, staged by `prepare`
    rows: [4]Ref = undefined,
    emb: Ref = undefined,
    ekv: Ref = undefined,
    gate: Ref = undefined,
    roots: Ref = undefined,
    mask: Ref = undefined,
    hf: Ref = undefined,
    hfn: Ref = undefined,
    /// [rows][vocab] fp32
    logits: Ref = undefined,

    pub fn init(device: mtl.Device, c: *const Config) !Bufs {
        var b: Bufs = .{};
        const size = b.layout(c);
        b.buf = try device.buffer(size, mtl.ResourceOptions.shared);
        @memset(b.buf.contents()[0..size], 0);
        _ = b.layout(c);
        // text only: every row's Engram gate is open (image rows shut it; the prompt path sets them)
        @memset(b.bytes(b.mask, R), 1);
        return b;
    }

    pub fn deinit(b: *Bufs) void {
        b.buf.deinit();
    }

    fn layout(b: *Bufs, c: *const Config) usize {
        var off: usize = 0;
        const L = struct {
            fn take(bb: *Bufs, o: *usize, len: usize) Ref {
                const at = std.mem.alignForward(usize, o.*, 256);
                o.* = at + @max(len, 4);
                return .{ .buf = bb.buf, .off = at };
            }
        };
        const H: usize = c.hidden;
        const call = engramCall(c, R);
        const K: usize = @as(usize, call.cols) * eng.head;
        b.ids = L.take(b, &off, R * 4);
        for (&b.streams) |*s| s.* = L.take(b, &off, R * 4 * H * 2);
        for (&b.pres) |*s| s.* = L.take(b, &off, R * 4 * 4);
        for (b.rows[0..c.engram_layers.len]) |*s| s.* = L.take(b, &off, R * K * 2);
        b.emb = L.take(b, &off, R * K * 2);
        b.ekv = L.take(b, &off, R * @as(usize, call.n) * 2);
        b.gate = L.take(b, &off, R * 4 * 4);
        b.roots = L.take(b, &off, eng.fp8Scratch(call));
        b.mask = L.take(b, &off, R);
        b.hf = L.take(b, &off, R * H * 2);
        b.hfn = L.take(b, &off, R * H * 2);
        b.logits = L.take(b, &off, R * @as(usize, c.vocab) * 4);
        return off;
    }

    pub fn bytes(b: *const Bufs, r: Ref, n: usize) []u8 {
        return (b.buf.contents() + r.off)[0..n];
    }

    /// The launch's logits, row r at [r * vocab].
    pub fn logitsOf(b: *const Bufs, c: *const Config, rows: usize) []const f32 {
        return @alignCast(std.mem.bytesAsSlice(f32, b.bytes(b.logits, rows * c.vocab * 4)));
    }
};

/// Before the encode: the ids, each Engram layer's rows; `lookback`: the ids before, oldest first (short: start).
pub fn prepare(b: *const Bufs, c: *const Config, ids: []const u32, lookback: []const u32, lk: ?Lookup) !void {
    return prepareSegs(b, c, &.{.{ .ids = ids, .lookback = lookback }}, lk);
}

/// One slot's ids of a launch and the ids before them (oldest first; short: the slot's start).
pub const Piece = struct { ids: []const u32, lookback: []const u32 };

/// `prepare` for several slots' rows, pieces one after another in row order.
pub fn prepareSegs(b: *const Bufs, c: *const Config, pieces: []const Piece, lk: ?Lookup) !void {
    const l = try prepareIds(b, c, pieces, lk) orelse return;
    for (0..c.engram_layers.len) |li| try fillRows(b, c, pieces, l, li);
}

/// The launch's ids, checked, pieces one after another in row order; the Engram lookup its rows need (null: none).
pub fn prepareIds(b: *const Bufs, c: *const Config, pieces: []const Piece, lk: ?Lookup) !?Lookup {
    var n: usize = 0;
    for (pieces) |pc| {
        if (pc.ids.len == 0) return error.BadRows;
        for (pc.ids) |id| if (id >= c.vocab) return error.BadToken;
        n += pc.ids.len;
    }
    if (n > R) return error.BadRows;
    const all: []u32 = @alignCast(std.mem.bytesAsSlice(u32, b.bytes(b.ids, 4 * n)));
    var at: usize = 0;
    for (pieces) |pc| {
        @memcpy(all[at..][0..pc.ids.len], pc.ids);
        at += pc.ids.len;
    }
    if (c.engram_layers.len == 0) return null;
    return lk orelse error.EngramLookupMissing;
}

/// Engram layer index `li`'s rows of the pieces into rows[li] (a source's reads in flight are waited for).
pub fn fillRows(b: *const Bufs, c: *const Config, pieces: []const Piece, l: Lookup, li: usize) !void {
    const K = c.hashCols() * c.engram_head_dim;
    var n: usize = 0;
    for (pieces) |pc| n += pc.ids.len;
    const out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, b.bytes(b.rows[li], 2 * n * K)));
    var r0: usize = 0;
    for (pieces) |pc| {
        try l.host.windowRows(l.a, l.source, pc.ids, pc.lookback, c.engram_layers.items()[li], 0, 1, c.engram_head_dim, out[r0 * K ..][0 .. pc.ids.len * K]);
        r0 += pc.ids.len;
    }
}

/// Starts reading every Engram layer's rows of the pieces from the source (no source: nothing to start).
pub fn prefetchRows(pieces: []const Piece, l: Lookup) void {
    for (pieces) |pc| l.host.prefetch(l.a, l.source, pc.ids, pc.lookback, 0, 1);
}

/// The tokens' embedding rows into all four streams of streams[0], and the one-hot pre mix.
pub fn encodeEmbed(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs) !void {
    try g.embed(&x.p.glue, e, m.top.embed, b.ids, b.streams[0], b.pres[0], x.rows, x.c.hidden, x.c.vocab);
}

/// Layer i: Engram into streams[i % 2], its DSpark tap, then the layer from streams[i % 2] into the other pair.
pub fn encodeLayer(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs, i: usize) !void {
    const c = x.c;
    const w = &m.layers[i];
    if (w.layer != m.first_layer + i) return error.LayerOrder;
    const a = i % 2;
    if (std.mem.indexOfScalar(u32, c.engram_layers.items(), w.layer)) |li| {
        try engram(x, e, b, w, li, b.streams[a]);
    }
    if (std.mem.indexOfScalar(u32, c.dspark_targets.items(), w.layer)) |t| {
        const T: u32 = @intCast(c.dspark_targets.len);
        var buf: [R]Ctx = undefined;
        for (x.parts(&buf)) |*px| {
            const taps = px.slot.taps orelse return error.TapsMissing;
            const streams = ctx_.plus(b.streams[a], @as(usize, px.r0) * 4 * c.hidden * 2);
            g.hcmean(&x.p.glue, e, streams, .{ .buf = taps, .off = t * c.hidden * 2 }, px.rows, c.hidden, T * c.hidden);
        }
    }
    try layer.encode(x, e, w, .{ .x = b.streams[a], .pre = b.pres[a], .x_out = b.streams[1 - a], .pre_out = b.pres[1 - a] });
}

/// Engram's step on bf16 rows (the values engram's embed makes): act_quant first, then the projection; adds in place.
fn engram(x: *const Ctx, e: mtl.ComputeEncoder, b: *const Bufs, l: *const weights.Layer, li: usize, streams: Ref) !void {
    const w = l.engram orelse return error.EngramWeightsMissing;
    const p = &x.p.engram;
    const call = engramCall(x.c, x.rows);
    // an EXL3 pack's wkv is a trellis group, the release's an FP8 projection
    const x3: ?weights.X3Matrix = if (l.x3) |*m| m.m.engram_wkv orelse return error.EngramWeightsMissing else null;
    if (x3 != null and (w.wkv.n != 0 or w.wkv.k != 0)) return error.BadEngramShape;
    const kn = if (x3) |v| [2]usize{ v.k, v.n } else [2]usize{ w.wkv.k, w.wkv.n };
    if (kn[0] != call.cols * eng.head or kn[1] != call.n) return error.BadEngramShape;
    try eng.encodeAq(p, e, cv(eng.Ref, b.rows[li]), cv(eng.Ref, b.emb), call);
    e.barrier();
    if (x3) |v| try x.x3Proj(e, v, b.emb, b.ekv, false) else {
        if (x.rows <= 8) if (w.wkv_q5) |wq| {
            try x.proj(e, b.emb, wq, b.ekv, false);
        } else {
            const t = pipelines.fp8_tile;
            const tc: t.Call = .{ .k = w.wkv.k, .n = w.wkv.n, .rows = x.rows, .out = .bf16 };
            if (t.takes(tc, 1)) {
                try t.encode(&x.p.tile, e, cv(t.Ref, b.emb), cv(t.Ref, w.wkv.w), cv(t.Ref, w.wkv.s), cv(t.Ref, b.ekv), tc, .{});
            } else try eng.encodeWkv(p, e, cv(eng.Ref, b.emb), cv(eng.Ref, w.wkv.w), cv(eng.Ref, w.wkv.s), cv(eng.Ref, b.roots), cv(eng.Ref, b.ekv), call);
        } else {
            const t = pipelines.fp8_tile;
            const tc: t.Call = .{ .k = w.wkv.k, .n = w.wkv.n, .rows = x.rows, .out = .bf16 };
            if (t.takes(tc, 1)) {
                try t.encode(&x.p.tile, e, cv(t.Ref, b.emb), cv(t.Ref, w.wkv.w), cv(t.Ref, w.wkv.s), cv(t.Ref, b.ekv), tc, .{});
            } else try eng.encodeWkv(p, e, cv(eng.Ref, b.emb), cv(eng.Ref, w.wkv.w), cv(eng.Ref, w.wkv.s), cv(eng.Ref, b.roots), cv(eng.Ref, b.ekv), call);
        }
    }
    e.barrier();
    try eng.encodeGate(p, e, cv(eng.Ref, streams), cv(eng.Ref, b.ekv), cv(eng.Ref, w.q), cv(eng.Ref, w.k), cv(eng.Ref, b.mask), cv(eng.Ref, b.gate), call);
    e.barrier();
    try eng.encodeAdd(p, e, cv(eng.Ref, streams), cv(eng.Ref, b.ekv), cv(eng.Ref, b.gate), cv(eng.Ref, streams), call);
    e.barrier();
}

/// The streams after the last layer collapsed by its pre mix, the final norm, the head: logits [rows][vocab] fp32.
pub fn encodeHead(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs) !void {
    const c = x.c;
    const gp = &x.p.glue;
    const last = m.layers.len % 2;
    if (c.hidden > 2048 and c.hidden <= pipelines.fold.max_dim and c.hidden % 32 == 0) {
        const o = pipelines.fold;
        try o.prenorm(&x.p.fold, e, cv(o.Ref, b.streams[last]), cv(o.Ref, b.pres[last]), cv(o.Ref, m.top.norm), cv(o.Ref, b.hf), cv(o.Ref, b.hfn), cv(o.Ref, x.s.hq), x.rows, c.hidden, c.eps);
        e.barrier();
    } else {
        cl.hcpre(x.p, e, b.streams[last], b.pres[last], b.hf, x.rows, c.hidden);
        e.barrier();
        g.rmsnorm(gp, e, b.hf, m.top.norm, b.hfn, x.rows, c.hidden, c.eps);
        e.barrier();
    }
    if (m.top.head_x3) |h| return x.x3Proj(e, h, b.hfn, b.logits, true);
    if (m.top.head_fp8) |h| return x.proj(e, b.hfn, h, b.logits, true);
    try g.mv(gp, e, b.hfn, m.top.head, b.logits, x.rows, c.hidden, c.vocab, true);
}

/// The whole decode forward in one encoder (serial or concurrent), after `prepare` and the scratch's row records.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs) !void {
    if (m.first_layer + m.layers.len != x.c.layers) return error.LayerOrder;
    if (x.rows == 0 or x.rows > R or x.rows != x.total()) return error.BadRows;
    segs.declare(x, e);
    if (m.first_layer == 0) {
        try encodeEmbed(x, e, m, b);
        e.barrier();
    }
    for (0..m.layers.len) |i| try encodeLayer(x, e, m, b, i);
    try encodeHead(x, e, m, b);
}

/// Command buffers a round of `run` is cut into: the GPU runs one while the host encodes the next.
pub const buffers = 5;
/// Layers in a round's first command buffer, so the GPU starts after encoding only these.
pub const first_layers = 1;

/// The end of the command buffer starting at layer `lo` of `n`: `first_layers`, then the rest in even parts.
pub fn chunkEnd(lo: usize, n: usize) usize {
    if (lo == 0) return @min(first_layers, n);
    const per = (n - first_layers + buffers - 2) / (buffers - 1);
    return @min(lo + @max(per, 1), n);
}

/// The decode forward in about `buffers` command buffers, each committed once encoded; waits for the last.
pub fn run(x: *const Ctx, q: mtl.Queue, m: Model, b: *const Bufs) !void {
    return runWith(x, q, m, b, .{ .ctx = undefined });
}

/// A forward's side work: Engram rows written just before the buffer that reads them, work queued after the last.
pub const Hooks = struct {
    ctx: *anyopaque,
    after_cb0: ?*const fn (ctx: *anyopaque) void = null,
    rows: ?*const fn (ctx: *anyopaque, li: usize) anyerror!void = null,
    then: ?*const fn (ctx: *anyopaque) void = null,
};

/// `run` with `h`'s Engram rows and queued work.
pub fn runWith(x: *const Ctx, q: mtl.Queue, m: Model, b: *const Bufs, h: Hooks) !void {
    return runTimed(x, q, m, b, h, null);
}

pub fn runTimed(x: *const Ctx, q: mtl.Queue, m: Model, b: *const Bufs, h: Hooks, rec: ?*round_prof.Round) !void {
    return runTail(x, q, m, b, h, rec, true);
}

/// Tail-capable forward runner: runs `m.first_layer .. c.layers` and optionally skips the output head (CED replay).
pub fn runTail(x: *const Ctx, q: mtl.Queue, m: Model, b: *const Bufs, h: Hooks, rec: ?*round_prof.Round, run_head: bool) !void {
    if (m.first_layer + m.layers.len != x.c.layers) return error.LayerOrder;
    if (x.rows == 0 or x.rows > R or x.rows != x.total()) return error.BadRows;
    var cbs: [max_buffers]mtl.CommandBuffer = undefined;
    var n: usize = 0;
    defer for (cbs[0..n]) |cb| cb.release();
    const t0 = round_clock_prof.begin();
    var name: [24]u8 = undefined;
    q.roundBegin(std.fmt.bufPrint(&name, "decode {d} rows", .{x.rows}) catch "decode");
    var committed: [max_buffers]u64 = undefined;
    var lo: usize = 0;
    while (true) {
        const hi = chunkEnd(lo, m.layers.len);
        if (n == max_buffers) return error.TooManyBuffers;
        const cb = q.commandBuffer();
        const e = cb.compute(.concurrent);
        segs.declare(x, e);
        const ok = encodeRange(x, e, m, b, lo, hi, run_head);
        e.end();
        ok catch |err| {
            if (n > 0) cbs[n - 1].wait();
            return err;
        };
        // Engram rows are awaited just before commit, so encoding overlaps their reads.
        if (h.rows) |f| for (x.c.engram_layers.items(), 0..) |id, li| if (id >= m.first_layer + lo and id < m.first_layer + hi) f(h.ctx, li) catch |err| {
            if (n > 0) cbs[n - 1].wait();
            return err;
        };
        if (rec) |r| committed[n] = r.now();
        cb.commit();
        cbs[n] = cb.retain();
        n += 1;
        if (n == 1) if (h.after_cb0) |f| f(h.ctx);
        if (hi == m.layers.len) break;
        lo = hi;
    }
    if (rec) |r| r.lap(.encode);
    if (h.then) |f| f(h.ctx);
    cbs[n - 1].wait();
    q.roundEnd();
    if (t0) |t| round_clock_prof.end(t, x.rows, cbs[0], cbs[n - 1]);
    if (rec) |r| {
        r.lap(.wait);
        bookBuffers(r, cbs[0..n], committed[0..n]);
        r.skip();
    }
    for (cbs[0..n]) |cb| if (cb.failure()) |msg| {
        std.debug.print("dsv41 metal window failed: {s}\n", .{msg});
        return error.CommandBufferFailed;
    };
}

const max_buffers = round_prof.max_cbs;

/// Each buffer's span on the GPU's clock, the idle time between them, and its wall time from commit to now.
fn bookBuffers(r: *round_prof.Round, cbs: []const mtl.CommandBuffer, committed: []const u64) void {
    const done = r.now();
    var prev_end: f64 = 0;
    for (cbs, committed, 0..) |cb, at, i| {
        const t0 = cb.gpuStart();
        const t1 = cb.gpuEnd();
        r.buffer(done -| at, secondsNs(t1 - t0));
        r.book(.gpu, secondsNs(t1 - t0));
        if (i > 0) r.book(.gap, secondsNs(t0 - prev_end));
        prev_end = t1;
    }
    r.book(.commit_done, done -| committed[0]);
}

const secondsNs = round_prof.secondsNs;

/// Layers lo .. hi of the forward, the embedding before layer 0 (full model only) and the head after the last.
fn encodeRange(x: *const Ctx, e: mtl.ComputeEncoder, m: Model, b: *const Bufs, lo: usize, hi: usize, run_head: bool) !void {
    if (lo == 0 and m.first_layer == 0) {
        try encodeEmbed(x, e, m, b);
        e.barrier();
    }
    for (lo..hi) |i| try encodeLayer(x, e, m, b, i);
    if (run_head and hi == m.layers.len) try encodeHead(x, e, m, b);
}

test "a round's command buffers: one layer, then four even parts of the rest" {
    var lo: usize = 0;
    var ends: [8]usize = undefined;
    var n: usize = 0;
    while (lo < 43) : (n += 1) {
        lo = chunkEnd(lo, 43);
        ends[n] = lo;
    }
    try std.testing.expectEqualSlices(usize, &.{ 1, 12, 23, 34, 43 }, ends[0..n]);
    try std.testing.expectEqual(@as(usize, 1), chunkEnd(0, 1));
}

test "an Engram call of the release: 24 hash columns, a key per stream and the value" {
    const c: Config = .{};
    const call = engramCall(&c, 3);
    try std.testing.expectEqual(@as(u32, 24), call.cols);
    try std.testing.expectEqual(@as(u32, 25600), call.n);
}
