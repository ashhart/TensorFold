//! Muse Glimmer's verbatim BF16 paged KV on HIP: global pages leased from one shared pool, sliding rings, prompt ring.
const std = @import("std");
const hip = @import("hip");
const c = @import("muse_glimmer_config");
const kv_pool = @import("core").kv_pool;

const attn = hip.mg_attention;
const DeviceBuffer = hip.DeviceBuffer;

/// Bytes of one K or V page of one layer, both KV heads.
pub const half_page: usize = attn.kv_heads * attn.page_elems * 2;
/// Bytes of one page of one layer: its K and V (64 KiB verbatim BF16).
pub const page_bytes: usize = 2 * half_page;
/// Bytes of one KV head's K or V page: a layer's pool is four such planes (K head 0, K head 1, V head 0, V head 1).
pub const plane_page: usize = attn.page_elems * 2;
pub const planes = 2 * attn.kv_heads;

/// The sliding layers' tables are rings of `wrap` pages; the global layers' are plain, one page a 64 positions.
pub const Kind = enum { ring, full };

pub fn kindOf(layer: usize) Kind {
    return if (c.isFull(layer)) .full else .ring;
}

/// The attention window a kind's rows see (0: every earlier position).
pub fn windowOf(kind: Kind) u32 {
    return if (kind == .ring) c.sliding_window else 0;
}

/// Global pages `rows` positions take.
pub fn pagesFor(rows: usize) usize {
    return (rows + attn.page - 1) / attn.page;
}

/// Device bytes of one verbatim BF16 global page over every global layer.
pub fn fullPageBytes() usize {
    return c.fullLayers() * page_bytes;
}

/// The pages: a ring of `wrap` a stream, the prompt's `wide` ring, a `full` entry table row a stream, `pages` shared.
pub const Plan = struct {
    wrap: u32,
    wide: u32,
    full: u32,
    streams: usize,
    pages: u32,

    /// A stream's ring holds a decode or verify forward (`rows`) past the window; the wide ring a prompt `chunk`.
    pub fn of(window: usize, chunk: usize, rows: usize, streams: usize, pages: usize) Plan {
        return .{
            .wrap = attn.ringPages(c.sliding_window, @intCast(rows)),
            .wide = attn.ringPages(c.sliding_window, @intCast(chunk)),
            .full = @intCast(pagesFor(window)),
            .streams = streams,
            .pages = @intCast(pages),
        };
    }

    /// A stream's table row length in `kind`.
    pub fn ld(p: Plan, kind: Kind) u32 {
        return if (kind == .ring) p.wrap else p.full;
    }

    /// Pages a layer's pool of `kind` holds: every stream's ring and the wide ring, or the shared global pages.
    pub fn count(p: Plan, kind: Kind) u32 {
        return if (kind == .ring) @intCast(p.wrap * p.streams + p.wide) else p.pages;
    }

    /// Device bytes one stream's own ring takes over the sliding layers.
    pub fn streamBytes(p: Plan) usize {
        return c.slidingLayers() * p.wrap * page_bytes;
    }

    /// Device bytes past the streams' rings and the shared pages: the wide ring and the tables.
    pub fn fixedBytes(p: Plan) usize {
        return c.slidingLayers() * p.wide * page_bytes + p.tableWords() * 4;
    }

    /// Device bytes of the shared global pages.
    pub fn poolBytes(p: Plan) usize {
        return @as(usize, p.pages) * fullPageBytes();
    }

    /// Table words: the ring rows [streams][wrap], the wide row [wide], then the full rows [streams][full].
    pub fn tableWords(p: Plan) usize {
        return (p.wrap + p.full) * p.streams + p.wide;
    }

    /// Word offset of `slot`'s row of `kind` in the tables.
    pub fn rowAt(p: Plan, kind: Kind, slot: usize) usize {
        return if (kind == .ring) slot * p.wrap else p.streams * p.wrap + p.wide + slot * p.full;
    }

    /// Word offset of the wide ring's row.
    pub fn wideAt(p: Plan) usize {
        return p.streams * p.wrap;
    }
};

/// Each stream owns its own ring pages, the wide ring the pages after them; global rows wait for a lease (page 0).
pub fn fillTables(p: Plan, out: []u32) void {
    for (0..p.streams) |s| {
        for (out[p.rowAt(.ring, s)..][0..p.wrap], 0..) |*w, t| w.* = @intCast(s * p.wrap + t);
        @memset(out[p.rowAt(.full, s)..][0..p.full], 0);
    }
    for (out[p.wideAt()..][0..p.wide], 0..) |*w, t| w.* = @intCast(p.streams * p.wrap + t);
}

/// The most chunks any row splits into on a layer of `kind`, for positions below `window`: the workspace stride.
pub fn mostChunks(window: usize, kind: Kind) u32 {
    const last: u32 = @intCast(window - 1);
    if (kind == .full) return @max(attn.rowChunks(@min(last, 65535), 0), attn.rowChunks(last, 0));
    var most: u32 = 0;
    for (0..256) |i| most = @max(most, attn.rowChunks(@as(u32, c.sliding_window) + @as(u32, @intCast(i)), c.sliding_window));
    return most;
}

/// The pages of positions [lo, hi) the sliding attention of a row at `hi` reads: the 2047 before it.
pub fn ringSpan(hi: usize) struct { first: usize, n: usize } {
    if (hi == 0) return .{ .first = 0, .n = 0 };
    const first = (hi - @min(hi, c.sliding_window - 1)) / attn.page;
    return .{ .first = first, .n = (hi - 1) / attn.page - first + 1 };
}

/// A run of consecutive page ids in two ring rows: `n` pages from `from` in one and `to` in the other.
pub const Pair = struct { from: u32, to: u32, n: u32 };

/// The pages of `ringSpan(hi)` from ring row `src` into ring row `dst`, merged into runs; the most is `out.len`.
pub fn pairs(src: []const u32, dst: []const u32, hi: usize, out: []Pair) ![]Pair {
    const s = ringSpan(hi);
    if (s.n > src.len or s.n > dst.len) return error.RingTooShort;
    var n: usize = 0;
    for (0..s.n) |i| {
        const q = s.first + i;
        const a = src[q % src.len];
        const b = dst[q % dst.len];
        if (n > 0 and out[n - 1].from + out[n - 1].n == a and out[n - 1].to + out[n - 1].n == b) {
            out[n - 1].n += 1;
            continue;
        }
        if (n == out.len) return error.TooManyRuns;
        out[n] = .{ .from = a, .to = b, .n = 1 };
        n += 1;
    }
    return out[0..n];
}

pub const Kv = struct {
    plan: Plan,
    /// One buffer a layer: its K pool [2][count][page] then its V pool, pages in WMMA fragment order.
    pools: [c.layers]DeviceBuffer,
    /// The tables on the device, laid out as `Plan.rowAt`.
    tables: DeviceBuffer,
    /// The same tables on the host.
    owned: []u32,
    /// Who holds which global page; a stream's lease is its global table row, in position order.
    book: kv_pool.Pool,
    leases: []kv_pool.Lease,
    /// Stream whose rows the wide ring holds up to `wide_at` (null: none); `wide_dirty` when narrow ring is stale.
    wide_slot: ?usize = null,
    wide_at: usize = 0,
    wide_dirty: bool = false,

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, p: Plan) !Kv {
        var kv: Kv = .{ .plan = p, .pools = undefined, .tables = undefined, .owned = try a.alloc(u32, p.tableWords()), .book = undefined, .leases = undefined };
        errdefer a.free(kv.owned);
        fillTables(p, kv.owned);
        kv.book = try kv_pool.Pool.init(a, p.pages, fullPageBytes());
        errdefer kv.book.deinit();
        kv.leases = try a.alloc(kv_pool.Lease, p.streams);
        errdefer a.free(kv.leases);
        @memset(kv.leases, .{});
        kv.tables = try DeviceBuffer.alloc(r, kv.owned.len * 4);
        errdefer kv.tables.free();
        try kv.tables.upload(0, std.mem.sliceAsBytes(kv.owned));
        var made: usize = 0;
        errdefer for (kv.pools[0..made]) |*b| b.free();
        for (&kv.pools, 0..) |*b, li| {
            b.* = try DeviceBuffer.alloc(r, @as(usize, p.count(kindOf(li))) * page_bytes);
            made += 1;
        }
        return kv;
    }

    pub fn deinit(kv: *Kv, a: std.mem.Allocator) void {
        for (kv.leases) |*l| kv.book.finish(l);
        a.free(kv.leases);
        kv.book.deinit();
        for (&kv.pools) |*b| b.free();
        kv.tables.free();
        a.free(kv.owned);
    }

    /// Layer `layer`'s pool as the kernels take it; `wide`: a sliding layer's wide ring.
    pub fn pool(kv: *const Kv, layer: usize, wide: bool) attn.Pool {
        const kind = kindOf(layer);
        const n = kv.plan.count(kind);
        const k = kv.pools[layer].base();
        const wrap = if (kind == .full) 0 else if (wide) kv.plan.wide else kv.plan.wrap;
        return .{ .k = k, .v = k + @as(u64, n) * half_page, .count = n, .wrap = wrap };
    }

    /// Device address of the first table row of `kind` (rows are `plan.ld(kind)` words apart).
    pub fn table(kv: *const Kv, kind: Kind) u64 {
        return kv.tables.base() + kv.plan.rowAt(kind, 0) * 4;
    }

    /// Device address of the row a prompt chunk of `slot` reads in `kind`: the wide ring, or its global row.
    pub fn promptRow(kv: *const Kv, kind: Kind, slot: usize) u64 {
        return kv.tables.base() + 4 * if (kind == .ring) kv.plan.wideAt() else kv.plan.rowAt(.full, slot);
    }

    /// Device address of `slot`'s own table row in `kind` (its own ring, or its global row).
    pub fn slotRow(kv: *const Kv, kind: Kind, slot: usize) u64 {
        return kv.tables.base() + 4 * kv.plan.rowAt(kind, slot);
    }

    /// The pages `slot` holds in every layer of `kind`, in position order (a ring row wraps).
    pub fn pages(kv: *const Kv, kind: Kind, slot: usize) []const u32 {
        if (kind == .full) return kv.leases[slot].ids.items;
        return kv.owned[kv.plan.rowAt(kind, slot)..][0..kv.plan.ld(kind)];
    }

    /// Positions `slot`'s global pages hold.
    pub fn covered(kv: *const Kv, slot: usize) usize {
        return kv.leases[slot].ids.items.len * attn.page;
    }

    /// Whether `rows` positions' global pages could be leased now.
    pub fn fits(kv: *const Kv, rows: usize) bool {
        return kv.book.fits(pagesFor(rows));
    }

    /// The pool's global pages.
    pub fn total(kv: *const Kv) usize {
        return kv.book.total();
    }

    const Row = struct {
        kv: *Kv,
        slot: usize,
        fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const w: *const Row = @ptrCast(@alignCast(ctx));
            const at = w.kv.plan.rowAt(.full, w.slot) + from;
            @memcpy(w.kv.owned[at..][0 .. ids.len - from], ids[from..]);
            try w.kv.tables.upload(at * 4, std.mem.sliceAsBytes(w.kv.owned[at..][0 .. ids.len - from]));
        }
    };

    /// `slot` leases the global pages of `rows` positions, consecutive when the pool has them; LaneMemory if not.
    pub fn open(kv: *Kv, slot: usize, rows: usize) !void {
        const l = &kv.leases[slot];
        if (l.ids.items.len != 0 or l.promised != 0) return error.SlotLeased;
        const n = pagesFor(rows);
        if (n > kv.plan.full) return error.PastWindow;
        if (kv.wide_slot == slot) {
            kv.wide_slot = null;
            kv.wide_dirty = false;
        }
        try kv.book.promise(l, n);
        errdefer kv.book.finish(l);
        var row: Row = .{ .kv = kv, .slot = slot };
        try kv.book.coverRun(l, n, 1, .{ .ctx = &row, .write = Row.write });
    }

    /// The pool remade at `count` global pages (before any lease): allocates the larger set before releasing the old.
    pub fn grow(kv: *Kv, a: std.mem.Allocator, r: *const hip.Runtime, count: u32) !void {
        for (kv.leases) |l| if (l.ids.items.len != 0 or l.promised != 0) return error.SlotLeased;
        if (count <= kv.plan.pages) return;
        var p = kv.plan;
        p.pages = count;
        var book = try kv_pool.Pool.init(a, count, fullPageBytes());
        errdefer book.deinit();
        var next: [c.fullLayers()]DeviceBuffer = undefined;
        var made: usize = 0;
        errdefer for (next[0..made]) |*b| b.free();
        const bytes = @as(usize, p.count(.full)) * page_bytes;
        for (&next) |*b| {
            b.* = try DeviceBuffer.alloc(r, bytes);
            made += 1;
        }
        var j: usize = 0;
        for (&kv.pools, 0..) |*b, li| if (kindOf(li) == .full) {
            b.free();
            b.* = next[j];
            j += 1;
        };
        kv.book.deinit();
        kv.book = book;
        kv.plan = p;
    }

    /// `slot`'s global pages go back to the pool.
    pub fn close(kv: *Kv, slot: usize) void {
        kv.book.finish(&kv.leases[slot]);
        if (kv.wide_slot == slot) {
            kv.wide_slot = null;
            kv.wide_dirty = false;
        }
    }

    /// Stage `slot`'s window before `p0` into the wide ring, flushing any dirty wide ring first.
    pub fn stage(kv: *Kv, stream: hip.Stream, slot: usize, p0: usize) !void {
        if (kv.wide_slot == slot and kv.wide_at == p0) return;
        try kv.flushWide(stream);
        kv.wide_slot = null;
        try kv.copyRing(stream, kv.pages(.ring, slot), kv.owned[kv.plan.wideAt()..][0..kv.plan.wide], p0);
    }

    /// Record that the wide ring now holds `slot`'s sliding window up to `end` without copying back yet.
    pub fn markWide(kv: *Kv, slot: usize, end: usize) void {
        kv.wide_slot = slot;
        kv.wide_at = end;
        kv.wide_dirty = true;
    }

    /// Flush any dirty wide-ring window back to its owner's narrow ring before decode/verify, snap.save, or re-stage.
    pub fn flushWide(kv: *Kv, stream: hip.Stream) !void {
        if (!kv.wide_dirty) return;
        const slot = kv.wide_slot orelse {
            kv.wide_dirty = false;
            return;
        };
        try kv.copyRing(stream, kv.owned[kv.plan.wideAt()..][0..kv.plan.wide], kv.pages(.ring, slot), kv.wide_at);
        kv.wide_dirty = false;
    }

    /// The window before `end` from the wide ring back into `slot`'s ring, which decode and the cache read.
    pub fn unstage(kv: *Kv, stream: hip.Stream, slot: usize, end: usize) !void {
        kv.markWide(slot, end);
        try kv.flushWide(stream);
    }

    fn copyRing(kv: *Kv, stream: hip.Stream, src: []const u32, dst: []const u32, hi: usize) !void {
        var buf: [8]Pair = undefined;
        const runs = try pairs(src, dst, hi, &buf);
        if (runs.len == 0) return;
        const n: u64 = kv.plan.count(.ring);
        for (kv.pools, 0..) |b, li| {
            if (kindOf(li) != .ring) continue;
            for (0..planes) |p| {
                const plane = @as(u64, p) * n * plane_page;
                for (runs) |r| try b.copyFromAsync(plane + @as(u64, r.to) * plane_page, b.base() + plane + @as(u64, r.from) * plane_page, @as(usize, r.n) * plane_page, stream);
            }
        }
    }
};

test "muse_glimmer hip kv: rings hold a forward past the window and the global rows cover the context" {
    const p = Plan.of(32768, 2048, 32, 3, 100);
    try std.testing.expectEqual(@as(u32, 34), p.wrap);
    try std.testing.expectEqual(@as(u32, 65), p.wide);
    try std.testing.expectEqual(@as(u32, 512), p.full);
    try std.testing.expectEqual(@as(u32, 3 * 34 + 65), p.count(.ring));
    try std.testing.expectEqual(@as(u32, 100), p.count(.full));
    try std.testing.expectEqual(39 * 34 * page_bytes, p.streamBytes());
    try std.testing.expectEqual(@as(usize, 64 << 10), page_bytes);
    try std.testing.expectEqual(@as(usize, 13 * (64 << 10)), fullPageBytes());
    try std.testing.expectEqual(@as(u32, 513), Plan.of(32769, 2048, 32, 1, 1).full);
    try std.testing.expectEqual(@as(u32, 16384), Plan.of(1 << 20, 4096, 32, 16, 1).full);
}

test "muse_glimmer hip kv: each stream owns its ring, the wide ring follows them, global rows wait for leases" {
    const p = Plan.of(4096, 256, 32, 3, 64);
    var words: [3 * (34 + 64) + 37]u32 = undefined;
    try std.testing.expectEqual(words.len, p.tableWords());
    fillTables(p, &words);
    var seen: [256]bool = @splat(false);
    for (0..3) |s| for (words[p.rowAt(.ring, s)..][0..p.wrap]) |w| {
        try std.testing.expect(w < p.count(.ring) and !seen[w]);
        seen[w] = true;
    };
    for (words[p.wideAt()..][0..p.wide]) |w| {
        try std.testing.expect(w < p.count(.ring) and !seen[w]);
        seen[w] = true;
    }
    try std.testing.expectEqual(@as(u32, 34), words[p.rowAt(.ring, 1)]);
    try std.testing.expectEqual(@as(u32, 102), words[p.wideAt()]);
    for (0..3) |s| for (words[p.rowAt(.full, s)..][0..p.full]) |w| try std.testing.expectEqual(@as(u32, 0), w);
}

test "muse_glimmer hip kv: the window before a cut moves between rings page by page" {
    const narrow = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43 };
    var wide: [65]u32 = undefined;
    for (&wide, 0..) |*w, i| w.* = @intCast(200 + i);
    var out: [8]Pair = undefined;
    try std.testing.expectEqual(@as(usize, 0), (try pairs(&narrow, &wide, 0, &out)).len);
    const one = try pairs(&narrow, &wide, 100, &out);
    try std.testing.expectEqualSlices(Pair, &.{.{ .from = 10, .to = 200, .n = 2 }}, one);
    const got = try pairs(&narrow, &wide, 5000, &out);
    var n: usize = 0;
    for (got) |r| n += r.n;
    try std.testing.expectEqual(@as(usize, ringSpan(5000).n), n);
    try std.testing.expectEqual(@as(usize, 33), n);
    try std.testing.expectEqual(Pair{ .from = 22, .to = 246, .n = 19 }, got[0]);
    for (0..ringSpan(5000).n) |i| {
        const q = ringSpan(5000).first + i;
        var at: usize = 0;
        for (got) |r| {
            if (i >= at and i < at + r.n) {
                try std.testing.expectEqual(narrow[q % narrow.len], r.from + @as(u32, @intCast(i - at)));
                try std.testing.expectEqual(wide[q % wide.len], r.to + @as(u32, @intCast(i - at)));
            }
            at += r.n;
        }
    }
    try std.testing.expectError(error.RingTooShort, pairs(narrow[0..20], &wide, 5000, &out));
}

test "muse_glimmer hip kv: the workspace stride covers every row's chunks" {
    try std.testing.expectEqual(@as(u32, 9), mostChunks(32768, .ring));
    try std.testing.expectEqual(@as(u32, 128), mostChunks(32768, .full));
    try std.testing.expectEqual(@as(u32, 256), mostChunks(65537, .full));
    try std.testing.expectEqual(@as(u32, 256), mostChunks(262144, .full));
    try std.testing.expectEqual(@as(u32, 1024), mostChunks(1 << 20, .full));
}

test "muse_glimmer hip kv: a lease covers its positions' pages and gives them back" {
    const a = std.testing.allocator;
    const p = Plan.of(8192, 256, 32, 2, 100);
    var kv: Kv = .{ .plan = p, .pools = undefined, .tables = undefined, .owned = try a.alloc(u32, p.tableWords()), .book = try kv_pool.Pool.init(a, p.pages, fullPageBytes()), .leases = try a.alloc(kv_pool.Lease, 2) };
    defer {
        for (kv.leases) |*l| kv.book.finish(l);
        a.free(kv.leases);
        kv.book.deinit();
        a.free(kv.owned);
    }
    @memset(kv.leases, .{});
    fillTables(p, kv.owned);
    try std.testing.expect(kv.fits(100 * 64) and !kv.fits(100 * 64 + 1));
    try kv.book.promise(&kv.leases[0], 70);
    try kv.book.coverRun(&kv.leases[0], 70, 1, null);
    try std.testing.expectEqual(@as(usize, 70 * 64), kv.covered(0));
    try std.testing.expect(kv.fits(30 * 64) and !kv.fits(31 * 64));
    try std.testing.expectError(error.LaneMemory, kv.book.promise(&kv.leases[1], 31));
    kv.close(0);
    try std.testing.expectEqual(@as(usize, 0), kv.covered(0));
    try std.testing.expect(kv.fits(100 * 64));
}

test "muse_glimmer hip kv: lazy wide ring defers unstage until flush or slot switch" {
    const Counter = struct {
        var copies: usize = 0;
        fn d2d(_: hip.abi.DevicePtr, _: hip.abi.DevicePtr, _: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
            copies += 1;
            return 0;
        }
    };
    Counter.copies = 0;
    const a = std.testing.allocator;
    var r: hip.Runtime = undefined;
    r.api.hipMemcpyDtoDAsync = Counter.d2d;
    const stream: hip.Stream = .{ .r = &r, .handle = null };
    const p = Plan.of(16384, 4096, 32, 2, 256);
    var kv: Kv = .{ .plan = p, .pools = undefined, .tables = undefined, .owned = try a.alloc(u32, p.tableWords()), .book = try kv_pool.Pool.init(a, p.pages, fullPageBytes()), .leases = try a.alloc(kv_pool.Lease, 2) };
    defer {
        for (kv.leases) |*l| kv.book.finish(l);
        a.free(kv.leases);
        kv.book.deinit();
        a.free(kv.owned);
    }
    @memset(kv.leases, .{});
    fillTables(p, kv.owned);
    for (&kv.pools, 0..) |*b, li| b.* = .{ .r = &r, .ptr = @ptrFromInt((li + 1) << 40), .len = 1 << 40 };

    kv.markWide(0, 4096);
    try std.testing.expect(kv.wide_dirty);
    try kv.stage(stream, 0, 4096);
    try std.testing.expectEqual(@as(usize, 0), Counter.copies);
    try std.testing.expect(kv.wide_dirty);

    try kv.stage(stream, 1, 0);
    try std.testing.expect(Counter.copies > 0);
    try std.testing.expect(!kv.wide_dirty);
    try std.testing.expectEqual(@as(?usize, null), kv.wide_slot);

    const after_switch = Counter.copies;
    kv.markWide(1, 5000);
    try kv.flushWide(stream);
    const after_flush = Counter.copies;
    try std.testing.expect(after_flush > after_switch);
    try std.testing.expect(!kv.wide_dirty);
    try kv.flushWide(stream);
    try std.testing.expectEqual(after_flush, Counter.copies);

    kv.markWide(1, 6000);
    kv.close(1);
    try std.testing.expectEqual(@as(?usize, null), kv.wide_slot);
    try std.testing.expect(!kv.wide_dirty);
    try std.testing.expectEqual(after_flush, Counter.copies);
}

test "muse_glimmer hip kv: growing the pool compiles for the device" {
    _ = &Kv.grow;
}
