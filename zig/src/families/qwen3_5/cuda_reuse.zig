//! Qwen3.5 CUDA prompt states for the shared cache, pinned on the host or on an integrated GPU's device memory.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const geometry = @import("cuda_geometry.zig");
const engine = @import("cuda_engine.zig");
const caches = @import("cuda_cache.zig");
const spares = @import("cuda_spares.zig");
const keep = @import("cuda_keep.zig");

const Engine = engine.Engine;
const Cache = engine.Cache;
const Geometry = geometry.Geometry;
const head_dim = geometry.head_dim;

/// A cache's attention rows: bf16, or e4m3 with an fp32 scale each (--kv-cache fp8, where the engine has it).
pub const Format = enum(u8) { bf16, fp8 };

/// The engine's cache format; an engine without fp8 caches keeps bf16 rows.
pub fn formatOf(e: *const Engine) Format {
    if (comptime @hasField(Engine, "kv8")) return if (e.kv8) .fp8 else .bf16;
    return .bf16;
}

/// An image a kept state's prompt holds: the row its placeholders start at, its identity (core/picture/identity.zig).
pub const Seen = struct { at: u32, id: u64 };

/// One kept state: its bytes, the position it stands at, its rotary shift, its cache format and images.
pub const Copy = struct {
    host: cuda.HostBuffer,
    dev: ?cuda.DeviceBuffer = null, // the bytes in device memory (Target.device): `host` is empty then
    len: u64,
    at: usize,
    delta: i32,
    format: Format,
    images: []Seen,
    reading: bool = false, // a restore's queued copies may still read `host`: a drop keeps it until they are done
    spares: ?*spares.Spares = null, // where `host` goes once drained (null: freed)
    home: ?*Cache = null, // cuda_keep.zig: the cache whose rows 0..at still are this state's (a restore there copies none)
    next: ?*Copy = null, // the next state lodged in `home`
    rows: ?*keep.Rows = null, // its rows on the host, in the buffer its conversation's states share (`host`: the state)

    /// The bytes the copy holds room for, where they are.
    pub fn room(c: *const Copy) usize {
        return if (c.dev) |b| b.len else c.host.bytes.len;
    }
};

/// The engine, the streams' caches a save copies, and their prompts' images (cuda_native.zig's Lanes owns the maps).
pub const Target = struct {
    e: *Engine,
    caches: *std.AutoHashMapUnmanaged(*lanes.Stream, *Cache),
    seen: *std.AutoHashMapUnmanaged(*lanes.Stream, []Seen),
    ctx: ?*const cuda.Context = null, // --learn-conversations: made current where the disk tier allocates copies
    device: bool = false, // an integrated GPU: saves go to device memory, unless the disk tier reads them (ctx)
    spares: spares.Spares = .{}, // freed host copies, for the next save or recall of their size

    /// Whether saves go to device memory: an integrated GPU whose states no disk tier reads on the host.
    pub fn onDevice(t: *const Target) bool {
        return t.device and t.ctx == null;
    }
};

/// One piece of a stream's state: its offset in the state or key/value buffer, its length.
pub const Piece = struct { kv: bool, off: usize, len: usize };

/// A state's pieces by index, any geometry: the state, then each (layer, key/value, head)'s first `at` rows.
pub const Layout = struct {
    g: Geometry,
    format: Format,
    cap: usize,
    at: usize,

    fn parts(l: Layout) usize {
        return if (l.format == .fp8) 2 else 1;
    }

    pub fn count(l: Layout) usize {
        return 1 + l.g.attentions() * 2 * l.g.kv_heads * l.parts();
    }

    /// Piece `i`: qwen35.cu's layout (a layer's keys then values, kv_heads blocks of cap rows), or qwen35_kv8.cu's.
    pub fn piece(l: Layout, i: usize) Piece {
        if (i == 0) return .{ .kv = false, .off = 0, .len = l.g.stateBytes() };
        const j = (i - 1) / l.parts();
        const kvh = l.g.kv_heads;
        const block = j % (2 * kvh); // key heads, then value heads
        const layer = j / (2 * kvh);
        return switch (l.format) {
            .bf16 => .{ .kv = true, .off = (layer * 2 * kvh + block) * l.cap * head_dim * 2, .len = l.at * head_dim * 2 },
            .fp8 => blk: {
                const base = layer * 2 * kvh * l.cap * (head_dim + 4);
                break :blk if ((i - 1) % 2 == 0)
                    .{ .kv = true, .off = base + block * l.cap * head_dim, .len = l.at * head_dim }
                else
                    .{ .kv = true, .off = base + 2 * kvh * l.cap * head_dim + block * l.cap * 4, .len = l.at * 4 };
            },
        };
    }

    /// The bytes a save at `at` takes.
    pub fn total(l: Layout) u64 {
        var n: u64 = 0;
        for (0..l.count()) |i| n += l.piece(i).len;
        return n;
    }

    /// The key/value buffer's bytes at `cap` (Geometry.kvBytes).
    pub fn kvBytes(l: Layout) usize {
        return l.g.attentions() * 2 * l.g.kv_heads * l.cap * @as(usize, if (l.format == .fp8) head_dim + 4 else head_dim * 2);
    }
};

/// A piece's device spans: one, or with a page table a run a page (the host copy keeps the contiguous order).
const Runs = struct {
    base: u64,
    pages: ?caches.Paged,
    page_bytes: usize,
    in_page: usize,
    span: usize = 0, // a full page's run of the piece
    len: usize,
    page: usize = 0,
    done: usize = 0,

    const Run = struct { dev: u64, at: usize, len: usize };

    fn of(cache: *const Cache, l: Layout, i: usize, p: Piece) Runs {
        if (!p.kv or cache.paged == null) return .{ .base = (if (p.kv) cache.kv.ptr else cache.state.ptr) + p.off, .pages = null, .page_bytes = 0, .in_page = 0, .len = p.len };
        const pg = cache.paged.?;
        // the piece's offset inside a page: its layout at cap = tokens (Layout.piece), a run of tokens rows a page
        const in_page: Layout = .{ .g = l.g, .format = l.format, .cap = pg.tokens, .at = pg.tokens };
        const q = in_page.piece(i);
        return .{ .base = pg.base, .pages = pg, .page_bytes = in_page.kvBytes(), .in_page = q.off, .span = q.len, .len = p.len };
    }

    fn next(r: *Runs) ?Run {
        if (r.done >= r.len) return null;
        const pg = r.pages orelse {
            r.done = r.len;
            return .{ .dev = r.base, .at = 0, .len = r.len };
        };
        const n = @min(r.span, r.len - r.done);
        const run: Run = .{ .dev = r.base + pg.ids[r.page] * r.page_bytes + r.in_page, .at = r.done, .len = n };
        r.page += 1;
        r.done += n;
        return run;
    }
};

/// Whether a cache's keys and values go a page a copy: bf16 pages, whose pieces lie back to back a page's rows apart.
fn wholePages(cache: *const Cache, l: Layout) bool {
    return cache.paged != null and l.format == .bf16 and l.at > 0;
}

/// Every bf16 piece's rows from `at`'s pages, one 2D copy a page (`tokens` rows apart there, `at` apart in `copy`).
fn pageCopies(e: *Engine, cache: *const Cache, l: Layout, copy: *const Copy, off: usize, way: enum { save, restore }) !void {
    const pg = cache.paged.?;
    const row = head_dim * 2;
    const page_bytes = (Layout{ .g = l.g, .format = l.format, .cap = pg.tokens, .at = pg.tokens }).kvBytes();
    const pieces = l.count() - 1;
    var p: usize = 0;
    while (p * pg.tokens < l.at) : (p += 1) {
        const rows = @min(pg.tokens, l.at - p * pg.tokens);
        const dev = pg.base + pg.ids[p] * page_bytes;
        const o = off + p * pg.tokens * row;
        // the kept side: device memory on an integrated GPU (copy.dev), else the pinned host copy
        const kept: cuda.abi.DevicePtr = if (copy.dev) |b| b.ptr + o else 0;
        const host: ?*u8 = if (copy.dev == null) &copy.host.bytes.ptr[o] else null;
        const kind: c_int = @intCast(if (copy.dev == null) cuda.abi.memory_type_host else cuda.abi.memory_type_device);
        const m: cuda.abi.Memcpy2D = switch (way) {
            .save => .{ .src = dev, .src_pitch = pg.tokens * row, .dst_type = kind, .dst_host = host, .dst = kept, .dst_pitch = l.at * row, .width = rows * row, .height = pieces },
            .restore => .{ .src_type = kind, .src_host = host, .src = kept, .src_pitch = l.at * row, .dst = dev, .dst_pitch = pg.tokens * row, .width = rows * row, .height = pieces },
        };
        try e.d.check(e.d.api.cuMemcpy2DAsync_v2(&m, e.stream.handle), "cuMemcpy2DAsync");
    }
}

/// Whether a request's images match a kept state's: the same identities at the same rows, for every image before `at`.
pub fn sameImages(kept: []const Seen, request: []const Seen, at: usize) bool {
    var n: usize = 0;
    for (request) |r| {
        if (r.at >= at) continue;
        if (n >= kept.len or kept[n].at != r.at or kept[n].id != r.id) return false;
        n += 1;
    }
    return n == kept.len;
}

/// The pieces a host copy at `at` holds in the engine's cache format.
pub fn layoutOf(e: *const Engine, at: usize) Layout {
    return .{ .g = e.g, .format = formatOf(e), .cap = 0, .at = at };
}

/// Host bytes a save at `at` takes.
pub fn bytes(ptr: *anyopaque, at: u32) u64 {
    const t: *Target = @ptrCast(@alignCast(ptr));
    return (Layout{ .g = t.e.g, .format = formatOf(t.e), .cap = 0, .at = at }).total();
}

/// Copy the stream's state after `at` prompt tokens; its prompt pass stands there.
pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    const t: *Target = @ptrCast(@alignCast(ptr));
    const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
    const cache = t.caches.get(s) orelse return error.UnknownStream;
    return @ptrCast(try saveCache(t.e, cache, at, t.seen.get(s) orelse &.{}, t.onDevice(), &t.spares));
}

/// A copy of `cache` at `at` rows, on the host (from `kept` when given) or the `device`, naming its prompt's images.
pub fn saveCache(e: *Engine, cache: *Cache, at: usize, seen: []const Seen, device: bool, kept: ?*spares.Spares) !*Copy {
    if (cache.len != at or cache.last != null or at > cache.cap) return error.NotAtMark;
    try cache.flush(e); // the copy holds the state with the pending kept rows landed
    const l: Layout = .{ .g = e.g, .format = formatOf(e), .cap = cache.cap, .at = at };
    var n: usize = 0;
    for (seen) |im| n += @intFromBool(im.at < at);
    const copy = try e.gpa.create(Copy);
    errdefer e.gpa.destroy(copy);
    const images = try e.gpa.alloc(Seen, n);
    errdefer e.gpa.free(images);
    n = 0;
    for (seen) |im| if (im.at < at) {
        images[n] = im;
        n += 1;
    };
    // a cuMemAlloc takes ~4 ms where pinning the same 650 MB takes ~180: on shared memory nothing needs pinning
    const len = l.total();
    // cuda_keep.zig: only the recurrent state leaves the device now; the rows stay in `cache` until `vacate` or a reader
    const bare = keep.on() and !device and cache.paged == null;
    const pool = if (bare) &keep.slots else kept;
    const dev = if (device) try cuda.DeviceBuffer.alloc(e.d, len) else null;
    const host: cuda.HostBuffer = if (dev) |_| .{ .d = e.d, .bytes = &.{} } else try spares.pin(pool, e.d, if (bare) l.piece(0).len else len);
    copy.* = .{
        .host = host,
        .dev = dev,
        .len = len,
        .at = at,
        .delta = cache.delta,
        .format = l.format,
        .images = images,
        .spares = if (dev == null) pool else null,
    };
    errdefer drainThenFree(e, copy);
    var off: usize = 0;
    for (0..l.count()) |i| {
        const p = l.piece(i);
        if (i == 1 and bare) break;
        if (i == 1 and wholePages(cache, l)) {
            try pageCopies(e, cache, l, copy, off, .save);
            break;
        }
        var it = Runs.of(cache, l, i, p);
        while (it.next()) |r| {
            const s, const o = .{ e.stream.handle, off + r.at };
            if (dev) |b|
                try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(b.ptr + o, r.dev, r.len, s), "cuMemcpyDtoDAsync")
            else
                try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(host.bytes.ptr + o, r.dev, r.len, s), "cuMemcpyDtoHAsync");
        }
        off += p.len;
    }
    try e.stream.synchronize();
    if (bare) {
        keep.lodge(copy, cache);
        keep.saved(e, copy);
    }
    return copy;
}

/// A failed save's buffer: earlier copies may still be queued into it, so it is freed once the stream drains.
fn drainThenFree(e: *Engine, copy: *Copy) void {
    if (copy.dev) |*b| {
        cuda.completion.drain(e.d, e.stream, "qwen3_5: a failed save's device copy did not drain");
        return b.free();
    }
    e.stream.synchronize() catch {
        std.log.warn("qwen3_5: a failed save's host copy goes to the copy-source quarantine: its stream did not drain", .{});
        cuda.copy_source.retainPinned(e.d, copy.host, e.stream);
        return;
    };
    spares.release(copy.spares, copy.host);
}

/// Whether `cache` can take the kept state: the same cache format and bytes, a position inside it, the same images.
pub fn restorable(e: *const Engine, cache: *const Cache, copy: *const Copy, seen: []const Seen) bool {
    if (copy.format != formatOf(e) or copy.at >= cache.cap) return false;
    const l: Layout = .{ .g = e.g, .format = copy.format, .cap = cache.cap, .at = copy.at };
    // its rows: in the copy, in its conversation's buffer, or still in the cache that wrote them (else they are lost)
    return copy.len == l.total() and (copy.room() >= copy.len or copy.rows != null or copy.home != null) and sameImages(copy.images, seen, copy.at);
}

/// Make `cache` the kept state's: its next prompt chunk starts at the copy's position; refused before any copy.
pub fn restoreCache(e: *Engine, cache: *Cache, saved: *anyopaque, seen: []const Seen) !void {
    const copy: *Copy = @ptrCast(@alignCast(saved));
    if (copy.format != formatOf(e)) return error.KeptCacheFormat;
    if (!restorable(e, cache, copy, seen)) return error.BadReuse;
    const here = copy.home == cache; // cuda_keep.zig: the cache still holds this state's rows, and none is copied
    if (!here) try keep.stash(e, copy);
    keep.vacate(e, cache, if (here) copy.at else 0); // the rows this restore or the pass after it writes: their states leave
    const l: Layout = .{ .g = e.g, .format = copy.format, .cap = cache.cap, .at = copy.at };
    // the copies read the kept state until the stream drains: a restore that fails before then leaves it marked
    copy.reading = true;
    errdefer if (e.stream.synchronize()) |_| {
        copy.reading = false;
    } else |_| std.log.warn("qwen3_5: a failed restore's stream did not drain: its kept state's copy stays", .{});
    var off: usize = 0;
    for (0..l.count()) |i| {
        const p = l.piece(i);
        if (i == 1 and here) break; // the rows are already this state's
        if (i == 1 and copy.rows == null and wholePages(cache, l)) {
            try pageCopies(e, cache, l, copy, off, .restore);
            break;
        }
        var it = Runs.of(cache, l, i, p);
        while (it.next()) |r| {
            const s, const o = .{ e.stream.handle, off + r.at };
            if (copy.dev) |b|
                try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(r.dev, b.ptr + o, r.len, s), "cuMemcpyDtoDAsync")
            else
                try e.d.check(e.d.api.cuMemcpyHtoDAsync_v2(r.dev, keep.piece(e, copy, i, off) + r.at, r.len, s), "cuMemcpyHtoDAsync");
        }
        off += p.len;
    }
    try e.stream.synchronize(); // the copy may be dropped once this returns
    copy.reading = false;
    if (here) keep.verify(e, cache, copy);
    if (keep.on() and copy.dev == null and cache.paged == null) keep.adopt(copy, cache);
    cache.len = copy.at;
    cache.written = copy.at;
    cache.last = null;
    cache.pend = 0; // kept rows pending in the replaced state go with it
    cache.delta = copy.delta;
}

/// The store's restore: the owner's cache made the kept state's.
pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    const t: *Target = @ptrCast(@alignCast(ptr));
    const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
    return restoreCache(t.e, t.caches.get(s) orelse return error.UnknownStream, saved, t.seen.get(s) orelse &.{});
}

/// Free a kept state's copy.
pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
    const t: *Target = @ptrCast(@alignCast(ptr));
    dropCopy(t.e, @ptrCast(@alignCast(saved)));
}

/// Frees a kept state's copy; after a failed restore whose copies no wait proves done, quarantine takes it.
pub fn dropCopy(e: *Engine, copy: *Copy) void {
    keep.forget(e, copy);
    if (copy.reading) if (e.stream.synchronize()) |_| {
        copy.reading = false;
    } else |_| {};
    if (copy.dev) |*b| {
        const why = "qwen3_5: a kept state's device copy stays allocated: a restore's copies did not drain";
        if (copy.reading) std.log.warn(why, .{}) else b.free();
    } else if (copy.reading) {
        std.log.warn("qwen3_5: a kept state's host copy goes to the copy-source quarantine: a restore's copies did not drain", .{});
        cuda.copy_source.retainPinned(e.d, copy.host, e.stream);
    } else spares.release(copy.spares, copy.host); // drained: the save waited, and no restore reads it
    e.gpa.free(copy.images);
    e.gpa.destroy(copy);
}

fn testGeometry(layers: usize, attention_every: usize, kv_heads: usize) Geometry {
    var g: Geometry = undefined;
    g.loop = null;
    g.hidden = 5120;
    g.k_heads = 16;
    g.v_heads = 48;
    g.q_heads = 32;
    g.kv_heads = kv_heads;
    g.layers = layers;
    g.first = 0; // one engine, not a pipeline stage
    g.whole = 0;
    @memset(&g.linear, false);
    for (0..layers) |i| g.linear[i] = i % attention_every != attention_every - 1;
    return g;
}

test "a kept state holds the recurrences and tails whole and each attention head's rows it read" {
    const g = testGeometry(8, 4, 4); // the 27B's pattern: three linear layers, then attention
    const l: Layout = .{ .g = g, .format = .bf16, .cap = 2048, .at = 1000 };
    try std.testing.expectEqual(@as(usize, 1 + 2 * 2 * 4), l.count());
    try std.testing.expectEqual(@as(u64, g.stateBytes()), (Layout{ .g = g, .format = .bf16, .cap = 2048, .at = 0 }).total());
    try std.testing.expectEqual(@as(u64, g.stateBytes() + 2 * 2 * 4 * 1000 * head_dim * 2), l.total());
    // fp8: e4m3 rows and a scale each, 260 bytes a position and head
    const l8: Layout = .{ .g = g, .format = .fp8, .cap = 2048, .at = 1000 };
    try std.testing.expectEqual(@as(usize, 1 + 2 * 2 * 2 * 4), l8.count());
    try std.testing.expectEqual(@as(u64, g.stateBytes() + 2 * 2 * 4 * 1000 * (head_dim + 4)), l8.total());
}

test "every geometry's pieces lie inside its allocation, apart, with no fixed limit on layers or heads" {
    const a = std.testing.allocator;
    // 33 attention layers of 32 key heads passed the old fixed array; the widest the engine reads is 128 layers
    for ([_][3]usize{ .{ 8, 4, 4 }, .{ 99, 3, 32 }, .{ 33, 1, 32 }, .{ 128, 1, 32 }, .{ 24, 4, 2 } }) |shape| {
        const g = testGeometry(shape[0], shape[1], shape[2]);
        for ([_]Format{ .bf16, .fp8 }) |f| for ([_]usize{ 1, 7, 64 }) |at| {
            const l: Layout = .{ .g = g, .format = f, .cap = 64, .at = at };
            const end = l.kvBytes();
            if (comptime @typeInfo(@TypeOf(Geometry.kvBytes)).@"fn".param_types.len == 3) try std.testing.expectEqual(g.kvBytes(64, f == .fp8), end);
            const spans = try a.alloc([2]usize, l.count() - 1);
            defer a.free(spans);
            try std.testing.expectEqual(@as(usize, g.stateBytes()), l.piece(0).len);
            for (spans, 1..) |*sp, i| {
                const p = l.piece(i);
                try std.testing.expect(p.kv and p.len > 0 and p.off + p.len <= end);
                sp.* = .{ p.off, p.off + p.len };
            }
            std.mem.sort([2]usize, spans, {}, struct {
                fn lt(_: void, x: [2]usize, y: [2]usize) bool {
                    return x[0] < y[0];
                }
            }.lt);
            for (spans[1..], spans[0 .. spans.len - 1]) |sp, prev| try std.testing.expect(sp[0] >= prev[1]);
        };
    }
}

test "fp8 pieces follow qwen35_kv8.cu: a layer's key then value rows, then their scales" {
    const g = testGeometry(4, 4, 2); // one attention layer
    const l: Layout = .{ .g = g, .format = .fp8, .cap = 100, .at = 10 };
    // (key, head 1): rows at 1 * cap * 256, its scales after both blocks' rows, at 2 * 2 * cap * 256 + 1 * cap * 4
    try std.testing.expectEqual(Piece{ .kv = true, .off = 100 * 256, .len = 10 * 256 }, l.piece(1 + 2 * 1));
    try std.testing.expectEqual(Piece{ .kv = true, .off = 4 * 100 * 256 + 100 * 4, .len = 10 * 4 }, l.piece(2 + 2 * 1));
    // (value, head 0): the third block's rows and scales
    try std.testing.expectEqual(Piece{ .kv = true, .off = 2 * 100 * 256, .len = 10 * 256 }, l.piece(1 + 2 * 2));
    try std.testing.expectEqual(Piece{ .kv = true, .off = 4 * 100 * 256 + 2 * 100 * 4, .len = 10 * 4 }, l.piece(2 + 2 * 2));
}

test "a state resumes only a request with the same images before its position" {
    const d = [_]u64{ 1, 2, 3 };
    const kept = [_]Seen{.{ .at = 5, .id = d[0] }};
    // a later image is the pass's
    try std.testing.expect(sameImages(&kept, &.{ .{ .at = 5, .id = d[0] }, .{ .at = 40, .id = d[2] } }, 20));
    try std.testing.expect(!sameImages(&kept, &.{.{ .at = 5, .id = d[1] }}, 20)); // another image under the same ids
    try std.testing.expect(!sameImages(&kept, &.{.{ .at = 6, .id = d[0] }}, 20));
    try std.testing.expect(!sameImages(&kept, &.{}, 20)); // a text prompt never resumes an image's state
    // nor an image prompt a text state past its image
    try std.testing.expect(!sameImages(&.{}, &.{.{ .at = 5, .id = d[0] }}, 20));
    try std.testing.expect(sameImages(&.{}, &.{.{ .at = 5, .id = d[0] }}, 5)); // a text prefix before it
}

test "a restore refuses another cache format, another length, a position past the cache and other images" {
    var e: Engine = undefined;
    e.kit = null;
    e.g = testGeometry(8, 4, 4);
    if (comptime @hasField(Engine, "kv8")) e.kv8 = false;
    var cache: Cache = undefined;
    cache.cap = 64;
    cache.paged = null; // contiguous: restoreCache reads it, and undefined bytes can read as a page table
    const d: u64 = 9;
    var images = [_]Seen{.{ .at = 2, .id = d }};
    const l: Layout = .{ .g = e.g, .format = .bf16, .cap = 64, .at = 10 };
    const host = try std.testing.allocator.alignedAlloc(u8, .@"16", @intCast(l.total()));
    defer std.testing.allocator.free(host);
    var copy: Copy = .{ .host = .{ .d = undefined, .bytes = host }, .len = l.total(), .at = 10, .delta = 0, .format = .bf16, .images = &images };
    const same = [_]Seen{.{ .at = 2, .id = d }};
    try std.testing.expect(restorable(&e, &cache, &copy, &same));
    try std.testing.expect(!restorable(&e, &cache, &copy, &.{.{ .at = 2, .id = 8 }}));
    copy.format = .fp8; // a state kept from fp8 rows never lands in bf16 ones, nor the other way
    try std.testing.expect(!restorable(&e, &cache, &copy, &same));
    copy.format = .bf16;
    copy.len -= 1;
    try std.testing.expect(!restorable(&e, &cache, &copy, &same));
    copy.len += 1;
    cache.cap = 10;
    try std.testing.expect(!restorable(&e, &cache, &copy, &same));
}

/// A driver whose later copies and stuck waits fail with CUDA_ERROR_NOT_READY (check logs nothing), counting frees.
const RestoreFake = struct {
    var copies: usize = 0;
    var fail_at: usize = 1;
    var stuck = true;
    var freed: usize = 0;

    fn htod(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        copies += 1;
        return if (copies - 1 >= fail_at) cuda.abi.error_not_ready else cuda.abi.success;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return if (stuck) cuda.abi.error_not_ready else cuda.abi.success;
    }
    fn hostAlloc(p: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        p.* = (std.testing.allocator.alignedAlloc(u8, .@"16", len) catch return 2).ptr;
        return cuda.abi.success;
    }
    fn freeHost(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
        freed += 1;
        return cuda.abi.success;
    }
};

test "a failed restore's host copy stays through a drop until a wait, the restore's or the drop's, drains the stream" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    var api: cuda.abi.Api = undefined;
    api.cuMemcpyHtoDAsync_v2 = RestoreFake.htod;
    api.cuStreamSynchronize = RestoreFake.sync;
    api.cuMemHostAlloc = RestoreFake.hostAlloc;
    api.cuMemFreeHost = RestoreFake.freeHost;
    const d: cuda.Driver = .{ .lib = undefined, .api = api };
    var e: Engine = undefined;
    e.kit = null;
    e.gpa = std.testing.allocator;
    e.d = &d;
    e.g = testGeometry(8, 4, 4);
    e.stream = .{ .d = &d, .handle = null };
    if (comptime @hasField(Engine, "kv8")) e.kv8 = false;
    var cache: Cache = undefined;
    cache.cap = 64;
    cache.paged = null; // contiguous: restoreCache reads it, and undefined bytes can read as a page table
    cache.kv = .{ .d = &d, .ptr = 0x10000, .len = 0 };
    cache.state = .{ .d = &d, .ptr = 0x20000, .len = 0 };
    const l: Layout = .{ .g = e.g, .format = .bf16, .cap = 64, .at = 10 };
    // the stream stuck through the restore and the drop, stuck only through the restore, or never
    for ([_][2]bool{ .{ true, true }, .{ true, false }, .{ false, false } }) |stuck| {
        RestoreFake.copies = 0;
        RestoreFake.freed = 0;
        RestoreFake.stuck = stuck[0];
        const copy = try std.testing.allocator.create(Copy);
        copy.* = .{ .host = try cuda.HostBuffer.alloc(&d, @intCast(l.total())), .len = l.total(), .at = 10, .delta = 0, .format = .bf16, .images = try std.testing.allocator.alloc(Seen, 0) };
        const pinned = copy.host.bytes; // the fake's free keeps them: the test gives them back
        defer std.testing.allocator.free(pinned);
        try std.testing.expectError(error.NotReady, restoreCache(&e, &cache, copy, &.{}));
        try std.testing.expectEqual(@as(usize, 2), RestoreFake.copies); // the state queued, the first head's rows refused
        RestoreFake.stuck = stuck[1];
        const before = cuda.copy_source.retained();
        dropCopy(&e, copy);
        // a stream that will not drain may still read the copy: quarantine holds it, counted; once drained, it is freed
        try std.testing.expectEqual(@as(usize, @intFromBool(!stuck[1])), RestoreFake.freed);
        try std.testing.expectEqual(before + @intFromBool(stuck[1]), cuda.copy_source.retained());
        RestoreFake.stuck = false;
        try e.stream.synchronize();
        try std.testing.expectEqual(@as(usize, 1), RestoreFake.freed);
        try std.testing.expectEqual(before, cuda.copy_source.retained());
    }
}

/// A driver that counts device and pinned allocations, frees, and copies by direction; every call succeeds.
const DeviceFake = struct {
    var allocs: usize = 0;
    var pinned: usize = 0;
    var frees: usize = 0;
    var dtod: usize = 0;
    var host_copies: usize = 0;

    fn alloc(p: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
        allocs += 1;
        p.* = 0x40000;
        return cuda.abi.success;
    }
    fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        frees += 1;
        return cuda.abi.success;
    }
    fn hostAlloc(_: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        pinned += 1;
        return cuda.abi.error_not_ready;
    }
    fn copy(_: cuda.abi.DevicePtr, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        dtod += 1;
        return cuda.abi.success;
    }
    fn htod(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        host_copies += 1;
        return cuda.abi.success;
    }
    fn dtoh(_: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        host_copies += 1;
        return cuda.abi.success;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
};

test "a device save pins nothing: it copies on the device both ways, and its drop frees the device buffer" {
    var api: cuda.abi.Api = undefined;
    api.cuMemAlloc_v2 = DeviceFake.alloc;
    api.cuMemFree_v2 = DeviceFake.free;
    api.cuMemHostAlloc = DeviceFake.hostAlloc;
    api.cuMemcpyDtoDAsync_v2 = DeviceFake.copy;
    api.cuMemcpyHtoDAsync_v2 = DeviceFake.htod;
    api.cuMemcpyDtoHAsync_v2 = DeviceFake.dtoh;
    api.cuStreamSynchronize = DeviceFake.sync;
    const d: cuda.Driver = .{ .lib = undefined, .api = api };
    var e: Engine = undefined;
    e.kit = null;
    e.gpa = std.testing.allocator;
    e.d = &d;
    e.g = testGeometry(8, 4, 4);
    e.stream = .{ .d = &d, .handle = null };
    if (comptime @hasField(Engine, "kv8")) e.kv8 = false;
    var cache: Cache = undefined;
    cache.cap = 64;
    cache.len = 10;
    cache.last = null;
    cache.pend = 0;
    cache.delta = 3;
    cache.paged = null;
    cache.kv = .{ .d = &d, .ptr = 0x10000, .len = 0 };
    cache.state = .{ .d = &d, .ptr = 0x20000, .len = 0 };
    const l: Layout = .{ .g = e.g, .format = .bf16, .cap = 64, .at = 10 };
    const copy = try saveCache(&e, &cache, 10, &.{}, true, null);
    try std.testing.expectEqual(@as(usize, 1), DeviceFake.allocs);
    try std.testing.expectEqual(@as(usize, l.count()), DeviceFake.dtod); // a copy a piece, contiguous
    try std.testing.expectEqual(@as(usize, l.total()), copy.room());
    try restoreCache(&e, &cache, copy, &.{});
    try std.testing.expectEqual(@as(usize, 2 * l.count()), DeviceFake.dtod);
    try std.testing.expectEqual(@as(i32, 3), cache.delta);
    dropCopy(&e, copy);
    try std.testing.expectEqual(@as(usize, 1), DeviceFake.frees);
    try std.testing.expectEqual(@as(usize, 0), DeviceFake.pinned + DeviceFake.host_copies);
}
