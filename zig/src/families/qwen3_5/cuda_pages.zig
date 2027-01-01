//! Qwen3.5's attention caches from the core pool: the streams beside the first take pages of one device arena.
const std = @import("std");
const cuda = @import("cuda");
const kv = @import("core").kv_pool;
const engine = @import("cuda_engine.zig");
const caches = @import("cuda_cache.zig");
const platform = @import("sys");
const kv_host = @import("cuda_kv_host.zig");
const Storage = @import("cuda_pages_storage.zig").Storage;
const pieces = @import("cuda_state_pieces.zig");
const lane_mod = @import("cuda_cache_lane.zig");

const Engine = engine.Engine;
const Cache = caches.Cache;

/// Rows past a request's prompt and reply its pages hold: one more forward's (a verify window or a prompt chunk).
pub const window_rows: u32 = engine.grid_rows;

/// TF_QWEN_KV_PAGES unset: a window each, dense or MoE, as on main, until #2043 closes the page cost.
pub const unset_pages: usize = 0;

/// TF_QWEN_KV_PAGES=n: n-position pages from one pool, --parallel a cap (0, empty or unset: a window each, as on main).
pub fn paging() !usize {
    return pagingOf(@import("core").profile.given(.TF_QWEN_KV_PAGES));
}

pub fn pagingOf(v: ?[]const u8) !usize {
    return parsePaging(v orelse return unset_pages);
}

pub fn parsePaging(v: []const u8) !usize {
    const n = std.fmt.parseInt(usize, v, 10) catch return error.BadQwenKvPages;
    if (n != 0 and !caches.validPageTokens(n)) return error.BadQwenKvPages;
    return n;
}

/// TF_QWEN_KV_PAGES_ALL=1: every stream on pages, the engine's own too: no window is reserved for it (unset: off).
pub fn pagedOnly() bool {
    return pagedOnlyOf(@import("core").profile.get(.TF_QWEN_KV_PAGES_ALL));
}

pub fn pagedOnlyOf(v: ?[]const u8) bool {
    return std.mem.eql(u8, v orelse return false, "1");
}

/// Pages a stream maps at most: a full window and one more forward.
fn mostPages(capacity: usize, tokens: usize) usize {
    return (capacity + window_rows + tokens - 1) / tokens;
}

/// A lane's layout: tables, taps, `ring` and `fixed` outside the pool, KV a token, `state` pieces on any pages.
pub fn layout(e: *const Engine, capacity: usize, tokens: usize, ring: usize, fixed: usize, state: kv.groups.Pieces) kv.Layout {
    const outside = lane_mod.outsideBytes(e, ring);
    return .{ .fixed_bytes = mostPages(capacity, tokens) * 4 + caches.States.bytes(e.g) + outside + fixed, .token_bytes = e.g.kvBytes(1, e.kv8), .page_tokens = @intCast(tokens), .snap_bytes = e.g.stateBytes(), .pieces = state, .outside = outside };
}

/// A lane's state pieces at `tokens`-position pages (0: no pool): count, pages, bytes (cuda_state_pieces.zig).
pub fn statePieces(gpa: std.mem.Allocator, e: *const Engine, tokens: usize) !kv.groups.Pieces {
    if (tokens == 0) return .{ .n = 0, .pages = 0, .bytes = 0 }; // no pool
    var m = pieces.plan(gpa, e.g, e.g.kvBytes(tokens, e.kv8)) catch |err| switch (err) {
        error.PieceOverPage, error.QwenLogRowOverPage => {
            const one = e.g.kvBytes(1, e.kv8);
            const most = @max(e.g.recBytes(), e.g.deltas() * e.g.logRowBytes());
            if (!@import("builtin").is_test) std.log.err("TF_QWEN_KV_PAGES={d}: a page holds {d} bytes, and a lane's state lies in whole pieces of up to {d} bytes (a layer's recurrence or a log row): set {d} or more", .{ tokens, tokens * one, most, (most + one - 1) / one });
            return error.QwenPageBelowState;
        },
        else => |x| return x,
    };
    defer m.deinit(gpa);
    return m.summary();
}

/// One pool lane: a cache whose table maps its stream's pages, its lease, and its taps and ring outside the pool.
const Lane = struct { cache: *Cache, lease: kv.Lease = .{}, used: bool = false, outside: ?cuda.DeviceBuffer = null };

pub const Pages = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    layout: kv.Layout,
    capacity: usize,
    ring: usize,
    pool: kv.Pool,
    /// KV pages use a device arena by default, or mapped host memory in capacity mode.
    arena: cuda.DeviceBuffer,
    host: ?cuda.HostBuffer = null,
    /// The arena's device address: `arena.ptr`, or the mapped host pointer when host-funded.
    base: u64 = 0,
    /// Host capacity mode keeps its lanes' state pages on the device: page ids `host_ids` of this buffer.
    run_dev: ?cuda.DeviceBuffer = null,
    host_ids: []const u32 = &.{},
    lanes: []Lane,
    /// Where a lane's state pieces lie on its state pages.
    map: pieces.Map,

    pub fn isQuarantined(p: *const Pages) bool {
        return p.pool.quarantined.load(.acquire);
    }

    /// Streams lanes and pages of layout `l`; each lane's taps and ring stay outside the pool.
    pub fn init(gpa: std.mem.Allocator, e: *Engine, l: kv.Layout, capacity: usize, ring: usize, streams: usize, pages: usize) !*Pages {
        const tokens: usize = l.page_tokens;
        if (!caches.validPageTokens(tokens) or capacity > std.math.maxInt(c_int) - window_rows) return error.BadQwenKvPages;
        if (pages > @as(usize, std.math.maxInt(c_int)) + 1) return error.BadQwenKvPages;
        const page_bytes = try std.math.mul(usize, @intCast(l.token_bytes), tokens);
        if (page_bytes == 0) return error.BadQwenKvPages;
        var map = try pieces.plan(gpa, e.g, page_bytes);
        errdefer map.deinit(gpa);
        if (l.pieces == null or map.own.pages != l.pieces.?.pages) return error.BadQwenKvPages;
        const p = try gpa.create(Pages);
        errdefer gpa.destroy(p);
        const total = try std.math.mul(usize, pages, page_bytes);
        const host_mode = kv_host.onHost();
        if (host_mode and streams != 1) return error.QwenKvHostParallel;
        // host capacity mode: a lane's state pages on the device, ids 0.. of `run_dev` (stateIds), not the pool's
        const run_bytes = if (host_mode) try std.math.mul(usize, streams, try std.math.mul(usize, l.statePages(), page_bytes)) else 0;
        var storage = try Storage.init(e.d, total, run_bytes, host_mode);
        errdefer storage.deinit();
        p.* = .{ .gpa = gpa, .e = e, .layout = l, .capacity = capacity, .ring = ring, .pool = try kv.Pool.init(gpa, pages, page_bytes), .arena = storage.arena, .host = storage.host, .base = storage.base, .run_dev = storage.run_dev, .lanes = &.{}, .map = map };
        errdefer p.pool.deinit();
        const ids = try gpa.alloc(u32, if (host_mode) streams * l.statePages() else 0);
        errdefer gpa.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i);
        p.host_ids = ids;
        p.lanes = try gpa.alloc(Lane, streams);
        errdefer gpa.free(p.lanes);
        var made: usize = 0;
        errdefer for (p.lanes[0..made]) |*x| freeLane(gpa, x);
        for (p.lanes) |*x| {
            const c = try gpa.create(Cache);
            errdefer gpa.destroy(c);
            c.* = try Cache.initPaged(gpa, e, mostPages(capacity, tokens), tokens, storage.base);
            errdefer c.deinit(gpa);
            const outside = if (l.outside > 0) try cuda.DeviceBuffer.alloc(e.d, l.outside) else null;
            x.* = .{ .cache = c, .outside = outside };
            made += 1; // counted once whole: the loop's errdefers own a lane until here, freeLane after
        }
        errdefer cuda.completion.drain(e.d, e.stream, "qwen3_5: a failed pool initialization did not drain");
        if (p.host) |h| {
            // The host pages zero through the device's view of them, on the engine's stream like every fill.
            const view = cuda.DeviceBuffer{ .d = e.d, .ptr = p.base, .len = h.bytes.len, .borrowed = true };
            try view.fill8(0, e.stream.handle);
        } else try p.arena.fill8(0, e.stream.handle);
        if (p.run_dev) |rd| try rd.fill8(0, e.stream.handle);
        for (p.lanes) |x| try x.cache.paged.?.table.fill8(0, e.stream.handle);
        try e.stream.synchronize();
        if (p.host != null) std.log.info("qwen3_5 host KV: {d} pinned KV bytes, {d} device run bytes", .{ total, run_bytes });
        return p;
    }

    pub fn deinit(p: *Pages) void {
        cuda.completion.drain(p.e.d, p.e.stream, "qwen3_5: the pool did not drain at close");
        for (p.lanes) |*x| {
            if (x.used) p.pool.finish(&x.lease);
            freeLane(p.gpa, x);
        }
        p.gpa.free(p.lanes);
        if (p.host != null) p.host.?.free() else p.arena.free();
        if (p.run_dev != null) p.run_dev.?.free();
        p.gpa.free(p.host_ids);
        p.pool.deinit();
        p.map.deinit(p.gpa);
        p.gpa.destroy(p);
    }

    fn freeLane(gpa: std.mem.Allocator, x: *Lane) void {
        x.cache.deinit(gpa);
        gpa.destroy(x.cache);
        if (x.outside) |*b| b.free();
    }

    fn need(p: *const Pages, prompt: usize, max_tokens: usize) usize {
        return p.layout.pages(prompt + max_tokens + window_rows) + p.statePages();
    }

    /// The pool pages a lane's state takes: none in host capacity mode, whose state pages sit in `run_dev`.
    fn statePages(p: *const Pages) usize {
        return if (p.host != null) 0 else p.layout.statePages();
    }

    /// Host capacity mode: lane `x`'s state page ids in `run_dev` (lane i: i * statePages, the next statePages).
    fn stateIds(p: *const Pages, x: *const Lane) []const u32 {
        const k = p.layout.statePages();
        const i = (@intFromPtr(x) - @intFromPtr(p.lanes.ptr)) / @sizeOf(Lane);
        return p.host_ids[i * k ..][0..k];
    }

    /// Whether a lane is free and the pool can promise a request's pages now (any of them: no run is needed).
    pub fn fits(p: *const Pages, prompt: usize, max_tokens: usize) bool {
        if (prompt > p.capacity or max_tokens > p.capacity - prompt) return false;
        for (p.lanes) |x| if (!x.used) return p.pool.fits(p.need(prompt, max_tokens));
        return false;
    }

    /// A free lane's cache, reset, holding the pages of `prompt` + `max_tokens` rows and a window; LaneMemory: not now.
    pub fn open(p: *Pages, prompt: usize, max_tokens: usize) !*Cache {
        return p.openWith(prompt, max_tokens, &.{});
    }

    /// `open` with `adopted` (the prompt cache's pages, held for it) heading its table; released on any failure.
    pub fn openWith(p: *Pages, prompt: usize, max_tokens: usize, adopted: []const u32) !*Cache {
        var held = adopted.len > 0;
        errdefer if (held) for (adopted) |id| p.pool.release(id);
        if (prompt > p.capacity or max_tokens > p.capacity - prompt) return error.InvalidQwenPrompt;
        const x = for (p.lanes) |*x| {
            if (!x.used) break x;
        } else return error.LaneMemory;
        const k = p.statePages();
        const n = p.need(prompt, max_tokens) - k; // keys and values
        if (n > mostPages(p.capacity, p.layout.page_tokens) or adopted.len > n or n * p.layout.page_tokens > std.math.maxInt(c_int)) return error.InvalidQwenPrompt;
        try p.pool.promise(&x.lease, n - adopted.len + k);
        errdefer p.pool.finish(&x.lease);
        if (adopted.len > 0) {
            held = false;
            try p.pool.adopt(&x.lease, adopted); // the lease holds them now (its finish releases them)
        }
        // the state's pages first, any of them: a fragmented pool still admits (finish gives them back)
        try p.pool.takeState(&x.lease, k);
        errdefer cuda.completion.drain(p.e.d, p.e.stream, "qwen3_5: a failed lane open did not drain");
        errdefer x.cache.unmapPieces(p.e);
        var up: Upload = .{ .p = p, .cache = x.cache };
        if (adopted.len > 0) try Upload.write(&up, x.lease.ids.items, 0);
        try p.pool.cover(&x.lease, n, .{ .ctx = &up, .write = Upload.write });
        const base, const ids = if (p.run_dev) |rd| .{ rd.ptr, p.stateIds(x) } else .{ p.base, x.lease.state.items };
        try x.cache.mapPieces(p.e, &p.map, base, ids, p.layout.pageBytes(), x.outside, p.ring);
        try x.cache.reset(p.e);
        x.cache.paged.?.ids = x.lease.ids.items;
        x.cache.cap = n * p.layout.page_tokens;
        x.used = true;
        return x.cache;
    }

    /// The stream on `cache` ended: its pages go back once the forwards that read them are done. False: not a lane's.
    pub fn close(p: *Pages, cache: *Cache) bool {
        const x = for (p.lanes) |*x| {
            if (x.cache == cache) break x;
        } else return false;
        if (!x.used) return true;
        cuda.completion.drain(p.e.d, p.e.stream, "qwen3_5: a closed stream did not drain");
        p.pool.finish(&x.lease);
        cache.unmapPieces(p.e);
        cache.paged.?.ids = &.{};
        cache.cap = 0;
        x.used = false;
        return true;
    }

    /// The lane's first pages become `path`'s (the store's), table first; QwenLaneTable: it failed, end the stream.
    pub fn swap(p: *Pages, cache: *Cache, path: []const u32) !void {
        if (p.isQuarantined()) return error.PoolQuarantined;
        const x = for (p.lanes) |*x| {
            if (x.cache == cache) break x;
        } else return error.UnknownQwenLane;
        if (std.mem.eql(u32, x.lease.ids.items[0..path.len], path)) return;
        var up: Upload = .{ .p = p, .cache = cache };
        Upload.write(&up, path, 0) catch |err| {
            std.log.warn("qwen3_5: a lane's table did not take the kept pages: {s}", .{@errorName(err)});
            return error.QwenLaneTable;
        };
        for (path, 0..) |id, i| try p.pool.share(&x.lease, i, id);
    }

    /// TF_QWEN_POOL_LOG=1: the pool's census after a prompt pass (the agent replay's memory readings).
    pub fn log(p: *const Pages, prompt: usize, cached: usize) void {
        if (!(platform.environment.read(bool, "TF_QWEN_POOL_LOG", false) catch false)) return;
        const n = p.pool.census();
        std.log.info("qwen3_5 pool after a prompt of {d} (resumed at {d}): {d} pages leased, {d} held by the prompt cache, {d} free of {d}", .{ prompt, cached, n.leased, n.kept, n.free, n.total });
    }

    /// Whether `cache` is one of the pool's lanes.
    pub fn owns(p: *const Pages, cache: *const Cache) bool {
        for (p.lanes) |x| if (x.cache == cache) return true;
        return false;
    }

    /// A lane's new table entries uploaded to its device table.
    const Upload = struct {
        p: *Pages,
        cache: *Cache,

        fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const u: *Upload = @ptrCast(@alignCast(ctx));
            const t = u.cache.paged.?.table;
            errdefer cuda.completion.drain(u.p.e.d, u.p.e.stream, "qwen3_5: a failed table upload did not drain");
            try t.uploadAsync(from * 4, std.mem.sliceAsBytes(ids[from..]), u.p.e.stream.handle);
            try u.p.e.stream.synchronize(); // the ids slice may move as the lease grows
        }
    };
};

test "a stream's pages: its prompt, reply and one more forward, no more than a full window's" {
    const l: kv.Layout = .{ .fixed_bytes = 1, .token_bytes = 64 << 10, .page_tokens = 256, .snap_bytes = 1 };
    try std.testing.expectEqual(@as(usize, 17), l.need(1, 0, window_rows));
    try std.testing.expectEqual(@as(usize, 17), l.need(100, 29, window_rows));
    try std.testing.expectEqual(@as(usize, 144), mostPages(32768, 256));
    try std.testing.expect(l.need(32768 - 1, 1, window_rows) <= mostPages(32768, 256));
}

test "KV page dimensions: pool rows fit the signed kernel argument and zero disables paging" {
    try std.testing.expectEqual(@as(usize, 0), try parsePaging("0"));
    try std.testing.expectEqual(@as(usize, 48), try parsePaging("48"));
    try std.testing.expectError(error.BadQwenKvPages, parsePaging("2147483648"));
    try std.testing.expectError(error.BadQwenKvPages, parsePaging("18446744073709551615"));
}

test "Qwen pages default: unset or 0 keeps windows, a set size pages" {
    try std.testing.expectEqual(@as(usize, 0), try pagingOf(null));
    try std.testing.expectEqual(@as(usize, 0), try pagingOf("0"));
    try std.testing.expectEqual(@as(usize, 256), try pagingOf("256"));
    try std.testing.expectEqual(@as(usize, 128), try pagingOf("128"));
    try std.testing.expectEqual(@as(usize, 1), try pagingOf("1"));
    try std.testing.expectError(error.BadQwenKvPages, pagingOf(""));
}

test "TF_QWEN_KV_PAGES: unset, empty or whitespace-only text keeps windows, a size keeps its meaning, other text is refused" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const env = @import("sys").env;
    const name = "TF_QWEN_KV_PAGES";
    const before = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    _ = env.unsetenv(name);
    try t.expectEqual(unset_pages, try paging());
    for ([_][:0]const u8{ "", " ", "\t", " \t\r\n" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(unset_pages, try paging());
    }
    for ([_][:0]const u8{ "0", "256", "128" }, [_]usize{ 0, 256, 128 }) |v, n| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(n, try paging());
    }
    for ([_][:0]const u8{ "on", " 256", "256 ", "2147483648" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectError(error.BadQwenKvPages, paging());
    }
}

test "Qwen pages default: TF_QWEN_KV_PAGES_ALL unset keeps the engine's stream a window, as on main; 1 pages it" {
    try std.testing.expect(!pagedOnlyOf(null));
    try std.testing.expect(pagedOnlyOf("1"));
    for ([_][]const u8{ "0", "", "true", "01", " 1 " }) |v| try std.testing.expect(!pagedOnlyOf(v));
}

test "TF_QWEN_POOL_LOG: the platform parses unset, valid and malformed text" {
    try std.testing.expectEqual(@as(?u64, null), try platform.environment.parse("TF_QWEN_POOL_LOG", null));
    try std.testing.expectEqual(@as(?u64, 1), try platform.environment.parse("TF_QWEN_POOL_LOG", "1"));
    try std.testing.expectError(error.InvalidEnvironment, platform.environment.parse("TF_QWEN_POOL_LOG", "on"));
}
