//! Qwen3.5 CUDA kept states whose key/value rows stay in their cache until it rewrites them (TF_QWEN_LAZY_SAVE).
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("cuda_engine.zig");
const reuse = @import("cuda_reuse.zig");
const spares = @import("cuda_spares.zig");

const Engine = engine.Engine;
const Cache = engine.Cache;
const Copy = reuse.Copy;
const Layout = reuse.Layout;

/// A conversation's rows on the host, laid out as a cache of `cap` rows: each state kept along it reads its prefix.
pub const Rows = struct {
    host: cuda.HostBuffer,
    cap: usize,
    rows: usize = 0, // rows 0..rows-1 of every piece are copied
    refs: usize = 0, // the states that read it
    owner: ?*Cache = null, // the cache that still holds exactly these rows: the buffer grows from it

    fn layout(r: *const Rows, e: *const Engine, at: usize) Layout {
        return .{ .g = e.g, .format = reuse.formatOf(e), .cap = r.cap, .at = at };
    }
};

/// What a cache keeps for its states: those whose rows 0..at it still holds, and the host buffer that follows it.
pub const Kept = struct { states: ?*Copy = null, rows: ?*Rows = null };

/// Recurrent-state buffers (all one size) between uses; the prompt cache counts and trims them as spare storage.
pub var slots: spares.Spares = .{ .limit = spares.Spares.most };
/// The prompt cache's budgeted spares (Target.spares): a conversation's buffer is taken from them when one fits.
var budget: ?*spares.Spares = null;

var flags: ?[2]bool = null;

fn flag(i: usize) bool {
    if (flags == null) {
        const env = @import("sys").environment;
        const profile = @import("profile");
        flags = .{
            env.value(bool, "TF_QWEN_LAZY_SAVE", profile.lookup("TF_QWEN_LAZY_SAVE"), false) catch false,
            env.value(bool, "TF_QWEN_LAZY_SAVE_VERIFY", profile.lookup("TF_QWEN_LAZY_SAVE_VERIFY"), false) catch false,
        };
    }
    return flags.?[i];
}

pub fn on() bool {
    return flag(0);
}

/// Whether the state's rows are nowhere on the host yet: `host` is a slot that holds the recurrent state alone.
pub fn bare(c: *const Copy) bool {
    return c.spares == &slots and c.rows == null;
}

/// The bytes `rows` rows of every key/value piece take.
fn rowBytes(e: *const Engine, rows: usize) usize {
    return (Layout{ .g = e.g, .format = reuse.formatOf(e), .cap = rows, .at = 0 }).kvBytes();
}

/// Whether a save at `at` may leave its rows in `cache`: its buffer has room, or a budgeted spare fits and becomes it.
pub fn room(e: *const Engine, cache: *Cache, at: usize, kept: ?*spares.Spares) bool {
    budget = kept orelse budget;
    if (cache.kept.rows) |r| if (r.cap >= at) return true;
    const s = kept orelse return false;
    const host = s.takeAtLeast(rowBytes(e, at)) orelse return false;
    const r = e.gpa.create(Rows) catch {
        s.give(host);
        return false;
    };
    r.* = .{ .host = host, .cap = @min(cache.cap, host.bytes.len / rowBytes(e, 1)), .owner = cache };
    detach(e, cache);
    cache.kept.rows = r;
    return true;
}

/// No buffer had room: today's copy of every row, into a new buffer (today's size and a slot's) the cache keeps.
pub fn seed(e: *Engine, copy: *Copy, cache: *Cache, bytes: usize) !void {
    const row = rowBytes(e, 1);
    const want = @min(cache.cap, (bytes + e.g.stateBytes()) / row);
    const host = (if (budget) |s| s.takeAtLeast(bytes) else null) orelse try cuda.HostBuffer.alloc(e.d, want * row);
    const r = e.gpa.create(Rows) catch |err| {
        var h = host;
        h.free();
        return err;
    };
    r.* = .{ .host = host, .cap = @min(cache.cap, host.bytes.len / row), .owner = cache };
    detach(e, cache);
    cache.kept.rows = r;
    try stash(e, copy);
}

/// `copy`'s rows 0..at are `cache`'s from now on, until `vacate`.
pub fn lodge(copy: *Copy, cache: *Cache) void {
    if (copy.home == cache) return;
    unlodge(copy);
    copy.home = cache;
    copy.next = cache.kept.states;
    cache.kept.states = copy;
}

fn unlodge(copy: *Copy) void {
    const cache = copy.home orelse return;
    var p = &cache.kept.states;
    while (p.*) |c| : (p = &c.next) if (c == copy) {
        p.* = c.next;
        break;
    };
    copy.home = null;
}

/// A buffer no state reads and no cache follows is freed (`stuck`: a restore may still read it, quarantine keeps it).
fn done(e: *const Engine, r: *Rows, stuck: bool) void {
    if (r.refs > 0 or r.owner != null) return;
    if (stuck) cuda.copy_source.retainPinned(e.d, r.host, e.stream) else r.host.free();
    e.gpa.destroy(r);
}

fn detach(e: *const Engine, cache: *Cache) void {
    const r = cache.kept.rows orelse return;
    cache.kept.rows = null;
    r.owner = null;
    done(e, r, false);
}

/// The cache's buffer goes once no state reads it and no state whose rows are only in the cache will need it.
pub fn settle(e: *const Engine, cache: *Cache) void {
    const r = cache.kept.rows orelse return;
    if (r.refs > 0) return;
    var next = cache.kept.states;
    while (next) |c| : (next = c.next) if (bare(c)) return;
    detach(e, cache);
}

/// A dropped state leaves its cache and its buffer; `stuck`: a failed restore may still read them.
pub fn forget(e: *const Engine, copy: *Copy, stuck: bool) void {
    const home = copy.home;
    unlodge(copy);
    if (copy.rows) |r| {
        copy.rows = null;
        r.refs -= 1;
        if (r.owner) |c| settle(e, c) else done(e, r, stuck);
    }
    if (home) |c| settle(e, c);
}

/// After a restore `cache` holds exactly the state's rows: the state lodges, and a buffer that ends there follows it.
pub fn adopt(e: *const Engine, copy: *Copy, cache: *Cache) void {
    lodge(copy, cache);
    if (copy.rows) |r| if (r.owner == null and r.rows == copy.at and cache.kept.rows == null) {
        r.owner = cache;
        cache.kept.rows = r;
    };
    settle(e, cache);
}

/// Rows r.rows..upto-1 of every piece, from the cache into the buffer.
fn fill(e: *Engine, r: *Rows, cache: *const Cache, upto: usize) !void {
    if (upto <= r.rows) return;
    const dev: Layout = .{ .g = e.g, .format = reuse.formatOf(e), .cap = cache.cap, .at = 1 };
    const buf = r.layout(e, 1);
    for (1..dev.count()) |i| {
        const p = dev.piece(i); // p.len: a row's bytes
        try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(r.host.bytes.ptr + buf.piece(i).off + r.rows * p.len, cache.kv.ptr + p.off + r.rows * p.len, (upto - r.rows) * p.len, e.stream.handle), "cuMemcpyDtoHAsync");
    }
    try e.stream.synchronize();
    r.rows = upto;
}

/// A bare state's rows reach the host, appended to its cache's buffer (a new one when that buffer went meanwhile).
pub fn stash(e: *Engine, copy: *Copy) !void {
    if (!bare(copy)) return;
    const cache = copy.home orelse return error.KeptLost;
    const old = cache.kept.rows;
    const fresh = old == null or old.?.cap < copy.at;
    const r = if (!fresh) old.? else blk: {
        const want = @min(cache.cap, std.mem.alignForward(usize, copy.at + copy.at / 4 + 4096, 4096));
        const host = (if (budget) |s| s.takeAtLeast(rowBytes(e, copy.at)) else null) orelse try cuda.HostBuffer.alloc(e.d, rowBytes(e, want));
        const r = e.gpa.create(Rows) catch |err| {
            var h = host;
            h.free();
            return err;
        };
        r.* = .{ .host = host, .cap = @min(cache.cap, host.bytes.len / rowBytes(e, 1)) };
        break :blk r;
    };
    fill(e, r, cache, copy.at) catch |err| {
        e.stream.synchronize() catch {};
        done(e, r, false);
        return err;
    };
    if (fresh) {
        detach(e, cache);
        r.owner = cache;
        cache.kept.rows = r;
    }
    copy.rows = r;
    r.refs += 1;
}

/// The cache's rows from `at` on are about to be rewritten: the states kept past it leave, bare ones to the host first.
pub fn vacate(e: *Engine, cache: *Cache, at: usize) void {
    if (!on()) return;
    // the longest bare state first: one append then holds every shorter one's rows
    var longest: ?*Copy = null;
    var next = cache.kept.states;
    while (next) |c| : (next = c.next) if (c.at > at and bare(c) and (longest == null or c.at > longest.?.at)) {
        longest = c;
    };
    if (longest) |c| stash(e, c) catch {};
    var p = &cache.kept.states;
    while (p.*) |c| {
        if (c.at <= at) {
            p = &c.next;
            continue;
        }
        // bare and homeless is lost: a restore refuses it
        stash(e, c) catch |err| std.log.warn("qwen3_5: a kept state at {d} rows is lost: its rows could not reach the host ({s})", .{ c.at, @errorName(err) });
        p.* = c.next;
        c.home = null;
    }
    if (cache.kept.rows) |r| if (r.rows > at) detach(e, cache);
    settle(e, cache);
}

/// Where piece `i` of a host-kept state lies: at `off` of its packed copy, or in its slot and its conversation's rows.
pub fn piece(e: *const Engine, c: *const Copy, i: usize, off: usize) [*]u8 {
    const r = c.rows orelse return c.host.bytes.ptr + off;
    return if (i == 0) c.host.bytes.ptr else r.host.bytes.ptr + r.layout(e, c.at).piece(i).off;
}

/// `out.len` bytes from `off` of a host-kept state's image: the recurrent state, then each piece's rows back to back.
pub fn read(e: *const Engine, c: *const Copy, off: usize, out: []u8) void {
    if (c.rows == null) return @memcpy(out, c.host.bytes[off..][0..out.len]);
    const l = reuse.layoutOf(e, c.at);
    var got: usize = 0;
    var start: usize = 0;
    for (0..l.count()) |i| {
        const len = l.piece(i).len;
        if (off + got < start + len) {
            const from = off + got - start;
            const n = @min(len - from, out.len - got);
            @memcpy(out[got..][0..n], (piece(e, c, i, start) + from)[0..n]);
            got += n;
        }
        start += len;
        if (got == out.len) break;
    }
}

/// TF_QWEN_LAZY_SAVE_VERIFY=1: every save also reaches the host, and a restore that copied no rows is compared with it.
pub fn saved(e: *Engine, copy: *Copy) void {
    if (flag(1)) stash(e, copy) catch {};
}

pub fn verify(e: *Engine, cache: *const Cache, copy: *const Copy) void {
    if (!flag(1)) return;
    const bad = differing(e, cache, copy) catch return;
    if (bad != 0) std.log.err("VERIFY: qwen3_5 lazy save: {d} pieces of a state at {d} rows differ between the cache and the host", .{ bad, copy.at });
}

/// The pieces whose first `copy.at` rows in `cache` are not the bytes the state's buffer holds.
fn differing(e: *Engine, cache: *const Cache, copy: *const Copy) !usize {
    const r = copy.rows orelse return 0;
    var now: Rows = .{ .host = undefined, .cap = copy.at };
    now.host = try cuda.HostBuffer.alloc(e.d, now.layout(e, 0).kvBytes());
    defer now.host.free();
    try fill(e, &now, cache, copy.at);
    const a = now.layout(e, copy.at);
    const b = r.layout(e, copy.at);
    var bad: usize = 0;
    for (1..a.count()) |i| bad += @intFromBool(!std.mem.eql(u8, (now.host.bytes.ptr + a.piece(i).off)[0..a.piece(i).len], (r.host.bytes.ptr + b.piece(i).off)[0..b.piece(i).len]));
    return bad;
}

/// A driver whose "device" pointers are host memory: copies really copy, and the bytes each way are counted.
const Fake = struct {
    var down: usize = 0; // device to host
    var up: usize = 0;
    var pinned: usize = 0; // host buffers allocated, and freed
    var freed: usize = 0;

    fn hostAlloc(p: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        p.* = std.c.malloc(@max(len, 1)) orelse return cuda.abi.error_not_ready;
        pinned += 1;
        return cuda.abi.success;
    }
    fn freeHost(p: ?*anyopaque) callconv(.c) cuda.abi.Result {
        std.c.free(p);
        freed += 1;
        return cuda.abi.success;
    }

    /// A driver over these functions.
    fn driver() cuda.Driver {
        var api: cuda.abi.Api = undefined;
        api.cuMemHostAlloc = hostAlloc;
        api.cuMemFreeHost = freeHost;
        api.cuMemcpyDtoHAsync_v2 = dtoh;
        api.cuMemcpyHtoDAsync_v2 = htod;
        api.cuStreamSynchronize = sync;
        return .{ .lib = undefined, .api = api };
    }

    /// An engine of the 27B's attention pattern in 8 layers on `d`.
    fn engine(d: *const cuda.Driver) Engine {
        var e: Engine = undefined;
        e.kit = null;
        e.gpa = std.testing.allocator;
        e.d = d;
        e.g = undefined;
        e.g.loop = null;
        e.g.hidden = 5120;
        e.g.k_heads = 16;
        e.g.v_heads = 48;
        e.g.q_heads = 32;
        e.g.kv_heads = 4;
        e.g.layers = 8;
        e.g.first = 0; // one engine, not a pipeline stage
        e.g.whole = 0;
        @memset(&e.g.linear, false);
        for (0..8) |i| e.g.linear[i] = i % 4 != 3;
        e.stream = .{ .d = d, .handle = null };
        if (comptime @hasField(Engine, "kv8")) e.kv8 = true;
        return e;
    }

    /// A budgeted spare list holding one buffer of `rows` rows of every piece.
    fn spare(e: *const Engine, rows: usize) !spares.Spares {
        var s: spares.Spares = .{};
        s.give(try cuda.HostBuffer.alloc(e.d, rowBytes(e, rows)));
        return s;
    }
    fn dtoh(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        down += n;
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
        return cuda.abi.success;
    }
    fn htod(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        up += n;
        @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return cuda.abi.success;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }

    /// A cache of 64 rows over its own memory, filled from `rng`.
    fn cache(a: std.mem.Allocator, d: *const cuda.Driver, e: *const Engine, rng: std.Random) !Cache {
        const l: Layout = .{ .g = e.g, .format = reuse.formatOf(e), .cap = 64, .at = 0 };
        const kv = try a.alloc(u8, l.kvBytes());
        const state = try a.alloc(u8, e.g.stateBytes());
        rng.bytes(kv);
        rng.bytes(state);
        var c: Cache = undefined;
        c.kept = .{};
        c.cap = 64;
        c.last = null;
        c.pend = 0;
        c.delta = 3;
        c.paged = null;
        c.kv = .{ .d = d, .ptr = @intFromPtr(kv.ptr), .len = kv.len };
        c.state = .{ .d = d, .ptr = @intFromPtr(state.ptr), .len = state.len };
        c.pieces = null; // one block: the walk reads it too
        return c;
    }
    fn bytesOf(b: cuda.DeviceBuffer) []u8 {
        return @as([*]u8, @ptrFromInt(b.ptr))[0..b.len];
    }
};

test "Qwen lazy saves: a state kept in its cache has the eager copy's image and restores its bytes, here and elsewhere" {
    const t = std.testing;
    const d = Fake.driver();
    var e = Fake.engine(&d);
    defer flags = null;
    Fake.pinned = 0;
    Fake.freed = 0;
    var prng = std.Random.DefaultPrng.init(0x7135);
    const rng = prng.random();
    for ([_]bool{ false, true }) |fp8| {
        if (comptime @hasField(Engine, "kv8")) e.kv8 = fp8 else if (fp8) continue;
        const state_len = e.g.stateBytes();
        var cache = try Fake.cache(t.allocator, &d, &e, rng);
        defer t.allocator.free(Fake.bytesOf(cache.kv));
        defer t.allocator.free(Fake.bytesOf(cache.state));
        var other = try Fake.cache(t.allocator, &d, &e, rng);
        defer t.allocator.free(Fake.bytesOf(other.kv));
        defer t.allocator.free(Fake.bytesOf(other.state));
        const kv = Fake.bytesOf(cache.kv);
        var budgeted = try Fake.spare(&e, 64); // the conversation's buffer comes from the budgeted spares
        defer budgeted.deinit();
        // the same cache kept at 40 and at 50 rows, each time eagerly (the switch unset) and lazily
        var eager: [2]*Copy = undefined;
        var lazy: [2]*Copy = undefined;
        for ([_]usize{ 40, 50 }, 0..) |at, i| {
            cache.len = at;
            rng.bytes(Fake.bytesOf(cache.state)); // the pass since the last mark
            flags = .{ false, false };
            eager[i] = try reuse.saveCache(&e, &cache, at, &.{}, false, null);
            flags = .{ true, false };
            Fake.down = 0;
            lazy[i] = try reuse.saveCache(&e, &cache, at, &.{}, false, &budgeted);
            try t.expectEqual(state_len, Fake.down); // no row left the device
            try t.expect(bare(lazy[i]) and lazy[i].home == &cache and eager[i].home == null);
        }
        // back to 40 in the same cache: only the recurrent state comes up; the longer state's rows reach the host first
        Fake.up = 0;
        try reuse.restoreCache(&e, &cache, lazy[0], &.{});
        try t.expectEqual(state_len, Fake.up);
        try t.expectEqualSlices(u8, eager[0].host.bytes[0..state_len], Fake.bytesOf(cache.state));
        try t.expect(!bare(lazy[1]) and lazy[1].home == null and bare(lazy[0]) and lazy[0].home == &cache);
        try t.expectEqual(@as(usize, 0), try differing(&e, &cache, lazy[1])); // rows 40..49 are still the cache's
        rng.bytes(kv); // planted: the cache's rows change without a `vacate`
        try t.expect(try differing(&e, &cache, lazy[1]) > 0);
        // the longer state's image is the eager copy's, byte for byte, read in uneven pieces
        const image = try t.allocator.alloc(u8, @intCast(lazy[1].len));
        defer t.allocator.free(image);
        var o: usize = 0;
        while (o < image.len) : (o += 1000) read(&e, lazy[1], o, image[o..@min(o + 1000, image.len)]);
        try t.expectEqualSlices(u8, eager[1].host.bytes[0..image.len], image);
        // and it restores into another cache as the eager copy does
        var twin = try Fake.cache(t.allocator, &d, &e, rng);
        defer t.allocator.free(Fake.bytesOf(twin.kv));
        defer t.allocator.free(Fake.bytesOf(twin.state));
        try reuse.restoreCache(&e, &other, lazy[1], &.{});
        flags = .{ false, false };
        try reuse.restoreCache(&e, &twin, eager[1], &.{});
        flags = .{ true, false };
        const l: Layout = .{ .g = e.g, .format = reuse.formatOf(&e), .cap = 64, .at = 50 };
        for (0..l.count()) |i| {
            const p = l.piece(i);
            const a = if (p.kv) Fake.bytesOf(other.kv) else Fake.bytesOf(other.state);
            const b = if (p.kv) Fake.bytesOf(twin.kv) else Fake.bytesOf(twin.state);
            try t.expectEqualSlices(u8, b[p.off..][0..p.len], a[p.off..][0..p.len]);
        }
        try t.expect(lazy[1].home == &other and other.kept.rows == lazy[1].rows); // its buffer follows the cache again
        // every state dropped and both caches vacated: no buffer is left to a cache or a state
        for (eager) |c| reuse.dropCopy(&e, c);
        for (lazy) |c| reuse.dropCopy(&e, c);
        vacate(&e, &cache, 0);
        vacate(&e, &other, 0);
        try t.expect(cache.kept.states == null and cache.kept.rows == null and other.kept.states == null and other.kept.rows == null);
    }
    slots.deinit();
    try t.expectEqual(Fake.pinned, Fake.freed); // every pinned buffer freed: none left outside the budget
}

test "Qwen lazy saves: a save leaves its rows only where a buffer has room, else it copies them as today into one" {
    const t = std.testing;
    const d = Fake.driver();
    var e = Fake.engine(&d);
    defer flags = null;
    flags = .{ true, false };
    var prng = std.Random.DefaultPrng.init(0x5737);
    const rng = prng.random();
    var cache = try Fake.cache(t.allocator, &d, &e, rng);
    defer t.allocator.free(Fake.bytesOf(cache.kv));
    defer t.allocator.free(Fake.bytesOf(cache.state));
    var spare_cache = try Fake.cache(t.allocator, &d, &e, rng);
    defer t.allocator.free(Fake.bytesOf(spare_cache.kv));
    defer t.allocator.free(Fake.bytesOf(spare_cache.state));
    const state_len = e.g.stateBytes();
    Fake.pinned = 0;
    Fake.freed = 0;
    // no spare and no buffer: every row is copied down, as with the switch unset, into a buffer the cache keeps
    var none: spares.Spares = .{};
    cache.len = 30;
    Fake.down = 0;
    const first = try reuse.saveCache(&e, &cache, 30, &.{}, false, &none);
    try t.expect(!bare(first) and first.rows != null and first.rows == cache.kept.rows and first.home == &cache);
    try t.expectEqual(@as(usize, @intCast(first.len)), Fake.down);
    try t.expectEqual(@as(usize, 2), Fake.pinned); // its slot and the buffer
    // the next save in that cache has room: only the recurrent state leaves the device, and only a slot is pinned
    cache.len = 40;
    Fake.down = 0;
    const second = try reuse.saveCache(&e, &cache, 40, &.{}, false, &none);
    try t.expect(bare(second) and second.home == &cache);
    try t.expectEqual(state_len, Fake.down);
    try t.expectEqual(@as(usize, 3), Fake.pinned);
    // another cache with a budgeted spare that holds 40 rows: the save takes it as that cache's buffer
    var budgeted = try Fake.spare(&e, 40);
    defer budgeted.deinit();
    spare_cache.len = 40;
    Fake.down = 0;
    const pinned = Fake.pinned;
    const third = try reuse.saveCache(&e, &spare_cache, 40, &.{}, false, &budgeted);
    try t.expect(bare(third) and third.home == &spare_cache and budgeted.n == 0 and spare_cache.kept.rows != null);
    try t.expectEqual(state_len, Fake.down);
    try t.expectEqual(pinned + 1, Fake.pinned); // the slot; no buffer for the rows
    for ([_]*Copy{ first, second, third }) |c| reuse.dropCopy(&e, c);
    try t.expect(cache.kept.rows == null and cache.kept.states == null and spare_cache.kept.rows == null);
    slots.deinit();
    none.deinit();
    budgeted.deinit();
    try t.expectEqual(Fake.pinned, Fake.freed);
}

test "Qwen lazy saves: a conversation's buffer is freed with the last state that reads it" {
    const t = std.testing;
    const d = Fake.driver();
    var e = Fake.engine(&d);
    defer flags = null;
    flags = .{ true, false };
    var prng = std.Random.DefaultPrng.init(0x1729);
    const rng = prng.random();
    var cache = try Fake.cache(t.allocator, &d, &e, rng);
    defer t.allocator.free(Fake.bytesOf(cache.kv));
    defer t.allocator.free(Fake.bytesOf(cache.state));
    Fake.pinned = 0;
    Fake.freed = 0;
    var budgeted = try Fake.spare(&e, 64);
    defer budgeted.deinit();
    // the cache still follows the buffer: a reader (the disk tier) put the rows there, then the state goes
    cache.len = 40;
    const a = try reuse.saveCache(&e, &cache, 40, &.{}, false, &budgeted);
    try stash(&e, a);
    const r = cache.kept.rows.?;
    try t.expect(a.rows == r and r.owner == &cache and r.refs == 1);
    var freed = Fake.freed;
    reuse.dropCopy(&e, a);
    try t.expect(cache.kept.rows == null);
    try t.expectEqual(freed + 1, Fake.freed); // the buffer, not kept aside
    // a pass from row 0 put two states' rows on the host and left the buffer: the last of them frees it
    var c40: *Copy = undefined;
    var c50: *Copy = undefined;
    budgeted.give(try cuda.HostBuffer.alloc(e.d, rowBytes(&e, 64)));
    cache.len = 40;
    c40 = try reuse.saveCache(&e, &cache, 40, &.{}, false, &budgeted);
    cache.len = 50;
    c50 = try reuse.saveCache(&e, &cache, 50, &.{}, false, &budgeted);
    vacate(&e, &cache, 0);
    try t.expect(cache.kept.rows == null and c40.rows != null and c40.rows == c50.rows and c50.rows.?.owner == null);
    freed = Fake.freed;
    reuse.dropCopy(&e, c50);
    try t.expectEqual(freed, Fake.freed); // c40 still reads it
    reuse.dropCopy(&e, c40);
    try t.expectEqual(freed + 1, Fake.freed);
    slots.deinit();
    budgeted.deinit();
    try t.expectEqual(Fake.pinned, Fake.freed);
}
