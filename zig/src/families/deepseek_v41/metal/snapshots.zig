//! Kept prompt states on the host: a slot's regions up to its rows, its ids and DSpark taps, restored into any slot.
const std = @import("std");
const mtl = @import("metal");
const kv_copy = mtl.kv_copy;
const Config = @import("dsv41").config.Config;
const kv = @import("kv.zig");

/// One kept state: the slot after `ids` (every row run), and the choice's logits when it ended a prompt.
pub const Entry = struct {
    ids: []u32,
    /// each region's window, pool rows, index key rows and carry, in layer order
    bytes: []u8,
    /// backing capacity of `bytes` when recycled across evictions (0: `bytes.len`)
    alloc_len: usize = 0,
    /// the taps ring: position p's row at p % ring rows
    taps: []u16,
    logits: ?[]f32,
    tick: u64 = 0,
    replay: bool = false,

    fn backing(e: *const Entry) []u8 {
        return e.bytes.ptr[0..if (e.alloc_len > 0) e.alloc_len else e.bytes.len];
    }

    fn size(e: *const Entry) u64 {
        const cap = if (e.alloc_len > 0) e.alloc_len else e.bytes.len;
        return e.ids.len * 4 + cap + e.taps.len * 2 + if (e.logits) |l| l.len * 4 else 0;
    }

    fn free(e: *Entry, a: std.mem.Allocator) void {
        a.free(e.ids);
        a.free(e.backing());
        a.free(e.taps);
        if (e.logits) |l| a.free(l);
        a.destroy(e);
    }

    fn freeKeepingBytes(e: *Entry, a: std.mem.Allocator) []u8 {
        const buf = e.backing();
        a.free(e.ids);
        a.free(e.taps);
        if (e.logits) |l| a.free(l);
        a.destroy(e);
        return buf;
    }
};

/// The pool and key rows a state of `len` positions has written at a KV source (and the row it may be filling).
pub fn poolRowsOf(c: *const Config, slot: *const kv.Slot, layer: u32, len: u64) usize {
    const ratio = c.compressRatio(layer);
    if (!slot.regions[layer].owned) return @intCast(std.math.divCeil(u64, @min(len, slot.limit), ratio) catch unreachable);
    return @min(kv.poolRows(c, layer, slot.limit), @as(usize, @intCast(len / ratio)) + 1);
}

/// Every region's bytes a state of `len` positions reads, as byte runs in layer order.
fn runs(c: *const Config, slot: *const kv.Slot, len: u64, out: *[4 * 64]kv_copy.Run) []kv_copy.Run {
    var n: usize = 0;
    for (slot.regions, 0..) |r, l| {
        out[n] = .{ .ptr = r.window.contents(), .len = r.window.length() };
        n += 1;
        if (r.pool) |p| {
            const rows = poolRowsOf(c, slot, @intCast(l), len);
            out[n] = .{ .ptr = p.contents() + r.pool_off, .len = rows * c.head_dim * 2 };
            out[n + 1] = .{ .ptr = r.keys.?.contents() + r.keys_off, .len = rows * kv.index_key_bytes };
            n += 2;
        }
        if (r.carry) |k| {
            out[n] = .{ .ptr = k.contents(), .len = k.length() };
            n += 1;
        }
    }
    return out[0..n];
}

/// Zeroes what a state of up to `high` positions may have written: a reused slot reads as a new one.
pub fn clear(c: *const Config, slot: *const kv.Slot, high: u64) void {
    var buf: [4 * 64]kv_copy.Run = undefined;
    kv_copy.clearRuns(runs(c, slot, high, &buf));
    for (slot.regions) |*r| kv.resetCarry(r, c);
}

/// Zeroes only pool and key rows past `keep_len` up to `high` for zero-copy in-place slot reuse.
pub fn clearTail(c: *const Config, slot: *const kv.Slot, keep_len: u64, high: u64) void {
    if (high <= keep_len) return;
    var ebuf: [4 * 64]kv_copy.Run = undefined;
    var hbuf: [4 * 64]kv_copy.Run = undefined;
    kv_copy.clearTail(runs(c, slot, keep_len, &ebuf), runs(c, slot, high, &hbuf));
}

/// The bytes `clear` zeroes for a state of up to `high` positions.
pub fn clearedBytes(c: *const Config, slot: *const kv.Slot, high: u64) u64 {
    var buf: [4 * 64]kv_copy.Run = undefined;
    var n: u64 = 0;
    for (runs(c, slot, high, &buf)) |r| n += r.len;
    return n;
}

pub const Store = struct {
    a: std.mem.Allocator,
    /// bytes the entries may hold (0: no prompt cache)
    cap: u64,
    held: u64 = 0,
    tick: u64 = 0,
    entries: std.ArrayList(*Entry) = .empty,

    pub fn deinit(st: *Store) void {
        for (st.entries.items) |e| e.free(st.a);
        st.entries.deinit(st.a);
    }

    pub fn on(st: *const Store) bool {
        return st.cap > 0;
    }

    /// The longest entry matching `replay` that starts `ids`: shorter than them, or as long with logits.
    pub fn best(st: *Store, ids: []const u32, replay: bool) ?*Entry {
        var out: ?*Entry = null;
        for (st.entries.items) |e| {
            if (e.replay != replay) continue;
            const n = e.ids.len;
            if (n > ids.len) continue;
            if (out) |cur| if (n <= cur.ids.len) continue;
            if (n == ids.len and e.logits == null) continue;
            if (n > 0 and (e.ids[n - 1] != ids[n - 1] or e.ids[0] != ids[0])) continue;
            if (!std.mem.eql(u32, e.ids, ids[0..n])) continue;
            out = e;
        }
        if (out) |e| {
            st.tick += 1;
            e.tick = st.tick;
        }
        return out;
    }

    /// The slot's state after `ids` kept (the oldest entries make room); one entry a distinct `(ids, replay)`.
    pub fn save(st: *Store, c: *const Config, slot: *const kv.Slot, ids: []const u32, ring: []const u16, logits: ?[]const f32, replay: bool) !void {
        if (!st.on() or ids.len == 0) return;
        st.tick += 1;
        for (st.entries.items) |e| if (e.replay == replay and std.mem.eql(u32, e.ids, ids)) {
            e.tick = st.tick;
            if (e.logits != null or logits == null) return;
            const add_bytes: u64 = logits.?.len * 4;
            if (e.size() + add_bytes > st.cap) return;
            while (st.held + add_bytes > st.cap and st.entries.items.len > 1) st.evict();
            if (st.held + add_bytes > st.cap) return;
            e.logits = try st.a.dupe(f32, logits.?);
            st.held += add_bytes;
            return;
        };
        var buf: [4 * 64]kv_copy.Run = undefined;
        const rs = runs(c, slot, ids.len, &buf);
        var total: usize = 0;
        for (rs) |r| total += r.len;
        const meta = ids.len * 4 + ring.len * 2 + if (logits) |l| l.len * 4 else 0;
        if (meta + total > st.cap) return;
        const max_reuse = kv_copy.reuseMax(total, @intCast(st.cap - meta));
        var reused: ?[]u8 = null;
        errdefer if (reused) |b| st.a.free(b);
        while (st.entries.items.len > 0 and st.held + meta + (if (reused) |b| b.len else total) > st.cap) {
            if (st.evictMaybe(if (reused == null) total else 0, max_reuse)) |b| reused = b;
        }
        if (reused) |b| if (st.held + meta + b.len > st.cap) {
            st.a.free(b);
            reused = null;
        };
        const e = try st.a.create(Entry);
        errdefer st.a.destroy(e);
        e.* = .{ .ids = try st.a.dupe(u32, ids), .bytes = undefined, .taps = undefined, .logits = null, .tick = st.tick, .replay = replay };
        errdefer st.a.free(e.ids);
        const raw = reused orelse try st.a.alloc(u8, total);
        reused = null;
        e.bytes = raw[0..total];
        e.alloc_len = raw.len;
        errdefer st.a.free(e.backing());
        kv_copy.saveRuns(rs, e.bytes);
        e.taps = try st.a.dupe(u16, ring);
        errdefer st.a.free(e.taps);
        if (logits) |l| e.logits = try st.a.dupe(f32, l);
        try st.entries.append(st.a, e);
        st.held += e.size();
    }

    /// The entry's state into `slot` (zeroing only the un-overwritten tail up to `high`) and its taps into `ring`.
    pub fn restore(_: *const Store, c: *const Config, e: *const Entry, slot: *const kv.Slot, high: u64, ring: []u16) void {
        var ebuf: [4 * 64]kv_copy.Run = undefined;
        var hbuf: [4 * 64]kv_copy.Run = undefined;
        const ers = runs(c, slot, e.ids.len, &ebuf);
        const hrs = runs(c, slot, high, &hbuf);
        std.debug.assert(ers.len == hrs.len);
        kv_copy.restoreRuns(ers, hrs, e.bytes);
        @memcpy(ring, e.taps);
    }

    fn evict(st: *Store) void {
        _ = st.evictMaybe(0, 0);
    }

    fn evictMaybe(st: *Store, want_min: usize, want_max: usize) ?[]u8 {
        var old: usize = 0;
        for (st.entries.items, 0..) |e, i| if (e.tick < st.entries.items[old].tick) {
            old = i;
        };
        const e = st.entries.swapRemove(old);
        st.held -= e.size();
        return kv_copy.evictMaybe(st.a, e.freeKeepingBytes(st.a), want_min, want_max);
    }
};

/// The full clear's restore of one run: zeroes up to the run's length at `high`, then the entry's bytes over it.
fn clearThenCopy(base: []u8, high_len: usize, src: []const u8) void {
    @memset(base[0..high_len], 0);
    @memcpy(base[0..src.len], src);
}

test "snapshots restore: every run's bytes are clear-then-copy's for every entry and high length, the carry's too" {
    var src: [48]u8 = undefined;
    for (&src, 0..) |*b, i| b.* = @intCast(0x40 + i);
    for ([_]usize{ 0, 5 }) |off| for (0..src.len + 1) |elen| for (0..src.len + 1) |hlen| {
        var want: [64]u8 = @splat(0xA5);
        var got: [64]u8 = @splat(0xA5);
        clearThenCopy(want[off..], hlen, src[0..elen]);
        const er = [_]kv_copy.Run{.{ .ptr = got[off..].ptr, .len = elen }};
        const hr = [_]kv_copy.Run{.{ .ptr = got[off..].ptr, .len = hlen }};
        kv_copy.restoreRuns(&er, &hr, src[0..elen]);
        try std.testing.expectEqualSlices(u8, &want, &got);
    };
    // the carry's run is its whole buffer at any length: resetCarry's zeroes and -inf scores are all overwritten
    var carry_want: [4 * 8 * 4]u8 = undefined;
    const reset = std.mem.bytesAsSlice(f32, &carry_want);
    @memset(reset[0..16], 0);
    @memset(reset[16..], -std.math.inf(f32));
    var carry_got: [carry_want.len]u8 = @splat(0x5A);
    const saved: [carry_want.len]u8 = @splat(0x37);
    clearThenCopy(&carry_want, carry_want.len, &saved);
    const cr = [_]kv_copy.Run{kv_copy.Run.fromSlice(&carry_got)};
    kv_copy.restoreRuns(&cr, &cr, &saved);
    try std.testing.expectEqualSlices(u8, &carry_want, &carry_got);
}

test "snapshots restore: a planted copy with no tail zeroes is caught" {
    const src: [8]u8 = @splat(0x11);
    var want: [16]u8 = @splat(0xA5);
    var planted: [16]u8 = @splat(0xA5);
    clearThenCopy(&want, 12, &src);
    @memcpy(planted[0..src.len], &src);
    try std.testing.expect(!std.mem.eql(u8, &want, &planted));
}

fn testEntry(a: std.mem.Allocator, ids: []const u32, bytes: usize, logits: usize, tick: u64) !*Entry {
    const e = try a.create(Entry);
    e.* = .{ .ids = try a.dupe(u32, ids), .bytes = try a.alloc(u8, bytes), .taps = try a.alloc(u16, 0), .logits = null, .tick = tick };
    if (logits > 0) e.logits = try a.alloc(f32, logits);
    return e;
}

/// The full compare's choice: the longest entry starting `ids`, shorter or as long with logits, first of a length.
fn bestBefore(entries: []const *Entry, ids: []const u32, replay: bool) ?*Entry {
    var out: ?*Entry = null;
    for (entries) |e| {
        if (e.replay != replay) continue;
        if (e.ids.len > ids.len or !std.mem.eql(u32, e.ids, ids[0..e.ids.len])) continue;
        if (e.ids.len == ids.len and e.logits == null) continue;
        if (out == null or e.ids.len > out.?.ids.len) out = e;
    }
    return out;
}

test "snapshots best: the early-out match picks the same entry as the full compare for every prompt" {
    const a = std.testing.allocator;
    var st: Store = .{ .a = a, .cap = 1 << 30 };
    defer st.deinit();
    var prng: std.Random.DefaultPrng = .init(0x5eed);
    const r = prng.random();
    var ids: [8]u32 = undefined;
    for (0..96) |_| {
        const n = r.uintLessThan(usize, ids.len + 1);
        for (ids[0..n]) |*v| v.* = r.uintLessThan(u32, 3);
        const e = try testEntry(a, ids[0..n], 4, if (r.boolean()) 2 else 0, 0);
        e.replay = r.uintLessThan(u32, 4) == 0;
        try st.entries.append(a, e);
        st.held += e.size();
    }
    for (0..4096) |_| {
        const n = r.uintLessThan(usize, ids.len + 1);
        for (ids[0..n]) |*v| v.* = r.uintLessThan(u32, 3);
        const replay = r.uintLessThan(u32, 4) == 0;
        const want = bestBefore(st.entries.items, ids[0..n], replay);
        try std.testing.expectEqual(want, st.best(ids[0..n], replay));
    }
}

fn heldOf(st: *const Store) u64 {
    var n: u64 = 0;
    for (st.entries.items) |e| n += e.size();
    return n;
}

test "snapshots save: logits for a kept prompt stay within the cap, evicting older entries, never the prompt's own" {
    const a = std.testing.allocator;
    var st: Store = .{ .a = a, .cap = 1000, .tick = 3 };
    defer st.deinit();
    for ([_]u32{ 1, 2, 3 }, 1..) |id, tick| {
        const e = try testEntry(a, &.{id}, 296, 0, tick);
        try st.entries.append(a, e);
        st.held += e.size();
    }
    const logits: [50]f32 = @splat(0.5);
    try st.save(undefined, undefined, &.{3}, &.{}, &logits, false);
    try std.testing.expectEqual(@as(usize, 2), st.entries.items.len);
    for (st.entries.items) |e| try std.testing.expect(e.ids[0] != 1);
    try std.testing.expect(st.best(&.{3}, false).?.logits != null);
    try std.testing.expectEqual(heldOf(&st), st.held);
    try std.testing.expect(st.held <= st.cap);
    // an entry that cannot hold its logits within the cap keeps none, and nothing is evicted for it
    var big: Store = .{ .a = a, .cap = 1000, .tick = 2 };
    defer big.deinit();
    for ([_]u32{ 7, 8 }, [_]usize{ 96, 896 }, 1..) |id, bytes, tick| {
        const e = try testEntry(a, &.{id}, bytes, 0, tick);
        try big.entries.append(a, e);
        big.held += e.size();
    }
    try big.save(undefined, undefined, &.{8}, &.{}, &logits, false);
    try std.testing.expectEqual(@as(usize, 2), big.entries.items.len);
    for (big.entries.items) |e| try std.testing.expect(e.logits == null);
    try std.testing.expectEqual(heldOf(&big), big.held);
}

test "snapshots evictMaybe: recycles fitting evicted backing and keeps held accounting exact" {
    const a = std.testing.allocator;
    var st: Store = .{ .a = a, .cap = 2000, .tick = 2 };
    defer st.deinit();
    const e1 = try testEntry(a, &.{10}, 512, 0, 1);
    const e1_ptr = e1.bytes.ptr;
    const e2 = try testEntry(a, &.{20}, 256, 0, 2);
    try st.entries.append(a, e1);
    try st.entries.append(a, e2);
    st.held = heldOf(&st);
    const reused = st.evictMaybe(480, kv_copy.reuseMax(480, 2000));
    try std.testing.expect(reused != null);
    try std.testing.expectEqual(e1_ptr, reused.?.ptr);
    try std.testing.expectEqual(@as(usize, 512), reused.?.len);
    try std.testing.expectEqual(heldOf(&st), st.held);
    // Re-attach recycled buffer to a smaller logical slice and verify backing() frees the full allocation cleanly.
    const e3 = try a.create(Entry);
    e3.* = .{ .ids = try a.dupe(u32, &.{30}), .bytes = reused.?[0..480], .alloc_len = reused.?.len, .taps = try a.alloc(u16, 0), .logits = null, .tick = 3 };
    try st.entries.append(a, e3);
    st.held += e3.size();
    try std.testing.expectEqual(heldOf(&st), st.held);
    try std.testing.expectEqual(@as(u64, 4 + 512), e3.size());
}
