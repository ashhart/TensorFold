//! Kept prompt states on the host: a slot's regions up to its rows, its ids and DSpark taps, restored into any slot.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const kv = @import("kv.zig");

/// One kept state: the slot after `ids` (every row run), and the choice's logits when it ended a prompt.
pub const Entry = struct {
    ids: []u32,
    /// each region's window, pool rows, index key rows and carry, in layer order
    bytes: []u8,
    /// the taps ring: position p's row at p % ring rows
    taps: []u16,
    logits: ?[]f32,
    tick: u64 = 0,
    replay: bool = false,

    fn size(e: *const Entry) u64 {
        return e.ids.len * 4 + e.bytes.len + e.taps.len * 2 + if (e.logits) |l| l.len * 4 else 0;
    }

    fn free(e: *Entry, a: std.mem.Allocator) void {
        a.free(e.ids);
        a.free(e.bytes);
        a.free(e.taps);
        if (e.logits) |l| a.free(l);
        a.destroy(e);
    }
};

/// The pool and key rows a state of `len` positions has written at a KV source (and the row it may be filling).
pub fn poolRowsOf(c: *const Config, slot: *const kv.Slot, layer: u32, len: u64) usize {
    const ratio = c.compressRatio(layer);
    if (!slot.regions[layer].owned) return @intCast(std.math.divCeil(u64, @min(len, slot.limit), ratio) catch unreachable);
    return @min(kv.poolRows(c, layer, slot.limit), @as(usize, @intCast(len / ratio)) + 1);
}

/// Every region's bytes a state of `len` positions reads, as (buffer, bytes) runs in order.
fn runs(c: *const Config, slot: *const kv.Slot, len: u64, out: *[4 * 64]Run) []Run {
    var n: usize = 0;
    for (slot.regions, 0..) |r, l| {
        out[n] = .{ .buf = r.window, .off = 0, .len = r.window.length() };
        n += 1;
        if (r.pool) |p| {
            const rows = poolRowsOf(c, slot, @intCast(l), len);
            out[n] = .{ .buf = p, .off = r.pool_off, .len = rows * c.head_dim * 2 };
            out[n + 1] = .{ .buf = r.keys.?, .off = r.keys_off, .len = rows * kv.index_key_bytes };
            n += 2;
        }
        if (r.carry) |k| {
            out[n] = .{ .buf = k, .off = 0, .len = k.length() };
            n += 1;
        }
    }
    return out[0..n];
}

const Run = struct {
    buf: mtl.Buffer,
    off: usize,
    len: usize,

    fn bytes(r: Run) []u8 {
        return r.buf.contents()[r.off..][0..r.len];
    }
};

/// One run restored: the entry's bytes, then zeroes to the end of `dst` (the run at the old high, if longer).
fn restoreRun(dst: []u8, src: []const u8) void {
    @memcpy(dst[0..src.len], src);
    @memset(dst[src.len..], 0);
}

/// Zeroes what a state of up to `high` positions may have written: a reused slot reads as a new one.
pub fn clear(c: *const Config, slot: *const kv.Slot, high: u64) void {
    var buf: [4 * 64]Run = undefined;
    for (runs(c, slot, high, &buf)) |r| @memset(r.bytes(), 0);
    for (slot.regions) |*r| kv.resetCarry(r, c);
}

/// The bytes `clear` zeroes for a state of up to `high` positions.
pub fn clearedBytes(c: *const Config, slot: *const kv.Slot, high: u64) u64 {
    var buf: [4 * 64]Run = undefined;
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
        var buf: [4 * 64]Run = undefined;
        const rs = runs(c, slot, ids.len, &buf);
        var total: usize = 0;
        for (rs) |r| total += r.len;
        const size = ids.len * 4 + total + ring.len * 2 + if (logits) |l| l.len * 4 else 0;
        if (size > st.cap) return;
        while (st.held + size > st.cap) st.evict();
        const e = try st.a.create(Entry);
        errdefer st.a.destroy(e);
        e.* = .{ .ids = try st.a.dupe(u32, ids), .bytes = undefined, .taps = undefined, .logits = null, .tick = st.tick, .replay = replay };
        errdefer st.a.free(e.ids);
        e.bytes = try st.a.alloc(u8, total);
        errdefer st.a.free(e.bytes);
        var at: usize = 0;
        for (rs) |r| {
            @memcpy(e.bytes[at..][0..r.len], r.bytes());
            at += r.len;
        }
        e.taps = try st.a.dupe(u16, ring);
        errdefer st.a.free(e.taps);
        if (logits) |l| e.logits = try st.a.dupe(f32, l);
        try st.entries.append(st.a, e);
        st.held += e.size();
    }

    /// The entry's state into `slot` (zeroing only the un-overwritten tail up to `high`) and its taps into `ring`.
    pub fn restore(_: *const Store, c: *const Config, e: *const Entry, slot: *const kv.Slot, high: u64, ring: []u16) void {
        var ebuf: [4 * 64]Run = undefined;
        var hbuf: [4 * 64]Run = undefined;
        const ers = runs(c, slot, e.ids.len, &ebuf);
        const hrs = runs(c, slot, high, &hbuf);
        std.debug.assert(ers.len == hrs.len);
        var at: usize = 0;
        for (ers, hrs) |er, hr| {
            restoreRun((if (hr.len > er.len) hr else er).bytes(), e.bytes[at..][0..er.len]);
            at += er.len;
        }
        @memcpy(ring, e.taps);
    }

    fn evict(st: *Store) void {
        var old: usize = 0;
        for (st.entries.items, 0..) |e, i| if (e.tick < st.entries.items[old].tick) {
            old = i;
        };
        const e = st.entries.swapRemove(old);
        st.held -= e.size();
        e.free(st.a);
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
        restoreRun(got[off..][0..@max(elen, hlen)], src[0..elen]);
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
    restoreRun(&carry_got, &saved);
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
