//! Qwen3.5 CUDA kept states whose key/value rows stay in the cache that wrote them (TF_QWEN_LAZY_SAVE=1).
//! A save then copies only the recurrent state, and a restore into the same cache copies only that back. The rows
//! reach the host once, in a buffer the conversation's states share, when the cache is about to rewrite them or a
//! reader (the disk tier) needs them. A cache's rows below `len` change only after `len` is lowered, by a restore or
//! by a pass from an earlier row, and both call `vacate` first.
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
    live: bool = true, // its cache still holds exactly these rows: the buffer grows from it

    fn layout(r: *const Rows, e: *const Engine, at: usize) Layout {
        return .{ .g = e.g, .format = reuse.formatOf(e), .cap = r.cap, .at = at };
    }
};

/// What a cache keeps for its states: those whose rows 0..at it still holds, and the host buffer that follows it.
pub const Kept = struct { states: ?*Copy = null, rows: ?*Rows = null };

/// Recurrent-state buffers and row buffers between uses, outside the prompt cache's budgeted spares.
pub var slots: spares.Spares = .{};
var buffers: spares.Spares = .{};

var flags: ?[2]bool = null;

fn flag(i: usize) bool {
    if (flags == null) {
        var f: [2]bool = undefined;
        for ([_][*:0]const u8{ "TF_QWEN_LAZY_SAVE", "TF_QWEN_LAZY_SAVE_VERIFY" }, &f) |name, *v|
            v.* = if (std.c.getenv(name)) |x| std.mem.eql(u8, std.mem.span(x), "1") else false;
        flags = f;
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

/// A buffer nothing reads and no cache follows goes back to the pool.
fn done(e: *const Engine, r: *Rows) void {
    if (r.refs > 0 or r.live) return;
    buffers.give(r.host);
    e.gpa.destroy(r);
}

fn detach(e: *const Engine, cache: *Cache) void {
    const r = cache.kept.rows orelse return;
    cache.kept.rows = null;
    r.live = false;
    done(e, r);
}

/// A dropped state leaves its cache and its buffer.
pub fn forget(e: *const Engine, copy: *Copy) void {
    unlodge(copy);
    const r = copy.rows orelse return;
    copy.rows = null;
    r.refs -= 1;
    done(e, r);
}

/// After a restore `cache` holds exactly the state's rows: the state lodges, and a buffer that ends there follows it.
pub fn adopt(copy: *Copy, cache: *Cache) void {
    lodge(copy, cache);
    if (copy.rows) |r| if (!r.live and r.rows == copy.at and cache.kept.rows == null) {
        r.live = true;
        cache.kept.rows = r;
    };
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

/// A bare state's rows reach the host: appended to its cache's buffer, or to a new one a quarter longer when that is
/// too short (the next turns then only append).
pub fn stash(e: *Engine, copy: *Copy) !void {
    if (!bare(copy)) return;
    const cache = copy.home orelse return error.KeptLost;
    const old = cache.kept.rows;
    const fresh = old == null or old.?.cap < copy.at;
    const r = if (!fresh) old.? else blk: {
        const row = (Layout{ .g = e.g, .format = reuse.formatOf(e), .cap = 1, .at = 0 }).kvBytes();
        const want = @min(cache.cap, std.mem.alignForward(usize, copy.at + copy.at / 4 + 4096, 4096));
        const r = try e.gpa.create(Rows);
        errdefer e.gpa.destroy(r);
        r.* = .{ .host = try buffers.take(e.d, want * row), .cap = undefined, .live = false };
        r.cap = @min(cache.cap, r.host.bytes.len / row); // a spare may be longer than asked
        break :blk r;
    };
    fill(e, r, cache, copy.at) catch |err| {
        e.stream.synchronize() catch {};
        done(e, r);
        return err;
    };
    if (fresh) {
        detach(e, cache);
        r.live = true;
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
}

/// Where piece `i` of a host-kept state lies: at `off` of its packed copy, or in its slot and its conversation's buffer.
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

/// TF_QWEN_LAZY_SAVE_VERIFY=1: every save also reaches the host (`saved`), and a restore that copied no rows compares
/// the cache's with the host's; pieces that differ are logged as VERIFY.
pub fn saved(e: *Engine, copy: *Copy) void {
    if (flag(1)) stash(e, copy) catch {};
}

pub fn verify(e: *Engine, cache: *const Cache, copy: *const Copy) void {
    const r = copy.rows orelse return;
    if (!flag(1)) return;
    var now: Rows = .{ .host = undefined, .cap = copy.at };
    now.host = cuda.HostBuffer.alloc(e.d, now.layout(e, 0).kvBytes()) catch return;
    defer now.host.free();
    fill(e, &now, cache, copy.at) catch return;
    const a = now.layout(e, copy.at);
    const b = r.layout(e, copy.at);
    var bad: usize = 0;
    for (1..a.count()) |i| bad += @intFromBool(!std.mem.eql(u8, (now.host.bytes.ptr + a.piece(i).off)[0..a.piece(i).len], (r.host.bytes.ptr + b.piece(i).off)[0..b.piece(i).len]));
    if (bad != 0) std.log.err("VERIFY: qwen3_5 lazy save: {d} of {d} pieces of a state at {d} rows differ between the cache and the host", .{ bad, a.count() - 1, copy.at });
}
