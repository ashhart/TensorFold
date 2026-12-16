//! The cached keys a prefill row attends over under any chunk split: the record bytes `_fused` reads, in its order.
const std = @import("std");
const g = @import("handoff/geometry.zig");
const codec = @import("handoff/codec.zig");

pub const D = 512;
/// The release's SWA window (cfg.window): a row's window is max(lo, pos - 127) through pos.
pub const window: usize = 128;

/// One stored key: 448 e4m3 NoPE codes then 64 bf16 RoPE values, and a UE8M0 scale a 64-dim tile (byte 7 is 0).
pub const Record = struct {
    v: [g.cuda_values_bytes]u8,
    s: [g.cuda_scale_bytes]u8,

    pub fn eql(a: *const Record, b: *const Record) bool {
        return std.mem.eql(u8, &a.v, &b.v) and std.mem.eql(u8, &a.s, &b.s);
    }
};

/// The ring a segment of `n` rows stores into and attends over, as block_prefill's setRing and stageRows pick it.
pub const Ring = struct { staged: bool, rows: usize };

pub fn ringOf(n: usize, w: usize, prefill_rows: usize) Ring {
    const staged = n + w - 1 > 2 * w;
    return .{ .staged = staged, .rows = if (staged) std.math.ceilPowerOfTwoAssert(usize, prefill_rows + w - 1) else 2 * w };
}

/// Whether a ring of `rows` keeps every window of an `n`-row segment while the segment stores all its rows.
pub fn holds(n: usize, w: usize, rows: usize) bool {
    return n + w - 1 <= rows;
}

fn rne(y: f64) f64 {
    const f = @floor(y);
    const d = y - f;
    if (d > 0.5 or (d == 0.5 and @mod(f, 2) == 1)) return f + 1;
    return f;
}

/// The nearest e4m3fn code to x, ties to even, saturating at 448 (0x7E): never the NaN code.
pub fn e4m3Code(x: f64) u8 {
    const sign: u8 = if (x < 0 or (x == 0 and std.math.signbit(x))) 0x80 else 0;
    const a = @abs(x);
    if (std.math.isNan(x)) return 0x7F;
    if (a >= 448) return sign | 0x7E;
    if (a < 0x1p-6) return sign | @as(u8, @intFromFloat(rne(a * 0x1p9)));
    var e: i32 = std.math.ilogb(a);
    var m = rne((std.math.ldexp(a, -e) - 1) * 8);
    if (m == 8) {
        e += 1;
        m = 0;
    }
    const code: u8 = @intCast(((e + 7) << 3) | @as(i32, @intFromFloat(m)));
    return sign | @min(code, 0x7E);
}

/// The contract's reference store: a tile's scale 2^ceil(log2(amax / 448)), its codes, the RoPE dims' bf16 kept.
pub fn store(key: *const [D]u16) Record {
    var r: Record = .{ .v = undefined, .s = @splat(0) };
    for (0..g.cuda_tiles) |t| {
        var amax: f64 = 0;
        for (key[t * g.cuda_tile ..][0..g.cuda_tile]) |h| amax = @max(amax, @abs(@as(f64, codec.bf16ToF32(h))));
        const e: i32 = if (amax == 0) 0 else @intFromFloat(@ceil(std.math.log2(amax / 448)));
        const byte = std.math.clamp(127 + e, 1, 254);
        r.s[t] = @intCast(byte);
        for (t * g.cuda_tile..(t + 1) * g.cuda_tile) |d| r.v[d] = e4m3Code(std.math.ldexp(@as(f64, codec.bf16ToF32(key[d])), 127 - byte));
    }
    for (0..D - g.cuda_nope) |j| std.mem.writeInt(u16, r.v[g.cuda_nope + 2 * j ..][0..2], key[g.cuda_nope + j], .little);
    return r;
}

/// The model's planted faults: each breaks one rule a split-invariant prefill keeps.
pub const Fault = enum {
    none,
    /// a row reads its own segment's keys as the bf16 they were stored from, not as their records
    fresh_same_chunk,
    /// a segment's rows land at (pos - start) mod ring, not pos mod ring
    chunk_slot,
    /// a row's window stops at its segment's start
    chunk_window,
    /// every segment stores into the slot's 2 x window ring, staged or not
    slot_ring_only,
};

/// A prompt's keys and each row's attention inputs; `pool` holds the compressed rows a row's list names.
pub const Case = struct {
    keys: []const [D]u16,
    lo: []const i32,
    lists: []const []const i32,
    pool: []const Record,
    prefill_rows: usize,
};

/// Where a row's key came from, as it reaches the attention core.
pub const Key = union(enum) { record: Record, fresh: [D]u16 };

/// Each row's keys in `_fused`'s order: its list's non-negative entries, then max(lo, pos - 127) through pos.
pub const Sim = struct {
    gpa: std.mem.Allocator,
    case: Case,
    fault: Fault = .none,
    /// The slot's ring: positions mod 2 x window, the next segment's and decode's window after every segment.
    slot: []Record,

    pub fn init(gpa: std.mem.Allocator, case: Case, fault: Fault) !Sim {
        return .{ .gpa = gpa, .case = case, .fault = fault, .slot = try gpa.alloc(Record, 2 * window) };
    }

    pub fn deinit(s: *Sim) void {
        s.gpa.free(s.slot);
    }

    /// Runs the prompt as segments of `split`'s sizes; `visit(ctx, row, keys)` sees each row's keys in order.
    pub fn run(s: *Sim, split: []const usize, ctx: anytype, comptime visit: fn (@TypeOf(ctx), usize, []const Key) anyerror!void) !void {
        var keys: std.ArrayList(Key) = .empty;
        defer keys.deinit(s.gpa);
        var p0: usize = 0;
        for (split) |n| {
            if (n == 0 or n > s.case.prefill_rows) return error.SegmentTooLong;
            const ring = if (s.fault == .slot_ring_only) Ring{ .staged = false, .rows = 2 * window } else ringOf(n, window, s.case.prefill_rows);
            const buf = if (ring.staged) try s.gpa.alloc(Record, ring.rows) else s.slot;
            defer if (ring.staged) s.gpa.free(buf);
            // stage_rows: the window the segment's first rows need, copied byte for byte from the slot's ring
            if (ring.staged) for (p0 -| (window - 1)..p0) |q| {
                buf[q % ring.rows] = s.slot[q % s.slot.len];
            };
            for (p0..p0 + n) |p| buf[s.slotOf(p, p0, ring.rows)] = store(&s.case.keys[p]);
            for (p0..p0 + n) |r| {
                keys.clearRetainingCapacity();
                for (s.case.lists[r]) |t| if (t >= 0) try keys.append(s.gpa, .{ .record = s.case.pool[@intCast(t)] });
                const back: i64 = @as(i64, @intCast(r)) - @as(i64, window - 1);
                var first: i64 = @max(s.case.lo[r], back);
                if (s.fault == .chunk_window) first = @max(first, @as(i64, @intCast(p0)));
                var q: usize = @intCast(@max(first, 0));
                while (q <= r) : (q += 1) {
                    const fresh = s.fault == .fresh_same_chunk and q >= p0;
                    try keys.append(s.gpa, if (fresh) .{ .fresh = s.case.keys[q] } else .{ .record = buf[q % ring.rows] });
                }
                try visit(ctx, r, keys.items);
            }
            // the segment's last 2 x window rows stay in the slot's ring for the next segment and for decode
            if (ring.staged) for ((p0 + n) -| (2 * window)..p0 + n) |q| {
                s.slot[q % s.slot.len] = buf[q % ring.rows];
            };
            p0 += n;
        }
        if (p0 != s.case.keys.len) return error.SplitLength;
    }

    fn slotOf(s: *const Sim, p: usize, p0: usize, rows: usize) usize {
        return if (s.fault == .chunk_slot) (p - p0) % rows else p % rows;
    }
};

/// A key as the core reads it: a record through the CUDA row decoder, a fresh key as its own bf16.
pub fn read(k: *const Key, out: *[D]u16) !void {
    switch (k.*) {
        .record => |r| try codec.decodeComp(&r.v, &r.s, out),
        .fresh => |f| out.* = f,
    }
}

/// A row's keys hashed in order: equal hashes across splits mean the core saw the same bytes in the same order.
pub fn digest(keys: []const Key) u64 {
    var h = std.hash.Wyhash.init(keys.len);
    for (keys) |k| switch (k) {
        .record => |r| {
            h.update(&[_]u8{0});
            h.update(&r.v);
            h.update(&r.s);
        },
        .fresh => |f| {
            h.update(&[_]u8{1});
            h.update(std.mem.sliceAsBytes(&f));
        },
    };
    return h.final();
}

/// One fp32 attention row over the decoded keys: dot scores, a max-shifted softmax, the weighted keys' first dims.
pub fn attend(q: *const [D]u16, keys: []const Key, out: []f32) !void {
    var buf: [D]u16 = undefined;
    var m: f32 = -std.math.inf(f32);
    var scores: [1024]f32 = undefined;
    if (keys.len > scores.len) return error.TooManyKeys;
    for (keys, 0..) |*k, j| {
        try read(k, &buf);
        var s: f32 = 0;
        for (q.*, buf) |a, b| s += codec.bf16ToF32(a) * codec.bf16ToF32(b);
        scores[j] = s;
        m = @max(m, s);
    }
    @memset(out, 0);
    var l: f32 = 0;
    for (keys, 0..) |*k, j| {
        const w = @exp(scores[j] - m);
        l += w;
        try read(k, &buf);
        for (out, 0..) |*o, d| o.* += w * codec.bf16ToF32(buf[d]);
    }
    for (out) |*o| o.* /= l;
}
