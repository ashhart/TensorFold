//! GLM-5.4's looped-layer MLA on CUDA: launch shapes, buffer sizes and a lane-by-lane model of every IEEE op.
const std = @import("std");
const loop_plan = @import("cuda_loop_plan.zig");

/// The latent width, its roped tail and a key row's width (kv_lora_rank and qk_rope_head_dim as pinned).
pub const lat = 512;
pub const rope = 64;
pub const width = lat + rope;
/// The full bank's top-k keys in 16 splits; a later pass's window of its own keys is split 16.
pub const a_splits = 16;
pub const splits = a_splits + 1;
/// One split's partial: its running max, its mass and the 512 weighted latent columns.
pub const part = lat + 2;
pub const heads_per_block = 4;
pub const attend_threads = 32 * heads_per_block;
pub const merge_threads = 256;
pub const ring_threads = 64;

/// A row of a launch: its sequence's slot and the position its query sits at.
pub const Row = extern struct { slot: u32, pos: u32 };

pub const Dim = struct { x: u32, y: u32, z: u32 };

/// One launch: `rows` query rows of one layer run over `heads` heads.
pub const Shape = struct {
    rows: u32,
    heads: u32,
    /// A full bank's positions a slot.
    max_ctx: u32,
    /// A ring's rows a slot; ignored on a cycle-0 run.
    ring_cap: u32,
    /// The newest keys a later pass attends in its ring.
    window: u32,
    /// Each row's capacity of picked keys.
    topk: u32,
    /// A later pass: its ring's window besides the full bank's picks.
    dual: bool,
    scale: f32,

    pub const Error = error{ BadLoopMlaShape, RingLapsChunk };

    pub fn check(s: Shape) Error!void {
        if (s.rows == 0 or s.heads == 0 or s.max_ctx == 0 or s.topk == 0 or s.topk > s.max_ctx) return error.BadLoopMlaShape;
        if (!std.math.isFinite(s.scale) or s.scale <= 0) return error.BadLoopMlaShape;
        if (!s.dual) return;
        if (s.window == 0) return error.BadLoopMlaShape;
        // a chunk stores all its rows before any attends: the ring must hold the window and every row of the chunk
        if (s.ring_cap < s.window or s.ring_cap - s.window < s.rows) return error.RingLapsChunk;
    }

    /// One block a row, split and four heads: no block reads another row, so a row's bytes never see the batch.
    pub fn attendGrid(s: Shape) Dim {
        return .{ .x = std.math.divCeil(u32, s.heads, heads_per_block) catch unreachable, .y = if (s.dual) splits else a_splits, .z = s.rows };
    }

    pub fn mergeGrid(s: Shape) Dim {
        return .{ .x = s.heads, .y = s.rows, .z = 1 };
    }

    pub fn partialFloats(s: Shape) usize {
        return @as(usize, s.rows) * s.heads * splits * part;
    }

    pub fn outFloats(s: Shape) usize {
        return @as(usize, s.rows) * s.heads * lat;
    }

    /// The shape of plan run `r` for a launch of `rows` rows, with rings sized for launches of up to `max_rows`.
    pub fn forRun(p: *const loop_plan.Plan, r: loop_plan.Run, rows: u32, heads: u32, max_ctx: u32, topk: u32, max_rows: u32, scale: f32) Shape {
        return .{ .rows = rows, .heads = heads, .max_ctx = max_ctx, .ring_cap = p.ringCap(max_rows), .window = p.window, .topk = topk, .dual = r.dual(), .scale = scale };
    }
};

/// Bank A's split `s` of `n` picked keys: whole 128-key units over 16 splits, from the row's own count alone.
pub fn splitSpan(n: u32, s: u32) [2]u32 {
    const span = 128 * ((n + 128 * a_splits - 1) / (128 * a_splits));
    return .{ @min(s * span, n), @min((s + 1) * span, n) };
}

/// The window's first position for a query at `pos`.
pub fn windowStart(pos: u32, window: u32) u32 {
    return if (pos + 1 > window) pos + 1 - window else 0;
}

fn fma(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}

/// fmaxf: a NaN operand gives the other.
fn fmax(a: f32, b: f32) f32 {
    if (std.math.isNan(a)) return b;
    if (std.math.isNan(b)) return a;
    return if (a < b) b else a;
}

pub fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// cvt.rn.bf16.f32: nearest even, any NaN to 0x7fff.
pub fn toBf16(v: f32) u16 {
    if (std.math.isNan(v)) return 0x7fff;
    const u: u32 = @bitCast(v);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

/// e^x within one ulp, op for op as glue_math's tf_exp: a degree-7 polynomial, then 2^j in two exact factors.
pub fn exp(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    if (x > 104.0) return std.math.inf(f32);
    if (x < -104.0) return 0.0;
    const j = fma(x, 0x1.715476p+0, 0x1.8p+23) - 0x1.8p+23;
    var f = fma(j, -0x1.62e4p-1, x);
    f = fma(j, -0x1.7f7d1cp-20, f);
    var p: f32 = 0x1.a01a02p-13;
    for ([_]f32{ 0x1.6c16c2p-10, 0x1.111112p-7, 0x1.555556p-5, 0x1.555556p-3, 0.5, 1.0, 1.0 }) |c| p = fma(p, f, c);
    const i: i32 = @intFromFloat(j);
    const a: f32 = @bitCast(@as(u32, if (i > 0) 0x7f000000 else 0x02000000));
    const b: f32 = @bitCast(@as(u32, @intCast(if (i > 0) i << 23 else (i + 250) << 23)));
    return (p * a) * b;
}

/// The inputs of one launch, laid out as the kernels read them.
pub const Inputs = struct {
    q_lat: []const f32, // [rows, heads, lat]
    q_rope: []const f32, // [rows, heads, rope]
    rows: []const Row,
    keys: []const u32, // [rows, topk] positions in the full bank
    nkeys: []const u32, // [rows]
    full: []const u16, // [slots, max_ctx, width] bf16
    ring: []const u16, // [slots, ring_cap, width] bf16
};

/// Where the model departs from the kernels on purpose: the planted controls the tests must catch.
pub const Fault = enum { none, reversed_keys, p_bf16, batch_span };

/// One warp's split: row `r`, head `h`, split `s` into `out` (`part` floats), every lane's operations in order.
pub fn attendSplit(in: Inputs, s: Shape, r: u32, h: u32, sp: u32, out: []f32, fault: Fault, batch_keys: u32) void {
    const rm = in.rows[r];
    const bank_b = sp == a_splits;
    var begin: u32 = 0;
    var end: u32 = 0;
    if (bank_b) {
        end = @min(rm.pos + 1, s.window);
    } else {
        // the batch_span fault cuts the batch's largest count evenly, so a row's splits depend on its batch
        const even = (batch_keys + a_splits - 1) / a_splits;
        const span = if (fault == .batch_span) [2]u32{ sp * even, (sp + 1) * even } else splitSpan(in.nkeys[r], sp);
        begin = @min(span[0], in.nkeys[r]);
        end = @min(span[1], in.nkeys[r]);
    }
    if (begin >= end) {
        out[0] = -std.math.inf(f32);
        out[1] = 0;
        return;
    }
    const start_b = windowStart(rm.pos, s.window);
    const qo = (@as(usize, r) * s.heads + h) * lat;
    const ro = (@as(usize, r) * s.heads + h) * rope;
    var o: [32][16]f32 = @splat(@splat(0));
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0;
    var step = begin;
    while (step < end) : (step += 1) {
        const idx = if (fault == .reversed_keys) end - 1 - (step - begin) else step;
        const row: usize = if (bank_b)
            (@as(usize, rm.slot) * s.ring_cap + (start_b + idx) % s.ring_cap) * width
        else
            (@as(usize, rm.slot) * s.max_ctx + in.keys[@as(usize, r) * s.topk + idx]) * width;
        const kv = if (bank_b) in.ring[row..][0..width] else in.full[row..][0..width];
        var v: [32]f32 = undefined;
        for (&v, 0..) |*p, lane| {
            p.* = 0;
            for (0..16) |i| p.* = fma(in.q_lat[qo + lane + 32 * i], bf(kv[lane + 32 * i]), p.*);
            p.* = fma(in.q_rope[ro + lane], bf(kv[lat + lane]), p.*);
            p.* = fma(in.q_rope[ro + lane + 32], bf(kv[lat + 32 + lane]), p.*);
        }
        var off: usize = 16;
        while (off > 0) : (off >>= 1) {
            var next: [32]f32 = undefined;
            for (&next, 0..) |*x, lane| x.* = v[lane] + v[lane ^ off];
            v = next;
        }
        const sc = v[0] * s.scale;
        const mn = fmax(m, sc);
        const corr = exp(m - mn);
        var e = exp(sc - mn);
        l = fma(l, corr, e);
        if (fault == .p_bf16) e = bf(toBf16(e));
        for (&o, 0..) |*lane_o, lane| {
            for (lane_o, 0..) |*x, i| x.* = fma(e, bf(kv[lane + 32 * i]), x.* * corr);
        }
        m = mn;
    }
    out[0] = m;
    out[1] = l;
    for (o, 0..) |lane_o, lane| for (lane_o, 0..) |x, i| {
        out[2 + lane + 32 * i] = x;
    };
}

/// One (head, row)'s merge of its splits into `out` (`lat` floats), rounded through bf16 as the latent's format.
pub fn mergeHead(partial: []const f32, s: Shape, r: u32, h: u32, out: []f32) void {
    const n: usize = if (s.dual) splits else a_splits;
    const base = partial[(@as(usize, r) * s.heads + h) * splits * part ..];
    var big_m: f32 = -std.math.inf(f32);
    for (0..n) |sp| if (base[sp * part + 1] > 0) {
        big_m = fmax(big_m, base[sp * part]);
    };
    var f: [splits]f32 = @splat(0);
    var big_l: f32 = 0;
    for (0..n) |sp| {
        const ls = base[sp * part + 1];
        if (ls > 0) {
            f[sp] = exp(base[sp * part] - big_m);
            big_l = fma(ls, f[sp], big_l);
        }
    }
    for (0..lat) |c| {
        var acc: f32 = 0;
        for (0..n) |sp| if (base[sp * part + 1] > 0) {
            acc = fma(base[sp * part + 2 + c], f[sp], acc);
        };
        out[c] = if (big_l > 0) bf(toBf16(acc / big_l)) else 0;
    }
}

/// The whole launch on the model: every split of every head and row, then every merge, into `out`.
pub fn attend(gpa: std.mem.Allocator, in: Inputs, s: Shape, out: []f32, fault: Fault) !void {
    const partial = try gpa.alloc(f32, s.partialFloats());
    defer gpa.free(partial);
    @memset(partial, std.math.nan(f32));
    var batch_keys: u32 = 0;
    for (in.nkeys[0..s.rows]) |n| batch_keys = @max(batch_keys, n);
    const grid = s.attendGrid();
    for (0..s.rows) |r| for (0..s.heads) |h| for (0..grid.y) |sp| {
        const at = ((r * s.heads + h) * splits + sp) * part;
        attendSplit(in, s, @intCast(r), @intCast(h), @intCast(sp), partial[at..][0..part], fault, batch_keys);
    };
    for (0..s.rows) |r| for (0..s.heads) |h| mergeHead(partial, s, @intCast(r), @intCast(h), out[(r * s.heads + h) * lat ..][0..lat]);
}

/// A later pass's new key rows into their ring entries: row r at its position modulo the ring.
pub fn ringPut(src: []const u16, rows: []const Row, ring: []u16, ring_cap: u32) void {
    for (rows, 0..) |rm, r| {
        const at = (@as(usize, rm.slot) * ring_cap + rm.pos % ring_cap) * width;
        @memcpy(ring[at..][0..width], src[r * width ..][0..width]);
    }
}

const t = std.testing;

test "GLM-5.4 CUDA loop MLA: splits cover each row's keys in order, from its own count, in whole 128-key units" {
    for ([_]u32{ 0, 1, 127, 128, 129, 2047, 2048, 1000, 4096 }) |n| {
        var next: u32 = 0;
        for (0..a_splits) |sp| {
            const span = splitSpan(n, @intCast(sp));
            try t.expectEqual(next, span[0]);
            try t.expect(span[1] >= span[0]);
            if (span[1] < n) try t.expectEqual(@as(u32, 0), (span[1] - span[0]) % 128);
            next = span[1];
        }
        try t.expectEqual(n, next);
    }
}

test "GLM-5.4 CUDA loop MLA: shapes refuse a ring a chunk would lap, a missing window and empty launches" {
    const ok: Shape = .{ .rows = 16, .heads = 64, .max_ctx = 4096, .ring_cap = 144, .window = 128, .topk = 2048, .dual = true, .scale = 0.0625 };
    try ok.check();
    try t.expectEqual(Dim{ .x = 16, .y = 17, .z = 16 }, ok.attendGrid());
    var first = ok;
    first.dual = false;
    first.ring_cap = 0;
    try first.check();
    try t.expectEqual(@as(u32, 16), first.attendGrid().y);
    var lap = ok;
    lap.ring_cap = 143;
    try t.expectError(error.RingLapsChunk, lap.check());
    lap.ring_cap = 100;
    try t.expectError(error.RingLapsChunk, lap.check());
    for ([_]Shape{
        .{ .rows = 0, .heads = 64, .max_ctx = 4096, .ring_cap = 144, .window = 128, .topk = 2048, .dual = true, .scale = 1 },
        .{ .rows = 1, .heads = 0, .max_ctx = 4096, .ring_cap = 144, .window = 128, .topk = 2048, .dual = true, .scale = 1 },
        .{ .rows = 1, .heads = 64, .max_ctx = 1024, .ring_cap = 144, .window = 128, .topk = 2048, .dual = true, .scale = 1 },
        .{ .rows = 1, .heads = 64, .max_ctx = 4096, .ring_cap = 144, .window = 0, .topk = 2048, .dual = true, .scale = 1 },
        .{ .rows = 1, .heads = 64, .max_ctx = 4096, .ring_cap = 144, .window = 128, .topk = 2048, .dual = true, .scale = std.math.nan(f32) },
    }) |bad| try t.expectError(error.BadLoopMlaShape, bad.check());
}

test "GLM-5.4 CUDA loop MLA: a plan run's shape is dual exactly on the later passes, with the plan's ring" {
    const l: @import("config_loop.zig").Loop = .{ .prelude = 26, .body = 28, .coda = 24 };
    const p = try loop_plan.plan(l, std.StaticBitSet(96).empty);
    for (p.slice()) |r| {
        const s = Shape.forRun(&p, r, 16, 64, 4096, 2048, 16, 0.0625);
        try s.check();
        try t.expectEqual(r.dual(), s.dual);
        try t.expectEqual(@as(u32, 144), s.ring_cap);
    }
}

test "GLM-5.4 CUDA loop MLA: the model's exp is exact at its anchors and never above one ulp of e^x" {
    try t.expectEqual(@as(f32, 1), exp(0));
    try t.expectEqual(@as(f32, 0), exp(-std.math.inf(f32)));
    try t.expectEqual(std.math.inf(f32), exp(105));
    try t.expect(std.math.isNan(exp(std.math.nan(f32))));
    var x: f32 = -87.0;
    while (x < 88) : (x += 0.37) {
        const want: f64 = @exp(@as(f64, x));
        const near: f32 = @floatCast(want);
        const ulp: f64 = @as(f64, std.math.nextAfter(f32, near, std.math.inf(f32))) - @as(f64, near);
        try t.expect(@abs(@as(f64, exp(x)) - want) <= ulp);
    }
}
