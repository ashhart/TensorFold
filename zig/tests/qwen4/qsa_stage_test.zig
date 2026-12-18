//! TF_Q4_ROWPAR_QKN: the staged prep, run from its generated MSL on CPU, against the prep and its cache blits.
const std = @import("std");
const t = std.testing;
extern fn tf_q4_qsa_stage_cpu(c_int, [*]const [*]const u8, [*]u8, [*]u8, [*]u8, [*]u8, [*]u8, c_int) void;

const nq = 24;
const nkv = 4;
const ni = 4;
const hd = 256;
const ihd = 128;
const pw = 2 * (nq + nkv) * hd + (ni + 1) * ihd;
const kv_row = nkv * hd;
const cap = 160;
const sentinel: u16 = 0x7fc1;

const Weights = struct {
    qw: [hd]f32,
    kw: [hd]f32,
    iw: [ihd]f32,
    rope: [3 + 32]f32,
    fn init(seed: u64) Weights {
        var prng: std.Random.DefaultPrng = .init(seed);
        const r = prng.random();
        var w: Weights = undefined;
        for (&w.qw) |*x| x.* = 0.5 + r.float(f32);
        for (&w.kw) |*x| x.* = 0.5 + r.float(f32);
        for (&w.iw) |*x| x.* = 0.5 + r.float(f32);
        w.rope = @splat(0);
        w.rope[0] = std.math.log2(@as(f32, 10_000_000));
        return w;
    }
};

fn fill(r: std.Random, rows: []u16) void {
    for (rows) |*x| x.* = @truncate(@as(u32, @bitCast((r.float(f32) - 0.5) * 8.0)) >> 16);
}

/// The caches a layer keeps: keys and values token-major, then the index key, each `cap` slots.
const Cache = struct {
    k: [cap * kv_row]u16,
    v: [cap * kv_row]u16,
    ik: [cap * ihd]u16,
    fn init() Cache {
        return .{ .k = @splat(sentinel), .v = @splat(sentinel), .ik = @splat(sentinel) };
    }
};
const Out = struct {
    q: [32 * nq * hd]u16 = undefined,
    iq: [32 * ni * ihd]u16 = undefined,
};

fn inputs(w: *const Weights, p: []const u16, pos: []const i32) [6][*]const u8 {
    return .{ @ptrCast(p.ptr), @ptrCast(&w.qw), @ptrCast(&w.kw), @ptrCast(&w.iw), @ptrCast(pos.ptr), @ptrCast(&w.rope) };
}

/// The fallback: the prep's keys into scratch, then one key blit and two blits a row from the projection.
fn blits(w: *const Weights, p: []const u16, start: usize, rows: usize, c: *Cache, o: *Out) void {
    var pos: [32]i32 = undefined;
    for (pos[0..rows], 0..) |*x, r| x.* = @intCast(start + r);
    var k: [32 * kv_row]u16 = undefined;
    var unused: [ihd]u16 = undefined;
    const in = inputs(w, p, &pos);
    tf_q4_qsa_stage_cpu(0, &in, @ptrCast(&o.q), @ptrCast(&k), @ptrCast(&o.iq), @ptrCast(&unused), @ptrCast(&unused), @intCast(rows));
    @memcpy(c.k[start * kv_row ..][0 .. rows * kv_row], k[0 .. rows * kv_row]);
    for (0..rows) |r| {
        @memcpy(c.v[(start + r) * kv_row ..][0..kv_row], p[r * pw + (2 * nq + nkv) * hd ..][0..kv_row]);
        @memcpy(c.ik[(start + r) * ihd ..][0..ihd], p[r * pw + 2 * (nq + nkv) * hd + ni * ihd ..][0..ihd]);
    }
}

/// The staged dispatch, with its cache views bound at the call's first slot as the adapter binds them.
fn staged(w: *const Weights, p: []const u16, start: usize, rows: usize, c: *Cache, o: *Out) void {
    var pos: [32]i32 = undefined;
    for (pos[0..rows], 0..) |*x, r| x.* = @intCast(start + r);
    const in = inputs(w, p, &pos);
    tf_q4_qsa_stage_cpu(1, &in, @ptrCast(&o.q), @ptrCast(c.k[start * kv_row ..].ptr), @ptrCast(&o.iq), @ptrCast(c.v[start * kv_row ..].ptr), @ptrCast(c.ik[start * ihd ..].ptr), @intCast(rows));
}

const widths = [_]usize{ 1, 4, 8, 16, 32 };

test "Qwen4 rowpar QK-norm: one staged dispatch writes the prep's bits and the blits' cache rows, nothing else" {
    const w = Weights.init(0x51);
    var prng: std.Random.DefaultPrng = .init(0x52);
    const p = try t.allocator.alloc(u16, 32 * pw);
    defer t.allocator.free(p);
    const a = try t.allocator.create([2]Cache);
    defer t.allocator.destroy(a);
    const o = try t.allocator.create([2]Out);
    defer t.allocator.destroy(o);
    for (widths) |rows| for ([_]usize{ 0, 7, 127 }) |start| {
        fill(prng.random(), p[0 .. rows * pw]);
        a.* = .{ .init(), .init() };
        blits(&w, p, start, rows, &a[0], &o[0]);
        staged(&w, p, start, rows, &a[1], &o[1]);
        try t.expectEqualSlices(u16, o[0].q[0 .. rows * nq * hd], o[1].q[0 .. rows * nq * hd]);
        try t.expectEqualSlices(u16, o[0].iq[0 .. rows * ni * ihd], o[1].iq[0 .. rows * ni * ihd]);
        try t.expectEqualSlices(u8, std.mem.asBytes(&a[0]), std.mem.asBytes(&a[1]));
        for (a[1].k[0 .. start * kv_row]) |x| try t.expectEqual(sentinel, x);
        for (a[1].v[(start + rows) * kv_row ..]) |x| try t.expectEqual(sentinel, x);
        for (a[1].ik[(start + rows) * ihd ..]) |x| try t.expectEqual(sentinel, x);
    };
}

test "Qwen4 rowpar QK-norm: every verifier width gives each row the bits of a one-row decode at its position" {
    const w = Weights.init(0x61);
    var prng: std.Random.DefaultPrng = .init(0x62);
    const p = try t.allocator.alloc(u16, 32 * pw);
    defer t.allocator.free(p);
    const a = try t.allocator.create([3]Cache);
    defer t.allocator.destroy(a);
    const o = try t.allocator.create([3]Out);
    defer t.allocator.destroy(o);
    for (widths) |rows| {
        const start: usize = 40 + rows;
        fill(prng.random(), p[0 .. rows * pw]);
        a.* = .{ .init(), .init(), .init() };
        staged(&w, p, start, rows, &a[0], &o[0]);
        for (0..rows) |r| {
            const one = p[r * pw ..][0..pw];
            staged(&w, one, start + r, 1, &a[1], &o[1]);
            blits(&w, one, start + r, 1, &a[2], &o[2]);
            for ([_]*const Out{ &o[1], &o[2] }) |single| {
                try t.expectEqualSlices(u16, o[0].q[r * nq * hd ..][0 .. nq * hd], single.q[0 .. nq * hd]);
                try t.expectEqualSlices(u16, o[0].iq[r * ni * ihd ..][0 .. ni * ihd], single.iq[0 .. ni * ihd]);
            }
        }
        for (a[1..]) |*single| try t.expectEqualSlices(u8, std.mem.asBytes(&a[0]), std.mem.asBytes(single));
    }
}

test "Qwen4 rowpar QK-norm: rejected rows sit past the frontier and the next verify rewrites them before any read" {
    const w = Weights.init(0x71);
    var prng: std.Random.DefaultPrng = .init(0x72);
    const p = try t.allocator.alloc(u16, 32 * pw);
    defer t.allocator.free(p);
    const next = try t.allocator.alloc(u16, 32 * pw);
    defer t.allocator.free(next);
    const a = try t.allocator.create([2]Cache);
    defer t.allocator.destroy(a);
    const o = try t.allocator.create([2]Out);
    defer t.allocator.destroy(o);
    const start: usize = 33;
    for ([_]usize{ 8, 16, 32 }) |rows| for ([_]usize{ 0, 1, rows / 2, rows - 1, rows }) |accepted| {
        fill(prng.random(), p[0 .. rows * pw]);
        a.* = .{ .init(), .init() };
        staged(&w, p, start, rows, &a[0], &o[0]);
        // The reference keeps only the accepted rows, each written as a one-row decode would write it.
        for (0..accepted) |r| blits(&w, p[r * pw ..][0..pw], start + r, 1, &a[1], &o[1]);
        const frontier = start + accepted;
        const width = @max(rows / 2, 1);
        fill(prng.random(), next[0 .. width * pw]);
        staged(&w, next, frontier, width, &a[0], &o[0]);
        blits(&w, next, frontier, width, &a[1], &o[1]);
        // A row r of this verify reads keys below frontier + r + 1: those slots match a history with no rejection.
        const read = frontier + width;
        try t.expectEqualSlices(u16, a[1].k[0 .. read * kv_row], a[0].k[0 .. read * kv_row]);
        try t.expectEqualSlices(u16, a[1].v[0 .. read * kv_row], a[0].v[0 .. read * kv_row]);
        try t.expectEqualSlices(u16, a[1].ik[0 .. read * ihd], a[0].ik[0 .. read * ihd]);
        // Stale rows survive only past what this verify reads, where the next write lands before the next read.
        var stale: usize = cap;
        for (0..cap) |slot| {
            if (!std.mem.eql(u16, a[0].k[slot * kv_row ..][0..kv_row], a[1].k[slot * kv_row ..][0..kv_row])) stale = @min(stale, slot);
        }
        try t.expect(stale >= read);
        try t.expectEqual(start + rows > read, stale < cap);
    };
}
