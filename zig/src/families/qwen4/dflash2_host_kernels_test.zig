//! The host draft kernels at the Qwen4 drafter's shapes: 16 query and 2 KV heads of 128, a 2048 window, blocks of 8.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const hk = @import("dflash2_host_kernels.zig");
const K = hk.Kernels(n.B);
const Scratch = @import("arena.zig").Arena(n.B);
const T = Scratch.Tensor;
const f = hk.f;
const bf = hk.bf;

const Rig = struct {
    b: n.B = .{},
    held: std.ArrayList(n.B.Buffer) = .empty,
    fn tensor(r: *Rig, words: []const u16, rows: usize, width: usize) !T {
        const buf = try r.b.upload(std.mem.sliceAsBytes(words));
        try r.held.append(a, buf);
        return .{ .buffer = buf, .offset = 0, .rows = rows, .width = width, .kind = .bf16 };
    }
    fn zeros(r: *Rig, rows: usize, width: usize) !T {
        const w = try a.alloc(u16, rows * width);
        defer a.free(w);
        @memset(w, 0);
        return r.tensor(w, rows, width);
    }
    fn read(r: *Rig, x: T) ![]u16 {
        const out = try a.alloc(u16, x.rows * x.width);
        try r.b.read(x.buffer, x.offset, std.mem.sliceAsBytes(out));
        return out;
    }
    fn deinit(r: *Rig) void {
        for (r.held.items) |buf| r.b.release(buf);
        r.held.deinit(a);
    }
};
fn random(words: []u16, seed: u64, scale: f32) void {
    var rng: std.Random.DefaultPrng = .init(seed);
    for (words) |*w| w.* = bf((rng.random().float(f32) - 0.5) * scale);
}

test "Qwen4 DFlash2 host attention: each row sees the 2047 kept rows of its window, then the block causally" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    const heads = 16;
    const kv = 2;
    const dim = 128;
    const rows = 8;
    const cap = 2047 + 128;
    const kw = kv * dim;
    // ring: kept rows [10, 2057) carry value 1 in column 0, older rows 100 (never seen); block rows carry 0
    const ring = try a.alloc(u16, cap * kw);
    defer a.free(ring);
    @memset(ring, 0);
    for (0..cap) |slot| for (0..kv) |h| {
        ring[slot * kw + h * dim] = bf(100);
    };
    for (10..2057) |pos| for (0..kv) |h| {
        ring[(pos % cap) * kw + h * dim] = bf(1);
    };
    const keys = try r.tensor(ring, cap, kw);
    const values = try r.tensor(ring, cap, kw);
    const q = try r.zeros(rows, heads * dim);
    const kb = try r.zeros(rows, kw);
    const vb = try r.zeros(rows, kw);
    for ([_]bool{ true, false }) |causal| {
        const y = try r.zeros(rows, heads * dim);
        try k.attend(.{ .q = q, .k = kb, .v = vb, .keys = keys.buffer, .values = values.buffer, .cap = cap, .begin = 10, .end = 2057, .heads = heads, .kv_heads = kv, .dim = dim, .window = 2047, .causal = causal, .scale = 1.0 / @sqrt(128.0) }, undefined, y);
        const out = try r.read(y);
        defer a.free(out);
        for (0..rows) |i| for (0..heads) |h| {
            // zero queries weigh every visible key alike: column 0 is the share of kept rows
            const seen: f32 = @floatFromInt(2047 - i);
            const own: f32 = if (causal) @floatFromInt(i + 1) else rows;
            try t.expectEqual(bf(seen / (seen + own)), out[i * heads * dim + h * dim]);
            try t.expectEqual(@as(u16, 0), out[i * heads * dim + h * dim + 1]);
        };
    }
}

test "Qwen4 DFlash2 host attention: random rows match a float64 softmax per query head and its KV head" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    const heads = 16;
    const kv = 2;
    const dim = 128;
    const rows = 8;
    const kept = 40;
    const cap = 2175;
    const kw = kv * dim;
    const ring = try a.alloc(u16, cap * kw);
    defer a.free(ring);
    random(ring, 1, 2);
    const vring = try a.alloc(u16, cap * kw);
    defer a.free(vring);
    random(vring, 2, 2);
    var qw: [rows * heads * dim]u16 = undefined;
    random(&qw, 3, 1);
    var kbw: [rows * kw]u16 = undefined;
    random(&kbw, 4, 2);
    var vbw: [rows * kw]u16 = undefined;
    random(&vbw, 5, 2);
    const y = try r.zeros(rows, heads * dim);
    const begin = 3000;
    try k.attend(.{ .q = try r.tensor(&qw, rows, heads * dim), .k = try r.tensor(&kbw, rows, kw), .v = try r.tensor(&vbw, rows, kw), .keys = (try r.tensor(ring, cap, kw)).buffer, .values = (try r.tensor(vring, cap, kw)).buffer, .cap = cap, .begin = begin, .end = begin + kept, .heads = heads, .kv_heads = kv, .dim = dim, .window = 2047, .causal = true, .scale = 0.125 }, undefined, y);
    const out = try r.read(y);
    defer a.free(out);
    for (0..rows) |i| for (0..heads) |h| {
        const g = h / (heads / kv);
        var s: [kept + rows]f64 = undefined;
        var most: f64 = -std.math.inf(f64);
        for (0..kept + i + 1) |j| {
            var dot: f64 = 0;
            for (0..dim) |d| {
                const key = if (j < kept) ring[((begin + j) % cap) * kw + g * dim + d] else kbw[(j - kept) * kw + g * dim + d];
                dot += @as(f64, f(qw[i * heads * dim + h * dim + d])) * f(key);
            }
            s[j] = dot * 0.125;
            most = @max(most, s[j]);
        }
        for (0..dim) |d| {
            var num: f64 = 0;
            var den: f64 = 0;
            for (0..kept + i + 1) |j| {
                const p = @exp(s[j] - most);
                den += p;
                num += p * f(if (j < kept) vring[((begin + j) % cap) * kw + g * dim + d] else vbw[(j - kept) * kw + g * dim + d]);
            }
            try t.expectApproxEqAbs(num / den, f(out[i * heads * dim + h * dim + d]), 1e-2);
        }
    };
}

test "Qwen4 DFlash2 host norms, RoPE and conv at the drafter's widths" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    var xw: [8 * 2048]u16 = undefined;
    random(&xw, 7, 4);
    const x = try r.tensor(&xw, 8, 2048);
    // per head (16 x 128) and full width (2048): bf16(x * inv * w) within one ulp of float64
    for ([_][2]u32{ .{ 16, 128 }, .{ 1, 2048 } }) |shape| {
        const ws = try a.alloc(f32, shape[1]);
        defer a.free(ws);
        for (ws, 0..) |*w, i| w.* = 1 + @as(f32, @floatFromInt(i % 7)) * 0.01;
        const wbuf = try r.b.upload(std.mem.sliceAsBytes(ws));
        try r.held.append(a, wbuf);
        const y = try r.zeros(8, 2048);
        try k.rms(x, .{ .buffer = wbuf, .offset = 0, .rows = 1, .width = shape[1], .kind = .f32 }, shape[0], shape[1], 1e-6, y);
        const out = try r.read(y);
        defer a.free(out);
        for (0..8 * shape[0]) |h| {
            var sum: f64 = 0;
            for (xw[h * shape[1] ..][0..shape[1]]) |v| sum += @as(f64, f(v)) * f(v);
            const inv = 1 / @sqrt(sum / @as(f64, @floatFromInt(shape[1])) + 1e-6);
            for (0..shape[1]) |i| {
                const want = @as(f64, f(xw[h * shape[1] + i])) * inv * ws[i];
                try t.expectApproxEqAbs(want, f(out[h * shape[1] + i]), @abs(want) / 128 + 1e-30);
            }
        }
    }
    // RoPE: position 0 is the identity; at p the first pair turns by p radians (theta^0)
    const y = try r.zeros(8, 2048);
    const positions = [_]u64{ 0, 1, 5, 100, 2047, 2048, 70000, 3 };
    try k.rope(x, &positions, 16, 128, 1e7, y);
    const out = try r.read(y);
    defer a.free(out);
    try t.expectEqualSlices(u16, xw[0..2048], out[0..2048]);
    for (positions, 0..) |p, row| for (0..16) |h| {
        const base = row * 2048 + h * 128;
        const angle = @as(f32, @floatFromInt(p));
        const want = f(xw[base]) * @cos(angle) - f(xw[base + 64]) * @sin(angle);
        try t.expectApproxEqAbs(want, f(out[base]), @abs(want) / 64 + 1e-3);
    };
    // conv: a block's first row never reads the row before it; the residual is added after the taps
    var dw: [8 * 512]u16 = undefined;
    random(&dw, 8, 1);
    var bw: [4 * 2048]u16 = undefined;
    random(&bw, 9, 1);
    const dyn = try r.tensor(&dw, 8, 512);
    const base = try r.tensor(&bw, 1, 4 * 2048);
    const plain = try r.zeros(8, 2048);
    try k.conv(x, dyn, base, null, 1, 16, 4, plain);
    var other = xw;
    for (other[3 * 2048 ..][0..2048]) |*v| v.* = bf(9);
    const moved = try r.zeros(8, 2048);
    try k.conv(try r.tensor(&other, 8, 2048), dyn, base, null, 1, 16, 4, moved);
    const p0 = try r.read(plain);
    defer a.free(p0);
    const p1 = try r.read(moved);
    defer a.free(p1);
    try t.expectEqualSlices(u16, p0[4 * 2048 ..], p1[4 * 2048 ..]); // row 4 starts a block: row 3 unseen
    try t.expect(!std.mem.eql(u16, p0[3 * 2048 ..][0..2048], p1[3 * 2048 ..][0..2048]));
    const with = try r.zeros(8, 2048);
    try k.conv(x, dyn, base, x, 1, 16, 4, with);
    const p2 = try r.read(with);
    defer a.free(p2);
    for (p0, p2, xw) |c, s, res| try t.expectEqual(bf(f(res) + f(c)), s);
}

test "Qwen4 DFlash2 host top-k: 16 of 248320, best first, ties to the lower id; a NaN logit refuses" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    const vocab = 248320;
    const words = try a.alloc(u16, 2 * vocab);
    defer a.free(words);
    random(words, 11, 1);
    for (0..20) |i| words[vocab + 1000 * i] = bf(8); // twenty ties in row 1
    words[248319] = bf(9);
    const logits = try r.tensor(words, 2, vocab);
    var ids: [32]u32 = undefined;
    var values: [32]f32 = undefined;
    try k.topk(logits, 16, &ids, &values);
    try t.expectEqual(@as(u32, 248319), ids[0]);
    try t.expectEqual(@as(f32, 9), values[0]);
    for (1..16) |j| try t.expect(values[j] <= values[j - 1]);
    for (0..16) |j| try t.expectEqual(@as(u32, @intCast(1000 * j)), ids[16 + j]);
    words[5] = 0x7fc0;
    try t.expectError(error.DraftLatticeFinite, k.topk(try r.tensor(words, 2, vocab), 16, &ids, &values));
}
