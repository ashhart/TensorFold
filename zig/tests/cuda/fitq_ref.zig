//! CPU mirror of the FITQ A8 kernels: SPEC §6.6 reference decoder, producer and epilogue, op for op in fp32.
const std = @import("std");
const cuda = @import("cuda");
const par = @import("fitq_par.zig");

pub const Code = cuda.fitq.Code;

pub fn bf2f(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// fp32 to bf16, round to nearest even, NaN kept quiet (fitq_common.cuh f2bf_bits).
pub fn f2bf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn h2f(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn fnegIf(x: f32, bit: u32) f32 {
    return @bitCast(@as(u32, @bitCast(x)) ^ (bit << 31));
}

/// Stream bit x of a tile stream of W words: bit 31 - (x mod 32) of word x / 32, circular (SPEC §6.6).
fn streamBit(w: []const u32, x0: i64) u32 {
    const b: i64 = 32 * @as(i64, @intCast(w.len));
    const x = @mod(x0, b);
    return (w[@intCast(x >> 5)] >> @intCast(31 - (x & 31))) & 1;
}

/// The L-bit state window ending before stream bit e, oldest bit most significant (SPEC §6.6).
fn window(w: []const u32, e: i64, l: i64) u32 {
    var s: u32 = 0;
    var i: i64 = 0;
    while (i < l) : (i += 1) s = (s << 1) | streamBit(w, e - l + i);
    return s;
}

fn syAvWord(x: u32, t: usize) u32 {
    const k = [4]u32{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
    const r1 = x *% k[t & 3];
    return (r1 & 0x87878787) *% 0x11 +% r1;
}

/// (V, L, kS) of the monolithic low-bit SyAv codes (SPEC §6.1).
fn syAvKs(code: Code) i64 {
    return switch (code) {
        .t2 => 8,
        .t2p5 => 10,
        .t3 => 12,
        else => unreachable,
    };
}

const fq10_k0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
const fq10_k1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

fn decodeFq10TileLate(code: Code, w: []const u32, q: *[256]u8, late: usize) void {
    const l: i64 = if (code == .t3p5) 24 else 32;
    const ksc: i64 = if (code == .t3p5) 6 else 8;
    const wc: usize = @intCast(2 * ksc);
    const fbits: u8 = switch (code) {
        .t3p5, .t4 => 2,
        .t5 => 3,
        .t6 => 4,
        else => unreachable,
    };
    const is_q2 = code == .t3p5;
    const sc: u32 = if (code == .t5 or code == .t6) 4 else 1;
    const delta: u32 = switch (code) {
        .t5 => 7,
        .t6 => 3,
        else => 4,
    };
    const wf = w[wc..];
    for (0..64) |t| {
        const x = window(w[0..wc], @as(i64, @intCast(t + 1)) * ksc, l);
        const tp = (t + late) & 3;
        const a = x *% fq10_k0[tp];
        var cv = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
        if (!is_q2) {
            const b = x *% fq10_k1[tp];
            cv +%= b & 0x0F0F0F0F;
        }
        const fv: u32 = if (fbits == 2)
            (wf[t >> 2] >> @intCast(2 * (t & 3))) & 0x03030303
        else if (fbits == 3) blk: {
            const g = t >> 3;
            const s = t & 7;
            const w0 = wf[3 * g];
            const w1 = wf[3 * g + 1];
            const w2 = wf[3 * g + 2];
            break :blk switch (s) {
                0 => w0 & 0x07070707,
                1 => (w0 >> 3) & 0x07070707,
                2 => w1 & 0x07070707,
                3 => (w1 >> 3) & 0x07070707,
                4 => w2 & 0x07070707,
                5 => (w2 >> 3) & 0x07070707,
                6 => ((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404),
                else => ((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606),
            };
        } else if ((t & 1) != 0)
            (wf[t >> 1] >> 4) & 0x0F0F0F0F
        else
            wf[t >> 1] & 0x0F0F0F0F;
        const r = sc *% cv +% delta *% fv;
        for (0..4) |v| q[4 * t + v] = @truncate(r >> @intCast(8 * v));
    }
}

/// The 256 values of one tile in stream order (value p = row p / 16, column p % 16); plain8: its bytes.
pub fn decodeTile(code: Code, w: []const u32, q: *[256]u8) void {
    decodeTileLate(code, w, q, 0);
}

/// decodeTile with each step's value word taken at phase t + `late` (a control's wrong phases; 0: SPEC §6.6).
fn decodeTileLate(code: Code, w: []const u32, q: *[256]u8, late: usize) void {
    if (code == .plain8) {
        for (q, 0..) |*v, p| v.* = @truncate(w[p / 4] >> @intCast(8 * (p % 4)));
        return;
    }
    if (code.fq10()) return decodeFq10TileLate(code, w, q, late);
    const ks = syAvKs(code);
    for (0..64) |t| {
        const r = syAvWord(window(w, @as(i64, @intCast(t + 1)) * ks, 32), t + late);
        for (0..4) |v| q[4 * t + v] = @truncate(r >> @intCast(8 * v));
    }
}

/// q plane [n][k] of a matrix in the file's tile order (packed streams) or row-major bytes (plain8 `u8`).
pub fn qplane(a: std.mem.Allocator, code: Code, file: []const u8, n: usize, k: usize) ![]u8 {
    return qplaneLate(a, code, file, n, k, 0);
}

/// qplane with every value word at phase t + `late` (decodeTileLate). Tile rows decode on par.threads() threads.
pub fn qplaneLate(a: std.mem.Allocator, code: Code, file: []const u8, n: usize, k: usize, late: usize) ![]u8 {
    const q = try a.alloc(u8, n * k);
    if (code == .plain8) {
        @memcpy(q, file[0 .. n * k]);
        return q;
    }
    const nw = code.words();
    const Rows = struct {
        code: Code,
        nw: usize,
        k: usize,
        late: usize,
        tiles: []align(1) const u32,
        q: []u8,
        fn body(c: @This(), lo: usize, hi: usize) void {
            var buf: [64]u32 = undefined;
            var v: [256]u8 = undefined;
            for (lo..hi) |i| for (0..c.k / 16) |j| {
                const src = c.tiles[(i * (c.k / 16) + j) * c.nw ..][0..c.nw];
                for (buf[0..c.nw], src) |*d, s| d.* = std.mem.littleToNative(u32, s);
                decodeTileLate(c.code, buf[0..c.nw], &v, c.late);
                for (0..256) |p| c.q[(16 * i + p / 16) * c.k + 16 * j + p % 16] = v[p];
            };
        }
    };
    const tiles = std.mem.bytesAsSlice(u32, file[0 .. n / 16 * (k / 16) * nw * 4]);
    par.ranges(n / 16, Rows{ .code = code, .nw = nw, .k = k, .late = late, .tiles = tiles, .q = q }, Rows.body);
    return q;
}

/// Unnormalised Walsh-Hadamard transform in blocks of b, stages in increasing h (the kernels' order).
pub fn fwht(x: []f32, b: usize) void {
    var h: usize = 1;
    while (h < b) : (h <<= 1) for (0..x.len) |i| {
        if (i & h != 0) continue;
        const p = x[i];
        const c = x[i + h];
        x[i] = p + c;
        x[i + h] = p - c;
    };
}

fn signOf(s: ?[]const u32, i: usize) u32 {
    const w = s orelse return 0;
    return (w[i >> 5] >> @intCast(i & 31)) & 1;
}

pub const Act = struct { amax: f32, sum: i32 };

/// The producer: bf16 row -> int8 q, unnormalised absmax, sum (fitq_rot.cuh rot_row); non-finite row: zeros, NaN.
pub fn rotA8(scratch: []f32, in: []const u16, bs: usize, signs: ?[]const u32, q: []i8) Act {
    const x = scratch[0..in.len];
    for (x, in, 0..) |*v, h, i| v.* = fnegIf(bf2f(h), signOf(signs, i));
    fwht(x, bs);
    var m: f32 = 0;
    for (x) |v| m = @max(m, if (std.math.isNan(v)) std.math.inf(f32) else @abs(v));
    const bad = std.math.isInf(m);
    const s: f32 = if (m > 0 and !bad) 127.0 / m else 0;
    var t: i32 = 0;
    for (x, q[0..in.len]) |v, *o| {
        const b: u32 = @bitCast((if (bad) 0 else v) * s + 12582912.0);
        o.* = @bitCast(@as(u8, @truncate(b)));
        t += o.*;
    }
    return .{ .amax = if (bad) @bitCast(@as(u32, 0x7FFFFFFF)) else m, .sum = t };
}

/// Random words by index (xorshift-multiply) for synthetic streams and bf16 inputs.
pub fn rndWord(seed: u64, i: u64) u32 {
    var x = seed *% 0x9E3779B97F4A7C15 +% i *% 0xBF58476D1CE4E5B9 +% 1;
    x ^= x >> 31;
    x *%= 0x94D049BB133111EB;
    x ^= x >> 29;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 32;
    return @truncate(x);
}

/// Deterministic bf16 input value i of row r of input g: identical across all plans.
pub fn inVal(g: u64, r: u64, i: u64) u16 {
    const u = rndWord(0xACE1 + g, r * 65536 + i);
    const a = @as(f32, @floatFromInt(@as(i32, @intCast(u & 0xFFFF)) - 32768)) * (1.0 / 16384.0);
    const b = @as(f32, @floatFromInt(@as(i32, @intCast(u >> 16)) - 32768)) * (1.0 / 16384.0);
    return f2bf(a + b);
}
