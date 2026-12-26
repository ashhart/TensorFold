//! Independent FP32/BF16/FP16 oracles for the TFQ3 grouped MoE and fused dense SwiGLU kernels' output bytes.
const std = @import("std");
const decode = @import("contract_tfq3_mma_decode.zig");

pub const Weights = decode.Weights;
pub const seed_a: u32 = 0x9E3779B9;
pub const seed_b: u32 = 0x12345678;
const inv: f32 = 0.08838834764831845;

/// The exp both the oracle and the host-compiled kernels call, so a byte difference is order or rounding.
pub fn expF(x: f32) callconv(.c) f32 {
    @setFloatMode(.strict);
    return @exp(x);
}

pub fn sgn(seed: u32, i: u32) f32 {
    const h = (seed ^ i) *% 2654435761;
    return if ((h >> 31) & 1 == 1) -1.0 else 1.0;
}

/// Round to nearest even, as __float2bfloat16 does; a NaN stays a quiet NaN.
pub fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

pub fn fromBf16(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

fn rb(x: f32) f32 {
    return fromBf16(bf16(x));
}

pub fn f16Bits(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

/// FWHT-128 over v[lane + 32 c]: lane butterflies at xor 1, 2, 4, 8, 16, then the four components, then 1/sqrt(128).
pub fn fwht(v: *[128]f32) void {
    @setFloatMode(.strict);
    var d: usize = 1;
    while (d <= 16) : (d <<= 1) {
        var n: [128]f32 = undefined;
        for (&n, 0..) |*x, i| x.* = if (i & d == 0) v[i] + v[i ^ d] else v[i ^ d] - v[i];
        v.* = n;
    }
    for (0..32) |l| {
        const a0 = v[l] + v[l + 32];
        const b0 = v[l] - v[l + 32];
        const a1 = v[l + 64] + v[l + 96];
        const b1 = v[l + 64] - v[l + 96];
        v[l] = (a0 + a1) * inv;
        v[l + 32] = (b0 + b1) * inv;
        v[l + 64] = (a0 - a1) * inv;
        v[l + 96] = (b0 - b1) * inv;
    }
}

/// SwiGLU in mode 0, 1 or 2: bfloat-rounded inputs, the clamp (NaN passes), silu, and two more bfloat roundings.
pub fn glu(g: f32, u: f32, lim: f32, mode: u32) f32 {
    @setFloatMode(.strict);
    var gv = rb(g);
    var uv = rb(u);
    if (mode != 1 and lim > 0.0) {
        const fl = if (mode == 2) lim else rb(lim);
        if (gv > fl) gv = fl;
        uv = if (uv > fl) fl else if (uv < -fl) -fl else uv;
    }
    const s = rb(gv / (1.0 + expF(-gv)));
    return rb(s * uv);
}

/// One m16n8k16 step's 16 products added to `c` exactly, then rounded once to FP32.
fn step16(c: f32, x: []const f16, w: []const f16) f32 {
    var s: f128 = c;
    for (x, w) |a, b| s += @as(f128, a) * @as(f128, b);
    return @floatCast(s);
}

/// x . w over k in 128-column blocks: eight rounded 16-wide steps a block, then fma by the block's scale in order.
pub fn dot(x: []const f16, w: []const f16, scales: []const f32) f32 {
    @setFloatMode(.strict);
    var acc: f32 = 0.0;
    for (scales, 0..) |s, bc| {
        var b: f32 = 0.0;
        for (0..8) |kc| {
            const at = bc * 128 + kc * 16;
            b = step16(b, x[at..][0..16], w[at..][0..16]);
        }
        acc = @mulAdd(f32, b, s, acc);
    }
    return acc;
}

/// Whether every rounded step of `dot` is exact, so any order of the products, as an MMA may use, gives its bytes.
pub fn exactDot(x: []const f16, w: []const f16, scales: []const f32) bool {
    @setFloatMode(.strict);
    var acc: f32 = 0.0;
    for (scales, 0..) |s, bc| {
        var b: f32 = 0.0;
        for (0..8) |kc| {
            const at = bc * 128 + kc * 16;
            var sum: f128 = b;
            for (x[at..][0..16], w[at..][0..16]) |p, q| sum += @as(f128, p) * @as(f128, q);
            b = @floatCast(sum);
            if (@as(f128, b) != sum) return false;
        }
        const next = @mulAdd(f32, b, s, acc);
        if (@as(f128, next) != @as(f128, b) * s + acc) return false;
        acc = next;
    }
    return true;
}

/// Fixture-coded FP16 inputs: integers in -18..18 over 64, whose products and sums the kernels form exactly.
pub fn dyadic(out: []f16, salt: usize) void {
    for (out, 0..) |*x, i| x.* = @floatCast(
        @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + i / 251 + salt) % 37)) - 18)) / 64,
    );
}

/// One weight matrix of the mixed fixture: its rows, the k it reduces and the per-(row block, k block) scales.
pub const Mat = struct {
    w: []const f16,
    k: usize,
    scales: []f32,

    pub fn init(a: std.mem.Allocator, ws: *Weights, u: usize, which: usize) !Mat {
        const rows: usize = if (which < 2) ws.inter else ws.dims;
        const k: usize = if (which < 2) ws.dims else ws.inter;
        const sc = try a.alloc(f32, rows / 128 * (k / 128));
        for (sc, 0..) |*s, i| s.* = @floatCast(ws.scale(u, which, i));
        return .{ .w = try ws.mat(u, which), .k = k, .scales = sc };
    }

    pub fn deinit(m: Mat, a: std.mem.Allocator) void {
        a.free(m.scales);
    }

    /// Output feature f of input row x.
    pub fn at(m: Mat, x: []const f16, f: usize) f32 {
        const n_bc = m.k / 128;
        return dot(x, m.w[f * m.k ..][0..m.k], m.scales[f / 128 * n_bc ..][0..n_bc]);
    }
};

/// Gate+up of one routed row x into act_rot's FP16 words: FWHT, signed SwiGLU, sign, FWHT.
pub fn gateUp(g: Mat, u: Mat, x: []const f16, lim: f32, mode: u32, out: []u16) void {
    @setFloatMode(.strict);
    for (0..out.len / 128) |blk| {
        const r0: u32 = @intCast(blk * 128);
        var gv: [128]f32 = undefined;
        var uv: [128]f32 = undefined;
        for (&gv, &uv, 0..) |*a, *b, i| {
            a.* = g.at(x, r0 + i);
            b.* = u.at(x, r0 + i);
        }
        fwht(&gv);
        fwht(&uv);
        var z: [128]f32 = undefined;
        for (&z, 0..) |*o, i| {
            const r = r0 + @as(u32, @intCast(i));
            o.* = glu(gv[i] * sgn(seed_a, r), uv[i] * sgn(seed_a, r), lim, mode) * sgn(seed_b, r);
        }
        fwht(&z);
        for (z, 0..) |o, i| out[r0 + i] = f16Bits(o);
    }
}

/// Down of one act_rot row into `dims` FP32 values: FWHT, sign, and the routing weight when there is one.
pub fn down(d: Mat, act: []const f16, weight: ?f32, out: []f32) void {
    @setFloatMode(.strict);
    for (0..out.len / 128) |blk| {
        const r0: u32 = @intCast(blk * 128);
        var v: [128]f32 = undefined;
        for (&v, 0..) |*a, i| a.* = d.at(act, r0 + i);
        fwht(&v);
        for (v, 0..) |o, i| {
            const s = o * sgn(seed_a, r0 + @as(u32, @intCast(i)));
            out[r0 + i] = if (weight) |rw| s * rw else s;
        }
    }
}

/// A dense weight's row sign origin: its row offset, wrapped at `split` when the tensor is split.
pub const Signs = struct { row_off: u32 = 0, split: u32 = 0 };

fn sr0(s: Signs, r0: u32) u32 {
    return if (s.split != 0) (r0 + s.row_off) % s.split else r0 + s.row_off;
}

/// Fused dense SwiGLU of one row: FWHT of gate and up, and SwiGLU under each one's row sign seeds.
pub fn denseSwiglu(g: Mat, u: Mat, x: []const f16, sr: [2]Signs, lim: f32, mode: u32, out: []f32) void {
    @setFloatMode(.strict);
    for (0..out.len / 128) |blk| {
        const r0: u32 = @intCast(blk * 128);
        var gv: [128]f32 = undefined;
        var uv: [128]f32 = undefined;
        for (&gv, &uv, 0..) |*a, *b, i| {
            a.* = g.at(x, r0 + i);
            b.* = u.at(x, r0 + i);
        }
        fwht(&gv);
        fwht(&uv);
        for (0..128) |i| {
            const k: u32 = @intCast(i);
            out[r0 + i] = glu(
                gv[i] * sgn(seed_a, sr0(sr[0], r0) + k),
                uv[i] * sgn(seed_a, sr0(sr[1], r0) + k),
                lim,
                mode,
            );
        }
    }
}
