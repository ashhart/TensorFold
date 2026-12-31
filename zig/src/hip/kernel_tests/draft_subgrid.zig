//! Sub-grid FP32 attention inputs and narrowing helpers for HIP DFlash2 unit tests.
const std = @import("std");
const rig = @import("rig.zig");
const Rig = rig.Rig;

pub const Narrow = enum { none, q, kb };

/// `v` rounded to the activation (to nearest even), as the kernels' `rounded` does.
pub fn round(t: *const Rig, v: f32) f32 {
    if (!t.bf16) return @as(f16, @floatCast(v));
    const u: u32 = @bitCast(v);
    const r = (u +% (0x7fff + ((u >> 16) & 1))) & 0xffff0000;
    return @bitCast(r);
}

pub fn bitsOf(t: *const Rig, v: f32) u16 {
    if (!t.bf16) return @bitCast(@as(f16, @floatCast(v)));
    return @intCast(@as(u32, @bitCast(round(t, v))) >> 16);
}

/// Returns a copy of `src` with every element rounded to `t`'s activation type.
pub fn narrowCopy(a: std.mem.Allocator, t: *const Rig, src: []const f32) ![]f32 {
    const out = try a.alloc(f32, src.len);
    for (out, src) |*o, v| o.* = round(t, v);
    return out;
}

/// Plants FP32 inputs strictly between activation grid points on stream 0 row 1 (Q, KB, and softmax weight heads).
pub fn plant(t: *const Rig, block: usize, heads: usize, kv_heads: usize, hd: usize, q: []f32, kb: []f32, vb: []u16, vv: []f64) void {
    if (block < 2) return;
    const d: f64 = if (t.bf16) 3.0 * 0x1p-9 else 3.0 * 0x1p-12;
    const dp: f64 = if (t.bf16) 15.0 * 0x1p-13 else 15.0 * 0x1p-16;
    for ([_]struct { kvh: usize, h: usize, qa: f32, ka: f32, q_sub: bool }{
        .{ .kvh = 1, .h = 4, .qa = 2, .ka = 5, .q_sub = true },
        .{ .kvh = 2, .h = 8, .qa = 5, .ka = 2, .q_sub = false },
    }) |p| {
        const q0 = (1 * heads + p.h) * hd;
        const k0 = (0 * kv_heads + p.kvh) * hd;
        const k1 = (1 * kv_heads + p.kvh) * hd;
        for (0..16) |j| {
            q[q0 + j] = p.qa;
            kb[k0 + j] = p.ka;
            kb[k1 + j] = p.ka;
        }
        for (16..hd) |j| {
            const s: f64 = if (j % 2 == 0) 1.0 else -1.0;
            q[q0 + j] = if (p.q_sub) @floatCast(3.0 + s * d) else @floatCast(2.0 * s);
            kb[k0 + j] = if (p.q_sub) @floatCast(2.0 * s) else @floatCast(3.0 + s * d);
            kb[k1 + j] = if (p.q_sub) @floatCast(-2.0 * s) else @floatCast(3.0 - s * d);
        }
        fillV(t, vb, vv, k0, k1, hd, 1.0, -1.0);
    }
    const q3 = (1 * heads + 12) * hd;
    const k30 = (0 * kv_heads + 3) * hd;
    const k31 = (1 * kv_heads + 3) * hd;
    for (0..16) |j| {
        q[q3 + j] = 4.0;
        kb[k30 + j] = 2.5;
        kb[k31 + j] = 2.5;
    }
    q[q3 + 16] = 1.0;
    kb[k30 + 16] = 0.0;
    kb[k31 + 16] = @as(f32, @floatCast(160.0 + @log(0.5 + dp) * @sqrt(@as(f64, @floatFromInt(hd))))) - 160.0;
    for (17..hd) |j| {
        q[q3 + j] = 0.0;
        kb[k30 + j] = 0.0;
        kb[k31 + j] = 0.0;
    }
    fillV(t, vb, vv, k30, k31, hd, 8.0, -16.0);
}

fn fillV(t: *const Rig, vb: []u16, vv: []f64, a0: usize, a1: usize, hd: usize, v0: f32, v1: f32) void {
    const b0 = bitsOf(t, v0);
    const b1 = bitsOf(t, v1);
    for (0..hd) |j| {
        vb[a0 + j] = b0;
        vb[a1 + j] = b1;
        vv[a0 + j] = v0;
        vv[a1 + j] = v1;
    }
}
