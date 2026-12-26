//! Inkling 2's XPU experts as host models of the card's own arithmetic
const std = @import("std");
const core = @import("core");
const X = @import("inkling2_experts_xpu");

const dpas = core.xe2_dpas;
const pack = X.pack;

pub const Fmt = @import("contract_inkling2_experts_prompt_cases.zig").Fmt;

/// The kernels' `to_bf`: round to nearest even, every NaN 0xffc0 (the NaN the DPAS leaves).
pub fn toBf(f: f32) u16 {
    if (std.math.isNan(f)) return 0xffc0;
    const u: u32 = @bitCast(f);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

pub fn bf32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// NVFP4 weight as bf16 bits: bf16((code * scale) * f), code*scale exact, product with f in fp32.
pub fn nvWeight(code: u8, scale: u8, f: f32) u16 {
    return pack.weightBits(@intCast(code), scale, f);
}

/// `scale_e8m0`: 2^(e - 127) * 2^8, NaN for 255, the ends by ldexp.
pub fn scaleE8m0(e: u8) f32 {
    if (e == 255) return std.math.nan(f32);
    return std.math.ldexp(@as(f32, 1), @as(i32, e) - 119);
}

/// An MXFP8 weight as bf16 bits
pub fn mxWeight(code: u8, e: u8) u16 {
    const h: u16 = (@as(u16, code & 0x7f) << 7) | (@as(u16, code & 0x80) << 8);
    const v: f32 = @as(f16, @bitCast(h));
    const p = v * scaleE8m0(e);
    if (std.math.isNan(p)) return 0x7fc0;
    return @truncate(@as(u32, @bitCast(p)) >> 16);
}

/// One output's sums: the DPAS chain over the k groups of 16 in order, from zero, `x` the A operand
pub fn chain(x: []const u16, w: []const u16) f32 {
    var a: [16]u32 = undefined;
    var b: [16]u32 = undefined;
    var acc: f32 = 0;
    var g: usize = 0;
    while (g < x.len) : (g += 16) {
        for (0..16) |i| {
            a[i] = x[g + i];
            b[i] = w[g + i];
        }
        acc = dpas.mad(.bf16, &a, &b, acc) catch unreachable;
    }
    return acc;
}

/// The device's own tanh_fast, sigmoid and division by a cap
pub const Fn = enum { tanh, sigmoid, div4, div25 };
pub const Probe = struct {
    ctx: *anyopaque,
    run: *const fn (*anyopaque, Fn, []const f32, []f32) anyerror!void,
};

fn tanhSeries(a: f32) f32 {
    const a2 = a * a;
    const c3: f32 = -17.0 / 315.0;
    const c2: f32 = 2.0 / 15.0;
    const c1: f32 = -1.0 / 3.0;
    return a * @mulAdd(f32, a2, @mulAdd(f32, a2, @mulAdd(f32, a2, c3, c2), c1), 1.0);
}

/// tanh_fast of the arguments `a`, in place
fn tanhFast(al: std.mem.Allocator, p: Probe, a: []f32) !void {
    var idx: std.ArrayList(usize) = .empty;
    defer idx.deinit(al);
    for (a, 0..) |v, i| {
        const m = @abs(v);
        if (!(m < 9.0)) {
            a[i] = if (std.math.isNan(v)) v else std.math.copysign(@as(f32, 1.0), v);
        } else if (m < 0.25) {
            a[i] = tanhSeries(v);
        } else try idx.append(al, i);
    }
    const in = try al.alloc(f32, idx.items.len);
    defer al.free(in);
    const out = try al.alloc(f32, idx.items.len);
    defer al.free(out);
    for (idx.items, in) |i, *v| v.* = a[i];
    try p.run(p.ctx, .tanh, in, out);
    for (idx.items, out) |i, v| a[i] = v;
}

/// SwiGLU of (gate, up) pairs as the kernels make it
pub fn swiglu(al: std.mem.Allocator, p: Probe, gate: []const f32, up: []const f32, out: []u16) !void {
    const n = gate.len;
    const buf = try al.alloc(f32, 5 * n);
    defer al.free(buf);
    const g = buf[0..n];
    const u = buf[n .. 2 * n];
    const a4 = buf[2 * n .. 3 * n];
    const a25 = buf[3 * n .. 4 * n];
    const sig = buf[4 * n ..];
    for (g, u, gate, up) |*x, *y, gv, uv| {
        x.* = bf32(toBf(gv));
        y.* = bf32(toBf(uv));
    }
    try p.run(p.ctx, .div4, g, a4);
    try p.run(p.ctx, .div25, u, a25);
    try tanhFast(al, p, a4);
    try tanhFast(al, p, a25);
    try p.run(p.ctx, .sigmoid, g, sig);
    for (out, a4, a25, sig) |*o, t4, t25, s| o.* = toBf((t4 * 4.0 * s) * (t25 * 25.0));
}

/// The sum of x times w in float64 (exact products), and the sum of their magnitudes.
pub fn dot64(x: []const u16, w: []const u16, mag: *f64) f64 {
    var s: f64 = 0;
    var m: f64 = 0;
    for (x, w) |xv, wv| {
        const t = @as(f64, bf32(xv)) * bf32(wv);
        s += t;
        m += @abs(t);
    }
    mag.* = m;
    return s;
}

/// SwiGLU of the experts in float64 on bf16-rounded gate and up: softcap(g, 4) * sigmoid(g) * softcap(u, 25).
pub fn swigluRef(gate: f32, up: f32) f64 {
    const gv: f64 = bf32(toBf(gate));
    const u: f64 = bf32(toBf(up));
    return std.math.tanh(gv / 4.0) * 4.0 * (1.0 / (1.0 + @exp(-gv))) * (std.math.tanh(u / 25.0) * 25.0);
}

test "the weights of the e2m1 codes and the e4m3 and e8m0 scales as the kernels build them" {
    try std.testing.expectEqual(@as(u16, 0x3f80), nvWeight(2, 0x38, 1.0)); // code 1.0, scale 1.0, f 1.0
    try std.testing.expectEqual(@as(u16, 0xbfc0), nvWeight(8 + 3, 0x38, 1.0)); // -1.5
    try std.testing.expectEqual(@as(u16, 0x3f80), mxWeight(0x38, 127)); // e4m3 1.0 times 2^0
    try std.testing.expectEqual(@as(u16, 0x4000), mxWeight(0x38, 128)); // 2.0
}

test "toBf rounds to nearest even and gives every NaN the DPAS's pattern" {
    try std.testing.expectEqual(@as(u16, 0x3f80), toBf(1.0 + 0x1p-9)); // below the tie
    try std.testing.expectEqual(@as(u16, 0x3f80), toBf(1.0 + 0x1p-8)); // the tie goes to even
    try std.testing.expectEqual(@as(u16, 0x3f82), toBf(1.0 + 3 * 0x1p-8)); // the next tie goes up to even
    try std.testing.expectEqual(@as(u16, 0xffc0), toBf(std.math.nan(f32)));
}

/// Row `r` of a stored matrix as the kernels build its weights: `k` bf16 bit patterns into `out`.
pub fn weightRow(fmt: Fmt, codes: []const u8, scales: []const u8, fac: []const f32, expert_rows: usize, r: usize, k: usize, out: []u16) void {
    if (fmt == .nvfp4) {
        for (out[0..k], 0..) |*w, q| {
            const byte = codes[r * (k / 2) + q / 2];
            w.* = nvWeight(if (q % 2 == 0) byte & 15 else byte >> 4, scales[r * (k / 16) + q / 16], fac[r / expert_rows]);
        }
    } else for (out[0..k], 0..) |*w, q| w.* = mxWeight(codes[r * k + q], scales[r * (k / 32) + q / 32]);
}
