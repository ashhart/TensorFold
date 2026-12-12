//! bf16 values, planted non-finites, unit roundoffs and a float64 attention row for the Gen12LP family contracts.
const std = @import("std");
const core = @import("core");

const c = core.contract.spec;

pub fn noSums(_: c.Shape) usize {
    return 0;
}

pub fn u(x: usize) u32 {
    return @intCast(x);
}

/// A value rounded to bf16 (to nearest even), as the kernels' to_bf.
pub fn bf(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

pub fn val(bits: u16) f64 {
    return c.fromBf16(bits);
}

pub const planted = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };

/// Random bf16 values in (-s, s).
pub fn fill(rng: std.Random, out: []u16, s: f32) void {
    for (out) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * s);
}

/// NaN, +Inf and -Inf at three spread places of `x` (and both infinities once more when it is long enough).
pub fn plant(x: []u16) void {
    for (planted, 0..) |v, i| x[(x.len / 3 * i + 1) % x.len] = c.toBf16(v);
    if (x.len > 8) x[x.len - 2] = c.toBf16(planted[1]);
}

/// fp32's unit roundoff.
pub const u32r = 0x1p-24;
/// bf16's: half an ulp at 1.
pub const ubf = 0x1p-8;
/// The least step a bf16 output takes near zero.
pub const floor_bf = 0x1p-133;

/// One query row's attention over `keys` rows into `out` (max subtracted); `allow`: its error bound, as derived.
pub fn attention(a: std.mem.Allocator, q: []const f64, keys: usize, kv: anytype, scale: f64, chunks: usize, out: []f64, allow: ?[]f64) !void {
    const d = q.len;
    const s = try a.alloc(f64, keys);
    defer a.free(s);
    const ds = try a.alloc(f64, keys);
    defer a.free(ds);
    var mx: f64 = -std.math.inf(f64);
    for (0..keys) |j| {
        var dot: f64 = 0;
        var abs: f64 = 0;
        for (0..d) |e| {
            const t = q[e] * kv.k(j, e);
            dot += t;
            abs += @abs(t);
        }
        s[j] = dot * scale;
        ds[j] = c.gamma(@floatFromInt(d + 2), u32r) * abs * scale;
        if (std.math.isNan(s[j]) or s[j] > mx) mx = s[j];
    }
    var l: f64 = 0;
    for (s) |*x| {
        x.* = @exp(x.* - mx);
        l += x.*;
    }
    var worst: f64 = 0;
    for (ds) |e| worst = @max(worst, e);
    // each weight's relative error: its score's and the max's dot errors, exp, the rescales (a key a step) and merges
    const rel_w = 2 * worst + @as(f64, @floatFromInt(2 * keys + 4 * chunks + 8)) * u32r;
    for (0..d) |e| {
        var acc: f64 = 0;
        for (0..keys) |j| acc += s[j] * kv.v(j, e);
        out[e] = acc / l;
        if (allow) |al| {
            var spread: f64 = 0;
            var mag: f64 = 0;
            for (0..keys) |j| {
                spread += s[j] * @abs(kv.v(j, e) - out[e]);
                mag += s[j] * @abs(kv.v(j, e));
            }
            const work = rel_w * spread / l + c.gamma(@floatFromInt(keys + chunks + 4), u32r) * mag / l + 4 * u32r * @abs(out[e]);
            al[e] = work + ubf * (@abs(out[e]) + work) + floor_bf;
        }
    }
}
