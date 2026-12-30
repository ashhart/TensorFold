//! TF_GLM_KV4's kernels on the host, for their contract: the turn, int8 codes, TFQ's turbo search, a row read back.
const std = @import("std");
const core = @import("core");
const glm = @import("glm_cuda");
const pages = @import("contract_glm_pages.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const tfq6 = core.tfq6_format;

pub const latent = 512;
pub const rope = 64;
pub const row = latent + rope; // a bf16 row's values
pub const key = 128; // an index key's
pub const tile = 256;
pub const words = 36; // a tile's
pub const row_bytes = glm.kvt.row_bytes;
pub const key_bytes = glm.config.kvt_key_bytes;
pub const at_rope = 2 * words * 4;
pub const at_scale = at_rope + rope;
const rate = tfq6.rate_specs[9];

pub fn wide(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// a + b in fp32, then as `acc` holds it: what a kernel with narrower sums would give.
fn add(acc: c.Accum, a: f32, b: f32) f32 {
    return if (acc == .f32) a + b else @floatCast(pages.held(acc, a + b));
}

/// fp32 to the nearest whole number, halves to even.
fn rint(x: f32) f32 {
    return if (@abs(x - @trunc(x)) == 0.5) 2 * @round(x / 2) else @round(x);
}

/// 1 / sqrt(n) as the kernels hold it.
pub fn norm(comptime n: usize) f32 {
    return switch (n) {
        latent => 0x1.6a09e6p-5,
        key => 0x1.6a09e6p-4,
        else => unreachable,
    };
}

/// x through the orthonormal Hadamard transform, a butterfly at a time from its nearest pairs on.
pub fn turn(acc: c.Accum, comptime n: usize, x: *[n]f32) void {
    var len: usize = 1;
    while (len < n) : (len *= 2) for (0..n) |i| if (i & len == 0) {
        const u = x[i];
        const v = x[i + len];
        x[i] = add(acc, u, v);
        x[i + len] = add(acc, u, -v);
    };
    for (x) |*v| v.* *= norm(n);
}

/// The int8 codes of `x` over the power of two their largest magnitude asks for, and that scale: NaN if one is none.
pub fn int8(x: []const f32, codes: []u8) f32 {
    var top: u32 = 0;
    for (x) |v| top = @max(top, @as(u32, @bitCast(v)) & 0x7fffffff);
    const numbers = top < 0x7f800000;
    const parts = std.math.frexp(@as(f32, if (numbers) @bitCast(top) else 1)); // significand 2^exponent, the first in [0.5, 1)
    const s: f32 = if (top == 0) 2 else @max(0x1p-125, std.math.ldexp(@as(f32, 1), parts.exponent - @intFromBool(parts.significand == 0.5) - 7));
    for (x, codes) |v, *o| {
        const q = if (numbers) v / s else v * -std.math.inf(f32);
        o.* = @bitCast(@as(i8, if (std.math.isNan(q)) -127 else @intFromFloat(rint(std.math.clamp(q, -127, 127)))));
    }
    return if (numbers) s else std.math.nan(f32);
}

/// Latent values, codes and their two scales as the bf16 row they read back as.
pub fn readBack(stored: *const [row_bytes]u8, out: *[row]u16) !void {
    const scales = std.mem.bytesToValue([2]f32, stored[at_scale..row_bytes]);
    for (0..2) |half| {
        var y: [tile]i8 = undefined;
        try codesOf(stored[half * words * 4 ..][0 .. words * 4], &y);
        for (y, out[half * tile ..][0..tile]) |v, *o| o.* = c.toBf16(@as(f32, @floatFromInt(v)) * scales[0]);
    }
    for (stored[at_rope..at_scale], out[latent..]) |v, *o| o.* = c.toBf16(@as(f32, @floatFromInt(@as(i8, @bitCast(v)))) * scales[1]);
}

/// A tile's codes by core's TFQ v6 decoder.
pub fn codesOf(stored: *const [words * 4]u8, out: *[tile]i8) !void {
    try tfq6.decodeTileI8(std.mem.bytesAsSlice(u32, stored), 9, out, null);
}

/// A path's end: its error, its last 18 bits, and the path and symbol it came by.
const Path = struct {
    err: f32 = 1e30,
    state: u32 = 0xffffffff,
    from: u32 = 0xffffffff,

    fn before(_: void, a: Path, b: Path) bool {
        if (a.err != b.err) return a.err < b.err;
        return if (a.state != b.state) a.state < b.state else a.from < b.from;
    }
};

const kept = 64; // TFQ's turbo search
const symbols = 1 << rate.k_sc;
const coarse_step: f32 = @floatFromInt(rate.a_mul);
const fine_step: f32 = @floatFromInt(rate.b_mul);
const fine_top: f32 = (1 << rate.f_bits) - 1;

/// The fine code nearest to `want` beside a coarse value.
fn fine(want: f32, coarse: f32) f32 {
    return @min(@max(rint((want - coarse) * (0.5 / fine_step) + 0.5 * fine_top), 0), fine_top);
}

/// The four sums, 0 to 60, a state's hash gives its step.
fn sumsOf(state: u32, step: usize) [4]u8 {
    const a = state *% tfq6.m0[step & 3];
    const b = (((state >> 7) | (state << 11)) & tfq6.tfq6_mask) *% tfq6.m1[step & 3];
    const m: u32 = 0x0f0f0f0f;
    return std.mem.toBytes((a & m) + ((a >> 4) & m) + (b & m) + ((b >> 4) & m));
}

/// tf_glm_kvt_beam on a tile: 64 steps of 4 values, each keeping 64 paths, errors summed in `acc` and stats in `fit`.
pub fn search(acc: c.Accum, fit: c.Accum, x: *const [tile]f32, out: *[words]u32, stats: *[3]f32) void {
    const unit = rate.unitF32();
    var want: [tile]f32 = undefined;
    for (&want, x) |*w, v| w.* = v * (1 / unit);
    var paths: [kept]Path = @splat(.{});
    paths[0] = .{ .err = 0, .state = tfq6.tfq6_seed & tfq6.tfq6_mask };
    var n: usize = 1;
    var came: [64][kept]u32 = undefined;
    for (&came, 0..) |*back, t| {
        var cost: [4][61]f32 = undefined;
        for (&cost, want[4 * t ..][0..4]) |*of, w| for (of, 0..) |*e, s| {
            const coarse = (@as(f32, @floatFromInt(s)) - 30) * coarse_step;
            const d = coarse + fine_step * (2 * fine(w, coarse) - fine_top) - w;
            e.* = d * d;
        };
        // a thread's two best of the symbols it takes; the first step's 64 candidates have a place each
        var ends: [512]Path = @splat(.{});
        const each = if (n == 1) symbols else 256 / n;
        for (0..n * each) |i| for (0..symbols / each) |j| {
            const sym: u32 = @intCast(i % each + j * each);
            const state = ((paths[i / each].state << rate.k_sc) & tfq6.tfq6_mask) | sym;
            const s = sumsOf(state, t);
            const step = add(acc, add(acc, cost[0][s[0]], cost[1][s[1]]), add(acc, cost[2][s[2]], cost[3][s[3]])) * (unit * unit);
            const end: Path = .{ .err = add(acc, paths[i / each].err, step), .state = state, .from = @as(u32, @intCast(i / each)) << 16 | sym };
            if (end.err < ends[i].err) {
                ends[i + 256] = ends[i];
                ends[i] = end;
            } else if (end.err < ends[i + 256].err) ends[i + 256] = end;
        };
        std.mem.sortUnstable(Path, &ends, {}, Path.before);
        n = kept;
        for (&paths, back, ends[0..kept]) |*p, *b, end| {
            p.* = .{ .err = add(acc, end.err, -ends[0].err), .state = end.state };
            b.* = end.from;
        }
    }
    @memset(out, 0);
    var at: usize = 0;
    var t: usize = came.len;
    while (t > 0) {
        t -= 1;
        const from = came[t][at];
        for (0..rate.k_sc) |b| if (from >> @intCast(rate.k_sc - 1 - b) & 1 == 1) {
            const bit = t * rate.k_sc + b;
            out[bit / 32] |= @as(u32, 1) << @intCast(31 - bit % 32);
        };
        at = from >> 16 & (kept - 1);
    }
    // the path's own coarse values, each value's fine code beside them, and the sums TFQ fits a scale by
    var state: u32 = tfq6.tfq6_seed;
    var sums: [3]f32 = @splat(0);
    for (0..64) |step| {
        for (0..rate.k_sc) |b| {
            const bit = step * rate.k_sc + b;
            state = state << 1 | (out[bit / 32] >> @intCast(31 - bit % 32) & 1);
        }
        var parts: [3][4]f32 = undefined;
        for (sumsOf(state & tfq6.tfq6_mask, step), 0..) |s, j| {
            const i = 4 * step + j;
            const coarse = (@as(f32, @floatFromInt(s)) - 30) * coarse_step;
            const f = fine(want[i], coarse);
            const code: u32 = @intFromFloat(f);
            for (0..rate.f_bits) |plane| out[rate.w_c + 8 * plane + step / 8] |= (code >> @intCast(plane) & 1) << @intCast(8 * j + step % 8);
            const q = (coarse + fine_step * (2 * f - fine_top)) * unit;
            parts[0][j] = x[i] * x[i];
            parts[1][j] = x[i] * q;
            parts[2][j] = q * q;
        }
        for (&sums, parts) |*s, p| s.* = add(fit, s.*, add(fit, add(fit, p[0], p[1]), add(fit, p[2], p[3])));
    }
    stats.* = sums;
}

/// Row b of sets of rows, `each` a set: `step` apart from `first` on, in rings of `ring` rows (glm.kvt.Rows).
pub fn sourceRow(x: glm.kvt.Rows, b: usize) usize {
    return b / x.each * x.ring + (x.first + b % x.each * x.step) % x.ring;
}

/// Gate 4's terms: whole numbers whose partial sums reach about 2^20, mirrored below 0, and four ones beside them.
pub fn mirrored(rng: std.Random, x: []f64) void {
    const h = x.len / 2;
    for (x[0..h], x[h..], 0..) |*a, *b, i| {
        a.* = if (i < 8) 0 else @floatFromInt(65536 / x.len * (1 + rng.uintLessThan(usize, 64)));
        b.* = if (i < 8) @floatFromInt(i % 2) else -a.*;
    }
}

/// One output of a transform: x's terms with their signs, summed as `acc` in `order` and scaled.
pub fn signed(acc: c.Accum, order: g.Order, comptime n: usize, x: *const [n]f64, k: usize) f64 {
    var terms: [n]f64 = undefined;
    for (&terms, x, 0..) |*t, v, i| t.* = if (@popCount(i & k) & 1 == 1) -v else v;
    return pages.sumIn(acc, order, &terms) * @as(f64, norm(n));
}
