//! The CUDA prefill core `_fused` for the contract: fp8_ds_mla rows, a row's keys, float64 ranges at its roundings.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const rows_ = core.contract.rows;
const ar = core.attention_range;
const bfr = core.bf16_round;
const pages = @import("prefill_contract_pages.zig");

pub const D = 512;
pub const window = 128;
pub const kt = 32;
pub const nope = 448;
pub const row_bytes = 576;
pub const scale_bytes = 8;
pub const max_selected = 512;
pub const pool_rows = 1024;
/// `_fused`'s SCALE constexpr: 512^-0.5 rounded to fp32 (bits 0x3D3504F3).
pub const scale: f32 = 0x1.6a09e6p-5;

const u: f64 = 0x1p-24;

/// An e4m3 code's value: 4 exponent bits (bias 7), 3 mantissa bits, 0x7F and 0xFF NaN, no infinities.
pub fn e4m3(code: u8) f32 {
    const sign: f32 = if (code & 0x80 != 0) -1 else 1;
    const e: i32 = (code >> 3) & 0xF;
    const m: f32 = @floatFromInt(code & 7);
    if (e == 15 and code & 7 == 7) return std.math.nan(f32);
    if (e == 0) return sign * m * 0x1p-9;
    return sign * (1 + m / 8) * std.math.pow(f32, 2, @floatFromInt(e - 7));
}

/// A stored row's 512 dims as the kernel loads them: e4m3 x 2^(s - 127) for the NoPE tiles, the RoPE dims' bf16.
pub fn dequant(values: []const u8, scales: []const u8, out: []f64) void {
    for (0..nope) |d| {
        const s: i32 = scales[d / 64];
        const x = e4m3(values[d]) * std.math.pow(f32, 2, @floatFromInt(s - 127));
        out[d] = bfr.bf16(x);
    }
    for (0..D - nope) |j| out[nope + j] = c.fromBf16(std.mem.readInt(u16, values[nope + 2 * j ..][0..2], .little));
}

/// A share's heads and the launch's varying constexprs: compressed rows on, the ring, PSH (0: one flat buffer).
pub const Opts = struct { heads: usize, comp: bool, ring: usize, psh: u5 = 0 };

/// The rounding points of one `_fused` row over n keys (attention_range's terms, counted for this kernel).
pub fn form(n: usize, p_rel: f64) ar.Form {
    const tiles: f64 = @floatFromInt(n / kt + 3); // the compressed loop's tiles, the window's 4, a partial one
    return .{
        .score = @as(f64, D / 16) * ar.mma_step, // one tl.dot over 512: 32 mma k16 steps into one accumulator
        .fast_exp = true,
        .chunk_exp = false,
        .p_rel = p_rel, // p.to(bf16) into P x V: 2^-8; l sums the fp32 p
        .num = ar.mma_step * 2 + tiles + 2, // P x V: 2 k16 steps a 32-key tile, o * alpha a tile
        .den = 2 * tiles + 11, // tl.sum's 5-level tree and l * alpha + sum a tile, then l * a + e
        .score_round = 1, // s * SCALE
        .div = 3, // div.full.f32
        // a weight's own exp, one alpha a later tile and the final exp(m - top): 3 ulps each, 1.2 |x| each of three
        .exp_ulps = .{ 3 + 3 * tiles, 3.6 },
    };
}

/// The bf16 P of `_tile`: 2^-8 of each weight into P x V.
pub const p_bf16: f64 = 0x1p-8;

const positions = [_]i32{ 0, 5, 126, 127, 128, 300, 1000 };
const lo_back = [_]i32{ 200, 127, 100, 33, 32, 31, 1, 0 };

/// Host inputs of one call and their dequantized values; every buffer the kernel reads, in its own layout.
pub const Fix = struct {
    a: std.mem.Allocator,
    o: Opts,
    rows: usize,
    ncomp: usize,
    pos0: i32 = 0,
    /// Gate 4's rows: every score an integer sum below 2^24, exact in fp32 in any order, so every weight exactly 1.
    exact_scores: bool = false,
    /// Gate 1's rows: NaN and infinities planted, so the reference applies `_tile`'s max rule.
    planted: bool = false,
    q: []u16, // [rows][heads][512] bf16
    sink: []f32, // [heads]
    sv: []u8, // the window ring [ring][576]
    ss: []u8, // its scales [ring][8]
    cv: []u8, // compressed rows [pool][576]
    cs: []u8, // their scales [pool][8]
    tok: []i32, // [rows][512]
    cnt: []i32, // [rows]
    lo: []i32, // [rows]
    rope: []f32 = &.{}, // [rope_rows][64]: 32 cos, then 32 sin
    qf: []f64 = &.{},
    svf: []f64 = &.{},
    cvf: []f64 = &.{},

    pub fn init(a: std.mem.Allocator, shape: c.Shape, o: Opts) !Fix {
        if (shape.n != o.heads * D or shape.rows == 0 or shape.rows + window - 1 > o.ring) return error.BadShape;
        if ((!o.comp and shape.k != 0) or shape.k > max_selected) return error.BadShape;
        const r = shape.rows;
        return .{
            .a = a,
            .o = o,
            .rows = r,
            .ncomp = shape.k,
            .q = try a.alloc(u16, r * o.heads * D),
            .sink = try a.alloc(f32, o.heads),
            .sv = try a.alloc(u8, o.ring * row_bytes),
            .ss = try a.alloc(u8, o.ring * scale_bytes),
            .cv = try a.alloc(u8, pool_rows * row_bytes),
            .cs = try a.alloc(u8, pool_rows * scale_bytes),
            .tok = try a.alloc(i32, r * max_selected),
            .cnt = try a.alloc(i32, r),
            .lo = try a.alloc(i32, r),
        };
    }

    pub fn outputs(f: *const Fix) usize {
        return f.rows * f.o.heads * D;
    }

    pub fn pos(f: *const Fix, r: usize) i32 {
        return f.pos0 + @as(i32, @intCast(r));
    }

    pub fn randomRow(values: []u8, scales: []u8, rng: std.Random) void {
        for (0..7) |t| scales[t] = @intCast(119 + rng.uintLessThan(u8, 3)); // 2^-8 to 2^-6: values to 1.75, 3.5 or 7
        scales[7] = 0;
        for (values[0..nope]) |*v| {
            var code = rng.int(u8);
            while (code & 0x7F == 0x7F) code = rng.int(u8); // no NaN codes outside gate 1's plants
            v.* = code;
        }
        for (0..D - nope) |j| std.mem.writeInt(u16, values[nope + 2 * j ..][0..2], c.toBf16(rng.float(f32) * 4 - 2), .little);
    }

    /// Gate 1 plants NaN and infinities, gate 4 builds exact sums; every other gate draws random rows.
    pub fn fill(f: *Fix, mode: rows_.Fill, seed: u64) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const ring: i32 = @intCast(f.o.ring);
        const wrap = ring - @as(i32, @intCast(f.rows / 2)) - 3; // the window and rows cross the ring's end
        f.pos0 = switch (mode) {
            .stress => 300,
            else => if (seed % 4 == 3) wrap else positions[seed % positions.len],
        };
        const maxpos: usize = @intCast(f.pos(f.rows - 1));
        f.rope = try f.a.alloc(f32, (maxpos + 1) * 64);
        for (f.rope, 0..) |*v, i| {
            const p: f64 = @floatFromInt(i / 64);
            const k: f64 = @floatFromInt(i % 32);
            const ang = p * std.math.pow(f64, 10000, -k / 32);
            v.* = @floatCast(if (i % 64 < 32) @cos(ang) else @sin(ang));
        }
        for (f.lo, 0..) |*l, r| l.* = if (mode == .random) @max(0, f.pos(r) - lo_back[(r + seed) % lo_back.len]) else 0;
        for (f.sink) |*v| v.* = if (mode == .stress) -std.math.inf(f32) else rng.float(f32) * 2 + 1; // in [1, 3): weighs in at every shape
        for (0..f.o.ring) |i| randomRow(f.sv[i * row_bytes ..][0..row_bytes], f.ss[i * scale_bytes ..][0..scale_bytes], rng);
        for (0..pool_rows) |i| randomRow(f.cv[i * row_bytes ..][0..row_bytes], f.cs[i * scale_bytes ..][0..scale_bytes], rng);
        for (f.q) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
        for (0..f.rows) |r| {
            f.cnt[r] = @intCast(if (r % 3 == 1 and f.ncomp > 0 and mode == .random) f.ncomp - 1 else f.ncomp);
            const list = f.tok[r * max_selected ..][0..max_selected];
            for (list, 0..) |*t, i| t.* = if (i >= f.cnt[r]) pool_rows - 1 else if (mode == .random and rng.uintLessThan(u32, 7) == 0) -1 else @intCast(rng.uintLessThan(usize, pool_rows));
            // paged: every third row's list opens on the page edges, then the pool's first and last rows
            if (f.o.psh > 0 and mode == .random and r % 3 == 0) pages.openOnEdges(list[0..@intCast(f.cnt[r])], f.o.psh);
        }
        if (mode == .stress) try f.stress(rng);
        if (mode == .nonfinite) f.plant();
        f.planted = mode == .nonfinite;
        try f.dequantAll();
    }

    /// A row's keys in the kernel's order: its compressed entries that are not negative, then its window.
    pub fn keys(f: *const Fix, r: usize, list: *std.ArrayList([]const f64)) !void {
        return f.keysTiled(r, list, null);
    }

    /// `keys`, and each key's 32-key tile of the kernel's loops: the list's by entry index, then the window's 4.
    pub fn keysTiled(f: *const Fix, r: usize, list: *std.ArrayList([]const f64), tiles: ?*std.ArrayList(usize)) !void {
        list.clearRetainingCapacity();
        if (tiles) |ts| ts.clearRetainingCapacity();
        const n: usize = @intCast(f.cnt[r]);
        if (f.o.comp) for (f.tok[r * max_selected ..][0..n], 0..) |t, i| if (t >= 0) {
            try list.append(f.a, f.cvf[@as(usize, @intCast(t)) * D ..][0..D]);
            if (tiles) |ts| try ts.append(f.a, i / kt);
        };
        const first_window = if (f.o.comp) (n + kt - 1) / kt else 0;
        const p = f.pos(r);
        var t = @max(f.lo[r], p - (window - 1));
        while (t <= p) : (t += 1) if (t >= 0) {
            const row: usize = @intCast(@mod(t, @as(i32, @intCast(f.o.ring))));
            try list.append(f.a, f.svf[row * D ..][0..D]);
            if (tiles) |ts| try ts.append(f.a, first_window + @as(usize, @intCast(t - (p - (window - 1)))) / kt);
        };
    }

    fn dequantAll(f: *Fix) !void {
        f.qf = try f.a.alloc(f64, f.q.len);
        for (f.q, f.qf) |h, *v| v.* = c.fromBf16(h);
        f.svf = try f.a.alloc(f64, f.o.ring * D);
        for (0..f.o.ring) |i| dequant(f.sv[i * row_bytes ..][0..row_bytes], f.ss[i * scale_bytes ..][0..scale_bytes], f.svf[i * D ..][0..D]);
        f.cvf = try f.a.alloc(f64, pool_rows * D);
        for (0..pool_rows) |i| dequant(f.cv[i * row_bytes ..][0..row_bytes], f.cs[i * scale_bytes ..][0..scale_bytes], f.cvf[i * D ..][0..D]);
    }

    /// Row r, head h, dim d's output index: group-major [heads / 8][rows][8 x 512], as the core and copies store.
    pub fn index(f: *const Fix, r: usize, h: usize, d: usize) usize {
        return ((h / 8 * f.rows + r) * 8 + h % 8) * D + d;
    }

    /// Float64 points and ranges: `headSink` over the row's keys and sink, then the inverse RoPE of all 256 pairs.
    pub fn reference(f: *const Fix, p_rel: f64, point: []f64, half: []f64) !void {
        var list: std.ArrayList([]const f64) = .empty;
        defer list.deinit(f.a);
        const kmax = max_selected + window;
        const kv = try f.a.alloc(f64, kmax * D);
        defer f.a.free(kv);
        const w = try f.a.alloc(f64, 2 * kmax);
        defer f.a.free(w);
        var pt: [D]f64 = undefined;
        var hf: [D]f64 = undefined;
        var tiles: std.ArrayList(usize) = .empty;
        defer tiles.deinit(f.a);
        for (0..f.rows) |r| {
            try f.keysTiled(r, &list, &tiles);
            var n = list.items.len;
            for (list.items, 0..) |k, j| @memcpy(kv[j * D ..][0..D], k);
            const cs = f.rope[@as(usize, @intCast(f.pos(r))) * 64 ..][0..64];
            for (0..f.o.heads) |h| {
                const q = f.qf[(r * f.o.heads + h) * D ..][0..D];
                if (f.planted) n = try f.tileRule(q, list.items, tiles.items, kv);
                var fm = form(n, p_rel);
                if (f.exact_scores) {
                    fm.score = 0; // integer sums below 2^24
                    fm.p_rel = 0; // every weight exactly 1, which bf16 holds
                }
                ar.headSink(q, kv[0 .. n * D], kv[0 .. n * D], n, D, scale, fm, @as(f64, f.sink[h]), w[0..n], w[kmax..][0..n], &pt, &hf);
                for (0..D / 2) |pi| {
                    const rot = pi >= (D - 64) / 2;
                    const cc: f64 = if (rot) cs[pi - (D - 64) / 2] else 1;
                    const sn: f64 = if (rot) cs[32 + pi - (D - 64) / 2] else 0;
                    const x0 = pt[2 * pi];
                    const x1 = pt[2 * pi + 1];
                    const o0 = f.index(r, h, 2 * pi);
                    point[o0] = x0 * cc + x1 * sn;
                    point[o0 + 1] = x1 * cc - x0 * sn;
                    const spread = if (rot) 3 * u * (@abs(x0 * cc) + @abs(x1 * sn) + @abs(x1 * cc) + @abs(x0 * sn)) else 0;
                    half[o0] = @abs(cc) * hf[2 * pi] + @abs(sn) * hf[2 * pi + 1] + spread;
                    half[o0 + 1] = @abs(cc) * hf[2 * pi + 1] + @abs(sn) * hf[2 * pi] + spread;
                }
            }
        }
    }

    /// `_tile`'s max.f32 drops NaN beside any entry (masked: -inf): a tile topping out at -inf is skipped, NaN and all.
    fn tileRule(f: *const Fix, q: []const f64, list: []const []const f64, tiles: []const usize, kv: []f64) !usize {
        const nt = (max_selected + window) / kt + 8;
        const top = try f.a.alloc(f64, 2 * nt);
        defer f.a.free(top);
        @memset(top, -std.math.inf(f64));
        const valid = top[nt..];
        @memset(valid, 0);
        const s = try f.a.alloc(f64, list.len);
        defer f.a.free(s);
        for (list, tiles, s) |k, t, *v| {
            var dot: f64 = 0;
            for (q, k) |x, y| dot += x * y;
            v.* = dot * scale;
            valid[t] += 1;
            if (!std.math.isNan(v.*)) top[t] = @max(top[t], v.*);
        }
        var n: usize = 0;
        for (list, tiles, s) |k, t, v| if (top[t] != -std.math.inf(f64) or (valid[t] == kt and std.math.isNan(v))) {
            @memcpy(kv[n * D ..][0..D], k);
            n += 1;
        };
        return n;
    }

    /// Gate 4: each output as an accumulator leaves it; every weight is 1, so o is a plain sum of the keys' values.
    pub fn simulate(f: *const Fix, acc: c.Accum, order: rows_.Order, out: []f64) !void {
        var list: std.ArrayList([]const f64) = .empty;
        defer list.deinit(f.a);
        const terms = try f.a.alloc(f64, max_selected + window);
        defer f.a.free(terms);
        const ones = try f.a.alloc(f64, max_selected + window);
        defer f.a.free(ones);
        @memset(ones, 1);
        for (0..f.rows) |r| {
            try f.keys(r, &list);
            const n = list.items.len;
            const l = rows_.sumIn(acc, order, ones[0..n]);
            for (0..D) |d| {
                for (list.items, terms[0..n]) |k, *t| t.* = k[d];
                const o = rows_.sumIn(acc, order, terms[0..n]) / l;
                for (0..f.o.heads) |h| out[f.index(r, h, d)] = o;
            }
        }
    }

    /// A stored row of vec x 2^shift: the NoPE tiles' scale 2^shift, each value's e4m3 code; the RoPE dims' bf16.
    fn setKey(values: []u8, scales: []u8, vec: []const i32, shift: u8) void {
        @memset(scales[0..7], 127 + shift);
        scales[7] = 0;
        for (0..nope) |d| values[d] = codeOf(vec[d]);
        for (0..D - nope) |j| std.mem.writeInt(u16, values[nope + 2 * j ..][0..2], c.toBf16(@floatFromInt(vec[nope + j] << @intCast(shift))), .little);
    }

    /// Gate 4: +-1 queries and dim-mirrored keys give exact 0 scores; key-mirrored values make fp16 sums overflow.
    fn stress(f: *Fix, rng: std.Random) !void {
        f.exact_scores = true;
        const half = D / 2;
        const tail = half - 64; // dims 192..255 and their mirrors 448..511 hold 0: no RoPE rounding
        for (0..f.rows * f.o.heads) |g| for (0..half) |i| {
            const v: f32 = if (i >= tail) 0 else if (rng.boolean()) 1 else -1;
            f.q[g * D + i] = c.toBf16(v);
            f.q[g * D + half + i] = c.toBf16(v);
        };
        const zero: [D]i32 = @splat(0);
        for (0..f.o.ring) |i| setKey(f.sv[i * row_bytes ..][0..row_bytes], f.ss[i * scale_bytes ..][0..scale_bytes], &zero, 0);
        for (0..pool_rows) |i| setKey(f.cv[i * row_bytes ..][0..row_bytes], f.cs[i * scale_bytes ..][0..scale_bytes], &zero, 0);
        // every row's list is row 0's, all distinct pool rows; the window positions all rows see
        const n = f.ncomp;
        for (0..f.rows) |r| {
            f.cnt[r] = @intCast(n);
            for (0..max_selected) |i| f.tok[r * max_selected + i] = @intCast(if (i < n) i else pool_rows - 1);
        }
        const last = f.pos(f.rows - 1);
        const first = f.pos(0);
        var common: std.ArrayList([2]usize) = .empty; // (pool 0 / ring 1, row)
        for (0..n) |i| try common.append(f.a, .{ 0, i });
        var t = last - (window - 1);
        while (t <= first) : (t += 1) try common.append(f.a, .{ 1, @intCast(@mod(t, @as(i32, @intCast(f.o.ring)))) });
        const m = common.items.len;
        const pairs = (m - 1) / 2;
        // the largest scale whose half-sums stay integers below 2^24 (2^8 over a window's 62 pairs, 2^6 over 318)
        const shift: u8 = if (pairs * (240 << 8) < 1 << 24) 8 else 6;
        const lane_bigs = 3 * 32;
        var vec: [D]i32 = undefined;
        for (0..pairs) |j| {
            for (0..half) |i| {
                const r: i32 = if (i >= tail) 0 else @intCast((1 + 2 * rng.uintLessThan(u32, 8)) << @intCast(rng.uintLessThan(u32, 5)));
                // dim 8, long lists: each lane's first three keys 240, the rest 1, so a bf16 lane loses its 1s
                const w: i32 = if (i == 8 and pairs > lane_bigs) (if (j < lane_bigs) 240 else 1) else r;
                vec[i] = w;
                vec[half + i] = -w;
            }
            f.put(common.items[j], &vec, shift);
            for (&vec) |*x| x.* = -x.*;
            f.put(common.items[pairs + j], &vec, shift);
        }
        // one key left over (two when m is even, the second 0): +1 and its mirror -1 in the first 8 dims
        @memset(&vec, 0);
        for (0..8) |i| {
            vec[i] = 1;
            vec[half + i] = -1;
        }
        f.put(common.items[2 * pairs], &vec, 0);
    }

    fn put(f: *Fix, at: [2]usize, vec: []const i32, shift: u8) void {
        if (at[0] == 0) setKey(f.cv[at[1] * row_bytes ..][0..row_bytes], f.cs[at[1] * scale_bytes ..][0..scale_bytes], vec, shift) else setKey(f.sv[at[1] * row_bytes ..][0..row_bytes], f.ss[at[1] * scale_bytes ..][0..scale_bytes], vec, shift);
    }

    /// Gate 1's plants: a NaN query; a NaN code, +inf and -inf in rows 1 to 3's own compressed rows; +inf in a window.
    fn plant(f: *Fix) void {
        const inf = std.math.inf(f32);
        if (f.rows > 0) f.q[100] = c.toBf16(std.math.nan(f32));
        if (f.o.comp and f.ncomp > 0) {
            // three pool rows no list draws, each the first entry of rows 1 to 3
            for (f.tok) |*t| if (t.* >= pool_rows - 4 and t.* < pool_rows - 1) {
                t.* = 0;
            };
            const rope = [_]f32{ inf, -inf };
            for (0..3) |i| if (f.rows > i + 1) {
                const row = pool_rows - 2 - i;
                const v = f.cv[row * row_bytes ..][0..row_bytes];
                if (i == 0) v[7] = 0x7F else std.mem.writeInt(u16, v[nope + 2 * i ..][0..2], c.toBf16(rope[i - 1]), .little);
                f.tok[(i + 1) * max_selected] = @intCast(row);
                f.cnt[i + 1] = @max(f.cnt[i + 1], 1);
            };
        }
        if (f.rows > 4) {
            const row: usize = @intCast(@mod(f.pos(4), @as(i32, @intCast(f.o.ring))));
            std.mem.writeInt(u16, f.sv[row * row_bytes + nope + 26 ..][0..2], c.toBf16(inf), .little);
        }
    }
};

/// The e4m3 code of an integer the stress rows use (odd times a power of two, at most 15 x 16; 0).
fn codeOf(v: i32) u8 {
    if (v == 0) return 0;
    const sign: u8 = if (v < 0) 0x80 else 0;
    const a: u32 = @abs(v);
    for (0..0x7F) |code| if (e4m3(@intCast(code)) == @as(f32, @floatFromInt(a))) return sign | @as(u8, @intCast(code));
    unreachable;
}

test "e4m3 codes: 448 the largest, 0x7F NaN, subnormals in steps of 2^-9" {
    try std.testing.expectEqual(@as(f32, 448), e4m3(0x7E));
    try std.testing.expect(std.math.isNan(e4m3(0x7F)));
    try std.testing.expect(std.math.isNan(e4m3(0xFF)));
    try std.testing.expectEqual(@as(f32, 0x1p-9), e4m3(1));
    try std.testing.expectEqual(@as(f32, -1.5), e4m3(0xBC));
    try std.testing.expectEqual(@as(u32, 0x3D3504F3), @as(u32, @bitCast(scale)));
}

test "the stress rows' integers have codes, and stored rows dequantize to them exactly" {
    var values: [row_bytes]u8 = undefined;
    var scales: [scale_bytes]u8 = undefined;
    var vec: [D]i32 = undefined;
    for (&vec, 0..) |*x, i| x.* = if (i < nope) @intCast((1 + 2 * (i % 8)) << @intCast(i % 5)) else @as(i32, @intCast(i)) - 480;
    Fix.setKey(&values, &scales, &vec, 6);
    var out: [D]f64 = undefined;
    dequant(&values, &scales, &out);
    for (vec, out) |x, y| try std.testing.expectEqual(@as(f64, @floatFromInt(x * 64)), y);
}

test "a row's keys: its list in order without -1, then its window from max(lo, pos - 127), positions mod the ring" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try Fix.init(arena.allocator(), .{ .rows = 3, .n = 16 * D, .k = 4 }, .{ .heads = 16, .comp = true, .ring = 256 });
    try f.fill(.random, 1);
    f.pos0 = 250;
    f.lo[2] = 240;
    @memcpy(f.tok[2 * max_selected ..][0..4], &[_]i32{ 7, -1, 9, 7 });
    f.cnt[2] = 4;
    var list: std.ArrayList([]const f64) = .empty;
    try f.keys(2, &list);
    try std.testing.expectEqual(@as(usize, 3 + 13), list.items.len);
    try std.testing.expectEqual(f.cvf[9 * D ..].ptr, list.items[1].ptr);
    try std.testing.expectEqual(f.svf[240 * D ..].ptr, list.items[3].ptr);
    try std.testing.expectEqual(f.svf[252 * D ..].ptr, list.items[15].ptr);
    f.pos0 = 300; // pos 302: window 175..302 wraps past 255
    f.lo[2] = 0;
    try f.keys(2, &list);
    try std.testing.expectEqual(f.svf[46 * D ..].ptr, list.items[list.items.len - 1].ptr);
}

/// The worst miss over the outputs, in allowances as gate 4 counts them; a non-finite where float64 is finite is inf.
fn missBy(got: []const f64, point: []const f64, half: []const f64) f64 {
    var worst: f64 = 0;
    for (got, point, half) |g, p, h| worst = @max(worst, if (std.math.isFinite(g)) @abs(g - p) / ar.allowBf16(p, h, 0, 0) else std.math.inf(f64));
    return worst;
}

test "the stress rows: exact fp32 sums equal float64, fp16 and bf16 sums miss by 100x in every order" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try Fix.init(a, .{ .rows = 4, .n = 24 * D, .k = 512 }, .{ .heads = 24, .comp = true, .ring = 256 });
    try f.fill(.stress, 3);
    const n = f.outputs();
    const point = try a.alloc(f64, n);
    const half = try a.alloc(f64, n);
    try f.reference(p_bf16, point, half);
    const got = try a.alloc(f64, n);
    for ([_]rows_.Order{ .sequential, .pairwise, .strided }) |o| {
        try f.simulate(.f32, o, got);
        try std.testing.expectEqualSlices(f64, point, got);
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            try f.simulate(acc, o, got);
            try std.testing.expect(missBy(got, point, half) >= 100);
        }
    }
    // the leftover key: the first 8 dims are 1 / n, their mirrors -1 / n
    var list: std.ArrayList([]const f64) = .empty;
    try f.keys(0, &list);
    try std.testing.expectEqual(@as(f64, 1) / @as(f64, @floatFromInt(list.items.len)), point[f.index(0, 5, 0)]);
}

test "the float64 range holds a direct softmax with the sink, and the P32 range is narrower" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try Fix.init(a, .{ .rows = 2, .n = 16 * D, .k = 37 }, .{ .heads = 16, .comp = true, .ring = 256 });
    try f.fill(.random, 5);
    const n = f.outputs();
    const point = try a.alloc(f64, n);
    const half = try a.alloc(f64, n);
    try f.reference(p_bf16, point, half);
    // row 1, head 3, before the RoPE: a direct float64 softmax with the sink
    var list: std.ArrayList([]const f64) = .empty;
    try f.keys(1, &list);
    const q = f.qf[(1 * 16 + 3) * D ..][0..D];
    const s = try a.alloc(f64, list.items.len);
    var top: f64 = f.sink[3];
    for (list.items, s) |k, *v| {
        var dot: f64 = 0;
        for (q, k) |x, y| dot += x * y;
        v.* = dot * scale;
        top = @max(top, v.*);
    }
    var l: f64 = @exp(f.sink[3] - top);
    for (s) |*v| {
        v.* = @exp(v.* - top);
        l += v.*;
    }
    for (0..100) |d| { // NoPE dims: (1, 0) leaves them be
        var o: f64 = 0;
        for (list.items, s) |k, p| o += p * k[d];
        o /= l;
        const at = f.index(1, 3, d);
        try std.testing.expectApproxEqRel(o, point[at], 1e-12);
        try std.testing.expect(half[at] > 0 and half[at] < 0.01); // values to 7: bf16 P's 2^-8 of them, and less
    }
    const tight = try a.alloc(f64, n);
    try f.reference(0, point, tight);
    var narrower: usize = 0;
    for (half, tight) |h, t| narrower += @intFromBool(t < h);
    try std.testing.expect(narrower > n / 2);
}

test "gate 1's plants: NaN where float64 has it, and a NoPE infinity turns its pair partner NaN" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try Fix.init(a, .{ .rows = 6, .n = 24 * D, .k = 33 }, .{ .heads = 24, .comp = true, .ring = 256 });
    try f.fill(.nonfinite, 7);
    const n = f.outputs();
    const point = try a.alloc(f64, n);
    const half = try a.alloc(f64, n);
    try f.reference(p_bf16, point, half);
    var bad: usize = 0;
    for (point) |p| bad += @intFromBool(!std.math.isFinite(p));
    try std.testing.expect(bad > 0 and bad < n);
    // q[100] is row 0, head 0: every dim of that head is NaN
    try std.testing.expect(std.math.isNan(point[f.index(0, 0, 3)]));
    try std.testing.expect(std.math.isFinite(point[f.index(0, 1, 3)]));
}

test "a key of weight exactly 0 (score -inf) moves no output's range, though its value is infinite" {
    var w: [2]f64 = undefined;
    var t: [2]f64 = undefined;
    var pt: [2]f64 = undefined;
    var hf: [2]f64 = undefined;
    const inf = std.math.inf(f64);
    // key 1 scores -inf (q . k = -inf) and holds +inf in dim 1: dim 0 stays key 0's value with a finite range
    ar.headSink(&.{ 1, 1 }, &.{ 1, 0, 0, -inf }, &.{ 2, 0, 5, -inf }, 2, 2, 0.25, form(2, p_bf16), null, &w, &t, &pt, &hf);
    try std.testing.expectEqual(@as(f64, 2), pt[0]);
    try std.testing.expect(std.math.isFinite(hf[0]) and hf[0] > 0);
    try std.testing.expect(std.math.isNan(pt[1])); // 0 x inf, as P x V gives it
}

test "window-only stress rows: fp16 and bf16 sums miss by 100x in every order, fp32 ones are exact" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try Fix.init(a, .{ .rows = 4, .n = 16 * D, .k = 0 }, .{ .heads = 16, .comp = false, .ring = 256 });
    try f.fill(.stress, 3);
    const n = f.outputs();
    const point = try a.alloc(f64, n);
    const half = try a.alloc(f64, n);
    try f.reference(p_bf16, point, half);
    const got = try a.alloc(f64, n);
    for ([_]rows_.Order{ .sequential, .pairwise, .strided }) |o| {
        try f.simulate(.f32, o, got);
        try std.testing.expectEqualSlices(f64, point, got);
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            try f.simulate(acc, o, got);
            try std.testing.expect(missBy(got, point, half) >= 100);
        }
    }
}

test "a NaN score alone in its tile is skipped with the tile, as _tile's max drops it: the sink alone gives 0" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try Fix.init(a, .{ .rows = 8, .n = 16 * D, .k = 0 }, .{ .heads = 16, .comp = false, .ring = 256 });
    try f.fill(.nonfinite, 0); // seed 0: the first row at position 0, its window its own key
    try std.testing.expectEqual(@as(i32, 0), f.pos0);
    const n = f.outputs();
    const point = try a.alloc(f64, n);
    const half = try a.alloc(f64, n);
    try f.reference(p_bf16, point, half);
    try std.testing.expectEqual(@as(f64, 0), point[f.index(0, 0, 3)]); // row 0, head 0: its NaN query's only key
    try std.testing.expect(std.math.isFinite(point[f.index(0, 1, 3)]));
    try std.testing.expect(std.math.isFinite(point[f.index(1, 0, 3)])); // row 1's query is its own
}

test "headSink without a sink is head's range, bit for bit; an equal sink halves one key's value" {
    var w: [2]f64 = undefined;
    var t: [2]f64 = undefined;
    var p1: [2]f64 = undefined;
    var h1: [2]f64 = undefined;
    var p2: [2]f64 = undefined;
    var h2: [2]f64 = undefined;
    const k = [_]f64{ 1, 2, 3, 4 };
    ar.head(&.{ 1, 0.5 }, &k, &k, 2, 2, 0.25, form(2, p_bf16), &w, &t, &p1, &h1);
    ar.headSink(&.{ 1, 0.5 }, &k, &k, 2, 2, 0.25, form(2, p_bf16), null, &w, &t, &p2, &h2);
    try std.testing.expectEqualSlices(f64, &p1, &p2);
    try std.testing.expectEqualSlices(f64, &h1, &h2);
    // one key of score 0.5 and a sink of 0.5: o is half the key's value, and the sink widens the range
    ar.headSink(&.{ 1, 0 }, &.{ 2, 0 }, &.{ 6, 8 }, 1, 2, 0.25, form(1, p_bf16), 0.5, &w, &t, &p2, &h2);
    try std.testing.expectEqualSlices(f64, &.{ 3, 4 }, &p2);
    ar.head(&.{ 1, 0 }, &.{ 2, 0 }, &.{ 6, 8 }, 1, 2, 0.25, form(1, p_bf16), &w, &t, &p1, &h1);
    try std.testing.expect(h2[0] > h1[0] * 0.5);
}
