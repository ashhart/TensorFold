//! XPU_ATTN_PREF decode attention (attn_pref or attn_pref8, attn_tail, attn_merge2): geometry, bounds and controls.
const std = @import("std");
const c = @import("contract.zig");
const rows = @import("rows.zig");
const attn = @import("xpu_attn_ref.zig");

pub const premin = 1024; // decode.cl's PREMIN
pub const prew = 16; // decode.cl's PREW
pub const chunk = 128; // the chunk size the registrations run: XPU_ATTN_PREF=128
const split = attn.split;
const kv_width = attn.kv_width;
const head_dim = attn.head_dim;

/// decode.cl's pref_base: the row at `pos` reads its keys below it from prefix chunks.
pub fn prefBase(pos: usize, ch: usize) usize {
    return if (pos < premin + prew) 0 else ((pos - prew) / ch) * ch;
}

/// The chunks a round whose rows reach position `top` launches (forward's nch); 0 keeps attn_decode.
pub fn chunksAt(top: usize, ch: usize) usize {
    return if (ch != 0 and top >= premin + 16) (top - 16) / ch else 0;
}

/// The tail slices a round launches: the most any row uses past its prefix.
pub fn tailSlices(ch: usize) usize {
    return (@max(ch, premin) + 16 + split - 1) / split;
}

/// A round's launches: chunk size, chunks and tail slices launched, and the base attn_tail gets (ch; a control 0).
pub const Plan = struct { ch: usize, nch: usize, nst: usize, tail_pre: usize };

/// The registered plan of a one-stream round at p0 (rows up to p0 + 15), or a planted control's.
pub fn plan(p0: usize, ch: usize, drop_chunk: bool, tail_from_zero: bool) Plan {
    const nch = chunksAt(p0 + 15, ch);
    return .{ .ch = ch, .nch = if (drop_chunk) nch - 1 else nch, .nst = tailSlices(ch), .tail_pre = if (tail_from_zero) 0 else ch };
}

/// How often attn_merge2 weighs each key of the row at `last` (w.len = last + 1), from the kernels' index arithmetic.
pub fn counts(last: usize, p: Plan, w: []u8) error{UnwrittenPartial}!void {
    @memset(w, 0);
    const pb = prefBase(last, p.ch);
    const nc = pb / p.ch;
    for (0..nc) |ci| {
        if (ci >= p.nch) continue; // a chunk the launch skipped: zero partials, weightless
        for (ci * p.ch..(ci + 1) * p.ch) |j| w[j] += 1;
    }
    const used = (last - pb) / split + 1; // the slices attn_merge2 reads
    if (used > p.nst) return error.UnwrittenPartial;
    const tb = if (p.tail_pre != 0) prefBase(last, p.tail_pre) else 0;
    for (0..@min(used, p.nst)) |sp| {
        const j0 = sp * split + tb;
        if (j0 > last) continue;
        for (j0..@min(j0 + split, last + 1)) |j| w[j] += 1;
    }
}

/// served shapes: k is the root's visible keys (p0 + 1); every one launches prefix chunks at the registered chunk.
pub const served = [_]c.Shape{
    .{ .rows = 1, .n = attn.width, .k = 1041 }, // the root at pref_base 1024: the single-shape gates and controls
    .{ .rows = 16, .n = attn.width, .k = 1041 },
    .{ .rows = 1, .n = attn.width, .k = 1026 }, // the first round with chunks: every row still on its tail
    .{ .rows = 16, .n = attn.width, .k = 1026 },
    .{ .rows = 4, .n = attn.width, .k = 1040 },
    .{ .rows = 1, .n = attn.width, .k = 1042 },
    .{ .rows = 1, .n = attn.width, .k = 1168 },
    .{ .rows = 16, .n = attn.width, .k = 1168 },
    .{ .rows = 1, .n = attn.width, .k = 1169 }, // position 1168: pref_base moves to 1152
    .{ .rows = 4, .n = attn.width, .k = 8193 },
    .{ .rows = 16, .n = attn.width, .k = 8193 },
    .{ .rows = 1, .n = attn.width, .k = 32769 },
    .{ .rows = 16, .n = attn.width, .k = 32769 },
};

pub const Cache = enum { bf16, int8 };

/// The fp32 chain (chunk DPAS, tail slices, merge2) as attn's, then the probabilities' bf16 rounding as fp32 steps.
fn chain(s: c.Shape) usize {
    const nch = chunksAt(s.k - 1 + 15, chunk);
    return 16 + 4 + 2 * @max(split, chunk / 16) + 2 * (nch + tailSlices(chunk));
}

/// bf16 P on 2^-8 each: |out - want| <= 2u/(1-u) mag, which (2^17 + 2^10) fp32 roundings cover.
fn depthBf16(s: c.Shape) usize {
    return chain(s) + (1 << 17) + (1 << 10);
}

/// attn_pref8 also rounds P times the value scale to bf16: (3u + u^2)/(1-u) mag, under 3 * 2^16 + 2^12 fp32 roundings.
fn depthInt8(s: c.Shape) usize {
    return chain(s) + 3 * (1 << 16) + (1 << 12);
}

pub fn spec(cache: Cache) c.Spec {
    return .{
        .name = switch (cache) {
            .bf16 => "xpu attn_pref + attn_tail + attn_merge2 (XPU_ATTN_PREF=128, bf16 cache, tree)",
            .int8 => "xpu attn_pref8 + attn_tail + attn_merge2 (XPU_ATTN_PREF=128, int8 cache, tree)",
        },
        .accum = .f32,
        .depth = if (cache == .bf16) depthBf16 else depthInt8,
        .ops = if (cache == .bf16) 8 else 10,
        .out = .bf16,
        .tiles = .{ .{ .size = 16 }, .{}, .{ .size = premin + prew + chunk, .min = premin + 2 } },
        .served = &served,
    };
}

/// A shape the opt-in serves: attention's, with a round that launches chunks.
pub fn valid(s: c.Shape) bool {
    return attn.valid(s) and chunksAt(s.k - 1 + 15, chunk) > 0;
}

/// The float64 attention when key j of each row counts as often as `p` merges it; mag as attn's reference.
pub fn reference(f: attn.Fixture, p: Plan, want: []f64, mag: []f64) !void {
    const n = f.shape.k + f.shape.rows;
    const w = try f.a.alloc(u8, n);
    defer f.a.free(w);
    const e = try f.a.alloc(f64, n);
    defer f.a.free(e);
    for (0..f.shape.rows) |t| {
        const last = f.keys(t) - 1;
        try counts(last, p, w[0 .. last + 1]);
        for (0..attn.q_heads) |h| {
            const hk = h / (attn.q_heads / attn.kv_heads);
            var top: f64 = -std.math.inf(f64);
            for (e[0 .. last + 1], 0..) |*s, j| {
                var dot: f64 = 0;
                const kr = f.keyRow(t, j);
                for (0..head_dim) |d| dot += @as(f64, c.fromBf16(f.q[(t * attn.q_heads + h) * head_dim + d])) * c.fromBf16(f.k[(kr * attn.kv_heads + hk) * head_dim + d]);
                s.* = dot * attn.scale;
                if (w[j] != 0) top = if (std.math.isNan(s.*) or std.math.isNan(top)) std.math.nan(f64) else @max(top, s.*);
            }
            var den: f64 = 0;
            for (e[0 .. last + 1], w[0 .. last + 1]) |*s, k| {
                s.* = if (k == 0) 0 else @as(f64, @floatFromInt(k)) * @exp(s.* - top);
                den += s.*;
            }
            const at = (t * attn.q_heads + h) * head_dim;
            @memset(want[at..][0..head_dim], 0);
            @memset(mag[at..][0..head_dim], 0);
            for (e[0 .. last + 1], 0..) |s, j| {
                if (w[j] == 0) continue;
                for (0..head_dim) |d| {
                    const term = s / den * c.fromBf16(f.v[(f.keyRow(t, j) * attn.kv_heads + hk) * head_dim + d]);
                    want[at + d] += term;
                    mag[at + d] += @abs(term);
                }
            }
        }
    }
}

/// The int8 cache attn_pref8 and attn_tail read: per (position, K/V head) 256 int8 then, past cap rows, f32 scales.
pub const Int8 = struct { kc: []u8, vc: []u8, cap: usize };

fn pow2(e: i32) f32 {
    return std.math.ldexp(@as(f32, 1), e);
}

/// Refills f.k and f.v as int8 times power-of-two scales (exact in bf16) and returns the device cache bytes.
pub fn int8Cache(a: std.mem.Allocator, f: *attn.Fixture, fill: rows.Fill, seed: u64) !Int8 {
    const cap = f.shape.k - 1 + f.shape.rows;
    var out: Int8 = .{ .kc = try a.alloc(u8, cap * (kv_width + 4 * attn.kv_heads)), .vc = undefined, .cap = cap };
    errdefer a.free(out.kc);
    out.vc = try a.alloc(u8, out.kc.len);
    var prng = std.Random.DefaultPrng.init(seed ^ 0x8b8b);
    const rng = prng.random();
    for (0..cap) |pos| for (0..attn.kv_heads) |hk| {
        const row = pos * attn.kv_heads + hk;
        var ks: f32 = pow2(-7 - @as(i32, @intCast((pos * 3 + hk) % 3)));
        var vs: f32 = pow2(-6 - @as(i32, @intCast((pos + 2 * hk) % 3)));
        if (fill == .stress) { // q = k = 0 and one value a row: v = 8 * int8, exact
            ks = 1;
            vs = 8;
        }
        if (fill == .nonfinite and pos == 0 and hk == 1) vs = std.math.inf(f32);
        std.mem.writeInt(u32, out.kc[cap * kv_width + 4 * row ..][0..4], @bitCast(ks), .little);
        std.mem.writeInt(u32, out.vc[cap * kv_width + 4 * row ..][0..4], @bitCast(vs), .little);
        for (0..head_dim) |d| {
            const i = row * head_dim + d;
            var kq: i8 = rng.intRangeAtMost(i8, -127, 127);
            var vq: i8 = rng.intRangeAtMost(i8, -127, 127);
            if (fill == .stress) {
                kq = 0;
                vq = @intFromFloat(c.fromBf16(f.v[i]) / 8);
            }
            if (fill == .nonfinite and pos == 0 and hk == 1 and vq == 0) vq = 1; // infinite scale times nonzero int8
            out.kc[i] = @bitCast(kq);
            out.vc[i] = @bitCast(vq);
            f.k[i] = c.toBf16(@as(f32, @floatFromInt(kq)) * ks);
            f.v[i] = c.toBf16(@as(f32, @floatFromInt(vq)) * vs);
        }
    };
    return out;
}

fn fixture(s: c.Shape, fill: rows.Fill, seed: u64) !attn.Fixture {
    var f = try attn.Fixture.init(std.testing.allocator, s);
    f.fill(fill, seed);
    return f;
}

test "XPU attention: prefix chunks and tail slices weigh every visible key once, within the launched slices" {
    var w: [40000]u8 = undefined;
    const far = [_]usize{ 2000, 4111, 4112, 8192, 8193, 16000, 32769, 35000 };
    for ([_]usize{ 64, 96, 128, 1024, 4096 }) |ch| {
        for (0..275 + far.len) |i| {
            const p0 = if (i < 275) 1025 + i else far[i - 275];
            const p = plan(p0, ch, false, false);
            if (p.nch == 0) continue; // the round stays on attn_decode
            for (p0..p0 + 16) |last| {
                try counts(last, p, w[0 .. last + 1]);
                for (w[0 .. last + 1]) |x| try std.testing.expectEqual(@as(u8, 1), x);
                try std.testing.expect(prefBase(last, ch) / ch <= p.nch);
            }
        }
        try std.testing.expectEqual(@as(usize, 0), chunksAt(1024 + 15, ch)); // p0 1024 stays on attn_decode
    }
}

test "XPU attention: prefix controls drop a chunk or re-read the prefix, past the bound at their first shape" {
    for ([_]Cache{ .bf16, .int8 }) |cache| {
        for ([_][2]bool{ .{ true, false }, .{ false, true } }) |plant| {
            const name = if (plant[0]) "control: xpu prefix attention dropping its last chunk" else "control: xpu attn_tail from key 0, without its prefix base";
            const s = served[0];
            var f = try fixture(s, .random, std.hash.Wyhash.hash(0x6b63, name));
            defer f.deinit();
            if (cache == .int8) {
                const q8 = try int8Cache(std.testing.allocator, &f, .random, std.hash.Wyhash.hash(0x6b63, name));
                std.testing.allocator.free(q8.kc);
                std.testing.allocator.free(q8.vc);
            }
            var want: [attn.width]f64 = undefined;
            var mag: [attn.width]f64 = undefined;
            var got: [attn.width]f64 = undefined;
            var gmag: [attn.width]f64 = undefined;
            try f.reference(&want, &mag);
            try reference(f, plan(s.k - 1, chunk, false, false), &got, &gmag);
            for (want, got) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-12);
            try reference(f, plan(s.k - 1, chunk, plant[0], plant[1]), &got, &gmag);
            var worst: f64 = 0;
            for (want, mag, got) |x, m, y| worst = @max(worst, @abs(y - x) / c.bound(spec(cache), s, x, m));
            try std.testing.expect(worst > 1);
        }
    }
}

test "XPU attention: prefix bounds cover bf16 probabilities, and the int8 cache's second rounding" {
    const u: f64 = 0x1p-8;
    var fp32 = spec(.bf16);
    fp32.depth = chain;
    for (served) |s| {
        const b16 = c.bound(spec(.bf16), s, 0, 1) - c.bound(fp32, s, 0, 1);
        const b8 = c.bound(spec(.int8), s, 0, 1) - c.bound(fp32, s, 0, 1);
        try std.testing.expect(b16 >= 2 * u / (1 - u));
        try std.testing.expect(b8 >= (3 * u + u * u) / (1 - u));
    }
    // bf16 probabilities on a fixture, merged in float64: inside the registered bound, and not inside attn's
    var f = try fixture(served[0], .random, 0x6b63);
    defer f.deinit();
    var want: [attn.width]f64 = undefined;
    var mag: [attn.width]f64 = undefined;
    try f.reference(&want, &mag);
    var worst: f64 = 0;
    var old: f64 = 0;
    const last = f.keys(0) - 1;
    for (0..attn.q_heads) |h| {
        const hk = h / 6;
        var s: [1042]f64 = undefined;
        var top: f64 = -std.math.inf(f64);
        for (s[0 .. last + 1], 0..) |*x, j| {
            var dot: f64 = 0;
            for (0..head_dim) |d| dot += @as(f64, c.fromBf16(f.q[h * head_dim + d])) * c.fromBf16(f.k[(f.keyRow(0, j) * attn.kv_heads + hk) * head_dim + d]);
            x.* = dot * attn.scale;
            top = @max(top, x.*);
        }
        var den: f64 = 0;
        for (s[0 .. last + 1], 0..) |*x, j| {
            const e = @exp(x.* - top);
            x.* = if (j < prefBase(last, chunk)) c.fromBf16(c.toBf16(@floatCast(e))) else e;
            den += x.*;
        }
        for (0..head_dim) |d| {
            var num: f64 = 0;
            for (s[0 .. last + 1], 0..) |x, j| num += x * c.fromBf16(f.v[(f.keyRow(0, j) * attn.kv_heads + hk) * head_dim + d]);
            const i = h * head_dim + d;
            const got = num / den;
            worst = @max(worst, @abs(got - want[i]) / c.bound(spec(.bf16), served[0], want[i], mag[i]));
            old = @max(old, @abs(got - want[i]) / c.bound(attn.spec(), served[0], want[i], mag[i]));
        }
    }
    try std.testing.expect(worst <= 1 and old > 1);
}

test "XPU attention: the int8 cache dequantizes to the fixture's keys and values exactly" {
    for ([_]rows.Fill{ .random, .nonfinite, .stress }) |fill| {
        var f = try fixture(served[0], fill, 0x6b63);
        defer f.deinit();
        const q8 = try int8Cache(std.testing.allocator, &f, fill, 0x6b63);
        defer std.testing.allocator.free(q8.kc);
        defer std.testing.allocator.free(q8.vc);
        for (0..q8.cap * attn.kv_heads) |row| {
            const ks: f32 = @bitCast(std.mem.readInt(u32, q8.kc[q8.cap * kv_width + 4 * row ..][0..4], .little));
            const vs: f32 = @bitCast(std.mem.readInt(u32, q8.vc[q8.cap * kv_width + 4 * row ..][0..4], .little));
            for (row * head_dim..(row + 1) * head_dim) |i| {
                try std.testing.expectEqual(@as(f32, @floatFromInt(@as(i8, @bitCast(q8.kc[i])))) * ks, c.fromBf16(f.k[i]));
                const v = @as(f32, @floatFromInt(@as(i8, @bitCast(q8.vc[i])))) * vs;
                try std.testing.expectEqual(c.classOf(v), c.classOf(c.fromBf16(f.v[i])));
                if (std.math.isFinite(v)) try std.testing.expectEqual(v, c.fromBf16(f.v[i]));
            }
        }
        if (fill == .nonfinite) try std.testing.expect(std.math.isInf(c.fromBf16(f.v[kv_width / attn.kv_heads])));
    }
}
