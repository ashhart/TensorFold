//! Host models of HIP-CONV-S4/D4 under HIP-RESID, the rewind, HIP-SIGMOID-Z and HIP-ROUTE-ID, and their cells.
const std = @import("std");
const bf = @import("bf16_round");
const core = @import("core");
const K = @import("inkling2_conv_hip");

const Accum = core.contract.spec.Accum;
const Rows = core.contract.rows.Order;

/// The contract's geometries: Inkling 2 Mini's and tiny-inkling2-mini's, as hip_conv_test.zig reads each config.
pub const geometries = [2]K.Geometry{
    .{ .hidden = 2304, .local_kv = 1024, .global_kv = 1024, .global_heads = 8, .experts = 128, .topk = 8, .scale = 8, .visits = 48 },
    .{ .hidden = 256, .local_kv = 256, .global_kv = 256, .global_heads = 2, .experts = 16, .topk = 4, .scale = 8, .visits = 30 },
};

/// binary32(sqrt 5), HIP-CONV-S4's divisor; HIP-CONV-D4 divides by 3.
pub const sqrt5: f32 = 2.2360679774997896;

/// v's bf16 bits, round to nearest even and every NaN 0x7fc0, as zmath.hpp's tobf.
pub fn tobf(v: f32) u16 {
    if (std.math.isNan(v)) return 0x7fc0;
    return bf.bits(v);
}

pub fn roundbf(v: f32) f32 {
    return bf.value(tobf(v));
}

/// One conv site as the host model takes it (hip_conv.zig's Site over host slices).
pub const Site = struct {
    c: usize,
    mode: K.Mode,
    /// bf16 [rows][c].
    x: []const u16,
    /// f32 [3][c], oldest first.
    state: []const f32,
    /// Static bf16 [c][4], or a dynamic conv's static part [4][c].
    w: []const u16,
    /// A dynamic conv's bf16 taps [rows][heads][4].
    dyn: ?[]const u16 = null,
    heads: usize = 0,
    /// Mode t's bf16 p [rows][c]; null at a block boundary.
    base: ?[]const u16 = null,
    /// Mode p's f32 t [rows][c].
    resid: ?[]const f32 = null,
};

/// What a site writes: bf16 out (modes y and p), f32 t (mode t), its new state and, recorded, each row's input.
pub const Outs = struct { out: []u16 = &.{}, t: []f32 = &.{}, state: []f32, hist: ?[]f32 = null };

/// A row's four taps in stored order, the inputs they multiply and the divisor.
pub const Taps = struct { w: [4]f32, a: [4]f32, div: f32 };

/// HIP-CONV-S4/D4's sum and epilogue: from +0, @mulAdd a tap in stored order, + x, then / div (or a control's).
pub fn chain(p: K.Plant, tp: Taps, x: f32) f32 {
    var s: f32 = if (p == .x_first) x else 0;
    for (0..4) |j| {
        const i = if (p == .reversed) 3 - j else j;
        s = if (p == .unfused) s + tp.w[i] * tp.a[i] else @mulAdd(f32, tp.w[i], tp.a[i], s);
    }
    if (p != .x_first) s = s + x;
    return if (p == .recip) s * (1 / tp.div) else s / tp.div;
}

/// Channel c's taps at a row, h its three earlier inputs oldest first; a dynamic weight is bf16 static + bf16 tap.
pub fn taps(p: K.Plant, s: Site, c: usize, row: usize, h: [3]f32, x: f32) Taps {
    if (s.dyn) |dyn| {
        const head = c / (s.c / s.heads);
        const d = dyn[(row * s.heads + head) * 4 ..][0..4];
        var w: [4]f32 = undefined;
        for (&w, 0..) |*v, lag| {
            const sum = bf.value(s.w[lag * s.c + c]) + bf.value(d[lag]);
            v.* = if (p == .wsum_bf16) roundbf(sum) else sum;
        }
        return .{ .w = w, .a = .{ x, h[2], h[1], h[0] }, .div = 3 };
    }
    const w = s.w[c * 4 ..][0..4];
    return .{ .w = .{ bf.value(w[0]), bf.value(w[1]), bf.value(w[2]), bf.value(w[3]) }, .a = .{ h[0], h[1], h[2], x }, .div = sqrt5 };
}

/// HIP-RESID: mode y out = bf16(y); t = f32(p) + bf16(y), bf16(y) alone at a boundary; p out = bf16(t + bf16(y)).
pub fn epilogue(p: K.Plant, s: Site, o: Outs, at: usize, y: f32) void {
    const yb = if (p == .raw_y) y else roundbf(y);
    switch (s.mode) {
        .y => o.out[at] = tobf(y),
        .t => o.t[at] = if (s.base) |b| bf.value(b[at]) + yb else if (p == .zero_base) zero + yb else yb,
        .p => o.out[at] = tobf(s.resid.?[at] + yb),
    }
}

/// The +0 the zero_base control adds at a boundary, a runtime value so nothing folds it away.
var zero: f32 = 0;

/// One site's rows in order, each channel's state carried; the state_late control keeps it one row behind.
pub fn conv(p: K.Plant, s: Site, rows: usize, o: Outs) void {
    const C = s.c;
    for (0..C) |c| {
        var h = [3]f32{ s.state[c], s.state[C + c], s.state[2 * C + c] };
        var gone: f32 = 0;
        for (0..rows) |row| {
            const at = row * C + c;
            const x = bf.value(s.x[at]);
            if (o.hist) |hist| hist[at] = x;
            epilogue(p, s, o, at, chain(p, taps(p, s, c, row, h, x), x));
            gone = h[0];
            h = .{ h[1], h[2], x };
        }
        const keep = if (p == .state_late) [3]f32{ gone, h[0], h[1] } else h;
        for (keep, 0..) |v, i| o.state[i * C + c] = v;
    }
}

/// A rewind of one site of c channels: its state becomes the last three of (backup's three, the kept hist rows).
pub fn rewind(p: K.RewindPlant, c: usize, backup: []const f32, hist: []const f32, kept: usize, state: []f32) void {
    for (0..3) |k| {
        const i = @as(isize, @intCast(kept + k)) - 3 + @intFromBool(p == .late);
        const row = if (i < 0) backup[@as(usize, @intCast(3 + i)) * c ..][0..c] else hist[@as(usize, @intCast(i)) * c ..][0..c];
        @memcpy(state[k * c ..][0..c], row);
    }
}

/// HIP-SIGMOID-Z: 1 / (1 + zexp(-d)), zmath.hpp's zexp being Zig 0.17's f32 @exp, the division correctly rounded.
pub fn sigmoid(d: f32) f32 {
    return 1 / (1 + @exp(-d));
}

/// HIP-ROUTE-ID's rank: v at i before bv at bi if only v is NaN, both are and i < bi, v > bv, or equal at a lower id.
pub fn before(p: K.RoutePlant, v: f32, i: usize, bv: f32, bi: usize) bool {
    const vn = std.math.isNan(v);
    const bn = std.math.isNan(bv);
    if (p == .nan_last) {
        if (vn != bn) return bn; // a total order with every NaN after every number
        if (vn) return i < bi;
    } else {
        if (vn != bn) return vn;
        if (vn) return i < bi;
    }
    return v > bv or (v == bv and (if (p == .high_id) i > bi else i < bi));
}

/// The denominator's epsilon, binary32(1e-20).
pub const eps: f32 = 1e-20;

/// One route as the host model takes it: f32 dots [rows][experts] and the f32 bias; ids and weights are [rows][topk].
pub const Route = struct { dots: []const f32, bias: []const f32, rows: usize, experts: usize, topk: usize, scale: f32 };

/// Each row's top-k under HIP-ROUTE-ID, stored in ascending id, weighted (score / den) * scale under HIP-SIGMOID-Z.
pub fn route(p: K.RoutePlant, c: Route, ids: []i32, weights: []f32) void {
    var score: [K.max_experts]f32 = undefined;
    var key: [K.max_experts]f32 = undefined;
    for (0..c.rows) |r| {
        const d = c.dots[r * c.experts ..][0..c.experts];
        for (d, 0..) |v, e| {
            score[e] = sigmoid(v);
            key[e] = score[e] + c.bias[e];
        }
        var taken: [K.max_experts]bool = @splat(false);
        var sel: [K.max_topk]usize = undefined;
        for (sel[0..c.topk]) |*pick| {
            var best: ?usize = null;
            for (0..c.experts) |e| {
                if (taken[e]) continue;
                if (best == null or before(p, key[e], e, key[best.?], best.?)) best = e;
            }
            pick.* = best.?;
            taken[best.?] = true;
        }
        var sorted = sel;
        std.mem.sort(usize, sorted[0..c.topk], {}, std.sort.asc(usize));
        var den: f32 = if (p == .eps_first) eps else 0;
        for ((if (p == .sel_den or p == .sel_order) sel else sorted)[0..c.topk]) |e| den += score[e];
        if (p != .eps_first) den += eps;
        const stored = if (p == .sel_order) sel else sorted;
        for (stored[0..c.topk], 0..) |e, j| {
            ids[r * c.topk + j] = @intCast(e);
            weights[r * c.topk + j] = score[e] / den * c.scale;
        }
    }
}

// The conv cells: channel c's three earlier inputs (its state), its four static weights and its x at row 0.
pub const Cell = struct { h: [3]f32, w: [4]f32, x: f32, taps: [4]f32 = @splat(0) };

const big: f32 = 0x1p24;

/// HIP-CONV-S4's cells, channels 0 to 3 of a static site, oldest tap first.
pub const s4_cells = [_]Cell{
    // chain: 2^24 + 1 rounds to 2^24, so stored order gives 1 + x = 2; reversed 3; x first 1
    .{ .h = .{ big, 1, -big }, .w = .{ 1, 1, 1, 1 }, .x = 1 },
    // overflow: -2^127 then fmaf(2^64, 2^64) ends at 2^127; the product rounded first is inf
    .{ .h = .{ 0x1p64, 0x1p64, 0 }, .w = .{ -0x1p63, 0x1p64, 0, 0 }, .x = 0 },
    // a signed zero: -2^-149 / sqrt 5 rounds to -0, so a boundary's t is -0 where +0 + bf16(y) is +0
    .{ .h = .{ 0x1p-74, 0, 0 }, .w = .{ -0x1p-75, 0, 0, 0 }, .x = 0 },
    // recip: v = 0x3f9d1573, whose v / sqrt 5 is a bf16 tie (to even) and v * (1 / sqrt 5) just past it
    .{ .h = .{ 21 * 0x1p-15, 115 * 0x1p-23, 0 }, .w = .{ 1, 1, 0, 0 }, .x = 1.2265625 },
};

/// HIP-CONV-D4's cells, lag 0 first: channel 0 of head 0 (its row-0 taps 0, 2^-20, -2^-20, 0), then head 1's.
pub const d4_cells = [_]Cell{
    // fmaf: (1 + 2^-20)(1 + 2^-7) less its f32 rounding leaves -2^-27; products rounded first or bf16 weights leave 0
    .{ .h = .{ 0, 1 + 0x1p-7, 1 + 0x1p-7 }, .w = .{ 0, 1, -1, 0 }, .x = 0, .taps = .{ 0, 0x1p-20, -0x1p-20, 0 } },
    // chain: 2^24 x, + h2, - 2^24 h1, + h0 in lag order gives 1 + x = 2; oldest first 3; x first 1
    .{ .h = .{ 1, big, 1 }, .w = .{ big, 1, -1, 1 }, .x = 1 },
    // recip: v = 0x3ff53fff, whose v / 3 rounds down to bf16 and v * (1 / 3) is a tie that rounds up
    .{ .h = .{ 0, -0x1p-23, 0x1p-9 }, .w = .{ 0, 1, 1, 0 }, .x = 1.9140625 },
};

/// Mode p's cell: t = 0x3f800025 against the chain cell's y = 2 / sqrt 5, where t + bf16(y) and t + y round apart.
pub const p_cell_t: f32 = @bitCast(@as(u32, 0x3f800025));

/// Gate 4's stress row: products and x as +1, +2^16, +1, -2^16, -1 in chain order (static then dynamic), exact in fp32.
pub const stress_s4: Cell = .{ .h = .{ 1, 0x1p16, 1 }, .w = .{ 1, 1, 1, 0x1p16 }, .x = -1 };
pub const stress_d4: Cell = .{ .h = .{ 1, 1, 0x1p16 }, .w = .{ -1, 1, 1, -0x1p16 }, .x = -1 };

/// Gate 4: one row's output with its taps' products exact in float64, the adds in `acc` and `order`, x last.
pub fn simulate(acc: Accum, order: Rows, tp: Taps, x: f32, terms: *[5]f64) f32 {
    for (terms[0..4], tp.w, tp.a) |*v, w, a| v.* = @as(f64, w) * @as(f64, a);
    terms[4] = x;
    return roundbf(@as(f32, @floatCast(core.contract.rows.sumIn(acc, order, terms))) / tp.div);
}

// The router's cells: rows 0 to 4 of a call, each over the call's experts, with `bias` below.

/// The bias every route call shares: five values a sixteenth apart, so equal keys come in groups.
pub fn bias(e: usize) f32 {
    return @as(f32, @floatFromInt(@as(i32, @intCast((e * 7) % 5)) - 2)) / 16;
}

/// Dots where gfx1151's expf (ROCm's ocml) and zexp give different sigmoids.
pub const expf_dots = [_]u32{ 0x3ea5f266, 0x3ea5f389, 0x3ea5f6f2, 0x3ea9b28c, 0x3ea9b656, 0x3e904e69, 0x3e942181, 0x3e942305 };

/// Cell row r's dots: 0 ties, 1 NaNs, 2 last-id 1, 3 eps-scale, 4 expf dots, 5 non-contiguous multi-slot picks.
pub fn cellRow(row: usize, d: []f32) void {
    const n = d.len;
    switch (row) {
        0 => @memset(d, 0),
        1 => {
            d[1] = std.math.nan(f32);
            d[n - 3] = -std.math.nan(f32);
        },
        2 => {
            @memset(d, -17.33);
            d[n - 1] = 30;
        },
        3 => @memset(d, -47),
        4 => {
            @memset(d, -30);
            for (expf_dots, 0..) |v, e| d[e] = @bitCast(v);
        },
        5 => {
            @memset(d, -30);
            const picks: []const usize = if (n >= 128) &.{ 0, 17, 33, 50, 65, 82, 98, 115 } else &.{ 0, 5, 11, 14 };
            for (picks, 0..) |e, i| d[e] = @floatFromInt(i + 1);
        },
        else => {},
    }
}

pub const cell_rows = 6;

const t = std.testing;

fn s4(p: K.Plant, cell: Cell) f32 {
    return chain(p, .{ .w = cell.w, .a = .{ cell.h[0], cell.h[1], cell.h[2], cell.x }, .div = sqrt5 }, cell.x);
}

fn d4(p: K.Plant, cell: Cell) f32 {
    var w: [4]f32 = undefined;
    for (&w, cell.w, cell.taps) |*v, s, tap| v.* = if (p == .wsum_bf16) roundbf(s + tap) else s + tap;
    return chain(p, .{ .w = w, .a = .{ cell.x, cell.h[2], cell.h[1], cell.h[0] }, .div = 3 }, cell.x);
}

fn bits(v: f32) u32 {
    return @bitCast(v);
}

test "the cells' values are bf16, so a site's state, weights, taps and x can hold them" {
    for (s4_cells ++ d4_cells ++ [_]Cell{ stress_s4, stress_d4 }) |cell| {
        for ([_][]const f32{ &cell.h, &cell.w, &cell.taps, &.{cell.x} }) |list| for (list) |v| try t.expectEqual(bits(v), bits(bf.value(bf.bits(v))));
    }
}

test "HIP-CONV-S4 sums the taps in stored order from +0, then adds x: the chain cell gives 2, reversed 3, x first 1" {
    const c = s4_cells[0];
    try t.expectEqual(bits(@as(f32, 2) / sqrt5), bits(s4(.served, c)));
    try t.expectEqual(bits(@as(f32, 3) / sqrt5), bits(s4(.reversed, c)));
    try t.expectEqual(bits(@as(f32, 1) / sqrt5), bits(s4(.x_first, c)));
    for ([_]K.Plant{ .reversed, .x_first }) |p| try t.expect(tobf(s4(.served, c)) != tobf(s4(p, c)));
}

test "HIP-CONV-S4 divides by binary32(sqrt 5) with one correctly rounded division, which x * (1 / sqrt 5) misses" {
    try t.expectEqual(@as(u32, 0x400f1bbd), bits(sqrt5));
    const c = s4_cells[3];
    try t.expectEqual(@as(u16, 0x3f0c), tobf(s4(.served, c)));
    try t.expectEqual(@as(u16, 0x3f0d), tobf(s4(.recip, c)));
    try t.expectEqual(@as(u32, 0x3f0c8000), bits(s4(.served, c)));
}

test "HIP-CONV-S4 fuses each product into its add: the overflow cell ends finite, products rounded first give inf" {
    const c = s4_cells[1];
    try t.expectEqual(bits(0x1p127 / sqrt5), bits(s4(.served, c)));
    try t.expect(std.math.isInf(s4(.unfused, c)));
}

test "HIP-CONV-D4 weights each lag with bf16 static + bf16 tap in one f32 add, lag 0 first, and divides by 3" {
    const f = d4_cells[0];
    try t.expectEqual(bits(-0x1p-27 / @as(f32, 3)), bits(d4(.served, f)));
    for ([_]K.Plant{ .unfused, .wsum_bf16 }) |p| try t.expectEqual(@as(u32, 0), bits(d4(p, f)));
    try t.expectEqual(bits(0x1p-27 / @as(f32, 3)), bits(d4(.reversed, f)));
    const c = d4_cells[1];
    try t.expectEqual(bits(@as(f32, 2) / 3), bits(d4(.served, c)));
    try t.expectEqual(bits(@as(f32, 1)), bits(d4(.reversed, c)));
    try t.expectEqual(bits(@as(f32, 1) / 3), bits(d4(.x_first, c)));
    const r = d4_cells[2];
    try t.expectEqual(@as(u16, 0x3f23), tobf(d4(.served, r)));
    try t.expectEqual(@as(u16, 0x3f24), tobf(d4(.recip, r)));
}

test "HIP-CONV-D4 through a site: each head's channels take that head's taps, lag 0 first" {
    // channels 0 and 1 are head 0's (taps 0, 2^-20, -2^-20, 0), 2 and 3 head 1's (taps 0)
    const cells = [4]Cell{ d4_cells[0], d4_cells[2], d4_cells[1], d4_cells[2] };
    var x: [4]u16 = undefined;
    var w: [16]u16 = undefined;
    var st: [12]f32 = undefined;
    for (cells, 0..) |cell, c| {
        x[c] = bf.bits(cell.x);
        for (0..4) |lag| w[lag * 4 + c] = bf.bits(cell.w[lag]);
        for (0..3) |i| st[i * 4 + c] = cell.h[i];
    }
    var dyn: [8]u16 = @splat(0);
    for (d4_cells[0].taps, 0..) |v, lag| dyn[lag] = bf.bits(v);
    var out: [4]u16 = undefined;
    var next: [12]f32 = undefined;
    const site: Site = .{ .c = 4, .mode = .y, .x = &x, .state = &st, .w = &w, .dyn = &dyn, .heads = 2 };
    conv(.served, site, 1, .{ .out = &out, .state = &next });
    const zero_taps = [_]Cell{ d4_cells[2], d4_cells[1], d4_cells[2] };
    try t.expectEqual(tobf(d4(.served, cells[0])), out[0]);
    try t.expectEqual(tobf(-0x1p-27 / @as(f32, 3)), out[0]);
    for (zero_taps, 1..) |cell, c| {
        var plain = cell;
        if (c == 1) plain.taps = d4_cells[0].taps; // channel 1 is head 0's
        try t.expectEqual(tobf(d4(.served, plain)), out[c]);
    }
    for ([_]K.Plant{ .wsum_bf16, .unfused }) |p| {
        conv(p, site, 1, .{ .out = &out, .state = &next });
        try t.expectEqual(@as(u16, 0), out[0]);
    }
}

/// One static site of one channel and one row, whose cell is `cell`, through `p` in `mode`.
fn site1(p: K.Plant, cell: Cell, mode: K.Mode, base: ?u16, resid: f32) struct { u16, f32, [3]f32 } {
    const x = [1]u16{bf.bits(cell.x)};
    const w = [4]u16{ bf.bits(cell.w[0]), bf.bits(cell.w[1]), bf.bits(cell.w[2]), bf.bits(cell.w[3]) };
    const b = [1]u16{base orelse 0};
    const tin = [1]f32{resid};
    var out = [1]u16{0xffff};
    var tout = [1]f32{std.math.nan(f32)};
    var st: [3]f32 = undefined;
    const s: Site = .{ .c = 1, .mode = mode, .x = &x, .state = &cell.h, .w = &w, .base = if (base != null) &b else null, .resid = &tin };
    conv(p, s, 1, .{ .out = &out, .t = &tout, .state = &st });
    return .{ out[0], tout[0], st };
}

test "HIP-RESID mode y stores bf16(y), the state keeps the last three inputs oldest first" {
    const got = site1(.served, s4_cells[0], .y, null, 0);
    try t.expectEqual(tobf(@as(f32, 2) / sqrt5), got[0]);
    try t.expectEqual([3]f32{ 1, -big, 1 }, got[2]);
    try t.expectEqual([3]f32{ big, 1, -big }, site1(.state_late, s4_cells[0], .y, null, 0)[2]);
}

test "HIP-RESID mode t adds bf16(y) to f32(p), and at a boundary stores bf16(y) itself, -0 included" {
    const y = roundbf(@as(f32, 2) / sqrt5);
    try t.expectEqual(bits(@as(f32, 0.5) + y), bits(site1(.served, s4_cells[0], .t, bf.bits(0.5), 0)[1]));
    try t.expectEqual(bits(@as(f32, 0.5) + @as(f32, 2) / sqrt5), bits(site1(.raw_y, s4_cells[0], .t, bf.bits(0.5), 0)[1]));
    try t.expectEqual(bits(y), bits(site1(.served, s4_cells[0], .t, null, 0)[1]));
    try t.expectEqual(@as(u32, 0x80000000), bits(site1(.served, s4_cells[2], .t, null, 0)[1]));
    try t.expectEqual(@as(u32, 0), bits(site1(.zero_base, s4_cells[2], .t, null, 0)[1]));
}

test "HIP-RESID mode p stores bf16(t + bf16(y)), which bf16(t + y) misses on its cell" {
    const got = site1(.served, s4_cells[0], .p, null, p_cell_t)[0];
    try t.expectEqual(tobf(p_cell_t + roundbf(@as(f32, 2) / sqrt5)), got);
    try t.expectEqual(@as(u16, 0x3ff3), got);
    try t.expectEqual(@as(u16, 0x3ff2), site1(.raw_y, s4_cells[0], .p, null, p_cell_t)[0]);
}

test "a conv's rows carry the state: two rows give the same outputs as two calls of one row" {
    var prng = std.Random.DefaultPrng.init(0x6376);
    const r = prng.random();
    const C = 8;
    var x: [3 * C]u16 = undefined;
    for (&x) |*v| v.* = bf.bits(r.floatNorm(f32));
    var w: [4 * C]u16 = undefined;
    for (&w) |*v| v.* = bf.bits(r.floatNorm(f32));
    var st: [3 * C]f32 = undefined;
    for (&st) |*v| v.* = bf.value(bf.bits(r.floatNorm(f32)));
    var out: [3 * C]u16 = undefined;
    var next: [3 * C]f32 = undefined;
    conv(.served, .{ .c = C, .mode = .y, .x = &x, .state = &st, .w = &w }, 3, .{ .out = &out, .state = &next });
    var s = st;
    for (0..3) |row| {
        var one: [C]u16 = undefined;
        var n2: [3 * C]f32 = undefined;
        conv(.served, .{ .c = C, .mode = .y, .x = x[row * C ..][0..C], .state = &s, .w = &w }, 1, .{ .out = &one, .state = &n2 });
        try t.expectEqualSlices(u16, out[row * C ..][0..C], &one);
        s = n2;
    }
    try t.expectEqualSlices(f32, &next, &s);
}

test "a rewind keeps the last three of the backup and the kept rows; the late control reads one row past" {
    const c = 2;
    const backup = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const hist = [_]f32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    var st: [6]f32 = undefined;
    rewind(.served, c, &backup, &hist, 0, &st);
    try t.expectEqualSlices(f32, &backup, &st);
    rewind(.served, c, &backup, &hist, 2, &st);
    try t.expectEqualSlices(f32, &.{ 5, 6, 10, 11, 12, 13 }, &st);
    rewind(.served, c, &backup, &hist, 3, &st);
    try t.expectEqualSlices(f32, hist[0..6], &st);
    rewind(.late, c, &backup, &hist, 2, &st);
    try t.expectEqualSlices(f32, &.{ 10, 11, 12, 13, 14, 15 }, &st);
}

test "HIP-SIGMOID-Z is 1 / (1 + Zig's f32 @exp(-d)): 0.5 at 0, 1 past 17, 0 at -inf, NaN for NaN" {
    try t.expectEqual(@as(f32, 0.5), sigmoid(0));
    try t.expectEqual(@as(f32, 1), sigmoid(30));
    try t.expectEqual(@as(f32, 1), sigmoid(std.math.inf(f32)));
    try t.expectEqual(@as(u32, 0), bits(sigmoid(-std.math.inf(f32))));
    try t.expect(std.math.isNan(sigmoid(std.math.nan(f32))));
    const d: f32 = 1.234567;
    try t.expectEqual(bits(1 / (1 + @exp(-d))), bits(sigmoid(d)));
}

/// One route row of `e` experts at each geometry's pick count, through `p`.
fn routeRow(p: K.RoutePlant, g: K.Geometry, row: usize, ids: []i32, w: []f32) void {
    var d: [K.max_experts]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(row);
    for (d[0..g.experts]) |*v| v.* = prng.random().floatNorm(f32) * 2;
    cellRow(row, d[0..g.experts]);
    var b: [K.max_experts]f32 = undefined;
    for (b[0..g.experts], 0..) |*v, e| v.* = bias(e);
    route(p, .{ .dots = d[0..g.experts], .bias = b[0..g.experts], .rows = 1, .experts = g.experts, .topk = g.topk, .scale = g.scale }, ids, w);
}

test "HIP-ROUTE-ID ranks equal keys by the lower id: the tie row's picks, which ties to the higher id miss" {
    for (geometries) |g| {
        var ids: [K.max_topk]i32 = undefined;
        var w: [K.max_topk]f32 = undefined;
        routeRow(.served, g, 0, &ids, &w);
        const want: []const i32 = if (g.experts == 128) &.{ 2, 7, 12, 17, 22, 27, 32, 37 } else &.{ 2, 4, 7, 12 };
        try t.expectEqualSlices(i32, want, ids[0..g.topk]);
        for (w[0..g.topk]) |v| try t.expectEqual(bits(@as(f32, 0.5) / (@as(f32, @floatFromInt(g.topk)) * 0.5 + eps) * 8), bits(v));
        var hi: [K.max_topk]i32 = undefined;
        routeRow(.high_id, g, 0, &hi, &w);
        try t.expect(!std.mem.eql(i32, ids[0..g.topk], hi[0..g.topk]));
    }
}

test "HIP-ROUTE-ID ranks a NaN key ahead of every number, the lower id first; NaN-last picks others" {
    for (geometries) |g| {
        var ids: [K.max_topk]i32 = undefined;
        var w: [K.max_topk]f32 = undefined;
        routeRow(.served, g, 1, &ids, &w);
        for ([_]i32{ 1, @intCast(g.experts - 3) }) |e| try t.expect(std.mem.indexOfScalar(i32, ids[0..g.topk], e) != null);
        for (w[0..g.topk]) |v| try t.expect(std.math.isNan(v));
        var last: [K.max_topk]i32 = undefined;
        routeRow(.nan_last, g, 1, &last, &w);
        try t.expect(std.mem.indexOfScalar(i32, last[0..g.topk], 1) == null);
    }
}

test "HIP-ROUTE-ID stores the picks in ascending id; selection order stores them otherwise" {
    for (geometries) |g| {
        var ids: [K.max_topk]i32 = undefined;
        var w: [K.max_topk]f32 = undefined;
        for (0..8) |row| {
            routeRow(.served, g, row, &ids, &w);
            for (ids[1..g.topk], ids[0 .. g.topk - 1]) |a, b| try t.expect(a > b);
        }
        routeRow(.sel_order, g, 2, &ids, &w);
        try t.expectEqual(@as(i32, @intCast(g.experts - 1)), ids[0]); // the score of 1 is picked first
    }
}

test "HIP-ROUTE-ID's denominator sums from +0 in ascending id, then adds 1e-20; selection order and 1e-20 first miss" {
    try t.expectEqual(@as(u32, 0x1e3ce508), bits(eps));
    for (geometries) |g| {
        var ids: [K.max_topk]i32 = undefined;
        var w: [K.max_topk]f32 = undefined;
        var other: [K.max_topk]f32 = undefined;
        routeRow(.served, g, 2, &ids, &w);
        const tiny = sigmoid(-17.33);
        var den: f32 = 0;
        for (0..g.topk - 1) |_| den += tiny;
        den = den + 1 + eps;
        try t.expectEqual(bits(1 / den * 8), bits(w[g.topk - 1]));
        try t.expect(bits(den) > bits(@as(f32, 1)));
        routeRow(.sel_den, g, 2, &ids, &other);
        try t.expect(bits(w[g.topk - 1]) != bits(other[g.topk - 1]));
        routeRow(.served, g, 3, &ids, &w);
        const same = sigmoid(-47);
        den = 0;
        for (0..g.topk) |_| den += same;
        den += eps;
        try t.expectEqual(bits(same / den * 8), bits(w[0]));
        routeRow(.eps_first, g, 3, &ids, &other);
        try t.expect(bits(w[0]) != bits(other[0]));
    }
}

test "the expf row's dots are picked at both geometries, so each weight carries its sigmoid" {
    for (geometries) |g| {
        var ids: [K.max_topk]i32 = undefined;
        var w: [K.max_topk]f32 = undefined;
        routeRow(.served, g, 4, &ids, &w);
        for (ids[0..g.topk]) |e| try t.expect(e < expf_dots.len);
    }
}

test "row 5 picks non-contiguous experts across all register slots and distinct lanes in ascending id" {
    for (geometries) |g| {
        var ids: [K.max_topk]i32 = undefined;
        var w: [K.max_topk]f32 = undefined;
        routeRow(.served, g, 5, &ids, &w);
        const want: []const i32 = if (g.experts == 128) &.{ 0, 17, 33, 50, 65, 82, 98, 115 } else &.{ 0, 5, 11, 14 };
        try t.expectEqualSlices(i32, want, ids[0..g.topk]);
        for (w[1..g.topk], w[0 .. g.topk - 1]) |hi, lo| try t.expect(hi > lo);
    }
}

test "gate 4's stress rows are exact in fp32 in every order and miss far in bf16 and fp16" {
    for ([_]Taps{
        .{ .w = stress_s4.w, .a = .{ stress_s4.h[0], stress_s4.h[1], stress_s4.h[2], stress_s4.x }, .div = sqrt5 },
        .{ .w = stress_d4.w, .a = .{ stress_d4.x, stress_d4.h[2], stress_d4.h[1], stress_d4.h[0] }, .div = 3 },
    }) |tp| {
        const want = roundbf(chain(.served, tp, -1));
        try t.expectEqual(bits(roundbf(1 / tp.div)), bits(want));
        var terms: [5]f64 = undefined;
        for ([_]Rows{ .sequential, .pairwise, .strided }) |o| {
            try t.expectEqual(bits(want), bits(simulate(.f32, o, tp, -1, &terms)));
            try t.expect(!std.math.isFinite(simulate(.f16, o, tp, -1, &terms)));
            const b = simulate(.bf16, o, tp, -1, &terms);
            try t.expect(@abs(b - want) > 100 * 0x1p-8 * want);
        }
    }
}
