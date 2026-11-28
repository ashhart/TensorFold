//! The HIP logits kernels' host models: HIP-SOFTCAP-Z on HIP-DOT-Q4 sums, HIP-TOP1, the bf16 rows; their cells, gate 4.
const std = @import("std");
const bf = @import("bf16_round");
const core = @import("core");
const K = @import("inkling2_logits_hip");
const D = @import("inkling2_dense_hip");
const q4 = @import("contract_inkling2_dense_ref.zig");

const threads = core.contract.reference_threads;
const Accum = core.contract.spec.Accum;
const Rows = core.contract.rows.Order;

/// The contract's geometries: Inkling 2 Mini's and tiny-inkling2-mini's, as hip_logits_test.zig reads each config.
pub const geometries = [2]K.Geometry{
    .{ .hidden = 2304, .vocab = 201024, .unpadded = 200058, .cap = 30 },
    .{ .hidden = 256, .vocab = 201024, .unpadded = 200058, .cap = 30 },
};

/// How a logit is capped: HIP-SOFTCAP-Z, or a control the host can compute (cap before the round, x * (1 / cap)).
pub const Cap = enum { z, cap_first, recip };

/// HIP-SOFTCAP-Z on a dot's f32 sum v: ztanh(bf16(v) / cap) * cap; zmath.hpp's ztanh ports Zig 0.17's std.math.tanh.
pub fn softcap(how: Cap, v: f32, cap: f32) f32 {
    return switch (how) {
        .z => std.math.tanh(bf.round32(v) / cap) * cap,
        .cap_first => bf.round32(std.math.tanh(v / cap) * cap),
        .recip => std.math.tanh(bf.round32(v) * (1 / cap)) * cap,
    };
}

/// One unembed as the host model takes it: x bf16 [rows][k], w bf16 [n][k] and the cap; the logits are f32 [rows][n].
pub const Call = struct { x: []const u16, w: []const u16, rows: usize, n: usize, k: usize, cap: f32 };

const max_k = 8192;

const Job = struct {
    c: *const Call,
    xf: []const f32,
    lo: usize,
    hi: usize,
    out: []f32,

    pub fn run(j: *Job) void {
        var w: [max_k]f32 = undefined;
        const k = j.c.k;
        for (j.lo..j.hi) |col| {
            q4.widen(w[0..k], j.c.w[col * k ..][0..k]);
            for (0..j.c.rows) |r| j.out[r * j.c.n + col] = softcap(.z, q4.dot(.q4, j.xf[r * k ..][0..k], w[0..k]), j.c.cap);
        }
    }
};

/// Every logit under HIP-DOT-Q4 (the dense projections' host model, `dot`) and HIP-SOFTCAP-Z, threaded over columns.
pub fn logits(a: std.mem.Allocator, c: Call, out: []f32) !void {
    if (c.k == 0 or c.k > max_k or c.k % D.depth_step != 0) return error.BadShape;
    if (c.x.len != c.rows * c.k or c.w.len != c.n * c.k or out.len != c.rows * c.n) return error.BadShape;
    const xf = try a.alloc(f32, c.x.len);
    defer a.free(xf);
    q4.widen(xf, c.x);
    var jobs: [threads.maximum]Job = undefined;
    const n = threads.count(threads.maximum, c.n);
    for (jobs[0..n], 0..) |*j, i| j.* = .{ .c = &c, .xf = xf, .lo = c.n * i / n, .hi = c.n * (i + 1) / n, .out = out };
    threads.run(Job, jobs[0..n], .normal);
}

/// Gate 4: one logit with its dot's products exact in float64, the adds in `acc` and `order`, then HIP-SOFTCAP-Z.
pub fn simulate(acc: Accum, order: Rows, x: []const f32, w: []const u16, cap: f32, terms: []f64) f64 {
    for (terms, x, w) |*term, a, b| term.* = @as(f64, a) * @as(f64, bf.value(b));
    return softcap(.z, @floatCast(core.contract.rows.sumIn(acc, order, terms)), cap);
}

/// The cell row: the dense projections' (inputs 0 to 160), and -2^63 at input 67 for the fused cell.
pub fn cellRow(x: []u16) void {
    q4.cellRow(x);
    x[67] = bf.bits(-0x1p63);
}

/// |v / 30| around ztanh's branch points log(3) / 2, log(5 / 3) / 2, 10 and 2^-126 (0x1.ep-122 / 30 is 2^-126), and 0.
pub const branch_edges = [_]f32{
    16.375,   16.5,        -16.375,   -16.5,     7.65625, 7.6875, -7.65625,   -7.6875,
    298,      300,         302,       -298,      -300,    -302,   0x1.ep-122, 0x1p-121,
    0x1p-122, -0x1.ep-122, -0x1p-121, -0x1p-122, 0,
};
/// Dots where gfx1151's tanhf (ROCm's ocml) and ztanh give different logits.
pub const tanhf_cells = [_]f32{ 0.5, 0.8125, -0.84375 };
/// Dots where x * (1 / 30) and x / 30 give different logits.
pub const recip_cells = [_]f32{ 9.625, 17.25, 48, -13.3125, -29 };
/// The edge cells' dots, each v at input 0 against the cell row's 1.
pub const edges = branch_edges ++ tanhf_cells ++ recip_cells;

/// Columns 0 to 3 the dense projections' cells (chain, join, overflow, subnormal), 4 the fused cell, then the edges.
pub const cell_columns = 5 + edges.len;

/// The cell columns of weights [n][k], zero but for their cells.
pub fn cellColumns(w: []u16, k: usize) void {
    q4.cellColumns(w, k);
    const fused = w[4 * k ..][0..k];
    @memset(fused, 0);
    for ([_]usize{ 65, 66, 67 }) |e| fused[e] = bf.bits(0x1p64);
    fused[0] = bf.bits(1);
    for (edges, 5..) |v, col| {
        const row = w[col * k ..][0..k];
        @memset(row, 0);
        row[0] = bf.bits(v);
    }
}

/// HIP-TOP1's order, or a control's: ties to the higher id, or NaN compared as the hardware does (never first).
pub const Pick = enum { top1, high_id, nan_last };

/// v at id i beats bv at bi: under HIP-TOP1 when only v is NaN, or both are and i is lower, else larger, else lower id.
pub fn better(how: Pick, v: f32, i: usize, bv: f32, bi: usize) bool {
    const vn = std.math.isNan(v);
    const bn = std.math.isNan(bv);
    if (how != .nan_last and vn != bn) return vn;
    if (how != .nan_last and vn) return i < bi;
    return v > bv or (v == bv and (if (how == .high_id) i > bi else i < bi));
}

/// A row's pick under `how`: its first column, then every later one that beats the pick so far.
pub fn top1(how: Pick, row: []const f32) usize {
    var at: usize = 0;
    for (row, 0..) |v, i| {
        if (better(how, v, i, row[at], at)) at = i;
    }
    return at;
}

/// The bf16 rows' rounding: to nearest even with every NaN 0x7fc0 (zmath.hpp's tobf), or the control's truncation.
pub const Round = enum { rne, truncate };

pub fn bf16Of(how: Round, x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (how == .truncate) return @truncate(u >> 16);
    if (std.math.isNan(x)) return 0x7fc0;
    return bf.bits(x);
}

/// A padded column's bf16: -inf.
pub const padded: u16 = 0xff80;

const t = std.testing;

/// The cell row and column `col`'s weights at depth k, widened.
fn cell(comptime k: usize, col: usize, x: *[k]f32, w: *[k]f32) void {
    var xb: [k]u16 = undefined;
    var wb: [cell_columns * k]u16 = undefined;
    cellRow(&xb);
    cellColumns(&wb, k);
    q4.widen(x, &xb);
    q4.widen(w, wb[col * k ..][0..k]);
}

fn capped(order: q4.Order, comptime k: usize, col: usize) f32 {
    var x: [k]f32 = undefined;
    var w: [k]f32 = undefined;
    cell(k, col, &x, &w);
    return softcap(.z, q4.dot(order, &x, &w), 30);
}

fn same(a: f32, b: f32) bool {
    return q4.same32(a, b);
}

test "HIP-SOFTCAP-Z rounds the dot to bf16 once, divides by the cap, takes Zig's f32 tanh and multiplies by the cap" {
    const v: f32 = 1.234567;
    const want = std.math.tanh(bf.value(bf.bits(v)) / 30) * 30;
    try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(softcap(.z, v, 30))));
    try t.expectEqual(@as(f32, 30), softcap(.z, std.math.inf(f32), 30));
    try t.expectEqual(@as(f32, -30), softcap(.z, -std.math.inf(f32), 30));
    try t.expect(std.math.isNan(softcap(.z, std.math.nan(f32), 30)));
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(softcap(.z, 0, 30))));
}

test "the dense projections' chain and join cells stay apart through the cap: Q4 against W32, one chain, quarters and joins" {
    inline for ([_]usize{ 256, 2304 }) |k| {
        const q = capped(.q4, k, 0);
        for ([_]q4.Order{ .w32, .serial, .quarters }) |o| try t.expect(!same(q, capped(o, k, 0)));
        const j = capped(.q4, k, 1);
        for ([_]q4.Order{ .seq_join, .right_join, .serial }) |o| try t.expect(!same(j, capped(o, k, 1)));
        try t.expectEqual(@as(u32, @bitCast(softcap(.z, 2, 30))), @as(u32, @bitCast(q)));
        try t.expectEqual(@as(u32, @bitCast(softcap(.z, 1, 30))), @as(u32, @bitCast(j)));
    }
}

test "the fused cell gives the cap of 1 through fmaf chains and the cap of inf, 30, with each product rounded first" {
    inline for ([_]usize{ 256, 2304 }) |k| {
        var x: [k]f32 = undefined;
        var w: [k]f32 = undefined;
        cell(k, 4, &x, &w);
        try t.expectEqual(@as(f32, 1), q4.dot(.q4, &x, &w));
        try t.expect(std.math.isInf(q4.dot(.unfused, &x, &w)));
        try t.expect(!same(capped(.q4, k, 4), capped(.unfused, k, 4)));
        // the cell row's input 67 leaves the dense projections' four cells as they were
        for (0..4) |col| {
            var xd: [k]u16 = undefined;
            q4.cellRow(&xd);
            var xf: [k]f32 = undefined;
            q4.widen(&xf, &xd);
            var wd: [4 * k]u16 = undefined;
            q4.cellColumns(&wd, k);
            var wf: [k]f32 = undefined;
            q4.widen(&wf, wd[col * k ..][0..k]);
            var xe: [k]f32 = undefined;
            cell(k, col, &xe, &wf);
            try t.expect(same(q4.dot(.q4, &xf, &wf), q4.dot(.q4, &xe, &wf)));
        }
    }
}

test "each edge cell's dot is its bf16 value, and the branch edges land on both sides of each of ztanh's thresholds" {
    var x: [256]f32 = undefined;
    var w: [256]f32 = undefined;
    for (edges, 5..) |v, col| {
        try t.expectEqual(v, bf.round32(v));
        cell(256, col, &x, &w);
        try t.expectEqual(@as(u32, @bitCast(v)), @as(u32, @bitCast(q4.dot(.q4, &x, &w))));
    }
    // musl's tanhf branches on |x| bits: past 0x3f0c9f54, past 0x41200000, past 0x3e82c578, from 0x00800000
    const sides = [_]struct { u32, f32, f32 }{
        .{ 0x3f0c9f54, 16.375, 16.5 },
        .{ 0x3e82c578, 7.65625, 7.6875 },
        .{ 0x41200000, 300, 302 },
        .{ 0x007fffff, 0x1p-122, 0x1.ep-122 },
    };
    for (sides) |s| {
        try t.expect(@as(u32, @bitCast(s[1] / 30)) <= s[0]);
        try t.expect(@as(u32, @bitCast(s[2] / 30)) > s[0]);
    }
    try t.expectEqual(@as(u32, 0x41200000), @as(u32, @bitCast(@as(f32, 300) / 30)));
    try t.expectEqual(@as(u32, 0x00800000), @as(u32, @bitCast(@as(f32, 0x1.ep-122) / 30)));
}

test "the cap before the round and x * (1 / cap) each give other logits than HIP-SOFTCAP-Z on their cells" {
    for (recip_cells) |v| try t.expect(!same(softcap(.z, v, 30), softcap(.recip, v, 30)));
    for ([_]f32{ 2, 16.5, 0.5, -7.6875 }) |v| try t.expect(!same(softcap(.z, v, 30), softcap(.cap_first, v, 30)));
}

test "HIP-TOP1 puts a NaN first, then the larger value, then the lower id; its controls pick otherwise" {
    const nan = std.math.nan(f32);
    const rows = [_]struct { []const f32, usize, usize, usize }{
        // row, HIP-TOP1's pick, ties to the higher id's, NaN-last's
        .{ &.{ 1, 3, 2, 3, 0 }, 1, 3, 1 },
        .{ &.{ 1, nan, 7, nan, 7 }, 1, 1, 2 },
        .{ &.{ -std.math.inf(f32), -std.math.inf(f32) }, 0, 1, 0 },
        .{ &.{ -1, -0.0, 0, -2 }, 1, 2, 1 },
        .{ &.{ nan, nan }, 0, 0, 0 },
    };
    for (rows) |r| {
        try t.expectEqual(r[1], top1(.top1, r[0]));
        try t.expectEqual(r[2], top1(.high_id, r[0]));
        try t.expectEqual(r[3], top1(.nan_last, r[0]));
    }
}

test "the bf16 rows round to nearest even, every NaN to 0x7fc0 and fp32's largest to inf; truncation keeps bits" {
    const cases = [_]struct { u32, u16, u16 }{
        .{ 0x3f808000, 0x3f80, 0x3f80 }, // a tie, to the even 1
        .{ 0x3f818000, 0x3f82, 0x3f81 }, // a tie, to the even 1 + 2^-6
        .{ 0x3f808001, 0x3f81, 0x3f80 },
        .{ 0x7f7fffff, 0x7f80, 0x7f7f },
        .{ 0x7fa00000, 0x7fc0, 0x7fa0 },
        .{ 0xffc00001, 0x7fc0, 0xffc0 },
        .{ 0x80000001, 0x8000, 0x8000 },
        .{ 0x00008000, 0x0000, 0x0000 },
        .{ 0x00018000, 0x0002, 0x0001 },
        .{ 0xff800000, 0xff80, 0xff80 },
    };
    for (cases) |c| {
        const x: f32 = @bitCast(c[0]);
        try t.expectEqual(c[1], bf16Of(.rne, x));
        try t.expectEqual(c[2], bf16Of(.truncate, x));
    }
}

test "the threaded host model equals the scalar dot and cap at every column, 1 and 3 rows, over 1 to 300 columns" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x6c67);
    const r = prng.random();
    const k = 256;
    for ([_]usize{ 1, 3 }) |rows| for ([_]usize{ 1, 57, 300 }) |n| {
        const x = try a.alloc(u16, rows * k);
        defer a.free(x);
        const w = try a.alloc(u16, n * k);
        defer a.free(w);
        for (x) |*v| v.* = bf.bits(r.floatNorm(f32) * 3);
        for (w) |*v| v.* = bf.bits(r.floatNorm(f32));
        const out = try a.alloc(f32, rows * n);
        defer a.free(out);
        try logits(a, .{ .x = x, .w = w, .rows = rows, .n = n, .k = k, .cap = 30 }, out);
        var xf: [k]f32 = undefined;
        var wf: [k]f32 = undefined;
        for (0..rows) |row| for (0..n) |col| {
            q4.widen(&xf, x[row * k ..][0..k]);
            q4.widen(&wf, w[col * k ..][0..k]);
            try t.expectEqual(@as(u32, @bitCast(softcap(.z, q4.dot(.q4, &xf, &wf), 30))), @as(u32, @bitCast(out[row * n + col])));
        };
    };
}

test "gate 4's stress row through the cap: fp32 exact in every order, fp16 NaN, bf16 far from the cap's value" {
    inline for ([_]usize{ 256, 2304 }) |k| {
        var prng = std.Random.DefaultPrng.init(0x7374);
        var xb: [k]u16 = undefined;
        var wb: [k]u16 = undefined;
        q4.signs(prng.random(), &xb);
        q4.signs(prng.random(), &wb);
        q4.plant(&wb, &xb);
        var x: [k]f32 = undefined;
        q4.widen(&x, &xb);
        var terms: [k]f64 = undefined;
        var wf: [k]f32 = undefined;
        q4.widen(&wf, &wb);
        const want = softcap(.z, q4.dot(.q4, &x, &wf), 30);
        try t.expectEqual(softcap(.z, @floatFromInt(k - 64), 30), want);
        for ([_]Rows{ .sequential, .pairwise, .strided }) |o| {
            try t.expectEqual(@as(f64, want), simulate(.f32, o, &x, &wb, 30, &terms));
            try t.expect(std.math.isNan(simulate(.f16, o, &x, &wb, 30, &terms)));
            try t.expect(@abs(simulate(.bf16, o, &x, &wb, 30, &terms) - want) > 1);
        }
    }
}
