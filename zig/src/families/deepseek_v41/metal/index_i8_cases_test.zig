//! #11798 cases: scale sweeps, ties, negative zero, multi-tile launches, planted faults, kernel text, dispatch.
const std = @import("std");
const sources = @import("kernel_sources");
const index = @import("index.zig");
const m = @import("index_i8_test.zig");
const t = std.testing;

fn setQ(f: *m.Fx, row: usize, h: usize, d: usize, code: u8) void {
    const b = &f.q[row * 2048 + h * 64 + d / 2];
    const sh: u3 = @intCast(4 * (d & 1));
    b.* = (b.* & ~(@as(u8, 0xF) << sh)) | (code << sh);
}

fn setK(f: *m.Fx, key: usize, d: usize, code: u8) void {
    const b = &f.ik[key * 68 + d / 2];
    const sh: u3 = @intCast(4 * (d & 1));
    b.* = (b.* & ~(@as(u8, 0xF) << sh)) | (code << sh);
}

/// Head 0's queries in every row and every key, all 128 dims, from one pattern of codes.
fn pattern(f: *m.Fx, q: [32]u8, k: [32]u8) void {
    for (0..f.rows) |r| for (0..128) |d| setQ(f, r, 0, d, q[d % 32]);
    for (0..f.keys) |key| for (0..128) |d| setK(f, key, d, k[d % 32]);
}

fn half32(a: u8, b: u8) [32]u8 {
    var out: [32]u8 = @splat(a);
    @memset(out[16..], b);
    return out;
}

fn alt32(a: u8, b: u8) [32]u8 {
    var out: [32]u8 = undefined;
    for (&out, 0..) |*v, i| v.* = if (i & 1 == 0) a else b;
    return out;
}

/// Overflow then cancel, the largest dot, -0 against 6, alternating signs, and a sum f16 cannot hold (1116.25).
const patterns = [_][2][32]u8{
    .{ @splat(6), half32(6, 14) },
    .{ @splat(7), @splat(7) },
    .{ @splat(8), @splat(7) },
    .{ alt32(1, 9), @splat(1) },
    .{ big: {
        var q: [32]u8 = @splat(7);
        q[31] = 1;
        break :big q;
    }, big: {
        var k: [32]u8 = @splat(7);
        k[31] = 1;
        break :big k;
    } },
};

/// Key scales beside every query scale: e8m0's ends, 2^-75 (a product past fp32's least), 1, and NaN.
const key_scales = [_]u8{ 0, 1, 2, 3, 52, 100, 127, 150, 200, 243, 244, 254, 255 };

test "dsv41 ix int8 (issue 11798): an INT32 group dot over 4 is the fp16 MMA's fp32 group sum, exactly, in any order" {
    const l = try m.luts();
    // every partial sum is a multiple of 1/4 at most 1152 = 4608/4 in size: 15 bits, so fp32 holds each exactly
    var n: i32 = -4608;
    while (n <= 4608) : (n += 1) {
        const x = @as(f32, @floatFromInt(n)) * 0.25;
        try t.expectEqual(n, @as(i32, @intFromFloat(x * 4.0)));
    }
    var prng = std.Random.DefaultPrng.init(11798);
    const r = prng.random();
    for (0..4000) |case| {
        var q: [32]u4 = undefined;
        var k: [32]u4 = undefined;
        for (&q, &k) |*a, *b| {
            a.* = if (case % 4 == 0) 8 else r.int(u4);
            b.* = if (case % 7 == 0) 7 else r.int(u4);
        }
        var d: i32 = 0;
        var fwd: f32 = 0.0;
        var back: f32 = 0.0;
        var tree: [32]f32 = undefined;
        for (0..32) |i| {
            d += @as(i32, l.q[q[i]]) * l.q[k[i]];
            fwd += l.f[q[i]] * l.f[k[i]];
            back += l.f[q[31 - i]] * l.f[k[31 - i]];
            tree[i] = l.f[q[i]] * l.f[k[i]];
        }
        var w: usize = 32;
        while (w > 1) : (w /= 2) for (0..w / 2) |i| {
            tree[i] = tree[2 * i] + tree[2 * i + 1];
        };
        const want: u32 = @bitCast(@as(f32, @floatFromInt(d)) * 0.25);
        try t.expectEqual(want, @as(u32, @bitCast(0.0 + fwd)));
        try t.expectEqual(want, @as(u32, @bitCast(0.0 + back)));
        try t.expectEqual(want, @as(u32, @bitCast(0.0 + tree[0])));
    }
}

test "dsv41 ix int8 (issue 11798): every e8m0 query scale against key scales, and every key scale, bit for bit" {
    const l = try m.luts();
    for (patterns) |p| {
        var f = try m.Fx.init(256, key_scales.len);
        defer f.deinit();
        pattern(&f, p[0], p[1]);
        f.start = 1 << 20; // every key visible
        for (0..256) |row| for (0..4) |g| {
            f.qs[row * 128 + g] = @intCast(row);
        };
        for (key_scales, 0..) |ks, key| @memset(f.ik[key * 68 + 64 ..][0..4], ks);
        try t.expectEqual(@as(usize, 0), try m.mismatches(&f, l, .none));
        // the four groups of a head at four scales, extreme and ordinary mixed in one head
        for (0..256) |row| for (0..4) |g| {
            f.qs[row * 128 + g] = @truncate(row + 61 * g);
        };
        try t.expectEqual(@as(usize, 0), try m.mismatches(&f, l, .none));
    }
    for (patterns) |p| {
        var f = try m.Fx.init(key_scales.len, 256);
        defer f.deinit();
        pattern(&f, p[0], p[1]);
        f.start = 1 << 20;
        for (key_scales, 0..) |qs, row| @memset(f.qs[row * 128 ..][0..4], qs);
        for (0..256) |key| for (0..4) |g| {
            f.ik[key * 68 + 64 + g] = @truncate(key + 67 * g);
        };
        try t.expectEqual(@as(usize, 0), try m.mismatches(&f, l, .none));
    }
}

/// Head 0 at one dim a group: query code 2 (1.0) against key code 2, so group g's term is its scales' product.
fn unitGroups(f: *m.Fx, h: usize, qsb: [4]u8) void {
    for (0..4) |g| {
        setQ(f, 0, h, 32 * g, 2);
        setK(f, 0, 32 * g, 2);
        f.qs[h * 4 + g] = qsb[g];
    }
}

fn bits(x: f32) u32 {
    return @bitCast(x);
}

/// (2^24 + 1) + (1 + 1): the tie 2^24 + 1 rounds to even before the pairs meet, so only the stated pairs give +2.
fn groupTie() !m.Fx {
    var f = try m.Fx.init(1, 1);
    unitGroups(&f, 0, .{ 139, 127, 127, 127 });
    f.ik[64] = 139; // group 0: 2^12 * 2^12
    return f;
}

/// Head 0 adds -(1 + 2^-7) w, head 1 (1 + 2^-23)(1 + 2^-7) w: rounded first, the sum is 2^-29; fused, + 2^-36.
fn headTie() !m.Fx {
    var f = try m.Fx.init(1, 1);
    unitGroups(&f, 0, .{ 127, 120, 127, 127 });
    unitGroups(&f, 1, .{ 127, 104, 127, 127 });
    for (2..4) |g| for (0..2) |h| {
        setQ(&f, 0, h, 32 * g, 0);
    };
    f.w[0] = 0xBF80; // -1.0
    f.w[1] = 0x3F81; // 1 + 2^-7
    return f;
}

test "dsv41 ix int8 (issue 11798): rounding ties in the group pairs and the head fold land as the stated order's" {
    const l = try m.luts();
    var a = try groupTie();
    defer a.deinit();
    try t.expectEqual(bits(0x1p18 + 0x1p-5), bits(m.contract(&a, l, 0, 0)));
    try t.expectEqual(bits(m.contract(&a, l, 0, 0)), bits(m.int8(&a, l, 0, 0, .none)));
    try t.expectEqual(bits(0x1p18), bits(m.int8(&a, l, 0, 0, .serial_groups)));
    var b = try headTie();
    defer b.deinit();
    try t.expectEqual(bits(0x1p-29), bits(m.contract(&b, l, 0, 0)));
    try t.expectEqual(bits(m.contract(&b, l, 0, 0)), bits(m.int8(&b, l, 0, 0, .none)));
    try t.expectEqual(bits(0x1p-29 + 0x1p-36), bits(m.int8(&b, l, 0, 0, .fma_heads)));
}

test "dsv41 ix int8 (issue 11798): negative zero codes and weights, NaN scales and infinities, bit for bit" {
    const l = try m.luts();
    var f = try m.Fx.init(4, 3);
    defer f.deinit();
    f.start = 64;
    for (0..4) |r| for (0..heads) |h| for (0..128) |d| setQ(&f, r, h, d, if (r < 2) 8 else 7);
    for (0..3) |k| for (0..128) |d| setK(&f, k, d, if (k == 1) 8 else 7);
    @memset(f.w, 0x8000); // -0.0 weights on every head
    @memset(f.w[3 * heads ..], 0x3F80);
    try t.expectEqual(@as(usize, 0), try m.mismatches(&f, l, .none));
    // -0 codes, or a -0 weight, leave +0: a +0 sum plus -0 terms stays +0
    for (0..3) |k| try t.expectEqual(@as(u32, 0), bits(m.int8(&f, l, 0, k, .none)));
    try t.expectEqual(@as(u32, 0), bits(m.int8(&f, l, 2, 0, .none)));
    f.qs[3 * 128 + 5] = 255; // a NaN query scale: the elementwise sum keeps the NaN
    f.ik[2 * 68 + 64 + 1] = 255; // a NaN key scale
    f.qs[2 * 128 + 9] = 243; // 1152 * 2^116 * 2^127 overflows to infinity, and a -0 weight makes it NaN
    @memset(f.ik[0 * 68 + 64 ..][0..4], 254);
    try t.expectEqual(@as(usize, 0), try m.mismatches(&f, l, .none));
    try t.expect(std.math.isNan(m.int8(&f, l, 3, 0, .none)) and std.math.isNan(m.int8(&f, l, 2, 2, .none)));
}

const heads = 32;

const Shape = struct { rows: u32, keys: u32, ratio: u32 = 1, start: u32 = 1, masked: bool = false, seed: u64 };

/// Random codes; mostly ordinary scales with extreme ones mixed in; random bf16 weights and candidate masks.
fn random(s: Shape) !m.Fx {
    var f = try m.Fx.init(s.rows, s.keys);
    var prng = std.Random.DefaultPrng.init(s.seed);
    const r = prng.random();
    r.bytes(f.q);
    for (0..s.keys) |k| r.bytes(f.ik[k * 68 ..][0..64]);
    const extremes = [_]u8{ 0, 1, 2, 244, 250, 254 };
    for (f.qs) |*c| c.* = if (r.uintLessThan(u8, 25) == 0) extremes[r.uintLessThan(usize, extremes.len)] else 118 + r.uintLessThan(u8, 19);
    for (0..s.keys) |k| for (f.ik[k * 68 + 64 ..][0..4]) |*c| {
        c.* = if (r.uintLessThan(u8, 40) == 0) extremes[r.uintLessThan(usize, extremes.len)] else 118 + r.uintLessThan(u8, 19);
    };
    for (f.w) |*w| w.* = (@as(u16, r.int(u1)) << 15) | (@as(u16, 118 + r.uintLessThan(u16, 15)) << 7) | @as(u16, r.int(u7));
    f.ratio = s.ratio;
    f.start = s.start;
    if (s.masked) {
        f.mask_stride = (s.keys + 7) / 8;
        t.allocator.free(f.cm);
        f.cm = try t.allocator.alloc(u8, s.rows * f.mask_stride);
        for (f.cm) |*c| c.* = @intFromBool(r.uintLessThan(u8, 5) < 3);
    }
    return f;
}

const shapes = [_]Shape{
    .{ .rows = 16, .keys = 16, .seed = 1 },
    .{ .rows = 33, .keys = 65, .masked = true, .seed = 2 },
    .{ .rows = 70, .keys = 150, .ratio = 4, .masked = true, .seed = 3 },
    .{ .rows = 100, .keys = 64, .start = 64, .seed = 4 },
    .{ .rows = 31, .keys = 63, .ratio = 2, .start = 9, .masked = true, .seed = 5 },
    .{ .rows = 64, .keys = 128, .seed = 6 },
};

test "dsv41 ix int8 (issue 11798): multi-tile launches with tails, causal and candidate masks match every score" {
    const l = try m.luts();
    var scored: usize = 0;
    var masked: usize = 0;
    for (shapes) |s| {
        var f = try random(s);
        defer f.deinit();
        try t.expectEqual(@as(usize, 0), try m.mismatches(&f, l, .none));
        for (0..s.rows) |row| for (0..s.keys) |key| {
            if (f.live(row, key)) scored += 1 else masked += 1;
        };
    }
    try t.expect(scored > 5000 and masked > 5000);
}

/// Every query scale against the key scales, with pattern `p` in head 0.
fn sweep(p: usize) !m.Fx {
    var f = try m.Fx.init(256, key_scales.len);
    pattern(&f, patterns[p][0], patterns[p][1]);
    f.start = 1 << 20;
    for (0..256) |row| @memset(f.qs[row * 128 ..][0..4], @intCast(row));
    for (key_scales, 0..) |ks, key| @memset(f.ik[key * 68 + 64 ..][0..4], ks);
    return f;
}

test "dsv41 ix int8 (issue 11798): planted faults fail, each on a case above" {
    const l = try m.luts();
    var cases: [5]m.Fx = .{ try groupTie(), try headTie(), try random(shapes[1]), try sweep(1), try sweep(0) };
    defer for (&cases) |*c| c.deinit();
    var big = try m.Fx.init(1, 1);
    defer big.deinit();
    pattern(&big, patterns[4][0], patterns[4][1]);
    var failed: usize = 0;
    for (std.enums.values(m.Fault)) |fault| {
        var bad = try m.mismatches(&big, l, fault);
        for (&cases) |*c| bad += try m.mismatches(c, l, fault);
        if (fault == .none) try t.expectEqual(@as(usize, 0), bad) else try t.expect(bad > 0);
        failed += @intFromBool(bad > 0);
    }
    try t.expectEqual(std.enums.values(m.Fault).len - 1, failed);
}

/// The stated order's lines in the INT8 kernel, and the scalar source it is built on, byte for byte.
fn checkText(scalar: []const u8, lib: []const u8) !void {
    _ = try m.parseLuts(scalar, lib);
    const at = std.mem.indexOf(u8, lib, m.marker) orelse return error.NoKernel;
    if (!std.mem.eql(u8, lib[0..at], scalar[0..@min(at, scalar.len)])) return error.Helpers;
    if (std.mem.indexOf(u8, lib[0..at], "#pragma METAL fp contract(off)") == null) return error.Contract;
    if (std.mem.indexOf(u8, lib[0..at], "if (qsb < 3u || qsb > 243u) ext |= 1u << g;") == null) return error.Bound;
    const body = lib[at..];
    for (stated) |line| if (std.mem.indexOf(u8, body, line) == null) return error.Unpinned;
    for ([_][]const u8{ "fma", "#pragma", "half", "fast" }) |no| if (std.mem.indexOf(u8, body, no) != null) return error.Banned;
}

const stated = [_][]const u8{
    "return (qsb < 3u || qsb > 243u) ? 1u : 0u;",
    "return ext != 0u ? tf_ix_ext_group(qp, kp, qs) : (float(d) * 0.25f) * qs;",
    "Qsc[tid * 4u + g] = tf_ix_e8m0(qsb);",
    "Ksc[g * BN + kl] = tf_ix_e8m0(IK[size_t(min(k0 + kl, a.keys - 1u)) * a.ik_stride + ID / 2u + g]);",
    "Qw[tid] = float(W[size_t(r_idx) * a.w_stride + h]) * a.w_scale;",
    "const float k01 = (p0 * Ksc[kl]) + (p1 * Ksc[BN + kl]);",
    "const float prod = k01 + ((p2 * Ksc[2u * BN + kl]) + (p3 * Ksc[3u * BN + kl]));",
    "sacc[i] += tf_ix_relu(prod) * Qw[rl];",
    "for (uint h = 0u; h < IH; ++h) {",
    "UNR for (uint i = 0u; i < CAP; ++i) sacc[i] = 0.0f;",
    "get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), int32_t>()",
    "S[size_t(row) * a.out_stride + key] = live ? sacc[i] : -INFINITY;",
};

test "dsv41 ix int8 (issue 11798): the kernel text carries the stated order, and planted text faults fail" {
    const scalar = sources.dsv41.index;
    const lib = sources.dsv41.index_i8;
    try checkText(scalar, lib);
    const faults = [_][2][]const u8{
        .{ "const float prod = k01 + ((p2 * Ksc[2u * BN + kl]) + (p3 * Ksc[3u * BN + kl]));", "const float prod = (k01 + (p2 * Ksc[2u * BN + kl])) + (p3 * Ksc[3u * BN + kl]);" },
        .{ "sacc[i] += tf_ix_relu(prod) * Qw[rl];", "sacc[i] = fma(tf_ix_relu(prod), Qw[rl], sacc[i]);" },
        .{ "8, 12, 0, -1", "8, 11, 0, -1" },
        .{ "(qsb < 3u || qsb > 243u) ? 1u", "(qsb < 3u || qsb > 244u) ? 1u" },
        .{ "(float(d) * 0.25f) * qs;", "float(d) * (0.25f * qs);" },
        .{ "#include <metal_tensor>\n", "#include <metal_tensor>\n#pragma METAL fp contract(on)\n" },
        .{ "for (uint h = 0u; h < IH; ++h) {", "for (uint h = IH; h-- > 0u;) {" },
    };
    for (faults) |fault| {
        const bad = try std.mem.replaceOwned(u8, t.allocator, lib, fault[0], fault[1]);
        defer t.allocator.free(bad);
        try t.expect(!std.mem.eql(u8, bad, lib));
        try t.expect(std.meta.isError(checkText(scalar, bad)));
    }
}

test "dsv41 ix int8 (issue 11798): the prompt's encode runs it from 16 rows and keys, on 32 x 64 tiles" {
    try t.expectEqual(index.Kernel.int8, index.kernelFor(true, true, .{ .rows = 16, .keys = 16 }));
    try t.expectEqual(index.Kernel.nax, index.kernelFor(false, true, .{ .rows = 16, .keys = 16 }));
    try t.expectEqual(index.Kernel.scalar, index.kernelFor(false, false, .{ .rows = 4096, .keys = 4096 }));
    try t.expectEqual(index.Kernel.scalar, index.kernelFor(true, true, .{ .rows = 15, .keys = 4096 }));
    try t.expectEqual(index.Kernel.scalar, index.kernelFor(true, true, .{ .rows = 4096, .keys = 15 }));
    for ([_][2]u32{ .{ 16, 16 }, .{ 70, 150 }, .{ 8192, 1048576 }, .{ 33, 65 } }) |rk| {
        const at = index.grid(.int8, .{ .rows = rk[0], .keys = rk[1] }, 0);
        try t.expectEqual(@as(u32, 128), at.threads);
        try t.expect(at.groups[0] * 64 >= rk[1] and (at.groups[0] - 1) * 64 < rk[1]);
        try t.expect(at.groups[1] * 32 >= rk[0] and (at.groups[1] - 1) * 32 < rk[0]);
    }
    const ix = @embedFile("index.zig");
    for ([_][]const u8{
        "const kernel = kernelFor(p.score_i8 != null, p.score_nax != null, c);",
        ".int8 => p.score_i8.?,",
        "return loadSourceWith(device, sources.dsv41.index, false, true);",
        "return loadSourceWith(device, sources.dsv41.index, true, true);",
        "mtl.Library.fromSource(device, sources.dsv41.index_i8, mtl.CompileOptions.mlx())",
        "\"tf_dsv41_ix_scores_i8\"",
    }) |needle| try t.expect(std.mem.indexOf(u8, ix, needle) != null);
    // both prompt paths score through encode: the layer loop and the fast path's short-row and plain launches
    try t.expect(std.mem.indexOf(u8, @embedFile("prompt_layer.zig"), "try ix.encode(&x.p.index, e,") != null);
    try t.expect(std.mem.indexOf(u8, @embedFile("prompt_layer_fast.zig"), "try ix.encode(&x.p.index, e,") != null);
}
