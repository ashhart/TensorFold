//! Host checks that the coalesced 6/8-bit GEMV and fused LM-head argmax keep qmv_affine_any's binary32 arithmetic.
const std = @import("std");
const shaders = @import("shaders");

const P = struct { n: u32, k: u32, bits: u32, gs: u32 };

/// The kernels' extract_q_lane: element `lane` of a 32-element chunk packed in `bits` words.
fn extractQLane(chunk: []const u32, lane: u32, bits: u32) u32 {
    const bit_off = lane * bits;
    const wi = bit_off >> 5;
    const sh: u5 = @intCast(bit_off & 31);
    var v = chunk[wi] >> sh;
    if (@as(u32, sh) + bits > 32) v |= chunk[wi + 1] << @intCast(32 - @as(u32, sh));
    return v & ((@as(u32, 1) << @intCast(bits)) - 1);
}

/// simd_sum over 32 lanes as a butterfly; the witness values make every order exact.
fn simdSum(v: [32]f32) f32 {
    var a = v;
    var off: usize = 16;
    while (off > 0) : (off >>= 1) {
        for (0..off) |i| a[i] = a[i] + a[i + off];
    }
    return a[0];
}

fn bf16(x: f32) f32 {
    const u: u32 = @bitCast(x);
    const r = u +% (0x7FFF + ((u >> 16) & 1));
    return @bitCast(r & 0xFFFF_0000);
}

/// The lane order of af_rows2_exact and qmv_affine_any: element c * 32 + l per lane, fma(fma(q, sc, bi), xv, acc).
fn rowExact(p: P, w: []const u32, sc: []const f32, bi: []const f32, x: []const f32, row: u32) f32 {
    const words_per_row = (p.k / 32) * p.bits;
    const groups = p.k / p.gs;
    var lanes: [32]f32 = @splat(0);
    for (0..32) |l| {
        var acc: f32 = 0;
        for (0..groups) |g| {
            const s = sc[row * groups + g];
            const b = bi[row * groups + g];
            for (0..p.gs / 32) |ci| {
                const c = g * (p.gs / 32) + ci;
                const chunk = w[row * words_per_row + c * p.bits ..][0..p.bits];
                const q: f32 = @floatFromInt(extractQLane(chunk, @intCast(l), p.bits));
                acc = @mulAdd(f32, @mulAdd(f32, q, s, b), x[c * 32 + l], acc);
            }
        }
        lanes[l] = acc;
    }
    return simdSum(lanes);
}

/// The factored form the fused kernels must not use: fma(scale, dot16, fma(bias, xsum16, acc)) per 16-element block.
fn rowFactored(p: P, w: []const u32, sc: []const f32, bi: []const f32, x: []const f32, row: u32) f32 {
    const words_per_row = (p.k / 32) * p.bits;
    const groups = p.k / p.gs;
    var lanes: [32]f32 = @splat(0);
    var qi: u32 = 0;
    while (qi < p.k / 16) : (qi += 1) {
        const g = qi * 16 / p.gs;
        var dot: f32 = 0;
        var xsum: f32 = 0;
        for (0..16) |e| {
            const idx = qi * 16 + e;
            const chunk = w[row * words_per_row + (idx / 32) * p.bits ..][0..p.bits];
            const q: f32 = @floatFromInt(extractQLane(chunk, @intCast(idx % 32), p.bits));
            dot = @mulAdd(f32, q, x[idx], dot);
            xsum += x[idx];
        }
        const l = qi % 32;
        lanes[l] = @mulAdd(f32, sc[row * groups + g], dot, @mulAdd(f32, bi[row * groups + g], xsum, lanes[l]));
    }
    return simdSum(lanes);
}

/// Stage-1 argmax of af_qmv_1_argmax over BF16-rounded logits: finite only, ties to the lowest index.
fn argmax(vals: []const f32) u32 {
    var best_v = -std.math.inf(f32);
    var best_i: u32 = std.math.maxInt(u32);
    for (vals, 0..) |v, i| {
        const idx: u32 = @intCast(i);
        if (std.math.isFinite(v) and (v > best_v or (v == best_v and idx < best_i))) {
            best_v = v;
            best_i = idx;
        }
    }
    return best_i;
}

test "bias 2^24 witness: coalesced u8 GEMV rounds like the reference to BF16 0 and argmax 0" {
    const p: P = .{ .n = 32, .k = 64, .bits = 8, .gs = 64 };
    const words_per_row = (p.k / 32) * p.bits;
    var w: [32 * 16]u32 = @splat(0);
    w[1 * words_per_row] = 1; // code[1, 0] = 1: byte 0 of row 1.
    const sc: [32]f32 = @splat(1);
    const bi: [32]f32 = @splat(16777216);
    var x: [64]f32 = @splat(0);
    x[0] = 1;
    x[1] = -1;

    var exact: [32]f32 = undefined;
    var factored: [32]f32 = undefined;
    for (0..p.n) |r| {
        exact[r] = bf16(rowExact(p, &w, &sc, &bi, &x, @intCast(r)));
        factored[r] = bf16(rowFactored(p, &w, &sc, &bi, &x, @intCast(r)));
    }
    try std.testing.expectEqual(@as(f32, 0), exact[1]);
    try std.testing.expectEqual(@as(u32, 0), argmax(&exact));
    // The factored form is the rejected one: it yields 1 for row 1 and moves the argmax to index 1.
    try std.testing.expectEqual(@as(f32, 1), factored[1]);
    try std.testing.expectEqual(@as(u32, 1), argmax(&factored));
}

test "6-bit lane extraction matches the 8-bit layout for the same codes" {
    var w6: [6]u32 = @splat(0);
    for (0..32) |l| {
        const off = l * 6;
        w6[off / 32] |= @as(u32, @intCast(l)) << @intCast(off % 32);
        if (off % 32 + 6 > 32) w6[off / 32 + 1] |= @as(u32, @intCast(l)) >> @intCast(32 - off % 32);
    }
    for (0..32) |l| try std.testing.expectEqual(@as(u32, @intCast(l)), extractQLane(&w6, @intCast(l), 6));
}

fn fastSource() []const u8 {
    const src = shaders.affine_any;
    const start = std.mem.indexOf(u8, src, "inline float2 af_rows2_exact(") orelse return "";
    return src[start..];
}

test "coalesced affine kernels keep the per-element reference FMA and no factored scale or bias" {
    const src = fastSource();
    try std.testing.expect(src.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, src, "acc0 = fma(fma(float(q0), sc0, bi0), xv, acc0);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "acc1 = fma(fma(float(q1), sc1, bi1), xv, acc1);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "const float xv = float(X[c * 32u + uint(lane)]);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "extract_q_lane(w0 + (size_t)c * bits, lane, bits, mask)") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "xsum") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "af_dot16") == null);
    for ([_][]const u8{ "qmv_1_u6(", "qmv_1_u8(", "qmv_1_u6_argmax(", "qmv_1_u8_argmax(" }) |k| {
        try std.testing.expect(std.mem.indexOf(u8, src, k) != null);
    }
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, src, "af_qmv_1(X, W, scales, biases, Y, p, "));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, src, "af_qmv_1_argmax(X, W, scales, biases, chunk_val, chunk_idx, p, "));
}

/// Line index of the first line defining `name` (an `inline` helper or a kernel), or null.
fn definedAt(src: []const u8, name: []const u8) ?usize {
    var it = std.mem.splitScalar(u8, src, '\n');
    var i: usize = 0;
    while (it.next()) |raw| : (i += 1) {
        const line = std.mem.trimStart(u8, raw, " ");
        const at = std.mem.indexOf(u8, line, name) orelse continue;
        if (at == 0 or line[at - 1] != ' ' or at + name.len >= line.len or line[at + name.len] != '(') continue;
        if (std.mem.startsWith(u8, line, "inline ") or std.mem.indexOf(u8, line, "void ") != null) return i;
    }
    return null;
}

test "the turbo GEMV library defines every af_ and turbo_ helper before its first call" {
    const src = shaders.turbo_gemv;
    var it = std.mem.splitScalar(u8, src, '\n');
    var line_no: usize = 0;
    var calls: usize = 0;
    while (it.next()) |line| : (line_no += 1) {
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, line, pos, "(")) |paren| : (pos = paren + 1) {
            var start = paren;
            while (start > 0 and (std.ascii.isAlphanumeric(line[start - 1]) or line[start - 1] == '_')) start -= 1;
            const name = line[start..paren];
            if (!std.mem.startsWith(u8, name, "af_") and !std.mem.startsWith(u8, name, "turbo_")) continue;
            const def = definedAt(src, name) orelse return error.UndefinedMetalHelper;
            try std.testing.expect(def <= line_no);
            calls += 1;
        }
    }
    try std.testing.expect(calls > 0);
    try std.testing.expect(definedAt(src, "af_dot16_u6") != null);
}
