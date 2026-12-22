//! Device-free TFQ Metal bit extraction, activation quantization, and source contracts.
const std = @import("std");
const t = std.testing;
const fmt = @import("core").tfq6_format;
const source = @import("kernel_sources").dsv41.tfq6;

fn extractBits(v: u32, start: u32, width: u32) u32 {
    return (v >> @as(u5, @intCast(start))) & ((@as(u32, 1) << @as(u5, @intCast(width))) - 1);
}

fn insertBits(base: u32, v: u32, start: u32, width: u32) u32 {
    const mask = (@as(u32, 1) << @as(u5, @intCast(width))) - 1;
    const sh: u5 = @intCast(start);
    return (base & ~(mask << sh)) | ((v & mask) << sh);
}

const Lane = struct { states: [2]u32, rotated: [2]u32, packed_words: [2]u32 };

fn metalLowLane(w: []const u32, r2: u32, l: u32) Lane {
    const ks_c = if (r2 <= 2) r2 << 1 else if (r2 & 1 != 0) @as(u32, 6) else 8;
    const f_bits = if (r2 <= 2) 0 else (r2 - 3) >> 1;
    const w_c = ks_c << 1;
    const b0 = (32 - 18 + ks_c) + (2 * ks_c) * l;
    const widx = b0 >> 5;
    const off: u5 = @intCast(b0 & 31);
    const roff: u5 = @intCast((32 - @as(u32, off)) & 31);
    const t0w = if (widx == 0) fmt.tfq6_seed else w[widx - 1];
    const t1w = w[if (f_bits > 0) widx else @min(widx, w_c - 1)];
    const u = (t0w << off) | ((t1w >> roff) & (if (off != 0) @as(u32, 0xFFFFFFFF) else 0));
    const x0 = u >> 14;
    const x1 = extractBits(u, 14 - ks_c, 18);
    const rx0 = insertBits(u >> 21, x0, 11, 7);
    const rx1 = insertBits(extractBits(u, 21 - ks_c, 11), x1, 11, 7);
    const ph = (l & 1) * 2;
    const a = [2]u32{ x0 *% fmt.m0[ph], x1 *% fmt.m0[ph + 1] };
    const b = [2]u32{ rx0 *% fmt.m1[ph], rx1 *% fmt.m1[ph + 1] };
    const bias_byte: u32 = if (r2 <= 4) 98 else if (r2 == 5) 92 else 93;
    const bias = bias_byte * 0x01010101;
    var fb = [2]u32{ bias, bias };
    if (f_bits == 1) {
        const b2: u32 = if (r2 == 5) 12 else 10;
        const fw = w[w_c + (l >> 2)] >> @as(u5, @intCast((l & 3) * 2));
        fb[0] = (fw & 0x01010101) *% b2 +% bias;
        fb[1] = ((fw >> 1) & 0x01010101) *% b2 +% bias;
    }
    var pk: [2]u32 = undefined;
    for (0..2) |i| {
        const mask = 0x0F0F0F0F;
        const s = ((a[i] & mask) +% (b[i] & mask)) +% (((a[i] >> 4) & mask) +% ((b[i] >> 4) & mask));
        pk[i] = (s +% fb[i]) ^ 0x80808080;
    }
    return .{ .states = .{ x0, x1 }, .rotated = .{ rx0, rx1 }, .packed_words = pk };
}

fn cudaState(words: []const u32, r2: u32, step: u32) u32 {
    const ks = if (r2 <= 2) r2 << 1 else if (r2 & 1 != 0) @as(u32, 6) else 8;
    const b_lo = 14 + ((step & 31) + 1) * ks;
    const wi = (b_lo >> 5) + (if (step >= 32) ks else 0);
    const off: u5 = @intCast(b_lo & 31);
    const hi = if (wi == 0) fmt.tfq6_seed else words[wi - 1];
    const lo = if (wi < 2 * ks) words[wi] else 0;
    const funnel = if (off == 0) hi else (hi << off) | (lo >> @as(u5, @intCast(32 - @as(u32, off))));
    return funnel >> 14;
}

fn checkTile(words: []const u32, r2: u32) !void {
    var expected: [256]i8 = undefined;
    var states: [64]u32 = undefined;
    try fmt.decodeTileI8(words, r2, &expected, &states);
    for (0..32) |lane| {
        const actual = metalLowLane(words, r2, @intCast(lane));
        for (0..2) |j| {
            const step = 2 * lane + j;
            const x = states[step];
            try t.expectEqual(x, actual.states[j]);
            try t.expectEqual(x, cudaState(words, r2, @intCast(step)));
            try t.expectEqual(((x >> 7) | (x << 11)) & fmt.tfq6_mask, actual.rotated[j]);
            for (0..4) |v| {
                const byte: u8 = @truncate(actual.packed_words[j] >> @as(u5, @intCast(8 * v)));
                try t.expectEqual(expected[4 * step + v], @as(i8, @bitCast(byte)));
            }
        }
    }
}

test "dsv41 tfq low rates: every lane's Metal states and bytes equal the format and CUDA extraction" {
    var storage: [24]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x6A09E667);
    for (1..7) |rate| {
        const r2: u32 = @intCast(rate);
        const words = storage[0 .. 4 * rate];
        @memset(words, 0);
        try checkTile(words, r2);
        // Zero plus each input basis bit proves the affine extraction for every packed window.
        for (0..words.len * 32) |bit| {
            words[bit / 32] = @as(u32, 1) << @as(u5, @intCast(bit % 32));
            try checkTile(words, r2);
            words[bit / 32] = 0;
        }
        @memset(words, 0xFFFFFFFF);
        try checkTile(words, r2);
        for (0..128) |_| {
            for (words) |*w| w.* = prng.random().int(u32);
            try checkTile(words, r2);
        }
    }
}

fn body(name: []const u8, next: []const u8) ![]const u8 {
    const start = std.mem.indexOf(u8, source, name) orelse return error.MissingMetalFunction;
    const rest = source[start..];
    const end = std.mem.indexOf(u8, rest, next) orelse return error.MissingMetalBoundary;
    return rest[0..end];
}

fn contains(text: []const u8, needle: []const u8) !void {
    try t.expect(std.mem.indexOf(u8, text, needle) != null);
}

test "dsv41 tfq source: all unit bits and tile word strides equal the canonical rate table" {
    const start = (std.mem.indexOf(u8, source, "TFQ6_UNIT_TBL[13] = {") orelse return error.MissingUnitTable) +
        "TFQ6_UNIT_TBL[13] = {".len;
    const end = std.mem.indexOfScalarPos(u8, source, start, '}') orelse return error.MissingUnitTable;
    var entries = std.mem.tokenizeAny(u8, source[start..end], ", \n\r\t");
    for (fmt.rate_specs, 0..) |rp, r2| {
        const token = entries.next() orelse return error.MissingUnitEntry;
        const unit = try std.fmt.parseFloat(f32, std.mem.trimEnd(u8, token, "f"));
        try t.expectEqual(rp.unit_u32, @as(u32, @bitCast(unit)));
        try t.expectEqual(@as(u32, @intCast(4 * r2)), rp.w_tot);
    }
    try t.expect(entries.next() == null);
    const low = try body("uint2 tfq6_decode_low_dyn(", "// Templated Ultra-Lean");
    for ([_][]const u8{
        "ks_c = (r2 <= 2u) ? (r2 << 1u) : ((r2 & 1u) ? 6u : 8u)",
        "f_bits = (r2 <= 2u) ? 0u : ((r2 - 3u) >> 1)",
        "w_c = ks_c << 1u",
        "b0  = (32u - 18u + ks_c) + (2u * ks_c) * l",
        "widx = b0 >> 5",
        "off = b0 & 31u",
        "roff = (32u - off) & 31u",
        "select(w[(widx > 0u) ? (widx - 1u) : 0u], TFQ6_SEED, widx == 0u)",
        "w[(f_bits > 0u) ? widx : min(widx, w_c - 1u)]",
        "(t0w << off) | ((t1w >> roff) & ((off != 0u) ? 0xFFFFFFFFu : 0u))",
        "x0 = u >> 14u",
        "x1 = extract_bits(u, 14u - ks_c, 18u)",
        "rx0 = insert_bits(u >> 21u, x0, 11u, 7u)",
        "rx1 = insert_bits(extract_bits(u, 21u - ks_c, 11u), x1, 11u, 7u)",
    }) |needle| try contains(low, needle);
    try t.expect(std.mem.indexOf(u8, low, "ks_c ==") == null);
    const pf_decode = try body("inline void tfq6_pf_decode_blk(", "inline void tfq6_pf_quant128_i8_su(");
    try contains(pf_decode, "const uint tw = 4u * r2");
    try contains(pf_decode, "tfq6_decode_low_dyn(");
}

test "dsv41 tfq source: independent A8 gate, up, down and NAX prep share exact quantization" {
    const quant = try body("inline char4 tfq6_quant_a8_simd4(", "inline void tfq6_prep_a8_simd4(");
    for ([_][]const u8{
        "simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))))",
        "x_sc = (amax > 0.0f) ? precise::divide(amax, 127.0f) : 0.0f",
        "inv_sc = (amax > 0.0f) ? precise::divide(1.0f, x_sc) : 0.0f",
        "char4(clamp(rint(v * inv_sc), float4(-127.0f), float4(127.0f)))",
    }) |needle| try contains(quant, needle);
    const a8 = try body("inline void tfq6_prep_a8_simd4(", "// Comptime-Templated");
    try contains(a8, "tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE)");
    try contains(a8, "x_i8 = float4(tfq6_quant_a8_simd4(v, x_sc))");
    try contains(a8, "v = x_i8 * (x_sc * 0.25f)");
    const gu = try body("void tfq6_dsv41_prep_x(", "void tfq6_dsv41_gu_1sg_m1(");
    try contains(gu, "if ((d.flags & 2u) != 0u) tfq6_prep_a8_simd4(vg, lane)");
    try contains(gu, "else tfq6_fwht128_simd4(vg, lane, TFQ6_FWHT_SCALE_Q4)");
    try contains(gu, "if ((d.flags & 4u) != 0u) tfq6_prep_a8_simd4(vu, lane)");
    try contains(gu, "else tfq6_fwht128_simd4(vu, lane, TFQ6_FWHT_SCALE_Q4)");
    const down = try body("void tfq6_dsv41_gu_reduce_swiglu_prep_dn(", "void tfq6_dsv41_down_1sg_m1(");
    try contains(down, "if ((d.flags & 8u) != 0u) tfq6_prep_a8_simd4(act, lane)");
    try contains(down, "else tfq6_fwht128_simd4(act, lane, TFQ6_FWHT_SCALE_Q4)");
    const pf_quant = try body("inline void tfq6_pf_quant128_i8_su(", "void tfq6_dsv41_pf_gu_nax(");
    try contains(pf_quant, "tfq6_fwht128_simd4(vx, lane, TFQ6_FWHT_SCALE)");
    try contains(pf_quant, "tfq6_quant_a8_simd4(vx, sc_out)");
    const pf_gu = try body("void tfq6_dsv41_pf_gu_nax(", "void tfq6_dsv41_pf_down_nax(");
    try contains(pf_gu, "if ((d.flags & 2u) == 0u || (d.flags & 4u) == 0u || (d.flags & 8u) == 0u) return");
    try contains(pf_gu, "g_su4, c0, lane, dst, sc_v");
    try contains(pf_gu, "u_su4, c0, lane, sm_a + m * 128u, sc_v");
    try contains(pf_gu, "tfq6_quant_a8_simd4(act, asc)");
    try contains(source, "if ((d.flags & 8u) == 0u) return");
}

fn quantA8(rot: *const [128]f32, out: *[128]f16) void {
    var amax: f32 = 0;
    for (rot) |v| amax = @max(amax, @abs(v));
    const x_sc: f32 = if (amax > 0) amax / 127.0 else 0;
    const inv_sc: f32 = if (amax > 0) 1.0 / x_sc else 0;
    for (rot, out) |v, *dst| {
        const q: i8 = @intFromFloat(std.math.clamp(fmt.rintF64(v * inv_sc), -127.0, 127.0));
        dst.* = @floatCast(@as(f32, @floatFromInt(q)) * (x_sc * 0.25));
    }
}

test "dsv41 tfq A8: zero, ties, signed blocks, and quarter scale match the normative quantizer" {
    var input: [128]f32 = undefined;
    for (&input, 0..) |*v, i| v.* = @bitCast(if (i & 1 == 0) @as(u32, 0x80000000) else 0);
    var actual: [128]f16 = undefined;
    quantA8(&input, &actual);
    for (actual) |v| try t.expectEqual(@as(u16, 0), @as(u16, @bitCast(v)));
    for ([_]f32{ 1, -1, 0.125, -0.125, 16, -16 }) |scale| {
        for (&input, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) - 63.5) * scale;
        input[127] = 127 * @abs(scale);
        quantA8(&input, &actual);
        var amax: f64 = 0;
        for (input) |v| amax = @max(amax, @abs(@as(f64, v)));
        const sc = amax / 127.0;
        for (input, actual) |v, got| {
            const q = std.math.clamp(fmt.rintF64(@as(f64, v) * (1.0 / sc)), -127.0, 127.0);
            const want: f16 = @floatCast(q * (sc * 0.25));
            try t.expectEqual(@as(u16, @bitCast(want)), @as(u16, @bitCast(got)));
        }
    }
}

test "dsv41 tfq source: multi-token FP16 FMA order matches m1 (pk.x before pk.y)" {
    try t.expect(std.mem.indexOf(u8, source, "fma(w0, as_type<half4>(xv0.x), fma(w1,") == null);
    try t.expect(std.mem.indexOf(u8, source, "fma(w0, as_type<half4>(xv1.x), fma(w1,") == null);
    try t.expect(std.mem.indexOf(u8, source, "fma(w0, as_type<half4>(xv2.x), fma(w1,") == null);
    try t.expect(std.mem.indexOf(u8, source, "fma(w0, as_type<half4>(xv3.x), fma(w1,") == null);
    try t.expect(std.mem.indexOf(u8, source, "fma(w0, p0[0], fma(w1,") == null);
    try t.expect(std.mem.indexOf(u8, source, "fma(w0, p1[0], fma(w1,") == null);
    try t.expect(std.mem.indexOf(u8, source, "fma(w0, p2[0], fma(w1,") == null);
    try t.expect(std.mem.indexOf(u8, source, "fma(w0, p3[0], fma(w1,") == null);
    const m2 = try body("inline float2 tfq6_dot_m2_t(", "inline float2 tfq6_dispatch_m2(");
    try contains(m2, "fma(w1, as_type<half4>(xv0.y), fma(w0, as_type<half4>(xv0.x), h0))");
    try contains(m2, "fma(w1, as_type<half4>(xv1.y), fma(w0, as_type<half4>(xv1.x), h1))");
    const m2_low = try body("inline float2 tfq6_dispatch_m2(", "// Templated Multi-Token");
    try contains(m2_low, "fma(w1, p0[1], fma(w0, p0[0], h0))");
    try contains(m2_low, "fma(w1, p1[1], fma(w0, p1[0], h1))");
    const multi = try body("inline float4 tfq6_dot_multi_t(", "inline float4 tfq6_dispatch_multi(");
    try contains(multi, "fma(w1, as_type<half4>(xv2.y), fma(w0, as_type<half4>(xv2.x), h2))");
    try contains(multi, "fma(w1, as_type<half4>(xv3.y), fma(w0, as_type<half4>(xv3.x), h3))");
    const multi_low = try body("inline float4 tfq6_dispatch_multi(", "// KERNEL 1:");
    try contains(multi_low, "fma(w1, p0[1], fma(w0, p0[0], h0))");
    try contains(multi_low, "fma(w1, p3[1], fma(w0, p3[0], h3))");
    const m23 = try body("inline float3 tfq6_dot_m23_t(", "inline float3 tfq6_dispatch_m23(");
    try contains(m23, "fma(w1, as_type<half4>(xv0.y), fma(w0, as_type<half4>(xv0.x), h0))");
    try contains(m23, "fma(w1, as_type<half4>(xv2.y), fma(w0, as_type<half4>(xv2.x), h2))");

    // Demonstrate FP16 non-associativity: nested w0-first equals m1 bit-for-bit, while reversed order drifts.
    const w0 = [_]f16{ 7.0, -5.0, 11.0, -3.0, 9.0, -13.0, 4.0, 6.0 };
    const w1 = [_]f16{ -9.0, 12.0, -8.0, 15.0, -6.0, 7.0, -11.0, 5.0 };
    const x0 = [_]f16{ 0.37, -0.19, 0.43, 0.29, -0.31, 0.17, 0.23, -0.41 };
    const x1 = [_]f16{ 0.27, 0.39, -0.23, -0.17, 0.41, -0.29, 0.13, 0.33 };
    var h_m1: f16 = 0;
    var h_nested: f16 = 0;
    var h_reversed: f16 = 0;
    for (0..8) |i| {
        h_m1 = @mulAdd(f16, w0[i], x0[i], h_m1);
        h_m1 = @mulAdd(f16, w1[i], x1[i], h_m1);
        h_nested = @mulAdd(f16, w1[i], x1[i], @mulAdd(f16, w0[i], x0[i], h_nested));
        h_reversed = @mulAdd(f16, w0[i], x0[i], @mulAdd(f16, w1[i], x1[i], h_reversed));
    }
    try t.expectEqual(@as(u16, @bitCast(h_m1)), @as(u16, @bitCast(h_nested)));
    try t.expect(@as(u16, @bitCast(h_m1)) != @as(u16, @bitCast(h_reversed)));
}
