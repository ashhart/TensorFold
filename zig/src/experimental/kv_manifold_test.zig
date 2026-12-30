//! Host unit tests for experimental ManifoldKV v4/v5 codec primitives.
const std = @import("std");
const kv = @import("kv_manifold.zig");

const Format = kv.Format;
const head_dim = kv.head_dim;
const num_sinks = kv.num_sinks;

test "ManifoldKV layout sizes, byte budgets, and CLI format parsing" {
    try std.testing.expectEqual(@as(usize, 64), Format.manifold_2b.payloadBytes());
    try std.testing.expectEqual(@as(usize, 96), Format.manifold_3b.payloadBytes());
    try std.testing.expectEqual(@as(usize, 128), Format.manifold_4b.payloadBytes());
    try std.testing.expectEqual(@as(usize, 160), Format.manifold_5b.payloadBytes());
    try std.testing.expectEqual(Format.manifold_2b, Format.parse("manifold_2b").?);
    try std.testing.expectEqual(Format.manifold_3b, Format.parse("manifold_3b").?);
    try std.testing.expectEqual(Format.manifold_4b, Format.parse("manifold_4b").?);
    try std.testing.expectEqual(Format.manifold_5b, Format.parse("manifold_5b").?);
    try std.testing.expect(Format.parse("int4") == null);
    try std.testing.expectError(error.InvalidHeadDim, Format.manifold_4b.rowPayloadBytes(128));
    try std.testing.expectError(error.InvalidHeadDim, Format.rowScaleBytes(128));
    const sink_b = try Format.sinkBytesPerLayer(4, head_dim);
    try std.testing.expectEqual(@as(usize, 4 * 2 * 4 * 256 * 2), sink_b);
    const cache_b = try Format.manifold_2b.cacheBytes(16, 4, 1024, head_dim);
    try std.testing.expectEqual(@as(usize, 16 * 2 * 4 * 1024 * (64 + 2)), cache_b);
}

test "ManifoldKV FWHT-256 is orthonormal and self-inverse" {
    var x: [head_dim]f32 = undefined;
    var norm0: f64 = 0.0;
    for (0..head_dim) |i| {
        x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.37) + 0.5 * @cos(@as(f32, @floatFromInt(i)) * 1.13);
        norm0 += @as(f64, x[i]) * @as(f64, x[i]);
    }
    var y = x;
    kv.fwht256(&y);
    var norm1: f64 = 0.0;
    for (y) |v| norm1 += @as(f64, v) * @as(f64, v);
    try std.testing.expectApproxEqRel(norm0, norm1, 1e-5);
    kv.fwht256(&y);
    for (0..head_dim) |i| try std.testing.expectApproxEqAbs(x[i], y[i], 1e-5);
}

test "ManifoldKV 2/3/4/5-bit unbiased key projection, value MSE, and exact 4-token sinks" {
    var prng = std.Random.DefaultPrng.init(0x5eed1234);
    const rand = prng.random();
    const formats = [_]Format{ .manifold_2b, .manifold_3b, .manifold_4b, .manifold_5b };
    const mse_ceil = [_]f64{ 0.145, 0.045, 0.015, 0.005 };
    for (formats, mse_ceil) |fmt, ceil| {
        var total_proj: f64 = 0.0;
        var total_mse: f64 = 0.0;
        const trials: usize = 64;
        var buf: [160]u8 = undefined;
        var sc: u16 = 0;
        for (0..trials) |_| {
            var k: [head_dim]f32 = undefined;
            var v: [head_dim]f32 = undefined;
            for (0..head_dim) |d| {
                k[d] = rand.floatNorm(f32);
                v[d] = rand.floatNorm(f32);
            }
            var kr = k;
            var vr = v;
            kv.fwht256(&kr);
            kv.fwht256(&vr);
            kv.quantizeRotated(fmt, true, &kr, buf[0..fmt.payloadBytes()], &sc, null, null, null);
            var kh: [head_dim]f32 = undefined;
            kv.dequantizeRotated(fmt, buf[0..fmt.payloadBytes()], sc, &kh, null, null, 0);
            var num: f64 = 0.0;
            var den: f64 = 0.0;
            for (0..head_dim) |d| {
                num += @as(f64, kr[d]) * @as(f64, kh[d]);
                den += @as(f64, kr[d]) * @as(f64, kr[d]);
            }
            total_proj += num / den;
            kv.quantizeRotated(fmt, false, &vr, buf[0..fmt.payloadBytes()], &sc, null, null, null);
            var vh: [head_dim]f32 = undefined;
            kv.dequantizeRotated(fmt, buf[0..fmt.payloadBytes()], sc, &vh, null, null, 0);
            var err_sq: f64 = 0.0;
            var v_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const diff = @as(f64, vr[d]) - @as(f64, vh[d]);
                err_sq += diff * diff;
                v_sq += @as(f64, vr[d]) * @as(f64, vr[d]);
            }
            total_mse += err_sq / v_sq;
        }
        const mean_proj = total_proj / @as(f64, trials);
        const mean_mse = total_mse / @as(f64, trials);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), mean_proj, 0.005);
        try std.testing.expect(mean_mse < ceil);
    }
    var sink_buf: [num_sinks * head_dim]u16 = @splat(0);
    var sink_mask: u32 = 0;
    var blk: [64]u8 = undefined;
    var sc: u16 = 0;
    var row: [head_dim]f32 = undefined;
    for (0..head_dim) |d| row[d] = @as(f32, @floatFromInt(@as(i32, @intCast(d)) - 128)) * 0.0125;
    kv.quantizeRotated(.manifold_2b, true, &row, &blk, &sc, 2, &sink_buf, &sink_mask);
    try std.testing.expectEqual(@as(u32, 1 << 2), sink_mask);
    var got_sink: [head_dim]f32 = undefined;
    kv.dequantizeRotated(.manifold_2b, &blk, sc, &got_sink, 2, &sink_buf, sink_mask);
    for (0..head_dim) |d| {
        const want: f32 = @floatCast(@as(f16, @floatCast(row[d])));
        try std.testing.expectEqual(want, got_sink[d]);
    }
    var got_quant: [head_dim]f32 = undefined;
    kv.dequantizeRotated(.manifold_2b, &blk, sc, &got_quant, 2, &sink_buf, 0);
    var diff_count: usize = 0;
    for (0..head_dim) |d| if (got_quant[d] != got_sink[d]) {
        diff_count += 1;
    };
    try std.testing.expect(diff_count > 128);
}

test "ManifoldKV S4D-2b strictly beats scalar 2b at identical 64-byte budget + bit-15 DC gate" {
    var prng = std.Random.DefaultPrng.init(0x2026cafe);
    const rand = prng.random();
    var mse_scalar: f64 = 0.0;
    var mse_s4d: f64 = 0.0;
    var proj_s4d: f64 = 0.0;
    const trials: usize = 128;
    var buf: [64]u8 = undefined;
    var sc: u16 = 0;
    for (0..trials) |_| {
        var v: [head_dim]f32 = undefined;
        for (0..head_dim) |d| v[d] = rand.floatNorm(f32);
        kv.fwht256(&v);
        var v_sq: f64 = 0.0;
        for (v) |x| v_sq += @as(f64, x) * @as(f64, x);

        kv.quantizeRotated(.manifold_2b, false, &v, &buf, &sc, null, null, null);
        var h_sc: [head_dim]f32 = undefined;
        kv.dequantizeRotated(.manifold_2b, &buf, sc, &h_sc, null, null, 0);
        var e_sc: f64 = 0.0;
        for (0..head_dim) |d| e_sc += (@as(f64, v[d]) - h_sc[d]) * (@as(f64, v[d]) - h_sc[d]);
        mse_scalar += e_sc / v_sq;

        kv.quantizeRotated(.manifold_s4d_2b, false, &v, &buf, &sc, null, null, null);
        var h_s4d: [head_dim]f32 = undefined;
        kv.dequantizeRotated(.manifold_s4d_2b, &buf, sc, &h_s4d, null, null, 0);
        var e_s4d: f64 = 0.0;
        for (0..head_dim) |d| e_s4d += (@as(f64, v[d]) - h_s4d[d]) * (@as(f64, v[d]) - h_s4d[d]);
        mse_s4d += e_s4d / v_sq;

        kv.quantizeRotated(.manifold_s4d_2b, true, &v, &buf, &sc, null, null, null);
        kv.dequantizeRotated(.manifold_s4d_2b, &buf, sc, &h_s4d, null, null, 0);
        var dot: f64 = 0.0;
        for (0..head_dim) |d| dot += @as(f64, v[d]) * h_s4d[d];
        proj_s4d += dot / v_sq;
    }
    try std.testing.expect(mse_s4d < mse_scalar * 0.90);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), proj_s4d / @as(f64, trials), 0.005);

    for (0..256) |c| try std.testing.expectEqual(@as(u8, @intCast(c)), kv.s4dEncode4(kv.s4dDecode4(@intCast(c))));
    const g1 = kv.unpackScaleWithGate(kv.packScaleWithGate(1.25, true));
    const g0 = kv.unpackScaleWithGate(kv.packScaleWithGate(1.25, false));
    try std.testing.expect(g1.use_dc and !g0.use_dc);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), g1.scale, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), g0.scale, 1e-3);
}

test "ManifoldKV FP16 scale clamps extreme, Inf, and NaN inputs without emitting Inf/NaN" {
    const formats = [_]Format{ .manifold_s4d_2b, .manifold_2b, .manifold_3b, .manifold_4b, .manifold_5b };
    var blk: [160]u8 = undefined;
    var out: [head_dim]f32 = undefined;
    var codes: [head_dim]u8 = @splat(0);
    var sc_u16: u16 = 0;

    const bad_scales = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), -10.0, 0.0, 1e6, 65504.0, 65520.0 };
    for (bad_scales) |sc| {
        kv.packPayload(.manifold_4b, sc, &codes, blk[0..128], &sc_u16);
        const h: f16 = @bitCast(sc_u16);
        try std.testing.expect(std.math.isFinite(h));
        try std.testing.expect(@as(f32, @floatCast(h)) >= 0.0);
        try std.testing.expect(@as(f32, @floatCast(h)) <= 65504.0);
        const g = kv.unpackScaleWithGate(kv.packScaleWithGate(sc, true));
        try std.testing.expect(std.math.isFinite(g.scale));
        try std.testing.expect(g.scale >= 0.0 and g.scale <= 65504.0);
    }

    var extreme: [head_dim]f32 = undefined;
    var huge_sq: [head_dim]f32 = undefined;
    var with_nan: [head_dim]f32 = @splat(1.0);
    var with_inf: [head_dim]f32 = @splat(1.0);
    for (0..head_dim) |d| {
        const sign: f32 = if ((d & 1) == 0) 1.0 else -1.0;
        extreme[d] = sign * 1.0e5;
        huge_sq[d] = sign * 1.0e20;
    }
    with_nan[7] = std.math.nan(f32);
    with_inf[13] = std.math.inf(f32);

    const cases = [_]*const [head_dim]f32{ &extreme, &huge_sq, &with_nan, &with_inf };
    for (formats) |fmt| {
        const nb = fmt.payloadBytes();
        for ([_]bool{ true, false }) |is_key| {
            for (cases) |row_ptr| {
                kv.quantizeRotated(fmt, is_key, row_ptr, blk[0..nb], &sc_u16, null, null, null);
                const h: f16 = @bitCast(sc_u16);
                try std.testing.expect(std.math.isFinite(h));
                kv.dequantizeRotated(fmt, blk[0..nb], sc_u16, &out, null, null, 0);
                for (out) |v| try std.testing.expect(std.math.isFinite(v));
            }
        }
    }
}

test "ManifoldKV v4/v5: manifold_4b_s4d2b, S4D-2b++ SWAR, P=16/M=4 anchor DC, and NoPE guard" {
    const asym = Format.parse("manifold_4b_s4d2b").?;
    try std.testing.expectEqual(Format.manifold_4b_s4d2b, asym);
    try std.testing.expect(asym.isAsymmetric());
    try std.testing.expectEqual(Format.manifold_4b, asym.keyFormat());
    try std.testing.expectEqual(Format.manifold_s4d_2b, asym.valueFormat());
    try std.testing.expectEqual(@as(u8, 4), asym.keyBits());
    try std.testing.expectEqual(@as(u8, 2), asym.valueBits());
    try std.testing.expectEqual(@as(usize, 128), asym.keyPayloadBytes());
    try std.testing.expectEqual(@as(usize, 64), asym.valuePayloadBytes());
    try std.testing.expectEqual(
        @as(usize, 4 * 2 * 128 * (128 + 2 + 64 + 2)),
        try asym.cacheBytes(4, 2, 128, head_dim),
    );

    for (0..256) |code_usize| {
        const code: u8 = @intCast(code_usize);
        const packed_fp8 = kv.s4dDecode4Fp8Swar(code);
        const base = kv.s4d_shapes16_fp8[code & 15];
        for (0..4) |j| {
            const got_byte: u8 = @truncate(packed_fp8 >> @intCast(8 * j));
            const base_byte: u8 = @truncate(base >> @intCast(8 * j));
            const want_sign: u8 = if (((code >> @intCast(4 + j)) & 1) != 0) 0x80 else 0x00;
            try std.testing.expectEqual(base_byte ^ want_sign, got_byte);
        }
    }

    var prng = std.Random.DefaultPrng.init(0x2026feed);
    const rand = prng.random();
    var mse_s4d: f64 = 0.0;
    var mse_pp: f64 = 0.0;
    var buf: [64]u8 = undefined;
    var sc: u16 = 0;
    for (0..64) |_| {
        var v: [head_dim]f32 = undefined;
        for (0..head_dim) |d| v[d] = rand.floatNorm(f32);
        kv.fwht256(&v);
        var v_sq: f64 = 0.0;
        for (v) |x| v_sq += @as(f64, x) * @as(f64, x);

        kv.quantizeRotated(.manifold_s4d_2b, false, &v, &buf, &sc, null, null, null);
        var h0: [head_dim]f32 = undefined;
        kv.dequantizeRotated(.manifold_s4d_2b, &buf, sc, &h0, null, null, 0);
        var e0: f64 = 0.0;
        for (0..head_dim) |d| e0 += (@as(f64, v[d]) - h0[d]) * (@as(f64, v[d]) - h0[d]);
        mse_s4d += e0 / v_sq;

        kv.quantizeRotatedS4dPp(false, &v, &buf, &sc, null, null, null);
        var h1: [head_dim]f32 = undefined;
        kv.dequantizeRotated(.manifold_s4d_2b, &buf, sc, &h1, null, null, 0);
        var e1: f64 = 0.0;
        for (0..head_dim) |d| e1 += (@as(f64, v[d]) - h1[d]) * (@as(f64, v[d]) - h1[d]);
        mse_pp += e1 / v_sq;
    }
    try std.testing.expect(mse_pp < mse_s4d);

    const anchor = kv.CausalAnchorLayout{ .format = .manifold_4b_s4d2b };
    try std.testing.expectEqual(@as(usize, 0), anchor.anchorPageIndex(0));
    try std.testing.expectEqual(@as(usize, 0), anchor.anchorPageIndex(3));
    try std.testing.expectEqual(@as(usize, 4), anchor.anchorPageIndex(4));
    try std.testing.expectEqual(@as(usize, 4), anchor.anchorPageIndex(7));
    try std.testing.expect(anchor.isAnchorPage(0) and !anchor.isAnchorPage(1) and anchor.isAnchorPage(4));
    try std.testing.expectEqual(@as(usize, 1024), try kv.CausalAnchorLayout.dcSlabBytes(head_dim));
    try std.testing.expectEqual(@as(usize, 16 * (128 + 64 + 4)), try anchor.pagePayloadBytes(head_dim));
    try std.testing.expectApproxEqAbs(@as(f64, 196.0 + 16.0), try anchor.amortizedBytesPerHeadTok(head_dim), 1e-9);

    var page0: [kv.causal_page_size][head_dim]f32 = undefined;
    var dc_bias: [head_dim]f32 = undefined;
    for (0..head_dim) |d| dc_bias[d] = if ((d & 1) == 0) 2.5 else -1.75;
    for (0..kv.causal_page_size) |t| {
        for (0..head_dim) |d| page0[t][d] = dc_bias[d] + 0.15 * rand.floatNorm(f32);
    }
    var anchor_mu: [head_dim]f32 = undefined;
    kv.computeAnchorDcMean(&page0, num_sinks, &anchor_mu);
    var qs_page: [kv.causal_page_size * 128]u8 = undefined;
    var sc_page: [kv.causal_page_size]u16 = undefined;
    kv.quantizeCausalAnchorPage(.manifold_4b_s4d2b, true, &page0, &anchor_mu, false, &qs_page, &sc_page);
    var dec_page: [kv.causal_page_size][head_dim]f32 = undefined;
    kv.dequantizeCausalAnchorPage(.manifold_4b_s4d2b, true, &qs_page, &sc_page, &anchor_mu, &dec_page);
    var rel_err_dc: f64 = 0.0;
    for (num_sinks..kv.causal_page_size) |t| {
        try std.testing.expect(kv.unpackScaleWithGate(sc_page[t]).use_dc);
        var e2: f64 = 0.0;
        var y2: f64 = 0.0;
        for (0..head_dim) |d| {
            const diff = @as(f64, page0[t][d]) - dec_page[t][d];
            e2 += diff * diff;
            y2 += @as(f64, page0[t][d]) * page0[t][d];
        }
        rel_err_dc += e2 / y2;
    }
    try std.testing.expect(rel_err_dc / @as(f64, kv.causal_page_size - num_sinks) < 0.002);

    const nope_pol = kv.detectNoPEHighGainPolicy(0.0, 1.0, 8.0, 128);
    try std.testing.expect(nope_pol.is_nope and nope_pol.skip_fast_band_phase_alu and nope_pol.enforce_erasure_zeroing);
    try std.testing.expectEqual(@as(u8, 4), nope_pol.min_key_bits);
    try std.testing.expectEqual(Format.manifold_4b_s4d2b, kv.guardFormatForPolicy(.manifold_s4d_2b, nope_pol));
    try std.testing.expectEqual(Format.manifold_4b, kv.guardFormatForPolicy(.manifold_3b, nope_pol));

    const high_gain = kv.detectNoPEHighGainPolicy(1000000.0, 3.0, 8.0, 128);
    try std.testing.expect(!high_gain.is_nope and high_gain.is_high_gain and high_gain.enforce_erasure_zeroing);
    try std.testing.expectEqual(Format.manifold_4b_s4d2b, kv.guardFormatForPolicy(.manifold_2b, high_gain));

    const normal_pol = kv.detectNoPEHighGainPolicy(1000000.0, 1.0, 8.0, 256);
    try std.testing.expect(!normal_pol.enforce_erasure_zeroing);
    try std.testing.expectEqual(Format.manifold_s4d_2b, kv.guardFormatForPolicy(.manifold_s4d_2b, normal_pol));
}
