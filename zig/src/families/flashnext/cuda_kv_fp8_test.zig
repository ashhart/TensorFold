//! Host regression and planted-fault tests for Flash Next qwen4_moe e4m3 attention KV cache foundation.
const std = @import("std");
const geom = @import("cuda_shape.zig");
const kv8 = @import("cuda_kv_fp8.zig");
const t = std.testing;

const Qwen4 = kv8.NS(geom.qwen4_moe);
const Exp125 = kv8.NS(geom.flashnext);

test "flashnext kv fp8: exhaustive 254-code OCP E4M3FN round-trip, NaN refusal and RNE tie-to-even" {
    for (0..256) |raw| {
        const code: u8 = @intCast(raw);
        if (code == kv8.e4m3_pos_nan or code == kv8.e4m3_neg_nan) {
            try t.expectError(error.E4m3NanCode, kv8.e4m3ToF32(code));
            continue;
        }
        const f = try kv8.e4m3ToF32(code);
        try t.expect(std.math.isFinite(f));
        const back = try kv8.f32ToE4m3SatRne(f);
        try t.expectEqual(code, back);
    }
    try t.expectEqual(@as(u8, 0x00), try kv8.f32ToE4m3SatRne(0.0));
    try t.expectEqual(@as(u8, 0x80), try kv8.f32ToE4m3SatRne(-0.0));
    try t.expectEqual(@as(u8, 0x7e), try kv8.f32ToE4m3SatRne(448.0));
    try t.expectEqual(@as(u8, 0x7e), try kv8.f32ToE4m3SatRne(10000.0));
    try t.expectEqual(@as(u8, 0xfe), try kv8.f32ToE4m3SatRne(-10000.0));
    try t.expectEqual(@as(u8, 0x00), try kv8.f32ToE4m3SatRne(0x1p-10));
    try t.expectEqual(@as(u8, 0x02), try kv8.f32ToE4m3SatRne(3.0 * 0x1p-10));
    try t.expectEqual(@as(u8, 0x08), try kv8.f32ToE4m3SatRne(15.0 * 0x1p-10));
    try t.expectEqual(@as(u8, 0x38), try kv8.f32ToE4m3SatRne(1.0 + 0.0625));
    try t.expectEqual(@as(u8, 0x3a), try kv8.f32ToE4m3SatRne(1.125 + 0.0625));
}

test "flashnext kv fp8: FP32 and BF16 row quant/dequant oracle, zero rows, subnormal floor and factored dot" {
    var src: [Qwen4.head_dim]f32 = undefined;
    var src_bf16: [Qwen4.head_dim]u16 = undefined;
    var codes_f32: [Qwen4.head_dim]u8 = undefined;
    var codes_bf16: [Qwen4.head_dim]u8 = undefined;
    var deq_f32: [Qwen4.head_dim]f32 = undefined;
    var deq_bf16: [Qwen4.head_dim]u16 = undefined;
    var q_vec: [Qwen4.head_dim]f32 = undefined;

    for (0..Qwen4.head_dim) |i| {
        const sign: f32 = if (i % 2 == 0) 1.0 else -1.0;
        const mag: f32 = @as(f32, @floatFromInt((i * 17 + 3) % 251)) / 64.0;
        src[i] = sign * mag;
        src_bf16[i] = try kv8.f32ToBf16(src[i]);
        q_vec[i] = ((@as(f32, @floatFromInt((i * 13 + 7) % 97))) - 48.0) / 32.0;
    }

    const r1 = try kv8.quantizeRowF32(&src, &codes_f32);
    try t.expect(std.math.isFinite(r1.scale) and r1.scale > 0.0);
    try kv8.dequantizeRowToF32(&codes_f32, r1.scale, &deq_f32);
    try kv8.dequantizeRowToBf16(&codes_f32, r1.scale, &deq_bf16);

    var max_err: f32 = 0.0;
    for (src, deq_f32, deq_bf16) |orig, rec, rec_bf| {
        const err = @abs(orig - rec);
        if (err > max_err) max_err = err;
        try t.expect(@abs(rec - try kv8.bf16ToF32(rec_bf)) <= @abs(rec) * 0.01 + 1e-6);
    }
    try t.expect(max_err <= r1.amax * 0.04 + 1e-5);

    var src_from_bf16: [Qwen4.head_dim]f32 = undefined;
    for (src_bf16, &src_from_bf16) |b, *out| out.* = try kv8.bf16ToF32(b);
    const r_bf = try kv8.quantizeRowBf16(&src_bf16, &codes_bf16);
    var codes_widen: [Qwen4.head_dim]u8 = undefined;
    const r_widen = try kv8.quantizeRowF32(&src_from_bf16, &codes_widen);
    try t.expectEqual(@as(u32, @bitCast(r_widen.scale)), @as(u32, @bitCast(r_bf.scale)));
    try t.expectEqualSlices(u8, &codes_widen, &codes_bf16);

    const dot_factored = try kv8.scoreDotFactored(&q_vec, &codes_f32, r1.scale);
    const dot_f64 = try kv8.scoreDotF64(&q_vec, &codes_f32, r1.scale);
    try t.expect(@abs(@as(f64, dot_factored) - dot_f64) <= 1e-3);

    var zeros: [Qwen4.head_dim]f32 = @splat(0.0);
    zeros[3] = -0.0;
    const rz = try kv8.quantizeRowF32(&zeros, &codes_f32);
    try t.expectEqual(@as(f32, 1.0), rz.scale);
    try t.expectEqual(@as(u8, 0x00), codes_f32[0]);
    try t.expectEqual(@as(u8, 0x80), codes_f32[3]);

    var tiny: [Qwen4.head_dim]f32 = @splat(0.0);
    tiny[0] = 0x1p-140;
    const rt = try kv8.quantizeRowF32(&tiny, &codes_f32);
    try t.expectEqual(kv8.min_normal_f32, rt.scale);
    try kv8.dequantizeRowToF32(&codes_f32, rt.scale, &deq_f32);
    try t.expect(std.math.isFinite(deq_f32[0]));
}

test "flashnext kv fp8: qwen4_moe page layout non-overlap, 4-byte scale alignment and -35%+ stream budget" {
    const tokens: usize = 64;
    try t.expectEqual(@as(usize, 1360 * tokens), try Qwen4.layerBytes(tokens));
    try t.expectEqual(@as(usize, 2368 * tokens), try Qwen4.bf16LayerBytes(tokens));
    const layers = Qwen4.attn_n + 1;
    const parts = [_]Qwen4.Part{ .key_codes, .value_codes, .key_scales, .value_scales, .index, .pooled };
    var prev_end: usize = 0;
    for (0..layers) |layer| {
        for (parts) |part| {
            const start = try Qwen4.offset(tokens, layers, layer, part);
            const len = try Qwen4.spanBytes(tokens, part);
            try t.expectEqual(prev_end, start);
            if (part == .key_scales or part == .value_scales) try t.expectEqual(@as(usize, 0), start % @sizeOf(f32));
            prev_end = start + len;
        }
    }
    try t.expectEqual(try Qwen4.pageBytesOf(tokens, layers), prev_end);

    const b16 = try Qwen4.streamBudget(16384, 256, false);
    try t.expectEqual(@as(u32, 4257), b16.attn_reduction_bps);
    try t.expect(b16.stream_reduction_bps >= 3500);
    try t.expect(b16.fp8_stream_bytes < b16.bf16_stream_bytes);

    const b32 = try Qwen4.streamBudget(32768, 256, true);
    try t.expectEqual(@as(u32, 4257), b32.attn_reduction_bps);
    try t.expect(b32.stream_reduction_bps >= 3900);

    const budget_gib: usize = 16 * (1 << 30);
    const streams_bf16 = Qwen4.maxStreams(budget_gib, b32.bf16_stream_bytes);
    const streams_fp8 = Qwen4.maxStreams(budget_gib, b32.fp8_stream_bytes);
    try t.expect(streams_fp8 > streams_bf16);
}

test "flashnext kv fp8: paged placement with reversed page table is bit-identical to direct row quant" {
    const tokens: usize = 16;
    const cap: usize = 48;
    const layout = try Qwen4.checkedLayout(cap, tokens, false);
    const arena = try t.allocator.alloc(u8, layout.arena_bytes);
    defer t.allocator.free(arena);
    @memset(arena, 0xaa);
    const page_ids = [_]u32{ 2, 0, 1 };

    var src_k: [Qwen4.head_dim]f32 = undefined;
    var src_v: [Qwen4.head_dim]f32 = undefined;
    var ref_codes: [Qwen4.head_dim]u8 = undefined;
    var ref_deq: [Qwen4.head_dim]f32 = undefined;
    var got_deq: [Qwen4.head_dim]f32 = undefined;

    for ([_]usize{ 0, 5, 9 }) |layer| {
        for ([_]usize{ 0, 15, 16, 31, 32, 47 }) |row| {
            for (0..Qwen4.kv_heads) |head| {
                for (0..Qwen4.head_dim) |d| {
                    const base: f32 = @floatFromInt((layer * 37 + row * 19 + head * 11 + d) % 199);
                    src_k[d] = (base - 99.0) / 31.0;
                    src_v[d] = (99.0 - base) / 29.0;
                }
                const qk = try Qwen4.writePagedHeadRow(arena, &page_ids, tokens, layout.layers, layer, false, row, head, &src_k);
                const qv = try Qwen4.writePagedHeadRow(arena, &page_ids, tokens, layout.layers, layer, true, row, head, &src_v);
                const rk = try kv8.quantizeRowF32(&src_k, &ref_codes);
                try kv8.dequantizeRowToF32(&ref_codes, rk.scale, &ref_deq);
                const got_k_scale = try Qwen4.readPagedHeadRow(arena, &page_ids, tokens, layout.layers, layer, false, row, head, &got_deq);
                try t.expectEqual(@as(u32, @bitCast(rk.scale)), @as(u32, @bitCast(qk.scale)));
                try t.expectEqual(@as(u32, @bitCast(rk.scale)), @as(u32, @bitCast(got_k_scale)));
                try t.expectEqualSlices(f32, &ref_deq, &got_deq);

                const rv = try kv8.quantizeRowF32(&src_v, &ref_codes);
                try kv8.dequantizeRowToF32(&ref_codes, rv.scale, &ref_deq);
                const got_v_scale = try Qwen4.readPagedHeadRow(arena, &page_ids, tokens, layout.layers, layer, true, row, head, &got_deq);
                try t.expectEqual(@as(u32, @bitCast(rv.scale)), @as(u32, @bitCast(qv.scale)));
                try t.expectEqual(@as(u32, @bitCast(rv.scale)), @as(u32, @bitCast(got_v_scale)));
                try t.expectEqualSlices(f32, &ref_deq, &got_deq);
            }
        }
    }
}

test "flashnext kv fp8: planted faults fail closed across inputs, scales, codes, layout and shape" {
    var row: [8]f32 = .{ 1.0, -2.0, 0.5, -0.25, 3.0, -4.0, 0.125, 0.0 };
    var codes: [8]u8 = undefined;
    var out: [8]f32 = undefined;
    var out_bf: [8]u16 = undefined;

    row[3] = std.math.nan(f32);
    try t.expectError(error.NonFiniteKvInput, kv8.quantizeRowF32(&row, &codes));
    row[3] = std.math.inf(f32);
    try t.expectError(error.NonFiniteKvInput, kv8.quantizeRowF32(&row, &codes));
    row[3] = -0.25;

    var bf_bad: [4]u16 = .{ 0x3f80, 0x7fc0, 0x0000, 0xbf80 };
    var c4: [4]u8 = undefined;
    try t.expectError(error.NonFiniteKvInput, kv8.quantizeRowBf16(&bf_bad, &c4));
    bf_bad[1] = 0x7f80;
    try t.expectError(error.NonFiniteKvInput, kv8.quantizeRowBf16(&bf_bad, &c4));

    const ok = try kv8.quantizeRowF32(&row, &codes);
    try t.expectError(error.NonFiniteKvScale, kv8.dequantizeRowToF32(&codes, 0.0, &out));
    try t.expectError(error.NonFiniteKvScale, kv8.dequantizeRowToF32(&codes, -1.0, &out));
    try t.expectError(error.NonFiniteKvScale, kv8.dequantizeRowToF32(&codes, std.math.nan(f32), &out));
    try t.expectError(error.NonFiniteKvScale, kv8.dequantizeRowToBf16(&codes, std.math.inf(f32), &out_bf));

    codes[2] = kv8.e4m3_pos_nan;
    try t.expectError(error.E4m3NanCode, kv8.dequantizeRowToF32(&codes, ok.scale, &out));
    codes[2] = kv8.e4m3_neg_nan;
    try t.expectError(error.E4m3NanCode, kv8.scoreDotFactored(&row, &codes, ok.scale));
    _ = try kv8.quantizeRowF32(&row, &codes);

    var baseline: [8]f32 = undefined;
    try kv8.dequantizeRowToF32(&codes, ok.scale, &baseline);
    codes[0] ^= 0x01;
    try kv8.dequantizeRowToF32(&codes, ok.scale, &out);
    try t.expect(baseline[0] != out[0]);
    codes[0] ^= 0x01;

    try kv8.dequantizeRowToF32(&codes, ok.scale * 1.25, &out);
    try t.expect(baseline[4] != out[4]);

    try t.expectError(error.LengthMismatch, kv8.quantizeRowF32(row[0..4], &codes));
    try t.expectError(error.LengthMismatch, kv8.dequantizeRowToF32(&codes, ok.scale, out[0..4]));

    try t.expectError(error.BadCapacity, Qwen4.checkedLayout(0, 64, false));
    try t.expectError(error.BadCapacity, Qwen4.checkedLayout(Qwen4.window + 1, 64, false));
    try t.expectError(error.BadPageTokens, Qwen4.checkedLayout(256, 0, false));
    try t.expectError(error.BadPageTokens, Qwen4.checkedLayout(256, 62, false));
    try t.expectError(error.BadLayer, Qwen4.offset(64, Qwen4.attn_n, Qwen4.attn_n, .key_codes));
    try t.expectError(error.BadRow, Qwen4.rowOffset(&.{0}, 16, Qwen4.attn_n, 0, .key_codes, 16));
    try t.expectError(error.UnsupportedShape, Exp125.checkedLayout(1024, 64, false));
    try t.expect(!Exp125.eligible);
    try t.expect(Qwen4.eligible);

    try t.expectEqual(kv8.Format.bf16, try kv8.resolveFormat(false, null));
    try t.expectEqual(kv8.Format.bf16, try kv8.resolveFormat(false, "0"));
    try t.expectEqual(kv8.Format.fp8, try kv8.resolveFormat(false, "1"));
    try t.expectEqual(kv8.Format.fp8, try kv8.resolveFormat(true, null));
    try t.expectError(error.InvalidEnvironment, kv8.resolveFormat(false, "fp8"));
    try t.expectError(error.InvalidEnvironment, kv8.resolveFormat(false, " "));
}
