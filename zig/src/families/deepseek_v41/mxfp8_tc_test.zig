//! Host contract, bit-exact BF16-dequant equivalence, and planted-fault tests for Blackwell MXFP8 TC weights.
const std = @import("std");
const mxfp8 = @import("mxfp8_tc.zig");
const cuda_format = @import("cuda_format.zig");
const dsv41_gate = @import("sys").dsv41_mxfp8_tc;
const t = std.testing;
const a = t.allocator;

fn validE4m3Code(seed: usize) u8 {
    // Deterministic mix of positive/negative subnormals and normal E4M3FN magnitudes (never 0x7f NaN).
    const mag: u8 = @intCast((seed * 37 + 11) % 120);
    const sign: u8 = if ((seed & 3) == 1) 0x80 else 0;
    return sign | mag;
}

fn validUe8m0Scale(seed: usize) u8 {
    // Scales in [115, 134] (2^-12 .. 2^+7): representative serving exponents well inside normal BF16/FP32 range.
    return @intCast(115 + (seed * 13 + 5) % 20);
}

fn fillWeights(codes: []u8, scales: []u8, salt: usize) void {
    for (codes, 0..) |*c, i| c.* = validE4m3Code(i + salt * 97);
    for (scales, 0..) |*s, i| s.* = validUe8m0Scale(i + salt * 31);
}

fn fillActivations(m: usize, k: usize, k_blocks: usize, codes: []u8, scales: []u8, bf16_rt: []u16, salt: usize) !void {
    for (0..m) |row| {
        for (0..k_blocks) |kg| {
            var block_f: [mxfp8.block_k]f32 = undefined;
            for (0..mxfp8.block_k) |j| {
                const raw: i32 = @as(i32, @intCast(((row * 17 + kg * 29 + j * 11 + salt * 7) % 41))) - 20;
                block_f[j] = @as(f32, @floatFromInt(raw)) * 0.125;
            }
            const off = row * k + kg * mxfp8.block_k;
            try mxfp8.quantizeActBlock32(
                &block_f,
                codes[off..][0..mxfp8.block_k],
                &scales[row * k_blocks + kg],
                bf16_rt[off..][0..mxfp8.block_k],
            );
        }
    }
}

test "MXFP8 TC layout: dense, shared, and routed expert footprints keep 1B + UE8M0 without BF16 expansion" {
    const dense = try mxfp8.Layout.validate(.dense_proj, 1, 7168, 7168);
    try t.expectEqual(@as(usize, 7168 * 7168), dense.data_bytes);
    try t.expectEqual(@as(usize, 7168 * (7168 / 32)), dense.scale_bytes);
    try t.expectEqual(@as(usize, 7168 * 7168 * 2), dense.bf16_expanded_bytes);
    try t.expect(dense.total_bytes < dense.bf16_expanded_bytes);
    try t.expectEqual(@as(usize, dense.data_bytes + dense.scale_bytes), dense.total_bytes);

    const routed = try mxfp8.Layout.validate(.routed_expert_gate_up, 256, 2048, 7168);
    try t.expectEqual(@as(usize, 256 * 2048 * 7168), routed.data_bytes);
    try t.expectEqual(@as(usize, 256 * 2048 * (7168 / 32)), routed.scale_bytes);
    // Native MXFP8+UE8M0 takes 33/64 (51.56%) of BF16-expanded bytes, saving 48.44% weight VRAM.
    try t.expectEqual(routed.bf16_expanded_bytes * 33 / 64, routed.data_bytes + routed.scale_bytes);

    const shared = try mxfp8.Layout.validate(.shared_expert, 1, 2048, 7168);
    try t.expect(shared.total_bytes < shared.bf16_expanded_bytes);
}

test "MXFP8 TC tile planner: Blackwell sm_100/sm_120/sm_121 geometry, row-invariant split-K, and SM refusal" {
    const layout = try mxfp8.Layout.validate(.dense_proj, 1, 2048, 4096);
    for ([_]u32{ 100, 120, 121 }) |sm| {
        const arch = try mxfp8.TargetArch.fromSm(sm);
        const optin = arch.defaultSmemOptIn();
        const p_solo = try mxfp8.planTile(arch, layout, 1, optin);
        const p_dec = try mxfp8.planTile(arch, layout, 16, optin);
        const p_mid = try mxfp8.planTile(arch, layout, 32, optin);
        const p_prf = try mxfp8.planTile(arch, layout, 129, optin);

        try t.expectEqual(mxfp8.TileClass.decode, p_solo.class);
        try t.expectEqual(mxfp8.TileClass.decode, p_dec.class);
        try t.expectEqual(mxfp8.TileClass.mid, p_mid.class);
        try t.expectEqual(mxfp8.TileClass.prompt, p_prf.class);

        // split_k is strictly invariant across batch row counts so batched rows match solo bit-for-bit.
        try t.expectEqual(p_solo.split_k, p_dec.split_k);
        try t.expectEqual(p_solo.split_k, p_mid.split_k);
        try t.expectEqual(p_solo.split_k, p_prf.split_k);
        try t.expectEqual(@as(u32, 8), p_solo.split_k);

        try t.expect(p_solo.smem_bytes <= optin);
        try t.expect(p_mid.smem_bytes <= optin);
        try t.expect(p_prf.smem_bytes <= optin);
    }

    const exp_layout = try mxfp8.Layout.validate(.routed_expert_gate_up, 8, 512, 2048);
    const p_exp = try mxfp8.planTile(.sm120, exp_layout, 8, mxfp8.TargetArch.sm120.defaultSmemOptIn());
    try t.expectEqualStrings("tf_dsv41_mxfp8_tc_expert_proj", p_exp.symbol);

    // Planted fault 1: non-Blackwell SMs refuse with UnsupportedArchitecture.
    for ([_]u32{ 70, 80, 86, 89, 90, 110, 130 }) |bad_sm| {
        try t.expectError(error.UnsupportedArchitecture, mxfp8.TargetArch.fromSm(bad_sm));
    }
}

test "MXFP8 TC bit-exact parity: native 1B+UE8M0 matmul equals BF16-dequantized reference and solo rows" {
    const shapes = [_][2]usize{ .{ 32, 64 }, .{ 64, 128 }, .{ 64, 1024 } };
    const row_counts = [_]usize{ 1, 4, 16, 17, 32, 65 };
    const splits = [_]u32{ 1, 2, 4, 8 };

    for (shapes, 0..) |shape, si| {
        const n = shape[0];
        const k = shape[1];
        const layout = try mxfp8.Layout.validate(.dense_proj, 1, n, k);
        const w_codes = try a.alloc(u8, layout.data_bytes);
        defer a.free(w_codes);
        const w_scales = try a.alloc(u8, layout.scale_bytes);
        defer a.free(w_scales);
        const w_bf16 = try a.alloc(u16, layout.data_bytes);
        defer a.free(w_bf16);
        fillWeights(w_codes, w_scales, si + 1);
        try mxfp8.dequantWeightToBf16(layout, w_codes, w_scales, w_bf16);

        for (row_counts) |m| {
            const a_codes = try a.alloc(u8, m * k);
            defer a.free(a_codes);
            const a_scales = try a.alloc(u8, m * layout.k_blocks);
            defer a.free(a_scales);
            const a_bf16 = try a.alloc(u16, m * k);
            defer a.free(a_bf16);
            try fillActivations(m, k, layout.k_blocks, a_codes, a_scales, a_bf16, si + m);

            const nat_f32 = try a.alloc(f32, m * n);
            defer a.free(nat_f32);
            const nat_bf16 = try a.alloc(u16, m * n);
            defer a.free(nat_bf16);
            const ref_f32 = try a.alloc(f32, m * n);
            defer a.free(ref_f32);
            const ref_bf16 = try a.alloc(u16, m * n);
            defer a.free(ref_bf16);

            for (splits) |sk| {
                if (layout.k_blocks % sk != 0) continue;
                var plan = try mxfp8.planTile(.sm120, layout, m, mxfp8.TargetArch.sm120.defaultSmemOptIn());
                plan.split_k = sk;

                try mxfp8.simulateNativeTcMatmul(plan, a_codes, a_scales, w_codes, w_scales, nat_f32, nat_bf16);
                try mxfp8.referenceBf16DequantMatmul(plan, a_bf16, w_bf16, ref_f32, ref_bf16);

                for (0..m * n) |idx| {
                    try t.expectEqual(@as(u32, @bitCast(ref_f32[idx])), @as(u32, @bitCast(nat_f32[idx])));
                    try t.expectEqual(ref_bf16[idx], nat_bf16[idx]);
                }

                // Verify solo row parity (m=1 matches row r of batched m-row launch bit-for-bit).
                if (m > 1 and si == 0) {
                    var solo_plan = plan;
                    solo_plan.m = 1;
                    const solo_f32 = try a.alloc(f32, n);
                    defer a.free(solo_f32);
                    const solo_bf16 = try a.alloc(u16, n);
                    defer a.free(solo_bf16);
                    for ([_]usize{ 0, m / 2, m - 1 }) |r| {
                        try mxfp8.simulateNativeTcMatmul(
                            solo_plan,
                            a_codes[r * k ..][0..k],
                            a_scales[r * layout.k_blocks ..][0..layout.k_blocks],
                            w_codes,
                            w_scales,
                            solo_f32,
                            solo_bf16,
                        );
                        for (0..n) |col| {
                            try t.expectEqual(@as(u32, @bitCast(nat_f32[r * n + col])), @as(u32, @bitCast(solo_f32[col])));
                            try t.expectEqual(nat_bf16[r * n + col], solo_bf16[col]);
                        }
                    }
                }
            }
        }
    }
}

test "MXFP8 TC routed MoE: multi-expert native 1B+UE8M0 matches BF16-dequantized reference bit-for-bit" {
    const experts: usize = 6;
    const m: usize = 9;
    const n: usize = 32;
    const k: usize = 128;
    const topk: usize = 3;

    const layout = try mxfp8.Layout.validate(.routed_expert_gate_up, experts, n, k);
    const plan = try mxfp8.planTile(.sm100, layout, m, mxfp8.TargetArch.sm100.defaultSmemOptIn());

    const w_codes = try a.alloc(u8, layout.data_bytes);
    defer a.free(w_codes);
    const w_scales = try a.alloc(u8, layout.scale_bytes);
    defer a.free(w_scales);
    const w_bf16 = try a.alloc(u16, layout.data_bytes);
    defer a.free(w_bf16);
    fillWeights(w_codes, w_scales, 19);
    try mxfp8.dequantWeightToBf16(layout, w_codes, w_scales, w_bf16);

    const a_codes = try a.alloc(u8, m * k);
    defer a.free(a_codes);
    const a_scales = try a.alloc(u8, m * layout.k_blocks);
    defer a.free(a_scales);
    const a_bf16 = try a.alloc(u16, m * k);
    defer a.free(a_bf16);
    try fillActivations(m, k, layout.k_blocks, a_codes, a_scales, a_bf16, 23);

    var route_ids: [m * topk]u32 = undefined;
    var route_wts: [m * topk]f32 = undefined;
    for (0..m) |row| {
        for (0..topk) |slot| {
            route_ids[row * topk + slot] = @intCast((row * 2 + slot) % experts);
            route_wts[row * topk + slot] = 0.25 + @as(f32, @floatFromInt(slot)) * 0.125;
        }
    }

    const nat_f32 = try a.alloc(f32, m * n);
    defer a.free(nat_f32);
    const nat_bf16 = try a.alloc(u16, m * n);
    defer a.free(nat_bf16);
    const ref_f32 = try a.alloc(f32, m * n);
    defer a.free(ref_f32);
    const ref_bf16 = try a.alloc(u16, m * n);
    defer a.free(ref_bf16);

    try mxfp8.simulateNativeExpertMoE(a, layout, plan, topk, &route_ids, &route_wts, a_codes, a_scales, w_codes, w_scales, nat_f32, nat_bf16);
    try mxfp8.referenceBf16DequantExpertMoE(a, layout, plan, topk, &route_ids, &route_wts, a_bf16, w_bf16, ref_f32, ref_bf16);

    for (0..m * n) |i| {
        try t.expectEqual(@as(u32, @bitCast(ref_f32[i])), @as(u32, @bitCast(nat_f32[i])));
        try t.expectEqual(ref_bf16[i], nat_bf16[i]);
    }

    // Planted fault: swapping route weights on row 4 breaks parity vs reference.
    const saved_id = route_ids[4 * topk];
    route_ids[4 * topk] = (saved_id + 1) % @as(u32, experts);
    try mxfp8.simulateNativeExpertMoE(a, layout, plan, topk, &route_ids, &route_wts, a_codes, a_scales, w_codes, w_scales, nat_f32, nat_bf16);
    var diffs: usize = 0;
    for (0..n) |col| if (nat_bf16[4 * n + col] != ref_bf16[4 * n + col]) {
        diffs += 1;
    };
    try t.expect(diffs > 0);
}

test "MXFP8 TC planted faults: misaligned shapes, overflow, NaN codes/scales, smem ceiling, and 1-bit drift" {
    // Misaligned K and N, zero shapes, invalid role expert count, and integer overflow.
    try t.expectError(error.MisalignedShape, mxfp8.Layout.validate(.dense_proj, 1, 32, 48));
    try t.expectError(error.MisalignedShape, mxfp8.Layout.validate(.dense_proj, 1, 24, 64));
    try t.expectError(error.InvalidShape, mxfp8.Layout.validate(.dense_proj, 0, 32, 64));
    try t.expectError(error.InvalidShape, mxfp8.Layout.validate(.dense_proj, 1, 0, 64));
    try t.expectError(error.InvalidRole, mxfp8.Layout.validate(.dense_proj, 2, 32, 64));
    try t.expectError(error.InvalidRole, mxfp8.Layout.validate(.shared_expert, 4, 32, 64));
    try t.expectError(error.Overflow, mxfp8.Layout.validate(.routed_expert_gate_up, std.math.maxInt(usize) / 2, 64, 64));

    const layout = try mxfp8.Layout.validate(.dense_proj, 1, 32, 64);
    try t.expectError(error.InvalidShape, mxfp8.planTile(.sm120, layout, 0, 101_376));
    try t.expectError(error.SharedMemoryExceeded, mxfp8.planTile(.sm120, layout, 128, 16_384));

    const w_codes = try a.alloc(u8, layout.data_bytes);
    defer a.free(w_codes);
    const w_scales = try a.alloc(u8, layout.scale_bytes);
    defer a.free(w_scales);
    fillWeights(w_codes, w_scales, 7);

    // Payload length mismatch refused.
    try t.expectError(error.PayloadLengthMismatch, layout.validatePayload(w_codes[0 .. w_codes.len - 1], w_scales));
    try t.expectError(error.PayloadLengthMismatch, layout.validatePayload(w_codes, w_scales[0 .. w_scales.len - 1]));

    // E4M3FN NaN weight codes (0x7f and 0xff) refused fail-closed.
    const saved_c = w_codes[13];
    w_codes[13] = 0x7f;
    try t.expectError(error.NonFiniteWeightCode, layout.validatePayload(w_codes, w_scales));
    w_codes[13] = 0xff;
    try t.expectError(error.NonFiniteWeightCode, layout.validatePayload(w_codes, w_scales));
    w_codes[13] = saved_c;

    // UE8M0 NaN scale sentinel (0xff) refused fail-closed, while scale 0 decodes to exact 2^-127.
    const saved_s = w_scales[5];
    w_scales[5] = 0xff;
    try t.expectError(error.NonFiniteScale, layout.validatePayload(w_codes, w_scales));
    w_scales[5] = saved_s;
    try t.expectEqual(@as(u32, 0x0040_0000), @as(u32, @bitCast(try mxfp8.decodeUe8m0(0))));

    // Non-finite activation input in quantizeActBlock32 refused fail-closed.
    var bad_act: [mxfp8.block_k]f32 = @splat(0.5);
    var act_c: [mxfp8.block_k]u8 = undefined;
    var act_s: u8 = 0;
    var act_rt: [mxfp8.block_k]u16 = undefined;
    bad_act[7] = std.math.nan(f32);
    try t.expectError(error.NonFiniteActivation, mxfp8.quantizeActBlock32(&bad_act, &act_c, &act_s, &act_rt));
    bad_act[7] = std.math.inf(f32);
    try t.expectError(error.NonFiniteActivation, mxfp8.quantizeActBlock32(&bad_act, &act_c, &act_s, &act_rt));

    // Planted 1-bit weight code flip and +1 UE8M0 scale perturbation both break bit-exact parity.
    const w_bf16 = try a.alloc(u16, layout.data_bytes);
    defer a.free(w_bf16);
    try mxfp8.dequantWeightToBf16(layout, w_codes, w_scales, w_bf16);
    var a_codes: [64]u8 = undefined;
    var a_scales: [2]u8 = undefined;
    var a_bf16: [64]u16 = undefined;
    try fillActivations(1, 64, 2, &a_codes, &a_scales, &a_bf16, 42);
    const plan = try mxfp8.planTile(.sm120, layout, 1, 101_376);
    var ref_f32: [32]f32 = undefined;
    var ref_bf16: [32]u16 = undefined;
    var got_f32: [32]f32 = undefined;
    var got_bf16: [32]u16 = undefined;
    try mxfp8.referenceBf16DequantMatmul(plan, &a_bf16, w_bf16, &ref_f32, &ref_bf16);

    w_codes[0] ^= 0x01;
    try mxfp8.simulateNativeTcMatmul(plan, &a_codes, &a_scales, w_codes, w_scales, &got_f32, &got_bf16);
    try t.expect(@as(u32, @bitCast(got_f32[0])) != @as(u32, @bitCast(ref_f32[0])));
    w_codes[0] ^= 0x01;

    w_scales[0] += 1;
    try mxfp8.simulateNativeTcMatmul(plan, &a_codes, &a_scales, w_codes, w_scales, &got_f32, &got_bf16);
    try t.expect(@as(u32, @bitCast(got_f32[0])) != @as(u32, @bitCast(ref_f32[0])));
}

test "MXFP8 TC format gate and Blackwell CUDA kernel source ABI contract" {
    try cuda_format.checkMxfp8Tc(80, null);
    try cuda_format.checkMxfp8Tc(80, "0");
    for ([_][]const u8{ "", " ", "true", "2", "01" }) |bad| {
        try t.expectError(error.InvalidEnvironment, cuda_format.checkMxfp8Tc(120, bad));
    }
    for ([_]u32{ 70, 80, 89, 90, 110 }) |old_sm| {
        try t.expectError(error.UnsupportedArchitecture, cuda_format.checkMxfp8Tc(old_sm, "1"));
    }
    for ([_]u32{ 100, 120, 121 }) |bw_sm| {
        try t.expectError(error.UnsupportedCheckpoint, cuda_format.checkMxfp8Tc(bw_sm, "1"));
    }
    try t.expect(dsv41_gate.isBlackwellSm(100) and dsv41_gate.isBlackwellSm(120) and dsv41_gate.isBlackwellSm(121));

    const cu_src = @embedFile("mxfp8_tc_proj_src");
    try t.expect(std.mem.indexOf(u8, cu_src, "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0") != null);
    try t.expect(std.mem.indexOf(u8, cu_src, "__CUDA_ARCH_FEAT_SM100_ALL") != null);
    try t.expect(std.mem.indexOf(u8, cu_src, "__CUDA_ARCH_FEAT_SM120_ALL") != null);
    try t.expect(std.mem.indexOf(u8, cu_src, "__CUDA_ARCH_FEAT_SM121_ALL") != null);
    try t.expect(std.mem.indexOf(u8, cu_src, "__trap();") != null);
    for ([_][]const u8{
        "tf_dsv41_mxfp8_tc_decode",
        "tf_dsv41_mxfp8_tc_mid",
        "tf_dsv41_mxfp8_tc_prompt",
        "tf_dsv41_mxfp8_tc_expert_proj",
        "tf_dsv41_mxfp8_tc_combine",
    }) |sym| {
        try t.expect(std.mem.indexOf(u8, cu_src, sym) != null);
    }
}

test "MXFP8 TC activation subnormal ties round to nearest-even matching CUDA __float2int_rn" {
    var x: [32]f32 = @splat(0.0);
    x[0] = 256.0;
    x[1] = 0x1p-10;
    x[2] = -0x1p-10;
    x[3] = 3.0 * 0x1p-10;
    x[4] = -3.0 * 0x1p-10;
    x[5] = 5.0 * 0x1p-10;
    x[6] = -5.0 * 0x1p-10;
    x[7] = 7.0 * 0x1p-10;
    x[8] = -7.0 * 0x1p-10;
    x[9] = 15.0 * 0x1p-10;
    x[10] = -15.0 * 0x1p-10;
    x[11] = -0.0;

    var codes: [32]u8 = undefined;
    var scale: u8 = 0;
    var rt_bf16: [32]u16 = undefined;
    try mxfp8.quantizeActBlock32(&x, &codes, &scale, &rt_bf16);

    try t.expectEqual(@as(u8, 127), scale);
    try t.expectEqual(@as(u8, 0x00), codes[1]);
    try t.expectEqual(@as(u8, 0x80), codes[2]);
    try t.expectEqual(@as(u8, 0x02), codes[3]);
    try t.expectEqual(@as(u8, 0x82), codes[4]);
    try t.expectEqual(@as(u8, 0x02), codes[5]);
    try t.expectEqual(@as(u8, 0x82), codes[6]);
    try t.expectEqual(@as(u8, 0x04), codes[7]);
    try t.expectEqual(@as(u8, 0x84), codes[8]);
    try t.expectEqual(@as(u8, 0x08), codes[9]);
    try t.expectEqual(@as(u8, 0x88), codes[10]);
    try t.expectEqual(@as(u8, 0x80), codes[11]);
    try t.expectEqual(@as(u16, 0x0000), rt_bf16[1]);
    try t.expectEqual(@as(u16, 0x8000), rt_bf16[2]);
}

test "MXFP8 TC enforces BF16-exact scale domain, rejects extreme-scale/underflow and holds bit-exactness at bounds" {
    const layout = try mxfp8.Layout.validate(.dense_proj, 1, 32, 32);
    const plan = try mxfp8.planTile(.sm120, layout, 1, 101_376);

    const a_codes = try a.alloc(u8, 32);
    defer a.free(a_codes);
    const a_scales = try a.alloc(u8, 1);
    defer a.free(a_scales);
    const w_codes = try a.alloc(u8, layout.data_bytes);
    defer a.free(w_codes);
    const w_scales = try a.alloc(u8, layout.scale_bytes);
    defer a.free(w_scales);
    const w_bf16 = try a.alloc(u16, layout.data_bytes);
    defer a.free(w_bf16);
    var a_bf16: [32]u16 = undefined;
    var ref_f32: [32]f32 = undefined;
    var ref_bf16: [32]u16 = undefined;
    var got_f32: [32]f32 = undefined;
    var got_bf16: [32]u16 = undefined;

    // Extreme scale 254 with all-zero codes (0 * Inf NaN counterexample) must be refused.
    @memset(a_codes, 0);
    @memset(w_codes, 0);
    @memset(a_scales, 254);
    @memset(w_scales, 254);
    try t.expectError(error.ScaleOutOfBf16ExactDomain, layout.validatePayload(w_codes, w_scales));
    try t.expectError(error.ScaleOutOfBf16ExactDomain, mxfp8.simulateNativeTcMatmul(plan, a_codes, a_scales, w_codes, w_scales, &got_f32, &got_bf16));

    // Underflow scale 0 (code=1 -> 2^-136 BF16 flush-to-zero counterexample) must be refused.
    @memset(a_codes, 1);
    @memset(w_codes, 1);
    @memset(a_scales, 0);
    @memset(w_scales, 200);
    try t.expectError(error.ScaleOutOfBf16ExactDomain, mxfp8.simulateNativeTcMatmul(plan, a_codes, a_scales, w_codes, w_scales, &got_f32, &got_bf16));
    try t.expectError(error.ScaleOutOfBf16ExactDomain, mxfp8.validateBf16ExactScale(mxfp8.bf16_exact_min_scale - 1));
    try t.expectError(error.ScaleOutOfBf16ExactDomain, mxfp8.validateBf16ExactScale(mxfp8.bf16_exact_max_scale + 1));

    // Boundary scales [73, 179] including all-zero blocks, min subnormals and max 448 codes hold bit-exact parity.
    for ([_]struct { code: u8, scale: u8 }{
        .{ .code = 0x00, .scale = mxfp8.bf16_exact_max_scale },
        .{ .code = 0x01, .scale = mxfp8.bf16_exact_min_scale },
        .{ .code = 0x7e, .scale = mxfp8.bf16_exact_max_scale },
        .{ .code = 0xfe, .scale = mxfp8.bf16_exact_max_scale },
    }) |c| {
        @memset(a_codes, c.code);
        @memset(w_codes, c.code);
        @memset(a_scales, c.scale);
        @memset(w_scales, c.scale);
        const sa = try mxfp8.decodeUe8m0(c.scale);
        for (a_codes, &a_bf16) |ac, *out| out.* = mxfp8.floatToBf16Rn((try mxfp8.decodeE4m3(ac)) * sa);
        try mxfp8.dequantWeightToBf16(layout, w_codes, w_scales, w_bf16);
        try mxfp8.simulateNativeTcMatmul(plan, a_codes, a_scales, w_codes, w_scales, &got_f32, &got_bf16);
        try mxfp8.referenceBf16DequantMatmul(plan, &a_bf16, w_bf16, &ref_f32, &ref_bf16);
        try t.expectEqualSlices(u16, &ref_bf16, &got_bf16);
        for (ref_f32, got_f32) |r, g| try t.expectEqual(@as(u32, @bitCast(r)), @as(u32, @bitCast(g)));
    }

    // Multi-block F32 accumulation overflow boundary fails closed on both native and reference paths.
    const big_layout = try mxfp8.Layout.validate(.dense_proj, 1, 32, 256);
    const big_plan = try mxfp8.planTile(.sm120, big_layout, 1, 101_376);
    const big_a_c = try a.alloc(u8, 256);
    defer a.free(big_a_c);
    const big_a_s = try a.alloc(u8, 8);
    defer a.free(big_a_s);
    const big_w_c = try a.alloc(u8, big_layout.data_bytes);
    defer a.free(big_w_c);
    const big_w_s = try a.alloc(u8, big_layout.scale_bytes);
    defer a.free(big_w_s);
    const big_a_bf = try a.alloc(u16, 256);
    defer a.free(big_a_bf);
    const big_w_bf = try a.alloc(u16, big_layout.data_bytes);
    defer a.free(big_w_bf);
    @memset(big_a_c, 0x7e);
    @memset(big_w_c, 0x7e);
    @memset(big_a_s, mxfp8.bf16_exact_max_scale);
    @memset(big_w_s, mxfp8.bf16_exact_max_scale);
    const smax = try mxfp8.decodeUe8m0(mxfp8.bf16_exact_max_scale);
    for (big_a_c, big_a_bf) |ac, *out| out.* = mxfp8.floatToBf16Rn((try mxfp8.decodeE4m3(ac)) * smax);
    try mxfp8.dequantWeightToBf16(big_layout, big_w_c, big_w_s, big_w_bf);
    try t.expectError(error.NonFiniteAccumulation, mxfp8.simulateNativeTcMatmul(big_plan, big_a_c, big_a_s, big_w_c, big_w_s, &got_f32, &got_bf16));
    try t.expectError(error.NonFiniteAccumulation, mxfp8.referenceBf16DequantMatmul(big_plan, big_a_bf, big_w_bf, &ref_f32, &ref_bf16));
}

/// A device whose SM query counts its calls and can fail, as the driver's two attribute queries may.
const Probe = struct {
    sm: u32,
    fail: bool = false,
    calls: usize = 0,

    pub fn capability(p: *Probe) !u32 {
        p.calls += 1;
        if (p.fail) return error.DriverQueryFailed;
        return p.sm;
    }
};

test "MXFP8 TC caller gate: unset, 0 and malformed values ask the device nothing; off keeps the prior admission order" {
    const Config = @import("config.zig").Config;
    const exl3: Config = .{};
    const release: Config = .{ .format = .release_fp8 };
    for ([_]?[]const u8{ null, "0" }) |raw| {
        var p: Probe = .{ .sm = 121, .fail = true };
        try cuda_format.gate(&p, raw, &exl3, 1);
        try t.expectError(error.UnsupportedCheckpoint, cuda_format.gate(&p, raw, &release, 1));
        try t.expectEqual(@as(usize, 0), p.calls);
    }
    for ([_][]const u8{ "", " ", "true", "2", "01" }) |bad| {
        var p: Probe = .{ .sm = 121, .fail = true };
        try t.expectError(error.InvalidEnvironment, cuda_format.gate(&p, bad, &exl3, 1));
        try t.expectEqual(@as(usize, 0), p.calls);
    }
    // on asks once: a failed query propagates, older SMs refuse by architecture before the release's own refusal
    var failing: Probe = .{ .sm = 121, .fail = true };
    try t.expectError(error.DriverQueryFailed, cuda_format.gate(&failing, "1", &exl3, 1));
    var old: Probe = .{ .sm = 90 };
    try t.expectError(error.UnsupportedArchitecture, cuda_format.gate(&old, "1", &release, 1));
    var blackwell: Probe = .{ .sm = 121 };
    try t.expectError(error.UnsupportedCheckpoint, cuda_format.gate(&blackwell, "1", &exl3, 1));
    try t.expectEqual(@as(usize, 3), failing.calls + old.calls + blackwell.calls);
    const src = @embedFile("cuda_format.zig");
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, src, "ctx.capability()"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, src, "try gate(ctx, environment.rawText(\"TF_DSV41_MXFP8_TC\"), c, world);"));
}
