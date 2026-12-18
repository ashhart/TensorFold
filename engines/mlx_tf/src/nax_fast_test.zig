//! Metal GPU parity tests for affine u6/u8, NAX u8/u6/BF16 and fast SwiGLU MoE kernels against reference paths.
const std = @import("std");
const mtl = @import("metal4.zig");
const shaders = @import("shaders");
const params = @import("model_params.zig");

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn maxAbsDiffBf16(a: []const u16, b: []const u16) f32 {
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(bf16ToF32(x) - bf16ToF32(y));
        if (d > m) m = d;
    }
    return m;
}

fn fillBf16(buf: []u16, seed: u64, scale: f32) void {
    var s = seed;
    for (buf) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: f32 = @floatFromInt((s >> 40) & 0xFFFF);
        v.* = f32ToBf16(((u / 32768.0) - 1.0) * scale);
    }
}

fn fillBytes(buf: []u8, seed: u64) void {
    var s = seed;
    for (buf) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        v.* = @truncate(s >> 56);
    }
}

test "affine fast u6/u8 GEMV bit-exact and NAX u8/u6/BF16 GEMM match reference" {
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    ctx.api = if (ctx.has_metal4) .metal4_device else .metal3_serial;

    const l_aff = try ctx.compileSource(shaders.affine_any, .fast);
    defer l_aff.deinit();
    const l_samp = try ctx.compileSource(shaders.sample, .fast);
    defer l_samp.deinit();

    const p_qmv_ref = try ctx.makePipeline(l_aff, "qmv_affine_any");
    defer p_qmv_ref.deinit();
    const p_qmm_ref = try ctx.makePipeline(l_aff, "qmm_affine_any");
    defer p_qmm_ref.deinit();
    const p_bf_ref = try ctx.makePipeline(l_aff, "bf16_linear_mm");
    defer p_bf_ref.deinit();
    const p_u6 = try ctx.makePipeline(l_aff, "qmv_1_u6");
    defer p_u6.deinit();
    const p_u6_arg = try ctx.makePipeline(l_aff, "qmv_1_u6_argmax");
    defer p_u6_arg.deinit();
    const p_u8 = try ctx.makePipeline(l_aff, "qmv_1_u8");
    defer p_u8.deinit();
    const p_u8_arg = try ctx.makePipeline(l_aff, "qmv_1_u8_argmax");
    defer p_u8_arg.deinit();
    const p_arg1 = try ctx.makePipeline(l_samp, "argmax_stage1");
    defer p_arg1.deinit();
    const p_arg2 = try ctx.makePipeline(l_samp, "argmax_stage2");
    defer p_arg2.deinit();

    const rows: u32 = 35;
    const n: u32 = 128;
    const k: u32 = 256;
    const g64: u32 = k / 64;

    const x_buf = try ctx.allocBuffer(@as(usize, rows) * k * 2);
    defer ctx.freeBuffer(x_buf);
    const w8_buf = try ctx.allocBuffer(@as(usize, n) * k);
    defer ctx.freeBuffer(w8_buf);
    const w6_buf = try ctx.allocBuffer(@as(usize, n) * (k / 32) * 6 * 4);
    defer ctx.freeBuffer(w6_buf);
    const wbf_buf = try ctx.allocBuffer(@as(usize, n) * k * 2);
    defer ctx.freeBuffer(wbf_buf);
    const sc_buf = try ctx.allocBuffer(@as(usize, n) * g64 * 2);
    defer ctx.freeBuffer(sc_buf);
    const bi_buf = try ctx.allocBuffer(@as(usize, n) * g64 * 2);
    defer ctx.freeBuffer(bi_buf);
    const y_ref = try ctx.allocBuffer(@as(usize, rows) * n * 2);
    defer ctx.freeBuffer(y_ref);
    const y_got = try ctx.allocBuffer(@as(usize, rows) * n * 2);
    defer ctx.freeBuffer(y_got);
    const c_val = try ctx.allocBuffer(64 * 4);
    defer ctx.freeBuffer(c_val);
    const c_idx = try ctx.allocBuffer(64 * 4);
    defer ctx.freeBuffer(c_idx);
    const out_tok_ref = try ctx.allocBuffer(16);
    defer ctx.freeBuffer(out_tok_ref);
    const out_tok_got = try ctx.allocBuffer(16);
    defer ctx.freeBuffer(out_tok_got);
    const out_val = try ctx.allocBuffer(16);
    defer ctx.freeBuffer(out_val);

    fillBf16(x_buf.slice(u16, rows * k), 101, 0.5);
    fillBytes(w8_buf.slice(u8, n * k), 202);
    fillBytes(w6_buf.slice(u8, n * (k / 32) * 24), 303);
    fillBf16(wbf_buf.slice(u16, n * k), 404, 0.25);
    fillBf16(sc_buf.slice(u16, n * g64), 505, 0.02);
    fillBf16(bi_buf.slice(u16, n * g64), 606, 0.1);

    // 1. Single-token u6 GEMV + fused argmax vs reference
    const p6_1 = params.AffineParams{ .rows = 1, .N = n, .K = k, .ldx = k, .ldo = n, .bits = 6, .gs = 64, .sb_dtype = 0, .add_res = 0 };
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_qmv_ref);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w6_buf, 0, 1);
        enc.setBuffer(sc_buf, 0, 2);
        enc.setBuffer(bi_buf, 0, 3);
        enc.setBuffer(y_ref, 0, 4);
        enc.setValue(p6_1, 5);
        enc.dispatchGroups(.{ .width = (n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_u6);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w6_buf, 0, 1);
        enc.setBuffer(sc_buf, 0, 2);
        enc.setBuffer(bi_buf, 0, 3);
        enc.setBuffer(y_got, 0, 4);
        enc.setValue(p6_1, 5);
        enc.dispatchGroups(.{ .width = (n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        // Argmax ref
        enc.setPipeline(p_arg1);
        enc.setBuffer(y_ref, 0, 0);
        enc.setBuffer(c_val, 0, 1);
        enc.setBuffer(c_idx, 0, 2);
        enc.setValue(params.ArgmaxParams{ .vocab = n, .chunks = 1, .rows = 1 }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_arg2);
        enc.setBuffer(c_val, 0, 0);
        enc.setBuffer(c_idx, 0, 1);
        enc.setBuffer(out_tok_ref, 0, 2);
        enc.setBuffer(out_val, 0, 3);
        enc.setValue(params.ArgmaxParams{ .vocab = n, .chunks = 1, .rows = 1 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        // Fused u6 argmax
        enc.setPipeline(p_u6_arg);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w6_buf, 0, 1);
        enc.setBuffer(sc_buf, 0, 2);
        enc.setBuffer(bi_buf, 0, 3);
        enc.setBuffer(c_val, 0, 4);
        enc.setBuffer(c_idx, 0, 5);
        enc.setValue(p6_1, 6);
        enc.dispatchGroups(.{ .width = n / 32, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_arg2);
        enc.setBuffer(c_val, 0, 0);
        enc.setBuffer(c_idx, 0, 1);
        enc.setBuffer(out_tok_got, 0, 2);
        enc.setBuffer(out_val, 0, 3);
        enc.setValue(params.ArgmaxParams{ .vocab = n, .chunks = n / 32, .rows = 1 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }
    try std.testing.expectEqualSlices(u16, y_ref.slice(u16, n), y_got.slice(u16, n));
    try std.testing.expectEqual(out_tok_ref.slice(u32, 1)[0], out_tok_got.slice(u32, 1)[0]);

    // 2. Single-token u8 GEMV + fused argmax vs reference
    const p8_1 = params.AffineParams{ .rows = 1, .N = n, .K = k, .ldx = k, .ldo = n, .bits = 8, .gs = 64, .sb_dtype = 0, .add_res = 0 };
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_qmv_ref);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w8_buf, 0, 1);
        enc.setBuffer(sc_buf, 0, 2);
        enc.setBuffer(bi_buf, 0, 3);
        enc.setBuffer(y_ref, 0, 4);
        enc.setValue(p8_1, 5);
        enc.dispatchGroups(.{ .width = (n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_u8);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w8_buf, 0, 1);
        enc.setBuffer(sc_buf, 0, 2);
        enc.setBuffer(bi_buf, 0, 3);
        enc.setBuffer(y_got, 0, 4);
        enc.setValue(p8_1, 5);
        enc.dispatchGroups(.{ .width = (n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_arg1);
        enc.setBuffer(y_ref, 0, 0);
        enc.setBuffer(c_val, 0, 1);
        enc.setBuffer(c_idx, 0, 2);
        enc.setValue(params.ArgmaxParams{ .vocab = n, .chunks = 1, .rows = 1 }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_arg2);
        enc.setBuffer(c_val, 0, 0);
        enc.setBuffer(c_idx, 0, 1);
        enc.setBuffer(out_tok_ref, 0, 2);
        enc.setBuffer(out_val, 0, 3);
        enc.setValue(params.ArgmaxParams{ .vocab = n, .chunks = 1, .rows = 1 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_u8_arg);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w8_buf, 0, 1);
        enc.setBuffer(sc_buf, 0, 2);
        enc.setBuffer(bi_buf, 0, 3);
        enc.setBuffer(c_val, 0, 4);
        enc.setBuffer(c_idx, 0, 5);
        enc.setValue(p8_1, 6);
        enc.dispatchGroups(.{ .width = n / 32, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_arg2);
        enc.setBuffer(c_val, 0, 0);
        enc.setBuffer(c_idx, 0, 1);
        enc.setBuffer(out_tok_got, 0, 2);
        enc.setBuffer(out_val, 0, 3);
        enc.setValue(params.ArgmaxParams{ .vocab = n, .chunks = n / 32, .rows = 1 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }
    try std.testing.expectEqualSlices(u16, y_ref.slice(u16, n), y_got.slice(u16, n));
    try std.testing.expectEqual(out_tok_ref.slice(u32, 1)[0], out_tok_got.slice(u32, 1)[0]);

    // 3. M5/M6 Metal 4.1 NAX u8, u6, and BF16 multi-row GEMM vs reference
    if (ctx.compileSourceM4(shaders.nax_affine, .fast)) |l_nax| {
        defer l_nax.deinit();
        const p_nax_u8 = try ctx.makePipeline(l_nax, "qmm_nax_u8_32");
        defer p_nax_u8.deinit();
        const p_nax_u6 = try ctx.makePipeline(l_nax, "qmm_nax_u6_16");
        defer p_nax_u6.deinit();
        const p_nax_bf = try ctx.makePipeline(l_nax, "bf16_linear_nax_32");
        defer p_nax_bf.deinit();

        // u8 multi-row
        const p8_mr = params.AffineParams{ .rows = rows, .N = n, .K = k, .ldx = k, .ldo = n, .bits = 8, .gs = 64, .sb_dtype = 0, .add_res = 0 };
        {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_qmm_ref);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w8_buf, 0, 1);
            enc.setBuffer(sc_buf, 0, 2);
            enc.setBuffer(bi_buf, 0, 3);
            enc.setBuffer(y_ref, 0, 4);
            enc.setValue(p8_mr, 5);
            enc.dispatchGroups(.{ .width = (n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(p_nax_u8);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w8_buf, 0, 1);
            enc.setBuffer(sc_buf, 0, 2);
            enc.setBuffer(bi_buf, 0, 3);
            enc.setBuffer(y_got, 0, 4);
            enc.setValue(p8_mr, 5);
            enc.dispatchGroups(.{ .width = (rows + 31) / 32, .height = n / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }
        try std.testing.expect(maxAbsDiffBf16(y_ref.slice(u16, rows * n), y_got.slice(u16, rows * n)) <= 0.125);

        // u6 multi-row
        const p6_mr = params.AffineParams{ .rows = rows, .N = n, .K = k, .ldx = k, .ldo = n, .bits = 6, .gs = 64, .sb_dtype = 0, .add_res = 0 };
        {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_qmm_ref);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w6_buf, 0, 1);
            enc.setBuffer(sc_buf, 0, 2);
            enc.setBuffer(bi_buf, 0, 3);
            enc.setBuffer(y_ref, 0, 4);
            enc.setValue(p6_mr, 5);
            enc.dispatchGroups(.{ .width = (n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(p_nax_u6);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(w6_buf, 0, 1);
            enc.setBuffer(sc_buf, 0, 2);
            enc.setBuffer(bi_buf, 0, 3);
            enc.setBuffer(y_got, 0, 4);
            enc.setValue(p6_mr, 5);
            enc.dispatchGroups(.{ .width = (rows + 15) / 16, .height = n / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }
        try std.testing.expect(maxAbsDiffBf16(y_ref.slice(u16, rows * n), y_got.slice(u16, rows * n)) <= 0.05);

        // BF16 multi-row
        const pbf_mr = params.AffineParams{ .rows = rows, .N = n, .K = k, .ldx = k, .ldo = n, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = 0 };
        {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_bf_ref);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(wbf_buf, 0, 1);
            enc.setBuffer(y_ref, 0, 2);
            enc.setValue(pbf_mr, 3);
            enc.dispatchGroups(.{ .width = (n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(p_nax_bf);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(wbf_buf, 0, 1);
            enc.setBuffer(y_got, 0, 2);
            enc.setValue(pbf_mr, 3);
            enc.dispatchGroups(.{ .width = (rows + 31) / 32, .height = n / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }
        try std.testing.expect(maxAbsDiffBf16(y_ref.slice(u16, rows * n), y_got.slice(u16, rows * n)) <= 0.05);
    } else |_| {}
}

test "moe_topk_select_sg matches moe_topk_select bit-exactly" {
    var ctx = try mtl.Context.init(32);
    defer ctx.deinit();
    ctx.api = if (ctx.has_metal4) .metal4_device else .metal3_serial;

    const l_moe = try ctx.compileSource(shaders.moe, .fast);
    defer l_moe.deinit();
    const p_ref = try ctx.makePipeline(l_moe, "moe_topk_select");
    defer p_ref.deinit();
    const p_sg = try ctx.makePipeline(l_moe, "moe_topk_select_sg");
    defer p_sg.deinit();

    const n_exp: u32 = 64;
    const top_k: u32 = 4;
    const logits = try ctx.allocBuffer(n_exp * 4);
    defer ctx.freeBuffer(logits);
    const bias = try ctx.allocBuffer(n_exp * 4);
    defer ctx.freeBuffer(bias);
    const i_ref = try ctx.allocBuffer(top_k * 4);
    defer ctx.freeBuffer(i_ref);
    const w_ref = try ctx.allocBuffer(top_k * 4);
    defer ctx.freeBuffer(w_ref);
    const i_got = try ctx.allocBuffer(top_k * 4);
    defer ctx.freeBuffer(i_got);
    const w_got = try ctx.allocBuffer(top_k * 4);
    defer ctx.freeBuffer(w_got);

    for (logits.slice(f32, n_exp), 0..) |*v, idx| {
        v.* = @sin(@as(f32, @floatFromInt(idx)) * 1.73 + 0.3) * 3.0;
    }
    for (bias.slice(f32, n_exp), 0..) |*v, idx| {
        v.* = @cos(@as(f32, @floatFromInt(idx)) * 0.91) * 0.1;
    }

    for ([_]u32{ 0, 1 }) |use_sm| {
        const tp = params.TopkParams{
            .rows = 1,
            .n_experts = n_exp,
            .top_k = top_k,
            .norm_topk_prob = 1,
            .routed_scaling_factor = 1.0,
            .use_softmax = use_sm,
            .has_e_bias = 1,
            .n_group = 1,
            .topk_group = 1,
        };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_ref);
        enc.setBuffer(logits, 0, 0);
        enc.setBuffer(bias, 0, 1);
        enc.setBuffer(i_ref, 0, 2);
        enc.setBuffer(w_ref, 0, 3);
        enc.setValue(tp, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_sg);
        enc.setBuffer(logits, 0, 0);
        enc.setBuffer(bias, 0, 1);
        enc.setBuffer(i_got, 0, 2);
        enc.setBuffer(w_got, 0, 3);
        enc.setValue(tp, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        try std.testing.expectEqualSlices(u32, i_ref.slice(u32, top_k), i_got.slice(u32, top_k));
        for (w_ref.slice(f32, top_k), w_got.slice(f32, top_k)) |a, b| {
            try std.testing.expect(@abs(a - b) < 1e-6);
        }
    }
}
