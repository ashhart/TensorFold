//! Host verification of every pure-Zig Day-0 SPIR-V 1.5 compute kernel (SSA, types, Wave32/64, clamped tanh).
const std = @import("std");
const admit = @import("day0_admit.zig");
const cg = @import("day0_codegen.zig");
const dsb = @import("day0_spv_builder.zig");
const spv = @import("spv.zig");
const verify = @import("kernels_ops_verify.zig");

const rdna_caps: cg.SubgroupCaps = .{
    .vendor_id = 0x1002,
    .device_id = 0x1586,
    .min_sg = 32,
    .max_sg = 64,
    .default_sg = 32,
    .has_sg_ctrl = true,
    .has_full_subgroups = true,
};

fn checkSpv(key: cg.KernelKey, g: cg.Day0Genome, want_lx: u32) ![]u32 {
    const words = try cg.synthesize(std.testing.allocator, key, g, rdna_caps);
    errdefer std.testing.allocator.free(words);
    try dsb.validateSpvHeaderAndLocalSize(words, want_lx, 1, 1);
    try verify.verifyKernelModule(words);
    return words;
}

fn hasClampedTanh(words: []const u32) bool {
    const bits_neg15: u32 = @bitCast(@as(f32, -15.0));
    const bits_pos15: u32 = @bitCast(@as(f32, 15.0));
    var id_neg15: u32 = 0;
    var id_pos15: u32 = 0;
    var saw_clamp = false;
    var saw_tanh = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (wc == 0 or pos + wc > words.len) break;
        const inst = words[pos .. pos + wc];
        if (op == spv.Op.constant and wc == 4) {
            if (inst[3] == bits_neg15) id_neg15 = inst[2];
            if (inst[3] == bits_pos15) id_pos15 = inst[2];
        } else if (op == spv.Op.ext_inst and wc >= 6) {
            if (inst[4] == spv.Glsl.f_clamp and wc == 8) {
                if (inst[6] == id_neg15 and inst[7] == id_pos15) saw_clamp = true;
            }
            if (inst[4] == spv.Glsl.tanh and saw_clamp) saw_tanh = true;
        }
        pos += wc;
    }
    return saw_clamp and saw_tanh;
}

fn assertUniformWorkgroupBarriers(words: []const u32) !void {
    var first_ret: ?usize = null;
    var last_wg_barrier: ?usize = null;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (wc == 0 or pos + wc > words.len) break;
        if (op == spv.Op.ret and first_ret == null) first_ret = pos;
        if (op == spv.Op.control_barrier) last_wg_barrier = pos;
        pos += wc;
    }
    if (last_wg_barrier) |bar_pos| {
        if (first_ret) |ret_pos| {
            try std.testing.expect(bar_pos < ret_pos);
        }
    }
}

test "day0 spv: dense GEMV across Wave32/64, BF16/FP16, LDS, vec4, and k_unroll" {
    for ([_]cg.FloatDType{ .bf16, .f16 }) |dt| {
        const key: cg.KernelKey = .{ .kind = .day0_gemv, .k = 2048, .n = 4096, .dtype = dt };
        for ([_]u8{ 32, 64 }) |sg| {
            for ([_]bool{ false, true }) |v4| {
                for ([_]u16{ 0, 2048 }) |lds| {
                    for ([_]u8{ 1, 2 }) |ku| {
                        const lx: u16 = @as(u16, sg) * 4;
                        const g: cg.Day0Genome = .{
                            .subgroup_size = sg,
                            .local_size_x = lx,
                            .rows_per_wg = 8,
                            .k_unroll = ku,
                            .vec4_loads = v4,
                            .lds_tile = lds,
                            .tile_m = 1,
                            .tile_n = 8,
                        };
                        const words = try checkSpv(key, g, lx);
                        std.testing.allocator.free(words);
                    }
                }
            }
        }
    }
}

test "day0 spv: dense prefill GEMM across BF16/FP16, vec4, and tile shapes" {
    for ([_]cg.FloatDType{ .bf16, .f16 }) |dt| {
        const key: cg.KernelKey = .{ .kind = .day0_gemm, .k = 1024, .n = 2048, .dtype = dt };
        for ([_]bool{ false, true }) |v4| {
            const g: cg.Day0Genome = .{
                .subgroup_size = 32,
                .local_size_x = 128,
                .rows_per_wg = 4,
                .k_unroll = 2,
                .vec4_loads = v4,
                .lds_tile = 0,
                .tile_m = 8,
                .tile_n = 32,
            };
            const words = try checkSpv(key, g, 128);
            std.testing.allocator.free(words);
        }
    }
}

test "day0 spv: quantized QMV/QMM for MLX affine 2/3/4/6/8b and GGUF Q4_K/Q8_0" {
    for ([_]u8{ 2, 3, 4, 6, 8 }) |bits| {
        for ([_]u16{ 32, 64, 128 }) |grp| {
            const key: cg.KernelKey = .{
                .kind = .day0_qmv,
                .k = 768,
                .n = 1024,
                .dtype = .bf16,
                .quant_fmt = .mlx_affine,
                .bits = bits,
                .group = grp,
            };
            for ([_]u8{ 32, 64 }) |sg| {
                const lx: u16 = @as(u16, sg) * 4;
                const g: cg.Day0Genome = .{
                    .subgroup_size = sg,
                    .local_size_x = lx,
                    .rows_per_wg = 8,
                    .k_unroll = 1,
                    .vec4_loads = false,
                    .lds_tile = if (bits == 4 and sg == 32) 768 else 0,
                    .tile_m = 1,
                    .tile_n = 8,
                };
                const words = try checkSpv(key, g, lx);
                std.testing.allocator.free(words);
            }
        }
    }

    const qmm_mlx: cg.KernelKey = .{
        .kind = .day0_qmm,
        .k = 1024,
        .n = 1024,
        .dtype = .f16,
        .quant_fmt = .mlx_affine,
        .bits = 4,
        .group = 64,
    };
    const w_qmm_mlx = try checkSpv(qmm_mlx, cg.baselineGenome(qmm_mlx, rdna_caps), 128);
    std.testing.allocator.free(w_qmm_mlx);

    for ([_]admit.QuantFormat{ .gguf_q4_k, .gguf_q8_0 }) |qfmt| {
        const qmv_k: cg.KernelKey = .{ .kind = .day0_qmv, .k = 1024, .n = 2048, .dtype = .bf16, .quant_fmt = qfmt };
        for ([_]u8{ 32, 64 }) |sg| {
            const lx: u16 = @as(u16, sg) * 4;
            const g: cg.Day0Genome = .{ .subgroup_size = sg, .local_size_x = lx, .rows_per_wg = 4, .tile_m = 1, .tile_n = 4 };
            const w1 = try checkSpv(qmv_k, g, lx);
            std.testing.allocator.free(w1);
        }
        const qmm_k: cg.KernelKey = .{ .kind = .day0_qmm, .k = 1024, .n = 2048, .dtype = .bf16, .quant_fmt = qfmt };
        const bg = cg.baselineGenome(qmm_k, rdna_caps);
        const w2 = try checkSpv(qmm_k, bg, bg.local_size_x);
        std.testing.allocator.free(w2);
    }
}

test "day0 spv: add_norm (RMSNorm, Gemma 1+w, LayerNorm) across Wave32/64" {
    for ([_]cg.FloatDType{ .bf16, .f16 }) |dt| {
        for ([_]bool{ false, true }) |add1| {
            for ([_]bool{ false, true }) |is_ln| {
                const key: cg.KernelKey = .{
                    .kind = .day0_add_norm,
                    .k = 2048,
                    .n = 1,
                    .dtype = dt,
                    .norm_add_one = add1,
                    .is_layernorm = is_ln,
                };
                const g = cg.baselineGenome(key, rdna_caps);
                const words = try checkSpv(key, g, g.local_size_x);
                std.testing.allocator.free(words);
            }
        }
    }
}

test "day0 spv: attention, prefill, deltanet, rope, embed, act_mul, logit_post, argmax + clamped tanh" {
    for ([_]cg.FloatDType{ .bf16, .f16 }) |dt| {
        for ([_]u8{ 32, 64 }) |sg| {
            const attn_k: cg.KernelKey = .{ .kind = .day0_attn, .k = 128, .n = 32, .dtype = dt };
            const attn_g: cg.Day0Genome = .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 1 };
            const w_attn = try checkSpv(attn_k, attn_g, attn_g.local_size_x);
            defer std.testing.allocator.free(w_attn);
            try std.testing.expect(hasClampedTanh(w_attn));

            const pf_k: cg.KernelKey = .{ .kind = .day0_prefill, .k = 128, .n = 32, .dtype = dt };
            const pf_g: cg.Day0Genome = .{ .subgroup_size = sg, .local_size_x = sg, .rows_per_wg = 1 };
            const w_pf = try checkSpv(pf_k, pf_g, sg);
            defer std.testing.allocator.free(w_pf);
            try std.testing.expect(hasClampedTanh(w_pf));

            for ([_]u8{ 0, 1, 2 }) |stage| {
                const dn_k: cg.KernelKey = .{ .kind = .day0_deltanet, .k = 128, .n = 16, .dtype = dt, .deltanet_stage = stage };
                const lx: u16 = if (stage == 0) 128 else sg;
                const dn_g: cg.Day0Genome = .{ .subgroup_size = sg, .local_size_x = lx, .rows_per_wg = 1 };
                const w_dn = try checkSpv(dn_k, dn_g, lx);
                std.testing.allocator.free(w_dn);
            }
        }

        const rope_k: cg.KernelKey = .{ .kind = .day0_rope_kv, .k = 128, .n = 40, .dtype = dt };
        const w_rope = try checkSpv(rope_k, cg.baselineGenome(rope_k, rdna_caps), 64);
        std.testing.allocator.free(w_rope);

        const emb_k: cg.KernelKey = .{ .kind = .day0_embed, .k = 2048, .dtype = dt };
        const w_emb = try checkSpv(emb_k, cg.baselineGenome(emb_k, rdna_caps), 256);
        std.testing.allocator.free(w_emb);

        const lp_k: cg.KernelKey = .{ .kind = .day0_logit_post, .k = 32000, .dtype = dt };
        const w_lp = try checkSpv(lp_k, cg.baselineGenome(lp_k, rdna_caps), 256);
        defer std.testing.allocator.free(w_lp);
        try std.testing.expect(hasClampedTanh(w_lp));

        const am_k: cg.KernelKey = .{ .kind = .day0_argmax, .k = 32000, .dtype = dt };
        const w_am = try checkSpv(am_k, cg.baselineGenome(am_k, rdna_caps), 256);
        std.testing.allocator.free(w_am);
    }

    for ([_]admit.Act{ .silu, .gelu_tanh, .gelu_exact, .relu, .relu2 }) |act| {
        const ak: cg.KernelKey = .{ .kind = .day0_act_mul, .k = 4096, .dtype = .bf16, .act = act };
        const w = try checkSpv(ak, cg.baselineGenome(ak, rdna_caps), 256);
        defer std.testing.allocator.free(w);
        if (act == .gelu_tanh) try std.testing.expect(hasClampedTanh(w));
    }
}

test "day0 spv: invalid genomes are refused before SPIR-V synthesis" {
    const wave32_only: cg.SubgroupCaps = .{ .min_sg = 32, .max_sg = 32, .default_sg = 32, .has_sg_ctrl = false };
    const key: cg.KernelKey = .{ .kind = .day0_gemv, .k = 2048, .n = 2048, .dtype = .bf16 };
    const bad_sg: cg.Day0Genome = .{ .subgroup_size = 64, .local_size_x = 256, .rows_per_wg = 4 };
    try std.testing.expect(!cg.isValidGenome(bad_sg, key, wave32_only));
    try std.testing.expectError(error.InvalidDay0Genome, cg.synthesize(std.testing.allocator, key, bad_sg, wave32_only));

    const bad_lds: cg.Day0Genome = .{ .subgroup_size = 32, .local_size_x = 128, .rows_per_wg = 4, .lds_tile = 16384 };
    try std.testing.expect(!cg.isValidGenome(bad_lds, key, rdna_caps));

    const bad_q: cg.KernelKey = .{ .kind = .day0_qmv, .k = 100, .n = 128, .quant_fmt = .gguf_q4_k };
    try std.testing.expect(!cg.isValidGenome(cg.baselineGenome(bad_q, rdna_caps), bad_q, rdna_caps));
}

test "day0 spv: B2 barrier uniformity for QMV/GEMV with LDS + non-multiple n_dim and B5 odd-K vec4 guard" {
    const qmv_odd: cg.KernelKey = .{
        .kind = .day0_qmv,
        .k = 768,
        .n = 1003,
        .dtype = .bf16,
        .quant_fmt = .mlx_affine,
        .bits = 4,
        .group = 64,
    };
    const g_lds: cg.Day0Genome = .{
        .subgroup_size = 32,
        .local_size_x = 128,
        .rows_per_wg = 8,
        .k_unroll = 1,
        .vec4_loads = false,
        .lds_tile = 768,
        .tile_m = 1,
        .tile_n = 8,
    };
    const w_qmv = try checkSpv(qmv_odd, g_lds, 128);
    defer std.testing.allocator.free(w_qmv);
    try assertUniformWorkgroupBarriers(w_qmv);

    const gemv_odd: cg.KernelKey = .{ .kind = .day0_gemv, .k = 102, .n = 1003, .dtype = .bf16 };
    const bg_odd = cg.baselineGenome(gemv_odd, rdna_caps);
    try std.testing.expect(!bg_odd.vec4_loads);
    var bad_v4 = bg_odd;
    bad_v4.vec4_loads = true;
    try std.testing.expect(!cg.isValidGenome(bad_v4, gemv_odd, rdna_caps));
    try std.testing.expectError(error.InvalidDay0Genome, cg.synthesize(std.testing.allocator, gemv_odd, bad_v4, rdna_caps));

    var gemv_lds = bg_odd;
    gemv_lds.lds_tile = 128;
    const w_gemv = try checkSpv(gemv_odd, gemv_lds, gemv_lds.local_size_x);
    defer std.testing.allocator.free(w_gemv);
    try assertUniformWorkgroupBarriers(w_gemv);
}
