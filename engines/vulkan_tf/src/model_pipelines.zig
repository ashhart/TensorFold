//! Every compute pipeline a model's forward uses, compiled for its config and weights.
const model = @import("model.zig");
const ergo = @import("ergo.zig");
const gpu = @import("gpu.zig");
const kgdn_chunk = @import("kernels_gdn_chunk.zig");
const kmath = @import("kernels_math.zig");
const kmoe = @import("kernels_moe.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const ktfq5 = @import("kernels_tfq5.zig");
const os = @import("os.zig");
const owner = @import("pipeline_owner.zig");
const std = @import("std");
const LinearWeight = model.LinearWeight;
const ModelConfig = model.ModelConfig;
const ModelWeights = model.ModelWeights;
const Pipelines = model.Pipelines;
const StackedExpertWeight = model.StackedExpertWeight;
const gsFromIndex = model.gsFromIndex;
const gsIndex = model.gsIndex;
const tfq3BitIndex = model.tfq3BitIndex;

/// Experts, picks and expert groups moe_router_topk ranks in workgroup memory; it clamps larger counts.
pub const router_max_experts: usize = 512;
pub const router_max_top_k: usize = 64;
pub const router_max_groups: usize = 64;

/// Past the clamps experts would never be picked and the expert GEMVs would read ids the router never wrote.
pub fn checkRouterGeometry(c: ModelConfig) error{UnsupportedMoeGeometry}!void {
    if (c.n_routed_experts > router_max_experts or c.num_experts_per_tok > router_max_top_k or
        c.n_group > router_max_groups) return error.UnsupportedMoeGeometry;
}

pub fn compile(a: std.mem.Allocator, ctx: *gpu.Context, c: ModelConfig, w: *const ModelWeights, force_simd: bool, want_taps: bool) !Pipelines {
    var need_f16 = false;
    var need_bf16 = false;
    var need_qk4 = false;
    var need_tfq3: [3]bool = .{ false, false, false };
    var need_tfq5 = false;
    var need_q4: [3][2]bool = .{ .{ false, false }, .{ false, false }, .{ false, false } };
    var need_q8: [3][2]bool = .{ .{ false, false }, .{ false, false }, .{ false, false } };
    var need_norm: [3]bool = .{ false, false, false };
    var need_bias = false;
    var need_moe = false;
    var need_moe_qk4 = false;
    var need_moe_bf16 = false;
    var need_moe_q4: [3][2]bool = .{ .{ false, false }, .{ false, false }, .{ false, false } };
    var has_full = false;
    var has_linear = false;
    var has_mamba = false;
    var has_short_conv = false;
    var has_mla = false;

    const markLinear = struct {
        fn mark(lw: LinearWeight, nf16: *bool, nbf16: *bool, nqk4: *bool, ntfq3: *[3]bool, ntfq5: *bool, nq4: *[3][2]bool, nq8: *[3][2]bool) void {
            switch (lw.kind) {
                .f16 => nf16.* = true,
                .bf16 => nbf16.* = true,
                .qk4 => nqk4.* = true,
                .tfq3 => {
                    if (tfq3BitIndex(lw.bits)) |ti| ntfq3[ti] = true;
                },
                .tfq5 => ntfq5.* = true,
                .q4 => {
                    if (gsIndex(lw.group_size)) |gi| nq4[gi][if (lw.scale_is_bf16) 1 else 0] = true;
                },
                .q8 => {
                    if (gsIndex(lw.group_size)) |gi| nq8[gi][if (lw.scale_is_bf16) 1 else 0] = true;
                },
            }
        }
    }.mark;

    const markExpert = struct {
        fn mark(ew: StackedExpertWeight, nqk4: *bool, nbf16: *bool, nq4: *[3][2]bool, ntfq5: *bool) void {
            switch (ew.storage) {
                .qk4 => nqk4.* = true,
                .bf16 => nbf16.* = true,
                .tfq5 => ntfq5.* = true,
                .q4 => {
                    if (gsIndex(ew.group_size)) |gi| nq4[gi][if (ew.scale_is_bf16) 1 else 0] = true;
                },
            }
        }
    }.mark;

    markLinear(w.lm_head, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
    need_norm[@backingInt(w.final_norm.dtype)] = true;

    for (w.layers, 0..) |lw, li| {
        need_norm[@backingInt(lw.input_norm.dtype)] = true;
        need_norm[@backingInt(lw.post_attn_norm.dtype)] = true;
        if (lw.pre_ff_norm) |n| need_norm[@backingInt(n.dtype)] = true;
        if (lw.post_ff_norm) |n| need_norm[@backingInt(n.dtype)] = true;

        switch (lw.kind) {
            .full => {
                if (c.arch == .ergo) {
                    has_full = true;
                    const elw = w.ergo_layers[li];
                    markLinear(elw.wqkv, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(elw.wo, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                } else if (c.use_mla) {
                    has_mla = true;
                    const ml = lw.mla;
                    if (ml.has_q_lora) {
                        markLinear(ml.q_a_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        markLinear(ml.q_b_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                        need_norm[@backingInt(ml.q_a_norm.dtype)] = true;
                        if (ml.q_a_bias != null) need_bias = true;
                    } else {
                        markLinear(ml.q_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    }
                    markLinear(ml.kv_a_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(ml.kv_b_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(ml.o_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                } else {
                    has_full = true;
                    markLinear(lw.full.q_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(lw.full.k_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    if (lw.full.v_proj) |vp| markLinear(vp, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    markLinear(lw.full.o_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                    if (lw.full.q_bias != null or lw.full.k_bias != null or lw.full.v_bias != null) need_bias = true;
                }
            },
            .linear => {
                has_linear = true;
                markLinear(lw.linear.in_proj_qkv, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                markLinear(lw.linear.in_proj_z, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                markLinear(lw.linear.in_proj_a, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                markLinear(lw.linear.in_proj_b, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                markLinear(lw.linear.out_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            },
            .mamba => {
                has_mamba = true;
                markLinear(lw.mamba.in_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                markLinear(lw.mamba.out_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            },
            .short_conv => {
                has_short_conv = true;
                markLinear(lw.short_conv.in_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                markLinear(lw.short_conv.out_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
                if (lw.short_conv.out_bias != null) need_bias = true;
            },
            .moe => {},
        }

        if (lw.is_moe or lw.kind == .moe) {
            need_moe = true;
            const mw = lw.moe;
            markLinear(mw.gate_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            markExpert(mw.fc1_or_gate, &need_moe_qk4, &need_moe_bf16, &need_moe_q4, &need_tfq5);
            if (mw.up) |up_e| markExpert(up_e, &need_moe_qk4, &need_moe_bf16, &need_moe_q4, &need_tfq5);
            markExpert(mw.down, &need_moe_qk4, &need_moe_bf16, &need_moe_q4, &need_tfq5);
            if (mw.shared_gate) |sg| markLinear(sg, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            if (mw.shared_up) |su| markLinear(su, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            if (mw.shared_down) |sd| markLinear(sd, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            if (mw.shared_gate_vec) |sgv| markLinear(sgv, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
        } else if (c.arch != .nemotron_h) {
            if (lw.gate_up_proj) |gup| markLinear(gup, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            if (lw.gate_proj) |gp| markLinear(gp, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            if (lw.up_proj) |up| markLinear(up, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
            markLinear(lw.down_proj, &need_f16, &need_bf16, &need_qk4, &need_tfq3, &need_tfq5, &need_q4, &need_q8);
        }
    }

    if (need_moe) try checkRouterGeometry(c);

    const embed_spv = try kops.buildEmbedLookup(a, w.embed.mode);
    defer a.free(embed_spv);
    var embed_slot = owner.Slot(gpu.Context, gpu.Pipeline).init(ctx, try ctx.createPipeline(embed_spv, "embed_lookup", false));
    errdefer embed_slot.deinitIfOwned();

    const mlp_spv = if (c.use_geglu) try kops.buildGeGlu(a) else try kops.buildSwiGlu(a);
    defer a.free(mlp_spv);
    var mlp_slot = owner.Slot(gpu.Context, gpu.Pipeline).init(ctx, try ctx.createPipeline(mlp_spv, if (c.use_geglu) "geglu" else "swiglu", false));
    errdefer mlp_slot.deinitIfOwned();

    const argmax_spv = try @import("kernels_head.zig").buildArgmaxF32ForCaps(a, ctx.caps);
    defer a.free(argmax_spv);
    var argmax_slot = owner.Slot(gpu.Context, gpu.Pipeline).init(ctx, try ctx.createPipeline(argmax_spv, "argmax_f32", false));
    errdefer argmax_slot.deinitIfOwned();

    var p = Pipelines{
        .ctx = ctx,
        .embed = embed_slot.move(),
        .mlp_act = mlp_slot.move(),
        .argmax_f32 = argmax_slot.move(),
    };
    errdefer p.deinit();

    const use_wmma = ctx.caps.has_wmma_fp16_f32 and !force_simd;
    var any_wmma_q4 = false;
    for (0..3) |gi| {
        for (0..2) |bi| {
            if (need_q4[gi][bi]) {
                const gs = gsFromIndex(gi);
                const is_bf = (bi == 1);

                const gv_spv = try kmath.buildGemvQ4(a, gs, is_bf);
                defer a.free(gv_spv);
                p.gemv_q4[gi][bi] = try ctx.createPipeline(gv_spv, "gemv_q4", true);

                const gm_spv = try kmath.buildGemmQ4(a, gs, is_bf);
                defer a.free(gm_spv);
                p.gemm_q4[gi][bi] = try ctx.createPipeline(gm_spv, "gemm_q4", true);

                if (use_wmma) {
                    const wq_spv = try kmath.buildGemmWmmaQ4(a, gs, is_bf);
                    defer a.free(wq_spv);
                    p.gemm_wmma_q4[gi][bi] = ctx.createPipeline(wq_spv, "gemm_wmma_q4", true) catch null;
                    if (p.gemm_wmma_q4[gi][bi] != null) any_wmma_q4 = true;
                }
            }
            if (need_q8[gi][bi]) {
                const gs = gsFromIndex(gi);
                const is_bf = (bi == 1);
                const gv8_spv = try kmath.buildGemvQ8(a, gs, is_bf);
                defer a.free(gv8_spv);
                p.gemv_q8[gi][bi] = try ctx.createPipeline(gv8_spv, "gemv_q8", true);

                if (use_wmma) {
                    const wq8_spv = try kmath.buildGemmWmmaQ8(a, gs, is_bf);
                    defer a.free(wq8_spv);
                    p.gemm_wmma_q8[gi][bi] = ctx.createPipeline(wq8_spv, "gemm_wmma_q8", true) catch null;
                    if (p.gemm_wmma_q8[gi][bi] != null) any_wmma_q4 = true;
                }
            }
        }
    }

    if (need_qk4) {
        const qk4_spv = try kpack.buildGemvQk4(a);
        defer a.free(qk4_spv);
        p.gemv_qk4 = try ctx.createPipeline(qk4_spv, "gemv_qk4", true);

        const qk4_m8_spv = try kpack.buildGemmQk4M8(a);
        defer a.free(qk4_m8_spv);
        p.gemm_qk4_m8 = try ctx.createPipeline(qk4_m8_spv, "gemm_qk4_m8", true);

        if (use_wmma) {
            const wqk4_m16_spv = try kpack.buildGemmWmmaQk4M16(a);
            defer a.free(wqk4_m16_spv);
            p.gemm_wmma_qk4_m16 = ctx.createPipeline(wqk4_m16_spv, "gemm_wmma_qk4_m16", true) catch null;

            const wqk4_m16_v4_spv = try kpack.buildGemmWmmaQk4M16V4(a);
            defer a.free(wqk4_m16_v4_spv);
            p.gemm_wmma_qk4_m16_v4 = ctx.createPipeline(wqk4_m16_v4_spv, "gemm_wmma_qk4_m16_v4", true) catch null;

            if (p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null) {
                const skr_spv = try kpack.buildSplitKReduce(a);
                defer a.free(skr_spv);
                p.splitk_reduce = try ctx.createPipeline(skr_spv, "splitk_reduce", false);
            }

            const wqk4_spv = try kpack.buildGemmWmmaQk4(a);
            defer a.free(wqk4_spv);
            p.gemm_wmma_qk4 = ctx.createPipeline(wqk4_spv, "gemm_wmma_qk4", true) catch null;

            const wqk4_128_v4_spv = try kprefill.buildInk2GemmWmma128x64Qk4_256K64V4(a);
            defer a.free(wqk4_128_v4_spv);
            p.gemm_wmma_128x64_qk4_256_k64_v4 = ctx.createPipeline(wqk4_128_v4_spv, "gemm_wmma_128x64_k64_v4", true) catch null;
        }
    }

    if (need_tfq3[0] or need_tfq3[1] or need_tfq3[2]) {
        const fw_spv = try kmath.buildFwht128(a);
        defer a.free(fw_spv);
        p.fwht128 = try ctx.createPipeline(fw_spv, "fwht128", false);
        if (need_tfq3[0]) {
            const t3 = try kmath.buildGemvTfq3(a);
            defer a.free(t3);
            p.gemv_tfq3[0] = try ctx.createPipeline(t3, "gemv_tfq3_3b", true);
        }
        if (need_tfq3[1]) {
            const t4 = try kpack.buildGemvTfq3Bits(a, 4);
            defer a.free(t4);
            p.gemv_tfq3[1] = try ctx.createPipeline(t4, "gemv_tfq3_4b", true);
        }
        if (need_tfq3[2]) {
            const t5 = try kpack.buildGemvTfq3Bits(a, 5);
            defer a.free(t5);
            p.gemv_tfq3[2] = try ctx.createPipeline(t5, "gemv_tfq3_5b", true);
        }
    }

    if (c.arch == .ergo) {
        p.ergo_pipes = try ergo.ErgoPipelines.compile(a, ctx, need_tfq5);
    } else if (need_tfq5) {
        const t5_spv = try ktfq5.spvTfq5Gemv(a);
        defer a.free(t5_spv);
        p.tfq5_gemv = try ctx.createPipeline(t5_spv, "tfq5_gemv", false);
    }

    if (need_f16) {
        const spv16 = try kmath.buildGemvF16(a);
        defer a.free(spv16);
        p.gemv_f16 = try ctx.createPipeline(spv16, "gemv_f16", true);

        const simd_spv = try kmath.buildGemmSimdF16(a);
        defer a.free(simd_spv);
        p.gemm_simd_f16 = try ctx.createPipeline(simd_spv, "gemm_simd_f16", false);

        if (use_wmma) {
            const db_spv = try kpack.buildGemmWmmaF16DoubleBuf(a);
            defer a.free(db_spv);
            p.gemm_wmma_f16_nt = ctx.createPipeline(db_spv, "gemm_wmma_f16_db", true) catch blk: {
                const nt_spv = try kmath.buildGemmWmmaF16NT(a);
                defer a.free(nt_spv);
                break :blk ctx.createPipeline(nt_spv, "gemm_wmma_f16_nt", true) catch null;
            };
        }
    }
    if (need_bf16) {
        const spvbf = try kmath.buildGemvBf16(a);
        defer a.free(spvbf);
        p.gemv_bf16 = try ctx.createPipeline(spvbf, "gemv_bf16", true);

        if (!force_simd and model.useNativeBf16(@import("os.zig").getEnv("VULKAN_TF_NATIVE_BF16"), ctx.caps.has_wmma_bf16_f32)) {
            const wbf_nat = try kmath.buildGemmWmmaBf16Native(a);
            defer a.free(wbf_nat);
            if (ctx.createPipeline(wbf_nat, "gemm_wmma_bf16_native", true)) |pipe| {
                p.gemm_wmma_bf16 = pipe;
                p.gemm_wmma_bf16_native = true;
            } else |_| {}
        }
        if (p.gemm_wmma_bf16 == null and use_wmma) {
            const wbf_spv = try kmath.buildGemmWmmaBf16(a);
            defer a.free(wbf_spv);
            p.gemm_wmma_bf16 = ctx.createPipeline(wbf_spv, "gemm_wmma_bf16", true) catch null;
        }
    }
    if (p.gemm_wmma_bf16 != null and p.gemm_wmma_bf16_native) {
        const f2bf_spv = try kops.buildF32ToBf16(a);
        defer a.free(f2bf_spv);
        p.f32_to_bf16 = try ctx.createPipeline(f2bf_spv, "f32_to_bf16", false);
    }
    if (need_f16 or any_wmma_q4 or p.gemm_wmma_qk4 != null or p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null or p.gemm_wmma_128x64_qk4_256_k64_v4 != null or (p.gemm_wmma_bf16 != null and !p.gemm_wmma_bf16_native)) {
        const f2h_spv = try kops.buildF32ToF16(a);
        defer a.free(f2h_spv);
        p.f32_to_f16 = try ctx.createPipeline(f2h_spv, "f32_to_f16", false);
    }

    inline for (0..3) |di| {
        if (need_norm[di]) {
            const dt: kops.WeightDType = @fromBackingInt(@intCast(di));
            const r_spv = try kops.buildRmsNorm(a, dt);
            defer a.free(r_spv);
            p.rms_norm[di] = try ctx.createPipeline(r_spv, "rms_norm", false);

            const ar_spv = try kops.buildAddRmsNorm(a, dt);
            defer a.free(ar_spv);
            p.add_rms_norm[di] = try ctx.createPipeline(ar_spv, "add_rms_norm", false);
        }
    }

    if (has_full) {
        const rk_spv = try kops.buildRopeKvWrite(a);
        defer a.free(rk_spv);
        p.rope_kv_write = try ctx.createPipeline(rk_spv, "rope_kv_write", false);

        const gd_spv = try kops.buildGqaDecodeAttn(a);
        defer a.free(gd_spv);
        p.gqa_decode_attn = try ctx.createPipeline(gd_spv, "gqa_decode_attn", true);

        const gp_spv = try kops.buildGqaPrefillAttn(a);
        defer a.free(gp_spv);
        p.gqa_prefill_attn = try ctx.createPipeline(gp_spv, "gqa_prefill_attn", true);
    }

    if (has_linear) {
        try owner.compileGdn(a, ctx, &p, os.getEnv(kgdn_chunk.env_name));
    }

    if (has_mamba) {
        const mc_spv = try kmoe.buildMamba2ConvSilu(a);
        defer a.free(mc_spv);
        p.mamba2_conv_silu = try ctx.createPipeline(mc_spv, "mamba2_conv_silu", false);

        const ms_spv = try kmoe.buildMamba2ScanNorm(a);
        defer a.free(ms_spv);
        p.mamba2_scan_norm = try ctx.createPipeline(ms_spv, "mamba2_scan_norm", true);
    }

    if (has_short_conv) {
        const sc_spv = try kmoe.buildShortConvStep(a);
        defer a.free(sc_spv);
        p.short_conv_step = try ctx.createPipeline(sc_spv, "short_conv_step", false);
    }

    if (has_mla) {
        const qr_spv = try kmoe.buildMlaQRope(a);
        defer a.free(qr_spv);
        p.mla_q_rope = try ctx.createPipeline(qr_spv, "mla_q_rope", false);

        const kp_spv = try kmoe.buildMlaKvPrep(a);
        defer a.free(kp_spv);
        p.mla_kv_prep = try ctx.createPipeline(kp_spv, "mla_kv_prep", false);

        const ks_spv = try kmoe.buildMlaKvScatter(a);
        defer a.free(ks_spv);
        p.mla_kv_scatter = try ctx.createPipeline(ks_spv, "mla_kv_scatter", false);

        const ma_spv = try kmoe.buildMlaDecodeAttn(a);
        defer a.free(ma_spv);
        p.mla_decode_attn = try ctx.createPipeline(ma_spv, "mla_decode_attn", true);
    }

    if (need_moe) {
        const rt_spv = try kmoe.buildMoeRouterTopK(a);
        defer a.free(rt_spv);
        p.moe_router_topk = try ctx.createPipeline(rt_spv, "moe_router_topk", false);

        const am_spv = try kmoe.buildMoeActMul(a);
        defer a.free(am_spv);
        p.moe_act_mul = try ctx.createPipeline(am_spv, "moe_act_mul", false);

        const wc_spv = try kmoe.buildMoeWeightedCombine(a);
        defer a.free(wc_spv);
        p.moe_weighted_combine = try ctx.createPipeline(wc_spv, "moe_weighted_combine", false);

        if (need_moe_qk4) {
            const mqk = try kmoe.buildMoeGemvQk4(a);
            defer a.free(mqk);
            p.moe_gemv_qk4 = try ctx.createPipeline(mqk, "moe_gemv_qk4", true);
        }
        if (need_moe_bf16) {
            const mbf = try kmoe.buildMoeGemvBf16(a);
            defer a.free(mbf);
            p.moe_gemv_bf16 = try ctx.createPipeline(mbf, "moe_gemv_bf16", true);
        }
        for (0..3) |gi| {
            for (0..2) |bi| {
                if (need_moe_q4[gi][bi]) {
                    const mq4 = try kmoe.buildMoeGemvQ4(a, gsFromIndex(gi), bi == 1);
                    defer a.free(mq4);
                    p.moe_gemv_q4[gi][bi] = try ctx.createPipeline(mq4, "moe_gemv_q4", true);
                }
            }
        }
    }

    if (want_taps) {
        const cp_spv = try kpack.buildCastToF32(a, 2);
        defer a.free(cp_spv);
        p.copy_f32 = try ctx.createPipeline(cp_spv, "copy_f32", false);
    }

    if (need_bias) {
        const b_spv = try kops.buildBiasAdd(a);
        defer a.free(b_spv);
        p.bias_add = try ctx.createPipeline(b_spv, "bias_add", false);
    }

    if (c.final_logit_softcap > 0.0) {
        const sc_spv = try kops.buildLogitSoftcap(a);
        defer a.free(sc_spv);
        p.logit_softcap = try ctx.createPipeline(sc_spv, "logit_softcap", false);
    }

    return p;
}

pub fn deinit(self: *Pipelines) void {
    self.ctx.destroyPipeline(self.embed);
    self.ctx.destroyPipeline(self.mlp_act);
    self.ctx.destroyPipeline(self.argmax_f32);
    if (self.gemv_f16) |x| self.ctx.destroyPipeline(x);
    if (self.gemv_bf16) |x| self.ctx.destroyPipeline(x);
    for (0..3) |gi| {
        for (0..2) |bi| {
            if (self.gemv_q4[gi][bi]) |x| self.ctx.destroyPipeline(x);
            if (self.gemv_q8[gi][bi]) |x| self.ctx.destroyPipeline(x);
            if (self.gemm_q4[gi][bi]) |x| self.ctx.destroyPipeline(x);
            if (self.gemm_wmma_q4[gi][bi]) |x| self.ctx.destroyPipeline(x);
            if (self.gemm_wmma_q8[gi][bi]) |x| self.ctx.destroyPipeline(x);
            if (self.moe_gemv_q4[gi][bi]) |x| self.ctx.destroyPipeline(x);
        }
    }
    if (self.gemv_qk4) |x| self.ctx.destroyPipeline(x);
    if (self.gemm_qk4_m8) |x| self.ctx.destroyPipeline(x);
    if (self.gemm_wmma_qk4_m16) |x| self.ctx.destroyPipeline(x);
    if (self.gemm_wmma_qk4_m16_v4) |x| self.ctx.destroyPipeline(x);
    if (self.splitk_reduce) |x| self.ctx.destroyPipeline(x);
    if (self.gemm_wmma_qk4) |x| self.ctx.destroyPipeline(x);
    if (self.gemm_wmma_128x64_qk4_256_k64_v4) |x| self.ctx.destroyPipeline(x);
    if (self.fwht128) |x| self.ctx.destroyPipeline(x);
    for (self.gemv_tfq3) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
    if (self.tfq5_gemv) |x| self.ctx.destroyPipeline(x);
    if (self.ergo_pipes) |*ep| ep.deinit();
    if (self.gemm_wmma_f16_nt) |x| self.ctx.destroyPipeline(x);
    if (self.gemm_wmma_bf16) |x| self.ctx.destroyPipeline(x);
    if (self.gemm_simd_f16) |x| self.ctx.destroyPipeline(x);
    for (self.rms_norm) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
    for (self.add_rms_norm) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
    if (self.rope_kv_write) |x| self.ctx.destroyPipeline(x);
    if (self.gqa_decode_attn) |x| self.ctx.destroyPipeline(x);
    if (self.gqa_prefill_attn) |x| self.ctx.destroyPipeline(x);
    if (self.residual_add) |x| self.ctx.destroyPipeline(x);
    if (self.bias_add) |x| self.ctx.destroyPipeline(x);
    if (self.gdn_conv1d_silu) |x| self.ctx.destroyPipeline(x);
    if (self.gdn_recurrence) |x| self.ctx.destroyPipeline(x);
    if (self.gdn_norm_gate) |x| self.ctx.destroyPipeline(x);
    if (self.moe_router_topk) |x| self.ctx.destroyPipeline(x);
    if (self.moe_gemv_qk4) |x| self.ctx.destroyPipeline(x);
    if (self.moe_gemv_bf16) |x| self.ctx.destroyPipeline(x);
    if (self.moe_act_mul) |x| self.ctx.destroyPipeline(x);
    if (self.moe_weighted_combine) |x| self.ctx.destroyPipeline(x);
    if (self.mamba2_conv_silu) |x| self.ctx.destroyPipeline(x);
    if (self.mamba2_scan_norm) |x| self.ctx.destroyPipeline(x);
    if (self.short_conv_step) |x| self.ctx.destroyPipeline(x);
    if (self.mla_q_rope) |x| self.ctx.destroyPipeline(x);
    if (self.mla_kv_prep) |x| self.ctx.destroyPipeline(x);
    if (self.mla_kv_scatter) |x| self.ctx.destroyPipeline(x);
    if (self.mla_decode_attn) |x| self.ctx.destroyPipeline(x);
    if (self.copy_f32) |x| self.ctx.destroyPipeline(x);
    if (self.splice_embs_f32) |x| self.ctx.destroyPipeline(x);
    if (self.f32_to_f16) |x| self.ctx.destroyPipeline(x);
    if (self.f32_to_bf16) |x| self.ctx.destroyPipeline(x);
    if (self.logit_softcap) |x| self.ctx.destroyPipeline(x);
}

test "MoE configs past the router's expert, pick or group clamps refuse before any pipeline is built" {
    var c = std.mem.zeroInit(ModelConfig, .{
        .hidden_size = 2048,
        .intermediate_size = 6144,
        .num_layers = 4,
        .vocab_size = 1000,
        .num_heads = 16,
        .num_kv_heads = 2,
        .head_dim = 128,
        .n_routed_experts = 512,
        .num_experts_per_tok = 64,
        .n_group = 64,
        .topk_group = 4,
        .rms_eps = 1e-6,
        .rope_dims = 128,
        .rope_theta = 1e6,
    });
    try checkRouterGeometry(c);
    const Case = struct { experts: usize, top_k: usize, groups: usize };
    for ([_]Case{
        .{ .experts = 513, .top_k = 8, .groups = 0 },
        .{ .experts = 1024, .top_k = 8, .groups = 8 },
        .{ .experts = 256, .top_k = 65, .groups = 0 },
        .{ .experts = 512, .top_k = 8, .groups = 128 },
    }) |case| {
        c.n_routed_experts = case.experts;
        c.num_experts_per_tok = case.top_k;
        c.n_group = case.groups;
        try std.testing.expectError(error.UnsupportedMoeGeometry, checkRouterGeometry(c));
    }
    c.n_routed_experts = 128;
    c.num_experts_per_tok = 8;
    c.n_group = 0;
    try checkRouterGeometry(c);
}
