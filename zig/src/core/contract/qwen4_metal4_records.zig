//! Qwen4 Metal 4 fast/NAX kernels: threadgroup sizes, TG memory, and M1-M5 / M5-only limits records.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
const registry = @import("registry.zig");

const bf16_proj = [_]M{
    .{ .name = "qwen4-native bf16 qwen4_bf16_gemv_r1", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_gemv_r4", .threads = 64, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_gemv_r8", .threads = 64, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_gemv_r16", .threads = 64, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_ksplit_r1", .threads = 128, .reserved = 128, .tg_memory = 16 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_ksplit_r4", .threads = 128, .reserved = 128, .tg_memory = 64 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_ksplit_r8", .threads = 128, .reserved = 128, .tg_memory = 128 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_ksplit_r16", .threads = 128, .reserved = 128, .tg_memory = 256 },
    .{ .name = "qwen4-native bf16 qwen4_hc_down_inject_ksplit_r1", .threads = 128, .reserved = 128, .tg_memory = 16 },
    .{ .name = "qwen4-native bf16 qwen4_hc_down_inject_ksplit_r4", .threads = 128, .reserved = 128, .tg_memory = 64 },
    .{ .name = "qwen4-native bf16 qwen4_hc_down_inject_ksplit_r8", .threads = 128, .reserved = 128, .tg_memory = 128 },
    .{ .name = "qwen4-native bf16 qwen4_hc_down_inject_ksplit_r16", .threads = 128, .reserved = 128, .tg_memory = 256 },
    .{ .name = "qwen4-native bf16 qwen4_hc_norm_fused", .threads = 256, .reserved = 256, .tg_memory = 32 },
    .{ .name = "qwen4-native bf16 qwen4_hc_up_mix_r1", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_hc_up_mix_r4", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_hc_up_mix_r8", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_hc_up_mix_r16", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_argmax", .threads = 1024, .reserved = 1024, .tg_memory = 256 },
    .{ .name = "qwen4-native bf16 qwen4_mtp_route", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_mtp_moe_gu_swiglu", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_gu_swiglu_r1", .threads = 128, .reserved = 128, .tg_memory = 32 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_gu_swiglu_r4", .threads = 128, .reserved = 128, .tg_memory = 128 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_gu_swiglu_r8", .threads = 128, .reserved = 128, .tg_memory = 256 },
    .{ .name = "qwen4-native bf16 qwen4_bf16_gu_swiglu_r16", .threads = 128, .reserved = 128, .tg_memory = 512 },
    .{ .name = "qwen4-native bf16 qwen4_mtp_moe_down_combine", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_qsa_cache_write", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_qsa_merge_gated", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native bf16 qwen4_hc_writeback_norm", .threads = 256, .reserved = 256, .tg_memory = 32 },
    .{ .name = "qwen4-native bf16 qwen4_embed_broadcast", .threads = 256, .reserved = 256, .tg_memory = 0 },
};

const bf16_nax = [_]M{
    .{ .name = "qwen4-native nax bf16 qwen4_bf16_nax_gemm", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax bf16 qwen4_bf16_nax_gemm_sn", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax bf16 qwen4_hc_down_inject_nax", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax bf16 qwen4_bf16_gu_swiglu_nax", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax bf16 qwen4_hc_up_mix_nax", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
};

const gdn_fast = [_]M{
    .{ .name = "qwen4-native gdn-fast qwen4_gdn_step_split", .threads = 256, .reserved = 256, .tg_memory = 9472 },
    .{ .name = "qwen4-native gdn-fast qwen4_gdn_norm_gate", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native gdn-fast qwen4_gdn_norm_gate_b4", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native gdn-fast qwen4_gdn_step_r1_split", .threads = 512, .reserved = 512, .tg_memory = 592 },
    .{ .name = "qwen4-native gdn-fast qwen4_gdn_batch_r1_split", .threads = 512, .reserved = 512, .tg_memory = 592 },
    .{ .name = "qwen4-native gdn-fast qwen4_gdn_step_batch", .threads = 256, .reserved = 256, .tg_memory = 9472 },
};

const ple_batch = [_]M{
    .{ .name = "qwen4-native ple-batch qwen4_ple_conv_direct", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native ple-batch qwen4_ple_conv_batch", .threads = 256, .reserved = 256, .tg_memory = 0 },
};

const qsa_batch = [_]M{
    .{ .name = "qwen4-native qsa-batch qwen4_attn_prep_cache_batch", .threads = 256, .reserved = 256, .tg_memory = 1056 },
    .{ .name = "qwen4-native qsa-batch qwen4_attn_batch_p16", .threads = 256, .reserved = 256, .tg_memory = 17152 },
    .{ .name = "qwen4-native qsa-batch qwen4_attn_batch_h1", .threads = 256, .reserved = 256, .tg_memory = 8384 },
};

const gdn_nax = [_]M{
    .{ .name = "qwen4-native nax gdn qwen4_gdn_chunk_qkv", .threads = 128, .reserved = 128, .tg_memory = 64, .offline = false },
    .{ .name = "qwen4-native nax gdn qwen4_gdn_chunk_wy", .threads = 128, .reserved = 128, .tg_memory = 21248, .offline = false },
    .{ .name = "qwen4-native nax gdn qwen4_gdn_chunk_recur_nax", .threads = 128, .reserved = 128, .tg_memory = 13824, .offline = false },
};

const qsa_nax = [_]M{
    .{ .name = "qwen4-native nax qsa qwen4_qsa_flash_nax", .threads = 128, .reserved = 128, .tg_memory = 23296, .offline = false },
    .{ .name = "qwen4-native nax qsa qwen4_qsa_idx_scores_nax", .threads = 128, .reserved = 128, .tg_memory = 16384, .offline = false },
    .{ .name = "qwen4-native nax qsa qwen4_qsa_sparse_flash_nax", .threads = 128, .reserved = 128, .tg_memory = 4736, .offline = false },
};

const exl3_base = [_]M{
    .{ .name = "qwen4-native exl3 qwen4_moe_exl3_route", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native exl3 qwen4_moe_exl3_rot_gu_in", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native exl3 qwen4_moe_exl3_route_rot_gu_r1", .threads = 64, .reserved = 64, .tg_memory = 144 },
    .{ .name = "qwen4-native exl3 qwen4_moe_exl3_route_rot_gu_r1_512", .threads = 64, .reserved = 64, .tg_memory = 144 },
    .{ .name = "qwen4-native exl3 qwen4_moe_exl3_gu_matmul", .threads = 256, .reserved = 256, .tg_memory = 1024 },
    .{ .name = "qwen4-native exl3 qwen4_moe_exl3_swiglu_rot_in", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native exl3 qwen4_moe_exl3_down_matmul", .threads = 128, .reserved = 128, .tg_memory = 512 },
    .{ .name = "qwen4-native exl3 qwen4_moe_exl3_rot_out_combine", .threads = 256, .reserved = 256, .tg_memory = 4096 },
    .{ .name = "qwen4-native exl3-bucket qwen4_moe_exl3_bucket", .threads = 256, .reserved = 256, .tg_memory = 4160 },
    .{ .name = "qwen4-native exl3-bucket qwen4_moe_exl3_route_bucket", .threads = 256, .reserved = 256, .tg_memory = 6208 },
};

const exl3_nax = blk: {
    const cbs = [_][]const u8{ "mcg", "mul1", "mul1_8bpw", "mul1_2p5bpw" };
    const specs = [_]struct { op: []const u8, shape: []const u8, threads: u32, tg: u32 }{
        .{ .op = "gu", .shape = "m1", .threads = 256, .tg = 1024 },
        .{ .op = "gu", .shape = "m8", .threads = 256, .tg = 8192 },
        .{ .op = "gu", .shape = "m16", .threads = 256, .tg = 16384 },
        .{ .op = "gu", .shape = "p32", .threads = 128, .tg = 1280 },
        .{ .op = "gu", .shape = "p64", .threads = 128, .tg = 9216 },
        .{ .op = "down", .shape = "m1", .threads = 128, .tg = 512 },
        .{ .op = "down", .shape = "m8", .threads = 128, .tg = 4096 },
        .{ .op = "down", .shape = "m16", .threads = 128, .tg = 8192 },
        .{ .op = "down", .shape = "p32", .threads = 128, .tg = 1280 },
        .{ .op = "down", .shape = "p64", .threads = 128, .tg = 9216 },
    };
    var out: [cbs.len * specs.len]M = undefined;
    var at: usize = 0;
    for (cbs) |cb| for (specs) |s| {
        out[at] = .{
            .name = "qwen4-native nax exl3 qwen4_moe_exl3_nax_" ++ s.op ++ "_" ++ s.shape ++ "_" ++ cb,
            .threads = s.threads,
            .reserved = s.threads,
            .tg_memory = s.tg,
            .offline = false,
        };
        at += 1;
    };
    break :blk out;
};

const exl3_nax_fused = blk: {
    const cbs = [_][]const u8{ "mcg", "mul1", "mul1_8bpw", "mul1_2p5bpw" };
    const specs = [_]struct { shape: []const u8, tg: u32 }{
        .{ .shape = "p32", .tg = 8576 },
        .{ .shape = "p64", .tg = 17152 },
    };
    var out: [cbs.len * specs.len]M = undefined;
    var at: usize = 0;
    for (cbs) |cb| for (specs) |s| {
        out[at] = .{
            .name = "qwen4-native nax exl3 qwen4_moe_exl3_nax_gu_" ++ s.shape ++ "_" ++ cb ++ "_fused",
            .threads = 128,
            .reserved = 128,
            .tg_memory = s.tg,
            .offline = false,
        };
        at += 1;
    };
    break :blk out;
};

const exl3_nax_r1_fused = blk: {
    const cbs = [_][]const u8{ "mcg", "mul1", "mul1_8bpw" };
    const specs = [_]struct { op: []const u8, threads: u32, tg: u32 }{
        .{ .op = "gu_swiglu_m1", .threads = 256, .tg = 4112 },
        .{ .op = "down_comb_m1", .threads = 128, .tg = 4112 },
    };
    var out: [cbs.len * specs.len]M = undefined;
    var at: usize = 0;
    for (cbs) |cb| for (specs) |s| {
        out[at] = .{
            .name = "qwen4-native nax exl3 qwen4_moe_exl3_nax_" ++ s.op ++ "_" ++ cb,
            .threads = s.threads,
            .reserved = s.threads,
            .tg_memory = s.tg,
            .offline = false,
        };
        at += 1;
    };
    break :blk out;
};

const draw_argmax = [_]M{
    .{ .name = "qwen4-native draw qwen4_argmax_p1", .threads = 256, .reserved = 256, .tg_memory = 64 },
    .{ .name = "qwen4-native draw qwen4_argmax_p2", .threads = 32, .reserved = 32, .tg_memory = 0 },
};

const q8_proj = blk: {
    const RowSpec = struct { tag: []const u8, r: u32 };
    const all_rows = [_]RowSpec{
        .{ .tag = "1", .r = 1 }, .{ .tag = "2", .r = 2 }, .{ .tag = "3", .r = 3 },
        .{ .tag = "4", .r = 4 }, .{ .tag = "5", .r = 5 }, .{ .tag = "6", .r = 6 },
        .{ .tag = "7", .r = 7 }, .{ .tag = "8", .r = 8 }, .{ .tag = "16", .r = 16 },
    };
    const up_rows = [_][]const u8{ "4", "8", "16" };
    var out: [41]M = undefined;
    var at: usize = 0;
    out[at] = .{ .name = "qwen4-native q8 qwen4_q8_quant", .threads = 32, .reserved = 32, .tg_memory = 0 };
    at += 1;
    for (all_rows) |s| {
        out[at] = .{ .name = "qwen4-native q8 qwen4_q8_gemv_r" ++ s.tag, .threads = if (s.r == 1) 128 else 64, .reserved = 128, .tg_memory = 0 };
        at += 1;
    }
    for (all_rows) |s| {
        out[at] = .{ .name = "qwen4-native q8 qwen4_q8_ksplit_r" ++ s.tag, .threads = 128, .reserved = 128, .tg_memory = 16 * s.r };
        at += 1;
    }
    for (all_rows) |s| {
        out[at] = .{ .name = "qwen4-native q8 qwen4_q8_hc_down_r" ++ s.tag, .threads = 128, .reserved = 128, .tg_memory = 16 * s.r };
        at += 1;
    }
    for (all_rows) |s| {
        out[at] = .{ .name = "qwen4-native q8 qwen4_q8_gu_swiglu_r" ++ s.tag, .threads = 128, .reserved = 128, .tg_memory = 32 * s.r };
        at += 1;
    }
    out[at] = .{ .name = "qwen4-native q8 qwen4_q8_hc_up_r1", .threads = 128, .reserved = 128, .tg_memory = 0 };
    at += 1;
    for (up_rows) |tag| {
        out[at] = .{ .name = "qwen4-native q8 qwen4_q8_hc_up_r" ++ tag, .threads = 64, .reserved = 64, .tg_memory = 0 };
        at += 1;
    }
    if (at != out.len) @compileError("q8_proj record count mismatch");
    break :blk out;
};

const dflash2_nax = [_]M{
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_quant_q8", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_q8_gemv_r1", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_q8_gemv_r4", .threads = 64, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_q8_gemv_r8", .threads = 64, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_q8_ksplit_r1", .threads = 128, .reserved = 128, .tg_memory = 16 },
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_q8_ksplit_r4", .threads = 128, .reserved = 128, .tg_memory = 64 },
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_q8_ksplit_r8", .threads = 128, .reserved = 128, .tg_memory = 128 },
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_q8_head_topk", .threads = 256, .reserved = 256, .tg_memory = 7168 },
    .{ .name = "qwen4-native dflash2 q8 qwen4_df_topk_p2", .threads = 256, .reserved = 256, .tg_memory = 64 },
    .{ .name = "qwen4-native dflash2 q6 qwen4_df_bf16_to_f16", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native dflash2 q6 qwen4_df_quant_q6_nax", .threads = 32, .reserved = 32, .tg_memory = 192 },
    .{ .name = "qwen4-native dflash2 nax qwen4_df_q6_nax_head_topk", .threads = 128, .reserved = 128, .tg_memory = 3584, .offline = false },
};

const mtp_chain = [_]M{
    .{ .name = "qwen4-native mtp-chain qwen4_mtp_chain_route", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native mtp-chain qwen4_mtp_chain_gu_swiglu", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native mtp-chain qwen4_mtp_moe_down_combine", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native mtp-chain qwen4_mtp_embed_indirect", .threads = 256, .reserved = 256, .tg_memory = 64 },
};

const qsa_splitk = [_]M{
    .{ .name = "qwen4-native qsa-splitk qwen4_qsa_splitk_parts", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native qsa-splitk qwen4_qsa_splitk_merge", .threads = 256, .reserved = 256, .tg_memory = 0 },
};

const sf_moe = [_]M{
    .{ .name = "qwen4-native sf-moe q4_sf_plan", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_nvfp4_gu_decode", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_nvfp4_down_decode", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_nvfp4_gu_prefill", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_nvfp4_down_prefill", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_fp8_gu_decode", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_fp8_down_decode", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_fp8_gu_prefill", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_fp8_down_prefill", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native sf-moe q4_sf_combine", .threads = 256, .reserved = 256, .tg_memory = 0 },
};

const exl3_router_fused = [_]M{
    .{ .name = "qwen4-native exl3-router-fused qwen4_moe_exl3_fused_router_topk_r1", .threads = 256, .reserved = 256, .tg_memory = 5120 },
    .{ .name = "qwen4-native exl3-router-fused qwen4_moe_exl3_fused_router_topk_m", .threads = 256, .reserved = 256, .tg_memory = 5120 },
};

const lm_head_argmax_p2 = [_]M{
    .{ .name = "qwen4-native lm-head-argmax-p2 qwen4_lm_head_argmax_p2_m1", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native lm-head-argmax-p2 qwen4_lm_head_argmax_p2_join", .threads = 32, .reserved = 32, .tg_memory = 0 },
};

const hc_i8 = [_]M{
    .{ .name = "qwen4-native nax hc-i8 q4n_hpre_rinv_i8", .threads = 256, .reserved = 256, .tg_memory = 288, .offline = false },
    .{ .name = "qwen4-native nax hc-i8 q4n_wscale_i8", .threads = 256, .reserved = 256, .tg_memory = 64, .offline = false },
    .{ .name = "qwen4-native nax hc-i8 q4n_hdown_i8", .threads = 256, .reserved = 256, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax hc-i8 q4n_hdown_i8_inj", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax hc-i8 q4n_upscale_i8", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax hc-i8 q4n_act_q8", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax hc-i8 q4n_hmix_i8", .threads = 128, .reserved = 128, .tg_memory = 3328, .offline = false },
};

const exl3_i8 = [_]M{
    .{ .name = "qwen4-native nax exl3-i8 q4i_decode_w8", .threads = 256, .reserved = 256, .tg_memory = 0, .offline = false },
    .{ .name = "qwen4-native nax exl3-i8 q4i_rot_quant", .threads = 256, .reserved = 256, .tg_memory = 64, .offline = false },
    .{ .name = "qwen4-native nax exl3-i8 q4i_mm64", .threads = 128, .reserved = 128, .tg_memory = 16384, .offline = false },
    .{ .name = "qwen4-native nax exl3-i8 q4im_rot_gu_i8", .threads = 128, .reserved = 128, .tg_memory = 64, .offline = false },
    .{ .name = "qwen4-native nax exl3-i8 q4im_gu_i8_mul1", .threads = 128, .reserved = 128, .tg_memory = 8192, .offline = false },
    .{ .name = "qwen4-native nax exl3-i8 q4im_gu_i8_mul1_8bpw", .threads = 128, .reserved = 128, .tg_memory = 8192, .offline = false },
    .{ .name = "qwen4-native nax exl3-i8 q4im_swiglu_i8", .threads = 128, .reserved = 128, .tg_memory = 32, .offline = false },
    .{ .name = "qwen4-native nax exl3-i8 q4im_down_i8_mul1", .threads = 128, .reserved = 128, .tg_memory = 8192, .offline = false },
    .{ .name = "qwen4-native nax exl3-i8 q4im_down_i8_mul1_8bpw", .threads = 128, .reserved = 128, .tg_memory = 8192, .offline = false },
};

const copy_cache = [_]M{
    .{ .name = "qwen4-native qsa-cache qwen4_qsa_cache_write_u16", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native copy-cols qwen4_copy_cols_u16", .threads = 256, .reserved = 256, .tg_memory = 0 },
};

pub const metal = bf16_proj ++ bf16_nax ++ gdn_fast ++ ple_batch ++ qsa_batch ++ gdn_nax ++ qsa_nax ++ exl3_base ++ exl3_nax ++ exl3_nax_fused ++ exl3_nax_r1_fused ++ draw_argmax ++ q8_proj ++ dflash2_nax ++ mtp_chain ++ qsa_splitk ++ sf_moe ++ exl3_router_fused ++ lm_head_argmax_p2 ++ hc_i8 ++ exl3_i8 ++ copy_cache;

test "Qwen4 Metal 4 fast/NAX records: each record is registered once and fits M1-M5 declarations" {
    for (metal) |record| {
        var found: usize = 0;
        for (registry.all_metal) |active| if (std.mem.eql(u8, active.name, record.name)) {
            try std.testing.expectEqualDeep(record, active);
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &.{record}, true));
    }
}
