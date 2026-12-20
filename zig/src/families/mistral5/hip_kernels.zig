//! Mistral 5 HIP gfx1201 module and kernel handle loader (61+ kernels across 6 .hsaco objects).
const std = @import("std");
const hip_api = @import("hip_api.zig");
const w14_mod = @import("hip_kernels_w14.zig");
const w15_mod = @import("hip_kernels_w15.zig");
const w16_mod = @import("hip_kernels_w16.zig");
const w17_mod = @import("hip_kernels_w17.zig");
const w18_mod = @import("hip_kernels_w18.zig");
const Hip = hip_api.Hip;
const HipModule = hip_api.HipModule;
const HipFunction = hip_api.HipFunction;

pub const HipKernels = struct {
    mod_ops: HipModule = null,
    mod_gemm: HipModule = null,
    mod_gdp: HipModule = null,
    mod_mqa: HipModule = null,
    mod_exl3: HipModule = null,
    mod_exl3_mul24: HipModule = null,
    mod_wave2: HipModule = null,
    mod_wave3: HipModule = null,
    mod_wave4_dec: HipModule = null,
    mod_wave4_pre: HipModule = null,
    mod_wave5_dec: HipModule = null,
    mod_wave5_pre: HipModule = null,
    mod_wave6_dec: HipModule = null,
    mod_wave6_pre_gemm: HipModule = null,
    mod_wave6_pre_gdp: HipModule = null,
    mod_wave7_dec: HipModule = null,
    mod_wave7_pre: HipModule = null,
    mod_wave8_dec: HipModule = null,
    mod_wave8_pre: HipModule = null,
    mod_wave9_dec: HipModule = null,
    mod_wave9_pre: HipModule = null,
    mod_wave10_dec: HipModule = null,
    mod_wave10_pre: HipModule = null,
    mod_wave10_bat: HipModule = null,
    mod_wave11_dec: HipModule = null,
    mod_wave11_pre: HipModule = null,
    mod_wave12_dec: HipModule = null,
    mod_wave12_p2p: HipModule = null,
    mod_wave13_wmma: HipModule = null,

    embed_init_indirect: HipFunction = null,
    embed_init_rows: HipFunction = null,
    embed_init_q8_indirect: HipFunction = null,
    embed_init_q8_rows: HipFunction = null,
    embed_lookup_q8: HipFunction = null,
    embed_init_i8w32_indirect: HipFunction = null,
    embed_init_i8w32_rows: HipFunction = null,
    embed_lookup_i8w32: HipFunction = null,
    wide_read_rms_norm: HipFunction = null,
    wide_write: HipFunction = null,
    rms_norm: HipFunction = null,
    layer_norm: HipFunction = null,
    clamped_relu2: HipFunction = null,
    concat2_bf16: HipFunction = null,
    add_bf16: HipFunction = null,
    add_bf16_col_slice: HipFunction = null,
    argmax_f32: HipFunction = null,
    argmax_f32_pair: HipFunction = null,
    argmax_bf16: HipFunction = null,
    reduce_f32_to_bf16: HipFunction = null,
    reduce_f32_to_f32: HipFunction = null,
    shm_allreduce_bf16: HipFunction = null,
    topk_f32: HipFunction = null,

    quantize_bf16_to_fp8: HipFunction = null,
    fp8_gemv: HipFunction = null,
    fp8_gemv_f32out: HipFunction = null,
    bf16_gemv: HipFunction = null,
    bf16_gemv_f32out: HipFunction = null,
    i8w32_gemv: HipFunction = null,
    i8w32_gemv_f32out: HipFunction = null,
    router_topk: HipFunction = null,
    mxfp4_moe_w1_relu2: HipFunction = null,
    mxfp4_moe_w2_accum: HipFunction = null,

    gdp_conv1d_silu: HipFunction = null,
    gdp_conv1d_silu_rows: HipFunction = null,
    gdp_conv1d_silu_rows_snap: HipFunction = null,
    gdp_log_decay: HipFunction = null,
    gdp_decode: HipFunction = null,
    gdp_prefill_chunk: HipFunction = null,
    gdp_rollback: HipFunction = null,
    gdp_gated_rms_norm: HipFunction = null,

    kv_write_fp8_indirect: HipFunction = null,
    kv_write_fp8_rows: HipFunction = null,
    kv_write_block_fp8: HipFunction = null,
    dsa_indexer_topk: HipFunction = null,
    sparse_mqa_decode_fp8_indirect: HipFunction = null,
    sparse_mqa_decode_compact_fp8: HipFunction = null,
    sparse_mqa_prefill_fp8_rows: HipFunction = null,

    exl3_rot_in: HipFunction = null,
    exl3_rot_quant_i8: HipFunction = null,
    exl3_dense_dot2: HipFunction = null,
    exl3_dense_dot2_split: HipFunction = null,
    exl3_dense_i8_wmma: HipFunction = null,
    exl3_moe_rot_in: HipFunction = null,
    exl3_moe_w1_relu2: HipFunction = null,
    exl3_moe_w2_accum: HipFunction = null,
    exl3_moe_w2_split: HipFunction = null,
    exl3_mul24_dense_dot2: HipFunction = null,
    exl3_mul24_dense_dot2_split: HipFunction = null,
    exl3_mul24_dense_i8_wmma: HipFunction = null,
    exl3_mul24_moe_w1_relu2: HipFunction = null,
    exl3_mul24_moe_w2_accum: HipFunction = null,
    exl3_mul24_moe_w2_split: HipFunction = null,

    exl3_mul24_dense_dot2_mr: HipFunction = null,
    exl3_moe_rot_slots: HipFunction = null,
    exl3_mul24_moe_w2_prerot_split: HipFunction = null,
    i8w32_gemv_mr_f32out: HipFunction = null,
    bf16_gemv_mr: HipFunction = null,
    bf16_gemv_mr_f32out: HipFunction = null,
    gdp_decode_vsplit: HipFunction = null,
    gdp_prefill_vsplit: HipFunction = null,
    router_topk_fast: HipFunction = null,
    shm_allreduce_bf16_v4: HipFunction = null,

    exl3_mul24_dense_dot2_k12: HipFunction = null,
    exl3_mul24_dense_dot2_mr4_k12: HipFunction = null,
    exl3_mul24_moe_w1_relu2_k6: HipFunction = null,
    exl3_mul24_moe_w2_prerot_split_k7: HipFunction = null,
    shm_allreduce_bf16_graph: HipFunction = null,
    kv_write_fp8_rows_ind: HipFunction = null,
    dsa_indexer_topk_rows_ind: HipFunction = null,
    sparse_mqa_prefill_fp8_rows_ind: HipFunction = null,
    bf16_gemv_mr_split: HipFunction = null,

    exl3_mul24_dense_fast_k12: HipFunction = null,
    exl3_mul24_dense_r1_k12: HipFunction = null,
    exl3_mul24_dense_r4_k12: HipFunction = null,
    bf16_gemv_mr_fast: HipFunction = null,
    bf16_gemv_mr_f32out_fast: HipFunction = null,
    bf16_gemv_mr_split_fast: HipFunction = null,
    exl3_mul24_moe_w1_fast_k6: HipFunction = null,
    exl3_mul24_moe_w2_fast_k7: HipFunction = null,
    wide_read_rms_norm_fast: HipFunction = null,
    shm_allreduce_bf16_pair_graph: HipFunction = null,
    shm_ar_wres_write_read_norm_graph: HipFunction = null,
    argmax_f32_stage1: HipFunction = null,
    argmax_f32_stage2: HipFunction = null,

    exl3_mul24_dense_i8_wmma_k12: HipFunction = null,
    moe_bucket_sort: HipFunction = null,
    exl3_moe_rot_quant_i8: HipFunction = null,
    exl3_mul24_moe_w1_i8_wmma_k6: HipFunction = null,
    exl3_mul24_moe_w2_i8_wmma_k7: HipFunction = null,
    sparse_mqa_prefill_fp8_fast: HipFunction = null,
    sparse_mqa_prefill_fp8_fast_ind: HipFunction = null,
    dsa_indexer_topk_fast: HipFunction = null,
    bf16_gemm_wmma: HipFunction = null,
    gdp_prefill_vsplit8: HipFunction = null,

    dsa_indexer_scores_wmma: HipFunction = null,
    dsa_indexer_topk_from_scores: HipFunction = null,
    gdp_prefill_wy_wmma: HipFunction = null,
    sparse_mqa_prefill_fp8_v2: HipFunction = null,
    topk_f32_stage1: HipFunction = null,
    topk_f32_stage2: HipFunction = null,
    gdp_rollback_all: HipFunction = null,
    embed_lookup_i8w32_ind: HipFunction = null,
    gdp_conv1d_silu_batch: HipFunction = null,
    gdp_decode_vsplit_batch: HipFunction = null,
    mqa_kv_write_batch: HipFunction = null,
    sparse_mqa_decode_batch: HipFunction = null,

    exl3_mul24_dense_i8_wmma_k12_v2: HipFunction = null,
    exl3_mul24_moe_w1_i8_wmma_k6_v2: HipFunction = null,
    exl3_mul24_moe_w2_i8_wmma_k7_v2: HipFunction = null,
    bf16_to_fp8_pack: HipFunction = null,
    fp8_peer_add_bf16: HipFunction = null,
    gdp_conv1d_silu_rows_2d: HipFunction = null,
    gdp_conv1d_state_tail: HipFunction = null,
    gdp_wy_prep: HipFunction = null,
    gdp_wy_scan: HipFunction = null,
    gdp_wy_out: HipFunction = null,
    exl3_mul24_dense_r1_k12_sk: HipFunction = null,
    exl3_mul24_dense_r4_k12_sk: HipFunction = null,
    shm_ar_wres_m4_graph: HipFunction = null,
    shm_ar_pair_wres_graph: HipFunction = null,
    i8w32_gemv_mr_f32out_v2: HipFunction = null,
    mtp_embed_norm_concat: HipFunction = null,

    exl3_rot_in_multi4: HipFunction = null,
    exl3_mul24_dense_multi4_r1_k12: HipFunction = null,
    exl3_mul24_dense_multi4_r8_k12: HipFunction = null,
    exl3_mul24_dense_r8_k12_sk: HipFunction = null,
    i8w32_gemv_mr_f32out_v3: HipFunction = null,
    dsa_indexer_topk_batch_ind: HipFunction = null,
    sparse_mqa_prefill_fp8_v3: HipFunction = null,
    gdp_wy_prep_v2: HipFunction = null,
    gdp_wy_scan_v2: HipFunction = null,
    bf16_to_fp8_pack_pair: HipFunction = null,
    fp8_peer_add_wide_write: HipFunction = null,
    fp8_peer_add_pair_wide_write: HipFunction = null,
    exl3_mul24_moe_w2_i8_wmma_k7_v3: HipFunction = null,

    sparse_mqa_prefill_fp8_wmma: HipFunction = null,
    exl3_mul24_dequant_k12_i8: HipFunction = null,
    i8_wmma_gemm_k12_epi: HipFunction = null,
    exl3_mul24_moe_w2_i8_wmma_k7_v4: HipFunction = null,
    gdp_wy_prep_v3: HipFunction = null,
    gdp_wy_scan_v3: HipFunction = null,
    gdp_decay_beta_fused: HipFunction = null,
    gdp_conv1d_silu_rows_snap_qkv: HipFunction = null,
    sparse_mqa_fast_ind_v3: HipFunction = null,
    exl3_mul24_moe_w1_rot_k6: HipFunction = null,
    exl3_mul24_moe_w1_rot_k6_grp: HipFunction = null,
    exl3_mul24_moe_w2_k7_grp: HipFunction = null,

    w9_dense_r4_k12_sk: HipFunction = null,
    w9_dense_multi4_r4_k12_sk: HipFunction = null,
    w9_dense_m16_i8_wmma_k12_sk: HipFunction = null,
    w9_moe_w1_rot_k6_nt: HipFunction = null,
    w9_moe_w2_fast_k7_nt: HipFunction = null,
    w9_bf16_gemv_nt: HipFunction = null,
    w9_bf16_gemv_nt_f32out: HipFunction = null,
    w9_reduce_f32_to_bf16: HipFunction = null,
    w9_reduce_f32_to_f32: HipFunction = null,
    w9_shm_ar_wres: HipFunction = null,
    w9_shm_ar_pair_wres: HipFunction = null,
    w9_topk_f32_fast_stage1: HipFunction = null,
    w9_topk_f32_fast_stage2: HipFunction = null,

    w9_dsa_indexer_scores_wmma_bf16out: HipFunction = null,
    w9_dsa_indexer_topk_bf16: HipFunction = null,
    w9_sparse_mqa_prefill_fp8_wmma_8h: HipFunction = null,
    w9_moe_w1_i8_wmma_k6: HipFunction = null,
    w9_moe_w2_i8_wmma_k7: HipFunction = null,
    w9_moe_rot_quant_i8: HipFunction = null,
    w9_gdp_prefill_wave32: HipFunction = null,
    w9_gdp_conv1d_silu_rows_par: HipFunction = null,
    w9_gdp_conv1d_state_update: HipFunction = null,
    w9_dense_i8_wmma_k12: HipFunction = null,
    w9_embed_lookup_i8w32_rows: HipFunction = null,

    w10_p2p_ar_wres: HipFunction = null,
    w10_p2p_ar_pair_wres: HipFunction = null,
    w10_p2p_ar_bf16: HipFunction = null,
    w10_p2p_ar_bf16_pair: HipFunction = null,
    w10_dense_multi4_r1_sk: HipFunction = null,
    w10_dense_multi4_r4_sk: HipFunction = null,
    w10_topk64_stage1: HipFunction = null,
    w10_topk64_stage2: HipFunction = null,
    w10_i8_wmma_gemm_k12_epi: HipFunction = null,
    w10_moe_w1_i8_wmma_k6: HipFunction = null,
    w10_moe_w2_i8_wmma_k7: HipFunction = null,
    w10_gdp_wy_prep: HipFunction = null,
    w10_gdp_wy_scan: HipFunction = null,
    w10_dsa_indexer_scores_wmma_bf16out: HipFunction = null,
    w10_gdp_conv1d_batch_snap: HipFunction = null,
    w10_gdp_prefill_batch_snap_w32: HipFunction = null,
    w10_gdp_rollback_batch: HipFunction = null,
    w10_gdp_rollback_single_ring: HipFunction = null,
    w10_bf16_rows_ptrs: HipFunction = null,
    w38_batch_stage_pre: HipFunction = null,
    w38_batch_chain_to_verify: HipFunction = null,

    w11_moe_w1_rot_k6_grp_nt: HipFunction = null,
    w11_moe_w2_k7_grp_nt: HipFunction = null,
    w11_i8w32_gemv_mr_nt: HipFunction = null,
    w11_fp8_peer_add_wres_read_norm: HipFunction = null,
    w11_bf16_gemm_wmma: HipFunction = null,
    w12_moe_bucket_sort_small: HipFunction = null,
    w12_reduce_f32_to_bf16_masked: HipFunction = null,
    w12_p2p_ar_wres_m16: HipFunction = null,
    w12_p2p_ar_pair_wres_m16: HipFunction = null,
    w12_dense_multi4_r8_sk: HipFunction = null,
    w13_dense_r16_fp16_wmma_k12_sk: HipFunction = null,
    w13_dense_multi4_r16_fp16_wmma_k12_sk: HipFunction = null,
    w14: w14_mod.W14Kernels = .{},
    w15: w15_mod.W15Kernels = .{},
    w16: w16_mod.W16Kernels = .{},
    w17: w17_mod.W17Kernels = .{},
    w18: w18_mod.W18Kernels = .{},

    pub fn loadFromDir(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8) !HipKernels {
        var k: HipKernels = .{};
        errdefer k.unload(h);

        k.mod_ops = try loadHsacoFile(io, a, h, dir, "mistral5_ops.hsaco");
        k.embed_init_indirect = try h.getFn(k.mod_ops, "tf_ml5_embed_init_indirect");
        k.embed_init_rows = try h.getFn(k.mod_ops, "tf_ml5_embed_init_rows");
        k.embed_init_q8_indirect = try h.getFn(k.mod_ops, "tf_ml5_embed_init_q8_indirect");
        k.embed_init_q8_rows = try h.getFn(k.mod_ops, "tf_ml5_embed_init_q8_rows");
        k.embed_lookup_q8 = try h.getFn(k.mod_ops, "tf_ml5_embed_lookup_q8");
        k.embed_init_i8w32_indirect = try h.getFn(k.mod_ops, "tf_ml5_embed_init_i8w32_indirect");
        k.embed_init_i8w32_rows = try h.getFn(k.mod_ops, "tf_ml5_embed_init_i8w32_rows");
        k.embed_lookup_i8w32 = try h.getFn(k.mod_ops, "tf_ml5_embed_lookup_i8w32");
        k.wide_read_rms_norm = try h.getFn(k.mod_ops, "tf_ml5_wide_read_rms_norm");
        k.wide_write = try h.getFn(k.mod_ops, "tf_ml5_wide_write");
        k.rms_norm = try h.getFn(k.mod_ops, "tf_ml5_rms_norm");
        k.layer_norm = try h.getFn(k.mod_ops, "tf_ml5_layer_norm");
        k.clamped_relu2 = try h.getFn(k.mod_ops, "tf_ml5_clamped_relu2");
        k.concat2_bf16 = try h.getFn(k.mod_ops, "tf_ml5_concat2_bf16");
        k.add_bf16 = try h.getFn(k.mod_ops, "tf_ml5_add_bf16");
        k.add_bf16_col_slice = try h.getFn(k.mod_ops, "tf_ml5_add_bf16_col_slice");
        k.argmax_f32 = try h.getFn(k.mod_ops, "tf_ml5_argmax_f32");
        k.argmax_f32_pair = try h.getFn(k.mod_ops, "tf_ml5_argmax_f32_pair");
        k.argmax_bf16 = try h.getFn(k.mod_ops, "tf_ml5_argmax_bf16");
        k.reduce_f32_to_bf16 = try h.getFn(k.mod_ops, "tf_ml5_reduce_f32_to_bf16");
        k.reduce_f32_to_f32 = try h.getFn(k.mod_ops, "tf_ml5_reduce_f32_to_f32");
        k.shm_allreduce_bf16 = try h.getFn(k.mod_ops, "tf_ml5_shm_allreduce_bf16");
        k.topk_f32 = try h.getFn(k.mod_ops, "tf_ml5_topk_f32");

        k.mod_gemm = try loadHsacoFile(io, a, h, dir, "mistral5_gemm_moe.hsaco");
        k.quantize_bf16_to_fp8 = try h.getFn(k.mod_gemm, "tf_ml5_quantize_bf16_to_fp8");
        k.fp8_gemv = try h.getFn(k.mod_gemm, "tf_ml5_fp8_gemv");
        k.fp8_gemv_f32out = try h.getFn(k.mod_gemm, "tf_ml5_fp8_gemv_f32out");
        k.bf16_gemv = try h.getFn(k.mod_gemm, "tf_ml5_bf16_gemv");
        k.bf16_gemv_f32out = try h.getFn(k.mod_gemm, "tf_ml5_bf16_gemv_f32out");
        k.i8w32_gemv = try h.getFn(k.mod_gemm, "tf_ml5_i8w32_gemv");
        k.i8w32_gemv_f32out = try h.getFn(k.mod_gemm, "tf_ml5_i8w32_gemv_f32out");
        k.router_topk = try h.getFn(k.mod_gemm, "tf_ml5_router_topk");
        k.mxfp4_moe_w1_relu2 = try h.getFn(k.mod_gemm, "tf_ml5_mxfp4_moe_w1_relu2");
        k.mxfp4_moe_w2_accum = try h.getFn(k.mod_gemm, "tf_ml5_mxfp4_moe_w2_accum");

        k.mod_gdp = try loadHsacoFile(io, a, h, dir, "mistral5_gdp.hsaco");
        k.gdp_conv1d_silu = try h.getFn(k.mod_gdp, "tf_ml5_gdp_conv1d_silu");
        k.gdp_conv1d_silu_rows = try h.getFn(k.mod_gdp, "tf_ml5_gdp_conv1d_silu_rows");
        k.gdp_conv1d_silu_rows_snap = try h.getFn(k.mod_gdp, "tf_ml5_gdp_conv1d_silu_rows_snap");
        k.gdp_log_decay = try h.getFn(k.mod_gdp, "tf_ml5_gdp_log_decay");
        k.gdp_decode = try h.getFn(k.mod_gdp, "tf_ml5_gdp_decode");
        k.gdp_prefill_chunk = try h.getFn(k.mod_gdp, "tf_ml5_gdp_prefill_chunk");
        k.gdp_rollback = try h.getFn(k.mod_gdp, "tf_ml5_gdp_rollback");
        k.gdp_gated_rms_norm = try h.getFn(k.mod_gdp, "tf_ml5_gdp_gated_rms_norm");

        k.mod_mqa = try loadHsacoFile(io, a, h, dir, "mistral5_mqa.hsaco");
        k.kv_write_fp8_indirect = try h.getFn(k.mod_mqa, "tf_ml5_kv_write_fp8_indirect");
        k.kv_write_fp8_rows = try h.getFn(k.mod_mqa, "tf_ml5_kv_write_fp8_rows");
        k.kv_write_block_fp8 = try h.getFn(k.mod_mqa, "tf_ml5_kv_write_block_fp8");
        k.dsa_indexer_topk = try h.getFn(k.mod_mqa, "tf_ml5_dsa_indexer_topk");
        k.sparse_mqa_decode_fp8_indirect = try h.getFn(k.mod_mqa, "tf_ml5_sparse_mqa_decode_fp8_indirect");
        k.sparse_mqa_decode_compact_fp8 = try h.getFn(k.mod_mqa, "tf_ml5_sparse_mqa_decode_compact_fp8");
        k.sparse_mqa_prefill_fp8_rows = try h.getFn(k.mod_mqa, "tf_ml5_sparse_mqa_prefill_fp8_rows");

        k.mod_exl3 = try loadHsacoFile(io, a, h, dir, "mistral5_exl3.hsaco");
        k.exl3_rot_in = try h.getFn(k.mod_exl3, "tf_ml5_exl3_rot_in");
        k.exl3_rot_quant_i8 = try h.getFn(k.mod_exl3, "tf_ml5_exl3_rot_quant_i8");
        k.exl3_dense_dot2 = try h.getFn(k.mod_exl3, "tf_ml5_exl3_dense_dot2");
        k.exl3_dense_dot2_split = try h.getFn(k.mod_exl3, "tf_ml5_exl3_dense_dot2_split");
        k.exl3_dense_i8_wmma = try h.getFn(k.mod_exl3, "tf_ml5_exl3_dense_i8_wmma");
        k.exl3_moe_rot_in = try h.getFn(k.mod_exl3, "tf_ml5_exl3_moe_rot_in");
        k.exl3_moe_w1_relu2 = try h.getFn(k.mod_exl3, "tf_ml5_exl3_moe_w1_relu2");
        k.exl3_moe_w2_accum = try h.getFn(k.mod_exl3, "tf_ml5_exl3_moe_w2_accum");
        k.exl3_moe_w2_split = try h.getFn(k.mod_exl3, "tf_ml5_exl3_moe_w2_split");

        k.mod_exl3_mul24 = try loadHsacoFile(io, a, h, dir, "mistral5_exl3_mul24.hsaco");
        k.exl3_mul24_dense_dot2 = try h.getFn(k.mod_exl3_mul24, "tf_ml5_exl3_mul24_dense_dot2");
        k.exl3_mul24_dense_dot2_split = try h.getFn(k.mod_exl3_mul24, "tf_ml5_exl3_mul24_dense_dot2_split");
        k.exl3_mul24_dense_i8_wmma = try h.getFn(k.mod_exl3_mul24, "tf_ml5_exl3_mul24_dense_i8_wmma");
        k.exl3_mul24_moe_w1_relu2 = try h.getFn(k.mod_exl3_mul24, "tf_ml5_exl3_mul24_moe_w1_relu2");
        k.exl3_mul24_moe_w2_accum = try h.getFn(k.mod_exl3_mul24, "tf_ml5_exl3_mul24_moe_w2_accum");
        k.exl3_mul24_moe_w2_split = try h.getFn(k.mod_exl3_mul24, "tf_ml5_exl3_mul24_moe_w2_split");

        k.mod_wave2 = try loadHsacoFile(io, a, h, dir, "mistral5_wave2.hsaco");
        k.exl3_mul24_dense_dot2_mr = try h.getFn(k.mod_wave2, "tf_ml5_exl3_mul24_dense_dot2_mr");
        k.exl3_moe_rot_slots = try h.getFn(k.mod_wave2, "tf_ml5_exl3_moe_rot_slots");
        k.exl3_mul24_moe_w2_prerot_split = try h.getFn(k.mod_wave2, "tf_ml5_exl3_mul24_moe_w2_prerot_split");
        k.i8w32_gemv_mr_f32out = try h.getFn(k.mod_wave2, "tf_ml5_i8w32_gemv_mr_f32out");
        k.bf16_gemv_mr = try h.getFn(k.mod_wave2, "tf_ml5_bf16_gemv_mr");
        k.bf16_gemv_mr_f32out = try h.getFn(k.mod_wave2, "tf_ml5_bf16_gemv_mr_f32out");
        k.gdp_decode_vsplit = try h.getFn(k.mod_wave2, "tf_ml5_gdp_decode_vsplit");
        k.gdp_prefill_vsplit = try h.getFn(k.mod_wave2, "tf_ml5_gdp_prefill_vsplit");
        k.router_topk_fast = try h.getFn(k.mod_wave2, "tf_ml5_router_topk_fast");
        k.shm_allreduce_bf16_v4 = try h.getFn(k.mod_wave2, "tf_ml5_shm_allreduce_bf16_v4");

        k.mod_wave3 = try loadHsacoFile(io, a, h, dir, "mistral5_wave3.hsaco");
        k.exl3_mul24_dense_dot2_k12 = try h.getFn(k.mod_wave3, "tf_ml5_exl3_mul24_dense_dot2_k12");
        k.exl3_mul24_dense_dot2_mr4_k12 = try h.getFn(k.mod_wave3, "tf_ml5_exl3_mul24_dense_dot2_mr4_k12");
        k.exl3_mul24_moe_w1_relu2_k6 = try h.getFn(k.mod_wave3, "tf_ml5_exl3_mul24_moe_w1_relu2_k6");
        k.exl3_mul24_moe_w2_prerot_split_k7 = try h.getFn(k.mod_wave3, "tf_ml5_exl3_mul24_moe_w2_prerot_split_k7");
        k.shm_allreduce_bf16_graph = try h.getFn(k.mod_wave3, "tf_ml5_shm_allreduce_bf16_graph");
        k.kv_write_fp8_rows_ind = try h.getFn(k.mod_wave3, "tf_ml5_kv_write_fp8_rows_ind");
        k.dsa_indexer_topk_rows_ind = try h.getFn(k.mod_wave3, "tf_ml5_dsa_indexer_topk_rows_ind");
        k.sparse_mqa_prefill_fp8_rows_ind = try h.getFn(k.mod_wave3, "tf_ml5_sparse_mqa_prefill_fp8_rows_ind");
        k.bf16_gemv_mr_split = try h.getFn(k.mod_wave3, "tf_ml5_bf16_gemv_mr_split");

        k.mod_wave4_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave4_decode.hsaco");
        k.exl3_mul24_dense_fast_k12 = try h.getFn(k.mod_wave4_dec, "tf_ml5_exl3_mul24_dense_fast_k12");
        k.exl3_mul24_dense_r1_k12 = try h.getFn(k.mod_wave4_dec, "tf_ml5_exl3_mul24_dense_r1_k12");
        k.exl3_mul24_dense_r4_k12 = try h.getFn(k.mod_wave4_dec, "tf_ml5_exl3_mul24_dense_r4_k12");
        k.bf16_gemv_mr_fast = try h.getFn(k.mod_wave4_dec, "tf_ml5_bf16_gemv_mr_fast");
        k.bf16_gemv_mr_f32out_fast = try h.getFn(k.mod_wave4_dec, "tf_ml5_bf16_gemv_mr_f32out_fast");
        k.bf16_gemv_mr_split_fast = try h.getFn(k.mod_wave4_dec, "tf_ml5_bf16_gemv_mr_split_fast");
        k.exl3_mul24_moe_w1_fast_k6 = try h.getFn(k.mod_wave4_dec, "tf_ml5_exl3_mul24_moe_w1_fast_k6");
        k.exl3_mul24_moe_w2_fast_k7 = try h.getFn(k.mod_wave4_dec, "tf_ml5_exl3_mul24_moe_w2_fast_k7");
        k.wide_read_rms_norm_fast = try h.getFn(k.mod_wave4_dec, "tf_ml5_wide_read_rms_norm_fast");
        k.shm_allreduce_bf16_pair_graph = try h.getFn(k.mod_wave4_dec, "tf_ml5_shm_allreduce_bf16_pair_graph");
        k.shm_ar_wres_write_read_norm_graph = try h.getFn(k.mod_wave4_dec, "tf_ml5_shm_ar_wres_write_read_norm_graph");
        k.argmax_f32_stage1 = try h.getFn(k.mod_wave4_dec, "tf_ml5_argmax_f32_stage1");
        k.argmax_f32_stage2 = try h.getFn(k.mod_wave4_dec, "tf_ml5_argmax_f32_stage2");

        k.mod_wave4_pre = try loadHsacoFile(io, a, h, dir, "mistral5_wave4_prefill.hsaco");
        k.exl3_mul24_dense_i8_wmma_k12 = try h.getFn(k.mod_wave4_pre, "tf_ml5_exl3_mul24_dense_i8_wmma_k12");
        k.moe_bucket_sort = try h.getFn(k.mod_wave4_pre, "tf_ml5_moe_bucket_sort");
        k.exl3_moe_rot_quant_i8 = try h.getFn(k.mod_wave4_pre, "tf_ml5_exl3_moe_rot_quant_i8");
        k.exl3_mul24_moe_w1_i8_wmma_k6 = try h.getFn(k.mod_wave4_pre, "tf_ml5_exl3_mul24_moe_w1_i8_wmma_k6");
        k.exl3_mul24_moe_w2_i8_wmma_k7 = try h.getFn(k.mod_wave4_pre, "tf_ml5_exl3_mul24_moe_w2_i8_wmma_k7");
        k.sparse_mqa_prefill_fp8_fast = try h.getFn(k.mod_wave4_pre, "tf_ml5_sparse_mqa_prefill_fp8_fast");
        k.sparse_mqa_prefill_fp8_fast_ind = try h.getFn(k.mod_wave4_pre, "tf_ml5_sparse_mqa_prefill_fp8_fast_ind");
        k.dsa_indexer_topk_fast = try h.getFn(k.mod_wave4_pre, "tf_ml5_dsa_indexer_topk_fast");
        k.bf16_gemm_wmma = try h.getFn(k.mod_wave4_pre, "tf_ml5_bf16_gemm_wmma");
        k.gdp_prefill_vsplit8 = try h.getFn(k.mod_wave4_pre, "tf_ml5_gdp_prefill_vsplit8");

        k.mod_wave5_pre = try loadHsacoFile(io, a, h, dir, "mistral5_wave5_prefill.hsaco");
        k.dsa_indexer_scores_wmma = try h.getFn(k.mod_wave5_pre, "tf_ml5_dsa_indexer_scores_wmma");
        k.dsa_indexer_topk_from_scores = try h.getFn(k.mod_wave5_pre, "tf_ml5_dsa_indexer_topk_from_scores");
        k.gdp_prefill_wy_wmma = try h.getFn(k.mod_wave5_pre, "tf_ml5_gdp_prefill_wy_wmma");
        k.sparse_mqa_prefill_fp8_v2 = try h.getFn(k.mod_wave5_pre, "tf_ml5_sparse_mqa_prefill_fp8_v2");

        k.mod_wave5_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave5_decode.hsaco");
        k.topk_f32_stage1 = try h.getFn(k.mod_wave5_dec, "tf_ml5_topk_f32_stage1");
        k.topk_f32_stage2 = try h.getFn(k.mod_wave5_dec, "tf_ml5_topk_f32_stage2");
        k.gdp_rollback_all = try h.getFn(k.mod_wave5_dec, "tf_ml5_gdp_rollback_all");
        k.embed_lookup_i8w32_ind = try h.getFn(k.mod_wave5_dec, "tf_ml5_embed_lookup_i8w32_ind");
        k.gdp_conv1d_silu_batch = try h.getFn(k.mod_wave5_dec, "tf_ml5_gdp_conv1d_silu_batch");
        k.gdp_decode_vsplit_batch = try h.getFn(k.mod_wave5_dec, "tf_ml5_gdp_decode_vsplit_batch");
        k.mqa_kv_write_batch = try h.getFn(k.mod_wave5_dec, "tf_ml5_mqa_kv_write_batch");
        k.sparse_mqa_decode_batch = try h.getFn(k.mod_wave5_dec, "tf_ml5_sparse_mqa_decode_batch");

        k.mod_wave6_pre_gemm = try loadHsacoFile(io, a, h, dir, "mistral5_wave6_prefill_gemm.hsaco");
        k.exl3_mul24_dense_i8_wmma_k12_v2 = try h.getFn(k.mod_wave6_pre_gemm, "tf_ml5_exl3_mul24_dense_i8_wmma_k12_v2");
        k.exl3_mul24_moe_w1_i8_wmma_k6_v2 = try h.getFn(k.mod_wave6_pre_gemm, "tf_ml5_exl3_mul24_moe_w1_i8_wmma_k6_v2");
        k.exl3_mul24_moe_w2_i8_wmma_k7_v2 = try h.getFn(k.mod_wave6_pre_gemm, "tf_ml5_exl3_mul24_moe_w2_i8_wmma_k7_v2");
        k.bf16_to_fp8_pack = try h.getFn(k.mod_wave6_pre_gemm, "tf_ml5_bf16_to_fp8_pack");
        k.fp8_peer_add_bf16 = try h.getFn(k.mod_wave6_pre_gemm, "tf_ml5_fp8_peer_add_bf16");

        k.mod_wave6_pre_gdp = try loadHsacoFile(io, a, h, dir, "mistral5_wave6_prefill_gdp.hsaco");
        k.gdp_conv1d_silu_rows_2d = try h.getFn(k.mod_wave6_pre_gdp, "tf_ml5_gdp_conv1d_silu_rows_2d");
        k.gdp_conv1d_state_tail = try h.getFn(k.mod_wave6_pre_gdp, "tf_ml5_gdp_conv1d_state_tail");
        k.gdp_wy_prep = try h.getFn(k.mod_wave6_pre_gdp, "tf_ml5_gdp_wy_prep");
        k.gdp_wy_scan = try h.getFn(k.mod_wave6_pre_gdp, "tf_ml5_gdp_wy_scan");
        k.gdp_wy_out = try h.getFn(k.mod_wave6_pre_gdp, "tf_ml5_gdp_wy_out");

        k.mod_wave6_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave6_decode.hsaco");
        k.exl3_mul24_dense_r1_k12_sk = try h.getFn(k.mod_wave6_dec, "tf_ml5_exl3_mul24_dense_r1_k12_sk");
        k.exl3_mul24_dense_r4_k12_sk = try h.getFn(k.mod_wave6_dec, "tf_ml5_exl3_mul24_dense_r4_k12_sk");
        k.shm_ar_wres_m4_graph = try h.getFn(k.mod_wave6_dec, "tf_ml5_shm_ar_wres_m4_graph");
        k.shm_ar_pair_wres_graph = try h.getFn(k.mod_wave6_dec, "tf_ml5_shm_ar_pair_wres_graph");
        k.i8w32_gemv_mr_f32out_v2 = try h.getFn(k.mod_wave6_dec, "tf_ml5_i8w32_gemv_mr_f32out_v2");
        k.mtp_embed_norm_concat = try h.getFn(k.mod_wave6_dec, "tf_ml5_mtp_embed_norm_concat");

        k.mod_wave7_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave7_decode.hsaco");
        k.exl3_rot_in_multi4 = try h.getFn(k.mod_wave7_dec, "tf_ml5_exl3_rot_in_multi4");
        k.exl3_mul24_dense_multi4_r1_k12 = try h.getFn(k.mod_wave7_dec, "tf_ml5_exl3_mul24_dense_multi4_r1_k12");
        k.exl3_mul24_dense_multi4_r8_k12 = try h.getFn(k.mod_wave7_dec, "tf_ml5_exl3_mul24_dense_multi4_r8_k12");
        k.exl3_mul24_dense_r8_k12_sk = try h.getFn(k.mod_wave7_dec, "tf_ml5_exl3_mul24_dense_r8_k12_sk");
        k.i8w32_gemv_mr_f32out_v3 = try h.getFn(k.mod_wave7_dec, "tf_ml5_i8w32_gemv_mr_f32out_v3");
        k.dsa_indexer_topk_batch_ind = try h.getFn(k.mod_wave7_dec, "tf_ml5_dsa_indexer_topk_batch_ind");

        k.mod_wave7_pre = try loadHsacoFile(io, a, h, dir, "mistral5_wave7_prefill.hsaco");
        k.sparse_mqa_prefill_fp8_v3 = try h.getFn(k.mod_wave7_pre, "tf_ml5_sparse_mqa_prefill_fp8_v3");
        k.gdp_wy_prep_v2 = try h.getFn(k.mod_wave7_pre, "tf_ml5_gdp_wy_prep_v2");
        k.gdp_wy_scan_v2 = try h.getFn(k.mod_wave7_pre, "tf_ml5_gdp_wy_scan_v2");
        k.bf16_to_fp8_pack_pair = try h.getFn(k.mod_wave7_pre, "tf_ml5_bf16_to_fp8_pack_pair");
        k.fp8_peer_add_wide_write = try h.getFn(k.mod_wave7_pre, "tf_ml5_fp8_peer_add_wide_write");
        k.fp8_peer_add_pair_wide_write = try h.getFn(k.mod_wave7_pre, "tf_ml5_fp8_peer_add_pair_wide_write");
        k.exl3_mul24_moe_w2_i8_wmma_k7_v3 = try h.getFn(k.mod_wave7_pre, "tf_ml5_exl3_mul24_moe_w2_i8_wmma_k7_v3");

        k.mod_wave8_pre = try loadHsacoFile(io, a, h, dir, "mistral5_wave8_prefill.hsaco");
        k.sparse_mqa_prefill_fp8_wmma = try h.getFn(k.mod_wave8_pre, "tf_ml5_sparse_mqa_prefill_fp8_wmma");
        k.exl3_mul24_dequant_k12_i8 = try h.getFn(k.mod_wave8_pre, "tf_ml5_exl3_mul24_dequant_k12_i8");
        k.i8_wmma_gemm_k12_epi = try h.getFn(k.mod_wave8_pre, "tf_ml5_i8_wmma_gemm_k12_epi");
        k.exl3_mul24_moe_w2_i8_wmma_k7_v4 = try h.getFn(k.mod_wave8_pre, "tf_ml5_exl3_mul24_moe_w2_i8_wmma_k7_v4");
        k.gdp_wy_prep_v3 = try h.getFn(k.mod_wave8_pre, "tf_ml5_gdp_wy_prep_v3");
        k.gdp_wy_scan_v3 = try h.getFn(k.mod_wave8_pre, "tf_ml5_gdp_wy_scan_v3");

        k.mod_wave8_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave8_decode.hsaco");
        k.gdp_decay_beta_fused = try h.getFn(k.mod_wave8_dec, "tf_ml5_gdp_decay_beta_fused");
        k.gdp_conv1d_silu_rows_snap_qkv = try h.getFn(k.mod_wave8_dec, "tf_ml5_gdp_conv1d_silu_rows_snap_qkv");
        k.sparse_mqa_fast_ind_v3 = try h.getFn(k.mod_wave8_dec, "tf_ml5_sparse_mqa_fast_ind_v3");
        k.exl3_mul24_moe_w1_rot_k6 = try h.getFn(k.mod_wave8_dec, "tf_ml5_exl3_mul24_moe_w1_rot_k6");
        k.exl3_mul24_moe_w1_rot_k6_grp = try h.getFn(k.mod_wave8_dec, "tf_ml5_exl3_mul24_moe_w1_rot_k6_grp");
        k.exl3_mul24_moe_w2_k7_grp = try h.getFn(k.mod_wave8_dec, "tf_ml5_exl3_mul24_moe_w2_k7_grp");

        k.mod_wave9_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave9_decode.hsaco");
        k.w9_dense_r4_k12_sk = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_dense_r4_k12_sk");
        k.w9_dense_multi4_r4_k12_sk = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_dense_multi4_r4_k12_sk");
        k.w9_dense_m16_i8_wmma_k12_sk = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_dense_m16_i8_wmma_k12_sk");
        k.w9_moe_w1_rot_k6_nt = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_moe_w1_rot_k6_nt");
        k.w9_moe_w2_fast_k7_nt = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_moe_w2_fast_k7_nt");
        k.w9_bf16_gemv_nt = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_bf16_gemv_nt");
        k.w9_bf16_gemv_nt_f32out = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_bf16_gemv_nt_f32out");
        k.w9_reduce_f32_to_bf16 = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_reduce_f32_to_bf16");
        k.w9_reduce_f32_to_f32 = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_reduce_f32_to_f32");
        k.w9_shm_ar_wres = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_shm_ar_wres");
        k.w9_shm_ar_pair_wres = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_shm_ar_pair_wres");
        k.w9_topk_f32_fast_stage1 = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_topk_f32_fast_stage1");
        k.w9_topk_f32_fast_stage2 = try h.getFn(k.mod_wave9_dec, "tf_ml5_w9_topk_f32_fast_stage2");

        k.mod_wave9_pre = try loadHsacoFile(io, a, h, dir, "mistral5_wave9_prefill.hsaco");
        k.w9_dsa_indexer_scores_wmma_bf16out = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_dsa_indexer_scores_wmma_bf16out");
        k.w9_dsa_indexer_topk_bf16 = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_dsa_indexer_topk_bf16");
        k.w9_sparse_mqa_prefill_fp8_wmma_8h = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_sparse_mqa_prefill_fp8_wmma_8h");
        k.w9_moe_w1_i8_wmma_k6 = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_moe_w1_i8_wmma_k6");
        k.w9_moe_w2_i8_wmma_k7 = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_moe_w2_i8_wmma_k7");
        k.w9_moe_rot_quant_i8 = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_moe_rot_quant_i8");
        k.w9_gdp_prefill_wave32 = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_gdp_prefill_wave32");
        k.w9_gdp_conv1d_silu_rows_par = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_gdp_conv1d_silu_rows_par");
        k.w9_gdp_conv1d_state_update = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_gdp_conv1d_state_update");
        k.w9_dense_i8_wmma_k12 = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_dense_i8_wmma_k12");
        k.w9_embed_lookup_i8w32_rows = try h.getFn(k.mod_wave9_pre, "tf_ml5_w9_embed_lookup_i8w32_rows");

        k.mod_wave10_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave10_decode.hsaco");
        k.w10_p2p_ar_wres = try h.getFn(k.mod_wave10_dec, "tf_ml5_w10_p2p_ar_wres");
        k.w10_p2p_ar_pair_wres = try h.getFn(k.mod_wave10_dec, "tf_ml5_w10_p2p_ar_pair_wres");
        k.w10_p2p_ar_bf16 = try h.getFn(k.mod_wave10_dec, "tf_ml5_w10_p2p_ar_bf16");
        k.w10_p2p_ar_bf16_pair = try h.getFn(k.mod_wave10_dec, "tf_ml5_w10_p2p_ar_bf16_pair");
        k.w10_dense_multi4_r1_sk = try h.getFn(k.mod_wave10_dec, "tf_ml5_w10_dense_multi4_r1_sk");
        k.w10_dense_multi4_r4_sk = try h.getFn(k.mod_wave10_dec, "tf_ml5_w10_dense_multi4_r4_sk");
        k.w10_topk64_stage1 = try h.getFn(k.mod_wave10_dec, "tf_ml5_w10_topk64_stage1");
        k.w10_topk64_stage2 = try h.getFn(k.mod_wave10_dec, "tf_ml5_w10_topk64_stage2");

        k.mod_wave10_pre = try loadHsacoFile(io, a, h, dir, "mistral5_wave10_prefill.hsaco");
        k.w10_i8_wmma_gemm_k12_epi = try h.getFn(k.mod_wave10_pre, "tf_ml5_w10_i8_wmma_gemm_k12_epi");
        k.w10_moe_w1_i8_wmma_k6 = try h.getFn(k.mod_wave10_pre, "tf_ml5_w10_moe_w1_i8_wmma_k6");
        k.w10_moe_w2_i8_wmma_k7 = try h.getFn(k.mod_wave10_pre, "tf_ml5_w10_moe_w2_i8_wmma_k7");
        k.w10_gdp_wy_prep = try h.getFn(k.mod_wave10_pre, "tf_ml5_w10_gdp_wy_prep");
        k.w10_gdp_wy_scan = try h.getFn(k.mod_wave10_pre, "tf_ml5_w10_gdp_wy_scan");
        k.w10_dsa_indexer_scores_wmma_bf16out = try h.getFn(k.mod_wave10_pre, "tf_ml5_w10_dsa_indexer_scores_wmma_bf16out");

        k.mod_wave10_bat = try loadHsacoFile(io, a, h, dir, "mistral5_wave10_batch.hsaco");
        k.w10_gdp_conv1d_batch_snap = try h.getFn(k.mod_wave10_bat, "tf_ml5_w10_gdp_conv1d_batch_snap");
        k.w10_gdp_prefill_batch_snap_w32 = try h.getFn(k.mod_wave10_bat, "tf_ml5_w10_gdp_prefill_batch_snap_w32");
        k.w10_gdp_rollback_batch = try h.getFn(k.mod_wave10_bat, "tf_ml5_w10_gdp_rollback_batch");
        k.w10_gdp_rollback_single_ring = h.getOptionalFn(k.mod_wave10_bat, "tf_ml5_w10_gdp_rollback_single_ring") orelse null;
        k.w10_bf16_rows_ptrs = try h.getFn(k.mod_wave10_bat, "tf_ml5_w10_bf16_rows_ptrs");
        k.w38_batch_stage_pre = h.getOptionalFn(k.mod_wave10_bat, "tf_ml5_w38_batch_stage_pre") orelse null;
        k.w38_batch_chain_to_verify = h.getOptionalFn(k.mod_wave10_bat, "tf_ml5_w38_batch_chain_to_verify") orelse null;

        k.mod_wave11_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave11_decode.hsaco");
        k.w11_moe_w1_rot_k6_grp_nt = try h.getFn(k.mod_wave11_dec, "tf_ml5_w11_moe_w1_rot_k6_grp_nt");
        k.w11_moe_w2_k7_grp_nt = try h.getFn(k.mod_wave11_dec, "tf_ml5_w11_moe_w2_k7_grp_nt");
        k.w11_i8w32_gemv_mr_nt = try h.getFn(k.mod_wave11_dec, "tf_ml5_w11_i8w32_gemv_mr_nt");

        k.mod_wave11_pre = try loadHsacoFile(io, a, h, dir, "mistral5_wave11_prefill.hsaco");
        k.w11_fp8_peer_add_wres_read_norm = try h.getFn(k.mod_wave11_pre, "tf_ml5_w11_fp8_peer_add_wres_read_norm");
        k.w11_bf16_gemm_wmma = try h.getFn(k.mod_wave11_pre, "tf_ml5_w11_bf16_gemm_wmma");

        k.mod_wave12_dec = try loadHsacoFile(io, a, h, dir, "mistral5_wave12_decode.hsaco");
        k.w12_moe_bucket_sort_small = try h.getFn(k.mod_wave12_dec, "tf_ml5_w12_moe_bucket_sort_small");
        k.w12_reduce_f32_to_bf16_masked = try h.getFn(k.mod_wave12_dec, "tf_ml5_w12_reduce_f32_to_bf16_masked");

        k.mod_wave12_p2p = try loadHsacoFile(io, a, h, dir, "mistral5_wave12_p2p_batch.hsaco");
        k.w12_p2p_ar_wres_m16 = try h.getFn(k.mod_wave12_p2p, "tf_ml5_w12_p2p_ar_wres_m16");
        k.w12_p2p_ar_pair_wres_m16 = try h.getFn(k.mod_wave12_p2p, "tf_ml5_w12_p2p_ar_pair_wres_m16");
        k.w12_dense_multi4_r8_sk = try h.getFn(k.mod_wave12_p2p, "tf_ml5_w12_dense_multi4_r8_sk");

        k.mod_wave13_wmma = try loadHsacoFile(io, a, h, dir, "mistral5_wave13_wmma_batch.hsaco");
        k.w13_dense_r16_fp16_wmma_k12_sk = try h.getFn(k.mod_wave13_wmma, "tf_ml5_w13_dense_r16_fp16_wmma_k12_sk");
        k.w13_dense_multi4_r16_fp16_wmma_k12_sk = try h.getFn(k.mod_wave13_wmma, "tf_ml5_w13_dense_multi4_r16_fp16_wmma_k12_sk");
        k.w14 = try w14_mod.W14Kernels.loadFromDir(io, a, h, dir);
        k.w15 = try w15_mod.W15Kernels.loadFromDir(io, a, h, dir);
        k.w16 = try w16_mod.W16Kernels.loadFromDir(io, a, h, dir);
        k.w17 = try w17_mod.W17Kernels.loadFromDir(io, a, h, dir);
        k.w18 = try w18_mod.W18Kernels.loadFromDir(io, a, h, dir);
        return k;
    }

    pub fn unload(self: *HipKernels, h: *const Hip) void {
        self.w18.unload(h);
        self.w17.unload(h);
        self.w16.unload(h);
        self.w15.unload(h);
        self.w14.unload(h);
        const mods = [_]HipModule{
            self.mod_wave13_wmma, self.mod_wave12_p2p, self.mod_wave12_dec, self.mod_wave11_pre, self.mod_wave11_dec,
            self.mod_wave10_bat, self.mod_wave10_pre, self.mod_wave10_dec, self.mod_wave9_pre,
            self.mod_wave9_dec, self.mod_wave8_dec, self.mod_wave8_pre, self.mod_wave7_pre,
            self.mod_wave7_dec, self.mod_wave6_dec, self.mod_wave6_pre_gdp, self.mod_wave6_pre_gemm,
            self.mod_wave5_dec, self.mod_wave5_pre, self.mod_wave4_pre, self.mod_wave4_dec,
            self.mod_wave3, self.mod_wave2, self.mod_exl3_mul24, self.mod_exl3,
            self.mod_mqa, self.mod_gdp, self.mod_gemm, self.mod_ops,
        };
        for (mods) |m| { if (m != null) _ = h.hipModuleUnload(m); }
        self.* = .{};
    }
};

fn loadHsacoFile(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8, fname: []const u8) !HipModule {
    const path = try std.fs.path.join(a, &.{ dir, fname });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    return h.loadModule(bytes);
}
