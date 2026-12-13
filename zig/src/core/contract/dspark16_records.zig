//! SM121 dispatch from DSpark-16, measured on CUDA 13.0 in the optional static archive.
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub const position = "tf_ds16_set_pos";
pub const embedding = "tf_ds16_fill_embeddings";
pub const attention = "_ZN6q4_eng37q4_draft_attn_bf16_splitk_gqa8_ring_kEPK13__nv_bfloat16S2_S2_S2_S2_PfS3_S3_PKiiiiiii";

fn record(symbol: []const u8, threads: u32, measured: limits.Usage) registry.CudaRecord {
    var usage = registry.none;
    for (limits.sms, 0..) |target, i| if (target.sm == 121) {
        usage[i] = measured;
    };
    return .{
        .launch = .{ .name = symbol, .symbol = symbol, .image = "dspark16", .threads = threads, .min_sm = 121, .max_sm = 121 },
        .usage = usage,
    };
}

fn imported(symbol: []const u8, threads: u32, regs: u32, shared: u32, bound: u32) registry.CudaRecord {
    return record(symbol, threads, .{ .regs = regs, .static = shared, .bound = bound });
}

pub const cuda = [_]registry.CudaRecord{
    record(position, 1, .{ .regs = 8, .static = 0 }),
    record(embedding, 256, .{ .regs = 16, .static = 0 }),
    record(attention, 256, .{ .regs = 128, .static = 10240, .bound = 256 }),
    // Direct ALDRISE calls from ds16.cu. Max threads and smem are compiler measurements.
    imported(
        "_ZN6q4_eng20q4_dspark_add_bf16_kEP13__nv_bfloat16PKS0_l",
        256,
        24,
        0,
        0,
    ),
    imported(
        "_ZN6q4_eng15rmsnorm_h2048_kEPK13__nv_bfloat16S2_PS0_P13__nv_fp8_e4m3ifffPKfP7__half2Pfi",
        256,
        40,
        64,
        0,
    ),
    imported(
        "_ZN6q4_eng34q4_draft_prep_qkv_rope_bf16_ring_kEPK13__nv_bfloat16S2_S2_PS0_S3_S3_PKiiiiiii",
        128,
        30,
        528,
        0,
    ),
    imported(
        "_ZN6q4_eng19dflash2_conv_proj_kEPK13__nv_bfloat16S2_PS0_i",
        128,
        60,
        128,
        0,
    ),
    imported(
        "_ZN6q4_eng22dflash2_conv_prepare_kEPK13__nv_bfloat16S2_S2_PS0_P13__nv_fp8_e4m3P7__half2Pfii",
        256,
        40,
        32,
        0,
    ),
    imported(
        "_ZN6q4_eng30dflash2_conv_finish_res_norm_kEPK13__nv_bfloat16PKfS2_S2_PS0_S2_S5_if",
        256,
        40,
        32,
        0,
    ),
    imported(
        "_ZN6q4_eng22draft_attn_fp8_merge_kEPKfS1_S1_P13__nv_bfloat16P13__nv_fp8_e4m3iP7__half2i",
        32,
        44,
        592,
        0,
    ),
    imported(
        "_ZN6q4_eng19draft_swiglu_bf16_kEPK13__nv_bfloat16PS0_P13__nv_fp8_e4m3iiP7__half2",
        256,
        18,
        1024,
        0,
    ),
    imported(
        "_ZN6q4_eng21prescale_bf16_to_h2_kEPK13__nv_bfloat16P7__half2Pfii",
        256,
        36,
        32,
        0,
    ),
    imported(
        "_ZN6q4_eng27q4_dspark_prep_slot_projs_kEPK13__nv_bfloat16S2_S2_S2_PfS3_S3_i",
        128,
        30,
        16,
        0,
    ),
    imported(
        "_ZN6q4_eng31q4_dspark_engram56_markov_vec_kEPKfS1_S1_PK13__nv_bfloat16S4_S4_S4_S4_S4_S4_S4_S4_" ++
            "S4_S4_ffffiiPKiPiPaPfi",
        256,
        37,
        2608,
        0,
    ),
    imported(
        "_ZN6q4_eng27q4_dspark_dp4a_score_topk_kEPK13__nv_bfloat16PKaPKfS4_S6_PiPfS8_S8_iifif",
        256,
        48,
        1120,
        256,
    ),
    imported(
        "_ZN6q4_eng23q4_dspark_topk_reduce_kEPKNS_10DrHeadMetaEPKiPKfS6_S6_S4_PiS7_S7_PfS7_S7_S7_PdS7_S" ++
            "8_iififmPKNS_15SessionTageSlotEfiS8_iS8_",
        128,
        64,
        576,
        0,
    ),
    // ALDRISE dispatchers for Had32, 1-24 Q3 rows and 1-15 NVFP4 scores, including the optional W2N arm.
    imported(
        "_ZN6q4_eng25had32_prerot_bf16_to_h2_kEPK13__nv_bfloat16P7__half2ii",
        256,
        14,
        1024,
        0,
    ),
    imported(
        "_ZN6q4_eng27had32_prerot_k2048_scaled_kEPK13__nv_bfloat16P7__half2Pfi",
        256,
        28,
        32,
        0,
    ),
    imported(
        "_ZN6q4_eng23dense_3bit_had32_u4_t_kILi1EEEvPK7__half2PK5uint4PKjP13__nv_bfloat16iiiiifff",
        128,
        72,
        1792,
        128,
    ),
    imported(
        "_ZN6q4_eng33dense_3bit_had32_tc_splitk_swiz_kILi8ELi1ELb0EEEvPK7__half2PKfPK5uint4PKjP13__nv_b" ++
            "float16iiiiifff",
        256,
        79,
        12544,
        256,
    ),
    imported(
        "_ZN6q4_eng33dense_3bit_had32_tc_splitk_swiz_kILi8ELi2ELb0EEEvPK7__half2PKfPK5uint4PKjP13__nv_b" ++
            "float16iiiiifff",
        256,
        93,
        16640,
        256,
    ),
    imported(
        "_ZN6q4_eng33dense_3bit_had32_tc_splitk_swiz_kILi8ELi3ELb0EEEvPK7__half2PKfPK5uint4PKjP13__nv_b" ++
            "float16iiiiifff",
        256,
        109,
        20736,
        256,
    ),
    imported(
        "_ZN6q4_eng33dense_3bit_had32_tc_splitk_swiz_kILi4ELi1ELb0EEEvPK7__half2PKfPK5uint4PKjP13__nv_b" ++
            "float16iiiiifff",
        128,
        78,
        6400,
        128,
    ),
    imported(
        "_ZN6q4_eng33dense_3bit_had32_tc_splitk_swiz_kILi4ELi2ELb0EEEvPK7__half2PKfPK5uint4PKjP13__nv_b" ++
            "float16iiiiifff",
        128,
        93,
        8448,
        128,
    ),
    imported(
        "_ZN6q4_eng30dense_3bit_had32_tc_sk3_part_kILi1EEEvPK7__half2PKfPK5uint4PKjPfiiiiifff",
        128,
        79,
        6400,
        128,
    ),
    imported(
        "_ZN6q4_eng30dense_3bit_had32_tc_sk3_part_kILi2EEEvPK7__half2PKfPK5uint4PKjPfiiiiifff",
        128,
        93,
        8448,
        128,
    ),
    imported(
        "_ZN6q4_eng18dense_nvfp4_u4_t_kILi1EEEvPK13__nv_bfloat16PK5uint4PKtPS1_iiiiifff",
        128,
        66,
        1024,
        128,
    ),
    imported(
        "_ZN6q4_eng29dense_nvfp4_tc_splitk8_swiz_kILi1EEEvPK7__half2PKfPK5uint4PKtP13__nv_bfloat16iiiii" ++
            "fff",
        256,
        72,
        12288,
        256,
    ),
    imported(
        "_ZN6q4_eng25dense_nvfp4_tc_w4n_bf16_kILi2EEEvPK7__half2PKfPK5uint4PKtP13__nv_bfloat16iiiiifff",
        128,
        64,
        6400,
        128,
    ),
    imported(
        "_ZN6q4_eng29dense_nvfp4_tc_w2n_sk2_bf16_kILi1EEEvPK7__half2PKfPK5uint4PKtP13__nv_bfloat16iiiii" ++
            "fff",
        128,
        56,
        6400,
        128,
    ),
};

/// A launch violating ring attention's 256-thread bound, but inside the architectural maximum.
pub const control = record(attention, 288, .{ .regs = 128, .static = 10240, .bound = 256 });
