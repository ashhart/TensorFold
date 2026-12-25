//! Gate 5 launch records for Volta (sm_70): qualified Qwen3.5 + DFlash2 and Qwen4-35B Flash Next paths.
const std = @import("std");
const registry = @import("registry.zig");
const CudaRecord = registry.CudaRecord;
const none = registry.none;

/// Dynamic shared memory for hpattn_p256_ids_kernel on sm_70: 64 KiB tiles + 768 page ids (3 KiB) = 68,608 bytes.
pub const hpattn_p256_ids_dynamic: u32 = 65536 + 4 * 768;

/// Complete, deduplicated Gate 5 audit set for sm_70 (cubin-audited on sm_70, keeping sm_80..121 untouched).
pub const sm70 = [_]CudaRecord{
    // qmm_volta: Volta sm_70 mma.m8n8k4 affine-4 projections
    .{ .launch = .{ .name = "qmm_volta tf_volta_pack4_words", .symbol = "tf_volta_pack4_words", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_pack4_scales", .symbol = "tf_volta_pack4_scales", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_prep", .symbol = "tf_volta_prep", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_prep_frag", .symbol = "tf_volta_prep_frag", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_mt1", .symbol = "tf_volta_qmm4_mt1", .image = "qmm_volta", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_mt1_frag", .symbol = "tf_volta_qmm4_mt1_frag", .image = "qmm_volta", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_mt2_frag", .symbol = "tf_volta_qmm4_mt2_frag", .image = "qmm_volta", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_mt4_frag", .symbol = "tf_volta_qmm4_mt4_frag", .image = "qmm_volta", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_reduce", .symbol = "tf_volta_reduce", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_prefill", .symbol = "tf_volta_qmm4_prefill", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // prefill_attention_volta: Volta causal prompt attention (64 KiB base + optional 3 KiB page-id table)
    .{ .launch = .{ .name = "prefill_attention volta hpattn_whole", .symbol = "_ZN20tf_prefill_attention19hpattn_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifi", .image = "prefill_attention_volta", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "prefill_attention volta hpattn_paged", .symbol = "_ZN20tf_prefill_attention13hpattn_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi", .image = "prefill_attention_volta", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "prefill_attention volta hpattn_p256", .symbol = "_ZN20tf_prefill_attention18hpattn_p256_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi", .image = "prefill_attention_volta", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "prefill_attention volta hpattn_p256_ids", .symbol = "_ZN20tf_prefill_attention22hpattn_p256_ids_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi", .image = "prefill_attention_volta", .threads = 256, .dynamic = hpattn_p256_ids_dynamic, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // gdn_prefill: prompt DeltaNet chain
    .{ .launch = .{ .name = "gdn_prefill volta chain_kernel", .symbol = "_ZN14tf_gdn_prefill12chain_kernelI13__nv_bfloat16S1_Li64ELi32EEEvPKT_S4_PKS1_PKfPKT0_S8_PfPS1_iii", .image = "gdn_prefill", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // qwen35: active decode/prompt kernels (excludes 1024-thread legacy attention and BF16 shift norms)
    .{ .launch = .{ .name = "qwen35 volta tf_q35_norm", .symbol = "tf_q35_norm", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_sums", .symbol = "tf_q35_sums", .image = "qwen35", .threads = 64, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_argmax_slices", .symbol = "tf_q35_argmax_slices", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_argmax_merge", .symbol = "tf_q35_argmax_merge", .image = "qwen35", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_pre", .symbol = "tf_q35_gdn_pre", .image = "qwen35", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_conv_commit", .symbol = "tf_q35_conv_commit", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_chain", .symbol = "tf_q35_gdn_chain", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_1", .symbol = "tf_q35_gdn_slots_1", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_2", .symbol = "tf_q35_gdn_slots_2", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_4", .symbol = "tf_q35_gdn_slots_4", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_8", .symbol = "tf_q35_gdn_slots_8", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_16", .symbol = "tf_q35_gdn_slots_16", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_rope", .symbol = "tf_q35_rope", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_tap", .symbol = "tf_q35_tap", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_partial", .symbol = "tf_q35_attn_partial", .image = "qwen35", .threads = 128, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_rows", .symbol = "tf_q35_attn_rows", .image = "qwen35", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_merge", .symbol = "tf_q35_attn_merge", .image = "qwen35", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_partial_whole", .symbol = "tf_q35_attn_partial_whole", .image = "qwen35", .threads = 128, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_rows_whole", .symbol = "tf_q35_attn_rows_whole", .image = "qwen35", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_rows_join", .symbol = "tf_q35_attn_rows_join", .image = "qwen35", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // qwen35_keep: state commit/compaction
    .{ .launch = .{ .name = "qwen35_keep volta tf_q35k_apply", .symbol = "tf_q35k_apply", .image = "qwen35_keep", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_keep volta tf_q35k_apply_pend", .symbol = "tf_q35k_apply_pend", .image = "qwen35_keep", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_keep volta tf_q35k_conv", .symbol = "tf_q35k_conv", .image = "qwen35_keep", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_keep volta tf_q35k_compact", .symbol = "tf_q35k_compact", .image = "qwen35_keep", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // qwen35_draft: active DFlash2 drafter kernels (excludes DSpine bridge/sender kernels)
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_gather_rows", .symbol = "tf_q35d_gather_rows", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_dyn_conv_batch", .symbol = "tf_q35d_dyn_conv_batch", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_norm_rope_batch", .symbol = "tf_q35d_norm_rope_batch", .image = "qwen35_draft", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_mask_rows", .symbol = "tf_q35d_mask_rows", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_attn_partial", .symbol = "tf_q35d_attn_partial", .image = "qwen35_draft", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_attn_merge", .symbol = "tf_q35d_attn_merge", .image = "qwen35_draft", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_table", .symbol = "tf_q35d_table", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_transpose", .symbol = "tf_q35d_transpose", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // sample: active sampling and top-k kernels
    .{ .launch = .{ .name = "sample volta tf_draw", .symbol = "tf_draw", .image = "sample", .threads = 1024, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_draw_ids_rows", .symbol = "tf_draw_ids_rows", .image = "sample", .threads = 1024, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_draw_pitched", .symbol = "tf_draw_pitched", .image = "sample", .threads = 1024, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_logprob_rows", .symbol = "tf_logprob_rows", .image = "sample", .threads = 1024, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_grammar_mask", .symbol = "tf_grammar_mask", .image = "sample", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_penalize_rows", .symbol = "tf_penalize_rows", .image = "sample", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_topk_slices", .symbol = "tf_topk_slices", .image = "sample", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_topk_merge", .symbol = "tf_topk_merge", .image = "sample", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // sioq_hsq4: portable sm_70+ HSQ4_GAUSS_G16 decode, prefill, quant, and MoE kernels
    .{ .launch = .{ .name = "sioq_hsq4_decode volta tf_sioq_hsq4_g16_decode_m1_blk128", .symbol = "tf_sioq_hsq4_g16_decode_m1_blk128", .image = "sioq_hsq4_decode", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_decode volta tf_sioq_hsq4_g16_decode_m1_rot", .symbol = "tf_sioq_hsq4_g16_decode_m1_rot", .image = "sioq_hsq4_decode", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_decode volta tf_sioq_hsq4_g16_decode_m4_blk128", .symbol = "tf_sioq_hsq4_g16_decode_m4_blk128", .image = "sioq_hsq4_decode", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_decode volta tf_sioq_hsq4_g16_decode_m4_rot", .symbol = "tf_sioq_hsq4_g16_decode_m4_rot", .image = "sioq_hsq4_decode", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_decode volta tf_sioq_hsq4_g16_decode_m8_blk128", .symbol = "tf_sioq_hsq4_g16_decode_m8_blk128", .image = "sioq_hsq4_decode", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_decode volta tf_sioq_hsq4_g16_decode_m8_rot", .symbol = "tf_sioq_hsq4_g16_decode_m8_rot", .image = "sioq_hsq4_decode", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_moe volta tf_sioq_hsq4_moe_down", .symbol = "tf_sioq_hsq4_moe_down", .image = "sioq_hsq4_moe", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_moe volta tf_sioq_hsq4_moe_gate_up_swiglu", .symbol = "tf_sioq_hsq4_moe_gate_up_swiglu", .image = "sioq_hsq4_moe", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_prefill volta tf_sioq_hsq4_g16_prefill_blk128", .symbol = "tf_sioq_hsq4_g16_prefill_blk128", .image = "sioq_hsq4_prefill", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_prefill volta tf_sioq_hsq4_g16_prefill_rot", .symbol = "tf_sioq_hsq4_g16_prefill_rot", .image = "sioq_hsq4_prefill", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_quant volta tf_sioq_bcast_row_scales", .symbol = "tf_sioq_bcast_row_scales", .image = "sioq_hsq4_quant", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_quant volta tf_sioq_bf16_fwht_quant_i8", .symbol = "tf_sioq_bf16_fwht_quant_i8", .image = "sioq_hsq4_quant", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_quant volta tf_sioq_f32_fwht_quant_i8", .symbol = "tf_sioq_f32_fwht_quant_i8", .image = "sioq_hsq4_quant", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sioq_hsq4_quant volta tf_sioq_f32_to_out", .symbol = "tf_sioq_f32_to_out", .image = "sioq_hsq4_quant", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
} ++ @import("volta_flashnext_records.zig").sm70;

test "volta sm_70 Gate 5 records: unique names and symbols, exact sm_70 bounds, and p256_ids shared budget" {
    var names: std.StringHashMapUnmanaged(void) = .empty;
    defer names.deinit(std.testing.allocator);
    var seen_gdn = false;
    var seen_norm = false;
    var seen_sums = false;
    var seen_p256_ids = false;
    var seen_row1_up = false;
    var seen_row1_down = false;
    var vtc_images: std.StringHashMapUnmanaged(void) = .empty;
    defer vtc_images.deinit(std.testing.allocator);
    for (sm70, 0..) |r, i| {
        try std.testing.expectEqual(@as(u32, 70), r.launch.min_sm);
        try std.testing.expectEqual(@as(u32, 70), r.launch.max_sm);
        try std.testing.expect(r.launch.threads > 0);
        try std.testing.expect(!(try names.fetchPut(std.testing.allocator, r.launch.name, {}) != null));
        for (sm70[0..i]) |prev| {
            try std.testing.expect(!(std.mem.eql(u8, prev.launch.image, r.launch.image) and std.mem.eql(u8, prev.launch.symbol, r.launch.symbol)));
        }
        if (std.mem.eql(u8, r.launch.image, "gdn_prefill")) seen_gdn = true;
        if (std.mem.eql(u8, r.launch.symbol, "tf_q35_norm")) seen_norm = true;
        if (std.mem.eql(u8, r.launch.symbol, "tf_q35_sums")) seen_sums = true;
        if (std.mem.eql(u8, r.launch.name, "prefill_attention volta hpattn_p256_ids")) {
            try std.testing.expectEqual(hpattn_p256_ids_dynamic, r.launch.dynamic);
            seen_p256_ids = true;
        }
        if (std.mem.eql(u8, r.launch.symbol, "tf_nvfp4_sm70_row1_up")) seen_row1_up = true;
        if (std.mem.eql(u8, r.launch.symbol, "tf_nvfp4_sm70_row1_down")) seen_row1_down = true;
        if (std.mem.endsWith(u8, r.launch.image, "_vtc")) try vtc_images.put(std.testing.allocator, r.launch.image, {});
    }
    try std.testing.expect(seen_gdn and seen_norm and seen_sums and seen_p256_ids and seen_row1_up and seen_row1_down);
    try std.testing.expectEqual(@as(usize, 5), vtc_images.count());
    for ([_][]const u8{ "qmmf_vtc", "nvfp4_experts_vtc", "flashnext_attn_vtc", "flashnext_hcn_vtc", "flashnext_hcn_qwen4_vtc" }) |img|
        try std.testing.expect(vtc_images.contains(img));
}
