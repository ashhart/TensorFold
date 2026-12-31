//! Shared projection, routing and drafting libraries loaded by the Metal families.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const Set = @import("set.zig").Set;
const lane = @import("../src/core/lane_projection.zig");
const affine = @import("../src/core/affine_mm.zig");
pub fn add(s: *Set, device: mtl.Device) !void {
    const fitq_options = mtl.CompileOptions{ .language = mtl.types.languageVersion(3, 2), .math_functions = .precise };
    try s.addFrom("core", "fitq", &.{ ks.core_fitq_dequant, ks.core_fitq_rot_gemv }, ks.core_fitq_rot_gemv, fitq_options);
    try s.addFrom("core", "fitq2", &.{ks.core_fitq2_kernels}, ks.core_fitq2_kernels, fitq_options);
    try s.addFrom("core", "fitq2-gemv", &.{ ks.core_fitq2_decode, ks.core_fitq2_gemv }, ks.core_fitq2_gemv, fitq_options);
    try s.addFrom("core", "fitq2-moe-gemv", &.{ ks.core_fitq2_decode, ks.core_fitq2_moe_gemv }, ks.core_fitq2_moe_gemv, fitq_options);
    try s.addFrom("core", "fitq2-exact-nax", &.{ ks.core_fitq2_decode, ks.core_fitq2_exact_math, ks.core_fitq2_exact_nax }, ks.core_fitq2_exact_nax, fitq_options);
    try s.addFrom("core", "fitq2-exact-nax-moe", &.{ ks.core_fitq2_decode, ks.core_fitq2_exact_math, ks.core_fitq2_exact_nax_moe }, ks.core_fitq2_exact_nax_moe, fitq_options);
    inline for (.{ "core_row_projection", "core_gguf_row_projection", "core_exl3_projection", "core_exl3_fast", "core_exl3_fast_decode", "core_exlr8_projection", "core_exlr8_dense", "core_tfq5_moe", "core_tfq5_moe_grouped", "core_pair", "core_pair_rows", "core_lane_order", "core_deltanet", "core_block_rows", "core_moe_sigmoid", "core_row_glue", "core_nvfp4_round", "core_entropy_weight_decode", "core_simd_qmm", "core_simd_qmm_bits", "core_grammar_mask", "core_wsp_readout", "lbf11_pack", "lbf11_gemv" }) |name|
        try s.raw("core", name, @field(ks, name));
    // Kolibri 1.1's selection compiles after the NVFP4 round's functions, as its loader builds it
    try s.rawFrom("core", "core_sparse_rows", &.{ ks.core_nvfp4_round, ks.core_sparse_rows }, try @import("../src/core/sparse_rows_metal.zig").source(s.a, 0));
    try s.fragments("core", "tfq5", ks.core_tfq5);
    try s.fragments("core", "binned-projection", ks.core_binned_projection);
    try s.fragments("core", "tfq5", ks.core_tfq5);
    const weight_only = @import("../src/core/weight_only_metal_impl.zig").Adapter(@import("../src/core/weight_only.zig"), mtl);
    try s.rawFrom("core", "weight-only", &.{ ks.core_weight_only_body, ks.core_weight_only }, try weight_only.source(s.a, ks.core_weight_only_body, ks.core_weight_only, false));
    // TF_WO_SPLIT=1 appends its kernels to the same library.
    const split_text = ks.core_weight_only ++ ks.core_weight_only_split;
    try s.rawFrom("core", "weight-only-split", &.{ ks.core_weight_only_body, ks.core_weight_only, ks.core_weight_only_split }, try weight_only.source(s.a, ks.core_weight_only_body, split_text, false));
    const weight_only_wide = @import("../src/core/weight_only_wide_metal_impl.zig").Adapter(@import("../src/core/weight_only.zig"), mtl);
    try s.rawFrom("core", "weight-only-wide", &.{ ks.core_weight_only_body, ks.core_weight_only_wide_body, ks.core_weight_only_wide }, try weight_only_wide.source(s.a, ks.core_weight_only_body, ks.core_weight_only_wide_body, ks.core_weight_only_wide, false));
    const hc_activation = @import("../src/core/hc_activation_metal_impl.zig").Adapter(@import("../src/core/hc_activation.zig"), mtl);
    try s.rawFrom("core", "hc-activation", &.{ ks.core_weight_only_body, ks.core_hc_activation_body, ks.core_hc_activation }, try hc_activation.source(s.a, ks.core_weight_only_body, ks.core_hc_activation_body, ks.core_hc_activation, false));
    const hc_pointwise = @import("../src/core/hc_pointwise_metal_impl.zig").Adapter(@import("../src/core/hc_pointwise.zig"), mtl);
    try s.rawFrom("core", "hc-pointwise", &.{ ks.core_weight_only_body, ks.core_hc_activation_body, ks.core_hc_pointwise }, try hc_pointwise.source(s.a, ks.core_weight_only_body, ks.core_hc_activation_body, ks.core_hc_pointwise, false));

    try s.fragmentsFrom("core", "exlr8-prompt", &.{ ks.core_exlr8_projection, ks.core_exlr8_prompt }, ks.core_exlr8_projection ++ ks.core_exlr8_prompt);
    try s.fragmentsFrom("core", "exlr8-dense-prompt", &.{ ks.core_exlr8_dense, ks.core_exlr8_dense_prompt }, ks.core_exlr8_dense ++ ks.core_exlr8_dense_prompt);
    try s.raw("core", "exl3-nax", ks.core_exl3_nax);
    try s.raw("core", "exl3-nax-int8", ks.core_exl3_nax_int8);
    try s.raw("core", "exl3-dequant", ks.core_exl3_dequant);
    try s.raw("core", "exl3-small-m", ks.core_exl3_small_m);
    try s.raw("core", "exl3-tensorops-dense", ks.core_exl3_tensorops_dense);
    try s.raw("core", "exl3-tensorops-moe", ks.core_exl3_tensorops_moe);
    try s.rawFrom("core", "exl3-quant", &.{ ks.exl3_quant.fwht, ks.exl3_quant.viterbi, ks.exl3_quant.viterbi_fast, ks.exl3_quant.viterbi_sram, ks.exl3_quant.viterbi_fast_ge4, ks.exl3_quant.viterbi_beam, ks.exl3_quant.ldlq_update }, ks.exl3_quant.all);
    for ([_]u32{ 13, 15 }) |gen| try s.rawFrom("core", "tile-qmm", &.{ks.core_tile_qmm}, @import("../src/core/tile_qmm.zig").source(gen));
    for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |bits| for ([_]u16{ 32, 64, 128 }) |group| {
        for ([_]bool{ false, true }) |float_out| for (std.enums.values(affine.Glu)) |glu|
            try s.rawFrom("core-affine", try std.fmt.allocPrint(s.a, "b{d}-g{d}-{}-{t}", .{ bits, group, float_out, glu }), &.{ ks.core_affine_mm, ks.core_affine_nonfinite, ks.nax }, try affine.source(device, s.a, .{ .bits = bits, .group = group, .out_f32 = float_out, .glu = glu }));
    };
    try s.fragments("core", "fragment-layout-probe", @import("../src/core/frags.zig").check_source);
    try s.raw("core", "counter-probe", ks.counter_probe);
    try s.raw("nemotron", "simd-layout-probe", @import("../src/families/nemotron/simd_attention.zig").check_source);
    try s.raw("qwen27", "simd-layout-probe", @import("../src/families/qwen27/simd_attention.zig").check_source);
    try projections(s);
    try s.raw("core", "bf16-topk", @import("bf16_topk_sources").text);
    try s.raw("core", "tree-round", @import("tree_round_sources").text);
    try s.raw("core", "tree-commit", @import("tree_commit_sources").text);
    try s.raw("core", "draft-ops", @import("draft_ops_sources").text);
    try s.rawFrom("core", "utq-proj", &.{ ks.core_utq_tile, ks.core_utq_proj }, ks.core_utq_proj);
    try s.rawFrom("core", "utq-moe", &.{ ks.core_utq_tile, ks.core_utq_moe }, ks.core_utq_moe);
    try s.rawFrom("core", "utq-aux", &.{ ks.core_utq_tile, ks.core_utq_aux }, ks.core_utq_aux);
    try s.rawFrom("core", "utq-fused", &.{ ks.core_utq_tile, ks.core_weight_only_body, ks.core_hc_activation_body, ks.core_utq_fused }, ks.core_utq_fused);
}

fn projections(s: *Set) !void {
    for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |bits| for ([_]usize{ 32, 64, 128 }) |group| {
        var l = lane.Layout{ .n = 256, .k = 512, .format = .{ .bits = bits, .group = group } };
        try s.fragmentsFrom("core-lane", "plain", &.{ks.core_lane_projection}, try lane.source(s.a, l));
        l.sk = 2;
        l.pf = 2;
        l.output = .f32;
        l.groups = .{ 1, 2 };
        l.ranges = &.{.{ 1, 2 }};
        l.y_stride = 512;
        try s.fragmentsFrom("core-lane", "split-strided", &.{ks.core_lane_projection}, try lane.source(s.a, l));
    };
    for ([_]bool{ false, true }) |reg| for ([_]bool{ false, true }) |cooperative| {
        if (reg and cooperative) continue;
        const l = lane.Layout{ .n = 256, .k = 512, .format = .{ .bits = 4, .group = 64 }, .reg = reg, .cooperative = cooperative, .precompute_sums = true };
        try s.fragmentsFrom("core-lane", "prepared", &.{ks.core_lane_projection}, try lane.source(s.a, l));
    };
    if (s.units) for ([_]u8{ 5, 6, 8 }) |bits| for ([_]bool{ false, true }) |turned| {
        const l = lane.Layout{ .n = 256, .k = 512, .format = .{ .bits = bits, .group = 64 }, .sk = 2, .reg = true, .precompute_sums = true, .blocks = 2, .lone_block = turned, .tile_y = turned };
        try s.fragmentsFrom("core-lane", "pairs", &.{ks.core_lane_projection}, try lane.source(s.a, l));
    };
    const attention = @import("../src/core/shared_attention.zig");
    for (std.enums.values(attention.Output)) |out| {
        const text = try attention.source(s.a, .{ .query_heads = 8, .kv_heads = 2, .head_dim = 128, .capacity = 4096, .output = out });
        try s.addFrom("core", "shared-attention", &.{ks.core_shared_attention}, text, .{ .language = mtl.mlx().language, .math_functions = .precise });
    }
    const route = @import("../src/core/moe_route.zig");
    for ([_]route.Shape{ .{ .hidden = 4096, .experts = 288, .topk = 8 }, .{ .hidden = 4096, .experts = 128, .topk = 8, .out_bf16 = true }, .{ .hidden = 6144, .experts = 128, .topk = 4 } }) |shape|
        try s.rawFrom("core", "route", &.{ks.core_moe_route}, try route.source(s.a, shape));
    const hc = @import("../src/core/hc.zig");
    try s.rawFrom("core", "hc", &.{ks.core_hc_boundary}, try hc.source(s.a, .{ .width = 4096, .sinkhorn = 20, .eps_e9 = 1000 }));
}
