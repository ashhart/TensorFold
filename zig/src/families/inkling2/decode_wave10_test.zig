//! Host shader symbols and dispatch bounds tests for high-grid decode prep, GNR, and tree post-conv.
const std = @import("std");
const src = @import("inkling2_exl3_metal");
const tree_w10 = @import("metal_exl3/decode_tree_conv_w10.zig");
const gnr_w10 = @import("metal_exl3/decode_gnr_w10.zig");
const prep_w10 = @import("metal_exl3/decode_prep_w10.zig");
const t = std.testing;

test "inkling2 decode prep/gnr/tree: shader symbols exist in embedded Metal sources" {
    inline for (.{
        "tf_ink2_w10_stage_conv_mlp_partial_tree",
        "tf_ink2_w10_stage_conv_attn_partial_tree",
    }) |sym| try t.expect(std.mem.indexOf(u8, src.decode_tree_post_w10, sym) != null);
    inline for (.{
        "tf_ink2_w10_mlp_ar_gates_par",
        "tf_ink2_w10_gated_zeta",
        "tf_ink2_w10_blend_ss",
        "tf_ink2_w10_router_scores_inv",
        "tf_ink2_w10_norm_rot_gu",
        "tf_ink2_w10_router_pick",
    }) |sym| try t.expect(std.mem.indexOf(u8, src.decode_gnr_w10, sym) != null);
    inline for (.{
        "tf_ink2_w10_ar_src",
        "tf_ink2_w10_ar_src_bf16",
        "tf_ink2_w10_ar_mix_q1",
        "tf_ink2_w10_ar_mix_q1_bf16",
        "tf_ink2_w10_ar_mix_q3",
        "tf_ink2_w10_ar_mix_q3_bf16",
        "tf_ink2_w10_ar_bf16_norm_par",
        "tf_ink2_w10_norm_bf16",
        "tf_ink2_w10_ar_mix_gates_par",
    }) |sym| try t.expect(std.mem.indexOf(u8, src.decode_prep_w10, sym) != null);
}

test "inkling2 decode prep/gnr/tree: dispatch bounds" {
    try t.expect(tree_w10.canTreePost(&.{8}, 8, false));
    try t.expect(tree_w10.canTreePost(&.{ 8, 8, 8, 8, 8, 8, 8, 8 }, 64, false));
    try t.expect(!tree_w10.canTreePost(&.{17}, 17, false));
    try t.expect(!tree_w10.canTreePost(&.{ 8, 8 }, 16, true));
    try t.expectEqual(@as(u32, 64), gnr_w10.max_rows);
    try t.expect(prep_w10.canArMix(1, 1));
    try t.expect(prep_w10.canArMix(56, 3));
    try t.expect(prep_w10.canArMix(64, 3));
    try t.expect(!prep_w10.canArMix(65, 3));
    try t.expect(!prep_w10.canArMix(8, 2));
}
