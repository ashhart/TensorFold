//! Host unit tests for GQA3 V2 direct and DFlash2 fast hold shader symbols, occupancy guards, and planners.
const std = @import("std");
const src = @import("inkling2_exl3_metal");
const gqa3_v2d = @import("metal_exl3/attention_gqa3_v2_direct.zig");
const df2_fast = @import("metal_exl3/dflash2_fast_hold.zig");
const df2_tree = @import("dflash2_tree.zig");
const t = std.testing;

test "inkling2 fast decode: shader symbols exist in embedded Metal sources" {
    inline for (.{
        "tf_ink2_attn_gqa3_v2_direct1",
        "tf_ink2_attn_gqa3_v2_batched_direct1",
        "tf_ink2_attn_gqa3_v2_direct4",
        "tf_ink2_attn_gqa3_v2_batched_direct4",
        "tf_ink2_attn_tree_gqa_v2",
        "tf_ink2_attn_tree_gqa_v2_direct1",
    }) |sym| try t.expect(std.mem.indexOf(u8, src.attention_gqa3_v2_direct, sym) != null);

    inline for (.{
        "tf_df2_q4_sk4_r8_4kb",
        "tf_df2_q4_sk8_r8_4kb",
        "tf_df2_q4_head_r8",
        "tf_df2_q4_sk4_pf_r16",
        "tf_df2_q4_sk4_pf_r32",
        "tf_df2_q4_sk4_pf_r64",
        "tf_df2_q4_sk8_8kb_pf_r16",
        "tf_df2_q4_sk8_8kb_pf_r32",
        "tf_df2_q4_sk8_8kb_pf_r64",
        "tf_df2_q4_head_pf_r16",
        "tf_df2_q4_head_pf_r32",
        "tf_df2_q4_head_pf_r64",
    }) |sym| try t.expect(std.mem.indexOf(u8, src.dflash2_q4_fast, sym) != null);

    inline for (.{
        "df_prep_fast",
        "df_prep_batch_fast",
        "df_draft_direct1_xsum",
        "df_draft_direct1_batch_xsum",
        "df_draft_vec_r2",
        "df_draft_vec_batch_r2",
    }) |sym| try t.expect(std.mem.indexOf(u8, src.dflash2_attn_fast, sym) != null);
}

test "inkling2 fast decode: GQA3 V2 direct enforces 64-TG occupancy for direct4" {
    try t.expectEqual(gqa3_v2d.Mode.direct1, gqa3_v2d.selectMode(1, 1, 24, 8));
    try t.expectEqual(gqa3_v2d.Mode.direct1, gqa3_v2d.selectMode(4, 1, 24, 8));
    try t.expectEqual(gqa3_v2d.Mode.direct1, gqa3_v2d.selectMode(32, 1, 24, 8));
    // row_pairs * kv_heads < 64 with chunks 2..4 would under-saturate 64-TG wide GPUs: must reject.
    try t.expectEqual(gqa3_v2d.Mode.none, gqa3_v2d.selectMode(4, 2, 24, 8));
    try t.expectEqual(gqa3_v2d.Mode.none, gqa3_v2d.selectMode(7, 4, 24, 8));
    // row_pairs * kv_heads >= 64 enables direct4.
    try t.expectEqual(gqa3_v2d.Mode.none, gqa3_v2d.selectMode(8, 2, 24, 8));
    try t.expectEqual(gqa3_v2d.Mode.none, gqa3_v2d.selectMode(16, 4, 24, 8));
    try t.expectEqual(gqa3_v2d.Mode.none, gqa3_v2d.selectMode(32, 3, 24, 8));
    // chunks > 4 or non-GQA3 stay off.
    try t.expectEqual(gqa3_v2d.Mode.none, gqa3_v2d.selectMode(16, 5, 24, 8));
    try t.expectEqual(gqa3_v2d.Mode.none, gqa3_v2d.selectMode(16, 2, 16, 8));
}

test "inkling2 fast decode: tree row pairs stay within each tree segment" {
    const segs = [_]df2_tree.TreeSeg{
        .{ .row0 = 0, .rows = 8, .base_pos = 128, .depths = @splat(0), .conv_taps = @splat(@splat(0)), .anc_row = @splat(@splat(0)) },
        .{ .row0 = 8, .rows = 5, .base_pos = 256, .depths = @splat(0), .conv_taps = @splat(@splat(0)), .anc_row = @splat(@splat(0)) },
    };
    var pairs: [gqa3_v2d.max_row_pairs]gqa3_v2d.RowPair = undefined;
    const out = try gqa3_v2d.buildTreeRowPairs(&segs, &pairs);
    try t.expectEqual(@as(usize, 7), out.len);
    var covered: u32 = 0;
    for (out) |rp| {
        const seg = segs[rp.seg_idx];
        try t.expect(rp.r0 >= seg.row0 and rp.r0 < seg.row0 + seg.rows);
        if (rp.has_r1 != 0) {
            try t.expect(rp.r0 + 1 < seg.row0 + seg.rows);
            covered += 2;
        } else covered += 1;
    }
    try t.expectEqual(@as(u32, 13), covered);
}

test "inkling2 fast decode: DFlash2 fast hold Q4 selector routes r64 to prefetched kernels" {
    try t.expectEqual(df2_fast.selectLinear(2304, 4, 8).?.kind, .sk4_r8_4kb);
    try t.expectEqual(df2_fast.selectLinear(2304, 8, 7).?.kind, .sk8_r8_4kb);
    try t.expectEqual(df2_fast.selectLinear(6912, 4, 16).?.kind, .sk4_pf_r16);
    try t.expectEqual(df2_fast.selectLinear(6912, 8, 28).?.kind, .sk8_8kb_pf_r32);
    // n < 4096 at 56 rows uses sk4_pf_r32 with grid_y = 2; wider sk4 and sk8 use prefetched r64.
    const o56 = df2_fast.selectLinear(2304, 4, 56).?;
    try t.expectEqual(o56.kind, .sk4_pf_r32);
    try t.expectEqual(@as(u32, 2), o56.grid_y);
    const w56 = df2_fast.selectLinear(6912, 4, 56).?;
    try t.expectEqual(w56.kind, .sk4_pf_r64);
    try t.expectEqual(@as(u32, 1), w56.grid_y);
    const s56 = df2_fast.selectLinear(2304, 8, 56).?;
    try t.expectEqual(s56.kind, .sk8_8kb_pf_r64);
    try t.expectEqual(@as(u32, 1), s56.grid_y);
    try t.expect(df2_fast.selectLinear(6912, 4, 65) == null);
    try t.expectEqual(df2_fast.selectHead(32768, 7).?.kind, .head_r8);
    try t.expectEqual(df2_fast.selectHead(32768, 14).?.kind, .head_pf_r16);
    try t.expectEqual(df2_fast.selectHead(32768, 28).?.kind, .head_pf_r32);
    const h56 = df2_fast.selectHead(32768, 56).?;
    try t.expectEqual(h56.kind, .head_pf_r64);
    try t.expectEqual(@as(u32, 1), h56.grid_y);
    try t.expect(df2_fast.selectHead(32768, 65) == null);
}
