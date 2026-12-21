//! Host unit tests for DeepSeek-V4.1 SiOQ CUDA launch configuration and guards.
const std = @import("std");
const sioq = @import("kernels_release_sioq.zig");
const parsePromptWindowRows = sioq.parsePromptWindowRows;
const cptFp8CtaGridX = sioq.cptFp8CtaGridX;
const cpt_fp8_gu_cta_max_grid = sioq.cpt_fp8_gu_cta_max_grid;
const cpt_fp8_dn_cta_max_grid = sioq.cpt_fp8_dn_cta_max_grid;
const hotTile = sioq.hotTile;
const hotTileR4 = sioq.hotTileR4;
const hotPfR4GridX = sioq.hotPfR4GridX;
const cptPfCtaGridX = sioq.cptPfCtaGridX;
const parseBoolFlag = sioq.parseBoolFlag;
const parseBoolFlagDefault = sioq.parseBoolFlagDefault;
const parseCptScaleMult = sioq.parseCptScaleMult;
const Ops = sioq.Ops;
const Functions = sioq.Functions;
const CptUp = sioq.CptUp;

test "dsv41 cuda sioq: TF_DS_PROMPT_WINDOW_ROWS defaults to 64 and accepts 16..128" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows(null));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows(""));
    try t.expectEqual(@as(u32, 16), parsePromptWindowRows("16"));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows(" 64 "));
    try t.expectEqual(@as(u32, 128), parsePromptWindowRows("128"));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows("15"));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows("129"));
    try t.expectEqual(@as(u32, 64), parsePromptWindowRows("bad"));
    // CPT-FP8 persistent CTA grid sizing (144 for BM64xBN64 GateUp, 96 for BM64xBN128 Down)
    try t.expectEqual(@as(u32, 144), cptFp8CtaGridX(2304, 64, 192, 512, 6, cpt_fp8_gu_cta_max_grid));
    try t.expectEqual(@as(u32, 96), cptFp8CtaGridX(5120, 128, 192, 512, 6, cpt_fp8_dn_cta_max_grid));
    try t.expectEqual(@as(u32, 10), cptFp8CtaGridX(128, 64, 4, 8, 2, cpt_fp8_gu_cta_max_grid));
    try t.expectEqual(@as(u32, 1), cptFp8CtaGridX(128, 128, 0, 0, 0, cpt_fp8_dn_cta_max_grid));
}

test "dsv41 cuda sioq: hot cp.async tile smem matches release ExCfg and flags honor defaults" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 26_368), hotTile(2, .decode).smem);
    try t.expectEqual(@as(u32, 17_664), hotTile(1, .decode).smem);
    try t.expectEqual(@as(u32, 69_632), hotTile(2, .prompt).smem);
    try t.expectEqual(@as(u32, 52_224), hotTile(1, .prompt).smem);
    try t.expect(hotTile(2, .prompt).smem <= 101_376);
    try t.expect(hotTile(1, .prompt).smem <= 101_376);
    // Default-false flag (TF_DS_CPT_DOWN_DEC1)
    try t.expect(!parseBoolFlag(null));
    try t.expect(!parseBoolFlag("0"));
    try t.expect(!parseBoolFlag("false"));
    try t.expect(parseBoolFlag("1"));
    try t.expect(parseBoolFlag(" true "));
    // Default-true flags (TF_DS_HOT_CPASYNC, TF_DS_CPT_PF_CTA) with =0 escape hatch
    try t.expect(parseBoolFlagDefault(null, true));
    try t.expect(parseBoolFlagDefault("", true));
    try t.expect(parseBoolFlagDefault("1", true));
    try t.expect(!parseBoolFlagDefault("0", true));
    try t.expect(!parseBoolFlagDefault(" false ", true));
    try t.expect(!parseBoolFlagDefault("off", true));
    // Persistent CPT prefill CTA grid sizing (capped at 96 = 2 CTAs/SM x 48 SMs on GB10)
    try t.expectEqual(@as(u32, 96), cptPfCtaGridX(2304, 192, 512, 6));
    try t.expectEqual(@as(u32, 96), cptPfCtaGridX(5120, 192, 512, 6));
    try t.expectEqual(@as(u32, 10), cptPfCtaGridX(128, 4, 8, 2));
    try t.expectEqual(@as(u32, 1), cptPfCtaGridX(64, 0, 0, 0));
}

test "dsv41 cuda sioq: R4 hot prefill SMEM and grid sizing" {
    const t = std.testing;
    // S-R4-2: hot_{gateup,down}_pf_r4 tiles fit <=48 KiB (2-3 CTAs/SM on GB10)
    const gu_r4 = hotTileR4(2);
    const dn_r4 = hotTileR4(1);
    try t.expectEqual(@as(u32, 64), gu_r4.pairs);
    try t.expectEqual(@as(u32, 64), gu_r4.cols);
    try t.expectEqual(@as(u32, 128), gu_r4.threads);
    try t.expectEqual(@as(u32, 26_752), gu_r4.smem);
    try t.expectEqual(@as(u32, 64), dn_r4.pairs);
    try t.expectEqual(@as(u32, 128), dn_r4.cols);
    try t.expectEqual(@as(u32, 256), dn_r4.threads);
    try t.expectEqual(@as(u32, 35_328), dn_r4.smem);
    try t.expect(gu_r4.smem * 3 <= 101_376);
    try t.expect(dn_r4.smem * 2 <= 101_376);
    try t.expectEqual(@as(u32, 288), hotPfR4GridX(2304, 192, 512, 6, 2));
    try t.expectEqual(@as(u32, 192), hotPfR4GridX(5120, 192, 512, 6, 1));
    try t.expectEqual(@as(u32, 10), hotPfR4GridX(256, 4, 32, 2, 1));
}

test "dsv41 cuda sioq: cptGateUp rejects mismatched cb_w1 != cb_w3 before launch" {
    const t = std.testing;
    const ops: Ops = .{ .f = undefined, .s = undefined };
    const p: CptUp = .{
        .w1 = 0,
        .s1 = 0,
        .w3 = 0,
        .s3 = 0,
        .x = 0,
        .wts = 0,
        .pair_tok = 0,
        .offs = 0,
        .active = 0,
        .nactive = 0,
        .act_out = 0,
        .per_expert_data_w1 = 0,
        .per_expert_data_w3 = 0,
        .per_expert_scale_w1 = 0,
        .per_expert_scale_w3 = 0,
        .hidden = 5120,
        .inter = 2304,
        .nslots = 192,
        .topk = 6,
        .rate_q4_w1 = 8,
        .rate_q4_w3 = 8,
        .state_bits_w1 = 12,
        .state_bits_w3 = 12,
        .cb_w1 = 2,
        .cb_w3 = 1,
        .limit = 10.0,
    };
    try t.expectError(error.Shape, ops.cptGateUp(p, 1, 1));
}

test "dsv41 cuda sioq: TF_DSV41_CPT_SCALE_MULT parses 3-tuple or scalar and fails closed to 1.0" {
    const t = std.testing;
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult(null));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult(""));
    try t.expectEqual([3]f32{ 1.05, 1.05, 1.05 }, parseCptScaleMult("1.05"));
    try t.expectEqual([3]f32{ 1.02, 1.04, 1.08 }, parseCptScaleMult(" 1.02 , 1.04 , 1.08 "));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("1.02,1.04"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("1.0,1.0,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("0,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("-1.0,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("nan,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("inf,1.0,1.0"));
    try t.expectEqual([3]f32{ 1.0, 1.0, 1.0 }, parseCptScaleMult("bad"));
}
