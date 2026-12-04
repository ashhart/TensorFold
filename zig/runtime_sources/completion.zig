//! Production libraries whose loaders assemble sources outside the main family catalogs.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const Set = @import("set.zig").Set;

fn precise() mtl.CompileOptions {
    return .{ .language = mtl.mlx().language, .math_functions = .precise };
}

pub fn add(s: *Set, device: mtl.Device) !void {
    try direct(s);
    try deepseek(s);
    try hy4(s, device);
    try flashnext(s);
    try vision(s);
    try ricursive(s);
    try flint(s);
    try glm(s);
    try inkling2(s);
}

fn direct(s: *Set) !void {
    try s.raw("core", "core_exl3_rows", ks.core_exl3_rows);
    try s.raw("core", "core_exl3_walk", ks.core_exl3_walk);
    try s.rawFrom("core", "ozaki-dense", &.{
        ks.core_exl3_rows, ks.core_exl3_tensorops_dense, ks.ozaki_int8,
        ks.ozaki_int8_s8,  ks.ozaki_dense,
    }, ks.core_exl3_rows ++ ks.core_exl3_tensorops_dense ++
        ks.ozaki_int8 ++ ks.ozaki_int8_s8 ++ ks.ozaki_dense);
    try s.rawFrom("core", "ozaki-small", &.{
        ks.ozaki_int8, ks.ozaki_small,
    }, ks.ozaki_int8 ++ ks.ozaki_small);
    try s.rawFrom("core", "ozaki-moe", &.{
        ks.core_exl3_rows, ks.core_exl3_tensorops_dense, ks.ozaki_int8,
        ks.ozaki_moe,      ks.ozaki_moe_b2,
    }, ks.core_exl3_rows ++ ks.core_exl3_tensorops_dense ++
        ks.ozaki_int8 ++ ks.ozaki_moe ++ ks.ozaki_moe_b2);
    try s.rawFrom("core", "ozaki-moe-small", &.{
        ks.ozaki_int8, ks.ozaki_moe_small,
    }, ks.ozaki_int8 ++ ks.ozaki_moe_small);
    inline for (.{
        "hy4_flash_indexpool",
        "hy4_flash_index_recall",
        "hy4_flash_index_build",
        "hy4_flash_attention_sink",
        "hy4_flash_mla_project",
        "hy4_flash_mla_attention",
        "hy4_flash_ihc",
        "hy4_flash_engram",
        "hy4_flash_affine_experts",
        "hy4_flash_expert_tiles",
        "hy4_flash_tensor_dispatch",
        "hy4_flash_bf16",
        "hy4_flash_fitq2",
    }) |name| try s.raw("hy4-flash", name, @field(ks, name));
    try s.raw("lfm3", "lfm3_vision", ks.lfm3_vision);
    try s.raw("uocr", "uocr", ks.uocr);
    try s.raw("uocr", "uocr_decoder", ks.uocr_decoder);
    try s.add("qwen3", "qwen3_heads", ks.qwen3_heads, precise());
    inline for (.{ "glm_draft_topk", "glm_draft_accept", "glm_draft_follow", "glm_dflash_opt" }) |name|
        try s.raw("glm-dflash2", name, @field(ks, name));
}

fn deepseek(s: *Set) !void {
    try s.raw("deepseek-v41", "mv_mma", ks.dsv41.mv_mma);
    try s.raw("deepseek-v41", "vision", ks.dsv41.vision);
    try s.rawFrom("deepseek-v41", "experts_exl3", &.{ ks.core_exl3_projection, ks.dsv41.experts_exl3 }, @import("../src/families/deepseek_v41/metal/experts_exl3.zig").text);
    try s.rawFrom("deepseek-v41", "experts_exl3_lean", &.{ ks.core_exl3_projection, ks.dsv41.experts_exl3, ks.dsv41.experts_exl3_lean }, @import("../src/families/deepseek_v41/metal/experts_exl3.zig").lean_text);
    const x3x = @import("../src/families/deepseek_v41/metal/exl3_exact_dense.zig");
    try s.rawFrom("deepseek-v41", "exl3_exact_units", &.{ ks.core_exl3_nax, ks.dsv41.exl3_exact_units }, x3x.units_text);
    try s.rawFrom("deepseek-v41", "exl3_exact_walk", &.{ ks.core_exl3_walk, ks.dsv41.exl3_exact_walk }, x3x.walk_text);
    const x3r = @import("../src/families/deepseek_v41/metal/exl3_round_dense.zig");
    try s.rawFrom("deepseek-v41", "exl3_round_units", &.{ ks.core_exl3_nax, ks.dsv41.exl3_exact_units, ks.dsv41.exl3_round_units }, x3r.units_text);
    try s.rawFrom("deepseek-v41", "exl3_round_wide", &.{ ks.core_exl3_walk, ks.dsv41.exl3_round_wide, ks.dsv41.exl3_round_row }, x3r.wide_text);
    try s.rawFrom("deepseek-v41", "early", &.{ ks.dsv41.keyed, ks.dsv41.early }, ks.dsv41.keyed ++ ks.dsv41.early);
    try s.rawFrom("deepseek-v41", "markov", &.{ ks.dsv41.keyed, ks.dsv41.markov }, ks.dsv41.keyed ++ ks.dsv41.markov);
    try s.rawFrom("deepseek-v41", "early_filtered", &.{ ks.dsv41.keyed, ks.dsv41.early_filtered }, ks.dsv41.keyed ++ ks.dsv41.early_filtered);
    try s.raw("deepseek-v41", "dspark_attn", ks.dsv41.dspark_attn);
}

fn hy4(s: *Set, device: mtl.Device) !void {
    try s.fragments("hy4-flash", "hy4_flash_mla_nax", ks.hy4_flash_mla_nax);
    try s.fragments("hy4-flash", "hy4_flash_mla_lists_nax", ks.hy4_flash_mla_lists_nax);
    try s.fragments("hy4-flash", "hy4_flash_index_scores_nax", ks.hy4_flash_index_scores_nax);
    try s.rawFrom("hy4-flash", "rows", &.{ ks.core_row_projection, ks.hy4_flash_rows }, try std.mem.concat(s.a, u8, &.{
        @import("../src/core/row_projection.zig").source(true),
        ks.hy4_flash_rows,
    }));

    const contracts = @import("../src/families/hy4_flash/contract_exports.zig");
    const parsed = try @import("../src/families/hy4_flash/config.zig").parse(s.a, contracts.config_json);
    defer parsed.deinit();
    const t = parsed.value.text_config;
    const routed = @import("../src/families/hy4_flash/metal_routed.zig");
    const route = @import("../src/core/moe_route.zig");
    const core = try route.source(s.a, .{
        .hidden = t.hidden_size,
        .experts = t.n_routed_experts,
        .topk = t.num_experts_per_tok,
        .max_rows = routed.max_rows,
    });
    try s.rawFrom("hy4-flash", "route-rows", &.{ ks.core_moe_route, ks.hy4_flash_route_rows }, try std.mem.concat(s.a, u8, &.{ core, ks.hy4_flash_route_rows }));
    for ([_]u8{ 4, 8 }) |bits|
        try s.rawFrom("hy4-flash", try std.fmt.allocPrint(s.a, "tensor-experts-b{d}", .{bits}), &.{ ks.core_affine_mm, ks.core_affine_nonfinite, ks.nax }, try @import("../src/core/affine_mm.zig").source(device, s.a, .{
            .bits = bits,
            .group = 64,
            .out_f32 = true,
            .glu = .clipped_silu,
            .mapped_experts = true,
        }));
}

fn flashnext(s: *Set) !void {
    try s.rawFrom("flashnext", "tfq3", &.{ ks.flashnext_tfq3.common, ks.flashnext_tfq3.moe_mv, ks.flashnext_tfq3.moe_decode, ks.flashnext_tfq3.prefill, ks.nax }, try @import("../src/families/flashnext/tfq3.zig").buildSource(s.a, s.units));
    const vision_contract = @import("../src/families/flashnext/vision_contract.zig");
    for ([_]vision_contract.Which{ .mrope, .target, .pooled, .absolute, .positioned }) |which|
        try s.rawFrom("flashnext-probe", @tagName(which), &.{ks.flashnext_rotary_sweep}, try std.mem.concat(s.a, u8, &.{ vision_contract.source(which), "\n", ks.flashnext_rotary_sweep }));
}

fn vision(s: *Set) !void {
    try s.fragments("idol", "idol", ks.idol);
    try s.fragments("idol", "idol_dino", ks.idol_dino);
    try s.fragments("idol", "idol_decoder", ks.idol_decoder);
    try s.raw("idol", "idol_vae", ks.idol_vae);
    try s.raw("idol", "idol_birefnet", ks.idol_birefnet);
    try s.fragments("moss-image", "moss_image", ks.moss_image);
    try s.fragments("moss-image", "moss_image_decoder", ks.moss_image_decoder);
}

fn ricursive(s: *Set) !void {
    const contracts = @import("../src/families/ricursive/contracts.zig");
    const model = @import("../src/families/ricursive/model.zig");
    try s.addFrom("ricursive", "ricursive_glue", &.{ks.ricursive_glue}, try contracts.glueSource(s.a), precise());
    try s.addFrom("ricursive", "llama_glue", &.{ks.llama_glue}, try model.glueSource(s.a, "#define LL_DH {d}\n{s}", ks.llama_glue), precise());
    const head = try contracts.attentionHeader(s.a);
    try s.fragmentsFrom("ricursive", "attention", &.{ks.ricursive_attention_nax}, try std.mem.concat(s.a, u8, &.{ head, ks.ricursive_attention_nax }));
    try s.add("ricursive", "ricursive_fp4", ks.ricursive_fp4, precise());
    try s.fragments("ricursive", "ricursive_fp4_gemm", ks.ricursive_fp4_gemm);
    try s.add("ricursive", "ricursive_dflash2", ks.ricursive_dflash2, precise());
}

fn flint(s: *Set) !void {
    const config = @import("../src/families/flint/config.zig");
    const state = @import("../src/families/flint/state.zig");
    const c: config.Config = .{};
    try s.add("flint", "flint_glue", ks.flint_glue, precise());
    try s.addFrom("flint", "route", &.{ks.core_moe_route}, try @import("../src/core/moe_route.zig").source(s.a, .{
        .hidden = c.hidden,
        .experts = c.experts,
        .topk = c.topk,
        .round_logits = true,
    }), precise());
    for ([_]bool{ true, false }) |sliding| {
        const head = try std.fmt.allocPrint(s.a, "#define DH {d}\n#define NQ {d}\n#define G {d}\n#define KVH {d}\n#define WINDOW {d}\n#define RING {d}\n#define SCALE {e}f\n", .{
            c.head_dim,
            c.heads,
            c.heads / c.kv_heads,
            c.kv_heads,
            if (sliding) c.window else 0,
            if (sliding) state.slidingRing(&c) else 0,
            1.0 / @sqrt(@as(f64, @floatFromInt(c.head_dim))),
        });
        try s.fragmentsFrom("flint", if (sliding) "attention-sliding" else "attention-full", &.{ks.flint_attention_nax}, try std.mem.concat(s.a, u8, &.{ head, ks.flint_attention_nax }));
    }
    for (ks.nemotron.all) |kernel| if (std.mem.eql(u8, kernel.key, "sample")) {
        const vocab = try std.fmt.allocPrint(s.a, "constexpr int V = {d};", .{c.vocab});
        try s.rawFrom("flint", "sampler", &.{kernel.source}, try std.mem.replaceOwned(u8, s.a, kernel.source, "constexpr int V = 131072;", vocab));
        break;
    };
    try s.rawFrom("flint", "row-projection", &.{ks.core_row_projection}, @import("../src/core/row_projection.zig").source(s.units));
}

fn glm(s: *Set) !void {
    const stock = @import("../src/families/glm/metal_dflash_config.zig").stock;
    const attention = try @import("../src/families/glm/metal_dflash_attention.zig").source(s.a, .{
        .heads = stock.heads,
        .kv_heads = stock.kv_heads,
        .dim = stock.head_dim,
    });
    try s.addFrom("glm-dflash2", "glm_draft_attention", &.{ks.glm_draft_attention}, attention, precise());
    const wide = @import("../src/families/glm/wide.zig");
    try s.rawFrom("glm", "tfq3", &.{ ks.glm_tfq3.header, ks.glm_glue, ks.glm_tfq3.common, ks.glm_tfq3.moe_mv, ks.glm_tfq3.moe_decode, ks.glm_tfq3.dense_decode, ks.glm_tfq3.prefill, ks.nax }, try @import("../src/families/glm/tfq3.zig").buildSource(s.a, s.units, wide.glue_math));
    const m3_def = if (s.units) "" else "#define TF_GLM_M3_FAST 1\n";
    const kda = comptime @import("../src/families/glm/kernels.zig").generatedSource("kda_rows");
    try s.rawFrom("glm", "tfq3-kda-q8", &.{ kda, ks.glm_kda_prompt, ks.glm_kda_window, ks.glm_kda_parts, ks.glm_tfq3.kda_q8 }, try std.mem.concat(s.a, u8, &.{
        kda,
        m3_def,
        ks.glm_kda_prompt,
        ks.glm_kda_window,
        ks.glm_kda_parts,
        ks.glm_tfq3.kda_q8,
    }));
}

fn inkling2(s: *Set) !void {
    const src = @import("inkling2_metal");
    try s.raw("inkling2", "attention", src.attention);
    try s.raw("inkling2", if (s.units) "prompt_attention" else "prompt_attention_pre_m5", if (s.units) src.prompt_attention else src.prompt_attention_pre_m5);
    try s.raw("inkling2", "dense_tiled", src.dense_tiled);
    if (!s.units) try s.raw("inkling2", "dense_mma", src.dense_mma);
    inline for (.{ "experts", "experts_mma", "loop", "loop_mma", "tree", "small_ops", "runtime", "sample" }) |name|
        try s.raw("inkling2", name, @field(src, name));
    try s.rawFrom("inkling2", "glue", &.{ ks.inkling2_glue, src.glue }, src.glue);
    try s.raw("inkling2", "route_select", src.route_select);
    try s.raw("inkling2", "tfq3", ks.inkling2_tfq3);
    try s.fragments("inkling2", "vision", src.vision);
    try s.add("inkling2", "affine4", src.affine4, precise());
    try s.add("inkling2", "inkling2_dflash2", src.inkling2_dflash2, precise());
    try s.add("inkling2", "inkling2_semiar", src.inkling2_semiar, precise());
    if (s.units) try s.raw("inkling2", "experts_units", src.experts_units);
    try s.add("inkling2", if (s.units) "inkling2_dflash2_fast" else "inkling2_dflash2_fast_pre_m5", if (s.units) src.inkling2_dflash2_fast else src.inkling2_dflash2_fast_pre_m5, precise());
    try s.raw("inkling2", if (s.units) "inkling2_dspark" else "inkling2_dspark_pre_m5", if (s.units) src.inkling2_dspark else src.inkling2_dspark_pre_m5);
    if (s.units) try s.raw("inkling2", "inkling2_dspark_units", src.inkling2_dspark_units);
    try s.raw("inkling2", if (s.units) "inkling2_small_dspark" else "inkling2_small_dspark_pre_m5", if (s.units) src.inkling2_small_dspark else src.inkling2_small_dspark_pre_m5);
}
