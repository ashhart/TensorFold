//! Exact production variants and compile options required in the runtime source inventory.
const std = @import("std");
const mtl = @import("metal");
const inventory = @import("root.zig");
const ks = @import("kernel_sources");
const Set = @import("set.zig").Set;
const t = std.testing;

fn expectSource(set: Set, text: []const u8, options: mtl.CompileOptions) !void {
    for (set.entries.items) |entry| {
        if (std.meta.eql(entry.options, options) and std.mem.eql(u8, entry.text, text)) return;
    }
    return error.MissingExactRuntimeSource;
}

fn expectEvery(set: Set, text: []const u8) !void {
    try expectSource(set, text, mtl.mlx());
}

test "Metal runtime source registry: pre-M5 Qwen27 joined attention is exact" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const set = try inventory.generate(a, false, 13);
    const attention = @import("../src/families/qwen27/simd_attention.zig");
    for ([_]bool{ false, true }) |paged| for ([_][2]u32{ .{ 6, 4 }, .{ 4, 4 }, .{ 8, 4 } }) |g| {
        try expectEvery(set, try attention.joined(a, false, false, g[0], g[1], paged));
    };
}

test "Metal runtime source registry: H3 and Ling standalone libraries preserve options" {
    const precise = mtl.CompileOptions{ .language = mtl.mlx().language, .math_functions = .precise };
    const encoder = @import("../kernels/metal/h3/image_encoder.zig").source;
    const prompt = @import("../kernels/metal/h3/prompt_kernels.zig").source;
    const decoder = @import("../kernels/metal/h3/image_decoder.zig").source;
    const ling = @import("../kernels/metal/ling/sources.zig");
    const ling_rt = @import("../kernels/metal/ling_sources.zig");
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        try expectSource(set, encoder, precise);
        try expectEvery(set, prompt);
        try expectEvery(set, decoder);
        try expectEvery(set, ling.route);
        try expectEvery(set, ling.mla);
        try expectEvery(set, ling.ops);
        try expectEvery(set, ling.bf16_proj);
        try expectEvery(set, ling.csa_indexer);
        try expectEvery(set, ling.moe_fp8_nax);
        try expectEvery(set, ling.moe_exl3_nax);
        try expectEvery(set, ling.moe_fitq2);
        try expectEvery(set, ling.bikda);
        try expectEvery(set, ling.dspark);
        try expectEvery(set, try ling_rt.withKimiCommon(arena.allocator(), ling.ling_kda));
        try expectEvery(set, ling_rt.tfq6_dense);
        try expectEvery(set, ling_rt.tfq6_moe);
        if (units) {
            try expectEvery(set, ling.bf16_nax);
            try expectEvery(set, ling.mla_nax_proj);
            try expectEvery(set, ling.moe_bf16_nax);
        }
        try expectEvery(set, ks.lfm3);
    }
}

test "Metal runtime source registry: Flash Next scale-index variants match both loaders" {
    const experts4 = @import("../src/families/flashnext/experts4.zig");
    const mb2 = @import("../src/families/flashnext/gx_mb2.zig");
    const prompt_index = @import("../src/families/flashnext/prompt_index_source.zig");
    const qmmw = @import("../src/core/qmmw_source.zig");
    const precision = @import("../src/core/attention_precision.zig");
    const fsr = @import("../src/families/flashnext/fsr_prompt_source.zig");
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const set = try inventory.generate(a, units, if (units) 17 else 13);
        const grouped = try experts4.indexedGrouped(a, ks.flashnext_gx);
        try expectEvery(set, grouped);
        try expectEvery(set, try mb2.text(a, grouped, true));
        for ([_]bool{ false, true }) |ssd| {
            const body = if (ssd) try fsr.patch(a, ks.flashnext_qmmw, true) else ks.flashnext_qmmw;
            const indexed = try prompt_index.patch(a, body);
            const specialized = try qmmw.source(a, indexed, 4, 32);
            try expectEvery(set, try precision.source(a, units, specialized, ks.nax, false));
        }
    }
}

test "Metal runtime source registry: raw Hy4 elementwise is present on pre-M5 and tensor units" {
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        try expectEvery(set, ks.elementwise);
    }
}

test "Metal runtime source registry: both TP synchronization libraries retain identical arithmetic" {
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        const tp = @import("../src/families/flashnext/tp_source.zig");
        try expectEvery(set, tp.source);
        try expectEvery(set, tp.host_source);
    }
}

test "Metal runtime source registry: DeepSeek-V4.1 NAX attention sources are exact" {
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        try expectEvery(set, ks.dsv41.mv_mma);
        if (units) try expectEvery(set, ks.dsv41.csa2_nax);
    }
}

test "Metal runtime source registry: Dory prompt attention has a sliding ring for every RAM tier" {
    const dm = @import("../src/families/dory/metal_model.zig");
    const st = @import("../src/families/dory/metal_state.zig");
    const c = @import("models.zig").dory_config;
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const device = mtl.Device{ .units = units, .gen = if (units) 17 else 13 };
        const set = try inventory.generate(a, units, device.gen);
        try expectEvery(set, try dm.attentionSource(device, a, c, 0, false));
        for (st.prompt_row_tiers) |rows| try expectEvery(set, try dm.attentionSource(device, a, c, st.slidingRing(c.window, rows), true));
    }
}

test "Metal runtime source registry: Ozaki dense, MoE, and small-row libraries include every served kernel" {
    const dense = ks.core_exl3_rows ++ ks.core_exl3_tensorops_dense ++ ks.ozaki_int8 ++
        ks.ozaki_int8_s8 ++ ks.ozaki_dense;
    const small_src = ks.ozaki_int8 ++ ks.ozaki_small;
    const moe_src = ks.core_exl3_rows ++ ks.core_exl3_tensorops_dense ++ ks.ozaki_int8 ++
        ks.ozaki_moe ++ ks.ozaki_moe_b2;
    const moe_small_src = ks.ozaki_int8 ++ ks.ozaki_moe_small;
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        try expectEvery(set, dense);
        try expectEvery(set, small_src);
        try expectEvery(set, moe_src);
        try expectEvery(set, moe_small_src);
    }
    for ([_][]const u8{
        "tf_ozaki_rot_enc_x_s8_v2",         "tf_ozaki_rot_enc_x_s8_v2_k8192",     "tf_ozaki_rot_enc_x_s8_v2_b",     "tf_ozaki_rot_enc_x_s8_v2_k8192_b",
        "tf_ozaki_crt_ulong_rotate_out_s8", "tf_ozaki_crt_ulong_rotate_out_s8_b", "tf_ozaki_crt_ulong_vec_s8",      "tf_ozaki_crt_ulong_vec_s8_b",
        "tf_ozaki_fixup_s8",                "tf_ozaki_fixup_s8_k8192",            "tf_ozaki_fixup_s8_b",            "tf_ozaki_fixup_s8_k8192_b",
        "tf_on_unpack_encode_h10_n_s8",     "tf_on_unpack_encode_h12_n_s8",       "tf_on_unpack_encode_h10_n_s8_b", "tf_on_unpack_encode_h12_n_s8_b",
        "tf_on_mm_128x64x128_4_n",          "tf_on_mm_64x128x128_4_n",            "tf_on_mm_128x64x128_4_n_b",      "tf_on_mm_64x128x128_4_n_b",
        "tf_ozaki_tile_need",               "tf_ozaki_tile_need_b",               "tf_on_col_norm_h10",             "tf_on_col_norm_h12",
    }) |name| try t.expect(std.mem.indexOf(u8, dense, name) != null);
    for ([_][]const u8{
        "tf_ozaki_small_r1_h8",            "tf_ozaki_small_r2_h8",           "tf_ozaki_small_r4_h8",
        "tf_ozaki_small_r1_h10",           "tf_ozaki_small_r2_h10",          "tf_ozaki_small_r4_h10",
        "tf_ozaki_small_r1_h12",           "tf_ozaki_small_r2_h12",          "tf_ozaki_small_r4_h12",
        "tf_ozaki_small_out_r1_h8",        "tf_ozaki_small_out_r2_h8",       "tf_ozaki_small_out_r4_h8",
        "tf_ozaki_small_out_r1_h10",       "tf_ozaki_small_out_r2_h10",      "tf_ozaki_small_out_r4_h10",
        "tf_ozaki_small_out_r1_h12",       "tf_ozaki_small_out_r2_h12",      "tf_ozaki_small_out_r4_h12",
        "tf_ozaki_small_fixup",            "tf_ozaki_small_out_fixup",       "tf_ozaki_small_rot_out",
        "tf_ozaki_small_swiglu",           "tf_ozaki_small_batch_r1_h8",     "tf_ozaki_small_batch_r2_h8",
        "tf_ozaki_small_batch_r4_h8",      "tf_ozaki_small_batch_r1_h10",    "tf_ozaki_small_batch_r2_h10",
        "tf_ozaki_small_batch_r4_h10",     "tf_ozaki_small_batch_r1_h12",    "tf_ozaki_small_batch_r2_h12",
        "tf_ozaki_small_batch_r4_h12",     "tf_ozaki_small_batch_rot_out",   "tf_ozaki_small_rot_enc",
        "tf_ozaki_small_batch_rot_enc",    "tf_ozaki_small_pre16_h8",        "tf_ozaki_small_pre16_h10",
        "tf_ozaki_small_pre16_h12",        "tf_ozaki_small_pre_r4_h8",       "tf_ozaki_small_pre_r4_h10",
        "tf_ozaki_small_pre_r4_h12",       "tf_ozaki_small_pre_r8_h8",       "tf_ozaki_small_pre_r8_h10",
        "tf_ozaki_small_pre_r8_h12",       "tf_ozaki_small_batch_pre16_h8",  "tf_ozaki_small_batch_pre16_h10",
        "tf_ozaki_small_batch_pre16_h12",  "tf_ozaki_small_batch_pre_r4_h8", "tf_ozaki_small_batch_pre_r4_h10",
        "tf_ozaki_small_batch_pre_r4_h12", "tf_ozaki_small_batch_pre_r8_h8", "tf_ozaki_small_batch_pre_r8_h10",
        "tf_ozaki_small_batch_pre_r8_h12",
    }) |name| try t.expect(std.mem.indexOf(u8, small_src, name) != null);
    for ([_][]const u8{
        "tf_ozaki_moe_plan",                 "tf_ozaki_moe_rot_enc_x_5120",       "tf_ozaki_moe_tile_need",
        "tf_ozaki_moe_fixup_b2",             "tf_ozaki_moe_act_rot_enc_2304",     "tf_ozaki_moe_rot_combine",
        "tf_ozaki_moe_gemm_h5_bm32_b2",      "tf_ozaki_moe_gemm_h5_bm16_b2",      "tf_ozaki_moe_gemm_h6_bm32_b2",
        "tf_ozaki_moe_gemm_h6_bm16_b2",      "tf_ozaki_moe_gemm_h5_bm32_b2_high", "tf_ozaki_moe_gemm_h5_bm16_b2_high",
        "tf_ozaki_moe_gemm_h6_bm32_b2_high", "tf_ozaki_moe_gemm_h6_bm16_b2_high",
    }) |name| try t.expect(std.mem.indexOf(u8, moe_src, name) != null);
    for ([_][]const u8{
        "tf_oz_moe_s_plan",     "tf_oz_moe_s_rot_enc",  "tf_oz_moe_s_r1_h6",
        "tf_oz_moe_s_r1_h5",    "tf_oz_moe_s_r1_h8",    "tf_oz_moe_s_multi_h6",
        "tf_oz_moe_s_multi_h5", "tf_oz_moe_s_multi_h8", "tf_oz_moe_s_swiglu_enc",
        "tf_oz_moe_s_combine",  "tf_oz_moe_s_combpost",
    }) |name| try t.expect(std.mem.indexOf(u8, moe_small_src, name) != null);
}
