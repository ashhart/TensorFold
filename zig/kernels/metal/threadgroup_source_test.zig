//! Host source checks for complete Inkling libraries and declaration reservation edits.
const std = @import("std");
const guard = @import("threadgroup_source.zig");
const ink = @import("inkling2_sources.zig");
const attribute = "[[max_total_threads_per_threadgroup(256)]]\n";

fn check(source: []const u8, expected: []const u8) !void {
    const out = try std.testing.allocator.alloc(u8, source.len);
    defer std.testing.allocator.free(out);
    const len = try guard.write(source, out);
    try std.testing.expectEqualStrings(expected, out[0..len]);
}

test "Inkling assembled runtime has one reservation per kernel including convolution entries" {
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, ink.runtime, attribute ++ attribute));
    try std.testing.expectEqualStrings(ink.runtime, @import("sources.zig").inkling2_runtime);
}

test "Inkling 2 and EXL3 assemble identical DSpark tensor-unit shaders" {
    const exl3 = @import("inkling2_exl3_sources.zig");
    try std.testing.expectEqualStrings(ink.inkling2_dspark_units, exl3.inkling2_dspark_units);
}

test "equal reservations collapse without altering kernel bodies or unrelated source bytes" {
    const body = "kernel void k() { int x = 2; x += 3; }\n";
    try check(attribute ++ attribute ++ body, attribute ++ body);
    try std.testing.expectEqualStrings(attribute ++ body, guard.normalize(attribute ++ attribute ++ body));
    try check(attribute ++ attribute ++ attribute ++ body, attribute ++ body);
    const combined = "[[kernel, max_total_threads_per_threadgroup(256)]] void k() {}\n";
    try check(attribute ++ combined, combined);
    try check(combined ++ attribute ++ body, combined ++ attribute ++ body);
    try check("[[kernel, max_total_threads_per_threadgroup(256)]]\n" ++ attribute ++ "void k() {}", "[[kernel, max_total_threads_per_threadgroup(256)]]\nvoid k() {}");
}

test "conflicting and malformed reservations are refused" {
    const inputs = [_][]const u8{
        attribute ++ "[[max_total_threads_per_threadgroup(128)]] kernel void k() {}",
        "[[kernel, max_total_threads_per_threadgroup(128)]]\n" ++ attribute ++ "void k() {}",
    };
    var out: [512]u8 = undefined;
    for (inputs) |source| try std.testing.expectError(error.ConflictingThreadgroupReservation, guard.write(source, &out));
    try std.testing.expectError(error.RepeatedCombinedReservation, guard.write("[[kernel, max_total_threads_per_threadgroup(256), max_total_threads_per_threadgroup(256)]] void k() {}", &out));
    try std.testing.expectError(error.BadMetalSource, guard.write("[[max_total_threads_per_threadgroup()]] kernel void k() {}", &out));
}

test "comments strings nested expressions and declaration boundaries do not create false reservations" {
    const head = "[[max_total_threads_per_threadgroup((8 * 32))]]\n";
    const spaced = "[[max_total_threads_per_threadgroup((8*32))]]\n";
    const body = "kernel void k() { const char* s = \"[[max_total_threads_per_threadgroup(1)]]\"; }\n";
    const comment = "/" ++ "* }; max_total_threads_per_threadgroup(1) */\n";
    try check(head ++ comment ++ spaced ++ body, head ++ comment ++ body);
    try check(head ++ body ++ "// max_total_threads_per_threadgroup(1)\n" ++ head ++ body, head ++ body ++ "// max_total_threads_per_threadgroup(1)\n" ++ head ++ body);
}

test "every complete Inkling library is unchanged by a second reservation check" {
    inline for (@typeInfo(ink).@"struct".decl_names) |decl| {
        const source = @field(ink, decl);
        try check(source, source);
    }
}

test "LFM2 masked builder preserves one existing reservation on either side of the kernel marker" {
    const masked = @import("lfm2/prompt_masked.zig");
    const before = "[[max_total_threads_per_threadgroup(128)]]\n" ++ "[[kernel]]";
    const after = "[[kernel]] [[max_total_threads_per_threadgroup(128)]]";
    const with_before = comptime blk: {
        @setEvalBranchQuota(20_000_000);
        const at = std.mem.indexOf(u8, masked.original, "[[kernel]]").?;
        break :blk masked.original[0..at] ++ before ++ masked.original[at + "[[kernel]]".len ..];
    };
    const with_after = comptime blk: {
        @setEvalBranchQuota(20_000_000);
        const at = std.mem.indexOf(u8, masked.original, "[[kernel]]").?;
        break :blk masked.original[0..at] ++ after ++ masked.original[at + "[[kernel]]".len ..];
    };
    const count = "max_total_threads_per_threadgroup(128)";
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, masked.build(with_before), count));
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, masked.build(with_after), count));
    try check(masked.source, masked.source);
}

test "packed Nemotron templates and AOT translation unit instantiate all 36 host_names" {
    const nemotron = @import("nemotron/kernels.zig");
    const packed_aot = @embedFile("nemotron/coop_packed.metal");
    var packed_count: usize = 0;
    for (nemotron.all) |kernel| {
        const is_packed = std.mem.startsWith(u8, kernel.key, "coop_") or std.mem.startsWith(u8, kernel.key, "up_relu2_");
        const has_uint4b = std.mem.indexOf(u8, kernel.source, "uint4b_format") != null;
        try std.testing.expectEqual(is_packed, has_uint4b);
        if (!is_packed) continue;
        packed_count += 1;
        var needle_buf: [256]u8 = undefined;
        const needle = try std.fmt.bufPrint(&needle_buf, "[[host_name(\"{s}\")]]", .{kernel.function});
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, needle));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, packed_aot, needle));
    }
    try std.testing.expectEqual(@as(usize, 36), packed_count);
    try std.testing.expectEqual(packed_count, std.mem.count(u8, packed_aot, "[[host_name(\""));
}

test "Nemotron xsum and sample entries instantiate shared templates and remove per-variant files" {
    const nemotron = @import("nemotron/kernels.zig");
    var xsum_count: usize = 0;
    var sample_count: usize = 0;
    for (nemotron.all) |kernel| {
        if (std.mem.startsWith(u8, kernel.key, "xsum_")) {
            xsum_count += 1;
            const k = kernel.key["xsum_".len..];
            var inst_buf: [256]u8 = undefined;
            const inst = try std.fmt.bufPrint(&inst_buf, "[[host_name(\"{s}\")]] [[kernel]] decltype(nemotron_lane_qmm_xsum<{s}>) nemotron_lane_qmm_xsum<{s}>;", .{ kernel.function, k, k });
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, inst));
        } else if (std.mem.eql(u8, kernel.key, "sample")) {
            sample_count += 1;
            try std.testing.expect(std.mem.startsWith(u8, kernel.source, "#define TF_SAMPLE_FN "));
            try std.testing.expect(std.mem.indexOf(u8, kernel.source, "#define TF_SAMPLE_IDS 1") == null);
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, kernel.function));
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, "constexpr int V = 131072;"));
        } else if (std.mem.eql(u8, kernel.key, "sample_ids")) {
            sample_count += 1;
            try std.testing.expect(std.mem.indexOf(u8, kernel.source, "#define TF_SAMPLE_IDS 1\n") != null);
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, kernel.function));
        }
    }
    try std.testing.expectEqual(@as(usize, 4), xsum_count);
    try std.testing.expectEqual(@as(usize, 2), sample_count);
    for ([_][]const u8{
        "zig/kernels/metal/nemotron/xsum_2688.metal",
        "zig/kernels/metal/nemotron/xsum_3712.metal",
        "zig/kernels/metal/nemotron/xsum_4096.metal",
        "zig/kernels/metal/nemotron/xsum_5376.metal",
        "zig/kernels/metal/nemotron/sample_ids.metal",
    }) |removed| {
        try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, removed, .{}));
    }
}

test "FlashNext and GLM TFQ3 share routed moe_mv helpers without keeping duplicate file" {
    const flashnext_tfq3 = @import("flashnext_tfq3/sources.zig");
    const glm_tfq3 = @import("glm_tfq3/sources.zig");
    try std.testing.expect(std.mem.startsWith(u8, flashnext_tfq3.moe_mv, "#define TF_PW_V3_TABLES FnPwV3Tables\n"));
    try std.testing.expect(std.mem.endsWith(u8, flashnext_tfq3.moe_mv, "#undef TF_PW_V3_TABLES\n"));
    try std.testing.expect(std.mem.indexOf(u8, flashnext_tfq3.moe_mv, "pw_mv_nosplit1_4b") == null);
    try std.testing.expect(std.mem.startsWith(u8, glm_tfq3.moe_mv, "#define TF_PW_V3_TABLES PwV3Tables\n"));
    for ([_][]const u8{
        "inline void pw_mv_nosplit1_5b(",
        "inline void pw_mv_nosplit4_5b(",
        "inline void pw_mv_nosplit1(",
        "inline void pw_mv_nosplit2(",
        "inline void pw_mv_nosplit4(",
    }) |sym| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, flashnext_tfq3.moe_mv, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, glm_tfq3.moe_mv, sym));
    }
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, glm_tfq3.moe_mv, "inline void pw_mv_nosplit1_4b("));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, glm_tfq3.moe_mv, "inline void pw_mv_nosplit4_4b("));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, "zig/kernels/metal/flashnext_tfq3/moe_mv.metal", .{}));
}

test "FlashNext and GLM TFQ3 share common decoders and prefill tile helpers" {
    const flashnext_tfq3 = @import("flashnext_tfq3/sources.zig");
    const glm_tfq3 = @import("glm_tfq3/sources.zig");
    try std.testing.expect(std.mem.startsWith(u8, flashnext_tfq3.prefill, "#define TF_PW_V3_TABLES FnPwV3Tables\n"));
    try std.testing.expect(std.mem.startsWith(u8, glm_tfq3.prefill, "#define TF_PW_V3_TABLES PwV3Tables\n"));
    for ([_][]const u8{
        "inline short2 pw_frag_home(",
        "inline float pw_sgn(",
        "inline void pw_fwht128_simd4(",
        "inline void pw_v3_q8_4b(",
        "inline void pw_v3_q8_3b(",
        "inline void pw_v3_q8_5b(",
        "#undef TF_PW_EXPERT_META\n#undef TF_PW_V3_TABLES\n",
    }) |sym| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, flashnext_tfq3.common, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, glm_tfq3.common, sym));
    }
    try std.testing.expect(std.mem.indexOf(u8, flashnext_tfq3.common, "isfinite(v)") != null);
    try std.testing.expect(std.mem.indexOf(u8, flashnext_tfq3.common, "dot(float4(q0), xv)") != null);
    try std.testing.expect(std.mem.indexOf(u8, glm_tfq3.common, "pw_fdot(") != null);
    try std.testing.expect(std.mem.indexOf(u8, glm_tfq3.common, "pw_sr0(") != null);
    for ([_][]const u8{
        "inline void pw_tile_4b(",
        "inline void pw_tile_3b(",
        "inline void pw_tile_5b(",
        "inline void pw_stage_b(",
        "#define PW_NAX_BC_4B(",
        "#define PW_NAX_BC_5B(",
        "#define PW_NAX_BC_3B(",
        "#define PW_NAX_STORE_TILE(",
        "#define PW_TILE_SCAN_BODY(",
    }) |sym| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, flashnext_tfq3.prefill, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, glm_tfq3.prefill, sym));
    }
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, flashnext_tfq3.prefill, "#define PW_NAX_STEP32("));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, glm_tfq3.prefill, "#define PW_NAX_STEP32("));
    for ([_][]const u8{ "FN_PW_UNROLL", "FN_NAX_STEP32", "FN_NAX_SCALE_ACC" }) |old| {
        try std.testing.expect(std.mem.indexOf(u8, flashnext_tfq3.prefill, old) == null);
        try std.testing.expect(std.mem.indexOf(u8, flashnext_tfq3.common, old) == null);
    }
}

test "Nemotron routed expert_up, expert_down, and nemotron_experts share rowdot.h and expert_rows.metal" {
    const nemotron = @import("nemotron/kernels.zig");
    const sources = @import("sources.zig");
    const aot = @embedFile("nemotron/expert_rows_aot.metal");
    var seen_up = false;
    var seen_down = false;
    for (nemotron.all) |kernel| {
        if (std.mem.eql(u8, kernel.key, "expert_up")) {
            seen_up = true;
            try std.testing.expect(std.mem.indexOf(u8, kernel.source, "\ntemplate [[host_name") != null);
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, kernel.function));
            try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, kernel.source, "nemotron_rows_expert<2688, 1856, 64, 4, 2, 6>"));
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, aot, kernel.function));
        } else if (std.mem.eql(u8, kernel.key, "expert_down")) {
            seen_down = true;
            try std.testing.expect(std.mem.indexOf(u8, kernel.source, "\ntemplate [[host_name") != null);
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, kernel.function));
            try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, kernel.source, "nemotron_rows_expert<1856, 2688, 64, 4, 2>"));
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, aot, kernel.function));
        }
    }
    try std.testing.expect(seen_up and seen_down);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.nemotron_experts, "inline float tf_load16("));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.nemotron_experts, "inline float tf_qdot16("));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.nemotron_experts, "inline void tf_rowdot("));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, "zig/kernels/metal/nemotron/expert_up.metal", .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, "zig/kernels/metal/nemotron/expert_down.metal", .{}));
}

test "Inkling 2 EXL3 shares runtime_conv and collapses register EXL3 epilogues" {
    const rt = @import("inkling2_exl3/runtime_sources.zig");
    const ex = @import("inkling2_exl3/experts_sources.zig");
    const conv = @embedFile("inkling2/runtime_conv.metal");
    try std.testing.expect(std.mem.endsWith(u8, rt.runtime, conv));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, rt.runtime, "inline void ink2_stage_pair("));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, rt.runtime, "kernel void tf_ink2_bank_and_reset("));
    for ([_][]const u8{
        "inline void exl3_epi_reg_rot_in(",
        "inline void exl3_epi_reg_swiglu_rot(",
        "inline void exl3_epi_reg_combine(",
        "void tf_exl3_units_swiglu_rot_zero(",
        "void tf_exl3_units_combine_zero(",
        "void tf_exl3_units_swiglu_rot_pfast(",
        "void tf_exl3_units_combine_pfast(",
    }) |sym| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ex.experts_exl3_units, sym));
    }
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ex.experts_exl3_pre_m5, "inline void exl3_epi_reg_rot_in("));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, "zig/kernels/metal/inkling2_exl3/experts_exl3_prefill_epi_fast.metal", .{}));
}

test "Kimi and DeepSeek-V4.1 MXFP4 experts share core/fp4_e8m0.h and core/mxfp4_experts.h" {
    const dsv41 = @import("deepseek_v41/sources.zig");
    const fp4_h = @embedFile("core/fp4_e8m0.h");
    const experts_h = @embedFile("core/mxfp4_experts.h");
    const kimi_common = @embedFile("kimi/kimi_common.h");
    const kimi_experts = @embedFile("kimi/experts.metal");

    for ([_][]const u8{ "inline float2 k3_fp4_pair(", "inline float k3_e8m0(", "inline float k3_scaled_fma(" }) |sym| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, fp4_h, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, dsv41.experts_kimi, sym));
    }
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kimi_common, "#include \"../core/fp4_e8m0.h\""));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, kimi_common, "inline float2 k3_fp4_pair("));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, kimi_common, "inline float k3_e8m0("));

    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kimi_experts, "#include \"../core/mxfp4_experts.h\""));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, kimi_experts, "TF_MXFP4_E8M0_FULL"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, dsv41.experts_kimi, "#define TF_MXFP4_E8M0_FULL 1"));
    for ([_][]const u8{ "kernel void TF_MXFP4_ROUTE_PLAN(", "inline void k3_xp_chains(", "kernel void TF_MXFP4_XP_COMBINE(" }) |sym| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, experts_h, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, dsv41.experts_kimi, sym));
    }
    try std.testing.expect(std.mem.indexOf(u8, dsv41.experts, "#include \"../core/mxfp4_experts.h\"\n") != null);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, "zig/kernels/metal/deepseek_v41/experts_kimi.metal", .{}));
}

test "Idol VAE encoder and MOSS-Image decoder share core/flux2_vae.metal kernels" {
    const sources = @import("sources.zig");
    const core = @embedFile("core/flux2_vae.metal");
    const iv_raw = @embedFile("idol/vae.metal");
    const md_raw = @embedFile("moss_image/decoder.metal");

    for ([_][]const u8{
        "[[kernel]] void TF_VAE_CONV(",
        "[[kernel]] void TF_VAE_NORM(",
        "[[kernel]] void TF_VAE_GROUP_PART(",
        "[[kernel]] void TF_VAE_GROUP_FINISH(",
        "[[kernel]] void TF_VAE_ATTN(",
    }) |sym| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, core, sym));
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, iv_raw, sym));
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, md_raw, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.idol_vae, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.moss_image_decoder, sym));
    }
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, iv_raw, "#define TF_VAE_CONV_STRIDE2 1"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, iv_raw, "TF_VAE_WINO_UP"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, iv_raw, "TF_VAE_WINO_32"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, iv_raw, "#define TF_VAE_GROUP_THREADS 512"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, iv_raw, "#define TF_VAE_ATTN_D 512"));

    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, md_raw, "TF_VAE_CONV_STRIDE2"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, md_raw, "#define TF_VAE_WINO_UP 1"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, md_raw, "#define TF_VAE_WINO_32 md_wino_32"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, md_raw, "#define TF_VAE_GROUP_THREADS 384"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, md_raw, "#define TF_VAE_ATTN_D 384"));

    // Every planted contract control anchor in metal_idol_vae.zig and metal_moss_image_decoder.zig occurs once.
    for ([_][]const u8{
        "for (uint i = 0; i < 4; i++) dst[i] = src[i];",
        "*(threadgroup float4*)(buf + px * BK + q * 4) = v;",
        "s[j][1] = (m1 - m2) - m3;",
        "y[i] = p.silu ? v / (1.0f + precise::exp(-v)) : v;",
        "s += p.centered ? d * d : v;",
        "for (uint i = lane; i < p.chunks; i += 32) s += part[sg * p.chunks + i];",
        "    if (rescale) {",
    }) |anchor| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.idol_vae, anchor));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.moss_image_decoder, anchor));
    }
    for ([_][]const u8{
        "s = fma(v[c] * 2.0f - 1.0f,",
        "const uint iy = oy * stride + tap / 3;",
        "for (uint i = 0; i < 2; i++) simdgroup_multiply_accumulate(acc[i][j], vm[i], um, acc[i][j]);",
        "const uint py = (patch / w2) * 2 + (at.x % 4) / 2;\n  const uint px = (patch % w2) * 2 + at.x % 2;",
        "const float logvar = isnan(raw) ? raw : clamp(raw, -30.0f, 20.0f);",
    }) |anchor| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.idol_vae, anchor));
    }
    for ([_][]const u8{
        "const uint k = c * 4 + (py % 2) * 2 + px % 2;",
        "rgb[i] = uchar(metal::rint(v * 255.0f));",
    }) |anchor| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.moss_image_decoder, anchor));
    }
}

test "MiniMax-M3 and Ricursive DFlash2 drafters share core/dflash2.metal kernels" {
    const sources = @import("sources.zig");
    const core = @embedFile("core/dflash2.metal");
    const mm_raw = @embedFile("minimax_m3/dflash2.metal");
    const rc_raw = @embedFile("ricursive/dflash2.metal");

    for ([_][]const u8{
        "[[kernel]] void TF_DF_PREP(",
        "[[kernel]] void TF_DF_SILU(",
        "[[kernel]] void TF_DF_TOPK(",
        "[[kernel]] void TF_DF_WALK(",
    }) |sym| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, core, sym));
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, mm_raw, sym));
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, rc_raw, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.minimax_m3_dflash2, sym));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.ricursive_dflash2, sym));
    }
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, mm_raw, "TF_DF_PREP_ROPE_FLAG"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, mm_raw, "TF_DF_WALK_BF16_ROUND"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, rc_raw, "#define TF_DF_PREP_ROPE_FLAG 1"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, rc_raw, "#define TF_DF_WALK_BF16_ROUND 1"));
    for ([_][]const u8{
        "if (a.rope == 0) {",
        "const float s = g < 0.0f ? e * y : y;",
        "const bool down = (i & k) == 0;",
        "prev = UI[e * a.top + bi];\n      seq[1 + e] = prev;",
    }) |anchor| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.ricursive_dflash2, anchor));
    }
}

test "GLM KDA window and parts share glm_kda_common.metal helpers" {
    const sources = @import("sources.zig");
    const common = @embedFile("glm/kda_common.metal");
    const win_raw = @embedFile("glm/kda_window.metal");
    const parts_raw = @embedFile("glm/kda_parts.metal");

    for ([_][]const u8{
        "#define GLM_KDA_LOAD_STATE(",
        "#define GLM_KDA_STORE_STATE(",
        "#define GLM_KDA_WRITE_CS_OUT(",
        "#define GLM_KDA_PROJ_VAL(",
        "#define GLM_KDA_DECAY(",
        "#define GLM_KDA_CONV_SILU(",
        "#define GLM_KDA_NORM_QK_ROW(",
        "#define GLM_KDA_APPLY_QK_NORM(",
        "#define GLM_KDA_RECURRENCE_COL(",
        "#define GLM_KDA_OUT_GATE(",
    }) |macro| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, common, macro));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.glm_kda_window, macro));
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, sources.glm_kda_parts, macro));
    }
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, win_raw, "quad_dot<"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, parts_raw, "quad_dot<"));
    try std.testing.expect(std.mem.indexOf(u8, win_raw, "P[(size_t)(r0 + (int)tid) * PS + BO + h]") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts_raw, "const uint dv0 = part * (uint)DV;") != null);
}

test "Gemma 4 fused lane projection folds into core without duplicate file" {
    const core_lane = @embedFile("core/lane_projection.metal");
    for ([_][]const u8{
        "#ifdef TF_FUSED",
        "#ifdef TF_EPILOGUE",
        "#ifndef TF_TPT",
        "#if TF_INLINE_SUMS",
        "#if TF_ROW_BLOCKS",
    }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, core_lane, tok) != null);
    }
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(std.testing.io, "zig/kernels/metal/gemma4/lane_projection.metal", .{}));
}
