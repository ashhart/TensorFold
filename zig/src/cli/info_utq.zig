//! Manifest-only `utq.v1` summary for `tensorfold info` without opening weight shards.

const std = @import("std");
const core = @import("core");
const qwen4_utq = @import("qwen4_utq_serve");
const utq = core.utq;

fn writeList(out: *std.Io.Writer, items: []const []const u8) !void {
    if (items.len == 0) {
        try out.writeAll("none");
        return;
    }
    for (items, 0..) |item, i| {
        if (i != 0) try out.writeAll(", ");
        try out.writeAll(item);
    }
}

/// Reports a `utq.v1` directory's declared manifest metadata; returns null for non-UTQ folders.
pub fn report(a: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, model: []const u8, dir: []const u8) !?u8 {
    if (!(try utq.manifest_info.hasManifest(a, io, dir))) return null;
    var mi = utq.manifest_info.inspectManifest(a, io, dir) catch |err| {
        if (err == error.OutOfMemory) return err;
        try out.print("{s}: UTQ manifest refused: {s}\n", .{ model, @errorName(err) });
        return 1;
    };
    defer mi.deinit();

    try out.print("format: UTQ ({s})\n", .{mi.schema_version});
    try out.print("packaging: {s}\n", .{@tagName(mi.packaging_mode)});
    try out.print("min reader version: {d}\n", .{mi.min_reader_version});
    try out.writeAll("required features: ");
    try writeList(out, mi.required_features);
    try out.writeAll("\n");
    if (!mi.reader_version_supported) {
        try out.print("reader compatibility: unsupported (max supported reader version is {d})\n", .{utq.format.max_reader_version});
    } else if (mi.unsupported_features.len > 0) {
        try out.writeAll("unsupported features: ");
        try writeList(out, mi.unsupported_features);
        try out.writeAll("\n");
        try out.writeAll("reader compatibility: unsupported by CPU reader\n");
    } else {
        try out.writeAll("reader compatibility: supported by CPU reader\n");
    }
    if (mi.ple_embedding_dtype) |ple| try out.print("ple embedding dtype: {s}\n", .{ple});
    if (mi.encoder_tag) |tag| try out.print("encoder tag: {s}\n", .{tag});
    if (mi.repackaged_from) |src| try out.print("repackaged from: {s}\n", .{src});
    if (mi.has_plan) try out.writeAll("plan metadata: present\n");
    if (mi.pv_tuned) try out.writeAll("pv tuning: present\n");
    if (mi.declared_tensors > 0 or mi.declared_shards > 0) {
        try out.print("declared manifest entries: {d} tensors, {d} shards\n", .{ mi.declared_tensors, mi.declared_shards });
    }
    try out.writeAll("verification: manifest-only summary (weight files not opened; run utq-inspect dir to verify shards)\n");
    try out.print("serving: {s}\n", .{try qwen4_utq.manifestServingStatus(a, io, dir, &mi)});
    return 0;
}

test "info_utq reports valid manifests without shards, refuses unsafe paths, and keeps non-UTQ unchanged" {
    const info = @import("info.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const sha0 = "0000000000000000000000000000000000000000000000000000000000000000";

    // 1. Complete manifest with embedding + group-64 INT8/NF4 features and ZERO shard files present.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{
            .sub_path = "utq_config.json",
            .data = "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
                "\"is_complete\":true,\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\"," ++
                "\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true," ++
                "\"signs_dtype\":\"packed_1bit_u32\",\"ple_embedding_dtype\":\"nf4_gs64\"," ++
                "\"encoder_metadata\":{\"encoder_tag\":\"137edd42b440\"},\"repackaged_from\":\"src-pack\"," ++
                "\"required_features\":[\"lsb_ring\",\"embedding\",\"int8_gs64\",\"nf4_ple_gs64\",\"nf4_mtp_gs64\",\"rate_1p0\",\"rate_high\"]," ++
                "\"tensors\":{\"proj\":{\"shard\":\"s0.safetensors\"}},\"shard_sha256\":{\"s0.safetensors\":\"" ++ sha0 ++ "\"}}",
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_plan.json", .data = "{}" });
        try tmp.dir.writeFile(io, .{ .sub_path = "pv_tuning_manifest.json", .data = "{}" });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
        const txt = out.written();
        try std.testing.expect(std.mem.indexOf(u8, txt, "format: UTQ (utq.v1)") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "packaging: complete") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "embedding") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "int8_gs64") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "nf4_ple_gs64") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "rate_1p0") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "rate_high") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "ple embedding dtype: nf4_gs64") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "encoder tag: 137edd42b440") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "repackaged from: src-pack") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "plan metadata: present") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "pv tuning: present") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "supported by CPU reader") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "manifest-only summary") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "utq-inspect dir") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "serving: unsupported (missing config.json") != null);
    }

    // 2. Unsupported feature (`future_feature`) is flagged explicitly by name.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{
            .sub_path = "utq_config.json",
            .data = "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
                "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
                "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
                "\"required_features\":[\"lsb_ring\",\"future_feature\"]," ++
                "\"tensors\":{\"proj\":{\"shard\":\"s0.safetensors\"}}}",
        });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
        const txt = out.written();
        try std.testing.expect(std.mem.indexOf(u8, txt, "unsupported features: future_feature") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "unsupported by CPU reader") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "serving: unsupported (manifest requires unsupported") != null);
    }

    // 3. Path traversal in declared shard paths is refused (never reported as CPU-reader supported).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{
            .sub_path = "utq_config.json",
            .data = "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
                "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
                "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
                "\"tensors\":{\"proj\":{\"shard\":\"../escape.safetensors\"}}}",
        });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "UTQ manifest refused: UnsafeShardPath") != null);
    }

    // 4. Malformed manifest fails cleanly with exit code 1.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = "{not-json" });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "UTQ manifest refused: InvalidManifestJson") != null);
    }

    // 5. Unreadable or nonexistent non-UTQ directory falls through without claiming a UTQ manifest.
    {
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(?u8, null), try report(a, io, &out.writer, "missing", "/nonexistent-utq-probe-dir"));
        try std.testing.expectEqual(@as(usize, 0), out.written().len);
    }

    // 6. Ordinary non-UTQ directory keeps its existing output unchanged.
    {
        const hub = @import("hub.zig");
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"qwen3_5\"}",
        });
        var out: std.Io.Writer.Allocating = .init(a);
        const code = try info.run(a, io, &out.writer, null, null, dir);
        if (hub.family("qwen3_5") != null) {
            try std.testing.expectEqual(@as(u8, 0), code);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "format: full precision") != null);
        } else {
            try std.testing.expectEqual(@as(u8, 1), code);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "serves model_type qwen3_5") != null);
        }
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "UTQ") == null);
    }
}

fn qwen4UtqTextFields(comptime extra: []const u8) []const u8 {
    return comptime "\"attention_bias\":false,\"attention_dropout\":0.0,\"dtype\":\"bfloat16\",\"eos_token_id\":1," ++
        "\"full_attention_interval\":4,\"hc_count\":4,\"hc_lowrank\":256,\"head_dim\":256," ++
        "\"hidden_act\":\"silu\",\"hidden_size\":2048,\"indexer_compress_ratio\":4," ++
        "\"indexer_head_dim\":128,\"indexer_kv_heads\":1,\"indexer_n_heads\":4," ++
        "\"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"]," ++
        "\"linear_conv_kernel_dim\":4,\"linear_key_head_dim\":128,\"linear_num_key_heads\":16," ++
        "\"linear_num_value_heads\":32,\"linear_value_head_dim\":128,\"mamba_ssm_dtype\":\"float32\"," ++
        "\"max_position_embeddings\":1048576,\"norm_topk_prob\":true,\"num_attention_heads\":16," ++
        "\"num_hidden_layers\":4,\"num_key_value_heads\":2,\"output_gate_type\":\"sigmoid\"," ++
        "\"rms_norm_eps\":1e-06,\"rope_parameters\":{\"partial_rotary_factor\":0.25,\"rope_theta\":10000000,\"rope_type\":\"default\"}," ++
        "\"use_cache\":true,\"vocab_size\":248320," ++ extra;
}

test "info.test.info_utq serving status matches Qwen4 native UTQ admission" {
    const info = @import("info.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const sha0 = "0000000000000000000000000000000000000000000000000000000000000000";
    const ok_manifest =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
        "\"is_complete\":true,\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\"," ++
        "\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true," ++
        "\"signs_dtype\":\"packed_1bit_u32\",\"ple_embedding_dtype\":\"nf4_gs64\"," ++
        "\"required_features\":[\"lsb_ring\",\"embedding\",\"per_expert_bpw\",\"int8_gs64\",\"nf4_ple_gs64\",\"nf4_mtp_gs64\"]," ++
        "\"tensors\":{\"proj\":{\"shard\":\"s0.safetensors\"}},\"shard_sha256\":{\"s0.safetensors\":\"" ++ sha0 ++ "\"}}";

    const moe35b = "\"indexer_budget\":2048,\"moe_intermediate_size\":512,\"num_experts\":256,\"num_experts_per_tok\":8,\"shared_expert_intermediate_size\":512";
    const q4_wrapped_cfg =
        "{\"model_type\":\"qwen4_moe\",\"tie_word_embeddings\":false," ++
        "\"quantization_config\":{\"quant_method\":\"utq\",\"format\":\"utq.v1\"}," ++
        "\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"ple_embedding_dtype\":\"nf4_gs64\"," ++
        comptime qwen4UtqTextFields(moe35b) ++ "}}";
    const q4_flat_cfg =
        "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":false," ++
        "\"quantization\":{\"quant_method\":\"utq\"}," ++
        comptime qwen4UtqTextFields(moe35b) ++ "}";
    const q4_cuda_only_cfg =
        "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":false," ++
        "\"quantization\":{\"quant_method\":\"utq\"}," ++
        comptime qwen4UtqTextFields("\"indexer_budget\":4096,\"moe_intermediate_size\":512,\"num_experts\":256,\"num_experts_per_tok\":8,\"shared_expert_intermediate_size\":512") ++ "}";

    // Positive: wrapped Qwen4-35B-A3B and flat qwen4_exp pass native admission and info.run.
    for ([_]struct { cfg: []const u8, tag: []const u8, want: []const u8, metal_ok: bool }{
        .{ .cfg = q4_wrapped_cfg, .tag = "qwen4_moe", .want = "serving: supported (Qwen4 MoE text on CUDA and Metal", .metal_ok = true },
        .{ .cfg = q4_flat_cfg, .tag = "qwen4_exp", .want = "serving: supported (Qwen4 MoE text on CUDA and Metal", .metal_ok = true },
        .{ .cfg = q4_cuda_only_cfg, .tag = "qwen4_exp", .want = "serving: supported (Qwen4 MoE text on CUDA;", .metal_ok = false },
    }) |pos| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ok_manifest });
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = pos.cfg });
        var p: qwen4_utq.config.Problem = .{};
        var parsed = try qwen4_utq.config.parse(a, pos.cfg, &p);
        defer parsed.deinit();
        try std.testing.expect(qwen4_utq.matches(a, io, dir, pos.tag));
        try qwen4_utq.checkUtqGeometry(&parsed, .cuda, &p);
        if (comptime @hasDecl(qwen4_utq, "native_admission")) _ = try qwen4_utq.native_admission.check(&parsed, .cuda, &p);
        if (pos.metal_ok) {
            try qwen4_utq.checkUtqGeometry(&parsed, .metal, &p);
            if (comptime @hasDecl(qwen4_utq, "native_admission")) _ = try qwen4_utq.native_admission.check(&parsed, .metal, &p);
        } else {
            try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.checkUtqGeometry(&parsed, .metal, &p));
            if (comptime @hasDecl(qwen4_utq, "native_admission")) try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.native_admission.check(&parsed, .metal, &p));
        }
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(std.mem.indexOf(u8, out.written(), pos.want) != null);
    }

    // Configs that MUST be refused by BOTH native config.parse() and info.run (including V1 regressions).
    const bad_parse_cases = [_][]const u8{
        // Unadmitted 128-expert count.
        "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":false,\"quantization\":{\"quant_method\":\"utq\"}," ++
            comptime qwen4UtqTextFields("\"indexer_budget\":2048,\"moe_intermediate_size\":512,\"num_experts\":128,\"num_experts_per_tok\":8,\"shared_expert_intermediate_size\":512") ++ "}",
        // Missing moe_intermediate_size and geometry fields.
        "{\"model_type\":\"qwen4_moe\",\"tie_word_embeddings\":false,\"quantization_config\":{\"quant_method\":\"utq\"},\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"num_experts\":256}}",
        // Explicit JSON null text_config.
        "{\"model_type\":\"qwen4_exp\",\"text_config\":null,\"tie_word_embeddings\":false,\"quantization\":{\"quant_method\":\"utq\"}," ++
            comptime qwen4UtqTextFields(moe35b) ++ "}",
        // Explicit JSON null tie_word_embeddings.
        "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":null,\"quantization\":{\"quant_method\":\"utq\"}," ++
            comptime qwen4UtqTextFields(moe35b) ++ "}",
    };
    for (bad_parse_cases) |bad_cfg| {
        var p: qwen4_utq.config.Problem = .{};
        try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.config.parse(a, bad_cfg, &p));
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ok_manifest });
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bad_cfg });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "serving: unsupported (config.json refused by Qwen4 admission)") != null);
    }

    // 512-expert / top-10 / 640-intermediate (180B) passes config.parse() but is refused for UTQ.
    {
        const moe180b_cfg =
            "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":false,\"quantization\":{\"quant_method\":\"utq\"}," ++
            comptime qwen4UtqTextFields("\"indexer_budget\":2048,\"moe_intermediate_size\":640,\"num_experts\":512,\"num_experts_per_tok\":10,\"shared_expert_intermediate_size\":640") ++ "}";
        var p: qwen4_utq.config.Problem = .{};
        var parsed = try qwen4_utq.config.parse(a, moe180b_cfg, &p);
        defer parsed.deinit();
        try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.checkUtqGeometry(&parsed, .cuda, &p));
        try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.checkUtqGeometry(&parsed, .metal, &p));
        if (comptime @hasDecl(qwen4_utq, "native_admission")) {
            try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.native_admission.check(&parsed, .cuda, &p));
            try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.native_admission.check(&parsed, .metal, &p));
        }
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ok_manifest });
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = moe180b_cfg });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "serving: unsupported (Qwen4 geometry not admitted") != null);
    }

    // Parity-PLE: oversized ple_embed_dim + indexer_budget=4096 refused on both Metal and CUDA.
    {
        const ple_common = "\"ple_layer_ids\":[1],\"ple_conv_kernel_size\":4,\"ngram_size\":3,\"heads_per_ngram\":1," ++
            "\"ngram_vocab_size_base\":1024,\"split_ngram_parts\":1,\"make_ngram_vocab_size_divisible_by\":1,";
        const ple_both_refused =
            "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":false,\"quantization\":{\"quant_method\":\"utq\"}," ++
            comptime qwen4UtqTextFields(ple_common ++ "\"ple_embed_dim\":4194306,\"indexer_budget\":4096,\"moe_intermediate_size\":512,\"num_experts\":256,\"num_experts_per_tok\":8,\"shared_expert_intermediate_size\":512") ++ "}";
        const ple_metal_only =
            "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":false,\"quantization\":{\"quant_method\":\"utq\"}," ++
            comptime qwen4UtqTextFields(ple_common ++ "\"ple_embed_dim\":4194306,\"indexer_budget\":2048,\"moe_intermediate_size\":512,\"num_experts\":256,\"num_experts_per_tok\":8,\"shared_expert_intermediate_size\":512") ++ "}";
        const ple_cuda_fits =
            "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":false,\"quantization\":{\"quant_method\":\"utq\"}," ++
            comptime qwen4UtqTextFields(ple_common ++ "\"ple_embed_dim\":4194304,\"indexer_budget\":4096,\"moe_intermediate_size\":512,\"num_experts\":256,\"num_experts_per_tok\":8,\"shared_expert_intermediate_size\":512") ++ "}";

        // 1) Refused on both backends -> info MUST print serving: unsupported.
        {
            var p: qwen4_utq.config.Problem = .{};
            var parsed = try qwen4_utq.config.parse(a, ple_both_refused, &p);
            defer parsed.deinit();
            try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.checkNativeGeometry(&parsed, .metal, &p));
            try std.testing.expectEqualStrings("indexer_budget", p.name());
            try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.checkNativeGeometry(&parsed, .cuda, &p));
            try std.testing.expect(std.mem.indexOf(u8, p.name(), "TF_QWEN4_PLE_STAGING_BYTES") != null);
            if (comptime @hasDecl(qwen4_utq, "native_admission")) {
                try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.native_admission.check(&parsed, .metal, &p));
                try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.native_admission.check(&parsed, .cuda, &p));
            }
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
            try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ok_manifest });
            try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = ple_both_refused });
            var out: std.Io.Writer.Allocating = .init(a);
            try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "serving: unsupported (Qwen4 geometry not admitted") != null);
        }
        // 2) Metal-only (indexer_budget=2048 fits Metal, oversized PLE staging refused on CUDA).
        {
            var p: qwen4_utq.config.Problem = .{};
            var parsed = try qwen4_utq.config.parse(a, ple_metal_only, &p);
            defer parsed.deinit();
            _ = try qwen4_utq.checkNativeGeometry(&parsed, .metal, &p);
            try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.checkNativeGeometry(&parsed, .cuda, &p));
            if (comptime @hasDecl(qwen4_utq, "native_admission")) {
                _ = try qwen4_utq.native_admission.check(&parsed, .metal, &p);
                try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.native_admission.check(&parsed, .cuda, &p));
            }
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
            try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ok_manifest });
            try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = ple_metal_only });
            var out: std.Io.Writer.Allocating = .init(a);
            try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "serving: supported (Qwen4 MoE text on Metal;") != null);
        }
        // 3) Exact CUDA PLE boundary (4194304 * 2B == 8 MiB fits CUDA, indexer_budget=4096 refused on Metal).
        {
            var p: qwen4_utq.config.Problem = .{};
            var parsed = try qwen4_utq.config.parse(a, ple_cuda_fits, &p);
            defer parsed.deinit();
            _ = try qwen4_utq.checkNativeGeometry(&parsed, .cuda, &p);
            try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.checkNativeGeometry(&parsed, .metal, &p));
            if (comptime @hasDecl(qwen4_utq, "native_admission")) {
                _ = try qwen4_utq.native_admission.check(&parsed, .cuda, &p);
                try std.testing.expectError(error.UnsupportedQwen4, qwen4_utq.native_admission.check(&parsed, .metal, &p));
            }
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
            try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ok_manifest });
            try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = ple_cuda_fits });
            var out: std.Io.Writer.Allocating = .init(a);
            try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "serving: supported (Qwen4 MoE text on CUDA;") != null);
        }
    }

    // Additional fail-closed manifest, packaging, marker, tied, dense, and quant-mode refusals.
    const Case = struct { manifest: []const u8, config: ?[]const u8, extra_file: ?[]const u8 = null, want: []const u8 };
    const overlay_manifest =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"overlay\"," ++
        "\"is_complete\":false,\"base_revision\":\"849378c8db0d4537b7c6731738147378729d8920\"," ++
        "\"base_manifest_sha256\":\"" ++ sha0 ++ "\"," ++
        "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
        "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
        "\"required_features\":[\"lsb_ring\"],\"tensors\":{\"proj\":{\"shard\":\"s0.safetensors\"}}}";
    const tied_manifest =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
        "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
        "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
        "\"required_features\":[\"lsb_ring\",\"tied_weights\"],\"tensors\":{\"proj\":{\"shard\":\"s0.safetensors\"}}}";
    const tied_cfg =
        "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":true,\"quantization\":{\"quant_method\":\"utq\"}," ++
        comptime qwen4UtqTextFields(moe35b) ++ "}";
    const no_utq_cfg =
        "{\"model_type\":\"qwen4_exp\",\"tie_word_embeddings\":false," ++
        comptime qwen4UtqTextFields(moe35b) ++ "}";

    for ([_]Case{
        .{ .manifest = ok_manifest, .config = null, .want = "serving: unsupported (missing config.json" },
        .{ .manifest = overlay_manifest, .config = q4_wrapped_cfg, .want = "serving: unsupported (requires packaging_mode=complete)" },
        .{ .manifest = tied_manifest, .config = q4_wrapped_cfg, .want = "serving: unsupported (requires untied Qwen4 MoE weights)" },
        .{ .manifest = ok_manifest, .config = q4_wrapped_cfg, .extra_file = "model.fitq", .want = "serving: unsupported (competing packed quantization markers" },
        .{ .manifest = ok_manifest, .config = tied_cfg, .want = "serving: unsupported (native UTQ serving requires untied Qwen4 MoE)" },
        .{ .manifest = ok_manifest, .config = no_utq_cfg, .want = "serving: unsupported (config.json does not declare supported utq.v1 quantization)" },
    }) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = case.manifest });
        if (case.config) |cfg_json| try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
        if (case.extra_file) |extra| try tmp.dir.writeFile(io, .{ .sub_path = extra, .data = "" });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(std.mem.indexOf(u8, out.written(), case.want) != null);
    }
}
