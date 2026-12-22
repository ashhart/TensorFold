//! Directory verification, padded `shape`/`orig_shape`, provenance, complete-package, alias, and `utq_role` tests.

const std = @import("std");
const utq = @import("utq_format");

const fixture_root = "zig/tests/fixtures/utq_v1";

fn makeRawShard(gpa: std.mem.Allocator, hdr: []const u8, payload_len: usize) ![]u8 {
    const buf = try gpa.alloc(u8, 8 + hdr.len + payload_len);
    @memset(buf, 0);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    return buf;
}

fn writeCompleteFiles(dir: std.Io.Dir, io: std.Io) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"utq\",\"format\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"}}" });
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
}

const dummy_hex = "0000000000000000000000000000000000000000000000000000000000000000";
const complete_meta = "\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":false}";
const abi_no_prov =
    "\"schema_version\":\"utq.v1\",\"format\":\"utq.v1\",\"format_version\":1,\"min_reader_version\":1," ++
    "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128," ++
    "\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\"";
const base_abi =
    abi_no_prov ++ ",\"base_revision\":\"sha256:0123456789abcdef\",\"base_manifest_sha256\":\"" ++ dummy_hex ++ "\"";
const synth_opts: utq.manifest.DirOptions = .{ .strict_utq = true, .allow_empty_passthrough = true };

test "utq.v1 dir: padded edge_embedding_tied and edge_padded_orig_shape verify and reject orig_shape drift" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Positive + negative on edge_embedding_tied: padded [64,128], orig [50,128].
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeCompleteFiles(tmp.dir, io);
        const emb_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_root ++ "/positive/edge_embedding_tied.safetensors", gpa, .limited(16 << 20));
        defer gpa.free(emb_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "emb.safetensors", .data = emb_bytes });
        const emb_sha = ",\"shard_sha256\":{\"emb.safetensors\":\"" ++ dummy_hex ++ "\"}";
        const emb_idx =
            "{" ++ complete_meta ++ ",\"weight_map\":{\"model.embed_tokens.trellis\":\"emb.safetensors\"," ++
            "\"model.embed_tokens.scales\":\"emb.safetensors\",\"model.embed_tokens.signs\":\"emb.safetensors\"}}";
        const emb_cfg =
            "{" ++ base_abi ++ emb_sha ++ ",\"tensors\":{\"model.embed_tokens\":{\"kind\":\"embedding\"," ++
            "\"shape\":[64,128],\"orig_shape\":[50,128],\"tied_weights\":true,\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"emb.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = emb_cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = emb_idx });

        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        // Default strict complete mode refuses all-quantized dir without allow_empty_passthrough.
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));
        var plan = try utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), plan.utq_shards.len);

        // Negative: manifest tied_weights=false conflicts with shard tied_weights_json=true; non-bool rejected.
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = "{" ++ base_abi ++ emb_sha ++ ",\"tensors\":{\"model.embed_tokens\":{\"kind\":\"embedding\",\"shape\":[64,128],\"orig_shape\":[50,128],\"tied_weights\":false,\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"emb.safetensors\"}}}" });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = "{" ++ base_abi ++ emb_sha ++ ",\"tensors\":{\"model.embed_tokens\":{\"kind\":\"embedding\",\"shape\":[64,128],\"orig_shape\":[50,128],\"tied_weights\":\"yes\",\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"emb.safetensors\"}}}" });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

        const bad_shape =
            "{" ++ base_abi ++ emb_sha ++ ",\"tensors\":{\"model.embed_tokens\":{\"kind\":\"embedding\"," ++
            "\"shape\":[50,128],\"orig_shape\":[50,128],\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"emb.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = bad_shape });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

        const omit_orig =
            "{" ++ base_abi ++ emb_sha ++ ",\"tensors\":{\"model.embed_tokens\":{\"kind\":\"embedding\"," ++
            "\"shape\":[64,128],\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"emb.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = omit_orig });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

        const bad_kind =
            "{" ++ base_abi ++ emb_sha ++ ",\"tensors\":{\"model.embed_tokens\":{\"kind\":\"dense\"," ++
            "\"shape\":[64,128],\"orig_shape\":[50,128],\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"emb.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = bad_kind });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    }

    // Positive + negative on edge_padded_orig_shape: padded [64,256], orig [45,190].
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeCompleteFiles(tmp.dir, io);
        const pad_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_root ++ "/positive/edge_padded_orig_shape.safetensors", gpa, .limited(16 << 20));
        defer gpa.free(pad_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "odd.safetensors", .data = pad_bytes });
        const pad_sha = ",\"shard_sha256\":{\"odd.safetensors\":\"" ++ dummy_hex ++ "\"}";
        const pad_idx =
            "{" ++ complete_meta ++ ",\"weight_map\":{\"model.layers.0.mlp.odd_proj.trellis\":\"odd.safetensors\"," ++
            "\"model.layers.0.mlp.odd_proj.scales\":\"odd.safetensors\",\"model.layers.0.mlp.odd_proj.signs\":\"odd.safetensors\"}}";
        const pad_cfg =
            "{" ++ base_abi ++ pad_sha ++ ",\"tensors\":{\"model.layers.0.mlp.odd_proj\":{\"kind\":\"dense\"," ++
            "\"shape\":[64,256],\"orig_shape\":[45,190],\"bpw_x2\":9,\"codebook_id\":2,\"shard\":\"odd.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = pad_cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = pad_idx });

        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var plan = try utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts);
        defer plan.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), plan.utq_shards.len);

        const bad_orig =
            "{" ++ base_abi ++ pad_sha ++ ",\"tensors\":{\"model.layers.0.mlp.odd_proj\":{\"kind\":\"dense\"," ++
            "\"shape\":[64,256],\"orig_shape\":[44,190],\"bpw_x2\":9,\"codebook_id\":2,\"shard\":\"odd.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = bad_orig });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    }
}

test "utq.v1 dir: provenance, complete package files, strict index, passthrough, ownership, and required fields" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeCompleteFiles(tmp.dir, io);

    const dense_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_root ++ "/positive/pair_cb0_r05.safetensors", gpa, .limited(16 << 20));
    defer gpa.free(dense_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L000.safetensors", .data = dense_bytes });

    const s0_sha = ",\"shard_sha256\":{\"model-utq-L000.safetensors\":\"" ++ dummy_hex ++ "\"}";
    const valid_cfg =
        "{" ++ base_abi ++ s0_sha ++ ",\"codebook_lut_sha256\":{\"0\":\"" ++ utq.luts.cb0_sha256 ++ "\"}," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"shape\":[32,128],\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    const valid_idx =
        "{" ++ complete_meta ++ ",\"weight_map\":{\"proj.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"proj.scales\":\"model-utq-L000.safetensors\",\"proj.signs\":\"model-utq-L000.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = valid_cfg });

    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);

    // Negative: missing index rejected in strict mode.
    try std.testing.expectError(error.InvalidIndexJson, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    // Positive: valid complete index + provenance passes with explicit opt-in; default rejects empty passthrough.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = valid_idx });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));
    var plan = try utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts);
    defer plan.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), plan.utq_shards.len);

    // Negative: missing/whitespace provenance (including form-feed), missing/malformed shard_sha256.
    const no_prov = "{" ++ abi_no_prov ++ s0_sha ++ ",\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = no_prov });
    try std.testing.expectError(error.MissingProvenance, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const ff_prov = "{" ++ abi_no_prov ++ ",\"base_revision\":\"\\u000c\",\"base_manifest_sha256\":\"" ++ dummy_hex ++ "\"" ++ s0_sha ++ ",\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ff_prov });
    try std.testing.expectError(error.MissingProvenance, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const no_sha = "{" ++ base_abi ++ ",\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = no_sha });
    try std.testing.expectError(error.ShardHashMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const bad_sha = "{" ++ base_abi ++ ",\"shard_sha256\":{\"model-utq-L000.safetensors\":\"not-64-hex\"},\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = bad_sha });
    try std.testing.expectError(error.InvalidManifestJson, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const non_obj_sha = "{" ++ base_abi ++ ",\"shard_sha256\":[],\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = non_obj_sha });
    try std.testing.expectError(error.InvalidManifestJson, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = valid_cfg });

    // Negative: complete package missing LICENSE, missing tokenizer, or bad config.json packaging_mode.
    try tmp.dir.deleteFile(io, "LICENSE");
    try std.testing.expectError(error.MissingLicense, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });

    try tmp.dir.deleteFile(io, "tokenizer.json");
    try std.testing.expectError(error.MissingTokenizer, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"quantization_config\":{\"quant_method\":\"utq\",\"packaging_mode\":\"overlay\"}}" });
    try std.testing.expectError(error.InvalidPackagingMode, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    try writeCompleteFiles(tmp.dir, io);

    // Negative: contradictory index mode, wrong utq_quantized_shards_only, empty/missing/ghost map.
    const bad_mode_idx =
        "{\"metadata\":{\"packaging_mode\":\"overlay\",\"utq_quantized_shards_only\":false}," ++
        "\"weight_map\":{\"proj.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"proj.scales\":\"model-utq-L000.safetensors\",\"proj.signs\":\"model-utq-L000.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = bad_mode_idx });
    try std.testing.expectError(error.InvalidIndexJson, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const bad_qonly_idx =
        "{\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":true}," ++
        "\"weight_map\":{\"proj.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"proj.scales\":\"model-utq-L000.safetensors\",\"proj.signs\":\"model-utq-L000.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = bad_qonly_idx });
    try std.testing.expectError(error.InvalidIndexJson, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{" ++ complete_meta ++ ",\"weight_map\":{}}" });
    try std.testing.expectError(error.InvalidIndexJson, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const miss_idx = "{" ++ complete_meta ++ ",\"weight_map\":{\"proj.trellis\":\"model-utq-L000.safetensors\",\"proj.signs\":\"model-utq-L000.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = miss_idx });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const ghost_idx =
        "{" ++ complete_meta ++ ",\"weight_map\":{\"proj.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"proj.scales\":\"model-utq-L000.safetensors\",\"proj.signs\":\"model-utq-L000.safetensors\",\"ghost.weight\":\"model-utq-L000.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = ghost_idx });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = valid_idx });

    // Negative: omitted bpw_x2, omitted codebook_id, unbacked orig_shape, bad format, bad LUT, manifest-only embed.
    const no_rate = "{" ++ base_abi ++ s0_sha ++ ",\"tensors\":{\"proj\":{\"kind\":\"dense\",\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = no_rate });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const no_cb = "{" ++ base_abi ++ s0_sha ++ ",\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = no_cb });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const trim_orig = "{" ++ base_abi ++ s0_sha ++ ",\"tensors\":{\"proj\":{\"kind\":\"dense\",\"shape\":[32,128],\"orig_shape\":[30,128],\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = trim_orig });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const bad_fmt =
        "{\"schema_version\":\"utq.v1\",\"format\":\"pt\",\"format_version\":1,\"min_reader_version\":1," ++
        "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128," ++
        "\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\"," ++
        "\"base_revision\":\"sha256:0123456789abcdef\",\"base_manifest_sha256\":\"" ++ dummy_hex ++ "\"" ++ s0_sha ++ "," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = bad_fmt });
    try std.testing.expectError(error.UnsupportedSchemaVersion, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const bad_lut =
        "{" ++ base_abi ++ s0_sha ++ ",\"codebook_lut_sha256\":{\"0\":\"" ++ dummy_hex ++ "\"}," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = bad_lut });
    try std.testing.expectError(error.InvalidAbiFlag, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    const man_emb = "{" ++ base_abi ++ s0_sha ++ ",\"tensors\":{\"proj\":{\"kind\":\"embedding\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = man_emb });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

    // Default strict complete mode with two-tensor passthrough shard: passes without allow_empty_passthrough.
    const pt_hdr = "{\"__metadata__\":{\"utq_role\":\" passthrough \"},\"norm.a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},\"norm.b\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[8,16]}}";
    const pt_buf = try makeRawShard(gpa, pt_hdr, 16);
    defer gpa.free(pt_buf);
    try tmp.dir.writeFile(io, .{ .sub_path = "pt0.safetensors", .data = pt_buf });
    const pt_shas = ",\"shard_sha256\":{\"model-utq-L000.safetensors\":\"" ++ dummy_hex ++ "\",\"pt0.safetensors\":\"" ++ dummy_hex ++ "\"}";
    const pt_cfg =
        "{" ++ base_abi ++ pt_shas ++ ",\"passthrough_shards\":[\"pt0.safetensors\"],\"passthrough_tensors\":[\"norm.a\",\"norm.b\"]," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    const pt_miss_idx =
        "{" ++ complete_meta ++ ",\"weight_map\":{\"proj.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"proj.scales\":\"model-utq-L000.safetensors\",\"proj.signs\":\"model-utq-L000.safetensors\",\"norm.a\":\"pt0.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = pt_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = pt_miss_idx });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    const pt_ok_idx =
        "{" ++ complete_meta ++ ",\"weight_map\":{\"proj.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"proj.scales\":\"model-utq-L000.safetensors\",\"proj.signs\":\"model-utq-L000.safetensors\"," ++
        "\"norm.a\":\"pt0.safetensors\",\"norm.b\":\"pt0.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = pt_ok_idx });
    var pt_plan = try utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true });
    pt_plan.deinit(gpa);

    // Negative passthrough_tensors: duplicate, omitted, phantom, and empty string element.
    const pt_dup = "{" ++ base_abi ++ pt_shas ++ ",\"passthrough_shards\":[\"pt0.safetensors\"],\"passthrough_tensors\":[\"norm.a\",\"norm.a\"],\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = pt_dup });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    const pt_omit = "{" ++ base_abi ++ pt_shas ++ ",\"passthrough_shards\":[\"pt0.safetensors\"],\"passthrough_tensors\":[\"norm.a\"],\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = pt_omit });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    const pt_ghost = "{" ++ base_abi ++ pt_shas ++ ",\"passthrough_shards\":[\"pt0.safetensors\"],\"passthrough_tensors\":[\"norm.a\",\"norm.b\",\"ghost.w\"],\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = pt_ghost });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    const pt_empty_str = "{" ++ base_abi ++ pt_shas ++ ",\"passthrough_shards\":[\"pt0.safetensors\"],\"passthrough_tensors\":[\"norm.a\",\"\"],\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = pt_empty_str });
    try std.testing.expectError(error.InvalidManifestJson, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    const pt_miss_sha = "{" ++ base_abi ++ s0_sha ++ ",\"passthrough_shards\":[\"pt0.safetensors\"],\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = pt_miss_sha });
    try std.testing.expectError(error.ShardHashMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    // Duplicate physical ownership, unindexed orphan shard, and empty layer-only UTQ shard.
    const pt1_hdr = "{\"__metadata__\":{\"utq_role\":\"passthrough\"},\"norm.a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    const pt1_buf = try makeRawShard(gpa, pt1_hdr, 8);
    defer gpa.free(pt1_buf);
    try tmp.dir.writeFile(io, .{ .sub_path = "pt1.safetensors", .data = pt1_buf });
    const dup_shas = ",\"shard_sha256\":{\"model-utq-L000.safetensors\":\"" ++ dummy_hex ++ "\",\"pt0.safetensors\":\"" ++ dummy_hex ++ "\",\"pt1.safetensors\":\"" ++ dummy_hex ++ "\"}";
    const dup_cfg =
        "{" ++ base_abi ++ dup_shas ++ ",\"passthrough_shards\":[\"pt0.safetensors\",\"pt1.safetensors\"]," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = dup_cfg });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = pt_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = pt_ok_idx });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));
    try tmp.dir.deleteFile(io, "pt1.safetensors");

    const empty_utq_hdr =
        "{\"__metadata__\":{\"schema_version\":\"utq.v1\",\"format\":\"utq.v1\",\"format_version\":\"1\"," ++
        "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\"}," ++
        "\"norm.c\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    const empty_utq_buf = try makeRawShard(gpa, empty_utq_hdr, 8);
    defer gpa.free(empty_utq_buf);
    try tmp.dir.writeFile(io, .{ .sub_path = "empty-layer.safetensors", .data = empty_utq_buf });
    const layer_shas = ",\"shard_sha256\":{\"model-utq-L000.safetensors\":\"" ++ dummy_hex ++ "\",\"pt0.safetensors\":\"" ++ dummy_hex ++ "\",\"empty-layer.safetensors\":\"" ++ dummy_hex ++ "\"}";
    const layer_empty_cfg =
        "{" ++ base_abi ++ layer_shas ++ ",\"passthrough_shards\":[\"pt0.safetensors\"]," ++
        "\"layers\":{\"0\":{\"shard\":\"empty-layer.safetensors\"}}," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = layer_empty_cfg });
    try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));
}

test "utq.v1 dir: signs_alias mirror, optional shard version, unconditional ABI flags, and utq_role" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // signs_alias positive + missing-mirror negative on edge_signs_alias_pair.safetensors.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeCompleteFiles(tmp.dir, io);
        const alias_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_root ++ "/positive/edge_signs_alias_pair.safetensors", gpa, .limited(16 << 20));
        defer gpa.free(alias_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "alias.safetensors", .data = alias_bytes });
        const alias_sha = ",\"shard_sha256\":{\"alias.safetensors\":\"" ++ dummy_hex ++ "\"}";
        const alias_idx =
            "{" ++ complete_meta ++ ",\"weight_map\":{" ++
            "\"model.layers.0.self_attn.q_proj.trellis\":\"alias.safetensors\"," ++
            "\"model.layers.0.self_attn.q_proj.scales\":\"alias.safetensors\"," ++
            "\"model.layers.0.self_attn.q_proj.signs\":\"alias.safetensors\"," ++
            "\"model.layers.0.self_attn.k_proj.trellis\":\"alias.safetensors\"," ++
            "\"model.layers.0.self_attn.k_proj.scales\":\"alias.safetensors\"}}";
        const ok_cfg =
            "{" ++ base_abi ++ alias_sha ++ ",\"tensors\":{" ++
            "\"model.layers.0.self_attn.q_proj\":{\"kind\":\"dense\",\"shape\":[32,128],\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"alias.safetensors\"}," ++
            "\"model.layers.0.self_attn.k_proj\":{\"kind\":\"dense\",\"shape\":[32,128],\"bpw_x2\":8,\"codebook_id\":2," ++
            "\"signs_alias\":\"model.layers.0.self_attn.q_proj.signs\",\"shard\":\"alias.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ok_cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = alias_idx });

        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var plan = try utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts);
        plan.deinit(gpa);

        const miss_alias_cfg =
            "{" ++ base_abi ++ alias_sha ++ ",\"tensors\":{" ++
            "\"model.layers.0.self_attn.q_proj\":{\"kind\":\"dense\",\"shape\":[32,128],\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"alias.safetensors\"}," ++
            "\"model.layers.0.self_attn.k_proj\":{\"kind\":\"dense\",\"shape\":[32,128],\"bpw_x2\":8,\"codebook_id\":2,\"shard\":\"alias.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = miss_alias_cfg });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    }

    // Positive: valid strict UTQ shard omitting optional schema_version and format passes.
    const no_ver_hdr =
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\"}," ++
        "\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]}," ++
        "\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]}," ++
        "\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
    const no_ver_raw = try makeRawShard(gpa, no_ver_hdr, 1424);
    defer gpa.free(no_ver_raw);
    var no_ver_info = try utq.shard.validateBytes(gpa, no_ver_raw, .{ .strict_utq = true });
    defer no_ver_info.deinit();
    try std.testing.expect(!no_ver_info.is_passthrough);

    // Negative: passthrough shard with contradictory standalone ABI flag rot_out=true fails closed.
    const pt_abi_hdr =
        "{\"__metadata__\":{\"utq_role\":\"passthrough\",\"rot_out\":\"true\"}," ++
        "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    const pt_abi_raw = try makeRawShard(gpa, pt_abi_hdr, 8);
    defer gpa.free(pt_abi_raw);
    try std.testing.expectError(error.InvalidAbiFlag, utq.shard.validateBytes(gpa, pt_abi_raw, .{ .strict_utq = false }));

    // Shard-role normalization: trailing-space passthrough, explicit/spaced utq on empty shard, and malformed roles.
    const role_cases = [_][]const u8{
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"utq_role\":\"passthrough \"}," ++
            "\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]}," ++
            "\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]}," ++
            "\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}",
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"utq_role\":\"bogus\"}," ++
            "\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]}," ++
            "\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]}," ++
            "\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}",
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"utq_role\":\"   \"}," ++
            "\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]}," ++
            "\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]}," ++
            "\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}",
    };
    for (role_cases) |hdr| {
        const raw = try makeRawShard(gpa, hdr, 1424);
        defer gpa.free(raw);
        try std.testing.expectError(error.InvalidMetadata, utq.shard.validateBytes(gpa, raw, .{ .strict_utq = true }));
    }

    const empty_role_cases = [_][]const u8{
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"utq_role\":\"utq\"}," ++
            "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}",
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"utq_role\":\" utq \"}," ++
            "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}",
    };
    for (empty_role_cases) |hdr| {
        const raw = try makeRawShard(gpa, hdr, 8);
        defer gpa.free(raw);
        try std.testing.expectError(error.InvalidMetadata, utq.shard.validateBytes(gpa, raw, .{ .strict_utq = true }));
    }

    // Positive: normalized " embed " role on a trellis shard passes (checked before deinit).
    const ok_embed_hdr =
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"utq_role\":\" embed \"}," ++
        "\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]}," ++
        "\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]}," ++
        "\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
    const ok_embed_raw = try makeRawShard(gpa, ok_embed_hdr, 1424);
    defer gpa.free(ok_embed_raw);
    var ok_info = try utq.shard.validateBytes(gpa, ok_embed_raw, .{ .strict_utq = true });
    defer ok_info.deinit();
    try std.testing.expect(!ok_info.is_passthrough);

    // Negative: standalone passthrough format_version="99" and format="utq.v2" fail closed.
    const bad_fv_hdr = "{\"__metadata__\":{\"format_version\":\"99\"},\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    const bad_fv_raw = try makeRawShard(gpa, bad_fv_hdr, 8);
    defer gpa.free(bad_fv_raw);
    try std.testing.expectError(error.InvalidMetadata, utq.shard.validateBytes(gpa, bad_fv_raw, .{ .strict_utq = false }));
    const bad_pt_fmt = "{\"__metadata__\":{\"format\":\"utq.v2\"},\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    const bad_pt_raw = try makeRawShard(gpa, bad_pt_fmt, 8);
    defer gpa.free(bad_pt_raw);
    try std.testing.expectError(error.InvalidMetadata, utq.shard.validateBytes(gpa, bad_pt_raw, .{ .strict_utq = false }));
}

test "utq.v1 dir: cross-shard provenance, inferred embedding kind, and manifest/index containment" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Cross-shard provenance: matching passes; conflicting and partially missing fail.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeCompleteFiles(tmp.dir, io);
        const s0_hdr = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"model_fingerprint\":\"fp_abc\",\"encoder_tag\":\"enc1\",\"seed\":\"42\"},\"p0.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"p0.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"p0.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const s1_ok_hdr = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"model_fingerprint\":\"fp_abc\",\"encoder_tag\":\"enc1\",\"seed\":\"42\"},\"p1.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"p1.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"p1.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const s0 = try makeRawShard(gpa, s0_hdr, 1424);
        defer gpa.free(s0);
        const s1_ok = try makeRawShard(gpa, s1_ok_hdr, 1424);
        defer gpa.free(s1_ok);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L000.safetensors", .data = s0 });
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L001.safetensors", .data = s1_ok });

        const idx =
            "{" ++ complete_meta ++ ",\"weight_map\":{" ++
            "\"p0.trellis\":\"model-utq-L000.safetensors\",\"p0.scales\":\"model-utq-L000.safetensors\",\"p0.signs\":\"model-utq-L000.safetensors\"," ++
            "\"p1.trellis\":\"model-utq-L001.safetensors\",\"p1.scales\":\"model-utq-L001.safetensors\",\"p1.signs\":\"model-utq-L001.safetensors\"}}";
        const cfg =
            "{" ++ base_abi ++ ",\"shard_sha256\":{\"model-utq-L000.safetensors\":\"" ++ dummy_hex ++ "\",\"model-utq-L001.safetensors\":\"" ++ dummy_hex ++ "\"}," ++
            "\"tensors\":{\"p0\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L000.safetensors\"}," ++
            "\"p1\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"model-utq-L001.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });

        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var plan = try utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts);
        plan.deinit(gpa);

        // Conflicting model_fingerprint, partially missing fingerprint, conflicting seed, and numeric seed.
        const s1_diff = try makeRawShard(gpa, "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"model_fingerprint\":\"fp_DIFF\",\"encoder_tag\":\"enc1\",\"seed\":\"42\"},\"p1.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"p1.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"p1.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}", 1424);
        defer gpa.free(s1_diff);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L001.safetensors", .data = s1_diff });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

        const s1_miss = try makeRawShard(gpa, "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"encoder_tag\":\"enc1\",\"seed\":\"42\"},\"p1.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"p1.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"p1.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}", 1424);
        defer gpa.free(s1_miss);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L001.safetensors", .data = s1_miss });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

        const s1_seed = try makeRawShard(gpa, "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"model_fingerprint\":\"fp_abc\",\"encoder_tag\":\"enc1\",\"seed\":\"99\"},\"p1.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"p1.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"p1.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}", 1424);
        defer gpa.free(s1_seed);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L001.safetensors", .data = s1_seed });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));

        const num_s0_hdr = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"seed\":42},\"p0.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"p0.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"p0.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const num_s1_hdr = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"seed\":99},\"p1.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"p1.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"p1.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const num_s0 = try makeRawShard(gpa, num_s0_hdr, 1424);
        defer gpa.free(num_s0);
        const num_s1 = try makeRawShard(gpa, num_s1_hdr, 1424);
        defer gpa.free(num_s1);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L000.safetensors", .data = num_s0 });
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L001.safetensors", .data = num_s1 });
        try std.testing.expectError(error.InvalidMetadata, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L000.safetensors", .data = s0 });
        const no_seed_hdr = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"model_fingerprint\":\"fp_abc\",\"encoder_tag\":\"enc1\"},\"p1.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"p1.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"p1.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const s1_no_seed = try makeRawShard(gpa, no_seed_hdr, 1424);
        defer gpa.free(s1_no_seed);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L001.safetensors", .data = s1_no_seed });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    }

    // 4. Shard metadata map reconciliation: orphan/non-.signs aliases, string codebook map, orphan bpw_x2 map.
    {
        const orphan_al = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"signs_alias_json\":\"{\\\"ghost\\\":\\\"missing.signs\\\"}\"},\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const r1 = try makeRawShard(gpa, orphan_al, 1424);
        defer gpa.free(r1);
        try std.testing.expectError(error.InvalidMetadata, utq.shard.validateBytes(gpa, r1, .{ .strict_utq = true }));

        const bad_tgt = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"signs_alias_json\":\"{\\\"proj\\\":\\\"other.weight\\\"}\"},\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"other.weight\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const r2 = try makeRawShard(gpa, bad_tgt, 1424);
        defer gpa.free(r2);
        try std.testing.expectError(error.InvalidSignsTensor, utq.shard.validateBytes(gpa, r2, .{ .strict_utq = true }));

        const str_cb = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_map_json\":\"{\\\"proj\\\":\\\"0\\\"}\"},\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const r3 = try makeRawShard(gpa, str_cb, 1424);
        defer gpa.free(r3);
        try std.testing.expectError(error.InvalidCodebookMap, utq.shard.validateBytes(gpa, r3, .{ .strict_utq = true }));

        const orphan_rate = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"bpw_x2_map_json\":\"{\\\"proj\\\":5,\\\"ghost\\\":5}\"},\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const r4 = try makeRawShard(gpa, orphan_rate, 1424);
        defer gpa.free(r4);
        try std.testing.expectError(error.InvalidRateMetadata, utq.shard.validateBytes(gpa, r4, .{ .strict_utq = true }));

        const bad_tw = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"tied_weights_json\":\"{\\\"proj\\\":\\\"yes\\\"}\"},\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const r5 = try makeRawShard(gpa, bad_tw, 1424);
        defer gpa.free(r5);
        try std.testing.expectError(error.InvalidMetadata, utq.shard.validateBytes(gpa, r5, .{ .strict_utq = true }));

        const orphan_tw = "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\",\"tied_weights_json\":\"{\\\"ghost\\\":true}\"},\"proj.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]},\"proj.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]},\"proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const r6 = try makeRawShard(gpa, orphan_tw, 1424);
        defer gpa.free(r6);
        try std.testing.expectError(error.InvalidMetadata, utq.shard.validateBytes(gpa, r6, .{ .strict_utq = true }));
    }

    // 2. Canonical kind inference: model.embed_tokens without kind_map_json resolves to embedding.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeCompleteFiles(tmp.dir, io);
        const emb_hdr =
            "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\"}," ++
            "\"model.embed_tokens.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]}," ++
            "\"model.embed_tokens.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]}," ++
            "\"model.embed_tokens.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
        const emb_raw = try makeRawShard(gpa, emb_hdr, 1424);
        defer gpa.free(emb_raw);
        try tmp.dir.writeFile(io, .{ .sub_path = "emb.safetensors", .data = emb_raw });
        const idx =
            "{" ++ complete_meta ++ ",\"weight_map\":{\"model.embed_tokens.trellis\":\"emb.safetensors\"," ++
            "\"model.embed_tokens.scales\":\"emb.safetensors\",\"model.embed_tokens.signs\":\"emb.safetensors\"}}";
        const ok_cfg =
            "{" ++ base_abi ++ ",\"shard_sha256\":{\"emb.safetensors\":\"" ++ dummy_hex ++ "\"}," ++
            "\"tensors\":{\"model.embed_tokens\":{\"kind\":\"embedding\",\"tied_weights\":true,\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"emb.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = ok_cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });

        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var plan = try utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts);
        plan.deinit(gpa);

        const wrong_dense =
            "{" ++ base_abi ++ ",\"shard_sha256\":{\"emb.safetensors\":\"" ++ dummy_hex ++ "\"}," ++
            "\"tensors\":{\"model.embed_tokens\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"emb.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = wrong_dense });
        try std.testing.expectError(error.ManifestShardMismatch, utq.manifest.verifyDirPlan(gpa, io, dir, synth_opts));
    }

    // 3. Containment checks: utq_config.json and model.safetensors.index.json symlink escapes fail closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "outside.json", .data = "{}" });
        try tmp.dir.createDirPath(io, "model");
        tmp.dir.symLink(io, "../outside.json", "model/utq_config.json", .{}) catch return error.SkipZigTest;
        const mdir = try tmp.dir.realPathFileAlloc(io, "model", gpa);
        defer gpa.free(mdir);
        try std.testing.expectError(error.PathEscape, utq.manifest.verifyDirPlan(gpa, io, mdir, synth_opts));

        try tmp.dir.deleteFile(io, "model/utq_config.json");
        const cfg =
            "{" ++ base_abi ++ ",\"shard_sha256\":{\"s0.safetensors\":\"" ++ dummy_hex ++ "\"}," ++
            "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"s0.safetensors\"}}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "model/utq_config.json", .data = cfg });
        tmp.dir.symLink(io, "../outside.json", "model/model.safetensors.index.json", .{}) catch return error.SkipZigTest;
        try std.testing.expectError(error.PathEscape, utq.manifest.verifyDirPlan(gpa, io, mdir, synth_opts));
    }
}
