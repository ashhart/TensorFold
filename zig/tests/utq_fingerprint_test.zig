const std = @import("std");
const utq = @import("utq_format");

fn writeSynthShard(io: std.Io, dir: std.Io.Dir, sub_path: []const u8, hdr: []const u8, payload_len: usize) !void {
    var f = try dir.createFile(io, sub_path, .{});
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, hdr.len, .little);
    try f.writeStreamingAll(io, &len_buf);
    try f.writeStreamingAll(io, hdr);
    var zeros: [1024]u8 = @splat(0);
    var rem = payload_len;
    while (rem > 0) {
        const chunk = @min(rem, zeros.len);
        try f.writeStreamingAll(io, zeros[0..chunk]);
        rem -= chunk;
    }
}

test "utq.v1 security: compat_fingerprint parity, null shard_sha256 refusal, and mixed-layer BF16 passthrough" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const hex64 = "0000000000000000000000000000000000000000000000000000000000000000";
    const abi =
        "\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
        "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128," ++
        "\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"scale_factor\":128.0," ++
        "\"base_revision\":\"rev0\",\"base_manifest_sha256\":\"" ++ hex64 ++ "\"";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });

    // Layer 0 shard: 4.5 bpw (cb=1) MoE + 6.0 bpw (cb=2) dense siblings in_proj_qkv/in_proj_z.
    const l0_hdr =
        "{\"__metadata__\":{\"schema_version\":\"utq.v1\",\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\"," ++
        "\"codebook_map_json\":\"{\\\"model.layers.0.mlp.experts.gate_proj\\\":1,\\\"model.layers.0.linear_attn.in_proj_qkv\\\":2,\\\"model.layers.0.linear_attn.in_proj_z\\\":2}\"," ++
        "\"signs_alias_json\":\"{\\\"model.layers.0.linear_attn.in_proj_z\\\":\\\"model.layers.0.linear_attn.in_proj_qkv.signs\\\"}\"," ++
        "\"model_fingerprint\":\"qwen4-test-fp\",\"seed\":\"42\"}," ++
        "\"model.layers.0.mlp.experts.gate_proj.trellis\":{\"dtype\":\"U32\",\"shape\":[2,1,16,36],\"data_offsets\":[0,4608]}," ++
        "\"model.layers.0.mlp.experts.gate_proj.scales\":{\"dtype\":\"F32\",\"shape\":[2,32],\"data_offsets\":[4608,4864]}," ++
        "\"model.layers.0.mlp.experts.gate_proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[4864,4880]}," ++
        "\"model.layers.0.linear_attn.in_proj_qkv.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,48],\"data_offsets\":[4880,7952]}," ++
        "\"model.layers.0.linear_attn.in_proj_qkv.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[7952,8080]}," ++
        "\"model.layers.0.linear_attn.in_proj_qkv.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[8080,8096]}," ++
        "\"model.layers.0.linear_attn.in_proj_z.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,48],\"data_offsets\":[8096,11168]}," ++
        "\"model.layers.0.linear_attn.in_proj_z.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[11168,11296]}}";
    try writeSynthShard(io, tmp.dir, "model-utq-L000.safetensors", l0_hdr, 11296);

    // Same decoder layer 0 keeps linear_attn.out_proj in lossless BF16 passthrough.
    const pt_hdr = "{\"model.layers.0.linear_attn.out_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
    try writeSynthShard(io, tmp.dir, "model-utq-passthrough.safetensors", pt_hdr, 32);

    const idx_json =
        "{\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":false},\"weight_map\":{" ++
        "\"model.layers.0.mlp.experts.gate_proj.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"model.layers.0.mlp.experts.gate_proj.scales\":\"model-utq-L000.safetensors\"," ++
        "\"model.layers.0.mlp.experts.gate_proj.signs\":\"model-utq-L000.safetensors\"," ++
        "\"model.layers.0.linear_attn.in_proj_qkv.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"model.layers.0.linear_attn.in_proj_qkv.scales\":\"model-utq-L000.safetensors\"," ++
        "\"model.layers.0.linear_attn.in_proj_qkv.signs\":\"model-utq-L000.safetensors\"," ++
        "\"model.layers.0.linear_attn.in_proj_z.trellis\":\"model-utq-L000.safetensors\"," ++
        "\"model.layers.0.linear_attn.in_proj_z.scales\":\"model-utq-L000.safetensors\"," ++
        "\"model.layers.0.linear_attn.out_proj.weight\":\"model-utq-passthrough.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    const tensors_body =
        "\"passthrough_shards\":[\"model-utq-passthrough.safetensors\"]," ++
        "\"passthrough_tensors\":[\"model.layers.0.linear_attn.out_proj.weight\"]," ++
        "\"shard_sha256\":{\"model-utq-L000.safetensors\":\"" ++ hex64 ++ "\",\"model-utq-passthrough.safetensors\":\"" ++ hex64 ++ "\"}," ++
        "\"tensors\":{" ++
        "\"model.layers.0.mlp.experts.gate_proj\":{\"kind\":\"moe\",\"bpw_x2\":9,\"codebook_id\":1,\"shape\":[2,32,128],\"shard\":\"model-utq-L000.safetensors\"}," ++
        "\"model.layers.0.linear_attn.in_proj_qkv\":{\"kind\":\"dense\",\"bpw_x2\":12,\"codebook_id\":2,\"shape\":[32,128],\"shard\":\"model-utq-L000.safetensors\"}," ++
        "\"model.layers.0.linear_attn.in_proj_z\":{\"kind\":\"dense\",\"bpw_x2\":12,\"codebook_id\":2,\"shape\":[32,128],\"signs_alias\":\"model.layers.0.linear_attn.in_proj_qkv.signs\",\"shard\":\"model-utq-L000.safetensors\"}}";

    // Payload integrity must not require seed normalization without a declared fingerprint.
    const unusual = try std.mem.replaceOwned(u8, gpa, l0_hdr, "\"42\"", "\"zz\"");
    defer gpa.free(unusual);
    try writeSynthShard(io, tmp.dir, "model-utq-L000.safetensors", unusual, 11296);
    const first = try tmp.dir.readFileAlloc(io, "model-utq-L000.safetensors", gpa, .limited(65536));
    defer gpa.free(first);
    const second = try tmp.dir.readFileAlloc(io, "model-utq-passthrough.safetensors", gpa, .limited(65536));
    defer gpa.free(second);
    const config = try gpa.dupe(u8, "{" ++ abi ++ ",\"packaging_mode\":\"complete\"," ++ tensors_body ++ "}");
    defer gpa.free(config);
    const start = std.mem.indexOf(u8, config, "\"shard_sha256\"").?;
    const off = start + std.mem.indexOf(u8, config[start..], hex64).?;
    const last = std.mem.lastIndexOf(u8, config, hex64).?;
    @memcpy(config[off..][0..64], &utq.luts.sha256Hex(first));
    @memcpy(config[last..][0..64], &utq.luts.sha256Hex(second));
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = config });
    _ = try utq.manifest.verifyDir(gpa, io, dir, .{ .verify_hashes = true });
    try writeSynthShard(io, tmp.dir, "model-utq-L000.safetensors", l0_hdr, 11296);

    // Exact Python-derived compat_fingerprint for single-shard MoE (accepts uppercase hex too).
    const ok_fp = "a963ad2f69c30d8f25de9343d88f64bf309f737001c474bfa844a53d98ca681c";
    try tmp.dir.writeFile(io, .{
        .sub_path = "utq_config.json",
        .data = "{" ++ abi ++ ",\"packaging_mode\":\"complete\",\"compat_fingerprint\":\"" ++ ok_fp ++ "\"," ++ tensors_body ++ "}",
    });
    var plan = try utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true });
    defer plan.deinit(gpa);
    try std.testing.expectEqual(@as(u8, 9), plan.summary.min_bpw_x2);
    try std.testing.expectEqual(@as(u8, 12), plan.summary.max_bpw_x2);

    // Mismatched or non-hex compat_fingerprint must fail closed.
    try tmp.dir.writeFile(io, .{
        .sub_path = "utq_config.json",
        .data = "{" ++ abi ++ ",\"packaging_mode\":\"complete\",\"compat_fingerprint\":\"" ++ hex64 ++ "\"," ++ tensors_body ++ "}",
    });
    try std.testing.expectError(error.InvalidCompatFingerprint, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    try tmp.dir.writeFile(io, .{
        .sub_path = "utq_config.json",
        .data = "{" ++ abi ++ ",\"packaging_mode\":\"complete\",\"compat_fingerprint\":\"not-hex\"," ++ tensors_body ++ "}",
    });
    try std.testing.expectError(error.InvalidCompatFingerprint, utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true }));

    // Multi-shard different-shape MoE must match Python two-shard outer digest.
    const l1_hdr =
        "{\"__metadata__\":{\"schema_version\":\"utq.v1\",\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\"," ++
        "\"codebook_id\":\"1\",\"model_fingerprint\":\"qwen4-test-fp\",\"seed\":\"42\"}," ++
        "\"model.layers.1.mlp.experts.gate_proj.trellis\":{\"dtype\":\"U32\",\"shape\":[2,2,16,36],\"data_offsets\":[0,9216]}," ++
        "\"model.layers.1.mlp.experts.gate_proj.scales\":{\"dtype\":\"F32\",\"shape\":[2,64],\"data_offsets\":[9216,9728]}," ++
        "\"model.layers.1.mlp.experts.gate_proj.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[9728,9744]}}";
    try writeSynthShard(io, tmp.dir, "model-utq-L001.safetensors", l1_hdr, 9744);
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":false},\"weight_map\":{" ++
            "\"model.layers.0.mlp.experts.gate_proj.trellis\":\"model-utq-L000.safetensors\"," ++
            "\"model.layers.0.mlp.experts.gate_proj.scales\":\"model-utq-L000.safetensors\"," ++
            "\"model.layers.0.mlp.experts.gate_proj.signs\":\"model-utq-L000.safetensors\"," ++
            "\"model.layers.0.linear_attn.in_proj_qkv.trellis\":\"model-utq-L000.safetensors\"," ++
            "\"model.layers.0.linear_attn.in_proj_qkv.scales\":\"model-utq-L000.safetensors\"," ++
            "\"model.layers.0.linear_attn.in_proj_qkv.signs\":\"model-utq-L000.safetensors\"," ++
            "\"model.layers.0.linear_attn.in_proj_z.trellis\":\"model-utq-L000.safetensors\"," ++
            "\"model.layers.0.linear_attn.in_proj_z.scales\":\"model-utq-L000.safetensors\"," ++
            "\"model.layers.1.mlp.experts.gate_proj.trellis\":\"model-utq-L001.safetensors\"," ++
            "\"model.layers.1.mlp.experts.gate_proj.scales\":\"model-utq-L001.safetensors\"," ++
            "\"model.layers.1.mlp.experts.gate_proj.signs\":\"model-utq-L001.safetensors\"," ++
            "\"model.layers.0.linear_attn.out_proj.weight\":\"model-utq-passthrough.safetensors\"}}",
    });
    const two_fp = "54d57d32ee5f5eac3c3f160072467f795ab8ab4a1589acec609c2589b893a57a";
    try tmp.dir.writeFile(io, .{
        .sub_path = "utq_config.json",
        .data = "{" ++ abi ++ ",\"packaging_mode\":\"complete\",\"compat_fingerprint\":\"" ++ two_fp ++ "\"," ++
            "\"passthrough_shards\":[\"model-utq-passthrough.safetensors\"]," ++
            "\"passthrough_tensors\":[\"model.layers.0.linear_attn.out_proj.weight\"]," ++
            "\"shard_sha256\":{\"model-utq-L000.safetensors\":\"" ++ hex64 ++ "\",\"model-utq-L001.safetensors\":\"" ++ hex64 ++ "\",\"model-utq-passthrough.safetensors\":\"" ++ hex64 ++ "\"}," ++
            "\"tensors\":{" ++
            "\"model.layers.0.mlp.experts.gate_proj\":{\"kind\":\"moe\",\"bpw_x2\":9,\"codebook_id\":1,\"shape\":[2,32,128],\"shard\":\"model-utq-L000.safetensors\"}," ++
            "\"model.layers.0.linear_attn.in_proj_qkv\":{\"kind\":\"dense\",\"bpw_x2\":12,\"codebook_id\":2,\"shape\":[32,128],\"shard\":\"model-utq-L000.safetensors\"}," ++
            "\"model.layers.0.linear_attn.in_proj_z\":{\"kind\":\"dense\",\"bpw_x2\":12,\"codebook_id\":2,\"shape\":[32,128],\"signs_alias\":\"model.layers.0.linear_attn.in_proj_qkv.signs\",\"shard\":\"model-utq-L000.safetensors\"}," ++
            "\"model.layers.1.mlp.experts.gate_proj\":{\"kind\":\"moe\",\"bpw_x2\":9,\"codebook_id\":1,\"shape\":[2,64,128],\"shard\":\"model-utq-L001.safetensors\"}}}",
    });
    var plan2 = try utq.manifest.verifyDirPlan(gpa, io, dir, .{ .strict_utq = true });
    defer plan2.deinit(gpa);

    // Declared compat_fingerprint without derivable MoE provenance and explicit null shard_sha256 both fail.
    var ov = std.testing.tmpDir(.{});
    defer ov.cleanup();
    const odir = try ov.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(odir);
    const d_hdr =
        "{\"__metadata__\":{\"schema_version\":\"utq.v1\",\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\"}," ++
        "\"p.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[0,1280]}," ++
        "\"p.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1280,1408]}," ++
        "\"p.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1408,1424]}}";
    try writeSynthShard(io, ov.dir, "s0.safetensors", d_hdr, 1424);
    try ov.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"metadata\":{\"packaging_mode\":\"overlay\",\"utq_quantized_shards_only\":true},\"weight_map\":{\"p.trellis\":\"s0.safetensors\",\"p.scales\":\"s0.safetensors\",\"p.signs\":\"s0.safetensors\"}}",
    });
    try ov.dir.writeFile(io, .{
        .sub_path = "utq_config.json",
        .data = "{" ++ abi ++ ",\"packaging_mode\":\"overlay\",\"compat_fingerprint\":\"" ++ ok_fp ++ "\",\"tensors\":{\"p\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"s0.safetensors\"}}}",
    });
    try std.testing.expectError(error.InvalidCompatFingerprint, utq.manifest.verifyDirPlan(gpa, io, odir, .{ .strict_utq = true }));

    try ov.dir.writeFile(io, .{
        .sub_path = "utq_config.json",
        .data = "{" ++ abi ++ ",\"packaging_mode\":\"overlay\",\"shard_sha256\":null,\"tensors\":{\"p\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"s0.safetensors\"}}}",
    });
    try std.testing.expectError(error.InvalidManifestJson, utq.manifest.verifyDirPlan(gpa, io, odir, .{ .strict_utq = true }));

    // Hugging Face Hub snapshot layout (snapshots/<rev>/x -> ../../blobs/<etag>) must verify end-to-end.
    var hf = std.testing.tmpDir(.{});
    defer hf.cleanup();
    try hf.dir.createDirPath(io, "models--o--m/blobs");
    try hf.dir.createDirPath(io, "models--o--m/snapshots/rev1");
    try writeSynthShard(io, hf.dir, "models--o--m/blobs/b_s0", d_hdr, 1424);
    try hf.dir.writeFile(io, .{
        .sub_path = "models--o--m/blobs/b_idx",
        .data = "{\"metadata\":{\"packaging_mode\":\"overlay\",\"utq_quantized_shards_only\":true},\"weight_map\":{\"p.trellis\":\"s0.safetensors\",\"p.scales\":\"s0.safetensors\",\"p.signs\":\"s0.safetensors\"}}",
    });
    try hf.dir.writeFile(io, .{
        .sub_path = "models--o--m/blobs/b_cfg",
        .data = "{" ++ abi ++ ",\"packaging_mode\":\"overlay\",\"tensors\":{\"p\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"s0.safetensors\"}}}",
    });
    hf.dir.symLink(io, "../../blobs/b_s0", "models--o--m/snapshots/rev1/s0.safetensors", .{}) catch return error.SkipZigTest;
    hf.dir.symLink(io, "../../blobs/b_idx", "models--o--m/snapshots/rev1/model.safetensors.index.json", .{}) catch return error.SkipZigTest;
    hf.dir.symLink(io, "../../blobs/b_cfg", "models--o--m/snapshots/rev1/utq_config.json", .{}) catch return error.SkipZigTest;
    const hf_snap = try hf.dir.realPathFileAlloc(io, "models--o--m/snapshots/rev1", gpa);
    defer gpa.free(hf_snap);
    var hf_plan = try utq.manifest.verifyDirPlan(gpa, io, hf_snap, .{ .strict_utq = true });
    defer hf_plan.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), hf_plan.utq_shards.len);
}
