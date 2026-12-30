//! Unit tests for backend-independent `utq.v1` checkpoint tensor planning and byte budgeting.

const std = @import("std");
const utq = @import("utq_format");

const fixture_dir = "zig/tests/fixtures/utq_v1";

fn sha256Hex(data: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

fn writePassthroughShard(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, tensor_name: []const u8, n: usize, k: usize) ![64]u8 {
    const nbytes = n * k * 2;
    const hdr = try std.fmt.allocPrint(
        gpa,
        "{{\"__metadata__\":{{\"format\":\"pt\"}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ tensor_name, n, k, nbytes },
    );
    defer gpa.free(hdr);
    var out = try gpa.alloc(u8, 8 + hdr.len + nbytes);
    defer gpa.free(out);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8..][0..hdr.len], hdr);
    @memset(out[8 + hdr.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = name, .data = out });
    return sha256Hex(out);
}

test "utq plan: canonicalPrefix strips wrapper prefixes and RateLayout.eql compares rates" {
    try std.testing.expectEqualStrings("layers.0.mlp.gate", utq.plan.canonicalPrefix("model.language_model.layers.0.mlp.gate.weight"));
    try std.testing.expectEqualStrings("embed_tokens", utq.plan.canonicalPrefix("language_model.model.embed_tokens.weight"));
    try std.testing.expectEqualStrings("lm_head", utq.plan.canonicalPrefix("model.lm_head.weight"));

    const r1: utq.plan.RateLayout = .{ .uniform = .{ .bpw_x2 = 6, .codebook = .gauss128_i8 } };
    const r2: utq.plan.RateLayout = .{ .uniform = .{ .bpw_x2 = 6, .codebook = .gauss128_i8 } };
    const r3: utq.plan.RateLayout = .{ .uniform = .{ .bpw_x2 = 8, .codebook = .gauss1024_i8 } };
    try std.testing.expect(r1.eql(r2));
    try std.testing.expect(!r1.eql(r3));
}

test "utq plan: exact budgets on aliased signs, MoE expert offsets, and non-strict passthrough shards" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Aliased signs fixture + passthrough shard in non-strict mode WITHOUT index.json.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const src_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_dir ++ "/positive/edge_signs_alias_pair.safetensors", gpa, .limited(16 << 20));
        defer gpa.free(src_bytes);
        const utq_sha = sha256Hex(src_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-L000.safetensors", .data = src_bytes });
        const pt_sha = try writePassthroughShard(gpa, io, tmp.dir, "model-pt.safetensors", "model.language_model.layers.0.mlp.gate.weight", 4, 128);

        const prov = "\"base_revision\":\"sha256:0123456789abcdef\",\"base_manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",";
        const cfg = try std.fmt.allocPrint(
            gpa,
            "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
                "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false," ++
                "\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\",{s}" ++
                "\"passthrough_shards\":[\"model-pt.safetensors\"]," ++
                "\"shard_sha256\":{{\"model-utq-L000.safetensors\":\"{s}\",\"model-pt.safetensors\":\"{s}\"}}," ++
                "\"tensors\":{{" ++
                "\"model.layers.0.self_attn.q_proj\":{{\"kind\":\"dense\",\"bpw_x2\":8,\"codebook_id\":2,\"shape\":[32,128],\"shard\":\"model-utq-L000.safetensors\",\"tied_weights\":false}}," ++
                "\"model.layers.0.self_attn.k_proj\":{{\"kind\":\"dense\",\"bpw_x2\":8,\"codebook_id\":2,\"shape\":[32,128],\"shard\":\"model-utq-L000.safetensors\",\"signs_alias\":\"model.layers.0.self_attn.q_proj.signs\"}}" ++
                "}}}}",
            .{ prov, utq_sha, pt_sha },
        );
        defer gpa.free(cfg);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg });

        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir_path);

        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir_path, .{ .strict_utq = false });
        defer cp.deinit();

        const q_proj = cp.getTrellis("layers.0.self_attn.q_proj").?;
        const k_proj = cp.getTrellis("layers.0.self_attn.k_proj").?;
        try std.testing.expectEqual(@as(?bool, false), q_proj.tied_weights);
        try std.testing.expect(k_proj.signs_alias != null);
        // q_proj=2192 B (2048 words + 128 scales + 16 signs); k_proj=2176 B (aliased signs excluded).
        try std.testing.expectEqual(@as(u64, 2192), try q_proj.uniquePackedBytes());
        try std.testing.expectEqual(@as(u64, 2176), try k_proj.uniquePackedBytes());
        try std.testing.expectEqual(@as(u64, 4368), cp.budget.trellis_bytes);
        // Passthrough shard MUST be retained even without index.json in non-strict mode.
        try std.testing.expectEqual(@as(usize, 1), cp.budget.passthrough_count);
        try std.testing.expectEqual(@as(u64, 4 * 128 * 2), cp.budget.passthrough_bytes);
        try std.testing.expectEqual(@as(u64, 4368 + 4 * 128 * 2), cp.budget.total_bytes);
        try std.testing.expect(cp.getPassthrough("layers.0.mlp.gate") != null);

        // Directly exercise collectIndexedShards on escaping symlink and malformed JSON.
        var outside = std.testing.tmpDir(.{});
        defer outside.cleanup();
        try outside.dir.writeFile(io, .{ .sub_path = "ext.json", .data = "{\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":false},\"weight_map\":{}}" });
        const ext_path = try outside.dir.realPathFileAlloc(io, "ext.json", gpa);
        defer gpa.free(ext_path);
        try tmp.dir.symLink(io, ext_path, "model.safetensors.index.json", .{});
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var sh_set: std.StringArrayHashMapUnmanaged(void) = .empty;
        try std.testing.expectError(
            error.PathEscape,
            utq.plan.collectIndexedShards(arena.allocator(), io, dir_path, dir_path, false, &sh_set),
        );
        try tmp.dir.deleteFile(io, "model.safetensors.index.json");
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{bad" });
        try std.testing.expectError(
            error.InvalidIndexJson,
            utq.plan.collectIndexedShards(arena.allocator(), io, dir_path, dir_path, false, &sh_set),
        );
    }

    // 2. MoE 4-expert fixture: expert offsets and bounds check.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const moe_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_dir ++ "/positive/edge_moe_e4.safetensors", gpa, .limited(16 << 20));
        defer gpa.free(moe_bytes);
        const moe_sha = sha256Hex(moe_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "model-utq-moe.safetensors", .data = moe_bytes });

        const prov = "\"base_revision\":\"sha256:0123456789abcdef\",\"base_manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",";
        const cfg = try std.fmt.allocPrint(
            gpa,
            "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
                "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false," ++
                "\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"overlay\",{s}" ++
                "\"shard_sha256\":{{\"model-utq-moe.safetensors\":\"{s}\"}}," ++
                "\"tensors\":{{" ++
                "\"model.layers.0.mlp.experts.gate_proj\":{{\"kind\":\"moe\",\"bpw_x2\":5,\"codebook_id\":0,\"shape\":[4,32,128],\"shard\":\"model-utq-moe.safetensors\"}}," ++
                "\"model.layers.0.mlp.experts.up_proj\":{{\"kind\":\"moe\",\"bpw_x2\":5,\"codebook_id\":0,\"shape\":[4,32,128],\"shard\":\"model-utq-moe.safetensors\",\"signs_alias\":\"model.layers.0.mlp.experts.gate_proj.signs\"}}," ++
                "\"model.layers.0.mlp.experts.down_proj\":{{\"kind\":\"moe\",\"bpw_x2\":5,\"codebook_id\":0,\"shape\":[4,32,128],\"shard\":\"model-utq-moe.safetensors\"}}" ++
                "}}}}",
            .{ prov, moe_sha },
        );
        defer gpa.free(cfg);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg });

        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir_path);

        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir_path, .{ .strict_utq = false });
        defer cp.deinit();

        const me = cp.getTrellis("layers.0.mlp.experts.gate_proj").?;
        try std.testing.expect(me.is_moe);
        try std.testing.expectEqual(@as(usize, 4), me.experts);
        const bytes_per_exp = me.words_bytes / 4;
        try std.testing.expectEqual(@as(u64, 0), try me.expertWordsOffset(0));
        try std.testing.expectEqual(bytes_per_exp * 3, try me.expertWordsOffset(3));
        try std.testing.expectError(error.InvalidExpertIndex, me.expertWordsOffset(4));
        try std.testing.expectEqual(@as(u64, 32 * 4 * 2), try me.expertScalesOffset(2));
        const sign_off_1 = try me.expertSignsOffset(1);
        try std.testing.expectEqual(if (me.signs_per_expert) @as(u64, 16) else @as(u64, 0), sign_off_1);
    }
}

test {
    _ = @import("utq_expert_test.zig");
}
