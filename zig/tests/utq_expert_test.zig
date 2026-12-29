//! Ragged expert metadata and single-row embedding conformance without a GPU.
const std = @import("std");
const utq = @import("utq_format");
const t = std.testing;
const a = t.allocator;
const io = t.io;

const header =
    \\{"__metadata__":{"format":"utq.v1","mul_const":"0x6B859E4D","bit_order":"lsb_ring",
    \\ "min_reader_version":"1","required_features_json":"[\"per_expert_bpw\"]","kind_map_json":"{\"m\":\"moe\"}"},
    \\ "m.trellis_flat":{"dtype":"U32","shape":[1088],"data_offsets":[0,4352]},
    \\ "m.scales":{"dtype":"F32","shape":[2,32],"data_offsets":[4352,4608]},
    \\ "m.signs":{"dtype":"U32","shape":[4],"data_offsets":[4608,4624]},
    \\ "m.expert_bpw_x2":{"dtype":"U8","shape":[2],"data_offsets":[4624,4626]},
    \\ "m.expert_codebook_id":{"dtype":"U8","shape":[2],"data_offsets":[4626,4628]}}
;

const manifest =
    \\{"schema_version":"utq.v1","min_reader_version":1,"mul_const":"0x6B859E4D","bit_order":"lsb_ring",
    \\ "tile_shape":"32x8","hadamard_block":128,"rot_out":false,"tail_bite":true,"signs_dtype":"packed_1bit_u32",
    \\ "packaging_mode":"complete","required_features":["per_expert_bpw"],
    \\ "tensors":{"m":{"kind":"moe","per_expert":true,"shape":[2,32,128],
    \\ "bpw_x2_set":[10,7],"codebook_id_set":[0,2],"shard":"layer.safetensors"}}}
;

fn shard(h: []const u8, tables: [4]u8) ![]u8 {
    return makeShard(h, tables, 4628);
}

fn makeShard(h: []const u8, tables: [4]u8, size: usize) ![]u8 {
    const raw = try a.alloc(u8, 8 + h.len + size);
    std.mem.writeInt(u64, raw[0..8], h.len, .little);
    @memcpy(raw[8..][0..h.len], h);
    @memset(raw[8 + h.len ..], 0);
    @memcpy(raw[raw.len - 4 ..], &tables);
    return raw;
}

const valid = [4]u8{ 7, 10, 0, 2 };
const Mutation = struct { []const u8, []const u8, anyerror };

test "ragged directory reconciles the actual expert pairs, byte offsets, feature gate and manifest sets" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const raw = try shard(header, valid);
    defer a.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "layer.safetensors", .data = raw });
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = manifest });
    const opts: utq.manifest.DirOptions = .{ .strict_utq = false };
    var cp = try utq.plan.buildCheckpointPlan(a, io, dir, opts);
    defer cp.deinit();
    const m = cp.getTrellis("m").?;
    try t.expectEqual(0, cp.passthrough.count());
    try t.expectEqual(4628, cp.budget.total_bytes);
    try t.expectEqual(7, cp.summary.min_bpw_x2);
    try t.expectEqual(10, cp.summary.max_bpw_x2);
    try t.expectEqual(0x1010, m.rate.per_expert.pair_mask);
    try t.expectEqual(448, m.rate.per_expert.word_offsets[1]);
    try t.expectEqual(1792, try m.expertWordsOffset(1));
    try t.expectEqual(.gauss1024_i8, (try m.expertPair(1)).codebook);
    try t.expectError(error.InvalidExpertIndex, m.expertWordsOffset(2));
    try t.expect(m.rate.eql(m.rate));
    var other = m.rate;
    other.per_expert.bpw_x2 = &.{ 10, 7 };
    try t.expect(!other.eql(m.rate));
    for ([_]Mutation{
        .{ "\"per_expert_bpw\"", "\"lsb_ring\"", error.UnsupportedRequiredFeature },
        .{ "\"per_expert_bpw\"", "\"unknown\"", error.UnsupportedRequiredFeature },
        .{ "[10,7]", "[7]", error.ManifestShardMismatch },
        .{ "[0,2]", "[0,1]", error.ManifestShardMismatch },
        .{ "\"per_expert\":true", "\"per_expert\":false", error.ManifestShardMismatch },
        .{ "\"kind\":\"moe\"", "\"kind\":\"dense\"", error.ManifestShardMismatch },
        .{ "\"shard\":", "\"codebook_id\":2,\"shard\":", error.ManifestShardMismatch },
        .{ "\"shard\":", "\"bpw_x2\":7,\"shard\":", error.ManifestShardMismatch },
    }) |edit| {
        const changed = try std.mem.replaceOwned(u8, a, manifest, edit[0], edit[1]);
        defer a.free(changed);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = changed });
        try t.expectError(edit[2], utq.manifest.verifyDir(a, io, dir, opts));
    }
}

test "flat shards reject conflicting metadata, invalid pairs and lengths, ambiguity and orphan tables" {
    var info = blk: {
        const raw = try shard(header, valid);
        defer a.free(raw);
        break :blk try utq.shard.validateBytes(a, raw, .{});
    };
    defer info.deinit();
    try t.expectEqual(2, info.trellis_tensors.get("m").?.experts);
    const meta = "\"format\":";
    for ([_]Mutation{
        .{ "per_expert_bpw", "lsb_ring", error.InvalidTrellisTensor },
        .{ "per_expert_bpw", "future_feature", error.UnsupportedRequiredFeature },
        .{ "m.expert_bpw_x2", "z.expert_bpw_x2", error.InvalidTrellisTensor },
        .{ "m.expert_codebook_id", "z.expert_codebook_id", error.InvalidTrellisTensor },
        .{ "m.expert_codebook_id", "m.trellis", error.InvalidTrellisTensor },
        .{ "m.expert_bpw_x2", "ignored", error.MissingCompanionTensor },
        .{ "m.expert_codebook_id", "ignored", error.MissingCompanionTensor },
        .{ "moe", "dense", error.KindRankMismatch },
        .{ meta, "\"codebook_id\":\"2\"," ++ meta, error.ConflictingCodebook },
        .{ meta, "\"bpw_x2\":\"7\"," ++ meta, error.ConflictingRate },
        .{ meta, "\"bpw_x2_map_json\":\"{\\\"m\\\":7}\"," ++ meta, error.ConflictingRate },
        .{ meta, "\"codebook_map_json\":\"{\\\"m\\\":2}\"," ++ meta, error.ConflictingCodebook },
        .{ "\"U8\"", "\"I8\"", error.InvalidRateMetadata },
        .{ "[1088]", "[1,1088]", error.InvalidTrellisTensor },
    }) |edit| {
        const h = try std.mem.replaceOwned(u8, a, header, edit[0], edit[1]);
        defer a.free(h);
        const raw = try shard(h, valid);
        defer a.free(raw);
        try t.expectError(edit[2], utq.shard.validateBytes(a, raw, .{}));
    }
    for ([_][4]u8{ .{ 8, 10, 0, 2 }, .{ 7, 10, 0, 3 }, .{ 7, 13, 0, 2 }, .{ 7, 9, 0, 2 } }, 0..) |tables, i| {
        const raw = try shard(header, tables);
        defer a.free(raw);
        try t.expectError(if (i == 3) error.InvalidTrellisTensor else error.InvalidRateCodebook, utq.shard.validateBytes(a, raw, .{}));
    }
}

test "BF16 embedding rows agree bit for bit with full reference decode across a tile seam" {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, "zig/tests/fixtures/utq_v1/positive/edge_embedding_tied.safetensors", a, .limited(1 << 20));
    defer a.free(raw);
    var info = try utq.shard.validateBytes(a, raw, .{});
    defer info.deinit();
    const m = info.trellis_tensors.get("model.embed_tokens").?;
    const data = raw[info.data_start..];
    const tw = data[m.trellis.begin..m.trellis.end];
    const scales = data[m.scales.begin..m.scales.end];
    const signs = data[m.signs.begin..m.signs.end];
    // Full L1 W_rot plane, fixed FP32 Sylvester butterflies, signs and oracle.bf16Round, in row-major order.
    const expected = "2a8fceba44d2d8df346c9d26f4e3a06b37598e053c66b8c64f745f3025b826d1";
    var rows: [50][128]u16 = undefined;
    for (&rows, 0..) |*row, id| {
        try utq.format.decodeRowBf16(tw, scales, signs, id, 2, 16, 8, .gauss1024_i8, row);
        for (row) |*b| b.* = std.mem.nativeToLittle(u16, b.*);
    }
    try t.expectEqualStrings(expected, &utq.luts.sha256Hex(std.mem.asBytes(&rows)));
    var out: [128]u16 = undefined;
    try t.expectError(error.TokenOutOfRange, utq.format.decodeRowBf16(tw, scales, signs, 64, 2, 16, 8, .gauss1024_i8, &out));
    try t.expectError(error.InvalidPayloadSize, utq.format.decodeRowBf16(tw[1..], scales, signs, 0, 2, 16, 8, .gauss1024_i8, &out));
}

test "strict verification reads the expert tables from a hashed indexed shard" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const raw = try shard(header, valid);
    defer a.free(raw);
    const index =
        \\{"metadata":{"utq_quantized_shards_only":false},"weight_map":{
        \\ "m.trellis_flat":"layer.safetensors","m.scales":"layer.safetensors","m.signs":"layer.safetensors",
        \\ "m.expert_bpw_x2":"layer.safetensors","m.expert_codebook_id":"layer.safetensors"}}
    ;
    const extra =
        \\,"base_revision":"test","base_manifest_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\ "shard_sha256":{"layer.safetensors":"
    ;
    const cfg = try std.mem.concat(a, u8, &.{ manifest[0 .. manifest.len - 1], extra, &utq.luts.sha256Hex(raw), "\"}}" });
    defer a.free(cfg);
    const files = [_]struct { []const u8, []const u8 }{
        .{ "layer.safetensors", raw },                                                                                         .{ "model.safetensors.index.json", index }, .{ "utq_config.json", cfg },
        .{ "config.json", "{\"quantization_config\":{\"quant_method\":\"utq\",\"required_features\":[\"per_expert_bpw\"]}}" }, .{ "LICENSE", "fixture" },                  .{ "tokenizer.json", "{}" },
    };
    for (files) |file| try tmp.dir.writeFile(io, .{ .sub_path = file[0], .data = file[1] });
    const summary = try utq.manifest.verifyDir(a, io, dir, .{ .verify_hashes = true, .allow_empty_passthrough = true });
    try t.expectEqual(1, summary.utq_tensor_count);
    raw[raw.len - 1] = 0;
    try tmp.dir.writeFile(io, .{ .sub_path = "layer.safetensors", .data = raw });
    try t.expectError(error.InvalidRateCodebook, utq.manifest.verifyDir(a, io, dir, .{ .allow_empty_passthrough = true }));
}

test "flat projections accept per-expert signs and resolve a shared signs alias" {
    const per = try std.mem.replaceOwned(u8, a, header, "[4],\"data_offsets\":[4608,4624]", "[2,4],\"data_offsets\":[4608,4640]");
    defer a.free(per);
    const h = try std.mem.replaceOwned(u8, a, per, "4624,4626", "4640,4642");
    defer a.free(h);
    const h2 = try std.mem.replaceOwned(u8, a, h, "4626,4628", "4642,4644");
    defer a.free(h2);
    const raw = try makeShard(h2, valid, 4644);
    defer a.free(raw);
    var per_info = try utq.shard.validateBytes(a, raw, .{});
    defer per_info.deinit();
    try t.expect(per_info.trellis_tensors.get("m").?.signs_per_expert);
    const renamed = try std.mem.replaceOwned(u8, a, header, "m.signs", "gate.signs");
    defer a.free(renamed);
    const alias = try std.mem.replaceOwned(u8, a, renamed, "\"format\":", "\"signs_alias_json\":\"{\\\"m\\\":\\\"gate.signs\\\"}\",\"format\":");
    defer a.free(alias);
    const alias_raw = try shard(alias, valid);
    defer a.free(alias_raw);
    var shared = try utq.shard.validateBytes(a, alias_raw, .{});
    defer shared.deinit();
    try t.expectEqualStrings("gate.signs", shared.trellis_tensors.get("m").?.signs_name);
}

test "cross-shard provenance allows verified equivalent encoder_tag peers and rejects unknown or empty tags" {
    const mkInfo = struct {
        fn make(tag: ?[]const u8) !utq.shard.ShardInfo {
            const raw = try shard(header, valid);
            defer a.free(raw);
            var si = try utq.shard.validateBytes(a, raw, .{});
            errdefer si.deinit();
            const ma = si.arena.allocator();
            try si.metadata.put(ma, "model_fingerprint", "fp_abc");
            if (tag) |v| try si.metadata.put(ma, "encoder_tag", try ma.dupe(u8, v));
            return si;
        }
    }.make;

    var loaded: std.StringHashMapUnmanaged(utq.shard.ShardInfo) = .empty;
    defer {
        var it = loaded.valueIterator();
        while (it.next()) |si| si.deinit();
        loaded.deinit(a);
    }
    try t.expectEqual(@as(usize, 34), utq.manifest_checks.equivalent_encoder_tag_groups[0].len);
    try loaded.put(a, "model-utq-L000.safetensors", try mkInfo("5c606fa222bd"));
    try loaded.put(a, "model-utq-L001.safetensors", try mkInfo("metal_d471c8442241"));
    const both = [_][]const u8{ "model-utq-L000.safetensors", "model-utq-L001.safetensors" };
    try utq.manifest_checks.validateCrossShardProvenance(a, &loaded, &both);

    try loaded.getPtr("model-utq-L001.safetensors").?.metadata.put(loaded.getPtr("model-utq-L001.safetensors").?.arena.allocator(), "encoder_tag", "unknown_tag");
    try t.expectError(error.ManifestShardMismatch, utq.manifest_checks.validateCrossShardProvenance(a, &loaded, &both));

    try loaded.getPtr("model-utq-L000.safetensors").?.metadata.put(loaded.getPtr("model-utq-L000.safetensors").?.arena.allocator(), "encoder_tag", "   ");
    try loaded.getPtr("model-utq-L001.safetensors").?.metadata.put(loaded.getPtr("model-utq-L001.safetensors").?.arena.allocator(), "encoder_tag", "   ");
    try t.expectError(error.ManifestShardMismatch, utq.manifest_checks.validateCrossShardProvenance(a, &loaded, &both));
}

test "verbatim passthrough shards accept upstream framework format tags only without UTQ metadata" {
    const z = [4]u8{ 0, 0, 0, 0 };
    for ([_][]const u8{ "pt", "np", "tf", "flax", "mlx", "paddle" }) |tag| {
        const hdr = try std.fmt.allocPrint(a, "{{\"__metadata__\":{{\"format\":\"{s}\"}},\"norm.w\":{{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}}}", .{tag});
        defer a.free(hdr);
        const raw = try makeShard(hdr, z, 8);
        defer a.free(raw);
        var ok = try utq.shard.validateBytes(a, raw, .{ .strict_utq = false });
        ok.deinit();
        try t.expectError(error.InvalidMetadata, utq.shard.validateBytes(a, raw, .{ .strict_utq = true }));
    }
    const bad = try makeShard("{\"__metadata__\":{\"format\":\"other\"},\"norm.w\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}", z, 8);
    defer a.free(bad);
    try t.expectError(error.InvalidMetadata, utq.shard.validateBytes(a, bad, .{ .strict_utq = false }));
    const mixed = try makeShard("{\"__metadata__\":{\"format\":\"mlx\",\"mul_const\":\"0x6B859E4D\"},\"norm.w\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}", z, 8);
    defer a.free(mixed);
    try t.expectError(error.InvalidMetadata, utq.shard.validateBytes(a, mixed, .{ .strict_utq = false }));
    for ([_][]const u8{
        "\"rot_out\":\"false\"",
        "\"tail_bite\":\"true\"",
        "\"signs_dtype\":\"packed_1bit_u32\"",
        "\"tile_shape\":\"32x8\"",
        "\"hadamard_block\":\"128\"",
        "\"scale_factor\":\"128.0\"",
        "\"format_version\":\"1\"",
        "\"kind_map_json\":\"{}\"",
        "\"orig_shapes_json\":\"{}\"",
        "\"tied_weights_json\":\"{}\"",
    }) |abi_kv| {
        const hdr = try std.fmt.allocPrint(a, "{{\"__metadata__\":{{\"format\":\"mlx\",{s}}},\"norm.w\":{{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}}}", .{abi_kv});
        defer a.free(hdr);
        const raw = try makeShard(hdr, z, 8);
        defer a.free(raw);
        try t.expectError(error.InvalidMetadata, utq.shard.validateBytes(a, raw, .{ .strict_utq = false }));
    }
}

test "device and Metal admission sizing account for per-expert descriptors, realignment, and alias-only signs" {
    const experts: usize = 256;
    var cp: utq.plan.CheckpointPlan = .{
        .arena = std.heap.ArenaAllocator.init(a),
        .summary = undefined,
        .shards = &.{ "s0.safetensors", "s1.safetensors" },
        .auxiliary = .{ .arena = std.heap.ArenaAllocator.init(a) },
    };
    defer cp.deinit();
    const ma = cp.arena.allocator();
    const bpw = try ma.alloc(u8, experts);
    @memset(bpw, 4);
    const cbs = try ma.alloc(utq.luts.CodebookId, experts);
    @memset(cbs, .gauss128_i8);
    const offs = try ma.alloc(u64, experts);
    @memset(offs, 0);
    const pe: utq.plan.RateLayout = .{ .per_expert = .{ .bpw_x2 = bpw, .codebook = cbs, .word_offsets = offs, .pair_mask = 1 } };
    const unif: utq.plan.RateLayout = .{ .uniform = .{ .bpw_x2 = 4, .codebook = .gauss128_i8 } };
    // Gate ragged, up uniform (shares signs via alias), down ragged; plus an alias-only sign plane in s1.
    try cp.trellis.put(ma, "layers.0.mlp.experts.gate_proj", .{
        .prefix = "layers.0.mlp.experts.gate_proj",
        .kind = .moe,
        .shard_rel = "s0.safetensors",
        .data_start = 64,
        .aligned_16kb = true,
        .rate = pe,
        .is_moe = true,
        .experts = experts,
        .n_rt = 1,
        .n_cb = 16,
        .orig_n = 32,
        .orig_k = 128,
        .signs_per_expert = false,
        .signs_name = "gate.signs",
        .signs_alias = null,
        .tied_weights = null,
        .words_off = 64,
        .words_bytes = 1024,
        .scales_off = 1088,
        .scales_bytes = 512,
        .signs_off = 1600,
        .signs_bytes = 16,
    });
    try cp.trellis.put(ma, "layers.0.mlp.experts.up_proj", .{
        .prefix = "layers.0.mlp.experts.up_proj",
        .kind = .moe,
        .shard_rel = "s0.safetensors",
        .data_start = 64,
        .aligned_16kb = true,
        .rate = unif,
        .is_moe = true,
        .experts = experts,
        .n_rt = 1,
        .n_cb = 16,
        .orig_n = 32,
        .orig_k = 128,
        .signs_per_expert = false,
        .signs_name = "gate.signs",
        .signs_alias = "gate.signs",
        .tied_weights = null,
        .words_off = 1616,
        .words_bytes = 1024,
        .scales_off = 2640,
        .scales_bytes = 512,
        .signs_off = 1600,
        .signs_bytes = 16,
    });
    try cp.trellis.put(ma, "layers.0.mlp.experts.down_proj", .{
        .prefix = "layers.0.mlp.experts.down_proj",
        .kind = .moe,
        .shard_rel = "s0.safetensors",
        .data_start = 64,
        .aligned_16kb = true,
        .rate = pe,
        .is_moe = true,
        .experts = experts,
        .n_rt = 1,
        .n_cb = 16,
        .orig_n = 32,
        .orig_k = 128,
        .signs_per_expert = false,
        .signs_name = "down.signs",
        .signs_alias = null,
        .tied_weights = null,
        .words_off = 3152,
        .words_bytes = 1024,
        .scales_off = 4176,
        .scales_bytes = 512,
        .signs_off = 4688,
        .signs_bytes = 16,
    });
    // Alias-only sign plane in s1 (unaligned offset 65 triggers 16B realignment on Metal).
    try cp.trellis.put(ma, "layers.0.self_attn.q_proj", .{
        .prefix = "layers.0.self_attn.q_proj",
        .kind = .dense,
        .shard_rel = "s1.safetensors",
        .data_start = 64,
        .aligned_16kb = false,
        .rate = unif,
        .is_moe = false,
        .experts = 1,
        .n_rt = 1,
        .n_cb = 16,
        .orig_n = 32,
        .orig_k = 128,
        .signs_per_expert = false,
        .signs_name = "shared.signs",
        .signs_alias = "shared.signs",
        .tied_weights = null,
        .words_off = 65,
        .words_bytes = 20,
        .scales_off = 85,
        .scales_bytes = 12,
        .signs_off = 97,
        .signs_bytes = 16,
    });
    const lut_len = utq.luts.canonical_blob.len;
    // CUDA: LUT + s0 (3*1024 + 3*512 + 2*16 + 2*2304) + s1 (20 + 12 + 16 alias-only signs).
    const want_cuda = lut_len + (3 * 1024 + 3 * 512 + 2 * 16 + 2 * 2304) + (20 + 12 + 16);
    try t.expectEqual(want_cuda, try cp.deviceTrellisBytes());
    // Metal: LUT + s0 (3*1024 + 3*512 + 2*16) + s1 realigned (32 + 16 + 16) + descs ((2 + 1) * 256 * 16).
    const want_metal = lut_len + (3 * 1024 + 3 * 512 + 2 * 16) + (32 + 16 + 16) + 3 * 256 * 16;
    try t.expectEqual(want_metal, try cp.metalTrellisBytes(1, experts));
    try t.expect(want_metal > want_cuda);
}
