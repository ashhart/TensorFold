//! UTQ 0.3.0 additive rate (`rate_1p0`, `rate_high`) validation, decode, and append-only `pairBit` tests.

const std = @import("std");
const utq = @import("utq_format");

fn buildShard(a: std.mem.Allocator, bpw_x2: u8, cb: utq.CodebookId, req_feats_json: ?[]const u8) ![]u8 {
    const nw = utq.format.tileWords(bpw_x2);
    const n_cb: usize = 16;
    const tw_bytes = n_cb * nw * 4;
    const sc_bytes = 32 * 4;
    const sg_bytes = 4 * 4;
    const feat_part = if (req_feats_json) |rf|
        try std.fmt.allocPrint(a, ",\"required_features_json\":\"{s}\"", .{rf})
    else
        try a.dupe(u8, "");
    defer a.free(feat_part);

    const hdr = try std.fmt.allocPrint(
        a,
        "{{\"__metadata__\":{{\"schema_version\":\"utq.v1\",\"min_reader_version\":\"1\"," ++
            "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"{d}\",\"bpw_x2\":\"{d}\"{s}}}," ++
            "\"proj.trellis\":{{\"dtype\":\"U32\",\"shape\":[1,{d},{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"proj.scales\":{{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[{d},{d}]}}," ++
            "\"proj.signs\":{{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[{d},{d}]}}}}",
        .{
            @backingInt(cb), bpw_x2,              feat_part,           n_cb,                           nw, tw_bytes,
            tw_bytes,        tw_bytes + sc_bytes, tw_bytes + sc_bytes, tw_bytes + sc_bytes + sg_bytes,
        },
    );
    defer a.free(hdr);

    const total = 8 + hdr.len + tw_bytes + sc_bytes + sg_bytes;
    const raw = try a.alloc(u8, total);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8 .. 8 + hdr.len], hdr);
    const payload = raw[8 + hdr.len ..];
    for (0..n_cb * nw) |i| {
        const w: u32 = @truncate((i *% 2654435761) ^ (@as(usize, bpw_x2) *% 0x9E37_79B9) ^ @backingInt(cb));
        std.mem.writeInt(u32, payload[i * 4 ..][0..4], w, .little);
    }
    for (0..32) |i| {
        const sc: f32 = 0.25 + @as(f32, @floatFromInt(i % 7)) * 0.125;
        std.mem.writeInt(u32, payload[tw_bytes + i * 4 ..][0..4], @bitCast(sc), .little);
    }
    const signs = [_]u32{ 0xA5A5_5A5A, 0x3C3C_C3C3, 0x0F0F_F0F0, 0x5555_AAAA };
    @memcpy(payload[tw_bytes + sc_bytes ..][0..sg_bytes], std.mem.sliceAsBytes(&signs));
    return raw;
}

test "utq 0.3.0: append-only pairBit preserves 0..14 and appends 15..23" {
    try std.testing.expectEqual(@as(?u5, 0), utq.plan.pairBit(.gauss128_i8, 3));
    try std.testing.expectEqual(@as(?u5, 4), utq.plan.pairBit(.gauss128_i8, 7));
    try std.testing.expectEqual(@as(?u5, 5), utq.plan.pairBit(.gauss512_i8, 8));
    try std.testing.expectEqual(@as(?u5, 9), utq.plan.pairBit(.gauss512_i8, 12));
    try std.testing.expectEqual(@as(?u5, 10), utq.plan.pairBit(.gauss1024_i8, 8));
    try std.testing.expectEqual(@as(?u5, 14), utq.plan.pairBit(.gauss1024_i8, 12));
    try std.testing.expectEqual(@as(?u5, 15), utq.plan.pairBit(.gauss128_i8, 2));
    try std.testing.expectEqual(@as(?u5, 16), utq.plan.pairBit(.gauss512_i8, 13));
    try std.testing.expectEqual(@as(?u5, 19), utq.plan.pairBit(.gauss512_i8, 16));
    try std.testing.expectEqual(@as(?u5, 20), utq.plan.pairBit(.gauss1024_i8, 13));
    try std.testing.expectEqual(@as(?u5, 23), utq.plan.pairBit(.gauss1024_i8, 16));
    try std.testing.expectEqual(@as(?u5, null), utq.plan.pairBit(.gauss512_i8, 2));
    try std.testing.expectEqual(@as(?u5, null), utq.plan.pairBit(.gauss128_i8, 13));
}

test "utq 0.3.0: rate_high shards require iff feature and decode identically across format and oracle" {
    const gpa = std.testing.allocator;
    var x_in: [128]f32 = undefined;
    for (&x_in, 0..) |*v, i| v.* = utq.oracle.bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.125);

    for ([_]utq.CodebookId{ .gauss512_i8, .gauss1024_i8 }) |cb| {
        for (13..17) |r_usize| {
            const r: u8 = @intCast(r_usize);
            const ok_raw = try buildShard(gpa, r, cb, "[\\\"lsb_ring\\\",\\\"rate_high\\\"]");
            defer gpa.free(ok_raw);
            var info = try utq.shard.validateBytes(gpa, ok_raw, .{ .strict_utq = true });
            defer info.deinit();
            try std.testing.expect(info.has_rate_high);

            const tt = info.trellis_tensors.get("proj").?;
            const payload = ok_raw[@intCast(info.data_start)..];
            const tw = payload[@intCast(tt.trellis.begin)..@intCast(tt.trellis.end)];
            const sc = payload[@intCast(tt.scales.begin)..@intCast(tt.scales.end)];
            const sg = payload[@intCast(tt.signs.begin)..@intCast(tt.signs.end)];

            const dec = try utq.format.decodeCodesAndWrot(gpa, tw, sc, 1, 1, 16, r, cb);
            defer dec.deinit(gpa);
            const y_ref = try utq.format.refMatvecF64(gpa, dec.q_i8, sc, sg, false, 32, 128, 32, 128, 0, &x_in);
            defer gpa.free(y_ref);

            var x_rot: [128]f32 = undefined;
            try utq.oracle.rotateInputBf16(&x_in, sg, 128, 128, &x_rot);
            var y_oracle: [32]f64 = undefined;
            try utq.oracle.projectTrellisF64(tw, sc, &x_rot, 1, 16, 32, r, cb, &y_oracle);
            for (y_oracle, y_ref) |yo, yr| try std.testing.expect(@abs(yo - yr) <= 1e-2 + 1e-2 * @abs(yr));

            // Missing rate_high on a 13..16 shard must fail closed.
            const missing_raw = try buildShard(gpa, r, cb, "[\\\"lsb_ring\\\"]");
            defer gpa.free(missing_raw);
            try std.testing.expectError(error.UnsupportedRequiredFeature, utq.shard.validateBytes(gpa, missing_raw, .{ .strict_utq = true }));
        }
    }

    // Unused rate_high on a <= 12 shard must fail closed.
    const unused_raw = try buildShard(gpa, 6, .gauss128_i8, "[\\\"lsb_ring\\\",\\\"rate_high\\\"]");
    defer gpa.free(unused_raw);
    try std.testing.expectError(error.UnsupportedRequiredFeature, utq.shard.validateBytes(gpa, unused_raw, .{ .strict_utq = true }));
}

test "utq 0.3.0: rate_1p0 is presence-only on rectangular shards and manifest rate_high is strict iff" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Rectangular 1.0 bpw shard passes both with and without rate_1p0 in required_features_json.
    const r2_with = try buildShard(gpa, 2, .gauss128_i8, "[\\\"lsb_ring\\\",\\\"rate_1p0\\\"]");
    defer gpa.free(r2_with);
    var info_with = try utq.shard.validateBytes(gpa, r2_with, .{ .strict_utq = true });
    defer info_with.deinit();
    try std.testing.expect(!info_with.has_rate_high);

    const r2_without = try buildShard(gpa, 2, .gauss128_i8, "[\\\"lsb_ring\\\"]");
    defer gpa.free(r2_without);
    var info_without = try utq.shard.validateBytes(gpa, r2_without, .{ .strict_utq = true });
    defer info_without.deinit();
    try std.testing.expect(!info_without.has_rate_high);

    // Manifest-level strict iff check for rate_high (missing vs present vs config.json mismatch).
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const s_raw = try buildShard(gpa, 14, .gauss1024_i8, "[\\\"lsb_ring\\\",\\\"rate_high\\\"]");
    defer gpa.free(s_raw);
    const s_sha = utq.luts.sha256Hex(s_raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "s0.safetensors", .data = s_raw });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0" });
    const idx =
        "{\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":false}," ++
        "\"weight_map\":{\"proj.trellis\":\"s0.safetensors\",\"proj.scales\":\"s0.safetensors\",\"proj.signs\":\"s0.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });

    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const prov = "\"base_revision\":\"rev0\",\"base_manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",";

    // Missing rate_high in utq_config.json -> fails closed.
    const cfg_missing = try std.fmt.allocPrint(
        gpa,
        "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
            "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false," ++
            "\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\",{s}" ++
            "\"required_features\":[\"lsb_ring\"],\"shard_sha256\":{{\"s0.safetensors\":\"{s}\"}}," ++
            "\"tensors\":{{\"proj\":{{\"kind\":\"dense\",\"bpw_x2\":14,\"codebook_id\":2,\"shard\":\"s0.safetensors\"}}}}}}",
        .{ prov, s_sha },
    );
    defer gpa.free(cfg_missing);
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg_missing });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"quantization_config\":{\"quant_method\":\"utq\",\"required_features\":[\"lsb_ring\",\"rate_high\"]}}" });
    try std.testing.expectError(error.UnsupportedRequiredFeature, utq.manifest.verifyDir(gpa, io, dir, .{ .allow_empty_passthrough = true }));

    // Present in utq_config.json but missing in config.json -> fails closed.
    const cfg_ok = try std.fmt.allocPrint(
        gpa,
        "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
            "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false," ++
            "\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\",{s}" ++
            "\"required_features\":[\"lsb_ring\",\"rate_high\"],\"shard_sha256\":{{\"s0.safetensors\":\"{s}\"}}," ++
            "\"tensors\":{{\"proj\":{{\"kind\":\"dense\",\"bpw_x2\":14,\"codebook_id\":2,\"shard\":\"s0.safetensors\"}}}}}}",
        .{ prov, s_sha },
    );
    defer gpa.free(cfg_ok);
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg_ok });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"quantization_config\":{\"quant_method\":\"utq\",\"required_features\":[\"lsb_ring\"]}}" });
    try std.testing.expectError(error.UnsupportedRequiredFeature, utq.manifest.verifyDir(gpa, io, dir, .{ .allow_empty_passthrough = true }));

    // Explicit null quantization_config on a rate_high checkpoint -> fails closed.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"quantization_config\":null}" });
    try std.testing.expectError(error.UnsupportedRequiredFeature, utq.manifest.verifyDir(gpa, io, dir, .{ .allow_empty_passthrough = true }));

    // Present in both -> passes.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"quantization_config\":{\"quant_method\":\"utq\",\"required_features\":[\"lsb_ring\",\"rate_high\"]}}" });
    const summary = try utq.manifest.verifyDir(gpa, io, dir, .{ .allow_empty_passthrough = true });
    try std.testing.expectEqual(@as(u8, 14), summary.min_bpw_x2);
    try std.testing.expectEqual(@as(u8, 14), summary.max_bpw_x2);
}

test "utq 0.3.0: complete non-rate_high checkpoint accepts explicit null quantization_config" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const s_raw = try buildShard(gpa, 6, .gauss128_i8, "[\\\"lsb_ring\\\"]");
    defer gpa.free(s_raw);
    const s_sha = utq.luts.sha256Hex(s_raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "s0.safetensors", .data = s_raw });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0" });
    const idx =
        "{\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":false}," ++
        "\"weight_map\":{\"proj.trellis\":\"s0.safetensors\",\"proj.scales\":\"s0.safetensors\",\"proj.signs\":\"s0.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });

    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const prov = "\"base_revision\":\"rev0\",\"base_manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",";
    const cfg = try std.fmt.allocPrint(
        gpa,
        "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
            "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false," ++
            "\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\",{s}" ++
            "\"required_features\":[\"lsb_ring\"],\"shard_sha256\":{{\"s0.safetensors\":\"{s}\"}}," ++
            "\"tensors\":{{\"proj\":{{\"kind\":\"dense\",\"bpw_x2\":6,\"codebook_id\":0,\"shard\":\"s0.safetensors\"}}}}}}",
        .{ prov, s_sha },
    );
    defer gpa.free(cfg);
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":null}" });
    const summary = try utq.manifest.verifyDir(gpa, io, dir, .{ .allow_empty_passthrough = true });
    try std.testing.expectEqual(@as(u8, 6), summary.min_bpw_x2);
    try std.testing.expectEqual(@as(u8, 6), summary.max_bpw_x2);
}
