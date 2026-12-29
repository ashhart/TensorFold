//! UTQ group-64 auxiliary formats with weights and scales in separate passthrough shards.

const std = @import("std");
const utq = @import("utq_format");
const a = std.testing.allocator;
const io = std.testing.io;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

const weight_header =
    \\{"__metadata__":{"utq_role":"passthrough","required_features_json":"[\"nf4_ple_gs64\"]"},
    \\ "proj.weight":{"dtype":"I8","shape":[1,128],"data_offsets":[0,128]},
    \\ "model.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"U8","shape":[1,32],"data_offsets":[128,160]},
    \\ "mtp.experts.up":{"dtype":"U8","shape":[2,2,32],"data_offsets":[160,288]}}
;

const scale_header =
    \\{"proj.weight_scale":{"dtype":"F16","shape":[1,2],"data_offsets":[0,4]},
    \\ "model.ple.ple_embedding.ngram_embedding.shard_0.weight_scale":{"dtype":"F16","shape":[1,1],"data_offsets":[4,6]},
    \\ "mtp.experts.up.weight_scale":{"dtype":"F16","shape":[2,2,1],"data_offsets":[6,14]}}
;

const core_index_prefix =
    \\{"metadata":{"packaging_mode":"complete","utq_quantized_shards_only":false},"weight_map":{
    \\ "model.embed_tokens.trellis":"emb.safetensors","model.embed_tokens.scales":"emb.safetensors",
    \\ "model.embed_tokens.signs":"emb.safetensors",
;

const index = core_index_prefix ++
    \\"proj.weight":"w.safetensors","proj.weight_scale":"s.safetensors",
    \\ "model.ple.ple_embedding.ngram_embedding.shard_0.weight":"w.safetensors",
    \\ "model.ple.ple_embedding.ngram_embedding.shard_0.weight_scale":"s.safetensors",
    \\ "mtp.experts.up":"w.safetensors","mtp.experts.up.weight_scale":"s.safetensors"}}
;

const model =
    \\{"text_config":{"ple_embedding_dtype":"nf4_gs64"},"quantization_config":{"quant_method":"utq",
    \\ "required_features":["nf4_mtp_gs64","int8_gs64","nf4_ple_gs64"]}}
;

const manifest =
    \\{"schema_version":"utq.v1","min_reader_version":1,"mul_const":"0x6B859E4D","bit_order":"lsb_ring",
    \\ "tile_shape":"32x8","hadamard_block":128,"rot_out":false,"tail_bite":true,"signs_dtype":"packed_1bit_u32",
    \\ "packaging_mode":"complete","base_revision":"test",
    \\ "base_manifest_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
    \\ "required_features":["int8_gs64","nf4_ple_gs64","nf4_mtp_gs64"],"ple_embedding_dtype":"nf4_gs64",
    \\ "int8_gs64_tensors":["proj.weight"],"nf4_mtp_gs64_tensors":["mtp.experts.up"],
    \\ "passthrough_shards":["w.safetensors","s.safetensors"],
    \\ "tensors":{"model.embed_tokens":{"kind":"embedding","shape":[64,128],"orig_shape":[50,128],
    \\ "tied_weights":true,"bpw_x2":8,"codebook_id":2,"shard":"emb.safetensors"}},
;

fn write(dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    try dir.writeFile(io, .{ .sub_path = name, .data = data });
}

fn writeShard(dir: std.Io.Dir, name: []const u8, header: []const u8, body: []const u8) ![64]u8 {
    const raw = try a.alloc(u8, 8 + header.len + body.len);
    defer a.free(raw);
    std.mem.writeInt(u64, raw[0..8], header.len, .little);
    @memcpy(raw[8..][0..header.len], header);
    @memcpy(raw[8 + header.len ..], body);
    try write(dir, name, raw);
    return utq.luts.sha256Hex(raw);
}

fn fixture(dir: std.Io.Dir) ![:0]u8 {
    const emb = try std.Io.Dir.cwd().readFileAlloc(io, "zig/tests/fixtures/utq_v1/positive/edge_embedding_tied.safetensors", a, .limited(1 << 20));
    defer a.free(emb);
    try write(dir, "emb.safetensors", emb);
    try write(dir, "config.json", model);
    try write(dir, "tokenizer.json", "{}");
    try write(dir, "LICENSE", "test");
    try write(dir, "model.safetensors.index.json", index);
    var codes: [288]u8 = @splat(0);
    codes[64] = 0x80;
    codes[128] = 0xf0;
    codes[287] = 0x7f;
    const values = try writeShard(dir, "w.safetensors", weight_header, &codes);
    const scales = try writeShard(dir, "s.safetensors", scale_header, &.{ 0, 60, 0, 56, 0, 64, 0, 60, 0, 60, 0, 60, 0, 68 });
    const cfg = try std.fmt.allocPrint(a, "{s}\"shard_sha256\":{{\"emb.safetensors\":\"{s}\",\"w.safetensors\":\"{s}\",\"s.safetensors\":\"{s}\"}}}}", .{ manifest, utq.luts.sha256Hex(emb), values, scales });
    defer a.free(cfg);
    try write(dir, "utq_config.json", cfg);
    return dir.realPathFileAlloc(io, ".", a);
}

test "auxiliary group reads survive manifest teardown and select the right plane, row, group and nibble" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    var plan = try utq.manifest.verifyDirPlan(a, io, path, .{ .verify_hashes = true });
    defer plan.deinit(a);
    const tensors = plan.auxiliary.tensors;
    try expectEqual(3, tensors.count());
    const proj = tensors.get("proj.weight").?;
    const ple = tensors.get("model.ple.ple_embedding.ngram_embedding.shard_0.weight").?;
    const mtp = tensors.get("mtp.experts.up").?;
    const w = try tmp.dir.openFile(io, proj.weight_shard, .{});
    defer w.close(io);
    const s = try tmp.dir.openFile(io, proj.scale_shard, .{});
    defer s.close(io);
    var out: [64]f32 = undefined;
    try proj.readGroup(io, w, s, 0, 0, 1, &out);
    try expectEqual(-64, out[0]);
    try ple.readGroup(io, w, s, 0, 0, 0, &out);
    try expectEqual(-2, out[0]);
    try expectEqual(2, out[1]);
    try mtp.readGroup(io, w, s, 1, 1, 0, &out);
    try expectEqual(4, out[62]);
    try expectEqual(0, out[63]);
    try expectError(error.InvalidAuxIndex, mtp.readGroup(io, w, s, 2, 0, 0, &out));
    try expectError(error.InvalidAuxIndex, mtp.readGroup(io, w, s, 0, 2, 0, &out));
    try expectError(error.InvalidAuxIndex, proj.readGroup(io, w, s, 0, 0, 2, &out));
    try expectError(error.TruncatedAuxTensor, mtp.readGroup(io, s, s, 1, 1, 0, &out));
}

test "auxiliary verifier rejects one changed payload byte with pinned hashes" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const file = try tmp.dir.readFileAlloc(io, "w.safetensors", a, .limited(4096));
    defer a.free(file);
    file[file.len - 1] ^= 1;
    try write(tmp.dir, "w.safetensors", file);
    _ = try utq.manifest.verifyDir(a, io, path, .{});
    try expectError(error.ShardHashMismatch, utq.manifest.verifyDir(a, io, path, .{ .verify_hashes = true }));
}

fn refuse(dir: std.Io.Dir, path: []const u8, name: []const u8, old: []const u8, new: []const u8, err: anyerror) !void {
    const raw = try dir.readFileAlloc(io, name, a, .limited(4096));
    defer a.free(raw);
    try std.testing.expect(std.mem.indexOf(u8, raw, old) != null);
    const changed = try std.mem.replaceOwned(u8, a, raw, old, new);
    defer a.free(changed);
    if (std.mem.endsWith(u8, name, ".safetensors")) try expectEqual(raw.len, changed.len);
    try write(dir, name, changed);
    try expectError(err, utq.manifest.verifyDir(a, io, path, .{}));
    try write(dir, name, raw);
}

test "auxiliary features require a complete package, both declarations and exact tensor lists" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const cfg = "utq_config.json";
    try refuse(tmp.dir, path, cfg, "\"proj.weight\"", "\"other.weight\"", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, cfg, "[\"mtp.experts.up\"]", "[]", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, cfg, "\"nf4_mtp_gs64\"", "\"future_feature\"", error.UnsupportedRequiredFeature);
    try refuse(tmp.dir, path, cfg, "\"int8_gs64\",", "", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, "config.json", "\"int8_gs64\",", "", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, "config.json", "nf4_gs64", "bf16", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, cfg, "nf4_gs64", "bf16", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, cfg, "complete", "overlay", error.InvalidPackagingMode);
    try refuse(tmp.dir, path, cfg, "\"proj.weight\"", "\"mtp.experts.up\"", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, "config.json", "\"utq\"", "\"other\"", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, "config.json", "\"quantization_config\"", "\"other\"", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, "config.json", "\"text_config\"", "\"ple_embedding_dtype\":\"bf16\",\"text_config\"", error.InvalidAuxManifest);
}

test "auxiliary scales require exact group size, rank and dtype" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    try refuse(tmp.dir, path, "s.safetensors", "[1,2]", "[2,1]", error.InvalidAuxScale);
    try refuse(tmp.dir, path, "s.safetensors", "F16", "U16", error.InvalidAuxScale);
    try refuse(tmp.dir, path, "s.safetensors", "[2,2,1]", "[1,4,1]", error.InvalidAuxScale);
    try refuse(tmp.dir, path, "w.safetensors", "[1,128]", "[4,32 ]", error.InvalidAuxShape);
    try refuse(tmp.dir, path, "w.safetensors", "[2,2,32]", "[4,16,2]", error.InvalidAuxShape);
}

test "auxiliary decoder checks group extent and finite scale" {
    var out: [64]f32 = undefined;
    const short: [31]u8 = @splat(0);
    try expectError(error.InvalidAuxShape, utq.auxiliary.decodeGroup(.nf4_mtp_gs64, &short, &.{ 0, 60 }, &out));
    try expectError(error.InvalidAuxScale, utq.auxiliary.decodeGroup(.nf4_ple_gs64, &@as([32]u8, @splat(0)), &.{ 0, 124 }, &out));
}

test "auxiliary verifier rejects orphan and competing scales while retaining existing FP8 companions" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const extras = [_][]const u8{
        "orphan.weight_scale",                                  "proj.weight_scale_inv", "mtp.experts.up.scale",
        "model.ple.ple_embedding.ngram_embedding.weight_scale",
    };
    for (extras) |key| {
        const hdr = try std.fmt.allocPrint(a, "{s},\"{s}\":{{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[14,16]}}}}", .{ scale_header[0 .. scale_header.len - 1], key });
        defer a.free(hdr);
        _ = try writeShard(tmp.dir, "s.safetensors", hdr, &@as([16]u8, @splat(0)));
        const idx = try std.fmt.allocPrint(a, "{s},\"{s}\":\"s.safetensors\"}}}}", .{ index[0 .. index.len - 2], key });
        defer a.free(idx);
        try write(tmp.dir, "model.safetensors.index.json", idx);
        try expectError(error.InvalidAuxScale, utq.manifest.verifyDir(a, io, path, .{}));
    }
    const fp8 = scale_header[0 .. scale_header.len - 1] ++
        \\,"mtp.fc.weight":{"dtype":"F8_E4M3","shape":[1,2],"data_offsets":[14,16]},
        \\ "mtp.fc.weight_scale_inv":{"dtype":"F32","shape":[1],"data_offsets":[16,20]}}
    ;
    const idx = index[0 .. index.len - 2] ++
        \\,"mtp.fc.weight":"s.safetensors","mtp.fc.weight_scale_inv":"s.safetensors"}}
    ;
    _ = try writeShard(tmp.dir, "s.safetensors", fp8, &@as([20]u8, @splat(0)));
    try write(tmp.dir, "model.safetensors.index.json", idx);
    _ = try utq.manifest.verifyDir(a, io, path, .{});
}

test "auxiliary reader refuses missing companions and undeclared packed weights" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const renamed = try std.mem.replaceOwned(u8, a, scale_header, "proj.weight_scale", "something.else");
    defer a.free(renamed);
    const idx = try std.mem.replaceOwned(u8, a, index, "proj.weight_scale", "something.else");
    defer a.free(idx);
    _ = try writeShard(tmp.dir, "s.safetensors", renamed, &@as([14]u8, @splat(0)));
    try write(tmp.dir, "model.safetensors.index.json", idx);
    try expectError(error.InvalidAuxScale, utq.manifest.verifyDir(a, io, path, .{}));
    const cfg = try std.mem.replaceOwned(u8, a, model, "\"int8_gs64\",", "");
    defer a.free(cfg);
    try write(tmp.dir, "config.json", cfg);
    try refuse(tmp.dir, path, "utq_config.json", "\"int8_gs64\",", "", error.InvalidAuxManifest);
}

test "both NF4 readers match every canonical FP32 code in low then high nibble order" {
    // From the UTQ 0.1.0 reference table with unit scale.
    const bits = [_]u32{
        0xbf800000, 0xbf3239b1, 0xbf066b30, 0xbeca32a0, 0xbe91a24d, 0xbe3d353f, 0xbdba7871, 0,
        0x3da2faff, 0x3e24cae3, 0x3e7c04dd, 0x3ead033a, 0x3ee1a4b8, 0x3f1007ab, 0x3f3913b3, 0x3f800000,
    };
    var packed_bytes: [32]u8 = undefined;
    for (&packed_bytes, 0..) |*b, i| b.* = @intCast(0x10 + (i % 8) * 0x22);
    for ([_]utq.auxiliary.Kind{ .nf4_ple_gs64, .nf4_mtp_gs64 }) |kind| {
        var out: [64]f32 = undefined;
        try utq.auxiliary.decodeGroup(kind, &packed_bytes, &.{ 0, 60 }, &out);
        for (out, 0..) |v, i| try expectEqual(bits[i % 16], @as(u32, @bitCast(v)));
    }
}

test "NF4 PLE split count comes from the complete checkpoint config" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    try refuse(tmp.dir, path, "config.json", "\"text_config\":{", "\"text_config\":{\"split_ngram_parts\":2,", error.InvalidAuxManifest);
}

test "an equally sized file cannot stand in for the indexed weight shard" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    var plan = try utq.manifest.verifyDirPlan(a, io, path, .{});
    defer plan.deinit(a);
    const t = plan.auxiliary.tensors.get("proj.weight").?;
    const raw = try tmp.dir.readFileAlloc(io, t.weight_shard, a, .limited(4096));
    defer a.free(raw);
    try write(tmp.dir, "other", raw);
    const w = try tmp.dir.openFile(io, "other", .{});
    defer w.close(io);
    const s = try tmp.dir.openFile(io, t.scale_shard, .{});
    defer s.close(io);
    var out: [64]f32 = undefined;
    try expectError(error.WrongAuxShard, t.readGroup(io, w, s, 0, 0, 0, &out));
}

test "accept unsharded PLE, mixed core and auxiliary ids, and top-level dtype fallback" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const cfg =
        \\{"text_config":{"ple_embedding_dtype":null},"ple_embedding_dtype":"nf4_gs64",
        \\ "quantization_config":{"quant_method":"utq","required_features":["lsb_ring","packed_1bit_u32_signs",
        \\ "nf4_mtp_gs64","int8_gs64","nf4_ple_gs64","int8_gs64"]}}
    ;
    try write(tmp.dir, "config.json", cfg);
    inline for (.{ "w.safetensors", "s.safetensors", "model.safetensors.index.json" }) |name| {
        const old = try tmp.dir.readFileAlloc(io, name, a, .limited(4096));
        defer a.free(old);
        const updated = try std.mem.replaceOwned(u8, a, old, ".shard_0", "");
        defer a.free(updated);
        if (comptime std.mem.endsWith(u8, name, ".safetensors")) {
            const n = std.mem.readInt(u64, old[0..8], .little);
            std.mem.writeInt(u64, updated[0..8], n - (old.len - updated.len), .little);
        }
        try write(tmp.dir, name, updated);
    }
    _ = try utq.manifest.verifyDir(a, io, path, .{});
}

test "non-strict mode still checks the complete model config" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    try write(tmp.dir, "config.json", "{");
    try expectError(error.InvalidManifestJson, utq.manifest.verifyDir(a, io, path, .{ .strict_utq = false }));
}

fn extraTensor(dir: std.Io.Dir, key: []const u8, dtype: []const u8, width: usize, size: usize) !void {
    const hdr = try std.fmt.allocPrint(a, "{s},\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[1,{d}],\"data_offsets\":[14,{d}]}}}}", .{ scale_header[0 .. scale_header.len - 1], key, dtype, width, 14 + size });
    defer a.free(hdr);
    const bytes: [142]u8 = @splat(0);
    _ = try writeShard(dir, "s.safetensors", hdr, bytes[0 .. 14 + size]);
    const idx = try std.fmt.allocPrint(a, "{s},\"{s}\":\"s.safetensors\"}}}}", .{ index[0 .. index.len - 2], key });
    defer a.free(idx);
    try write(dir, "model.safetensors.index.json", idx);
}

test "reject ambiguous, duplicate, missing and inconsistent NF4 PLE parts before checking individual scales" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const prefix = "model.ple.ple_embedding.ngram_embedding.";
    inline for (.{ "weight", "shard_00.weight", "shard_2.weight", "shard_x.weight", "shard_18446744073709551616.weight" }) |suffix| {
        try extraTensor(tmp.dir, prefix ++ suffix, "U8", 32, 32);
        try expectError(error.InvalidAuxManifest, utq.manifest.verifyDir(a, io, path, .{}));
    }
    const other = prefix ++ "shard_1.weight";
    try extraTensor(tmp.dir, other, "U8", 64, 64);
    try expectError(error.InvalidAuxShape, utq.manifest.verifyDir(a, io, path, .{}));
    try extraTensor(tmp.dir, other, "BF16", 32, 64);
    try expectError(error.InvalidAuxShape, utq.manifest.verifyDir(a, io, path, .{}));
    try extraTensor(tmp.dir, other, "F8_E4M3", 32, 32);
    try expectError(error.InvalidAuxShape, utq.manifest.verifyDir(a, io, path, .{}));
    try extraTensor(tmp.dir, prefix ++ "cache", "U8", 32, 32);
    _ = try utq.manifest.verifyDir(a, io, path, .{});
}

test "FP8 aliases cannot hide competing auxiliary scales or orphaned scales" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    inline for (.{ .{ "proj", "proj.weight_scale_inv" }, .{ "other.shard_x.weight", "other.weight_scale" }, .{ "other.shard_1", "other.weight_scale" } }) |pair| {
        const hdr = scale_header[0 .. scale_header.len - 1] ++ ",\"" ++ pair[0] ++ "\":{\"dtype\":\"F8_E4M3\",\"shape\":[1,2],\"data_offsets\":[14,16]},\"" ++ pair[1] ++ "\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[16,20]}}";
        const idx = index[0 .. index.len - 2] ++ ",\"" ++ pair[0] ++ "\":\"s.safetensors\",\"" ++ pair[1] ++ "\":\"s.safetensors\"}}";
        _ = try writeShard(tmp.dir, "s.safetensors", hdr, &@as([20]u8, @splat(0)));
        try write(tmp.dir, "model.safetensors.index.json", idx);
        try expectError(error.InvalidAuxScale, utq.manifest.verifyDir(a, io, path, .{}));
    }
}

test "the INT8 tensor list must be strictly sorted and unique" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const hdr = scale_header[0 .. scale_header.len - 1] ++
        \\,"z.weight":{"dtype":"I8","shape":[1,64],"data_offsets":[14,78]},
        \\ "z.weight_scale":{"dtype":"F16","shape":[1,1],"data_offsets":[78,80]}}
    ;
    const idx = index[0 .. index.len - 2] ++
        \\,"z.weight":"s.safetensors","z.weight_scale":"s.safetensors"}}
    ;
    _ = try writeShard(tmp.dir, "s.safetensors", hdr, &@as([80]u8, @splat(0)));
    try write(tmp.dir, "model.safetensors.index.json", idx);
    const old = try tmp.dir.readFileAlloc(io, "utq_config.json", a, .limited(4096));
    defer a.free(old);
    const sorted = "[\"proj.weight\",\"z.weight\"]";
    const cfg = try std.mem.replaceOwned(u8, a, old, "[\"proj.weight\"]", sorted);
    defer a.free(cfg);
    try write(tmp.dir, "utq_config.json", cfg);
    _ = try utq.manifest.verifyDir(a, io, path, .{});
    try refuse(tmp.dir, path, "utq_config.json", sorted, "[\"z.weight\",\"proj.weight\"]", error.InvalidAuxManifest);
    try refuse(tmp.dir, path, "utq_config.json", sorted, "[\"proj.weight\",\"proj.weight\"]", error.InvalidAuxManifest);
}

test "NF4 products round once to FP32 with a non-power-of-two scale" {
    // UTQ NF4_LUT_F32 multiplied by the FP16 value with bits 0x3555 in NumPy.
    const bits = [_]u32{
        0xbeaaa000, 0xbe6d9367, 0xbe332e62, 0xbe06c3fe, 0xbdc22199, 0xbd7c373a, 0xbcf8910d, 0,
        0x3cd94114, 0x3d5bab73, 0x3da7f8be, 0x3de6a08d, 0x3e166469, 0x3e3ffe39, 0x3e76b582, 0x3eaaa000,
    };
    var codes: [32]u8 = undefined;
    for (&codes, 0..) |*b, i| b.* = @intCast(0x10 + (i % 8) * 0x22);
    var out: [64]f32 = undefined;
    try utq.auxiliary.decodeGroup(.nf4_ple_gs64, &codes, &.{ 0x55, 0x35 }, &out);
    for (out, 0..) |v, i| try expectEqual(bits[i % 16], @as(u32, @bitCast(v)));
}

test "both trellis and passthrough headers accept supported auxiliary declarations" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const full = try tmp.dir.realPathFileAlloc(io, "w.safetensors", a);
    defer a.free(full);
    var pt = try utq.shard.validateFile(a, io, full, .{ .strict_utq = false });
    defer pt.deinit();
    try std.testing.expect(pt.is_passthrough);
    try expectError(error.UnsupportedRequiredFeature, utq.shard.validateFile(a, io, full, .{ .strict_utq = false, .aux_features = .empty }));
    const emb = try tmp.dir.readFileAlloc(io, "emb.safetensors", a, .limited(1 << 20));
    defer a.free(emb);
    const pos = std.mem.indexOf(u8, emb, "required_features_json").?;
    const off = pos + std.mem.indexOf(u8, emb[pos..], "tied_weights").?;
    @memcpy(emb[off..][0..12], "nf4_ple_gs64");
    try write(tmp.dir, "emb.safetensors", emb);
    _ = try utq.manifest.verifyDir(a, io, path, .{});
}

test "a two-part PLE table can read the second part and its own scale" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const cfg = try std.mem.replaceOwned(u8, a, model, "\"text_config\":{", "\"text_config\":{\"split_ngram_parts\":2,");
    defer a.free(cfg);
    try write(tmp.dir, "config.json", cfg);
    const hdr = scale_header[0 .. scale_header.len - 1] ++
        \\,"model.ple.ple_embedding.ngram_embedding.shard_1.weight":{"dtype":"U8","shape":[1,32],"data_offsets":[14,46]},
        \\ "model.ple.ple_embedding.ngram_embedding.shard_1.weight_scale":{"dtype":"F16","shape":[1,1],"data_offsets":[46,48]}}
    ;
    const idx = index[0 .. index.len - 2] ++
        \\,"model.ple.ple_embedding.ngram_embedding.shard_1.weight":"s.safetensors",
        \\ "model.ple.ple_embedding.ngram_embedding.shard_1.weight_scale":"s.safetensors"}}
    ;
    var data: [48]u8 = @splat(0);
    data[14] = 0x0f;
    data[47] = 0x42; // FP16 scale 3.
    _ = try writeShard(tmp.dir, "s.safetensors", hdr, &data);
    try write(tmp.dir, "model.safetensors.index.json", idx);
    var plan = try utq.manifest.verifyDirPlan(a, io, path, .{});
    defer plan.deinit(a);
    try expectEqual(4, plan.auxiliary.tensors.count());
    const part = plan.auxiliary.tensors.get("model.ple.ple_embedding.ngram_embedding.shard_1.weight").?;
    const file = try tmp.dir.openFile(io, "s.safetensors", .{});
    defer file.close(io);
    var out: [64]f32 = undefined;
    try part.readGroup(io, file, file, 0, 0, 0, &out);
    try expectEqual(3, out[0]);
    try expectEqual(-3, out[1]);
}

test "a shard cannot add an auxiliary requirement missing from the directory declarations" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const hdr = try std.mem.replaceOwned(u8, a, weight_header, "nf4_ple_gs64", "int8_gs64");
    defer a.free(hdr);
    _ = try writeShard(tmp.dir, "w.safetensors", hdr, &@as([288]u8, @splat(0)));
    _ = try utq.manifest.verifyDir(a, io, path, .{});
    const cfg = try std.mem.replaceOwned(u8, a, model, "\"int8_gs64\",", "");
    defer a.free(cfg);
    try write(tmp.dir, "config.json", cfg);
    try refuse(tmp.dir, path, "utq_config.json", "\"int8_gs64\",", "", error.UnsupportedRequiredFeature);
}

test "declaring auxiliary features requires config.json even in non-strict mode" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    try tmp.dir.deleteFile(io, "config.json");
    for ([_]bool{ true, false }) |strict| {
        try expectError(error.MissingConfig, utq.manifest.verifyDir(a, io, path, .{ .strict_utq = strict }));
    }
}

test "rank-three INT8 projections are rejected even with a matching rank-three scale" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const hdr = try std.mem.replaceOwned(u8, a, weight_header, "[1,128]", "[1,2,64]");
    defer a.free(hdr);
    const scales = try std.mem.replaceOwned(u8, a, scale_header, "[1,2]", "[1,2,1]");
    defer a.free(scales);
    _ = try writeShard(tmp.dir, "w.safetensors", hdr, &@as([288]u8, @splat(0)));
    _ = try writeShard(tmp.dir, "s.safetensors", scales, &@as([14]u8, @splat(0)));
    try expectError(error.InvalidAuxShape, utq.manifest.verifyDir(a, io, path, .{}));
}

test "non-finite INT8 scales fail when the affected group is read" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    _ = try writeShard(tmp.dir, "s.safetensors", scale_header, &.{ 0, 124, 0, 126, 0, 64, 0, 60, 0, 60, 0, 60, 0, 68 });
    var plan = try utq.manifest.verifyDirPlan(a, io, path, .{});
    defer plan.deinit(a);
    const proj = plan.auxiliary.tensors.get("proj.weight").?;
    const w = try tmp.dir.openFile(io, proj.weight_shard, .{});
    defer w.close(io);
    const s = try tmp.dir.openFile(io, proj.scale_shard, .{});
    defer s.close(io);
    var out: [64]f32 = undefined;
    for (0..2) |group| try expectError(error.InvalidAuxScale, proj.readGroup(io, w, s, 0, 0, group, &out));
}

test "an embedding marker without a weight suffix cannot hide an MTP tensor" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    try extraTensor(tmp.dir, "model.ple.ple_embedding.ngram_embedding.table", "U8", 32, 32);
    _ = try utq.manifest.verifyDir(a, io, path, .{});
    try extraTensor(tmp.dir, "mtp.x.ple.ple_embedding.ngram_embedding.table", "U8", 32, 32);
    try expectError(error.InvalidAuxScale, utq.manifest.verifyDir(a, io, path, .{}));
}

test "two INT8 projections cannot claim the same scale" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    try extraTensor(tmp.dir, "proj", "I8", 128, 128);
    try expectError(error.InvalidAuxScale, utq.manifest.verifyDir(a, io, path, .{}));
}

test "packed prediction weights require the NF4 declaration in both files" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const cfg = try std.mem.replaceOwned(u8, a, model, "\"nf4_mtp_gs64\",", "");
    defer a.free(cfg);
    try write(tmp.dir, "config.json", cfg);
    const raw = try tmp.dir.readFileAlloc(io, "utq_config.json", a, .limited(4096));
    defer a.free(raw);
    const no_list = try std.mem.replaceOwned(u8, a, raw, "\"nf4_mtp_gs64_tensors\":[\"mtp.experts.up\"],", "");
    defer a.free(no_list);
    try write(tmp.dir, "utq_config.json", no_list);
    try refuse(tmp.dir, path, "utq_config.json", ",\"nf4_mtp_gs64\"]", "]", error.InvalidAuxManifest);
}

fn writeNormCompanion(dir: std.Io.Dir, comptime key: []const u8) !void {
    const hdr = "{\"" ++ key ++ "\":{\"dtype\":\"F16\",\"shape\":[7],\"data_offsets\":[0,14]}}";
    _ = try writeShard(dir, "s.safetensors", hdr, &@as([14]u8, @splat(0)));
    const idx = core_index_prefix ++ "\"norm.weight\":\"w.safetensors\",\"" ++ key ++ "\":\"s.safetensors\"}}";
    try write(dir, "model.safetensors.index.json", idx);
}

test "complete checkpoints without auxiliary weights still check model config and scale ownership" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(tmp.dir);
    defer a.free(path);
    const raw = try tmp.dir.readFileAlloc(io, "utq_config.json", a, .limited(4096));
    defer a.free(raw);
    const start = std.mem.indexOf(u8, raw, "\"required_features\"").?;
    const end = std.mem.indexOf(u8, raw, "\"passthrough_shards\"").?;
    const cfg = try std.mem.concat(a, u8, &.{ raw[0..start], raw[end..] });
    defer a.free(cfg);
    try write(tmp.dir, "utq_config.json", cfg);
    try write(tmp.dir, "config.json", "{}");
    const weights =
        \\{"__metadata__":{"utq_role":"passthrough"},"norm.weight":{"dtype":"F32","shape":[1,72],"data_offsets":[0,288]}}
    ;
    _ = try writeShard(tmp.dir, "w.safetensors", weights, &@as([288]u8, @splat(0)));
    try writeNormCompanion(tmp.dir, "norm.bias");
    _ = try utq.manifest.verifyDir(a, io, path, .{});
    try write(tmp.dir, "config.json", "{");
    try expectError(error.InvalidManifestJson, utq.manifest.verifyDir(a, io, path, .{ .strict_utq = false }));

    const ple = "\"required_features\":[\"nf4_ple_gs64\"]";
    try write(tmp.dir, "config.json", "{\"quantization_config\":{\"quant_method\":\"utq\"," ++ ple ++ "},\"ple_embedding_dtype\":\"nf4_gs64\"}");
    try refuse(tmp.dir, path, "utq_config.json", "\"passthrough_shards\"", ple ++ ",\"ple_embedding_dtype\":\"nf4_gs64\",\"passthrough_shards\"", error.InvalidAuxManifest);
    try write(tmp.dir, "config.json", "{}");
    inline for (.{ "norm.weight_scale", "norm.scale" }) |key| {
        try writeNormCompanion(tmp.dir, key);
        try expectError(error.InvalidAuxScale, utq.manifest.verifyDir(a, io, path, .{}));
    }
}
