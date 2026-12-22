//! Validate actual payload hashes independently of header and manifest checks.
const std = @import("std");
const utq = @import("utq_format");

test "complete checkpoint detects one changed payload byte with the original digest" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(path);
    const emb = try std.Io.Dir.cwd().readFileAlloc(io, "zig/tests/fixtures/utq_v1/positive/edge_embedding_tied.safetensors", a, .limited(1 << 20));
    defer a.free(emb);
    const header =
        \\{"norm.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}
    ;
    var pt: [8 + header.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, pt[0..8], header.len, .little);
    @memcpy(pt[8..][0..header.len], header);
    const index =
        \\{"metadata":{"packaging_mode":"complete","utq_quantized_shards_only":false},"weight_map":{
        \\ "model.embed_tokens.trellis":"emb.safetensors","model.embed_tokens.scales":"emb.safetensors",
        \\ "model.embed_tokens.signs":"emb.safetensors","norm.weight":"pt.safetensors"}}
    ;
    const manifest =
        \\{"schema_version":"utq.v1","format":"utq.v1","format_version":1,"min_reader_version":1,
        \\ "mul_const":"0x6B859E4D","bit_order":"lsb_ring","tile_shape":"32x8","hadamard_block":128,
        \\ "rot_out":false,"tail_bite":true,"signs_dtype":"packed_1bit_u32","packaging_mode":"complete",
        \\ "base_revision":"test","base_manifest_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\ "passthrough_shards":["pt.safetensors"],
        \\ "tensors":{"model.embed_tokens":{"kind":"embedding","shape":[64,128],"orig_shape":[50,128],
        \\ "tied_weights":true,"bpw_x2":8,"codebook_id":2,"shard":"emb.safetensors"}},
    ;
    const cfg = try std.fmt.allocPrint(a, "{s}\"shard_sha256\":{{\"emb.safetensors\":\"{s}\",\"pt.safetensors\":\"{s}\"}}}}", .{ manifest, utq.luts.sha256Hex(emb), utq.luts.sha256Hex(&pt) });
    defer a.free(cfg);
    try tmp.dir.writeFile(io, .{ .sub_path = "emb.safetensors", .data = emb });
    try tmp.dir.writeFile(io, .{ .sub_path = "pt.safetensors", .data = &pt });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "test" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg });
    const opts = utq.manifest.DirOptions{ .verify_hashes = true };
    _ = try utq.manifest.verifyDir(a, io, path, opts);
    emb[emb.len - 1] ^= 1;
    try tmp.dir.writeFile(io, .{ .sub_path = "emb.safetensors", .data = emb });
    _ = try utq.manifest.verifyDir(a, io, path, .{});
    try std.testing.expectError(error.ShardHashMismatch, utq.manifest.verifyDir(a, io, path, opts));
}
