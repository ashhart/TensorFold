//! Signed BF16 bound-manifest fixture helper for MongrelKV HTTP pre-flight tests.
const std = @import("std");
const mk = @import("mongrelkv");
const testing = std.testing;

pub const Fixture = struct {
    tmp: std.testing.TmpDir,
    dir: []u8,
    bfp_path: []u8,

    pub fn deinit(self: *Fixture, a: std.mem.Allocator) void {
        _ = a;
        self.tmp.cleanup();
    }
};

pub fn setupBoundBf16(a: std.mem.Allocator, conf_dir: []const u8, sys_prompt: []const u8, hmac_key: []const u8) !Fixture {
    var tmp = testing.tmpDir(.{});
    errdefer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const len = try tmp.dir.realPath(testing.io, &buf);
    const dir = try a.dupe(u8, buf[0..len]);
    const page_path = try std.fmt.allocPrint(a, "{s}/positive/mkkv_v1_bf16.mkkv", .{conf_dir});
    const page_bytes = try std.Io.Dir.cwd().readFileAlloc(testing.io, page_path, a, .limited(1 << 20));
    const raw_bytes = "lossless-bf16-http-preflight-test";
    const bfp_src = try std.fmt.allocPrint(a, "{s}/security/mindfall_base_fingerprint.json", .{conf_dir});
    const bfp_bytes = try std.Io.Dir.cwd().readFileAlloc(testing.io, bfp_src, a, .limited(1 << 20));
    const bfp_path = try std.fmt.allocPrint(a, "{s}/mindfall_base_fingerprint.json", .{dir});
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "mindfall_base_fingerprint.json", .data = bfp_bytes });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bound_bf16.mkkv", .data = page_bytes });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bound_bf16.raw", .data = raw_bytes });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bound_bf16_off.mkkv", .data = page_bytes });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bound_bf16_off.raw", .data = raw_bytes });

    const sys_sha = mk.computeSha256Hex(sys_prompt);
    const raw_sha = mk.computeSha256Hex(raw_bytes);
    var comb_dig: [32]u8 = undefined;
    try testing.expectEqual(mk.c.MK_OK, mk.c.mk_combined_page_checksum(raw_bytes.ptr, raw_bytes.len, page_bytes.ptr, page_bytes.len, &comb_dig));
    var comb_hex: [65]u8 = @splat(0);
    mk.c.mk_hex_encode(&comb_dig, 32, &comb_hex);
    try writeSignedManifest(tmp.dir, a, "bound_bf16.manifest.json", "bound_bf16.mkkv", 0, &raw_sha, comb_hex[0..64], &sys_sha, hmac_key);
    try writeSignedManifest(tmp.dir, a, "bound_bf16_off.manifest.json", "bound_bf16_off.mkkv", 4092, &raw_sha, comb_hex[0..64], &sys_sha, hmac_key);
    return .{ .tmp = tmp, .dir = dir, .bfp_path = bfp_path };
}

fn writeSignedManifest(dir: std.Io.Dir, a: std.mem.Allocator, name: []const u8, payload: []const u8, origin: u32, r_sha: []const u8, c_hex: []const u8, s_sha: []const u8, key: []const u8) !void {
    const unsigned = try std.fmt.allocPrint(
        a,
        "{{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1]," ++
            "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000," ++
            "\"valid_to_ts\":1900000000,\"content_hash\":\"{s}\",\"source_byte_ranges\":[[0,1]]," ++
            "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]]," ++
            "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\"," ++
            "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5,11,17,23]," ++
            "\"shape\":[4,2,2],\"dtype\":\"bf16\",\"quantization\":\"bf16\"," ++
            "\"position_contract\":\"rope_delta\",\"payload_reference\":\"{s}\",\"checksum\":\"{s}\"," ++
            "\"enable_thinking\":false,\"system_prompt_sha256\":\"{s}\",\"captured_token_origin\":{d}," ++
            "\"base_fingerprint\":{{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420\",\"is_oscar_rv_folded\":true}}}}",
        .{ r_sha, payload, c_hex, s_sha, origin },
    );
    var parsed: mk.c.mk_manifest_t = .{};
    try testing.expectEqual(mk.c.MK_OK, mk.c.mk_manifest_parse(unsigned.ptr, unsigned.len, &parsed));
    defer mk.c.mk_manifest_free(&parsed);
    var canon_ptr: ?[*]u8 = null;
    var canon_len: usize = 0;
    try testing.expectEqual(mk.c.MK_OK, mk.c.mk_manifest_canonical_signing_json(&parsed, &canon_ptr, &canon_len));
    defer mk.c.mk_free(canon_ptr.?);
    var mac: [32]u8 = undefined;
    std.crypto.auth.hmac.sha2.HmacSha256.create(&mac, canon_ptr.?[0..canon_len], key);
    const signed = try std.fmt.allocPrint(a, "{s},\"manifest_hmac_hex\":\"{s}\"}}", .{ unsigned[0 .. unsigned.len - 1], std.fmt.bytesToHex(mac, .lower) });
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = signed });
}
