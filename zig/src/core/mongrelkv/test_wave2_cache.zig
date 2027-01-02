//! Wave 2 MongrelKV cache integration tests requiring the optional C codec (-Dmongrelkv=true).
const std = @import("std");
const mk = @import("mongrelkv");
const w2 = @import("test_wave2.zig");
const testing = std.testing;

fn writeTestFile(dir_path: []const u8, name: []const u8, data: []const u8) ![]u8 {
    const full = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir_path, name });
    errdefer testing.allocator.free(full);
    const f = try std.Io.Dir.cwd().createFile(testing.io, full, .{});
    defer f.close(testing.io);
    try f.writeStreamingAll(testing.io, data);
    return full;
}

test "mongrelkv: Issue 6 RuntimeCache TOCTOU digest safety and opt-in immutable cache (C codec)" {
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const gpa = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(testing.io, &root_buf);
    const root_dir = root_buf[0..root_len];

    const g6_ids = [_]u32{5};
    const g6_quants = [_]mk.c.mk_mkkv_quant_t{mk.c.MK_MKKV_QUANT_BF16};
    const raw_page = try w2.buildGenericGlobalMkkvWire(gpa, &g6_ids, &g6_quants, 2, 512, 4, true);
    defer gpa.free(raw_page);

    var sha_bin: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw_page, &sha_bin, .{});
    const page_sha_hex = std.fmt.bytesToHex(sha_bin, .lower);
    const page_crc = std.hash.Crc32.hash(raw_page);

    const bfp_hex = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const sys_prompt = "You are a strict verifier.";
    var sp_bin: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sys_prompt, &sp_bin, .{});
    const sp_hex = std.fmt.bytesToHex(sp_bin, .lower);

    const hmac_key = "wave2-startup-cached-hmac-secret-key-0123456789";
    const key_path = try writeTestFile(root_dir, "hmac.key", hmac_key);
    defer gpa.free(key_path);
    const key_path_z = try gpa.dupeSentinel(u8, key_path, 0);
    defer gpa.free(key_path_z);
    _ = std.c.chmod(key_path_z.ptr, 0o600);
    const bfp_json = try std.fmt.allocPrint(gpa, "{{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"{s}\",\"is_oscar_rv_folded\":false}}", .{bfp_hex});
    defer gpa.free(bfp_json);
    const bfp_path = try writeTestFile(root_dir, "base_fingerprint.json", bfp_json);
    defer gpa.free(bfp_path);

    const page_path = try writeTestFile(root_dir, "p1.mkkv", raw_page);
    defer gpa.free(page_path);
    const raw_sidecar_bytes = "wave2-raw-source-text";
    const raw_sidecar_path = try writeTestFile(root_dir, "p1.raw", raw_sidecar_bytes);
    defer gpa.free(raw_sidecar_path);
    const raw_sha_hex = mk.computeSha256Hex(raw_sidecar_bytes);
    var comb_dig: [32]u8 = undefined;
    try testing.expectEqual(mk.c.MK_OK, mk.c.mk_combined_page_checksum(raw_sidecar_bytes.ptr, raw_sidecar_bytes.len, raw_page.ptr, raw_page.len, &comb_dig));
    var comb_hex: [65]u8 = @splat(0);
    mk.c.mk_hex_encode(&comb_dig, 32, &comb_hex);

    const manifest_plain = try std.fmt.allocPrint(
        gpa,
        "{{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1]," ++
            "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000," ++
            "\"valid_to_ts\":1900000000,\"content_hash\":\"{s}\",\"source_byte_ranges\":[[0,1]]," ++
            "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]]," ++
            "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\"," ++
            "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5]," ++
            "\"shape\":[1,1,1],\"dtype\":\"bf16\",\"quantization\":\"bf16\"," ++
            "\"position_contract\":\"rope_delta\",\"payload_reference\":\"p1.mkkv\",\"checksum\":\"{s}\"," ++
            "\"enable_thinking\":false,\"system_prompt_sha256\":\"{s}\"," ++
            "\"base_fingerprint\":{{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"{s}\",\"is_oscar_rv_folded\":false}}}}",
        .{ raw_sha_hex, comb_hex[0..64], sp_hex, bfp_hex },
    );
    defer gpa.free(manifest_plain);
    const mf_path = try writeTestFile(root_dir, "p1.manifest.json", manifest_plain);
    defer gpa.free(mf_path);

    {
        const allowed_k = [_][]const u8{root_dir};
        var kdiag: mk.Diag = .{};
        var kcache = try mk.RuntimeCache.init(gpa, .{ .allowed_dirs = &allowed_k, .hmac_key_file = key_path }, &kdiag);
        defer kcache.deinit();
        const kcfg = kcache.applyToConfig(.{ .allowed_dirs = &allowed_k, .hmac_key_file = key_path });
        try testing.expectEqualStrings(hmac_key, kcfg.cached_hmac_key.?);
        try std.Io.Dir.cwd().deleteFile(testing.io, key_path);
        try testing.expectEqualStrings(hmac_key, kcfg.cached_hmac_key.?);
    }

    const allowed = [_][]const u8{root_dir};
    const cfg_default: mk.Config = .{
        .allowed_dirs = &allowed,
        .base_fingerprint_file = bfp_path,
        .require_base_fingerprint = true,
        .require_system_prompt_sha256 = true,
        .immutable_page_cache = false,
    };

    var diag: mk.Diag = .{};
    var rcache = try mk.RuntimeCache.init(gpa, cfg_default, &diag);
    defer rcache.deinit();
    const eff_cfg = rcache.applyToConfig(cfg_default);
    try testing.expect(eff_cfg.cached_base_fingerprint != null);
    try std.Io.Dir.cwd().deleteFile(testing.io, bfp_path);

    const spec: mk.RequestSpec = .{
        .page_path = "p1.mkkv",
        .tenant_id = "tenant-alpha",
        .effective_system_prompt = sys_prompt,
        .expected_sha256_hex = &page_sha_hex,
        .expected_crc32 = page_crc,
    };

    var s1 = try mk.loadAndStageCached(gpa, eff_cfg, &rcache, spec, &diag);
    defer s1.deinit(gpa);
    try testing.expectEqual(@as(u64, 1), rcache.digest_misses);
    try testing.expectEqual(@as(u64, 0), rcache.digest_hits);

    var s2 = try mk.loadAndStageCached(gpa, eff_cfg, &rcache, spec, &diag);
    defer s2.deinit(gpa);
    try testing.expectEqual(@as(u64, 1), rcache.digest_hits);
    try testing.expect(s2.metadata_only);
    try testing.expectEqual(raw_page.len, s2.deferred_raw.len);

    var shifted_spec = spec;
    shifted_spec.pos_offset = 4;
    try testing.expectError(error.RopeForbidden, mk.loadAndStageCached(gpa, eff_cfg, &rcache, shifted_spec, &diag));

    var m2 = (try mk.materializeStagedPage(gpa, &s2, &diag)) orelse return error.TestUnexpectedResult;
    defer m2.deinit(gpa);
    try testing.expect(!m2.metadata_only);
    try testing.expectEqual(@as(u32, 4), m2.n_tokens);

    const tampered = try gpa.dupe(u8, raw_page);
    defer gpa.free(tampered);
    tampered[tampered.len - 1] ^= 0xFF;
    const tp = try writeTestFile(root_dir, "p1.mkkv", tampered);
    gpa.free(tp);
    try testing.expectError(error.IntegrityMismatch, mk.loadAndStageCached(gpa, eff_cfg, &rcache, spec, &diag));

    const rp = try writeTestFile(root_dir, "p1.mkkv", raw_page);
    gpa.free(rp);
    const bfp_path2 = try writeTestFile(root_dir, "base_fingerprint.json", bfp_json);
    defer gpa.free(bfp_path2);
    var cfg_imm = cfg_default;
    cfg_imm.immutable_page_cache = true;
    var icache = try mk.RuntimeCache.init(gpa, cfg_imm, &diag);
    defer icache.deinit();
    const eff_imm = icache.applyToConfig(cfg_imm);

    var imm1 = try mk.loadAndStageCached(gpa, eff_imm, &icache, spec, &diag);
    defer imm1.deinit(gpa);
    try testing.expectEqual(@as(u64, 1), icache.immutable_misses);

    try std.Io.Dir.cwd().deleteFile(testing.io, page_path);
    var imm2 = try mk.loadAndStageCached(gpa, eff_imm, &icache, spec, &diag);
    defer imm2.deinit(gpa);
    try testing.expectEqual(@as(u64, 1), icache.immutable_hits);
    try testing.expect(imm2.metadata_only);

    var bad_prompt_spec = spec;
    bad_prompt_spec.effective_system_prompt = "Different prompt!";
    try testing.expectError(error.ProvenanceMismatch, mk.loadAndStageCached(gpa, eff_imm, &icache, bad_prompt_spec, &diag));
    var bad_crc_spec = spec;
    bad_crc_spec.expected_crc32 = page_crc ^ 1;
    try testing.expectError(error.IntegrityMismatch, mk.loadAndStageCached(gpa, eff_imm, &icache, bad_crc_spec, &diag));

    icache.invalidateImmutableCache();
    try testing.expectError(error.SecurityViolation, mk.loadAndStageCached(gpa, eff_imm, &icache, spec, &diag));

    const tp2 = try writeTestFile(root_dir, "p1.mkkv", tampered);
    gpa.free(tp2);
    try testing.expectError(error.IntegrityMismatch, mk.materializeStagedPage(gpa, &imm2, &diag));
}

test "mongrelkv: Issue 6 zero-dequant MHSP/CHSP metadata refuses non-BF16 KV (C codec)" {
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const gpa = testing.allocator;
    const conf = @import("test_conformance.zig");
    const conf_dir = (try conf.resolveConformanceDir(gpa)) orelse return error.SkipZigTest;
    defer gpa.free(conf_dir);

    const mhsp_path = try std.fmt.allocPrint(gpa, "{s}/positive/mhsp_v2_int8_g32.mhsp", .{conf_dir});
    defer gpa.free(mhsp_path);
    const mhsp_raw = try conf.readFileAlloc(gpa, mhsp_path);
    defer gpa.free(mhsp_raw);

    var diag: mk.Diag = .{};
    try testing.expectError(error.UnsupportedQuantization, mk.parsePageMetadata(gpa, mhsp_raw, &diag));
    try testing.expectError(error.WireInvalid, mk.parsePageMetadata(gpa, mhsp_raw[0 .. mhsp_raw.len - 4], &diag));

    var env: mk.c.mk_hybrid_envelope_t = .{};
    var mhdr: mk.c.mk_mhsp_header_t = .{};
    var n_rows: usize = 0;
    var tok_off: usize = 0;
    var tok_len: usize = 0;
    try testing.expectEqual(mk.c.MK_OK, mk.c.mk_tf_mhsp_decode_metadata(mhsp_raw.ptr, mhsp_raw.len, &env, &mhdr, &n_rows, &tok_off, &tok_len));
    try testing.expect(env.n_pos > 0);
    try testing.expectEqual(@as(usize, env.n_pos) * 4, tok_len);

    const chsp_path = try std.fmt.allocPrint(gpa, "{s}/positive/chsp_v2_int8_g32.chsp", .{conf_dir});
    defer gpa.free(chsp_path);
    const chsp_raw = try conf.readFileAlloc(gpa, chsp_path);
    defer gpa.free(chsp_raw);

    try testing.expectError(error.UnsupportedQuantization, mk.parsePageMetadata(gpa, chsp_raw, &diag));
    try testing.expectError(error.WireInvalid, mk.parsePageMetadata(gpa, chsp_raw[0 .. chsp_raw.len - 4], &diag));

    var chdr: mk.c.mk_chsp_header_t = .{};
    try testing.expectEqual(mk.c.MK_OK, mk.c.mk_tf_chsp_decode_metadata(chsp_raw.ptr, chsp_raw.len, &env, &chdr));
    try testing.expect(env.n_pos > 0);

    const allowed = [_][]const u8{conf_dir};
    const cfg: mk.Config = .{ .allowed_dirs = &allowed };
    var rcache = try mk.RuntimeCache.init(gpa, cfg, &diag);
    defer rcache.deinit();
    try testing.expectError(error.UnsupportedQuantization, mk.loadAndStageCached(gpa, cfg, &rcache, .{ .page_path = "positive/mhsp_v2_int8_g32.mhsp" }, &diag));
    try testing.expectError(error.UnsupportedQuantization, mk.loadAndStageCached(gpa, cfg, &rcache, .{ .page_path = "positive/chsp_v2_int8_g32.chsp" }, &diag));
}
