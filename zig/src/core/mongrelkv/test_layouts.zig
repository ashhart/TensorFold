//! Adversarial manifest, 5 MiB .raw ceiling, Gemma 4 / non-Bolt / fa_plus_22 hydration, encode, and startup tests.
const std = @import("std");
const mk = @import("mongrelkv");
const conf = @import("test_conformance.zig");
const testing = std.testing;

fn writeFileBytes(gpa: std.mem.Allocator, path: []const u8, bytes: []const u8) !void {
    const path_z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(path_z);
    const f = std.c.fopen(path_z.ptr, "wb") orelse return error.OpenFailed;
    defer _ = std.c.fclose(f);
    if (bytes.len > 0) {
        const n = std.c.fwrite(bytes.ptr, 1, bytes.len, f);
        if (n != bytes.len) return error.WriteFailed;
    }
}

fn makeCanonicalManifest(gpa: std.mem.Allocator, extra: []const u8, chash: []const u8, csum: []const u8) ![]u8 {
    const prefix =
        "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1]," ++
        "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000," ++
        "\"valid_to_ts\":1900000000,\"content_hash\":\"";
    const mid1 =
        "\",\"source_byte_ranges\":[[0,1]],\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1]," ++
        "\"byte_token_map\":[[0,0]],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\"," ++
        "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5]," ++
        "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\"," ++
        "\"position_contract\":\"rope_delta\",\"payload_reference\":\"bigraw.mkkv\",\"checksum\":\"";
    if (extra.len > 0) {
        return std.fmt.allocPrint(gpa, "{s}{s}{s}{s}\",{s}}}", .{ prefix, chash, mid1, csum, extra });
    }
    return std.fmt.allocPrint(gpa, "{s}{s}{s}{s}\"}}", .{ prefix, chash, mid1, csum });
}

fn encodeBase64Alloc(gpa: std.mem.Allocator, data: []const u8) ![]u8 {
    const out = try gpa.alloc(u8, std.base64.standard.Encoder.calcSize(data.len));
    _ = std.base64.standard.Encoder.encode(out, data);
    return out;
}

fn isGemma4Global(layer_id: u32) bool {
    return (layer_id % 6) == 5;
}

test "mongrelkv: adversarial manifest schema, 5 MiB .raw ceiling, salt escaping, Gemma 4 hydration, and encode" {
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const gpa = testing.allocator;
    var diag: mk.Diag = .{};

    // Closed-schema strict JSON parsing (duplicate keys, unknown keys, unsigned top-level aliases, non-bools).
    const m_dup = try makeCanonicalManifest(gpa, "\"enable_thinking\":false,\"enable_thinking\":true", "", "");
    defer gpa.free(m_dup);
    try testing.expectError(error.ManifestInvalid, mk.parseManifestJson(m_dup, &diag));

    const hex64_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const hex64_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const m_alias = try makeCanonicalManifest(gpa, "\"vo_basis_sha256\":\"" ++ hex64_a ++ "\"", "", "");
    defer gpa.free(m_alias);
    try testing.expectError(error.ManifestInvalid, mk.parseManifestJson(m_alias, &diag));

    const m_think = try makeCanonicalManifest(gpa, "\"enable_thinking\":true", "", "");
    defer gpa.free(m_think);
    try testing.expectError(error.SecurityViolation, mk.parseManifestJson(m_think, &diag));

    const m_ok = try makeCanonicalManifest(gpa, "\"enable_thinking\":false", "", "");
    defer gpa.free(m_ok);
    _ = try mk.parseManifestJson(m_ok, &diag);

    try testing.expectError(error.ManifestInvalid, mk.parseBaseFingerprintJson(
        "{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" ++ hex64_b ++ "\",\"is_oscar_rv_folded\":\"false\"}",
        &diag,
    ));

    // Standard salt escaping (spec/SECURITY.md §5).
    const plain = try mk.escapeStandardCacheSalt(gpa, "tenant-a");
    defer gpa.free(plain);
    try testing.expectEqualStrings("tenant-a", plain);
    const escaped = try mk.escapeStandardCacheSalt(gpa, "mongrelkv:deadbeef");
    defer gpa.free(escaped);
    try testing.expectEqualStrings("standard:mongrelkv:deadbeef", escaped);

    const conf_dir = (try conf.resolveConformanceDir(gpa)) orelse return error.ConformanceDirMissing;
    {
        defer gpa.free(conf_dir);
        const page_src = try std.fmt.allocPrint(gpa, "{s}/positive/mkkv_v1_bf16.mkkv", .{conf_dir});
        defer gpa.free(page_src);
        const valid_mkkv = try conf.readFileAlloc(gpa, page_src);
        defer gpa.free(valid_mkkv);

        var tmp_buf: [128]u8 = undefined;
        const tmp_root = try std.fmt.bufPrint(&tmp_buf, "/tmp/tf_mk_test_{d}", .{std.c.getpid()});
        const tmp_root_z = try gpa.dupeSentinel(u8, tmp_root, 0);
        defer gpa.free(tmp_root_z);
        _ = std.c.mkdir(tmp_root_z.ptr, 0o700);
        defer std.Io.Dir.cwd().deleteTree(testing.io, tmp_root) catch {};

        const p_page = try std.fmt.allocPrint(gpa, "{s}/bigraw.mkkv", .{tmp_root});
        defer gpa.free(p_page);
        const p_raw = try std.fmt.allocPrint(gpa, "{s}/bigraw.raw", .{tmp_root});
        defer gpa.free(p_raw);
        const p_mf = try std.fmt.allocPrint(gpa, "{s}/bigraw.manifest.json", .{tmp_root});
        defer gpa.free(p_mf);
        try writeFileBytes(gpa, p_page, valid_mkkv);
        const raw5m = try gpa.alloc(u8, 5 * 1024 * 1024);
        defer gpa.free(raw5m);
        @memset(raw5m, 0x5A);
        try writeFileBytes(gpa, p_raw, raw5m);

        const raw_sha = mk.computeSha256Hex(raw5m);
        var comb_dig: [32]u8 = undefined;
        try testing.expectEqual(mk.c.MK_OK, mk.c.mk_combined_page_checksum(raw5m.ptr, raw5m.len, valid_mkkv.ptr, valid_mkkv.len, &comb_dig));
        var comb_hex: [65]u8 = @splat(0);
        mk.c.mk_hex_encode(&comb_dig, 32, &comb_hex);
        const mf_json = try makeCanonicalManifest(gpa, "\"enable_thinking\":false", &raw_sha, comb_hex[0..64]);
        defer gpa.free(mf_json);
        try writeFileBytes(gpa, p_mf, mf_json);

        var dirs = [_][]const u8{tmp_root};
        const cfg: mk.Config = .{ .allowed_dirs = &dirs };
        var staged = try mk.loadAndStage(gpa, cfg, .{
            .page_path = "bigraw.mkkv",
            .manifest_path = "bigraw.manifest.json",
            .pos_offset = 0,
        }, &diag);
        defer staged.deinit(gpa);
        try testing.expect(staged.is_sparse_global_only);

        try testing.expectError(error.SecurityViolation, mk.loadAndStage(gpa, cfg, .{ .page_path = "../etc/passwd" }, &diag));

        // Global-only mkkv_v1_bf16.mkkv (layers 5,11,17,23) omits 20 SWA layers -> fails closed on 24L Gemma 4.
        const hd = staged.payload.mkkv.layers[0].head_dim;
        try testing.expectError(error.GeometryMismatch, mk.stageGemma4Mkkv(gpa, &staged, .{
            .n_layers = 24,
            .global_kv_heads = staged.payload.mkkv.n_kv_heads,
            .global_head_dim = hd,
            .global_rope_dim = hd / 4,
            .context = 4096,
            .is_global_fn = isGemma4Global,
        }, &diag));

        try testing.expectError(error.GeometryMismatch, mk.stageGemma4Mkkv(gpa, &staged, .{
            .n_layers = 30,
            .global_kv_heads = staged.payload.mkkv.n_kv_heads,
            .global_head_dim = hd,
            .global_rope_dim = hd / 4,
            .context = 4096,
            .is_global_fn = isGemma4Global,
        }, &diag));
        try testing.expectError(error.UnsupportedArchitecture, mk.stageGemma4Mkkv(gpa, &staged, .{
            .n_layers = 24,
            .global_kv_heads = staged.payload.mkkv.n_kv_heads,
            .global_head_dim = hd,
            .global_rope_dim = hd / 4,
            .context = 4096,
            .v_only = true,
            .is_global_fn = isGemma4Global,
        }, &diag));

        const re_mkkv = try mk.encodeMkkv(gpa, &staged.payload.mkkv, false, &diag);
        defer gpa.free(re_mkkv);
        const re_mkkv_b64 = try encodeBase64Alloc(gpa, re_mkkv);
        defer gpa.free(re_mkkv_b64);
        var re_parsed = try mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = re_mkkv_b64 }, &diag);
        defer re_parsed.deinit(gpa);
        try testing.expectEqual(staged.payload.mkkv.n_tokens, re_parsed.payload.mkkv.n_tokens);
        try testing.expectEqual(staged.payload.mkkv.layers.len, re_parsed.payload.mkkv.layers.len);

        // Full 24-layer BF16 page (all 20 SWA + 4 global, uncovered_swa == 0, delta_pos == 0) hydrates verbatim.
        {
            const n_tok: u32 = 2;
            const n_kvh: u16 = 2;
            const g_hd: u16 = 64;
            const s_hd: u16 = 32;
            const g_elems = @as(usize, n_tok) * n_kvh * g_hd;
            const s_elems = @as(usize, n_tok) * n_kvh * s_hd;
            var gk_vals = try gpa.alloc(f32, g_elems);
            defer gpa.free(gk_vals);
            var gv_vals = try gpa.alloc(f32, g_elems);
            defer gpa.free(gv_vals);
            var sk_vals = try gpa.alloc(f32, s_elems);
            defer gpa.free(sk_vals);
            var sv_vals = try gpa.alloc(f32, s_elems);
            defer gpa.free(sv_vals);
            for (0..g_elems) |idx| {
                gk_vals[idx] = 0.05 * @as(f32, @floatFromInt(@as(i32, @intCast(idx % 17)) - 8));
                gv_vals[idx] = -0.04 * @as(f32, @floatFromInt(@as(i32, @intCast(idx % 13)) - 6));
            }
            for (0..s_elems) |idx| {
                sk_vals[idx] = 0.03 * @as(f32, @floatFromInt(@as(i32, @intCast(idx % 11)) - 5));
                sv_vals[idx] = -0.02 * @as(f32, @floatFromInt(@as(i32, @intCast(idx % 9)) - 4));
            }
            var raw_layers: [24]mk.MkkvLayer = undefined;
            for (0..24) |lid| {
                const is_g = mk.c.mk_mkkv_is_global_layer(@intCast(lid)) != 0;
                raw_layers[lid] = .{
                    .layer_id = @intCast(lid),
                    .head_dim = if (is_g) g_hd else s_hd,
                    .is_global = is_g,
                    .quant = mk.c.MK_MKKV_QUANT_BF16,
                    .k_f32 = if (is_g) gk_vals else sk_vals,
                    .v_f32 = if (is_g) gv_vals else sv_vals,
                };
            }
            const syn_page: mk.MkkvPage = .{
                .version = mk.c.MK_MKKV_VERSION_V2,
                .scope = mk.c.MK_SCOPE_FULL_0_23,
                .n_tokens = n_tok,
                .n_kv_heads = n_kvh,
                .layers = &raw_layers,
                .is_sparse_global_only = false,
                .has_local_swa_layers = true,
                .captured_token_origin = 0,
            };
            const syn_bytes = try mk.encodeMkkv(gpa, &syn_page, false, &diag);
            defer gpa.free(syn_bytes);
            const syn_b64 = try encodeBase64Alloc(gpa, syn_bytes);
            defer gpa.free(syn_b64);
            var syn_staged = try mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = syn_b64, .pos_offset = 0 }, &diag);
            defer syn_staged.deinit(gpa);
            var g4_full_hyd = try mk.stageGemma4Mkkv(gpa, &syn_staged, .{
                .n_layers = 24,
                .global_kv_heads = n_kvh,
                .sliding_kv_heads = n_kvh,
                .global_head_dim = g_hd,
                .sliding_head_dim = s_hd,
                .global_rope_dim = 32,
                .context = 4096,
                .is_global_fn = isGemma4Global,
            }, &diag);
            defer g4_full_hyd.deinit(gpa);
            try testing.expectEqual(@as(usize, 24), g4_full_hyd.layers.len);
            for (g4_full_hyd.layers, 0..) |hl, li| {
                const is_g = isGemma4Global(@intCast(li));
                const exp_k = if (is_g) gk_vals else sk_vals;
                const exp_v = if (is_g) gv_vals else sv_vals;
                for (exp_k, 0..) |x, ei| try testing.expectEqual(try mk.f32ToBf16Finite(x), hl.k_bf16[ei]);
                for (exp_v, 0..) |x, ei| try testing.expectEqual(try mk.f32ToBf16Finite(x), hl.v_bf16[ei]);
            }
            syn_staged.pos_offset = 4;
            try testing.expectError(error.RopeForbidden, mk.stageGemma4Mkkv(gpa, &syn_staged, .{
                .n_layers = 24,
                .global_kv_heads = n_kvh,
                .sliding_kv_heads = n_kvh,
                .global_head_dim = g_hd,
                .sliding_head_dim = s_hd,
                .global_rope_dim = 32,
                .context = 4096,
                .is_global_fn = isGemma4Global,
            }, &diag));
            // Quantized MKKV encoding refuses INT8_G32 and INT4_G32 with UnsupportedQuantization.
            raw_layers[0].quant = mk.c.MK_MKKV_QUANT_INT8_G32;
            try testing.expectError(error.UnsupportedQuantization, mk.encodeMkkv(gpa, &syn_page, false, &diag));
            raw_layers[0].quant = mk.c.MK_MKKV_QUANT_INT4_G32;
            try testing.expectError(error.UnsupportedQuantization, mk.encodeMkkv(gpa, &syn_page, false, &diag));
        }

        // Bolt fa_plus_22 partial-SWA (19 uncovered SWA layers) fails closed on staging and pos_offset > 0.
        {
            const n_tok: u32 = 2;
            const n_kvh: u16 = 2;
            const g_hd: u16 = 64;
            const s_hd: u16 = 32;
            const gk = try gpa.alloc(f32, @as(usize, n_tok) * n_kvh * g_hd);
            defer gpa.free(gk);
            const gv = try gpa.alloc(f32, @as(usize, n_tok) * n_kvh * g_hd);
            defer gpa.free(gv);
            const sk = try gpa.alloc(f32, @as(usize, n_tok) * n_kvh * s_hd);
            defer gpa.free(sk);
            const sv = try gpa.alloc(f32, @as(usize, n_tok) * n_kvh * s_hd);
            defer gpa.free(sv);
            @memset(gk, 0.125);
            @memset(gv, -0.125);
            @memset(sk, 0.25);
            @memset(sv, -0.25);
            const lids = [_]u16{ 5, 11, 17, 22, 23 };
            var fa22_layers: [5]mk.MkkvLayer = undefined;
            for (lids, 0..) |lid, i| {
                const is_g = lid != 22;
                fa22_layers[i] = .{
                    .layer_id = lid,
                    .head_dim = if (is_g) g_hd else s_hd,
                    .is_global = is_g,
                    .quant = mk.c.MK_MKKV_QUANT_BF16,
                    .k_f32 = if (is_g) gk else sk,
                    .v_f32 = if (is_g) gv else sv,
                };
            }
            const fa22_page: mk.MkkvPage = .{
                .version = mk.c.MK_MKKV_VERSION_V2,
                .scope = mk.c.MK_SCOPE_FA_PLUS_22,
                .n_tokens = n_tok,
                .n_kv_heads = n_kvh,
                .layers = &fa22_layers,
                .is_sparse_global_only = false,
                .has_local_swa_layers = true,
                .captured_token_origin = 0,
            };
            const fa22_bytes = try mk.encodeMkkv(gpa, &fa22_page, false, &diag);
            defer gpa.free(fa22_bytes);
            const fa22_b64 = try encodeBase64Alloc(gpa, fa22_bytes);
            defer gpa.free(fa22_b64);
            var fa22_staged = try mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = fa22_b64, .pos_offset = 0 }, &diag);
            defer fa22_staged.deinit(gpa);
            try testing.expectError(error.GeometryMismatch, mk.stageGemma4Mkkv(gpa, &fa22_staged, .{
                .n_layers = 24,
                .global_kv_heads = n_kvh,
                .global_head_dim = g_hd,
                .sliding_head_dim = s_hd,
                .global_rope_dim = 32,
                .context = 4096,
                .is_global_fn = isGemma4Global,
            }, &diag));
            try testing.expectError(error.RopeForbidden, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = fa22_b64, .pos_offset = 5 }, &diag));
        }

        // Lossless admission refuses F16/Q8_0 MHSP/CHSP fixtures while C codec still decodes them.
        var cdirs = [_][]const u8{conf_dir};
        try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, .{ .allowed_dirs = &cdirs }, .{ .page_path = "positive/mhsp_v2_int8_g32.mhsp" }, &diag));
        try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, .{ .allowed_dirs = &cdirs }, .{ .page_path = "positive/chsp_v2_int8_g32.chsp" }, &diag));
        const mhsp_path = try std.fmt.allocPrint(gpa, "{s}/positive/mhsp_v2_int8_g32.mhsp", .{conf_dir});
        defer gpa.free(mhsp_path);
        const mhsp_raw = try conf.readFileAlloc(gpa, mhsp_path);
        defer gpa.free(mhsp_raw);
        var c_mhsp: mk.c.mk_mhsp_page_t = .{};
        try testing.expectEqual(mk.c.MK_OK, mk.c.mk_mhsp_decode(mhsp_raw.ptr, mhsp_raw.len, &c_mhsp));
        defer mk.c.mk_mhsp_page_free(&c_mhsp);
        var m_enc_ptr: ?[*]u8 = null;
        var m_enc_len: usize = 0;
        for ([_]mk.c.mk_hybrid_recurrent_quant_t{ mk.c.MK_RECURRENT_FP32, mk.c.MK_RECURRENT_INT8_G32, mk.c.MK_RECURRENT_BF16 }) |rq| {
            try testing.expectEqual(mk.c.MK_OK, mk.c.mk_mhsp_encode(&c_mhsp, rq, &m_enc_ptr, &m_enc_len));
            defer mk.c.mk_free(m_enc_ptr.?);
            var m_dec: mk.c.mk_mhsp_page_t = .{};
            try testing.expectEqual(mk.c.MK_OK, mk.c.mk_mhsp_decode(m_enc_ptr.?, m_enc_len, &m_dec));
            defer mk.c.mk_mhsp_page_free(&m_dec);
            try testing.expectEqual(c_mhsp.envelope.n_pos, m_dec.envelope.n_pos);
            try testing.expectEqual(c_mhsp.n_layer_rows, m_dec.n_layer_rows);
        }

        const chsp_path = try std.fmt.allocPrint(gpa, "{s}/positive/chsp_v2_int8_g32.chsp", .{conf_dir});
        defer gpa.free(chsp_path);
        const chsp_raw = try conf.readFileAlloc(gpa, chsp_path);
        defer gpa.free(chsp_raw);
        var c_chsp: mk.c.mk_chsp_page_t = .{};
        try testing.expectEqual(mk.c.MK_OK, mk.c.mk_chsp_decode(chsp_raw.ptr, chsp_raw.len, &c_chsp));
        defer mk.c.mk_chsp_page_free(&c_chsp);
        var c_enc_ptr: ?[*]u8 = null;
        var c_enc_len: usize = 0;
        for ([_]mk.c.mk_hybrid_recurrent_quant_t{ mk.c.MK_RECURRENT_FP32, mk.c.MK_RECURRENT_INT8_G32, mk.c.MK_RECURRENT_BF16 }) |rq| {
            try testing.expectEqual(mk.c.MK_OK, mk.c.mk_chsp_encode(&c_chsp, rq, &c_enc_ptr, &c_enc_len));
            defer mk.c.mk_free(c_enc_ptr.?);
            var c_dec: mk.c.mk_chsp_page_t = .{};
            try testing.expectEqual(mk.c.MK_OK, mk.c.mk_chsp_decode(c_enc_ptr.?, c_enc_len, &c_dec));
            defer mk.c.mk_chsp_page_free(&c_dec);
            try testing.expectEqual(c_chsp.envelope.n_pos, c_dec.envelope.n_pos);
            try testing.expectEqual(c_chsp.n_mamba_layers, c_dec.n_mamba_layers);
            try testing.expectEqual(c_chsp.n_attn_layers, c_dec.n_attn_layers);
        }
    }
}

test "mongrelkv: startup policy validation enforces 0600 HMAC key perms and rejects orphan flags" {
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const gpa = testing.allocator;
    const tmp_dir = "/tmp/tf-mk-startup-test";
    std.Io.Dir.cwd().deleteTree(testing.io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(testing.io, tmp_dir);
    defer std.Io.Dir.cwd().deleteTree(testing.io, tmp_dir) catch {};

    var diag: mk.Diag = .{};
    try testing.expectError(error.InvalidRequest, mk.validateStartupConfig(gpa, .{ .hmac_key_file = "/tmp/does-not-matter" }, &diag));
    try testing.expectError(error.InvalidRequest, mk.validateStartupConfig(gpa, .{ .require_base_fingerprint = true }, &diag));

    const bad_key = tmp_dir ++ "/bad.key";
    const good_key = tmp_dir ++ "/good.key";
    {
        const f = try std.Io.Dir.cwd().createFile(testing.io, bad_key, .{});
        defer f.close(testing.io);
        try f.writeStreamingAll(testing.io, "secret-key\n");
    }
    {
        const f = try std.Io.Dir.cwd().createFile(testing.io, good_key, .{});
        defer f.close(testing.io);
        try f.writeStreamingAll(testing.io, "secret-key\n");
    }
    const bad_z = try gpa.dupeSentinel(u8, bad_key, 0);
    defer gpa.free(bad_z);
    const good_z = try gpa.dupeSentinel(u8, good_key, 0);
    defer gpa.free(good_z);
    _ = std.c.chmod(bad_z.ptr, 0o644);
    _ = std.c.chmod(good_z.ptr, 0o600);

    var dirs = [_][]const u8{tmp_dir};
    try testing.expectError(error.SecurityViolation, mk.validateStartupConfig(gpa, .{ .allowed_dirs = &dirs, .hmac_key_file = bad_key }, &diag));
    try mk.validateStartupConfig(gpa, .{ .allowed_dirs = &dirs, .hmac_key_file = good_key }, &diag);

    try testing.expect((try mk.autoDiscoverBaseFingerprint(gpa, tmp_dir)) == null);
    const bfp_file = tmp_dir ++ "/mindfall_base_fingerprint.json";
    {
        const f = try std.Io.Dir.cwd().createFile(testing.io, bfp_file, .{});
        defer f.close(testing.io);
        try f.writeStreamingAll(testing.io,
            \\{"schema":"mindfall.base_vo_fingerprint.v2","vo_basis_sha256":"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420","is_oscar_rv_folded":true}
        );
    }
    const disc = (try mk.autoDiscoverBaseFingerprint(gpa, tmp_dir)).?;
    defer gpa.free(disc);
    try testing.expectEqualStrings(bfp_file, disc);
}

test "mongrelkv: encodeChsp/encodeMhsp refuse F16/Q8_0 and encodeMkkv rejects undersized FP32 slices" {
    const gpa = testing.allocator;
    var diag: mk.Diag = .{};
    const bad_chsp: mk.ChspPage = .{ .header = .{ .kv_type = 0 } };
    try testing.expectError(error.UnsupportedQuantization, mk.encodeChsp(gpa, &bad_chsp, mk.c.MK_RECURRENT_FP32, &diag));
    const bad_mhsp: mk.MhspPage = .{ .header = .{ .kv_type = 1 } };
    try testing.expectError(error.UnsupportedQuantization, mk.encodeMhsp(gpa, &bad_mhsp, mk.c.MK_RECURRENT_FP32, &diag));

    if (comptime !mk.build_enabled) return error.SkipZigTest;
    var short_f32 = [_]f32{ 1.0, 2.0 };
    var bad_layers = [_]mk.MkkvLayer{.{
        .layer_id = 0,
        .head_dim = 64,
        .is_global = true,
        .quant = mk.c.MK_MKKV_QUANT_BF16,
        .k_f32 = &short_f32,
        .v_f32 = &short_f32,
    }};
    const bad_mkkv: mk.MkkvPage = .{
        .version = mk.c.MK_MKKV_VERSION_V1,
        .scope = mk.c.MK_SCOPE_GENERIC_GLOBAL,
        .n_kv_heads = 2,
        .n_tokens = 2,
        .layers = &bad_layers,
    };
    try testing.expectError(error.GeometryMismatch, mk.encodeMkkv(gpa, &bad_mkkv, false, &diag));
}
