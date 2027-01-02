//! Official MongrelKV positive, negative, RoPE, HMAC, cache_salt golden, bound_bundle, and FIFO conformance tests.
const std = @import("std");
const mk = @import("mongrelkv");
const testing = std.testing;

pub fn getEnvOwned(gpa: std.mem.Allocator, name: [:0]const u8) !?[]u8 {
    const raw = std.c.getenv(name) orelse return null;
    return try gpa.dupe(u8, std.mem.span(raw));
}

pub fn readFileAlloc(gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    const path_z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(path_z);
    const f = std.c.fopen(path_z.ptr, "rb") orelse return error.FileNotFound;
    defer _ = std.c.fclose(f);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var chunk: [65536]u8 = undefined;
    while (true) {
        const n = std.c.fread(&chunk, 1, chunk.len, f);
        if (n > 0) try out.appendSlice(gpa, chunk[0..n]);
        if (n < chunk.len) break;
    }
    return try out.toOwnedSlice(gpa);
}

pub fn resolveConformanceDir(gpa: std.mem.Allocator) !?[]u8 {
    if (try getEnvOwned(gpa, "MONGRELKV_CONFORMANCE_DIR")) |dir| return dir;
    const rel = "../mongrelkv/conformance";
    const probe = try std.fmt.allocPrint(gpa, "{s}/vectors.json", .{rel});
    defer gpa.free(probe);
    if (readFileAlloc(gpa, probe)) |b| {
        gpa.free(b);
        return try gpa.dupe(u8, rel);
    } else |_| return null;
}

test "mongrelkv: official conformance positive, negative, RoPE, security, and FIFO suite" {
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const gpa = testing.allocator;
    const conf_dir = (try resolveConformanceDir(gpa)) orelse return error.ConformanceDirMissing;
    defer gpa.free(conf_dir);

    const vec_path = try std.fmt.allocPrint(gpa, "{s}/vectors.json", .{conf_dir});
    defer gpa.free(vec_path);
    const vec_bytes = try readFileAlloc(gpa, vec_path);
    defer gpa.free(vec_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, vec_bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    // 1. Positive fixtures (all MKKV, MHSP, CHSP + exact dequant FP32 SHA-256 digests).
    const positives = root.get("positive").?.array.items;
    try testing.expect(positives.len >= 11);
    var saw_mkkv: usize = 0;
    var saw_mhsp: usize = 0;
    var saw_chsp: usize = 0;
    for (positives) |item| {
        const obj = item.object;
        const rel = obj.get("path").?.string;
        const fmt = obj.get("format").?.string;
        const exp_sha = obj.get("sha256").?.string;
        const exp_crc = obj.get("crc32_hex").?.string;
        const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ conf_dir, rel });
        defer gpa.free(full_path);
        const wire_bytes = try readFileAlloc(gpa, full_path);
        defer gpa.free(wire_bytes);

        var dirs = [_][]const u8{conf_dir};
        const cfg: mk.Config = .{ .allowed_dirs = &dirs };
        var diag: mk.Diag = .{};
        const req: mk.RequestSpec = .{
            .page_path = rel,
            .expected_sha256_hex = exp_sha,
            .expected_crc32 = try std.fmt.parseInt(u32, exp_crc, 16),
        };

        if (std.mem.eql(u8, fmt, "MKKV")) {
            saw_mkkv += 1;
            const quant_s = obj.get("quant").?.string;
            if (std.mem.eql(u8, quant_s, "bf16")) {
                var staged = try mk.loadAndStage(gpa, cfg, req, &diag);
                defer staged.deinit(gpa);
                try testing.expectEqual(mk.Format.mkkv, staged.format);
                const page = &staged.payload.mkkv;
                const exp_n_layers: usize = @intCast(obj.get("n_layers").?.integer);
                try testing.expectEqual(exp_n_layers, page.layers.len);
                const exp_layer_ids = obj.get("layer_ids").?.array.items;
                var sha_ctx = std.crypto.hash.sha2.Sha256.init(.{});
                for (page.layers, 0..) |sl, li| {
                    try testing.expectEqual(@as(u32, @intCast(exp_layer_ids[li].integer)), sl.layer_id);
                    const elems = @as(usize, page.n_tokens) * @as(usize, page.n_kv_heads) * @as(usize, sl.head_dim);
                    const k_f32 = try gpa.alloc(f32, elems);
                    defer gpa.free(k_f32);
                    const v_f32 = try gpa.alloc(f32, elems);
                    defer gpa.free(v_f32);
                    try mk.fast.bf16WireToF32(sl.k_wire, k_f32);
                    try mk.fast.bf16WireToF32(sl.v_wire, v_f32);
                    sha_ctx.update(std.mem.sliceAsBytes(k_f32));
                    sha_ctx.update(std.mem.sliceAsBytes(v_f32));
                }
                var dig: [32]u8 = undefined;
                sha_ctx.final(&dig);
                const hex_buf = std.fmt.bytesToHex(dig, .lower);
                try testing.expectEqualStrings(obj.get("dequant_f32_le_sha256").?.string, &hex_buf);
            } else {
                try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, cfg, req, &diag));
                var c_page: mk.c.mk_mkkv_page_t = .{};
                try testing.expectEqual(mk.c.MK_OK, mk.c.mk_mkkv_parse(wire_bytes.ptr, wire_bytes.len, 0, &c_page));
                defer mk.c.mk_mkkv_page_free(&c_page);
                const exp_n_layers: usize = @intCast(obj.get("n_layers").?.integer);
                try testing.expectEqual(exp_n_layers, c_page.n_layers);
                var sha_ctx = std.crypto.hash.sha2.Sha256.init(.{});
                for (0..c_page.n_layers) |li| {
                    const hd: usize = c_page.layers.?[li].head_dim;
                    const elems = @as(usize, c_page.n_tokens) * @as(usize, c_page.n_kv_heads) * hd;
                    const k_f32 = try gpa.alloc(f32, elems);
                    defer gpa.free(k_f32);
                    const v_f32 = try gpa.alloc(f32, elems);
                    defer gpa.free(v_f32);
                    try testing.expectEqual(mk.c.MK_OK, mk.c.mk_mkkv_dequantize_layer(&c_page, li, k_f32.ptr, v_f32.ptr, elems));
                    sha_ctx.update(std.mem.sliceAsBytes(k_f32));
                    sha_ctx.update(std.mem.sliceAsBytes(v_f32));
                }
                var dig: [32]u8 = undefined;
                sha_ctx.final(&dig);
                const hex_buf = std.fmt.bytesToHex(dig, .lower);
                try testing.expectEqualStrings(obj.get("dequant_f32_le_sha256").?.string, &hex_buf);
            }
        } else if (std.mem.eql(u8, fmt, "MHSP")) {
            saw_mhsp += 1;
            try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, cfg, req, &diag));
            var c_page: mk.c.mk_mhsp_page_t = .{};
            try testing.expectEqual(mk.c.MK_OK, mk.c.mk_mhsp_decode(wire_bytes.ptr, wire_bytes.len, &c_page));
            defer mk.c.mk_mhsp_page_free(&c_page);
            try testing.expectEqual(@as(usize, c_page.header.n_layers), c_page.n_layer_rows);
        } else if (std.mem.eql(u8, fmt, "CHSP")) {
            saw_chsp += 1;
            try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, cfg, req, &diag));
            var c_page: mk.c.mk_chsp_page_t = .{};
            try testing.expectEqual(mk.c.MK_OK, mk.c.mk_chsp_decode(wire_bytes.ptr, wire_bytes.len, &c_page));
            defer mk.c.mk_chsp_page_free(&c_page);
            try testing.expectEqual(@as(usize, c_page.header.n_mamba), c_page.n_mamba_layers);
            try testing.expectEqual(@as(usize, c_page.header.n_attn), c_page.n_attn_layers);
        }
    }
    try testing.expect(saw_mkkv >= 5 and saw_mhsp >= 2 and saw_chsp >= 2);

    // 2. Negative fixtures: every negative vector in vectors.json must fail closed.
    const negatives = root.get("negative").?.array.items;
    try testing.expect(negatives.len >= 24);
    for (negatives) |item| {
        const rel = item.object.get("path").?.string;
        var dirs = [_][]const u8{conf_dir};
        const cfg: mk.Config = .{ .allowed_dirs = &dirs };
        var diag: mk.Diag = .{};
        if (mk.loadAndStage(gpa, cfg, .{ .page_path = rel }, &diag)) |s| {
            var s_mut = s;
            s_mut.deinit(gpa);
            return error.NegativeVectorAccepted;
        } else |_| {}
    }

    // 3. RoPE golden vectors (max_abs < 1e-6, bit-exact unrotated dims).
    const ropes = root.get("rope").?.array.items;
    try testing.expect(ropes.len >= 3);
    for (ropes) |item| {
        const obj = item.object;
        const style_s = obj.get("style").?.string;
        const style: mk.c.mk_rope_style_t = if (std.mem.eql(u8, style_s, "gemma4_proportional") or std.mem.eql(u8, style_s, "proportional"))
            mk.c.MK_ROPE_PROPORTIONAL
        else if (std.mem.eql(u8, style_s, "neox"))
            mk.c.MK_ROPE_NEOX
        else if (std.mem.eql(u8, style_s, "none"))
            mk.c.MK_ROPE_NONE
        else
            mk.c.MK_ROPE_NORM;
        const hd: usize = @intCast(obj.get("head_dim").?.integer);
        const rdim: usize = @intCast(obj.get("rope_dim").?.integer);
        const n_vecs: usize = @intCast(obj.get("n_vectors").?.integer);
        const theta: f64 = switch (obj.get("rope_base").?) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => unreachable,
        };
        const fscale: f64 = switch (obj.get("freq_scale").?) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => unreachable,
        };
        const dpos: i64 = obj.get("delta_pos").?.integer;
        const in_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ conf_dir, obj.get("input_f32_path").?.string });
        defer gpa.free(in_path);
        const exp_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ conf_dir, obj.get("expected_f32_path").?.string });
        defer gpa.free(exp_path);
        const in_bytes = try readFileAlloc(gpa, in_path);
        defer gpa.free(in_bytes);
        const exp_bytes = try readFileAlloc(gpa, exp_path);
        defer gpa.free(exp_bytes);
        try testing.expectEqual(n_vecs * hd * @sizeOf(f32), in_bytes.len);
        try testing.expectEqual(in_bytes.len, exp_bytes.len);

        const k_orig = try gpa.alloc(f32, n_vecs * hd);
        defer gpa.free(k_orig);
        const k_buf = try gpa.alloc(f32, n_vecs * hd);
        defer gpa.free(k_buf);
        const k_exp = try gpa.alloc(f32, n_vecs * hd);
        defer gpa.free(k_exp);
        for (0..n_vecs * hd) |i| {
            const u_in = std.mem.readInt(u32, in_bytes[i * 4 ..][0..4], .little);
            const u_ex = std.mem.readInt(u32, exp_bytes[i * 4 ..][0..4], .little);
            k_orig[i] = @bitCast(u_in);
            k_buf[i] = @bitCast(u_in);
            k_exp[i] = @bitCast(u_ex);
        }
        var params: mk.c.mk_rope_params_t = .{
            .style = style,
            .head_dim = hd,
            .rope_dim = rdim,
            .rope_base = theta,
            .freq_scale = fscale,
            .has_k_norm_after_rope = 0,
        };
        try testing.expectEqual(mk.c.MK_OK, mk.c.mk_rope_rebase_keys_f32(k_buf.ptr, n_vecs, dpos, &params));
        for (0..n_vecs * hd) |i| {
            try testing.expect(@abs(k_buf[i] - k_exp[i]) < 1e-6);
            const dim = i % hd;
            const is_unrotated = if (style == mk.c.MK_ROPE_PROPORTIONAL)
                (dim >= rdim / 2 and dim < hd / 2) or (dim >= hd / 2 + rdim / 2)
            else
                dim >= rdim;
            if (is_unrotated) {
                try testing.expectEqual(@as(u32, @bitCast(k_orig[i])), @as(u32, @bitCast(k_buf[i])));
            }
        }
    }

    // 4. Security fixtures: golden HMAC (compact + pretty), cache_salt_golden, and bound_bundle.
    const sec = root.get("security").?.object;
    {
        const hg = sec.get("hmac_golden").?.object;
        const gm_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ conf_dir, hg.get("manifest_path").?.string });
        defer gpa.free(gm_path);
        const gm_bytes = try readFileAlloc(gpa, gm_path);
        defer gpa.free(gm_bytes);
        const key = hg.get("hmac_key_utf8").?.string;
        try testing.expectEqual(mk.c.MK_OK, mk.c.mk_verify_manifest_json_hmac(gm_bytes.ptr, gm_bytes.len, key.ptr, key.len));
        try testing.expect(mk.c.mk_verify_manifest_json_hmac(gm_bytes.ptr, gm_bytes.len, "wrong-key", 9) != mk.c.MK_OK);
        if (hg.get("pretty_manifest_path")) |pp| {
            const pm_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ conf_dir, pp.string });
            defer gpa.free(pm_path);
            const pm_bytes = try readFileAlloc(gpa, pm_path);
            defer gpa.free(pm_bytes);
            try testing.expectEqual(mk.c.MK_OK, mk.c.mk_verify_manifest_json_hmac(pm_bytes.ptr, pm_bytes.len, key.ptr, key.len));
        }
    }
    if (sec.get("cache_salt_golden")) |csg_val| {
        const csg = csg_val.object;
        const pshas = csg.get("page_sha256s").?.array.items;
        const sha_slices = try gpa.alloc([]const u8, pshas.len);
        defer gpa.free(sha_slices);
        for (pshas, 0..) |s, i| sha_slices[i] = s.string;
        const got = try mk.deriveCacheSalt(
            gpa,
            csg.get("tenant_id").?.string,
            @intCast(csg.get("pos_offset").?.integer),
            csg.get("system_prompt_sha256").?.string,
            csg.get("base_fingerprint").?.string,
            sha_slices,
        );
        try testing.expectEqualStrings(csg.get("expected_salt").?.string, &got);
    }
    {
        const bb = sec.get("bound_bundle").?.object;
        const bound_sys_prompt = "You are a concise, faithful assistant answering from memory.";
        var dirs = [_][]const u8{conf_dir};
        const cfg: mk.Config = .{
            .allowed_dirs = &dirs,
            .hmac_key_raw = bb.get("hmac_key_utf8").?.string,
            .require_system_prompt_sha256 = true,
            .require_base_fingerprint = true,
            .expected_vo_basis_sha256 = bb.get("expected_vo_basis_sha256").?.string,
            .runtime_oscar_rv_folded = bb.get("expected_is_oscar_rv_folded").?.bool,
        };
        var diag: mk.Diag = .{};
        // bound_page.mkkv is mixed INT4/INT8: lossless admission rejects it; bad provenance still fails.
        try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, cfg, .{
            .page_path = bb.get("page_path").?.string,
            .manifest_path = bb.get("manifest_path").?.string,
            .expected_system_prompt_sha256 = bb.get("expected_system_prompt_sha256").?.string,
            .effective_system_prompt = bound_sys_prompt,
        }, &diag));
        try testing.expectError(error.ProvenanceMismatch, mk.loadAndStage(gpa, cfg, .{
            .page_path = bb.get("page_path").?.string,
            .manifest_path = bb.get("manifest_path").?.string,
            .effective_system_prompt = "EVIL SYSTEM PROMPT",
        }, &diag));
        var wrong_fold = cfg;
        wrong_fold.runtime_oscar_rv_folded = !cfg.runtime_oscar_rv_folded.?;
        try testing.expectError(error.ProvenanceMismatch, mk.loadAndStage(gpa, wrong_fold, .{
            .page_path = bb.get("page_path").?.string,
            .manifest_path = bb.get("manifest_path").?.string,
            .effective_system_prompt = bound_sys_prompt,
        }, &diag));
    }

    // 5. Real POSIX mkfifo non-blocking fail-closed check (when MONGRELKV_TEST_FIFO is set).
    if (try getEnvOwned(gpa, "MONGRELKV_TEST_FIFO")) |fifo_path| {
        defer gpa.free(fifo_path);
        const slash = std.mem.lastIndexOfScalar(u8, fifo_path, '/').?;
        var dirs = [_][]const u8{fifo_path[0..slash]};
        const cfg: mk.Config = .{ .allowed_dirs = &dirs };
        var diag: mk.Diag = .{};
        try testing.expectError(error.SecurityViolation, mk.loadAndStage(gpa, cfg, .{
            .page_path = fifo_path[slash + 1 ..],
        }, &diag));
    }
}
