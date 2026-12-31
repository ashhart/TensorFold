//! CPU-only 3-level `utq.v1` conformance suite: canonical LUTs, 29 L1/L2 positive vectors, 19 L3 negative vectors.

const std = @import("std");
const utq = @import("utq_format");

const fixture_root = "zig/tests/fixtures/utq_v1";

fn jsonFloat(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        else => return error.InvalidFixtureFloat,
    };
}

fn assertClose(got: []const f64, exp: []const f64, tol: f64) !void {
    try std.testing.expectEqual(exp.len, got.len);
    for (got, exp) |g, e| {
        try std.testing.expect(std.math.isFinite(g));
        const bound = tol + tol * @abs(e);
        if (@abs(g - e) > bound) {
            std.debug.print("utq conformance mismatch: got={d:.15} exp={d:.15} diff={e}\n", .{ g, e, @abs(g - e) });
            return error.ToleranceExceeded;
        }
    }
}

fn parseFloatArray(a: std.mem.Allocator, arr: std.json.Array) ![]f64 {
    const out = try a.alloc(f64, arr.items.len);
    for (arr.items, 0..) |v, i| out[i] = try jsonFloat(v);
    return out;
}

fn parseF32Array(a: std.mem.Allocator, arr: std.json.Array) ![]f32 {
    const out = try a.alloc(f32, arr.items.len);
    for (arr.items, 0..) |v, i| out[i] = @floatCast(try jsonFloat(v));
    return out;
}

fn checkPositiveVector(gpa: std.mem.Allocator, io: std.Io, vec_json_rel: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const json_path = try std.fs.path.join(a, &.{ fixture_root, vec_json_rel });
    const json_raw = try std.Io.Dir.cwd().readFileAlloc(io, json_path, a, .limited(16 << 20));
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, json_raw, .{});
    const vec = parsed.object;

    const shard_name = vec.get("shard").?.string;
    const json_dir = std.fs.path.dirname(json_path) orelse fixture_root;
    const shard_path = try std.fs.path.join(a, &.{ json_dir, shard_name });
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, shard_path, a, .limited(64 << 20));

    const expect_aligned = if (vec.get("aligned_16kb")) |v| v.bool else true;
    var sinfo = try utq.shard.validateBytes(gpa, raw, .{ .strict_utq = true, .strict_align = false });
    defer sinfo.deinit();

    if (expect_aligned) {
        try std.testing.expect(sinfo.aligned_16kb);
        try std.testing.expect(!sinfo.warning_unaligned);
    } else {
        try std.testing.expect(!sinfo.aligned_16kb);
        try std.testing.expect(sinfo.warning_unaligned);
        try std.testing.expectError(
            error.UnalignedPayload,
            utq.shard.validateBytes(gpa, raw, .{ .strict_utq = true, .strict_align = true }),
        );
    }

    const payload = raw[@intCast(sinfo.data_start)..];
    const tensors = vec.get("tensors").?.array.items;
    for (tensors) |tv| {
        const t = tv.object;
        const pfx = t.get("prefix").?.string;
        const kind_str = t.get("kind").?.string;
        const cid = utq.CodebookId.fromInt(t.get("codebook_id").?.integer).?;
        const tt = sinfo.trellis_tensors.get(pfx) orelse return error.MissingTrellisTensor;
        try std.testing.expectEqual(cid, tt.codebook.?);

        const tw_bytes = payload[@intCast(tt.trellis.begin)..@intCast(tt.trellis.end)];
        const sr_bytes = payload[@intCast(tt.scales.begin)..@intCast(tt.scales.end)];
        const signs_bytes = payload[@intCast(tt.signs.begin)..@intCast(tt.signs.end)];

        const dec = try utq.format.decodeCodesAndWrot(
            gpa,
            tw_bytes,
            sr_bytes,
            tt.experts,
            tt.n_rt,
            tt.n_cb,
            tt.bpw_x2,
            cid,
        );
        defer dec.deinit(gpa);

        const q_sha = utq.luts.sha256Hex(std.mem.sliceAsBytes(dec.q_i8));
        const w_sha = utq.luts.sha256Hex(dec.w_rot_le);
        try std.testing.expectEqualStrings(t.get("l1_q_i8_sha256").?.string, &q_sha);
        try std.testing.expectEqualStrings(t.get("l1_w_rot_f32_sha256").?.string, &w_sha);

        const n_rows = tt.n_rt * utq.format.tile_rows;
        const k_cols = tt.n_cb * utq.format.tile_cols;
        var eff_n = n_rows;
        var eff_k = k_cols;
        if (t.get("orig_shape")) |osv| {
            if (osv == .array) {
                const items = osv.array.items;
                eff_n = @intCast(items[items.len - 2].integer);
                eff_k = @intCast(items[items.len - 1].integer);
            }
        }

        if (std.mem.eql(u8, kind_str, "moe")) {
            const x_f32 = try parseF32Array(a, t.get("l2_x_f32").?.array);
            const exp_experts = t.get("l2_y_ref_f64_by_expert").?.array.items;
            for (exp_experts, 0..) |ev, e| {
                const y_exp = try parseFloatArray(a, ev.array);
                const y_got = try utq.format.refMatvecF64(
                    gpa,
                    dec.q_i8,
                    sr_bytes,
                    signs_bytes,
                    tt.signs_per_expert,
                    n_rows,
                    k_cols,
                    eff_n,
                    eff_k,
                    e,
                    x_f32,
                );
                defer gpa.free(y_got);
                try assertClose(y_got, y_exp, 1e-11);
            }
        } else {
            if (t.get("l2_y_ref_f64")) |yv| {
                const x_f32 = try parseF32Array(a, t.get("l2_x_f32").?.array);
                const y_exp = try parseFloatArray(a, yv.array);
                const y_got = try utq.format.refMatvecF64(
                    gpa,
                    dec.q_i8,
                    sr_bytes,
                    signs_bytes,
                    tt.signs_per_expert,
                    n_rows,
                    k_cols,
                    eff_n,
                    eff_k,
                    0,
                    x_f32,
                );
                defer gpa.free(y_got);
                try assertClose(y_got, y_exp, 1e-11);
            }
            if (std.mem.eql(u8, kind_str, "embedding")) {
                if (t.get("l2_embed_ref_f64")) |ev| {
                    const tids_arr = t.get("l2_token_ids").?.array.items;
                    const tids = try a.alloc(usize, tids_arr.len);
                    for (tids_arr, 0..) |tidv, i| tids[i] = @intCast(tidv.integer);
                    const rows_got = try utq.format.embeddingLookupF64(
                        gpa,
                        tw_bytes,
                        sr_bytes,
                        signs_bytes,
                        tt.n_rt,
                        tt.n_cb,
                        tt.bpw_x2,
                        cid,
                        eff_n,
                        eff_k,
                        tids,
                    );
                    defer {
                        for (rows_got) |row| gpa.free(row);
                        gpa.free(rows_got);
                    }
                    const exp_rows = ev.array.items;
                    try std.testing.expectEqual(exp_rows.len, rows_got.len);
                    for (rows_got, exp_rows) |got_row, exp_row_v| {
                        const exp_row = try parseFloatArray(a, exp_row_v.array);
                        try assertClose(got_row, exp_row, 1e-11);
                    }
                }
            }
        }
    }
}

fn expectedNegativeError(id: []const u8) ?anyerror {
    const map = std.StaticStringMap(anyerror).initComptime(.{
        .{ "neg_unknown_cb_id", error.InvalidCodebookMap },
        .{ "neg_bpw_x2_1", error.InvalidRateMetadata },
        .{ "neg_bpw_x2_13", error.UnsupportedRequiredFeature },
        .{ "neg_bpw_x2_17", error.InvalidRateMetadata },
        .{ "neg_invalid_pair_r2_cb1", error.InvalidRateCodebook },
        .{ "neg_invalid_pair_r2_cb2", error.InvalidRateCodebook },
        .{ "neg_invalid_pair_r5_cb2", error.InvalidRateCodebook },
        .{ "neg_min_reader_version_99", error.UnsupportedReaderVersion },
        .{ "neg_truncated_payload", error.InvalidDataOffsets },
        .{ "neg_broken_signs_alias", error.MissingCompanionTensor },
        .{ "neg_unknown_required_feature", error.UnsupportedRequiredFeature },
        .{ "neg_shard_min_reader_version_99", error.UnsupportedReaderVersion },
        .{ "neg_shard_unknown_required_feature", error.UnsupportedRequiredFeature },
        .{ "neg_signs_alias_wrong_dtype", error.InvalidSignsTensor },
        .{ "neg_orig_shape_oob", error.InvalidOrigShape },
        .{ "neg_codebook_map_conflict", error.ConflictingCodebook },
        .{ "neg_bpw_x2_mismatch", error.ConflictingRate },
        .{ "neg_path_traversal", error.UnsafeShardPath },
        .{ "neg_invalid_abi_flags", error.InvalidAbiFlag },
    });
    return map.get(id);
}

fn checkNegativeVector(gpa: std.mem.Allocator, io: std.Io, item: std.json.ObjectMap) !void {
    const id = item.get("id").?.string;
    const expected = expectedNegativeError(id) orelse return error.UnknownNegativeVector;
    const kind = item.get("kind").?.string;
    const rel_path = item.get("path").?.string;
    const full = try std.fs.path.join(gpa, &.{ fixture_root, rel_path });
    defer gpa.free(full);

    if (std.mem.eql(u8, kind, "dir")) {
        try std.testing.expectError(expected, utq.manifest.verifyDir(gpa, io, full, .{ .strict_utq = true }));

        if (item.get("shard_valid")) |sv| {
            if (sv == .bool and sv.bool) {
                const shard_rel = item.get("shard").?.string;
                const shard_full = try std.fs.path.join(gpa, &.{ fixture_root, shard_rel });
                defer gpa.free(shard_full);
                var ok_shard = try utq.shard.validateFile(gpa, io, shard_full, .{ .strict_utq = true });
                ok_shard.deinit();
                return;
            }
        }
        const shard_rel = item.get("shard").?.string;
        const shard_full = try std.fs.path.join(gpa, &.{ fixture_root, shard_rel });
        defer gpa.free(shard_full);
        try std.testing.expectError(expected, utq.shard.validateFile(gpa, io, shard_full, .{ .strict_utq = true }));
        return;
    }

    try std.testing.expectError(expected, utq.shard.validateFile(gpa, io, full, .{ .strict_utq = true }));
}

test "utq.v1 conformance: canonical luts.bin matches fixture and luts.sha256" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    try utq.luts.verifyCanonical();

    const disk_luts = try std.Io.Dir.cwd().readFileAlloc(io, fixture_root ++ "/luts.bin", gpa, .limited(64 << 10));
    defer gpa.free(disk_luts);
    try utq.luts.verifyBlob(disk_luts);
    try std.testing.expectEqualSlices(u8, utq.luts.canonical_blob, disk_luts);

    const sha_txt = try std.Io.Dir.cwd().readFileAlloc(io, fixture_root ++ "/luts.sha256", gpa, .limited(64 << 10));
    defer gpa.free(sha_txt);
    const first_line = std.mem.sliceTo(sha_txt, '\n');
    const first_tok = std.mem.sliceTo(std.mem.trim(u8, first_line, " \t\r"), ' ');
    try std.testing.expectEqualStrings(utq.luts.blob_sha256, first_tok);
}

test "utq.v1 conformance: all 29 positive L1/L2 vectors and 19 negative L3 vectors" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const manifest_raw = try std.Io.Dir.cwd().readFileAlloc(io, fixture_root ++ "/manifest.json", gpa, .limited(1 << 20));
    defer gpa.free(manifest_raw);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), manifest_raw, .{});
    const root = parsed.object;

    try std.testing.expectEqualStrings("utq.v1", root.get("format_version").?.string);
    const pos = root.get("positive").?.array.items;
    const neg = root.get("negative").?.array.items;
    try std.testing.expectEqual(@as(usize, 29), pos.len);
    try std.testing.expectEqual(@as(usize, 19), neg.len);

    for (pos) |entry| {
        try checkPositiveVector(gpa, io, entry.object.get("json").?.string);
    }
    for (neg) |entry| {
        try checkNegativeVector(gpa, io, entry.object);
    }
}

test "utq.v1 conformance: hostile overflow dimensions fail closed without panic" {
    const gpa = std.testing.allocator;
    const huge = std.math.maxInt(usize) / 2;
    try std.testing.expectError(error.InvalidPayloadSize, utq.format.refMatvecF64(
        gpa,
        &.{},
        &.{},
        &.{},
        true,
        1,
        128,
        1,
        0,
        huge,
        &.{},
    ));
    try std.testing.expectError(error.InvalidPayloadSize, utq.format.embeddingLookupF64(
        gpa,
        &.{},
        &.{},
        &.{},
        1,
        huge,
        6,
        .gauss128_i8,
        1,
        128,
        &.{0},
    ));
    try std.testing.expectError(
        error.InvalidPayloadSize,
        utq.format.decodeCodesAndWrot(gpa, &.{}, &.{}, 1, huge, 16, 6, .gauss128_i8),
    );
    const hdr =
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\"}," ++
        "\"w.trellis\":{\"dtype\":\"U32\",\"shape\":[4611686018427387904,16,24],\"data_offsets\":[0,0]}}";
    var buf: [8 + hdr.len]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..], hdr);
    try std.testing.expectError(error.InvalidShape, utq.shard.validateBytes(gpa, &buf, .{ .strict_utq = true }));
}

test "utq.v1 conformance: passthrough shard allows format=pt while contradictory UTQ metadata fails" {
    const gpa = std.testing.allocator;
    const pt_hdr =
        "{\"__metadata__\":{\"format\":\"pt\"}," ++
        "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    var pt_buf: [8 + pt_hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, pt_buf[0..8], pt_hdr.len, .little);
    @memcpy(pt_buf[8 .. 8 + pt_hdr.len], pt_hdr);
    var pt_info = try utq.shard.validateBytes(gpa, &pt_buf, .{ .strict_utq = false });
    defer pt_info.deinit();
    try std.testing.expect(pt_info.is_passthrough);

    const bad_utq_hdr =
        "{\"__metadata__\":{\"schema_version\":\"utq.v1\",\"format\":\"pt\",\"format_version\":\"1\"}," ++
        "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    var bad_buf: [8 + bad_utq_hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, bad_buf[0..8], bad_utq_hdr.len, .little);
    @memcpy(bad_buf[8 .. 8 + bad_utq_hdr.len], bad_utq_hdr);
    try std.testing.expectError(error.InvalidMetadata, utq.shard.validateBytes(gpa, &bad_buf, .{ .strict_utq = false }));
}

test "utq.v1 conformance: >4 GiB header and rank-5 passthrough Conv3d without loading payload" {
    const big_hdr =
        "{\"vision.patch_embed.proj.weight\":{\"dtype\":\"BF16\",\"shape\":[1152,3,2,14,14],\"data_offsets\":[0,2709504]}," ++
        "\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[262144,10240],\"data_offsets\":[2709504,5371418624]}}";
    var info = try utq.shard.validateHeaderBytes(
        std.testing.allocator,
        big_hdr,
        16384,
        16384 + 5371418624,
        .{ .strict_utq = false },
    );
    defer info.deinit();
    try std.testing.expect(info.is_passthrough);
    try std.testing.expect(info.aligned_16kb);
    try std.testing.expectEqual(@as(u8, 5), info.tensors.get("vision.patch_embed.proj.weight").?.rank);

    const bad_trellis_r5 =
        "{\"bad.trellis\":{\"dtype\":\"U32\",\"shape\":[1,1,1,16,20],\"data_offsets\":[0,1280]}}";
    try std.testing.expectError(
        error.InvalidTrellisTensor,
        utq.shard.validateHeaderBytes(std.testing.allocator, bad_trellis_r5, 16384, 16384 + 1280, .{ .strict_utq = false }),
    );
}

test "utq.v1 security: rejects u64 wraparound PoC, INT32_MAX dim overflow, and allows non-UTQ passthrough scales" {
    const gpa = std.testing.allocator;
    // Repro PoC: 1444189401 * 99789673 * 16 * 16 * 4 wraps u64 to 1024 bytes.
    const poc_hdr =
        "{\"__metadata__\":{\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"codebook_id\":\"0\"}," ++
        "\"e.trellis\":{\"dtype\":\"U32\",\"shape\":[1444189401,99789673,16,16],\"data_offsets\":[0,1024]}}";
    try std.testing.expectError(
        error.InvalidShape,
        utq.shard.validateHeaderBytes(gpa, poc_hdr, 16384, 16384 + 1024, .{ .strict_utq = true }),
    );

    // E > INT32_MAX, n_rt > INT32_MAX/32, n_cb > INT32_MAX/8 must fail before allocation/dispatch.
    const big_e = "{\"e.trellis\":{\"dtype\":\"U32\",\"shape\":[2147483648,1,16,12],\"data_offsets\":[0,1649267441664]}}";
    try std.testing.expectError(
        error.InvalidTrellisTensor,
        utq.shard.validateHeaderBytes(gpa, big_e, 16384, 16384 + 1649267441664, .{ .strict_utq = false }),
    );
    const big_nrt = "{\"d.trellis\":{\"dtype\":\"U32\",\"shape\":[67108864,16,12],\"data_offsets\":[0,51539607552]}}";
    try std.testing.expectError(
        error.InvalidTrellisTensor,
        utq.shard.validateHeaderBytes(gpa, big_nrt, 16384, 16384 + 51539607552, .{ .strict_utq = false }),
    );
    const big_ncb = "{\"d.trellis\":{\"dtype\":\"U32\",\"shape\":[1,268435456,12],\"data_offsets\":[0,12884901888]}}";
    try std.testing.expectError(
        error.InvalidTrellisTensor,
        utq.shard.validateHeaderBytes(gpa, big_ncb, 16384, 16384 + 12884901888, .{ .strict_utq = false }),
    );

    // Non-UTQ passthrough shard containing a BF16 `.scales` tensor without `.trellis` must pass.
    const pt_sc = "{\"fp8_layer.scales\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    var pt_info = try utq.shard.validateHeaderBytes(gpa, pt_sc, 16384, 16384 + 8, .{ .strict_utq = false });
    defer pt_info.deinit();
    try std.testing.expect(pt_info.is_passthrough);

    // Unsupported `.trellis_flat` layout must fail closed instead of bypassing trellis/scales checks.
    const flat_hdr =
        "{\"e.trellis_flat\":{\"dtype\":\"U32\",\"shape\":[1,16,12],\"data_offsets\":[0,768]}," ++
        "\"e.scales\":{\"dtype\":\"BF16\",\"shape\":[32],\"data_offsets\":[768,832]}}";
    try std.testing.expectError(
        error.InvalidTrellisTensor,
        utq.shard.validateHeaderBytes(gpa, flat_hdr, 16384, 16384 + 832, .{ .strict_utq = false }),
    );

    // A byte of unrelated data can precede all three CPU-decoded tensors.
    const odd_off =
        "{\"pad\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}," ++
        "\"p.trellis\":{\"dtype\":\"U32\",\"shape\":[1,16,20],\"data_offsets\":[1,1281]}," ++
        "\"p.scales\":{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[1281,1409]}," ++
        "\"p.signs\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[1409,1425]}}";
    var odd = try utq.shard.validateHeaderBytes(gpa, odd_off, 16384, 16384 + 1425, .{ .strict_utq = false });
    defer odd.deinit();
    try std.testing.expectEqual(@as(usize, 1), odd.trellis_tensors.count());
}

comptime {
    _ = @import("utq_fingerprint_test.zig");
    _ = @import("utq_dir_verify_test.zig");
    _ = @import("utq_hash_test.zig");
    _ = @import("utq_aux_test.zig");
    _ = @import("utq_rates_030_test.zig");
}
