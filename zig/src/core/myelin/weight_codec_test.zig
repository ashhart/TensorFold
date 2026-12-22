//! Numerical oracle, container validation, and fail-closed admission tests for `weight_codec.zig`.
const std = @import("std");
const wc = @import("weight_codec.zig");
const admit = @import("day0_admit.zig");
const fitq = @import("../fitq.zig");
const exlr8 = @import("../exlr8.zig");
const exl3 = @import("../exl3_format.zig");
const t = std.testing;

test "weight_codec: exact byte sizing, dispatch metadata, and fail-closed validation for all 8 codecs" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const cases = [_]struct {
        spec: wc.Spec,
        rows: usize,
        cols: usize,
        want_w: usize,
        want_s: usize,
        stage: wc.DequantStage,
    }{
        .{ .spec = wc.Spec.bf16, .rows = 128, .cols = 256, .want_w = 65536, .want_s = 0, .stage = .direct_bf16 },
        .{ .spec = .{ .kind = .fp8, .bits = 8, .group_size = 128, .block_rows = 128, .block_cols = 128 }, .rows = 256, .cols = 512, .want_w = 131072, .want_s = 32, .stage = .block_scale_fp8 },
        .{ .spec = .{ .kind = .nvfp4, .bits = 4, .group_size = 16 }, .rows = 64, .cols = 128, .want_w = 4096, .want_s = 516, .stage = .lut_e2m1_nvfp4 },
        .{ .spec = .{ .kind = .mxfp4, .bits = 4, .group_size = 32 }, .rows = 64, .cols = 128, .want_w = 4096, .want_s = 256, .stage = .lut_e2m1_mxfp4 },
        .{ .spec = .{ .kind = .mlx_affine, .bits = 4, .group_size = 64 }, .rows = 64, .cols = 128, .want_w = 4096, .want_s = 512, .stage = .affine_u32 },
        .{ .spec = .{ .kind = .exl3, .bits = 4, .group_size = 128, .halves = 9, .exl3_codebook = .mcg }, .rows = 128, .cols = 256, .want_w = 18432, .want_s = 768, .stage = .trellis_exl3 },
        .{ .spec = .{ .kind = .exlr8, .bits = 4, .group_size = 128 }, .rows = 128, .cols = 256, .want_w = 16384, .want_s = 768, .stage = .trellis_exlr8 },
        .{ .spec = .{ .kind = .fitq, .bits = 4, .group_size = 16, .fitq_code = .t4 }, .rows = 32, .cols = 64, .want_w = 1024, .want_s = 64, .stage = .fitq_tile },
    };

    for (cases) |c| {
        var why: []const u8 = "";
        try t.expect(try c.spec.validateShape(a, c.rows, c.cols, &why));
        try t.expectEqual(c.want_w, try c.spec.weightBytes(c.rows, c.cols));
        try t.expectEqual(c.want_s, try c.spec.scaleBytes(c.rows, c.cols));
        const meta = c.spec.dispatchMeta();
        try t.expectEqual(c.spec.kind, meta.kind);
        try t.expectEqual(c.stage, meta.stage);
        try t.expect(meta.contract.zero_ulp_required and meta.contract.lossless_default);
    }

    // Fail-closed refusals for invalid layouts, bit-widths, and alignment.
    var why: []const u8 = "";
    try t.expect(!try (wc.Spec{ .kind = .mxfp4, .bits = 4, .group_size = 64 }).validateShape(a, 64, 128, &why));
    try t.expect(std.mem.indexOf(u8, why, "32") != null);
    try t.expect(!try (wc.Spec{ .kind = .nvfp4, .bits = 4, .group_size = 16 }).validateShape(a, 64, 24, &why));
    try t.expect(!try (wc.Spec{ .kind = .exl3, .bits = 4, .halves = 9, .exl3_codebook = .inst3 }).validateShape(a, 128, 128, &why));
    try t.expect(!try (wc.Spec{ .kind = .exlr8, .bits = 4 }).validateShape(a, 64, 128, &why));
    try t.expect(!try (wc.Spec{ .kind = .fitq, .fitq_code = .t4 }).validateShape(a, 12, 32, &why));
    try t.expectError(error.InvalidLayout, (wc.Spec{ .kind = .mxfp4, .bits = 4, .group_size = 32 }).weightBytes(64, 16));
    try t.expectError(error.Overflow, wc.Spec.bf16.weightBytes(std.math.maxInt(usize) / 2, 4));
}

test "weight_codec: exact numerical dequantization oracles across BF16, FP8, NVFP4, MXFP4, MLX, EXL3, EXLR8, FITQ" {
    const a = t.allocator;
    const io = t.io;

    // 1. BF16
    {
        const src = [_]u16{ 0x3F80, 0xC000, 0x3F00, 0x0000 }; // 1.0, -2.0, 0.5, 0.0
        var out: [4]f32 = undefined;
        wc.dequantBf16(&src, &out);
        try t.expectEqualSlices(f32, &.{ 1.0, -2.0, 0.5, 0.0 }, &out);
    }

    // 2. FP8 blockwise E4M3 + weight_scale_inv
    {
        const c_1 = exlr8.codec.e4m3FromF32(1.5);
        const c_m2 = exlr8.codec.e4m3FromF32(-2.0);
        const codes = [_]u8{ c_1, c_m2, c_m2, c_1 };
        const scales = [_]f32{ 0.5, 2.0 }; // 1x2 blocks of 2x1
        var out: [4]f32 = undefined;
        wc.dequantFp8Block(&codes, &scales, 2, 2, 2, 1, &out);
        try t.expectEqualSlices(f32, &.{ 0.75, -4.0, -1.0, 3.0 }, &out);
    }

    // 3. NVFP4 (E2M1 * E4M3 group-16 scale * tensor_scale)
    {
        var packed_u8: [8]u8 = @splat(0);
        packed_u8[0] = 0x2 | (0xB << 4); // nib0 = +1.0 (0x2), nib1 = -1.5 (0x8|0x3)
        packed_u8[7] = 0x7 | (0xF << 4); // nib14 = +6.0, nib15 = -6.0
        const gscales = [_]u8{exlr8.codec.e4m3FromF32(2.0)};
        var out: [16]f32 = undefined;
        wc.dequantNvfp4Row(&packed_u8, &gscales, 0.25, 16, &out);
        try t.expectApproxEqAbs(@as(f32, 0.5), out[0], 1e-6);
        try t.expectApproxEqAbs(@as(f32, -0.75), out[1], 1e-6);
        try t.expectApproxEqAbs(@as(f32, 3.0), out[14], 1e-6);
        try t.expectApproxEqAbs(@as(f32, -3.0), out[15], 1e-6);
    }

    // 4. MXFP4 (E2M1 scaled by OCP E8M0 exponent per 32 elements)
    {
        var packed_u8: [16]u8 = @splat(0);
        packed_u8[0] = 0x4 | (0xE << 4); // nib0 = +2.0, nib1 = -4.0
        const gscales = [_]u8{129}; // 2^(129 - 127) = 4.0
        var out: [32]f32 = undefined;
        wc.dequantMxfp4Row(&packed_u8, &gscales, 32, &out);
        try t.expectEqual(@as(f32, 8.0), out[0]);
        try t.expectEqual(@as(f32, -16.0), out[1]);
        try t.expectEqual(@as(f32, 0.0), out[2]);
    }

    // 5. MLX affine 4-bit (q * scale + bias)
    {
        var packed_u32: [4]u32 = @splat(0);
        packed_u32[0] = 3 | (7 << 4) | (15 << 8);
        const scales = [_]u16{0x3F00}; // 0.5
        const biases = [_]u16{0xBF80}; // -1.0
        var out: [32]f32 = undefined;
        wc.dequantMlxAffineRow(&packed_u32, &scales, &biases, 32, 4, 32, &out);
        try t.expectEqual(@as(f32, 0.5), out[0]);
        try t.expectEqual(@as(f32, 2.5), out[1]);
        try t.expectEqual(@as(f32, 6.5), out[2]);
        try t.expectEqual(@as(f32, -1.0), out[3]);
    }

    // 6. EXL3 16x16 tile (reuses core/exl3_format.zig directly)
    {
        const w: exl3.Width = .{ .halves = 8 }; // 4-bit -> 64 i16 words
        var tile: [64]i16 = undefined;
        for (&tile, 0..) |*v, i| v.* = @bitCast(@as(u16, @truncate(i * 257 +% 19)));
        var out: [256]f32 = undefined;
        wc.dequantExl3Tile(w, .mcg, &tile, &out);
        var states: [256]u32 = undefined;
        var place: [256]exl3.Placement = undefined;
        exl3.tileStates(w, &tile, &states);
        exl3.tilePlacement(&place);
        for (0..256) |p| {
            const want: f32 = @floatCast(exl3.codebookValue(.mcg, @intCast(states[p])));
            try t.expectEqual(want, out[@as(usize, place[p].row) * 16 + place[p].col]);
        }
    }

    // 7. EXLR8 16x16 tile (reuses core/exlr8_codec.zig directly)
    {
        const book = try a.create(exlr8.codec.Codebook);
        defer a.destroy(book);
        book.init();
        var tile: [128]u8 = undefined; // k=4 -> 32 * 4 = 128 bytes
        for (&tile, 0..) |*b, i| b.* = @truncate(i * 37 +% 11);
        const e8m0: [16]u8 = @splat(127); // scale 1.0
        var out: [256]f32 = undefined;
        wc.dequantExlr8Tile(book, 4, &tile, &e8m0, &out);
        var codes: [256]u8 = undefined;
        exlr8.codec.decodeTile(book, 4, &tile, &codes, 16);
        for (0..256) |i| try t.expectEqual(exlr8.codec.e4m3Value(codes[i]), out[i]);
    }

    // 8. FITQ 1.0 real container open + packed tile decode (reuses core/fitq.zig directly!)
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var fx = try fitq.fixture.standard(arena.allocator());
        const valid_bytes = try fx.image(.{});
        const bad_bytes = try fx.image(.{ .magic = "NOPE" });
        try tmp.dir.writeFile(io, .{ .sub_path = "ok.fitq", .data = valid_bytes });
        try tmp.dir.writeFile(io, .{ .sub_path = "bad.fitq", .data = bad_bytes });
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(root);
        const ok_path = try std.fs.path.join(a, &.{ root, "ok.fitq" });
        defer a.free(ok_path);
        const bad_path = try std.fs.path.join(a, &.{ root, "bad.fitq" });
        defer a.free(bad_path);

        var why_ok: fitq.Why = .{};
        try t.expect((try wc.validateFitqContainer(a, io, ok_path, &why_ok)) >= 4);

        var why_bad: fitq.Why = .{};
        try t.expectError(error.BadMagic, wc.validateFitqContainer(a, io, bad_path, &why_bad));

        var f = try fitq.File.open(a, io, ok_path, .{ .every = true });
        defer f.close(io);
        const rec = f.record("m.t4").?;
        const q = try a.alloc(u8, 16 * 32);
        defer a.free(q);
        const w_ref = try a.alloc(f32, 16 * 32);
        defer a.free(w_ref);
        const w_got = try a.alloc(f32, 16 * 32);
        defer a.free(w_got);
        fitq.decode.rows(rec, 0, 16, q, w_ref);
        wc.dequantFitqRecord(rec, 0, 16, q, w_got);
        try t.expectEqualSlices(f32, w_ref, w_got);
    }
}

test "weight_codec: Day-0 config admission admits unseen deepseek_v42 across FP8, NVFP4, MXFP4, EXL3, EXLR8, FITQ" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const base =
        \\"model_type":"deepseek_v42","hidden_size":2048,"intermediate_size":4096,
        \\"num_hidden_layers":8,"num_attention_heads":16,"num_key_value_heads":4,
        \\"head_dim":128,"vocab_size":128000,"max_position_embeddings":32768,
        \\"rms_norm_eps":1e-6,"rope_theta":1000000.0,"hidden_act":"silu"
    ;
    const codecs = [_]struct { frag: []const u8, kind: wc.CodecKind, bits: u8 }{
        .{ .frag = "\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}", .kind = .fp8, .bits = 8 },
        .{ .frag = "\"quantization_config\":{\"quant_method\":\"nvfp4\",\"bits\":4,\"group_size\":16}", .kind = .nvfp4, .bits = 4 },
        .{ .frag = "\"quantization_config\":{\"quant_method\":\"mxfp4\",\"bits\":4,\"group_size\":32}", .kind = .mxfp4, .bits = 4 },
        .{ .frag = "\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4.5,\"codebook\":\"mcg\"}", .kind = .exl3, .bits = 4 },
        .{ .frag = "\"quantization_config\":{\"quant_method\":\"exlr8\",\"bits\":4}", .kind = .exlr8, .bits = 4 },
        .{ .frag = "\"quantization_config\":{\"quant_method\":\"fitq\",\"code\":\"t4\"}", .kind = .fitq, .bits = 4 },
    };
    for (codecs) |c| {
        const raw = try std.fmt.allocPrint(a, "{{{s},{s}}}", .{ base, c.frag });
        var why: []const u8 = "";
        const cfg = (try admit.config(a, raw, &why)) orelse return error.ExpectedCodecAdmit;
        try t.expect(cfg.quant != null);
        try t.expectEqual(c.kind, cfg.quant.?.codec);
        try t.expectEqual(c.bits, cfg.quant.?.bits);
    }

    // Unsupported quant_method (awq, gptq) must still fail closed by name.
    var why: []const u8 = "";
    const bad = try std.fmt.allocPrint(a, "{{{s},\"quantization_config\":{{\"quant_method\":\"awq\",\"bits\":4}}}}", .{base});
    try t.expect((try admit.config(a, bad, &why)) == null);
    try t.expect(std.mem.indexOf(u8, why, "awq") != null);

    // Hostile >u32 config values and extreme FP8 dimensions must fail closed instead of panicking.
    const hostile = [_][]const u8{
        "\"quantization_config\":{\"quant_method\":\"nvfp4\",\"bits\":5000000000,\"group_size\":16}",
        "\"quantization_config\":{\"quant_method\":\"mxfp4\",\"bits\":4,\"group_size\":5000000000}",
    };
    for (hostile) |frag| {
        why = "";
        const raw = try std.fmt.allocPrint(a, "{{{s},{s}}}", .{ base, frag });
        try t.expect((try admit.config(a, raw, &why)) == null);
        try t.expect(why.len > 0);
    }
    const fp8_spec: wc.Spec = .{ .kind = .fp8, .bits = 8, .group_size = 128, .block_rows = 128, .block_cols = 128 };
    const max_r_scales = try fp8_spec.scaleBytes(std.math.maxInt(usize), 128);
    try t.expect(max_r_scales > 0);
    try t.expectError(error.Overflow, fp8_spec.scaleBytes(std.math.maxInt(usize), std.math.maxInt(usize)));
}
