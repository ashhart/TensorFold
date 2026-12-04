//! Host unit tests for Block-FP8 e4m3 parity, strip decode, shortlist decode, and header detection.
const std = @import("std");
const bf16_round = @import("bf16_round");
const core = @import("core");
const fp8 = core.quant.fp8;
const st = core.safetensors;
const cfg = @import("config.zig");
const fp8d = @import("fp8_dense.zig");

fn refBf16(a: std.mem.Allocator, codes: []const u8, n: usize, k: usize, scale: st.Tensor, out: []u16) !void {
    const tmp = try a.alloc(f64, n * k);
    defer a.free(tmp);
    const sc = try fp8.blockScales(scale);
    try fp8.reference(.{
        .weight = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = codes },
        .scale_inv = sc,
    }, tmp);
    for (tmp, out) |v, *o| o.* = bf16_round.bits(@floatCast(v));
}

test "e4m3_f32 LUT matches core/quant/fp8.e4m3 across all 256 byte values" {
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const ref: f32 = @floatCast(fp8.e4m3(b));
        const got = fp8d.e4m3_f32[b];
        if (std.math.isNan(ref)) {
            try std.testing.expect(std.math.isNan(got));
        } else {
            try std.testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(got)));
        }
    }
}

test "decodeStripBf16 matches fp8.reference across f32, bf16, and f16 scales and partial 128x128 blocks" {
    const a = std.testing.allocator;
    const n: usize = 195;
    const k: usize = 160;
    const nb = fp8.blocks(n);
    const kb = fp8.blocks(k);
    const codes = try a.alloc(u8, n * k);
    defer a.free(codes);
    for (codes, 0..) |*c, i| {
        const raw: u8 = @truncate(i *% 53 +% 17);
        c.* = if (raw & 0x7f == 0x7f) 0x7e else raw;
    }
    const f32_scales = [_]f32{ 0.25, 1.5, 0.125, 2.0 };
    const bf16_scales = [_]u16{ bf16_round.bits(0.25), bf16_round.bits(1.5), bf16_round.bits(0.125), bf16_round.bits(2.0) };
    const f16_scales = [_]u16{
        @bitCast(@as(f16, 0.25)),
        @bitCast(@as(f16, 1.5)),
        @bitCast(@as(f16, 0.125)),
        @bitCast(@as(f16, 2.0)),
    };
    const cases = [_]struct { dtype: st.DType, bytes: []const u8 }{
        .{ .dtype = .f32, .bytes = std.mem.sliceAsBytes(&f32_scales) },
        .{ .dtype = .bf16, .bytes = std.mem.sliceAsBytes(&bf16_scales) },
        .{ .dtype = .f16, .bytes = std.mem.sliceAsBytes(&f16_scales) },
    };
    const ref_bf16 = try a.alloc(u16, n * k);
    defer a.free(ref_bf16);
    const got_bf16 = try a.alloc(u16, n * k);
    defer a.free(got_bf16);
    for (cases) |tc| {
        const meta = try fp8d.validateScaleMeta(tc.dtype, &.{ nb, 1, kb, 1 }, tc.bytes.len, n, k);
        try std.testing.expectEqual(nb, meta.nb);
        try std.testing.expectEqual(kb, meta.kb);
        try std.testing.expectEqual(fp8.block, meta.row_block);
        try refBf16(a, codes, n, k, .{ .dtype = tc.dtype, .rank = 4, .shape = .{ nb, 1, kb, 1, 1 }, .bytes = tc.bytes }, ref_bf16);
        var r0: usize = 0;
        while (r0 < n) {
            const rows = @min(64, n - r0);
            fp8d.decodeStripBf16(codes[r0 * k ..][0 .. rows * k], r0, rows, k, tc.dtype, tc.bytes, meta, got_bf16[r0 * k ..][0 .. rows * k]);
            r0 += rows;
        }
        try std.testing.expectEqualSlices(u16, ref_bf16, got_bf16);
    }
}

test "shortlist row decode reproduces Block-FP8 unembed rows across scale block boundaries" {
    const a = std.testing.allocator;
    const total: usize = 260;
    const k: usize = 160;
    const nb = fp8.blocks(total);
    const kb = fp8.blocks(k);
    const codes = try a.alloc(u8, total * k);
    defer a.free(codes);
    for (codes, 0..) |*c, i| {
        const raw: u8 = @truncate(i *% 31 +% 5);
        c.* = if (raw & 0x7f == 0x7f) 0x40 else raw;
    }
    const scales = [_]f32{ 0.5, 2.0, 0.25, 4.0, 1.5, 0.75 };
    const scale_bytes = std.mem.sliceAsBytes(&scales);
    const ref_all = try a.alloc(u16, total * k);
    defer a.free(ref_all);
    try refBf16(a, codes, total, k, .{ .dtype = .f32, .rank = 2, .shape = .{ nb, kb, 1, 1, 1 }, .bytes = scale_bytes }, ref_all);

    const ids = [_]u32{ 0, 127, 128, 255, 259 };
    const got = try a.alloc(u16, ids.len * k);
    defer a.free(got);
    const meta = try fp8d.validateScaleMeta(.f32, &.{ nb, kb }, scale_bytes.len, total, k);
    fp8d.decodeRowsBf16(codes, &ids, 0, k, .f32, scale_bytes, meta, got);
    for (ids, 0..) |id, i| {
        try std.testing.expectEqualSlices(u16, ref_all[@as(usize, id) * k ..][0..k], got[i * k ..][0..k]);
    }
}

test "detectTargetFormat and detectDFlash2Header identify Block-FP8 and BF16 shards and refuse mixed attn" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(tmp_dir);

    const fp8_hdr =
        \\{"model.llm.embed.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[0,16]},
        \\ "model.llm.unembed.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[16,32]},
        \\ "model.llm.layers.0.attn.wq_du.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[32,48]}}
    ;
    var raw1: [8 + fp8_hdr.len + 48]u8 = @splat(0);
    std.mem.writeInt(u64, raw1[0..8], fp8_hdr.len, .little);
    @memcpy(raw1[8..][0..fp8_hdr.len], fp8_hdr);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "fp8.safetensors", .data = &raw1 });
    const p1 = try std.fmt.allocPrintSentinel(a, "{s}/fp8.safetensors", .{tmp_dir}, 0);
    defer a.free(p1);
    const fmt = try fp8d.detectTargetFormat(a, &.{p1});
    try std.testing.expect(fmt.fp8_attn and fmt.fp8_unembed and fmt.fp8_embed);

    const df_hdr =
        \\{"fc.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[0,16]},
        \\ "layers.0.self_attn.q_proj.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[16,32]},
        \\ "layers.0.input_layernorm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[32,40]}}
    ;
    var raw2: [8 + df_hdr.len + 40]u8 = @splat(0);
    std.mem.writeInt(u64, raw2[0..8], df_hdr.len, .little);
    @memcpy(raw2[8..][0..df_hdr.len], df_hdr);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "df.safetensors", .data = &raw2 });
    const p2 = try std.fmt.allocPrintSentinel(a, "{s}/df.safetensors", .{tmp_dir}, 0);
    defer a.free(p2);
    const df_info = try fp8d.detectDFlash2Header(a, p2);
    try std.testing.expect(df_info.all_linear_fp8 and df_info.any_fp8);
    try std.testing.expect(fp8d.deferDFlash2Linear("layers.0.mlp.down_proj.weight", 2));
    try std.testing.expect(!fp8d.deferDFlash2Linear("layers.0.input_layernorm.weight", 1));

    const mixed_hdr =
        \\{"model.llm.layers.0.attn.wq_du.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[0,16]},
        \\ "model.llm.layers.0.attn.wk_dv.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[16,48]}}
    ;
    var raw3: [8 + mixed_hdr.len + 48]u8 = @splat(0);
    std.mem.writeInt(u64, raw3[0..8], mixed_hdr.len, .little);
    @memcpy(raw3[8..][0..mixed_hdr.len], mixed_hdr);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "mixed.safetensors", .data = &raw3 });
    const p3 = try std.fmt.allocPrintSentinel(a, "{s}/mixed.safetensors", .{tmp_dir}, 0);
    defer a.free(p3);
    try std.testing.expectError(error.UnexpectedInkling2Tensor, fp8d.detectTargetFormat(a, &.{p3}));

    const df_mixed_hdr =
        \\{"fc.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[0,16]},
        \\ "layers.0.self_attn.q_proj.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[16,32]},
        \\ "layers.0.attention_conv.kernel_projection.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[32,64]}}
    ;
    var raw4: [8 + df_mixed_hdr.len + 64]u8 = @splat(0);
    std.mem.writeInt(u64, raw4[0..8], df_mixed_hdr.len, .little);
    @memcpy(raw4[8..][0..df_mixed_hdr.len], df_mixed_hdr);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "df_mixed.safetensors", .data = &raw4 });
    const p4 = try std.fmt.allocPrintSentinel(a, "{s}/df_mixed.safetensors", .{tmp_dir}, 0);
    defer a.free(p4);
    const df_mixed = try fp8d.detectDFlash2Header(a, p4);
    try std.testing.expect(df_mixed.any_fp8 and !df_mixed.all_linear_fp8);
}

fn refRowWiseBf16(codes: []const u8, n: usize, k: usize, scale_dtype: st.DType, scale_bytes: []const u8, out: []u16) void {
    const kb = fp8.blocks(k);
    for (0..n) |r| {
        for (0..kb) |cb| {
            const s = core.quant.convert.load(scale_dtype, scale_bytes, r * kb + cb);
            const c0 = cb * fp8.block;
            const c1 = @min(k, c0 + fp8.block);
            for (c0..c1) |c| {
                out[r * k + c] = bf16_round.bits(fp8d.e4m3_f32[codes[r * k + c]] * s);
            }
        }
    }
}

test "validateScaleMeta and decodeStripBf16 support 1x128 row-wise scales across f32, bf16, and f16" {
    const a = std.testing.allocator;
    const n: usize = 195;
    const k: usize = 160;
    const kb = fp8.blocks(k);
    const codes = try a.alloc(u8, n * k);
    defer a.free(codes);
    for (codes, 0..) |*c, i| {
        const raw: u8 = @truncate(i *% 41 +% 11);
        c.* = if (raw & 0x7f == 0x7f) 0x7e else raw;
    }
    const f32_scales = try a.alloc(f32, n * kb);
    defer a.free(f32_scales);
    const bf16_scales = try a.alloc(u16, n * kb);
    defer a.free(bf16_scales);
    const f16_scales = try a.alloc(u16, n * kb);
    defer a.free(f16_scales);
    for (0..n) |r| for (0..kb) |cb| {
        const idx = r * kb + cb;
        const val: f32 = if (r == 1 or r == 128) 16.0 else if (r == 127) 0.0625 else 0.25 * @as(f32, @floatFromInt((idx % 7) + 1));
        f32_scales[idx] = val;
        bf16_scales[idx] = bf16_round.bits(val);
        f16_scales[idx] = @bitCast(@as(f16, @floatCast(val)));
    };
    const cases = [_]struct { dtype: st.DType, bytes: []const u8 }{
        .{ .dtype = .f32, .bytes = std.mem.sliceAsBytes(f32_scales) },
        .{ .dtype = .bf16, .bytes = std.mem.sliceAsBytes(bf16_scales) },
        .{ .dtype = .f16, .bytes = std.mem.sliceAsBytes(f16_scales) },
    };
    const ref_bf16 = try a.alloc(u16, n * k);
    defer a.free(ref_bf16);
    const got_bf16 = try a.alloc(u16, n * k);
    defer a.free(got_bf16);
    for (cases) |tc| {
        const meta2 = try fp8d.validateScaleMeta(tc.dtype, &.{ n, kb }, tc.bytes.len, n, k);
        try std.testing.expectEqual(n, meta2.nb);
        try std.testing.expectEqual(kb, meta2.kb);
        try std.testing.expectEqual(@as(usize, 1), meta2.row_block);
        const meta4 = try fp8d.validateScaleMeta(tc.dtype, &.{ n, 1, kb, 1 }, tc.bytes.len, n, k);
        try std.testing.expectEqual(meta2, meta4);
        refRowWiseBf16(codes, n, k, tc.dtype, tc.bytes, ref_bf16);
        var r0: usize = 0;
        while (r0 < n) {
            const rows = @min(64, n - r0);
            fp8d.decodeStripBf16(codes[r0 * k ..][0 .. rows * k], r0, rows, k, tc.dtype, tc.bytes, meta2, got_bf16[r0 * k ..][0 .. rows * k]);
            r0 += rows;
        }
        try std.testing.expectEqualSlices(u16, ref_bf16, got_bf16);
    }
    try std.testing.expectError(error.UnexpectedTensor, fp8d.validateScaleMeta(.f32, &.{ n - 1, kb }, (n - 1) * kb * 4, n, k));
    try std.testing.expectError(error.UnexpectedTensor, fp8d.validateScaleMeta(.f32, &.{ n, kb + 1 }, n * (kb + 1) * 4, n, k));
    try std.testing.expectError(error.UnexpectedTensor, fp8d.validateScaleMeta(.f32, &.{ n, kb }, f32_scales.len * 4 - 4, n, k));
}

test "decodeRowsBf16 supports 1x128 row-wise scales" {
    const a = std.testing.allocator;
    const vocab: usize = 150;
    const k: usize = 192;
    const kb = fp8.blocks(k);
    const codes = try a.alloc(u8, vocab * k);
    defer a.free(codes);
    for (codes, 0..) |*c, i| {
        const raw: u8 = @truncate(i *% 59 +% 3);
        c.* = if (raw & 0x7f == 0x7f) 0x38 else raw;
    }
    const scales = try a.alloc(f32, vocab * kb);
    defer a.free(scales);
    for (0..vocab) |r| for (0..kb) |cb| {
        scales[r * kb + cb] = if (r == 127) 8.0 else if (r == 128) 0.125 else 0.5 * @as(f32, @floatFromInt(((r + cb) % 5) + 1));
    };
    const scale_bytes = std.mem.sliceAsBytes(scales);
    const meta = try fp8d.validateScaleMeta(.f32, &.{ vocab, kb }, scale_bytes.len, vocab, k);
    try std.testing.expectEqual(@as(usize, 1), meta.row_block);

    const ref_all = try a.alloc(u16, vocab * k);
    defer a.free(ref_all);
    refRowWiseBf16(codes, vocab, k, .f32, scale_bytes, ref_all);

    const ids = [_]u32{ 100, 127, 128, 149 };
    const got_rows = try a.alloc(u16, ids.len * k);
    defer a.free(got_rows);
    fp8d.decodeRowsBf16(codes[64 * k ..], &ids, 64, k, .f32, scale_bytes, meta, got_rows);
    for (ids, 0..) |id, i| {
        try std.testing.expectEqualSlices(u16, ref_all[@as(usize, id) * k ..][0..k], got_rows[i * k ..][0..k]);
    }
}

test "config.parse succeeds when mtp_config is absent" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const raw = @embedFile("fixtures/mini_config.json");
    const headless = try std.mem.replaceOwned(u8, arena.allocator(), raw, "\"mtp_config\"", "\"mtp_config_unused\"");
    var why: cfg.Why = .{};
    const c = try cfg.parse(arena.allocator(), headless, &why);
    try std.testing.expect(c.mtp == null);
}
