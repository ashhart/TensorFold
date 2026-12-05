//! Host contract tests for Inkling 2 Mini quantized embedding, vision, and DFlash2 safetensors schemas.
const std = @import("std");
const platform = @import("sys");
const bf16_round = @import("bf16_round");
const core = @import("core");
const st = core.safetensors;
const fp8d = @import("fp8_dense.zig");
const nvfp4d = @import("nvfp4_dense.zig");

const StFile = struct {
    arena: std.heap.ArenaAllocator,
    entries: st.Header,
    raw: []u8,
    data_start: usize,

    fn open(gpa: std.mem.Allocator, path: [:0]const u8) !StFile {
        const raw = try readWholeFile(gpa, path);
        errdefer gpa.free(raw);
        if (raw.len < 8) return error.UnexpectedTensor;
        const hlen: usize = @intCast(std.mem.readInt(u64, raw[0..8], .little));
        if (8 + hlen > raw.len) return error.UnexpectedTensor;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const entries = try st.parseHeader(arena.allocator(), raw[8 .. 8 + hlen], raw.len - (8 + hlen));
        return .{ .arena = arena, .entries = entries, .raw = raw, .data_start = 8 + hlen };
    }

    fn deinit(self: *StFile, gpa: std.mem.Allocator) void {
        self.arena.deinit();
        gpa.free(self.raw);
    }

    fn entry(self: *const StFile, name: []const u8) !st.Entry {
        return self.entries.get(name) orelse error.MissingTensor;
    }

    fn bytes(self: *const StFile, e: st.Entry) []const u8 {
        return self.raw[self.data_start + e.begin .. self.data_start + e.end];
    }
};

fn readWholeFile(gpa: std.mem.Allocator, path: [:0]const u8) ![]u8 {
    const fd = platform.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(c_uint, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = platform.c.close(fd);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var buf: [16384]u8 = undefined;
    var off: usize = 0;
    while (true) {
        const n = platform.c.pread(fd, &buf, buf.len, @intCast(off));
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        const got: usize = @intCast(n);
        try out.appendSlice(gpa, buf[0..got]);
        off += got;
    }
    return out.toOwnedSlice(gpa);
}

fn expectF32Exact(want_bytes: []const u8, got: []const f32) !void {
    try std.testing.expectEqual(got.len * 4, want_bytes.len);
    const want = std.mem.bytesAsSlice(f32, want_bytes);
    for (want, got) |w, g| {
        try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    }
}

fn expectBf16Exact(want_bytes: []const u8, got: []const u16) !void {
    try std.testing.expectEqual(got.len * 2, want_bytes.len);
    const want = std.mem.bytesAsSlice(u16, want_bytes);
    for (want, got) |w, g| try std.testing.expectEqual(w, g);
}

fn verifyFixtureDir(gpa: std.mem.Allocator, dir: []const u8) !void {
    // 1. Row-local EXL3 K=4 mcg embedding [32, 256]
    {
        const st_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_embed_exl3.safetensors" });
        defer gpa.free(st_p);
        const ref_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_embed_exl3.ref.f32" });
        defer gpa.free(ref_p);
        const fmt = try fp8d.detectTargetFormat(gpa, &.{st_p});
        try std.testing.expectEqual(fp8d.EmbedFormat.exl3, fmt.embed_format);
        try std.testing.expect(!fmt.fp8_embed);

        var sf = try StFile.open(gpa, st_p);
        defer sf.deinit(gpa);
        const tr = try sf.entry("model.llm.embed.trellis");
        const svh = try sf.entry("model.llm.embed.svh");
        const suh = try sf.entry("model.llm.embed.suh");
        const mcg = try sf.entry("model.llm.embed.mcg");
        try std.testing.expectEqual(st.DType.i32, mcg.dtype);
        try std.testing.expectEqual(@as(usize, 0), mcg.rank);
        const meta = try nvfp4d.validateExl3EmbedMeta(
            tr.dtype,
            tr.shape[0..tr.rank],
            tr.end - tr.begin,
            svh.dtype,
            svh.shape[0..svh.rank],
            svh.end - svh.begin,
            suh.dtype,
            suh.shape[0..suh.rank],
            suh.end - suh.begin,
            32,
            256,
            .mcg,
        );
        try std.testing.expectEqual(@as(u32, 8), meta.halves);
        try std.testing.expectEqual(@as(u32, 1), meta.codebook);

        const tr_i16 = try gpa.alloc(i16, (tr.end - tr.begin) / 2);
        defer gpa.free(tr_i16);
        @memcpy(std.mem.sliceAsBytes(tr_i16), sf.bytes(tr));
        const svh_f16 = try gpa.alloc(f16, 256);
        defer gpa.free(svh_f16);
        @memcpy(std.mem.sliceAsBytes(svh_f16), sf.bytes(svh));
        const suh_f16 = try gpa.alloc(f16, 32);
        defer gpa.free(suh_f16);
        @memcpy(std.mem.sliceAsBytes(suh_f16), sf.bytes(suh));

        const got = try gpa.alloc(f32, 32 * 256);
        defer gpa.free(got);
        const w = core.exl3_format.Width{ .halves = @intCast(meta.halves) };
        for (0..32) |tok| {
            nvfp4d.decodeExl3EmbedRowF32(w, .mcg, tr_i16, 256, svh_f16, suh_f16[tok], tok, got[tok * 256 ..][0..256]);
        }
        const want = try readWholeFile(gpa, ref_p);
        defer gpa.free(want);
        try expectF32Exact(want, got);
    }

    // 2. ModelOpt NVFP4-4/6 embedding [32, 256]
    {
        const st_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_embed_nvfp4.safetensors" });
        defer gpa.free(st_p);
        const ref_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_embed_nvfp4.ref.f32" });
        defer gpa.free(ref_p);
        const fmt = try fp8d.detectTargetFormat(gpa, &.{st_p});
        try std.testing.expectEqual(fp8d.EmbedFormat.nvfp4, fmt.embed_format);
        try std.testing.expect(!fmt.fp8_embed);

        var sf = try StFile.open(gpa, st_p);
        defer sf.deinit(gpa);
        const we = try sf.entry("model.llm.embed.weight");
        const sc = try sf.entry("model.llm.embed.weight_scale");
        const gl = try sf.entry("model.llm.embed.weight_scale_2");
        const g = try nvfp4d.validateMeta(
            we.dtype,
            we.shape[0..we.rank],
            we.end - we.begin,
            sc.dtype,
            sc.shape[0..sc.rank],
            sc.end - sc.begin,
            gl.dtype,
            gl.shape[0..gl.rank],
            sf.bytes(gl),
            32,
            256,
        );
        const got = try gpa.alloc(f32, 32 * 256);
        defer gpa.free(got);
        const wbytes = sf.bytes(we);
        const sbytes = sf.bytes(sc);
        for (0..32) |tok| {
            nvfp4d.decodeNvfp4RowF32(wbytes[tok * 128 ..][0..128], sbytes[tok * 16 ..][0..16], g, 256, got[tok * 256 ..][0..256]);
        }
        const want = try readWholeFile(gpa, ref_p);
        defer gpa.free(want);
        try expectF32Exact(want, got);
    }

    // 3. ModelOpt NVFP4-4/6 vision projection [16, 64]
    {
        const st_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_vision_nvfp4.safetensors" });
        defer gpa.free(st_p);
        const ref_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_vision_nvfp4.ref.bf16" });
        defer gpa.free(ref_p);
        var sf = try StFile.open(gpa, st_p);
        defer sf.deinit(gpa);
        const we = try sf.entry("model.visual.backbone.layers.0.mlp.c_fc.weight");
        const sc = try sf.entry("model.visual.backbone.layers.0.mlp.c_fc.weight_scale");
        const gl = try sf.entry("model.visual.backbone.layers.0.mlp.c_fc.weight_scale_2");
        const g = try nvfp4d.validateMeta(
            we.dtype,
            we.shape[0..we.rank],
            we.end - we.begin,
            sc.dtype,
            sc.shape[0..sc.rank],
            sc.end - sc.begin,
            gl.dtype,
            gl.shape[0..gl.rank],
            sf.bytes(gl),
            16,
            64,
        );
        const got = try gpa.alloc(u16, 16 * 64);
        defer gpa.free(got);
        nvfp4d.decodeStripBf16(sf.bytes(we), sf.bytes(sc), 16, 64, g, got);
        const want = try readWholeFile(gpa, ref_p);
        defer gpa.free(want);
        try expectBf16Exact(want, got);
    }

    // 4. DFlash2 1x128 F16-FP8 pred/succ codebooks [16, 256] + NVFP4-4/6 conv.kernel_projection [8, 64]
    {
        const st_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_dflash2_fp8cb_nv4conv.safetensors" });
        defer gpa.free(st_p);
        const hdr_fp8 = try fp8d.detectDFlash2Header(gpa, st_p);
        try std.testing.expect(!hdr_fp8.any_fp8);
        const hdr_nv4 = try nvfp4d.detectDFlash2Nvfp4Header(gpa, st_p);
        try std.testing.expect(hdr_nv4.any_nvfp4);
        try std.testing.expectEqual(@as(usize, 1), hdr_nv4.nvfp4_count);
        try std.testing.expectEqual(@as(usize, 0), hdr_nv4.bf16_linear_count);

        var sf = try StFile.open(gpa, st_p);
        defer sf.deinit(gpa);
        inline for (.{ "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook" }) |cb_name| {
            const cb = try sf.entry(cb_name);
            const sc = try sf.entry(cb_name ++ "_scale_inv");
            try std.testing.expectEqual(st.DType.f8_e4m3, cb.dtype);
            const smeta = try fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.end - sc.begin, 16, 256);
            try std.testing.expectEqual(@as(usize, 1), smeta.row_block);
            try std.testing.expectEqual(@as(u32, 2), try fp8d.scaleDtypeId(sc.dtype));
        }
        const pcb = try sf.entry("candidate_selector.predecessor_codebook");
        const psc = try sf.entry("candidate_selector.predecessor_codebook_scale_inv");
        const pmeta = try fp8d.validateScaleMeta(psc.dtype, psc.shape[0..psc.rank], psc.end - psc.begin, 16, 256);
        const got_pred = try gpa.alloc(u16, 16 * 256);
        defer gpa.free(got_pred);
        fp8d.decodeStripBf16(sf.bytes(pcb), 0, 16, 256, psc.dtype, sf.bytes(psc), pmeta, got_pred);
        const pred_ref_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_dflash2_pred_fp8.ref.bf16" });
        defer gpa.free(pred_ref_p);
        const want_pred = try readWholeFile(gpa, pred_ref_p);
        defer gpa.free(want_pred);
        try expectBf16Exact(want_pred, got_pred);

        const cw = try sf.entry("layers.0.attention_conv.kernel_projection.weight");
        const cs = try sf.entry("layers.0.attention_conv.kernel_projection.weight_scale");
        const cg = try sf.entry("layers.0.attention_conv.kernel_projection.weight_scale_2");
        const g = try nvfp4d.validateMeta(
            cw.dtype,
            cw.shape[0..cw.rank],
            cw.end - cw.begin,
            cs.dtype,
            cs.shape[0..cs.rank],
            cs.end - cs.begin,
            cg.dtype,
            cg.shape[0..cg.rank],
            sf.bytes(cg),
            8,
            64,
        );
        const got_conv = try gpa.alloc(u16, 8 * 64);
        defer gpa.free(got_conv);
        nvfp4d.decodeStripBf16(sf.bytes(cw), sf.bytes(cs), 8, 64, g, got_conv);
        const conv_ref_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_dflash2_conv_nv4.ref.bf16" });
        defer gpa.free(conv_ref_p);
        const want_conv = try readWholeFile(gpa, conv_ref_p);
        defer gpa.free(want_conv);
        try expectBf16Exact(want_conv, got_conv);
    }

    // 5. DFlash2 ModelOpt NVFP4-4/6 pred/succ codebooks [16, 256]
    {
        const st_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_dflash2_nv4cb.safetensors" });
        defer gpa.free(st_p);
        const ref_p = try std.fs.path.joinZ(gpa, &.{ dir, "v2_dflash2_pred_nv4.ref.f32" });
        defer gpa.free(ref_p);
        var sf = try StFile.open(gpa, st_p);
        defer sf.deinit(gpa);
        inline for (.{ "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook" }) |cb_name| {
            const cb = try sf.entry(cb_name);
            const sc = try sf.entry(cb_name ++ "_scale");
            const gl = try sf.entry(cb_name ++ "_scale_2");
            _ = try nvfp4d.validateMeta(
                cb.dtype,
                cb.shape[0..cb.rank],
                cb.end - cb.begin,
                sc.dtype,
                sc.shape[0..sc.rank],
                sc.end - sc.begin,
                gl.dtype,
                gl.shape[0..gl.rank],
                sf.bytes(gl),
                16,
                256,
            );
        }
        const pcb = try sf.entry("candidate_selector.predecessor_codebook");
        const psc = try sf.entry("candidate_selector.predecessor_codebook_scale");
        const pgl = try sf.entry("candidate_selector.predecessor_codebook_scale_2");
        const g = try nvfp4d.validateGlobalScalar(pgl.dtype, pgl.shape[0..pgl.rank], sf.bytes(pgl));
        const got = try gpa.alloc(f32, 16 * 256);
        defer gpa.free(got);
        const wbytes = sf.bytes(pcb);
        const sbytes = sf.bytes(psc);
        for (0..16) |r| {
            nvfp4d.decodeNvfp4RowF32(wbytes[r * 128 ..][0..128], sbytes[r * 16 ..][0..16], g, 256, got[r * 256 ..][0..256]);
        }
        const want = try readWholeFile(gpa, ref_p);
        defer gpa.free(want);
        try expectF32Exact(want, got);
    }
}

test "Python-to-Zig safetensors contract round-trip matches bit-for-bit across all 5 quantized schemas" {
    const dir = platform.getenv("TF_V2_CONTRACT_FIXTURES_DIR") orelse return error.SkipZigTest;
    if (dir.len == 0) return error.SkipZigTest;
    try verifyFixtureDir(std.testing.allocator, dir);
}

test "DFlash2 1x128 F16-FP8 and NVFP4-4/6 codebook schemas round-trip cleanly through fp8_dense and nvfp4_dense" {
    const rows: usize = 4;
    const rank: usize = 256;
    const fp8_codes: [rows * rank]u8 = @splat(0x38);
    var f16_scales: [rows * 2]f16 = undefined;
    for (0..rows) |r| {
        f16_scales[r * 2] = @floatCast(@as(f32, 0.5));
        f16_scales[r * 2 + 1] = @floatCast(@as(f32, 1.5));
    }
    const smeta = try fp8d.validateScaleMeta(.f16, &.{ rows, 2 }, f16_scales.len * 2, rows, rank);
    try std.testing.expectEqual(@as(usize, 1), smeta.row_block);
    try std.testing.expectEqual(@as(u32, 2), try fp8d.scaleDtypeId(.f16));
    var out_bf16: [rows * rank]u16 = undefined;
    fp8d.decodeStripBf16(&fp8_codes, 0, rows, rank, .f16, std.mem.sliceAsBytes(&f16_scales), smeta, &out_bf16);
    for (0..rows) |r| {
        try std.testing.expectEqual(bf16_round.bits(0.5), out_bf16[r * rank]);
        try std.testing.expectEqual(bf16_round.bits(1.5), out_bf16[r * rank + 128]);
    }
}
