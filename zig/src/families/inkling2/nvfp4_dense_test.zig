//! Host unit tests for ModelOpt NVFP4 strip decode parity, Q4/Q8 packing, selection policy, and header detection.
const std = @import("std");
const platform = @import("sys");
const bf16_round = @import("bf16_round");
const core = @import("core");
const nvfp4 = core.quant.nvfp4;
const st = core.safetensors;
const plan = @import("dflash2_plan.zig");
const q8_pack = @import("q8_pack.zig");
const fp8d = @import("fp8_dense.zig");
const nvfp4d = @import("nvfp4_dense.zig");

fn refNvfp4Bf16(a: std.mem.Allocator, codes: []const u8, scales: []const u8, global: f32, n: usize, k: usize, out: []u16) !void {
    const tmp = try a.alloc(f64, n * k);
    defer a.free(tmp);
    const g = [_]f32{global};
    try nvfp4.reference(.{
        .weight = .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 2, 1, 1, 1 }, .bytes = codes },
        .scale = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k / nvfp4.group, 1, 1, 1 }, .bytes = scales },
        .global = &g,
    }, tmp);
    for (tmp, out) |v, *o| o.* = bf16_round.bits(@floatCast(v));
}

fn readAllFd(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    var done: usize = 0;
    while (done < dest.len) {
        const n = platform.c.pread(fd, dest.ptr + done, dest.len - done, @intCast(at + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

test "e2m1_f64 table matches core/quant/nvfp4.e2m1 across all 16 nibble codes" {
    for (0..16) |i| {
        const nib: u8 = @intCast(i);
        try std.testing.expectEqual(nvfp4.e2m1(nib), nvfp4d.e2m1_f64[nib]);
    }
}

test "decodeStripBf16 matches core/quant/nvfp4.reference bit for bit across strips and subnormal scales" {
    const a = std.testing.allocator;
    const n: usize = 195;
    const k: usize = 160;
    const ng = k / nvfp4.group;
    const codes = try a.alloc(u8, n * (k / 2));
    defer a.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate(i *% 73 +% 29);
    const scales = try a.alloc(u8, n * ng);
    defer a.free(scales);
    for (scales, 0..) |*s, i| {
        const raw: u8 = @truncate((i *% 37 +% 1) & 0x7F);
        s.* = if (raw == 0x7F) 0x7E else raw;
    }
    const ref_bf16 = try a.alloc(u16, n * k);
    defer a.free(ref_bf16);
    const got_bf16 = try a.alloc(u16, n * k);
    defer a.free(got_bf16);
    for ([_]f32{ 0.00018310547, 0.25, 1.375, 0.0000123456 }) |global| {
        try refNvfp4Bf16(a, codes, scales, global, n, k, ref_bf16);
        var r0: usize = 0;
        while (r0 < n) {
            const rows = @min(128, n - r0);
            nvfp4d.decodeStripBf16(
                codes[r0 * (k / 2) ..][0 .. rows * (k / 2)],
                scales[r0 * ng ..][0 .. rows * ng],
                rows,
                k,
                global,
                got_bf16[r0 * k ..][0 .. rows * k],
            );
            r0 += rows;
        }
        try std.testing.expectEqualSlices(u16, ref_bf16, got_bf16);
    }
}

test "validateMeta accepts F32 [] and [1] global scalars and rejects malformed NVFP4 metadata" {
    const g_ok = [_]f32{0.0025};
    const g_zero = [_]f32{0.0};
    const g_neg = [_]f32{-0.5};
    const g_nan = [_]f32{std.math.nan(f32)};
    try std.testing.expectEqual(
        g_ok[0],
        try nvfp4d.validateMeta(.u8, &.{ 64, 64 }, 64 * 64, .f8_e4m3, &.{ 64, 8 }, 64 * 8, .f32, &.{}, std.mem.sliceAsBytes(&g_ok), 64, 128),
    );
    try std.testing.expectEqual(
        g_ok[0],
        try nvfp4d.validateMeta(.u8, &.{ 64, 64 }, 64 * 64, .f8_e4m3, &.{ 64, 8 }, 64 * 8, .f32, &.{1}, std.mem.sliceAsBytes(&g_ok), 64, 128),
    );
    try std.testing.expectError(error.UnexpectedTensor, nvfp4d.validateMeta(.bf16, &.{ 64, 64 }, 64 * 64, .f8_e4m3, &.{ 64, 8 }, 64 * 8, .f32, &.{1}, std.mem.sliceAsBytes(&g_ok), 64, 128));
    try std.testing.expectError(error.UnexpectedTensor, nvfp4d.validateMeta(.u8, &.{ 64, 64 }, 64 * 64, .u8, &.{ 64, 8 }, 64 * 8, .f32, &.{1}, std.mem.sliceAsBytes(&g_ok), 64, 128));
    try std.testing.expectError(error.UnexpectedTensor, nvfp4d.validateMeta(.u8, &.{ 64, 64 }, 64 * 64, .f8_e4m3, &.{ 64, 4 }, 64 * 4, .f32, &.{1}, std.mem.sliceAsBytes(&g_ok), 64, 128));
    try std.testing.expectError(error.UnexpectedTensor, nvfp4d.validateMeta(.u8, &.{ 64, 64 }, 64 * 64, .f8_e4m3, &.{ 64, 8 }, 64 * 8, .f32, &.{2}, std.mem.sliceAsBytes(&g_ok), 64, 128));
    try std.testing.expectError(error.UnexpectedTensor, nvfp4d.validateMeta(.u8, &.{ 64, 64 }, 64 * 64, .f8_e4m3, &.{ 64, 8 }, 64 * 8, .f32, &.{1}, std.mem.sliceAsBytes(&g_zero), 64, 128));
    try std.testing.expectError(error.UnexpectedTensor, nvfp4d.validateMeta(.u8, &.{ 64, 64 }, 64 * 64, .f8_e4m3, &.{ 64, 8 }, 64 * 8, .f32, &.{1}, std.mem.sliceAsBytes(&g_neg), 64, 128));
    try std.testing.expectError(error.UnexpectedTensor, nvfp4d.validateMeta(.u8, &.{ 64, 64 }, 64 * 64, .f8_e4m3, &.{ 64, 8 }, 64 * 8, .f32, &.{1}, std.mem.sliceAsBytes(&g_nan), 64, 128));
}

test "streaming NVFP4 strip decode into Q4 and Q8 tiles matches full nvfp4.reference bit for bit" {
    const a = std.testing.allocator;
    const n: usize = 160;
    const k: usize = 192;
    const tiles = n / 32;
    const ng4 = k / plan.q8_group;
    const ng16 = k / nvfp4.group;
    const codes = try a.alloc(u8, n * (k / 2));
    defer a.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate(i *% 61 +% 11);
    const scales = try a.alloc(u8, n * ng16);
    defer a.free(scales);
    for (scales, 0..) |*s, i| s.* = @intCast(0x20 + (i % 0x38));
    const global: f32 = 0.00125;

    const full_bf16 = try a.alloc(u16, n * k);
    defer a.free(full_bf16);
    try refNvfp4Bf16(a, codes, scales, global, n, k, full_bf16);

    const ref_w4 = try a.alloc(u32, tiles * ng4 * 256);
    defer a.free(ref_w4);
    const ref_sb4 = try a.alloc(u16, n * ng4 * 2);
    defer a.free(ref_sb4);
    const got_w4 = try a.alloc(u32, tiles * ng4 * 256);
    defer a.free(got_w4);
    const got_sb4 = try a.alloc(u16, n * ng4 * 2);
    defer a.free(got_sb4);

    const ref_w8 = try a.alloc(u32, tiles * 32 * (k / 4));
    defer a.free(ref_w8);
    const ref_sb8 = try a.alloc(u16, n * ng4 * 2);
    defer a.free(ref_sb8);
    const got_w8 = try a.alloc(u32, tiles * 32 * (k / 4));
    defer a.free(got_w8);
    const got_sb8 = try a.alloc(u16, n * ng4 * 2);
    defer a.free(got_sb8);

    const ts = try a.alloc(u16, 32 * k);
    defer a.free(ts);
    const tw4 = try a.alloc(u32, 32 * (k / 8));
    defer a.free(tw4);
    const tw8 = try a.alloc(u32, 32 * (k / 4));
    defer a.free(tw8);
    const tsc = try a.alloc(u16, 32 * ng4);
    defer a.free(tsc);
    const tb = try a.alloc(u16, 32 * ng4);
    defer a.free(tb);

    for (0..tiles) |tile| {
        plan.packTile4(full_bf16, n, n, k, tile, ts, tw4, tsc, tb, ref_w4[tile * ng4 * 256 ..][0 .. ng4 * 256], ref_sb4);
        try q8_pack.packTileReg8(full_bf16, n, n, k, tile, ts, tw8, tsc, tb, ref_w8, ref_sb8);
    }

    const strip_bf16 = try a.alloc(u16, 128 * k);
    defer a.free(strip_bf16);
    var r0: usize = 0;
    while (r0 < n) {
        const rows = @min(128, n - r0);
        nvfp4d.decodeStripBf16(codes[r0 * (k / 2) ..][0 .. rows * (k / 2)], scales[r0 * ng16 ..][0 .. rows * ng16], rows, k, global, strip_bf16[0 .. rows * k]);
        var dr: usize = 0;
        while (dr < rows) : (dr += 32) {
            const tile = (r0 + dr) / 32;
            const slice = strip_bf16[dr * k ..][0 .. 32 * k];
            nvfp4d.packTile4Rows(slice, 32, n, k, tile, ts, tw4, tsc, tb, got_w4[tile * ng4 * 256 ..][0 .. ng4 * 256], got_sb4);
            try q8_pack.packTileReg8Rows(slice, 32, n, k, tile, ts, tw8, tsc, tb, got_w8, got_sb8);
        }
        r0 += rows;
    }
    try std.testing.expectEqualSlices(u32, ref_w4, got_w4);
    try std.testing.expectEqualSlices(u16, ref_sb4, got_sb4);
    try std.testing.expectEqualSlices(u32, ref_w8, got_w8);
    try std.testing.expectEqualSlices(u16, ref_sb8, got_sb8);
}

test "selectDFlash2Bits defaults NVFP4 drafters to 4-bit and honors explicit Q4/Q8/BF16 overrides" {
    try std.testing.expectEqual(@as(?u8, 4), nvfp4d.selectDFlash2Bits(true, null, null));
    try std.testing.expectEqual(@as(?u8, 4), nvfp4d.selectDFlash2Bits(true, 1, null));
    try std.testing.expectEqual(@as(?u8, 4), nvfp4d.selectDFlash2Bits(true, 1, 1));
    try std.testing.expectEqual(@as(?u8, 8), nvfp4d.selectDFlash2Bits(true, null, 1));
    try std.testing.expectEqual(@as(?u8, 8), nvfp4d.selectDFlash2Bits(true, 0, 1));
    try std.testing.expectEqual(@as(?u8, null), nvfp4d.selectDFlash2Bits(true, 0, null));
    try std.testing.expectEqual(@as(?u8, null), nvfp4d.selectDFlash2Bits(true, 0, 0));
    try std.testing.expectEqual(@as(?u8, null), nvfp4d.selectDFlash2Bits(false, null, null));
    try std.testing.expectEqual(@as(?u8, null), nvfp4d.selectDFlash2Bits(false, 0, 0));
    try std.testing.expectEqual(@as(?u8, 8), nvfp4d.selectDFlash2Bits(false, null, 1));
    try std.testing.expectEqual(@as(?u8, 4), nvfp4d.selectDFlash2Bits(false, 1, null));
    try std.testing.expectEqual(@as(?u8, 4), nvfp4d.selectDFlash2Bits(false, 1, 1));
}

test "deferDFlash2Nvfp4 defers only NVFP4 quant linear weights and block scales" {
    try std.testing.expect(nvfp4d.deferDFlash2Nvfp4("fc.weight", 2));
    try std.testing.expect(nvfp4d.deferDFlash2Nvfp4("fc.weight_scale", 2));
    try std.testing.expect(!nvfp4d.deferDFlash2Nvfp4("fc.weight_scale_2", 1));
    try std.testing.expect(nvfp4d.deferDFlash2Nvfp4("layers.0.self_attn.q_proj.weight", 2));
    try std.testing.expect(nvfp4d.deferDFlash2Nvfp4("layers.0.self_attn.q_proj.weight_scale", 2));
    try std.testing.expect(nvfp4d.deferDFlash2Nvfp4("candidate_selector.hidden_projection.weight_scale", 2));
    try std.testing.expect(!nvfp4d.deferDFlash2Nvfp4("layers.0.attention_conv.kernel_projection.weight", 2));
    try std.testing.expect(!nvfp4d.deferDFlash2Nvfp4("candidate_selector.predecessor_codebook", 2));
    try std.testing.expect(!nvfp4d.deferDFlash2Nvfp4("norm.weight", 1));
}

test "detectDFlash2Nvfp4Header detects valid NVFP4, BF16, and rejects missing scales" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(tmp_dir);
    const ok_hdr =
        \\{"fc.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[0,32]},
        \\ "fc.weight_scale":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[32,36]},
        \\ "fc.weight_scale_2":{"dtype":"F32","shape":[1],"data_offsets":[36,40]},
        \\ "layers.0.attention_conv.kernel_projection.weight":{"dtype":"BF16","shape":[2,16],"data_offsets":[40,104]}}
    ;
    var ok_bytes: [8 + ok_hdr.len + 104]u8 = @splat(0);
    std.mem.writeInt(u64, ok_bytes[0..8], ok_hdr.len, .little);
    @memcpy(ok_bytes[8..][0..ok_hdr.len], ok_hdr);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "nvfp4_ok.safetensors", .data = &ok_bytes });
    const ok_path = try std.fmt.allocPrintSentinel(a, "{s}/nvfp4_ok.safetensors", .{tmp_dir}, 0);
    defer a.free(ok_path);
    const info = try nvfp4d.detectDFlash2Nvfp4Header(a, ok_path);
    try std.testing.expect(info.any_nvfp4 and info.all_quant_linears_nvfp4);
    try std.testing.expectEqual(@as(usize, 1), info.nvfp4_count);
    try std.testing.expectEqual(@as(usize, 0), info.bf16_linear_count);

    const bad_hdr =
        \\{"fc.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[0,32]}}
    ;
    var bad_bytes: [8 + bad_hdr.len + 32]u8 = @splat(0);
    std.mem.writeInt(u64, bad_bytes[0..8], bad_hdr.len, .little);
    @memcpy(bad_bytes[8..][0..bad_hdr.len], bad_hdr);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "nvfp4_bad.safetensors", .data = &bad_bytes });
    const bad_path = try std.fmt.allocPrintSentinel(a, "{s}/nvfp4_bad.safetensors", .{tmp_dir}, 0);
    defer a.free(bad_path);
    try std.testing.expectError(error.UnexpectedDFlash2Tensor, nvfp4d.detectDFlash2Nvfp4Header(a, bad_path));
}

test "detectDFlash2Nvfp4Header and strip decode verify real baked NVFP4 DFlash2 artifact when present" {
    const a = std.testing.allocator;
    const path: [:0]const u8 = @import("sys").getenv("TF_TEST_NVFP4_MODEL") orelse return error.SkipZigTest;
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return;
    defer _ = platform.c.close(fd);
    const info = try nvfp4d.detectDFlash2Nvfp4Header(a, path);
    try std.testing.expect(info.any_nvfp4 and info.all_quant_linears_nvfp4);
    try std.testing.expectEqual(@as(usize, 37), info.nvfp4_count);
    try std.testing.expectEqual(@as(usize, 0), info.bf16_linear_count);

    var head: [8]u8 = undefined;
    try readAllFd(fd, &head, 0);
    const header_len: usize = @intCast(std.mem.readInt(u64, &head, .little));
    const data_start = 8 + header_len;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const entries = try fp8d.parseHeaderFd(arena.allocator(), path, null);
    const we = entries.get("candidate_selector.hidden_projection.weight").?;
    const se = entries.get("candidate_selector.hidden_projection.weight_scale").?;
    const ge = entries.get("candidate_selector.hidden_projection.weight_scale_2").?;
    const n: usize = 256;
    const k: usize = 2304;
    const codes = try a.alloc(u8, we.end - we.begin);
    defer a.free(codes);
    const scales = try a.alloc(u8, se.end - se.begin);
    defer a.free(scales);
    var g_raw: [4]u8 = undefined;
    try readAllFd(fd, codes, data_start + we.begin);
    try readAllFd(fd, scales, data_start + se.begin);
    try readAllFd(fd, &g_raw, data_start + ge.begin);
    const global = try nvfp4d.validateMeta(we.dtype, we.shape[0..we.rank], codes.len, se.dtype, se.shape[0..se.rank], scales.len, ge.dtype, ge.shape[0..ge.rank], &g_raw, n, k);
    const ref_bf16 = try a.alloc(u16, n * k);
    defer a.free(ref_bf16);
    const got_bf16 = try a.alloc(u16, n * k);
    defer a.free(got_bf16);
    try refNvfp4Bf16(a, codes, scales, global, n, k, ref_bf16);
    const ng = k / nvfp4.group;
    for ([_]usize{ 0, 128 }) |r0| {
        nvfp4d.decodeStripBf16(codes[r0 * (k / 2) ..][0 .. 128 * (k / 2)], scales[r0 * ng ..][0 .. 128 * ng], 128, k, global, got_bf16[r0 * k ..][0 .. 128 * k]);
    }
    try std.testing.expectEqualSlices(u16, ref_bf16, got_bf16);
}

fn writeSafetensors(a: std.mem.Allocator, dir: std.Io.Dir, name: []const u8, hdr: []const u8, payload: []const u8) !void {
    const buf = try a.alloc(u8, 8 + hdr.len + payload.len);
    defer a.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    @memcpy(buf[8 + hdr.len ..], payload);
    try dir.writeFile(std.testing.io, .{ .sub_path = name, .data = buf });
}

test "detectTargetFormat auto-detects BF16, Block-FP8, ModelOpt NVFP4, and EXL3 embed tables" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(tmp_dir);
    const cases = [_]struct { name: []const u8, hdr: []const u8, data_len: usize, want: fp8d.EmbedFormat }{
        .{ .name = "emb_bf16.safetensors", .hdr = "{\"model.llm.embed.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}", .data_len = 16, .want = .bf16 },
        .{ .name = "emb_fp8.safetensors", .hdr = "{\"model.llm.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[0,8]}}", .data_len = 8, .want = .fp8 },
        .{ .name = "emb_nv4.safetensors", .hdr = "{\"model.llm.embed.weight\":{\"dtype\":\"U8\",\"shape\":[2,8],\"data_offsets\":[0,16]}}", .data_len = 16, .want = .nvfp4 },
        .{ .name = "emb_exl3.safetensors", .hdr = "{\"model.llm.embed.trellis\":{\"dtype\":\"I16\",\"shape\":[1,8,64],\"data_offsets\":[0,1024]}}", .data_len = 1024, .want = .exl3 },
    };
    for (cases) |tc| {
        const path = try std.fs.path.joinZ(a, &.{ tmp_dir, tc.name });
        defer a.free(path);
        const zeros = try a.alloc(u8, tc.data_len);
        defer a.free(zeros);
        @memset(zeros, 0);
        try writeSafetensors(a, tmp.dir, tc.name, tc.hdr, zeros);
        const fmt = try fp8d.detectTargetFormat(a, &.{path});
        try std.testing.expectEqual(tc.want, fmt.embed_format);
        try std.testing.expectEqual(tc.want == .fp8, fmt.fp8_embed);
    }
}

test "detectDFlash2Nvfp4Header auto-detects NVFP4 conv.kernel_projection weights" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(tmp_dir);
    const hdr =
        \\{"layers.0.attention_conv.kernel_projection.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[0,32]},
        \\ "layers.0.attention_conv.kernel_projection.weight_scale":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[32,36]},
        \\ "layers.0.attention_conv.kernel_projection.weight_scale_2":{"dtype":"F32","shape":[1],"data_offsets":[36,40]},
        \\ "layers.0.mlp_conv.kernel_projection.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[40,72]},
        \\ "layers.0.mlp_conv.kernel_projection.weight_scale":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[72,76]},
        \\ "layers.0.mlp_conv.kernel_projection.weight_scale_2":{"dtype":"F32","shape":[1],"data_offsets":[76,80]}}
    ;
    var payload: [80]u8 = @splat(0);
    const g: f32 = 1.0;
    @memcpy(payload[36..40], std.mem.asBytes(&g));
    @memcpy(payload[76..80], std.mem.asBytes(&g));
    try writeSafetensors(a, tmp.dir, "conv_nv4.safetensors", hdr, &payload);
    const path = try std.fs.path.joinZ(a, &.{ tmp_dir, "conv_nv4.safetensors" });
    defer a.free(path);
    const info = try nvfp4d.detectDFlash2Nvfp4Header(a, path);
    try std.testing.expect(info.any_nvfp4);
    try std.testing.expectEqual(@as(usize, 2), info.nvfp4_count);
}

test "decodeExl3EmbedRowF32 matches core exl3_format.unpack plus 128-point FWHT for mcg K=4 and mul1 K=3" {
    const exl3 = core.exl3_format;
    const a = std.testing.allocator;
    const vocab: usize = 32;
    const hidden: usize = 256;
    var svh: [hidden]f16 = undefined;
    for (&svh, 0..) |*s, i| s.* = @floatCast(if (i % 2 == 0) @as(f32, 0.75) else @as(f32, -1.25));
    var suh: [vocab]f16 = undefined;
    for (&suh, 0..) |*s, i| s.* = @floatCast(@as(f32, 0.5) + 0.03 * @as(f32, @floatFromInt(i)));

    for ([_]struct { halves: u16, cb: exl3.Codebook }{
        .{ .halves = 8, .cb = .mcg },
        .{ .halves = 6, .cb = .mul1 },
    }) |cfg| {
        const w = exl3.Width{ .halves = cfg.halves };
        const words = w.tileWords();
        const trellis = try a.alloc(i16, (vocab / 16) * (hidden / 16) * words);
        defer a.free(trellis);
        for (trellis, 0..) |*t, i| {
            const u: u16 = @truncate((i *% 2654435761) ^ (i >> 3));
            t.* = @bitCast(u);
        }
        const meta = try nvfp4d.validateExl3EmbedMeta(.i16, &.{ vocab / 16, hidden / 16, words }, trellis.len * 2, .f16, &.{hidden}, svh.len * 2, .f16, &.{vocab}, suh.len * 2, vocab, hidden, cfg.cb);
        try std.testing.expectEqual(@as(u32, cfg.halves), meta.halves);

        const full = try a.alloc(f16, vocab * hidden);
        defer a.free(full);
        exl3.unpack(w, cfg.cb, trellis, vocab / 16, hidden / 16, full);

        for ([_]usize{ 0, 7, 15, 16, 23, 31 }) |tok| {
            var got: [hidden]f32 = undefined;
            nvfp4d.decodeExl3EmbedRowF32(w, cfg.cb, trellis, hidden, &svh, suh[tok], tok, &got);
            var want: [hidden]f32 = undefined;
            for (0..hidden) |d| want[d] = @floatCast(full[tok * hidden + d]);
            var b: usize = 0;
            while (b < hidden) : (b += 128) {
                var step: usize = 1;
                while (step < 128) : (step <<= 1) {
                    var i: usize = 0;
                    while (i < 128) : (i += step * 2) {
                        for (0..step) |j| {
                            const u = want[b + i + j];
                            const v = want[b + i + j + step];
                            want[b + i + j] = u + v;
                            want[b + i + j + step] = u - v;
                        }
                    }
                }
                for (0..128) |j| want[b + j] = (want[b + j] * 0.08838834764831845) * @as(f32, @floatCast(svh[b + j])) * @as(f32, @floatCast(suh[tok]));
            }
            for (got, want) |g, e| try std.testing.expectApproxEqAbs(e, g, 1e-6);
        }
    }
}

test "decodeNvfp4RowF32 matches decodeStripBf16 round-trip across codebook and embed row shapes" {
    const k: usize = 256;
    var codes: [k / 2]u8 = undefined;
    for (&codes, 0..) |*c, i| c.* = @truncate((i * 37) ^ 0x5A);
    var scales: [k / 16]u8 = undefined;
    for (&scales, 0..) |*s, i| s.* = if (i % 2 == 0) 0x38 else 0x40;
    const global: f32 = 0.125;
    var row_f32: [k]f32 = undefined;
    var row_bf16: [k]u16 = undefined;
    nvfp4d.decodeNvfp4RowF32(&codes, &scales, global, k, &row_f32);
    nvfp4d.decodeStripBf16(&codes, &scales, 1, k, global, &row_bf16);
    for (row_f32, row_bf16) |v, b| try std.testing.expectEqual(b, @import("bf16_round").bits(v));
}
