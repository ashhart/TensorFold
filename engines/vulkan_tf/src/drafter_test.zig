//! drafter.zig's tests: kernels validate, quantizers round-trip, chain selection, QK4 tiers.
const drafter = @import("drafter.zig");
const std = @import("std");
const os = @import("os.zig");
const spv = @import("spv.zig");
const st = @import("safetensors.zig");
const kpack = @import("kernels_pack.zig");
const pcache = @import("pack_cache.zig");
const quantizeTensorToQ4G64 = drafter.quantizeTensorToQ4G64;
const quantizeTensorToQk4 = drafter.quantizeTensorToQk4;
const buildDflashAttn = drafter.buildDflashAttn;
const buildDflashSelectorProj = drafter.buildDflashSelectorProj;
const buildDflashTopk16Span = drafter.buildDflashTopk16Span;
const buildDflashTopk16Merge = drafter.buildDflashTopk16Merge;
const buildDflashBf16RowToF16Safe = drafter.buildDflashBf16RowToF16Safe;
const buildDflashGatherTaps = drafter.buildDflashGatherTaps;
const buildDflashDynConv = drafter.buildDflashDynConv;
const buildDflashDynConvAddRms = drafter.buildDflashDynConvAddRms;
const buildDflashQkRopeStore = drafter.buildDflashQkRopeStore;
const Pipeline = drafter.Pipeline;
const topk_k = drafter.topk_k;
const DFlashConfig = drafter.DFlashConfig;
const buildDflashBf16ToF32 = drafter.buildDflashBf16ToF32;
const CacheWriteState = drafter.CacheWriteState;
const computeDflashFingerprint = drafter.computeDflashFingerprint;
const dflashCachePath = drafter.dflashCachePath;
const useM16V4 = drafter.useM16V4;
const DrafterQk4Tier = drafter.DrafterQk4Tier;
const DrafterQk4Caps = drafter.DrafterQk4Caps;
const selectDrafterQk4Tier = drafter.selectDrafterQk4Tier;
const DFlashDrafter = drafter.DFlashDrafter;
const bf16ToF32 = drafter.bf16ToF32;
const f32ToBf16 = drafter.f32ToBf16;

test "dflash2 spirv kernels validate and q4/qk4 quantizers roundtrip" {
    const a = std.testing.allocator;

    const k0a = try buildDflashBf16ToF32(a);
    defer a.free(k0a);
    try spv.validateModule(k0a);

    const k0b = try buildDflashBf16RowToF16Safe(a);
    defer a.free(k0b);
    try spv.validateModule(k0b);

    const k1 = try buildDflashGatherTaps(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildDflashDynConv(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildDflashDynConvAddRms(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try buildDflashQkRopeStore(a);
    defer a.free(k4);
    try spv.validateModule(k4);

    const k5 = try buildDflashAttn(a);
    defer a.free(k5);
    try spv.validateModule(k5);

    const k6 = try buildDflashSelectorProj(a);
    defer a.free(k6);
    try spv.validateModule(k6);

    const k7 = try buildDflashTopk16Span(a);
    defer a.free(k7);
    try spv.validateModule(k7);

    const k8 = try buildDflashTopk16Merge(a);
    defer a.free(k8);
    try spv.validateModule(k8);

    // Quantize synthetic F32 weights to Q4_g64 and verify bounded reconstruction error.
    var raw: [4 * 256]f32 = undefined;
    for (&raw, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 64)) - 32)) * 0.05;
    }
    const tensor = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&raw),
        .dtype = .f32,
        .shape = .{ 4, 256, 0, 0, 0, 0 },
        .rank = 2,
    };
    const q = try quantizeTensorToQ4G64(a, tensor, 4, 256);
    defer {
        a.free(q.words);
        a.free(q.scales);
        a.free(q.biases);
    }
    const sc = bf16ToF32(q.scales[0]);
    const bi = bf16ToF32(q.biases[0]);
    for (0..64) |col| {
        const nib: u32 = (q.words[col / 8] >> @intCast((col % 8) * 4)) & 0xF;
        const recon = @as(f32, @floatFromInt(nib)) * sc + bi;
        try std.testing.expect(@abs(recon - raw[col]) <= 0.12);
    }

    // Quantize synthetic F32 weights to 144-byte QK4_256 tiles and verify header + payload roundtrip.
    const qk4 = try quantizeTensorToQk4(a, tensor, 4, 256);
    defer a.free(qk4);
    try std.testing.expectEqual(@as(usize, 4 * 144), qk4.len);
    for (0..4) |sub| {
        const hdr = std.mem.readInt(u32, qk4[sub * 4 ..][0..4], .little);
        const h_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const h_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        for (0..64) |j| {
            const pay_off = 16 + (sub * 8 + j / 8) * 4;
            const word = std.mem.readInt(u32, qk4[pay_off..][0..4], .little);
            const nib: u32 = (word >> @intCast((j % 8) * 4)) & 0xF;
            const recon = @as(f32, @floatFromInt(nib)) * h_sc + h_bi;
            try std.testing.expect(@abs(recon - raw[sub * 64 + j]) <= 0.12);
        }
    }
}

test "dflash2 bilinear chain selector maximizes expected accepted prefix" {
    var d: DFlashDrafter = undefined;
    d.c = .{ .selector_rank = 2, .block_size = 3 };
    var pred = [_]u16{
        f32ToBf16(1.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(1.0),
        f32ToBf16(1.0), f32ToBf16(0.0),
    };
    var succ = [_]u16{
        f32ToBf16(0.0), f32ToBf16(0.0),
        f32ToBf16(1.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(1.0),
    };
    d.pred_codebook = &pred;
    d.succ_codebook = &succ;
    d.cand_tokens = @splat(0);
    d.cand_unary = @splat(-std.math.inf(f32));
    d.cand_proj = @splat(0.0);

    // Depth 0: token 0 has slightly higher unary (1.0 vs 0.9), but edge(root=0 -> 1) = +6.0.
    d.cand_tokens[0] = 0;
    d.cand_unary[0] = 1.0;
    d.cand_tokens[1] = 1;
    d.cand_unary[1] = 0.9;
    d.cand_proj[0] = 6.0;
    d.cand_proj[1] = 6.0;

    // Depth 1: edge(1 -> 2) = +6.0 lifts token 2 over token 0.
    d.cand_tokens[topk_k + 0] = 0;
    d.cand_unary[topk_k + 0] = 1.0;
    d.cand_tokens[topk_k + 1] = 2;
    d.cand_unary[topk_k + 1] = 0.9;
    d.cand_proj[2] = 6.0;
    d.cand_proj[3] = 6.0;

    var chosen: [2]u32 = .{ 0, 0 };
    d.selectBestChain(0, 2, 1.2, 0.7, &chosen);
    try std.testing.expectEqual(@as(u32, 1), chosen[0]);
    try std.testing.expectEqual(@as(u32, 2), chosen[1]);
}

test "dflash2 vktf pack cache fingerprint, path, and qk4 roundtrip" {
    const c_rm = struct {
        extern "c" fn remove(path: [*:0]const u8) c_int;
    };
    const a = std.testing.allocator;
    const cfg0 = DFlashConfig{};
    var cfg1 = DFlashConfig{};
    cfg1.hidden_size = 4096;

    const shard_a: [64]u8 = @splat(0);
    const shard_b: [128]u8 = @splat(0);
    const maps0 = [_][]const u8{&shard_a};
    const maps1 = [_][]const u8{&shard_b};

    const fp0 = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_a", cfg0, &maps0);
    const fp0_repeat = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_a", cfg0, &maps0);
    const fp_dir = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_b", cfg0, &maps0);
    const fp_cfg = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_a", cfg1, &maps0);
    const fp_sz = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_a", cfg0, &maps1);

    try std.testing.expectEqual(fp0, fp0_repeat);
    try std.testing.expect(fp0 != fp_dir);
    try std.testing.expect(fp0 != fp_cfg);
    try std.testing.expect(fp0 != fp_sz);

    const cache_path = try dflashCachePath(a, fp0);
    defer a.free(cache_path);
    var exp_buf: [40]u8 = undefined;
    const exp_name = try std.fmt.bufPrint(&exp_buf, "dflash_{x:0>16}.vktf", .{fp0});
    try std.testing.expect(std.mem.endsWith(u8, cache_path, exp_name));

    var raw: [4 * 256]f32 = undefined;
    for (&raw, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 64)) - 32)) * 0.05;
    const tensor = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&raw),
        .dtype = .f32,
        .shape = .{ 4, 256, 0, 0, 0, 0 },
        .rank = 2,
    };
    const qk4 = try quantizeTensorToQk4(a, tensor, 4, 256);
    defer a.free(qk4);

    const tmp_vktf = "/tmp/vktf_dflash_cache_test.vktf";
    defer _ = c_rm.remove(tmp_vktf);

    var writer = pcache.Writer.init(a);
    defer writer.deinit();
    var ws = CacheWriteState{ .writer = &writer, .enabled = true };
    ws.recordBytes("fc", 4, 256, qk4);
    ws.recordBytes("layers.0.self_attn.q_proj", 4, 256, qk4);
    try writer.saveToPath(tmp_vktf, fp0);

    const mapped = try os.mapFile(a, tmp_vktf);
    defer os.unmapFile(mapped);
    const parsed = try pcache.validateMapped(mapped, fp0);
    try std.testing.expectEqual(@as(u32, 2), parsed.hdr.num_entries);
    try std.testing.expectEqualStrings("fc", parsed.entries[0].nameSlice());
    try std.testing.expectEqualStrings("layers.0.self_attn.q_proj", parsed.entries[1].nameSlice());

    const base: usize = @intCast(parsed.hdr.data_offset);
    const s0 = mapped[base + @as(usize, @intCast(parsed.entries[0].data_off)) ..][0..qk4.len];
    const s1 = mapped[base + @as(usize, @intCast(parsed.entries[1].data_off)) ..][0..qk4.len];
    try std.testing.expectEqualSlices(u8, qk4, s0);
    try std.testing.expectEqualSlices(u8, qk4, s1);
    try std.testing.expectError(error.InvalidHeader, pcache.validateMapped(mapped, fp0 ^ 1));
}

test "dflash2 split-k policy matches buffer and projection bounds" {
    var d: DFlashDrafter = undefined;
    d.p_splitk_reduce = null;
    d.splitk_buf = .{};
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(16, 5120, 5120));

    d.p_splitk_reduce = Pipeline{};
    d.splitk_buf.len = 0;
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(16, 5120, 5120));

    d.splitk_buf.len = 8 * 1024 * 1024;
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(16, 5120, 25600));
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(16, 4096, 5120));
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(16, 1024, 5120));
    try std.testing.expectEqual(@as(u32, 2), d.chooseSplitK(16, 17408, 5120));
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(16, 5120, 17408));
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(15, 98304, 5120));
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(15, 288, 5120));
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(16, 5120, 1024));

    d.splitk_buf.len = 16 * 5120 * 2 * 4;
    try std.testing.expectEqual(@as(u32, 2), d.chooseSplitK(16, 5120, 5120));
    d.splitk_buf.len = 16 * 5120 * 4;
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(16, 5120, 5120));
}

test "dflash2 qk4 m16 v4 toggle and dispatch selection tiers" {
    try std.testing.expect(useM16V4(null, true));
    try std.testing.expect(useM16V4("1", true));
    try std.testing.expect(!useM16V4("0", true));
    try std.testing.expect(!useM16V4(" 0 ", true));
    try std.testing.expect(!useM16V4(null, false));
    try std.testing.expect(!useM16V4("1", false));

    const full = DrafterQk4Caps{
        .has_m16 = true,
        .has_m16_v4 = true,
        .has_m64 = true,
        .use_m16_v4 = true,
    };
    try std.testing.expectEqual(DrafterQk4Tier.gemv, selectDrafterQk4Tier(1, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16_v4, selectDrafterQk4Tier(2, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16_v4, selectDrafterQk4Tier(8, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16_v4, selectDrafterQk4Tier(16, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(48, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(128, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(512, full));

    var disabled = full;
    disabled.use_m16_v4 = false;
    try std.testing.expectEqual(DrafterQk4Tier.gemv, selectDrafterQk4Tier(1, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, selectDrafterQk4Tier(2, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, selectDrafterQk4Tier(8, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, selectDrafterQk4Tier(16, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(48, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(128, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(512, disabled));

    const no_wmma = DrafterQk4Caps{};
    try std.testing.expectEqual(DrafterQk4Tier.gemv, selectDrafterQk4Tier(1, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(2, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(16, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(48, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(128, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(512, no_wmma));

    var d: DFlashDrafter = undefined;
    var p_m16 = Pipeline{ .wave32 = true };
    p_m16.name[0] = 'b';
    var p_m16_v4 = Pipeline{ .wave32 = true };
    p_m16_v4.name[0] = 'v';
    d.p_gemm_wmma_qk4 = Pipeline{ .wave32 = true };
    d.p_gemm_wmma_qk4_m16 = p_m16;
    d.p_gemm_wmma_qk4_m16_v4 = p_m16_v4;
    d.use_m16_v4 = true;

    try std.testing.expectEqual(@as(u8, 'v'), d.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16_v4, d.selectQk4Tier(16));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, d.selectQk4Tier(48));

    d.use_m16_v4 = false;
    try std.testing.expectEqual(@as(u8, 'b'), d.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, d.selectQk4Tier(16));

    d.use_m16_v4 = true;
    d.p_gemm_wmma_qk4_m16_v4 = null;
    try std.testing.expectEqual(@as(u8, 'b'), d.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, d.selectQk4Tier(16));

    const a = std.testing.allocator;
    const spv_m16_v4 = try kpack.buildGemmWmmaQk4M16V4(a);
    defer a.free(spv_m16_v4);
    try spv.validateModule(spv_m16_v4);
}
