//! model.zig's tests: QK4 dispatch tiers and the forward's buffer plans.
const model = @import("model.zig");
const std = @import("std");
const spv = @import("spv.zig");
const kpack = @import("kernels_pack.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const tfq5 = @import("tfq5.zig");
const ktfq5 = @import("kernels_tfq5.zig");
const kergo = @import("kernels_ergo.zig");
const ergo = @import("ergo.zig");
const Buffer = model.Buffer;
const Pipeline = model.Pipeline;
const ceilDiv = model.ceilDiv;
const useM16V4 = model.useM16V4;
const useDense128V4 = model.useDense128V4;
const Qk4DispatchTier = model.Qk4DispatchTier;
const Qk4DispatchCaps = model.Qk4DispatchCaps;
const selectQk4DispatchTier = model.selectQk4DispatchTier;
const buildSpliceEmbeddingsF32 = model.buildSpliceEmbeddingsF32;
const Pipelines = model.Pipelines;
const Model = model.Model;
const chooseSplitK = model.chooseSplitK;

test "model helper spirv modules validate" {
    const a = std.testing.allocator;
    const k1 = try buildSpliceEmbeddingsF32(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k3 = try kpack.buildGemmWmmaQk4M16V4(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try kprefill.buildInk2GemmWmma128x64Qk4_256K64V4(a);
    defer a.free(k4);
    try spv.validateModule(k4);
}

test "native BF16 GEMM only with VULKAN_TF_NATIVE_BF16=1 on a capable device" {
    const useNativeBf16 = model.useNativeBf16;
    try std.testing.expect(!useNativeBf16(null, true));
    try std.testing.expect(!useNativeBf16("", true));
    try std.testing.expect(!useNativeBf16("0", true));
    try std.testing.expect(!useNativeBf16("true", true));
    try std.testing.expect(!useNativeBf16("1", false));
    try std.testing.expect(useNativeBf16("1", true));
    try std.testing.expect(useNativeBf16(" 1\n", true));
}

test "qk4 super-kernel env toggles useM16V4 and useDense128V4" {
    try std.testing.expect(useM16V4(null, true));
    try std.testing.expect(useM16V4("1", true));
    try std.testing.expect(useM16V4("true", true));
    try std.testing.expect(!useM16V4("0", true));
    try std.testing.expect(!useM16V4(" 0 \n", true));
    try std.testing.expect(!useM16V4(null, false));
    try std.testing.expect(!useM16V4("1", false));

    try std.testing.expect(useDense128V4(null, true));
    try std.testing.expect(useDense128V4("1", true));
    try std.testing.expect(useDense128V4("yes", true));
    try std.testing.expect(!useDense128V4("0", true));
    try std.testing.expect(!useDense128V4("\t0\r\n", true));
    try std.testing.expect(!useDense128V4(null, false));
    try std.testing.expect(!useDense128V4("1", false));
}

test "qk4 dispatch selection tiers across row regimes and toggles" {
    const full = Qk4DispatchCaps{
        .has_x_f16 = true,
        .has_m16 = true,
        .has_m16_v4 = true,
        .has_m64 = true,
        .has_128x64_v4 = true,
        .has_m8 = true,
        .use_m16_v4 = true,
        .use_dense128_v4 = true,
    };
    try std.testing.expectEqual(Qk4DispatchTier.gemv, selectQk4DispatchTier(1, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(2, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(8, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(16, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(47, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(48, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(127, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, selectQk4DispatchTier(128, full));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, selectQk4DispatchTier(512, full));

    var no_m16_v4 = full;
    no_m16_v4.use_m16_v4 = false;
    try std.testing.expectEqual(Qk4DispatchTier.gemv, selectQk4DispatchTier(1, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16, selectQk4DispatchTier(2, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16, selectQk4DispatchTier(8, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16, selectQk4DispatchTier(16, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(48, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, selectQk4DispatchTier(128, no_m16_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, selectQk4DispatchTier(512, no_m16_v4));

    var no_128_v4 = full;
    no_128_v4.use_dense128_v4 = false;
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(2, no_128_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, selectQk4DispatchTier(16, no_128_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(48, no_128_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(128, no_128_v4));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, selectQk4DispatchTier(512, no_128_v4));

    const simd_only = Qk4DispatchCaps{
        .has_m8 = true,
    };
    try std.testing.expectEqual(Qk4DispatchTier.gemv, selectQk4DispatchTier(1, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(2, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(16, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(48, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(128, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemm_m8, selectQk4DispatchTier(512, simd_only));
    try std.testing.expectEqual(Qk4DispatchTier.gemv_loop, selectQk4DispatchTier(8, .{}));

    var m: Model = undefined;
    m.p = .{
        .ctx = undefined,
        .embed = .{},
        .mlp_act = .{},
        .argmax_f32 = .{},
    };
    m.x_f16_buf = Buffer{};
    var p_m16 = Pipeline{ .wave32 = true };
    p_m16.name[0] = 'b';
    var p_m16_v4 = Pipeline{ .wave32 = true };
    p_m16_v4.name[0] = 'v';
    m.p.gemm_wmma_qk4_m16 = p_m16;
    m.p.gemm_wmma_qk4_m16_v4 = p_m16_v4;
    m.p.gemm_wmma_qk4 = Pipeline{ .wave32 = true };
    m.p.gemm_wmma_128x64_qk4_256_k64_v4 = Pipeline{ .wave32 = true };
    m.p.gemm_qk4_m8 = Pipeline{ .wave32 = true };
    m.use_m16_v4 = true;
    m.use_dense128_v4 = true;

    try std.testing.expectEqual(@as(u8, 'v'), m.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16_v4, m.selectQk4Tier(8));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m64, m.selectQk4Tier(48));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, m.selectQk4Tier(128));
    try std.testing.expectEqual(Qk4DispatchTier.wmma_128x64_v4, m.selectQk4Tier(512));

    m.use_m16_v4 = false;
    try std.testing.expectEqual(@as(u8, 'b'), m.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(Qk4DispatchTier.wmma_m16, m.selectQk4Tier(16));

    try std.testing.expectEqual(@as(u32, 64), kprefill.WMMA_TILE_N);
    try std.testing.expectEqual(@as(u32, 128), kprefill.WMMA_TILE_M128);
    try std.testing.expectEqual(@as(u32, 4), ceilDiv(512, kprefill.WMMA_TILE_M128));
}

test "chooseSplitK heuristics" {
    const buf_len: usize = 16 * 1024 * 1024;
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(5120, 5120, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(5120, 17408, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(5120, 17408, 16, buf_len));
    try std.testing.expectEqual(@as(u32, 2), chooseSplitK(4096, 24576, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(5120, 248320, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(1024, 5120, 8, buf_len));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(5120, 5120, 8, 0));
}

test "model ref all decls" {
    std.testing.refAllDecls(Model);
    std.testing.refAllDecls(Pipelines);
    std.testing.refAllDecls(tfq5);
    std.testing.refAllDecls(ktfq5);
    std.testing.refAllDecls(kergo);
    std.testing.refAllDecls(ergo);
}
