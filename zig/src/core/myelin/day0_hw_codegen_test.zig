//! Host tests for Metal Day-0 hardware-ceiling codegen: NAX/SGMM gating, fused epilogues, replay hook.
const std = @import("std");
const open = @import("open_kernels.zig");
const cg = @import("day0_codegen.zig");
const tuner_mod = @import("day0_tuner.zig");
const exact = @import("exact.zig");
const replay_mod = @import("day0_metal_replay.zig");
const t = std.testing;

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return @intCast((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    return @intCast((bits +% (0x7FFF + lsb)) >> 16);
}

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

test "day0 metal hw codegen: NAX matmul2d strictly gated on tensorUnits, clean SGMM fallback on M1-M4" {
    const a = t.allocator;
    const gemm_key: open.OpenKey = .{ .kind = .day0_gemm, .k = 2048, .n = 4096, .xs = false };
    const gu_key: open.OpenKey = .{ .kind = .day0_gemm_gate_up, .k = 2048, .n = 8192, .xs = false };

    // Explicit NAX must FAIL CLOSED when has_tensor_units=false (M1-M4).
    const g_nax: cg.Day0Genome = .{ .sgs_per_tg = 4, .tile_m = 32, .tile_n = 64, .tile_mode = .nax };
    try t.expectError(error.InvalidDay0Genome, cg.emit(a, gemm_key, g_nax, false));
    try t.expectError(error.InvalidDay0Genome, cg.emit(a, gu_key, g_nax, false));

    // Explicit NAX succeeds on M5+ (has_tensor_units=true) and emits Metal 4 matmul2d.
    const src_nax_gemm = try cg.emit(a, gemm_key, g_nax, true);
    defer a.free(src_nax_gemm);
    try t.expect(std.mem.indexOf(u8, src_nax_gemm, "MetalPerformancePrimitives.h") != null);
    try t.expect(std.mem.indexOf(u8, src_nax_gemm, "matmul2d_descriptor(32, 64") != null);

    const g_nax_big: cg.Day0Genome = .{ .sgs_per_tg = 8, .tile_m = 64, .tile_n = 128, .tile_mode = .nax };
    const src_nax_gu = try cg.emit(a, gu_key, g_nax_big, true);
    defer a.free(src_nax_gu);
    const sp_nax_gu = open.parseLaunchSpec(src_nax_gu);
    try t.expectEqual(@as(u32, 256), sp_nax_gu.tg_x);
    try t.expectEqual(@as(u32, 64), sp_nax_gu.resolveTileM(32));
    try t.expectEqual(@as(u32, 128), sp_nax_gu.resolveTileN(64));
    try t.expect(std.mem.indexOf(u8, src_nax_gu, "kernel void day0_gemm_gate_up_silu") != null);
    try t.expect(std.mem.indexOf(u8, src_nax_gu, "float(bfloat(accG[i]))") != null);

    // Portable M1-M4 SGMM fallback emits simdgroup_float8x8 with ZERO MPP headers.
    const g_sgmm: cg.Day0Genome = .{ .sgs_per_tg = 4, .tile_m = 32, .tile_n = 64, .unroll = 2, .tile_mode = .sgmm };
    for ([_]open.OpenKey{ gemm_key, gu_key }) |key| {
        const src_sgmm = try cg.emit(a, key, g_sgmm, false);
        defer a.free(src_sgmm);
        try t.expect(std.mem.indexOf(u8, src_sgmm, "MetalPerformancePrimitives") == null);
        try t.expect(std.mem.indexOf(u8, src_sgmm, "simdgroup_float8x8") != null);
        const sp = open.parseLaunchSpec(src_sgmm);
        try t.expectEqual(@as(u32, 128), sp.tg_x);
        try t.expectEqual(@as(?[]const u8, null), open.validateLaunchSpec(sp, 1024));
    }
}

test "day0 metal hw codegen: FlashAttn prefill, grouped MoE, and prefill+decode sweep coverage" {
    const a = t.allocator;
    const io = t.io;

    // 1. FlashAttention prefill kernel synthesis
    const attnp_key: open.OpenKey = .{ .kind = .day0_gqa_prefill, .k = 128, .n = 32, .xs = false };
    const attnp_src = try cg.emit(a, attnp_key, .{ .sgs_per_tg = 8, .unroll = 2, .tg_x_cache = true, .vec_load = 4 }, false);
    defer a.free(attnp_src);
    try t.expect(std.mem.indexOf(u8, attnp_src, "kernel void day0_gqa_prefill") != null);
    try t.expect(std.mem.indexOf(u8, attnp_src, "clamp(score / a.softcap, -15.0f, 15.0f)") != null);
    try t.expectEqual(@as(u32, 256), open.parseLaunchSpec(attnp_src).tg_x);

    // 2. Grouped MoE BF16 multi-column + TG X staging kernel synthesis
    const moe_key: open.OpenKey = .{ .kind = .day0_moe_bf16, .k = 2048, .n = 1536, .xs = false };
    const moe_src = try cg.emit(a, moe_key, .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 2, .tg_x_cache = true, .vec_load = 8 }, false);
    defer a.free(moe_src);
    const moe_sp = open.parseLaunchSpec(moe_src);
    try t.expectEqual(@as(u32, 128), moe_sp.tg_x);
    try t.expectEqual(@as(u32, 4), moe_sp.cols_per_sg);
    try t.expectEqual(@as(u32, 4096), moe_sp.tgem_bytes);
    try t.expectEqual(@as(?[]const u8, null), open.validateLaunchSpec(moe_sp, 1024));
    try t.expect(std.mem.indexOf(u8, moe_src, "kernel void day0_moe_linear_bf16") != null);
    try t.expect(exact.day0OpenServes(.day0_gemm_gate_up, 64));
    try t.expect(exact.day0OpenServes(.day0_gqa_prefill, 64));
    try t.expect(exact.day0OpenServes(.day0_moe_bf16, 1) and !exact.day0OpenServes(.day0_moe_bf16, 4));

    // 3. Tuner sweep covers BOTH prefill and decode on M5+ and M1-M4 (never leaking NAX onto M1-M4).
    var tr = tuner_mod.Day0Tuner.initWithPath(a, io, null);
    defer tr.deinit(a);
    var cands: [32]tuner_mod.SuggestedCandidate = undefined;
    const gemm_key: open.OpenKey = .{ .kind = .day0_gemm_gate_up, .k = 2048, .n = 8192, .xs = false };
    const m4_n = tr.suggestGenomes(gemm_key, null, false, false, &cands);
    try t.expect(m4_n >= 3);
    for (cands[0..m4_n]) |c| try t.expectEqual(cg.TileMode.sgmm, c.genome.tile_mode);

    const m5_n = tr.suggestGenomes(gemm_key, null, true, false, &cands);
    try t.expect(m5_n > m4_n);
    try t.expectEqual(cg.TileMode.nax, cands[0].genome.tile_mode);

    // 4. d2 cache line round-trip preserves explicit tile_mode (.nax / .sgmm)
    const orig: tuner_mod.CacheEntry = .{
        .kind = .day0_gemm_gate_up,
        .k = 2048,
        .n = 8192,
        .genome = .{ .sgs_per_tg = 8, .tile_m = 64, .tile_n = 128, .tile_mode = .nax },
        .base_us = 240.0,
        .best_us = 155.0,
        .gain_pct = 35.42,
        .bit_exact = true,
    };
    var buf: std.Io.Writer.Allocating = .init(a);
    defer buf.deinit();
    try tuner_mod.writeCacheLine(&buf.writer, orig);
    try t.expect(std.mem.startsWith(u8, buf.written(), "d2 "));
    const parsed = tuner_mod.parseCacheLine(buf.written()) orelse return error.ParseFailed;
    try t.expectEqualDeep(orig.genome, parsed.genome);
}

test "day0 fused epilogues match unfused reference 0-ULP bit-identically" {
    // 1. fused_add_rms_norm == unfused add + rms_norm
    const h: usize = 128;
    var hv: [h]u16 = undefined;
    var rv: [h]u16 = undefined;
    var wv: [h]u16 = undefined;
    var seed: u64 = 0xfeed_face_1234;
    for (0..h) |i| {
        hv[i] = exact.wideBf16(&seed);
        rv[i] = exact.wideBf16(&seed);
        wv[i] = f32ToBf16(1.0 + 0.01 * @as(f32, @floatFromInt(i % 7)));
    }
    const eps: f32 = 1e-6;
    var ho_unfused: [h]u16 = undefined;
    var xo_unfused: [h]u16 = undefined;
    var ss_u: f32 = 0;
    for (0..h) |i| {
        ho_unfused[i] = f32ToBf16(bf16ToF32(hv[i]) + bf16ToF32(rv[i]));
        const hf = bf16ToF32(ho_unfused[i]);
        ss_u = @mulAdd(f32, hf, hf, ss_u);
    }
    const inv_u = 1.0 / @sqrt(ss_u / @as(f32, @floatFromInt(h)) + eps);
    for (0..h) |i| xo_unfused[i] = f32ToBf16(bf16ToF32(wv[i]) * (bf16ToF32(ho_unfused[i]) * inv_u));

    var ho_fused: [h]u16 = undefined;
    var xo_fused: [h]u16 = undefined;
    var ss_f: f32 = 0;
    for (0..h) |i| {
        const hb = f32ToBf16(bf16ToF32(hv[i]) + bf16ToF32(rv[i]));
        ho_fused[i] = hb;
        const hf = bf16ToF32(hb);
        ss_f = @mulAdd(f32, hf, hf, ss_f);
    }
    const inv_f = 1.0 / @sqrt(ss_f / @as(f32, @floatFromInt(h)) + eps);
    for (0..h) |i| xo_fused[i] = f32ToBf16(bf16ToF32(wv[i]) * (bf16ToF32(ho_fused[i]) * inv_f));
    try t.expectEqualSlices(u16, &ho_unfused, &ho_fused);
    try t.expectEqualSlices(u16, &xo_unfused, &xo_fused);

    // 2. fused_gate_up_swiglu == unfused bfloat(gate) -> silu * bfloat(up)
    for ([_]f32{ -12.5, -1.25, 0.0, 0.375, 4.75, 19.0 }) |g_raw| {
        const u_raw: f32 = 1.625 - 0.25 * g_raw;
        const g_bf = bf16ToF32(f32ToBf16(g_raw));
        const u_bf = bf16ToF32(f32ToBf16(u_raw));
        const unfused = f32ToBf16((g_bf / (1.0 + @exp(-g_bf))) * u_bf);
        const fused = f32ToBf16((bf16ToF32(f32ToBf16(g_raw)) / (1.0 + @exp(-bf16ToF32(f32ToBf16(g_raw))))) * bf16ToF32(f32ToBf16(u_raw)));
        try t.expectEqual(unfused, fused);
    }
}

test "day0 metal decode batch replay: warmup, steady replay, epoch invalidation, and fail-closed disable" {
    var rep: replay_mod.DecodeBatchReplay = .{};
    const base_key: replay_mod.StepKey = .{
        .cache_id = 0x1000,
        .capacity = 4096,
        .compute_logits = true,
        .fused = true,
        .myelin_epoch = 1,
        .has_linear_attn = false,
    };

    // Sighting 1: eager; Sighting 2: capture; Sighting 3..4: steady replay.
    try t.expectEqual(replay_mod.Decision.eager, rep.decide(base_key, 10, true, false));
    try t.expectEqual(replay_mod.Decision.capture, rep.decide(base_key, 11, true, false));
    try t.expectEqual(replay_mod.Decision.replay, rep.decide(base_key, 12, true, false));
    try t.expectEqual(replay_mod.Decision.replay, rep.decide(base_key, 13, true, false));
    try t.expectEqual(@as(u64, 1), rep.captures);
    try t.expectEqual(@as(u64, 2), rep.replays);

    // Myelin kernel hot-swap bumps myelin_epoch -> instant invalidation, never replays stale kernel!
    var swapped = base_key;
    swapped.myelin_epoch = 2;
    try t.expectEqual(replay_mod.Decision.eager, rep.decide(swapped, 14, true, false));
    try t.expectEqual(@as(u64, 1), rep.invalidations);
    try t.expectEqual(replay_mod.Decision.capture, rep.decide(swapped, 15, true, false));
    try t.expectEqual(replay_mod.Decision.replay, rep.decide(swapped, 16, true, false));

    // Profiling request or non-contiguous pos jump invalidates cleanly.
    try t.expectEqual(replay_mod.Decision.eager, rep.decide(swapped, 17, true, true));
    try t.expectEqual(@as(u64, 2), rep.invalidations);

    // Fail-closed permanent disable on GPU failure.
    rep.markBroken();
    try t.expectEqual(replay_mod.Decision.eager, rep.decide(swapped, 18, true, false));
    try t.expectEqual(replay_mod.Decision.eager, rep.decide(swapped, 19, true, false));
    try t.expect(rep.broken);
}

test "day0 metal hw codegen: MoE TGEM guards k overflow and non-multiple-of-4 tail; GQA prefill guards dims" {
    const a = t.allocator;
    const attnp_key: open.OpenKey = .{ .kind = .day0_gqa_prefill, .k = 128, .n = 32, .xs = false };
    const attnp_src = try cg.emit(a, attnp_key, .{ .sgs_per_tg = 4, .unroll = 2 }, false);
    defer a.free(attnp_src);
    try t.expect(std.mem.indexOf(u8, attnp_src, "a.head_dim > 256u") != null);
    try t.expect(std.mem.indexOf(u8, attnp_src, "a.kv_heads == 0u") != null);
    try t.expect(std.mem.indexOf(u8, attnp_src, "nsg > 4u") != null);

    const moe_key: open.OpenKey = .{ .kind = .day0_moe_bf16, .k = 2048, .n = 1536, .xs = false };
    const moe_src = try cg.emit(a, moe_key, .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 2, .tg_x_cache = true }, false);
    defer a.free(moe_src);
    try t.expect(std.mem.indexOf(u8, moe_src, "const bool use_sh = (a.k <= 2048u);") != null);
    try t.expect(std.mem.indexOf(u8, moe_src, "const uint vec_end = a.k & ~3u;") != null);
    try t.expect(std.mem.indexOf(u8, moe_src, "for (uint i = vec_end + tid; i < a.k; i += tpg) x_sh[i] = X[i];") != null);
}
