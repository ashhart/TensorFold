//! Host tests for CUDA Day-0 hardware-ceiling codegen: SM80+ MMA/cp.async, fused SwiGLU, CUDA Graph replay.
const std = @import("std");
const abi = @import("../abi.zig");
const Driver = @import("../driver.zig").Driver;
const Stream = @import("../stream.zig").Stream;
const ls = @import("launch_spec.zig");
const cg = @import("day0_cuda_codegen.zig");
const dk = @import("day0_cuda_kernels.zig");
const cache_mod = @import("day0_cuda_cache.zig");
const replay_mod = @import("day0_cuda_replay.zig");
const t = std.testing;

test "day0 cuda: SM80+ mma.sync.aligned.m16n8k16 + cp.async double-buffered templates strictly gated" {
    const a = t.allocator;
    const gemm_key: cg.OpenKey = .{ .kind = .day0_gemm, .k = 2048, .n = 4096 };
    const gu_key: cg.OpenKey = .{ .kind = .day0_gate_up, .k = 2048, .n = 8192 };
    const moe_key: cg.OpenKey = .{ .kind = .day0_moe_bf16, .k = 2048, .n = 1536 };

    // SM < 80 (e.g., Turing SM75) MUST strip use_mma and use_cp_async fail-closed.
    const raw_sm75: cg.CudaGenome = .{
        .warps = 4,
        .tile_m = 32,
        .tile_n = 32,
        .tile_k = 16,
        .smem_stages = 2,
        .sm_arch = 75,
        .use_mma = true,
        .use_cp_async = true,
    };
    const norm_sm75 = cg.normalizeGenome(gemm_key, raw_sm75);
    try t.expect(!norm_sm75.use_mma);
    try t.expect(!norm_sm75.use_cp_async);
    const src_sm75 = try cg.emitSource(a, gemm_key, raw_sm75);
    defer a.free(src_sm75);
    try t.expectEqual(@as(?[]const u8, null), ls.validateCudaSource(src_sm75, gemm_key.kind.entry()));
    try t.expect(std.mem.indexOf(u8, src_sm75, "mma.sync.aligned.m16n8k16") == null);
    try t.expect(std.mem.indexOf(u8, src_sm75, "cp.async.ca.shared.global") == null);

    // SM >= 80 emits real double-buffered cp.async + mma.sync.aligned.m16n8k16 tile template.
    for ([_]u16{ 80, 89, 120, 121 }) |sm| {
        const g_mma: cg.CudaGenome = .{
            .warps = 8,
            .tile_m = 64,
            .tile_n = 64,
            .tile_k = 16,
            .smem_stages = 2,
            .sm_arch = sm,
            .use_mma = true,
            .use_cp_async = true,
        };
        const src_mma = try cg.emitSource(a, gemm_key, g_mma);
        defer a.free(src_mma);
        try t.expectEqual(@as(?[]const u8, null), ls.validateCudaSource(src_mma, gemm_key.kind.entry()));
        try t.expect(std.mem.indexOf(u8, src_mma, "#include") == null);
        try t.expect(std.mem.indexOf(u8, src_mma, "/" ++ "*") == null);
        try t.expect(std.mem.indexOf(u8, src_mma, "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") != null);
        try t.expect(std.mem.indexOf(u8, src_mma, "cp.async.ca.shared.global") != null);
        try t.expect(std.mem.indexOf(u8, src_mma, "cp.async.wait_group 1") != null);
        const sp = cg.parseDay0LaunchSpec(src_mma);
        try t.expectEqual(@as(?[]const u8, null), ls.validateLaunchSpec(sp.base, 1024, 98304));
        try t.expectEqual(@as(u32, 64), sp.tile_m);
        try t.expectEqual(@as(u32, 64), sp.tile_n);
    }

    // Fused Gate+Up+SwiGLU epilogue (with cp.async on SM80+, scalar fallback on SM75) + grouped MoE.
    const gu_src = try cg.emitSource(a, gu_key, .{ .warps = 4, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = 80, .use_cp_async = true });
    defer a.free(gu_src);
    try t.expectEqual(@as(?[]const u8, null), ls.validateCudaSource(gu_src, gu_key.kind.entry()));
    try t.expect(std.mem.indexOf(u8, gu_src, "cp.async.ca.shared.global") != null);
    try t.expect(std.mem.indexOf(u8, gu_src, "bf16_to_f32(f32_to_bf16(warp_sum(ag[c])))") != null);

    const gu_sm75 = try cg.emitSource(a, gu_key, .{ .warps = 4, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = 75, .use_cp_async = true });
    defer a.free(gu_sm75);
    try t.expect(std.mem.indexOf(u8, gu_sm75, "cp.async.ca.shared.global") == null);

    const moe_src = try cg.emitSource(a, moe_key, .{ .warps = 4, .cols_per_warp = 4, .unroll = 2, .smem_stages = 1, .sm_arch = 120 });
    defer a.free(moe_src);
    try t.expectEqual(@as(?[]const u8, null), ls.validateCudaSource(moe_src, moe_key.kind.entry()));
    try t.expect(std.mem.indexOf(u8, dk.all_core_source, "day0_cuda_fused_gate_up_silu") != null);

    // dc2 cache serialization round-trip preserves use_mma & use_cp_async alongside dc1 compatibility.
    const orig: cache_mod.CacheEntry = .{
        .kind = .day0_gemm,
        .k = 2048,
        .n = 4096,
        .genome = .{ .block_x = 256, .warps = 8, .cols_per_warp = 1, .unroll = 2, .vec_width = 4, .tile_m = 64, .tile_n = 64, .tile_k = 16, .smem_stages = 2, .sm_arch = 120, .use_mma = true, .use_cp_async = true },
        .base_us = 180.0,
        .best_us = 95.0,
        .gain_pct = 47.22,
        .bit_exact = true,
    };
    var w: std.Io.Writer.Allocating = .init(a);
    defer w.deinit();
    try cache_mod.writeCacheLine(&w.writer, orig);
    try t.expect(std.mem.startsWith(u8, w.written(), "dc2 "));
    const parsed = cache_mod.parseCacheLine(w.written()) orelse return error.ParseFailed;
    try t.expect(parsed.genome.eql(orig.genome));
}

test "day0 cuda: DecodeGraphReplay captures, updates in-place, replays, invalidates on epoch, and fails closed" {
    const Fake = struct {
        var begins: usize = 0;
        var ends: usize = 0;
        var instantiates: usize = 0;
        var updates: usize = 0;
        var uploads: usize = 0;
        var launches: usize = 0;
        var destroys: usize = 0;
        var exec_destroys: usize = 0;
        var capturing: bool = false;
        var fail_instantiate: bool = false;

        fn reset() void {
            begins = 0;
            ends = 0;
            instantiates = 0;
            updates = 0;
            uploads = 0;
            launches = 0;
            destroys = 0;
            exec_destroys = 0;
            capturing = false;
            fail_instantiate = false;
        }
        fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
            begins += 1;
            capturing = true;
            return abi.success;
        }
        fn end(_: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
            ends += 1;
            capturing = false;
            out.* = @ptrFromInt(0x100);
            return abi.success;
        }
        fn isCap(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) abi.Result {
            out.* = if (capturing) .active else .none;
            return abi.success;
        }
        fn destroy(_: abi.Graph) callconv(.c) abi.Result {
            destroys += 1;
            return abi.success;
        }
        fn instantiate(out: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) abi.Result {
            instantiates += 1;
            if (fail_instantiate) return 800;
            out.* = @ptrFromInt(0x200);
            return abi.success;
        }
        fn execUpdate(_: abi.GraphExec, _: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
            updates += 1;
            info.result = .success;
            return abi.success;
        }
        fn execUpload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
            uploads += 1;
            return abi.success;
        }
        fn execLaunch(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
            launches += 1;
            return abi.success;
        }
        fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
            exec_destroys += 1;
            return abi.success;
        }
    };
    Fake.reset();
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuStreamBeginCapture_v2 = Fake.begin;
    d.api.cuStreamEndCapture = Fake.end;
    d.api.cuStreamIsCapturing = Fake.isCap;
    d.api.cuGraphDestroy = Fake.destroy;
    d.api.cuGraphInstantiateWithFlags = Fake.instantiate;
    d.api.cuGraphExecUpdate_v2 = Fake.execUpdate;
    d.api.cuGraphUpload = Fake.execUpload;
    d.api.cuGraphLaunch = Fake.execLaunch;
    d.api.cuGraphExecDestroy = Fake.execDestroy;
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(0x300) };

    const Step = struct {
        runs: *usize,
        fail: bool = false,
        pub fn body(self: @This()) !void {
            self.runs.* += 1;
            if (self.fail) return error.SimulatedStepFault;
        }
    };
    var body_runs: usize = 0;
    var rep: replay_mod.DecodeGraphReplay = .{};
    defer rep.deinit();

    const k1: replay_mod.TopologyKey = .{
        .k_ptr = 0x10000,
        .v_ptr = 0x20000,
        .logits_ptr = 0x30000,
        .argmax_ptr = 0x40000,
        .cache_gen = 0,
        .capacity = 2048,
        .compute_logits = true,
        .tuner_epoch = 0,
        .has_linear_attn = false,
    };

    // Sighting 1: eager; Sighting 2: capture + instantiate + launch.
    try t.expectEqual(replay_mod.Outcome.eager, try rep.runStep(s, k1, 5, Step{ .runs = &body_runs }));
    try t.expectEqual(@as(usize, 0), Fake.begins);
    try t.expectEqual(replay_mod.Outcome.captured, try rep.runStep(s, k1, 6, Step{ .runs = &body_runs }));
    try t.expectEqual(@as(usize, 1), Fake.instantiates);
    try t.expectEqual(@as(usize, 1), Fake.launches);

    // Same key + same pos: pure zero-capture replay!
    try t.expectEqual(replay_mod.Outcome.replayed, try rep.runStep(s, k1, 6, Step{ .runs = &body_runs }));
    try t.expectEqual(@as(usize, 1), Fake.begins);
    try t.expectEqual(@as(usize, 2), Fake.launches);

    // Same topology key + advancing pos: in-place cuGraphExecUpdate_v2 (no new instantiate)!
    try t.expectEqual(replay_mod.Outcome.updated, try rep.runStep(s, k1, 7, Step{ .runs = &body_runs }));
    try t.expectEqual(@as(usize, 1), Fake.updates);
    try t.expectEqual(@as(usize, 1), Fake.instantiates);

    // Changing GPU device pointer (cache reallocation at same host address) invalidates immediately!
    var k_realloc = k1;
    k_realloc.k_ptr = 0x90000;
    try t.expectEqual(replay_mod.Outcome.eager, try rep.runStep(s, k_realloc, 7, Step{ .runs = &body_runs }));
    try t.expectEqual(@as(usize, 1), Fake.exec_destroys);
    try t.expectEqual(@as(u64, 1), rep.invalidations);

    // Re-capture on k_realloc, then verify cache_gen bump (StreamCache.reset) invalidates too!
    try t.expectEqual(replay_mod.Outcome.captured, try rep.runStep(s, k_realloc, 8, Step{ .runs = &body_runs }));
    var k_reset = k_realloc;
    k_reset.cache_gen = 1;
    try t.expectEqual(replay_mod.Outcome.eager, try rep.runStep(s, k_reset, 8, Step{ .runs = &body_runs }));
    try t.expectEqual(@as(usize, 2), Fake.exec_destroys);
    try t.expectEqual(@as(u64, 2), rep.invalidations);

    // Re-capture on k_reset, then tuner kernel hot-swap bumps tuner_epoch -> invalidates immediately!
    try t.expectEqual(replay_mod.Outcome.captured, try rep.runStep(s, k_reset, 9, Step{ .runs = &body_runs }));
    var k2 = k_reset;
    k2.tuner_epoch = 1;
    try t.expectEqual(replay_mod.Outcome.eager, try rep.runStep(s, k2, 10, Step{ .runs = &body_runs }));
    try t.expectEqual(@as(usize, 3), Fake.exec_destroys);
    try t.expectEqual(@as(u64, 3), rep.invalidations);

    // Instantiation refusal fails closed (broken=true) and runs step eagerly without losing tokens.
    Fake.fail_instantiate = true;
    try t.expectEqual(replay_mod.Outcome.fallback_broken, try rep.runStep(s, k2, 11, Step{ .runs = &body_runs }));
    try t.expect(rep.broken);
    try t.expectEqual(replay_mod.Outcome.eager, try rep.runStep(s, k2, 12, Step{ .runs = &body_runs }));
}

test "day0 cuda: cp.async gates on 16-byte pointer alignment and MMA guards warp bounds" {
    const a = t.allocator;
    const g_mma: cg.CudaGenome = .{ .warps = 4, .tile_m = 32, .tile_n = 32, .tile_k = 16, .smem_stages = 2, .sm_arch = 80, .use_mma = true, .use_cp_async = true };
    const src_mma = try cg.emitSource(a, .{ .kind = .day0_gemm, .k = 2048, .n = 4096 }, g_mma);
    defer a.free(src_mma);
    try t.expect(std.mem.indexOf(u8, src_mma, "(((u64_t)X) & 15ULL) == 0ULL") != null);
    try t.expect(std.mem.indexOf(u8, src_mma, "(((u64_t)W) & 15ULL) == 0ULL") != null);
    try t.expect(std.mem.indexOf(u8, src_mma, "warp_active") != null);

    const g_gu: cg.CudaGenome = .{ .warps = 4, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = 80, .use_cp_async = true };
    const src_gu = try cg.emitSource(a, .{ .kind = .day0_gate_up, .k = 2048, .n = 4096 }, g_gu);
    defer a.free(src_gu);
    try t.expect(std.mem.indexOf(u8, src_gu, "(((u64_t)X) & 15ULL) == 0ULL") != null);
}
