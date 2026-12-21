//! Myelin's host-only rules: Day-0 admission, exact-only acceptance, gate data, Day-0 codegen & autotuner.
const std = @import("std");
const open = @import("open_kernels.zig");
const cg = @import("day0_codegen.zig");
const tuner_mod = @import("day0_tuner.zig");
const t = std.testing;

test {
    _ = @import("day0_admit_test.zig");
    _ = @import("day0_model.zig");
    _ = @import("day0_model_helpers.zig");
    _ = @import("block_graph.zig");
    _ = @import("exact.zig");
    _ = @import("genome.zig");
    _ = @import("open_kernels.zig");
    _ = @import("transfer.zig");
    _ = @import("transfer_dispatch_test.zig");
    _ = @import("observe_rows_test.zig");
}

test "day0_codegen synthesizes valid Metal kernels with exact directives for every Day-0 kind" {
    const a = t.allocator;

    // 1. day0_gemv (multi-column + TGEM X cache + unroll)
    {
        const key: open.OpenKey = .{ .kind = .day0_gemv, .k = 2048, .n = 8192, .xs = false };
        const g: cg.Day0Genome = .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 2, .tg_x_cache = true, .vec_load = 8 };
        const src = try cg.emit(a, key, g, true);
        defer a.free(src);
        const spec = open.parseLaunchSpec(src);
        try t.expect(spec.has_tg);
        try t.expectEqual(@as(u32, 128), spec.tg_x);
        try t.expectEqual(@as(u32, 4), spec.cols_per_sg);
        try t.expectEqual(@as(u32, 4096), spec.tgem_bytes);
        try t.expectEqual(@as(?[]const u8, null), open.validateLaunchSpec(spec, 1024));
        try t.expect(std.mem.indexOf(u8, src, "kernel void day0_gemv_bf16") != null);
        try t.expect(std.mem.indexOf(u8, src, "[[buffer(4)]]") != null);
        // Threadgroup barrier MUST occur before early return on base_row >= a.n
        const bar_pos = std.mem.indexOf(u8, src, "threadgroup_barrier") orelse return error.MissingBarrier;
        const ret_pos = std.mem.indexOf(u8, src, "if (base_row >= a.n) return;") orelse return error.MissingGuard;
        try t.expect(bar_pos < ret_pos);
    }

    // 2. day0_gate_up (multi-column, preserves bfloat rounding before SiLU)
    {
        const key: open.OpenKey = .{ .kind = .day0_gate_up, .k = 1536, .n = 8960, .xs = false };
        const g: cg.Day0Genome = .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 4 };
        const src = try cg.emit(a, key, g, true);
        defer a.free(src);
        const spec = open.parseLaunchSpec(src);
        try t.expectEqual(@as(u32, 256), spec.tg_x);
        try t.expectEqual(@as(u32, 2), spec.cols_per_sg);
        try t.expectEqual(@as(u32, 3072), spec.tgem_bytes);
        try t.expect(std.mem.indexOf(u8, src, "kernel void day0_fused_gate_up_silu") != null);
        try t.expect(std.mem.indexOf(u8, src, "float(bfloat(simd_sum(ag0)))") != null);
    }

    // 3. day0_qmv across ALL 5 bit widths (2, 3, 4, 6, 8) and 3 group sizes (32, 64, 128)
    for ([_]u8{ 2, 3, 4, 6, 8 }) |bits| {
        for ([_]u16{ 32, 64, 128 }) |group| {
            const key: open.OpenKey = .{ .kind = .day0_qmv, .k = 1536, .n = 4096, .xs = (bits == 4), .bits = bits, .group = group };
            const g: cg.Day0Genome = .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 2, .tg_x_cache = true, .vec_load = 1 };
            const src = try cg.emit(a, key, g, false);
            defer a.free(src);
            const spec = open.parseLaunchSpec(src);
            try t.expectEqual(@as(u32, 128), spec.tg_x);
            try t.expectEqual(@as(u32, 2), spec.cols_per_sg);
            try t.expectEqual(@as(u32, 3072), spec.tgem_bytes);
            try t.expectEqual(@as(?[]const u8, null), open.validateLaunchSpec(spec, 1024));
            try t.expect(std.mem.indexOf(u8, src, "kernel void day0_qmv_affine") != null);
            try t.expect(std.mem.indexOf(u8, src, "[[buffer(6)]]") != null);
            try t.expect(std.mem.indexOf(u8, src, "k0 / a.group") == null);
        }
    }

    // 4. day0_qmv_gate_up (single-pass X reuse across gate & up)
    {
        const key: open.OpenKey = .{ .kind = .day0_qmv_gate_up, .k = 2048, .n = 11008, .xs = true, .bits = 4, .group = 64 };
        const g: cg.Day0Genome = .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = false, .vec_load = 2 };
        const src = try cg.emit(a, key, g, false);
        defer a.free(src);
        const spec = open.parseLaunchSpec(src);
        try t.expectEqual(@as(u32, 128), spec.tg_x);
        try t.expectEqual(@as(u32, 2), spec.cols_per_sg);
        try t.expect(std.mem.indexOf(u8, src, "kernel void day0_qmv_gate_up_silu") != null);
        try t.expect(std.mem.indexOf(u8, src, "[[buffer(8)]]") != null);
        try t.expect(std.mem.indexOf(u8, src, "float(bfloat(simd_sum(ag1)))") != null);
    }

    // 5. day0_gemm (MPP tensor ops guarded by has_tensor_units)
    {
        const key: open.OpenKey = .{ .kind = .day0_gemm, .k = 4096, .n = 4096, .xs = false };
        const g: cg.Day0Genome = .{ .sgs_per_tg = 8, .tile_m = 64, .tile_n = 128 };
        try t.expectError(error.InvalidDay0Genome, cg.emit(a, key, g, false));
        const src = try cg.emit(a, key, g, true);
        defer a.free(src);
        const spec = open.parseLaunchSpec(src);
        try t.expectEqual(@as(u32, 256), spec.tg_x);
        try t.expect(spec.has_tile);
        try t.expectEqual(@as(u32, 64), spec.resolveTileM(32));
        try t.expectEqual(@as(u32, 128), spec.resolveTileN(64));
        try t.expect(std.mem.indexOf(u8, src, "execution_simdgroups<8>") != null);
        try t.expect(std.mem.indexOf(u8, src, "matmul2d_descriptor(64, 128") != null);
    }

    // 6. day0_qmm (tile_m=8, cols_per_sg=2, compile-time bits/group)
    {
        const key: open.OpenKey = .{ .kind = .day0_qmm, .k = 2048, .n = 4096, .xs = false, .bits = 6, .group = 128 };
        const g: cg.Day0Genome = .{ .sgs_per_tg = 4, .cols_per_sg = 2, .tile_m = 8, .tile_n = 1, .unroll = 2, .vec_load = 1 };
        const src = try cg.emit(a, key, g, false);
        defer a.free(src);
        const spec = open.parseLaunchSpec(src);
        try t.expectEqual(@as(u32, 128), spec.tg_x);
        try t.expectEqual(@as(u32, 2), spec.cols_per_sg);
        try t.expect(spec.has_tile);
        try t.expectEqual(@as(u32, 8), spec.resolveTileM(4));
        try t.expect(std.mem.indexOf(u8, src, "kernel void day0_qmm_affine") != null);
        try t.expect(std.mem.indexOf(u8, src, "constant uint Q_BITS = 6u;") != null);
        try t.expect(std.mem.indexOf(u8, src, "constant uint Q_GROUP = 128u;") != null);
    }

    // 7. day0_add_norm & day0_silu_mul
    {
        const nkey: open.OpenKey = .{ .kind = .day0_add_norm, .k = 4096, .n = 1, .xs = false };
        const ng: cg.Day0Genome = .{ .sgs_per_tg = 8, .vec_load = 4, .unroll = 2 };
        const nsrc = try cg.emit(a, nkey, ng, false);
        defer a.free(nsrc);
        const nspec = open.parseLaunchSpec(nsrc);
        try t.expectEqual(@as(u32, 256), nspec.tg_x);
        try t.expect(std.mem.indexOf(u8, nsrc, "kernel void day0_fused_add_norm") != null);
        // Non-associative threadgroup or vectorization changes against baseline must be rejected.
        try t.expect(!cg.Day0Genome.isValid(.{ .sgs_per_tg = 16, .vec_load = 4, .unroll = 1 }, nkey, false));
        try t.expect(!cg.Day0Genome.isValid(.{ .sgs_per_tg = 8, .vec_load = 1, .unroll = 1 }, nkey, false));

        const skey: open.OpenKey = .{ .kind = .day0_silu_mul, .k = 11008, .n = 1, .xs = false };
        const sg: cg.Day0Genome = .{ .sgs_per_tg = 4, .vec_load = 1 };
        const ssrc = try cg.emit(a, skey, sg, false);
        defer a.free(ssrc);
        const sspec = open.parseLaunchSpec(ssrc);
        try t.expectEqual(@as(u32, 128), sspec.tg_x);
        try t.expect(std.mem.indexOf(u8, ssrc, "kernel void day0_silu_mul") != null);
    }
}

test "day0_tuner d1 cache line round-trip and atomic disk persistence" {
    const a = t.allocator;
    const io = t.io;

    var slug_buf: [64]u8 = undefined;
    try t.expectEqualStrings("apple-m5-max", tuner_mod.chipSlug("Apple M5 Max", &slug_buf));
    try t.expectEqualStrings("unknown", tuner_mod.chipSlug("   ", &slug_buf));
    try t.expectEqual(@as(?[]u8, null), try tuner_mod.cachePathFromBase(a, null, "Apple M5 Max"));

    const derived = (try tuner_mod.cachePathFromBase(a, "/tmp/myelin/day0_cache.json", "Apple M5 Max")).?;
    defer a.free(derived);
    try t.expectEqualStrings("/tmp/myelin/day0-apple-m5-max.myelin", derived);

    // Format + parse round-trip
    const orig: tuner_mod.CacheEntry = .{
        .kind = .day0_qmv,
        .k = 3072,
        .n = 8192,
        .bits = 4,
        .group = 64,
        .genome = .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 2, .tg_x_cache = true, .tile_m = 32, .tile_n = 64, .vec_load = 2 },
        .base_us = 128.5,
        .best_us = 71.25,
        .gain_pct = 44.55,
        .bit_exact = true,
    };
    var buf: std.Io.Writer.Allocating = .init(a);
    defer buf.deinit();
    try tuner_mod.writeCacheLine(&buf.writer, orig);
    const parsed = tuner_mod.parseCacheLine(buf.written()) orelse return error.ParseFailed;
    try t.expectEqual(orig.kind, parsed.kind);
    try t.expectEqual(orig.k, parsed.k);
    try t.expectEqual(orig.n, parsed.n);
    try t.expectEqual(orig.bits, parsed.bits);
    try t.expectEqual(orig.group, parsed.group);
    try t.expectEqualDeep(orig.genome, parsed.genome);
    try t.expect(parsed.bit_exact);

    // Reject non-Day-0 or malformed lines
    try t.expectEqual(@as(?tuner_mod.CacheEntry, null), tuner_mod.parseCacheLine("d1 0 1024 1024 0 0 | 4 1 1 0 32 64 8 | 10 8 20 1"));
    try t.expectEqual(@as(?tuner_mod.CacheEntry, null), tuner_mod.parseCacheLine("v3 garbage"));

    // Atomic temp+rename persistence round-trip across two Day0Tuner instances
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const base_path = try std.fs.path.join(a, &.{ root, "day0_cache.json" });
    defer a.free(base_path);

    var t1 = tuner_mod.Day0Tuner.init(a, io, base_path, "Apple M5 Pro");
    defer t1.deinit(a);
    try t.expectEqual(@as(usize, 0), t1.cacheCount(io));
    t1.recordPromotion(a, io, 0, .{ .kind = .day0_qmv, .k = 3072, .n = 8192, .xs = true, .bits = 4, .group = 64 }, orig.genome, 128.5, 71.25, 44.55, true);
    try t.expectEqual(@as(usize, 1), t1.cacheCount(io));

    // Fresh tuner on a brand-new session loads the saved winner automatically
    var t2 = tuner_mod.Day0Tuner.init(a, io, base_path, "Apple M5 Pro");
    defer t2.deinit(a);
    try t.expectEqual(@as(usize, 1), t2.cacheCount(io));
    var cands: [32]tuner_mod.SuggestedCandidate = undefined;
    const nc = t2.suggestGenomes(.{ .kind = .day0_qmv, .k = 3072, .n = 8192, .xs = true, .bits = 4, .group = 64 }, null, true, false, &cands);
    try t.expect(nc >= 1);
    try t.expectEqual(tuner_mod.CandidateOrigin.cache, cands[0].origin);
    try t.expectEqualDeep(orig.genome, cands[0].genome);
}

test "day0_tuner cross-model nearest-shape transfer ranks by log-distance and filters kind/bits/group" {
    const a = t.allocator;
    const io = t.io;
    var tr = tuner_mod.Day0Tuner.initWithPath(a, io, null);
    defer tr.deinit(a);

    const g_near1: cg.Day0Genome = .{ .sgs_per_tg = 8, .cols_per_sg = 4, .unroll = 2, .vec_load = 2 };
    const g_near2: cg.Day0Genome = .{ .sgs_per_tg = 2, .cols_per_sg = 4, .unroll = 4, .vec_load = 1 };
    const g_near3: cg.Day0Genome = .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 4, .vec_load = 2 };
    const g_far: cg.Day0Genome = .{ .sgs_per_tg = 2, .cols_per_sg = 1, .unroll = 4, .vec_load = 2 };
    const g_wrong_bits: cg.Day0Genome = .{ .sgs_per_tg = 8, .cols_per_sg = 4, .unroll = 4, .vec_load = 2 };

    // Populate cache from previous models on the same chip
    tr.upsertCache(io, .{ .kind = .day0_qmv, .k = 3072, .n = 8192, .bits = 4, .group = 64, .genome = g_near1, .base_us = 100, .best_us = 70, .gain_pct = 30, .bit_exact = true });
    tr.upsertCache(io, .{ .kind = .day0_qmv, .k = 4096, .n = 11008, .bits = 4, .group = 64, .genome = g_near2, .base_us = 150, .best_us = 105, .gain_pct = 30, .bit_exact = true });
    tr.upsertCache(io, .{ .kind = .day0_qmv, .k = 2048, .n = 6144, .bits = 4, .group = 64, .genome = g_near3, .base_us = 80, .best_us = 60, .gain_pct = 25, .bit_exact = true });
    tr.upsertCache(io, .{ .kind = .day0_qmv, .k = 512, .n = 1024, .bits = 4, .group = 64, .genome = g_far, .base_us = 20, .best_us = 15, .gain_pct = 25, .bit_exact = true });
    // Mismatched bits (8-bit instead of 4-bit) — exact (k, n) of unseen query, must NOT transfer!
    tr.upsertCache(io, .{ .kind = .day0_qmv, .k = 3584, .n = 9216, .bits = 8, .group = 64, .genome = g_wrong_bits, .base_us = 120, .best_us = 80, .gain_pct = 33, .bit_exact = true });
    // Mismatched kind (.day0_gemv) — must NOT transfer!
    tr.upsertCache(io, .{ .kind = .day0_gemv, .k = 3584, .n = 9216, .bits = 0, .group = 0, .genome = .{ .sgs_per_tg = 8, .cols_per_sg = 4, .unroll = 4, .vec_load = 8 }, .base_us = 120, .best_us = 80, .gain_pct = 33, .bit_exact = true });

    // Unseen shape (3584, 9216, 4b, g64): nearest top-3 by log-distance are near1, near2, near3; far excluded.
    var cands: [32]tuner_mod.SuggestedCandidate = undefined;
    const n = tr.suggestGenomes(.{ .kind = .day0_qmv, .k = 3584, .n = 9216, .xs = true, .bits = 4, .group = 64 }, null, true, false, &cands);
    try t.expect(n >= 6);
    try t.expectEqual(tuner_mod.CandidateOrigin.transfer, cands[0].origin);
    try t.expectEqualDeep(g_near1, cands[0].genome);
    try t.expectEqual(tuner_mod.CandidateOrigin.transfer, cands[1].origin);
    try t.expectEqualDeep(g_near2, cands[1].genome);
    try t.expectEqual(tuner_mod.CandidateOrigin.transfer, cands[2].origin);
    try t.expectEqualDeep(g_near3, cands[2].genome);
    try t.expectEqual(tuner_mod.CandidateOrigin.sweep, cands[3].origin);
    for (cands[0..n]) |c| try t.expect(!c.genome.eql(g_wrong_bits));
}

test "day0_tuner pickNextJob prioritizes hot targets, respects custom overrides, and converges cleanly" {
    const a = t.allocator;
    const io = t.io;
    var tr = tuner_mod.Day0Tuner.initWithPath(a, io, null);
    defer tr.deinit(a);

    const snaps = [_]tuner_mod.TargetSnapshot{
        .{ .idx = 0, .id = 1, .key = .{ .kind = .day0_silu_mul, .k = 1024, .n = 1, .xs = false }, .calls = 10, .has_baseline = true, .evolved = false, .custom = false },
        .{ .idx = 1, .id = 2, .key = .{ .kind = .day0_gemv, .k = 2048, .n = 4096, .xs = false }, .calls = 500, .has_baseline = true, .evolved = false, .custom = false },
        .{ .idx = 2, .id = 3, .key = .{ .kind = .day0_gemv, .k = 4096, .n = 8192, .xs = false }, .calls = 9999, .has_baseline = true, .evolved = true, .custom = true },
        .{ .idx = 3, .id = 4, .key = .{ .kind = .norm_xs, .k = 2048, .n = 1, .xs = true }, .calls = 9999, .has_baseline = true, .evolved = false, .custom = false },
    };

    // Baseline or paused mode must return null
    try t.expectEqual(@as(?tuner_mod.NextDay0Job, null), tr.pickNextJob(io, &snaps, true, false, true, false, true, 1_000_000_000, 0));
    try t.expectEqual(@as(?tuner_mod.NextDay0Job, null), tr.pickNextJob(io, &snaps, true, false, false, true, true, 1_000_000_000, 0));

    // Hot non-custom Day-0 GEMV (idx=1) is picked first
    const first = tr.pickNextJob(io, &snaps, true, false, false, false, true, 1_000_000_000, 0) orelse return error.ExpectedJob;
    try t.expectEqual(@as(usize, 1), first.target_idx);
    try t.expectEqual(tuner_mod.CandidateOrigin.sweep, first.origin);

    // Exhaust sweep budget (continuous=false): must converge cleanly and never touch custom(2) or Q27(3)
    var total_jobs: usize = 1;
    while (tr.pickNextJob(io, &snaps, true, false, false, false, true, 2_000_000_000, 0)) |job| {
        try t.expect(job.target_idx == 0 or job.target_idx == 1);
        total_jobs += 1;
        try t.expect(total_jobs < 64);
    }
    try t.expect(total_jobs >= 10);

    // Promote a winner on idx=1 and turn continuous=true: evolutionary mutation unlocks!
    tr.recordPromotion(a, io, 1, snaps[1].key, first.genome, 100.0, 75.0, 25.0, true);
    const mut = tr.pickNextJob(io, &snaps, true, true, false, false, true, 5_000_000_000, 0) orelse return error.ExpectedMutation;
    try t.expectEqual(@as(usize, 1), mut.target_idx);
    try t.expectEqual(tuner_mod.CandidateOrigin.mutate, mut.origin);
}

test "day0_tuner cache_io refuses symlinks and parseCacheLine rejects zero dims or non-positive timings" {
    const a = t.allocator;
    const io = t.io;
    const cache_io = @import("cache_io.zig");

    // Reject zero dims and non-positive timings in cache lines.
    try t.expectEqual(@as(?tuner_mod.CacheEntry, null), tuner_mod.parseCacheLine("d1 10 0 1024 0 0 | 4 1 1 0 32 64 8 | 10 8 20 1"));
    try t.expectEqual(@as(?tuner_mod.CacheEntry, null), tuner_mod.parseCacheLine("d1 10 1024 1024 0 0 | 4 1 1 0 32 64 8 | 0 8 20 1"));
    try t.expectEqual(@as(?tuner_mod.CacheEntry, null), tuner_mod.parseCacheLine("d1 10 1024 1024 0 0 | 4 1 1 0 32 64 8 | 10 -1 20 1"));

    if (comptime @import("builtin").os.tag != .windows) {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(root);
        try tmp.dir.writeFile(io, .{ .sub_path = "victim.txt", .data = "SAFE_SENTINEL" });
        try tmp.dir.symLink(io, "victim.txt", "evil.myelin", .{});
        const evil_path = try std.fs.path.join(a, &.{ root, "evil.myelin" });
        defer a.free(evil_path);
        const victim_path = try std.fs.path.join(a, &.{ root, "victim.txt" });
        defer a.free(victim_path);

        try t.expectError(error.SymlinkRefused, cache_io.readRegularNoFollow(a, io, evil_path, cache_io.max_cache_bytes));
        try t.expectError(error.UnsafeCachePath, cache_io.writeAtomicPrivate(a, io, evil_path, "POISON"));
        const victim_after = try std.Io.Dir.cwd().readFileAlloc(io, victim_path, a, .limited(1024));
        defer a.free(victim_after);
        try t.expectEqualStrings("SAFE_SENTINEL", victim_after);
    }
}
