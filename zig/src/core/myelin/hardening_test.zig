//! Phase 0/1 Myelin hardening regression suite (all 8 stop-the-bleeding fixes, host-runnable without GPU).
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../lane_projection.zig");
const exact = @import("exact.zig");
const fg = @import("genome.zig");
const bench = @import("bench.zig");
const st = @import("state.zig");
const sb = @import("sandbox.zig");
const open = @import("open_kernels.zig");
const tuner_mod = @import("day0_tuner.zig");
const rt = @import("runtime.zig");
const rt_day0 = @import("runtime_day0.zig");
const tx = @import("tx.zig");
const widen = @import("widen.zig");
const exp = @import("explore.zig");
const rc = @import("receipts.zig");
const t = std.testing;

fn stubProj(pipe_id: usize, max_rows: u32) lane.Projection {
    return .{
        .pipe = .{ .id = pipe_id },
        .n = 64,
        .k = 64,
        .group_count = 1,
        .weight_bytes = 0,
        .metadata_bytes = 0,
        .output_bytes = 0,
        .y_stride = 64,
        .tile_count = 2,
        .sk = 1,
        .max_rows = max_rows,
    };
}

fn rig(a: std.mem.Allocator, io: std.Io, cache_path: ?[]u8) rt.Myelin {
    return .{
        .gpa = a,
        .io = io,
        .device = undefined,
        .queue = undefined,
        .state = st.State.init(a, io, "Apple M5 Max", "hardening-test", false, cache_path),
    };
}

const dummy_wt: bench.WeightSet = .{ .w = .{ .buf = undefined }, .sb = .{ .buf = undefined } };

test "hardening #1: Day-0 open kernels serve only verified row counts and fall back to baseline otherwise" {
    const a = t.allocator;
    const io = t.io;
    var my = rig(a, io, null);
    defer {
        my.tx.deinit(a);
        my.state.deinit();
    }

    const Case = struct {
        kind: open.OpenKind,
        bits: u8,
        group: u16,
        verified: []const u32,
        unverified: []const u32,
    };
    const cases = [_]Case{
        .{ .kind = .day0_silu_mul, .bits = 0, .group = 0, .verified = &.{1}, .unverified = &.{ 0, 2, 4, 16, 64 } },
        .{ .kind = .day0_add_norm, .bits = 0, .group = 0, .verified = &.{ 1, 4 }, .unverified = &.{ 0, 2, 3, 5, 16, 64 } },
        .{ .kind = .day0_gemm, .bits = 16, .group = 0, .verified = &.{ 16, 64 }, .unverified = &.{ 0, 1, 15, 17, 32, 48, 65, 128 } },
        .{ .kind = .day0_qmm, .bits = 4, .group = 64, .verified = &.{ 5, 32 }, .unverified = &.{ 0, 1, 4, 6, 16, 31, 33, 64 } },
    };

    for (cases, 0..) |c, ci| {
        const base_pipe: mtl.Pipeline = .{ .id = 100 + ci * 2 };
        const evo_pipe: mtl.Pipeline = .{ .id = 101 + ci * 2 };

        // First call registers the target on a verified row count and runs baseline.
        const first = my.observeAndDispatchDay0(c.kind, 1024, 2048, c.bits, c.group, "kernel void k() {}", base_pipe, c.verified[0]);
        try t.expectEqual(base_pipe.id, first.pipe.id);

        const ot = &my.tx.open_targets[ci];
        ot.active_pipe = evo_pipe;
        ot.active_verified_rows = exact.day0VerifiedRows(c.kind);

        var expected_witness: u64 = 0;
        for (c.verified) |rows| {
            const d = my.observeAndDispatchDay0(c.kind, 1024, 2048, c.bits, c.group, "kernel void k() {}", base_pipe, rows);
            try t.expectEqual(evo_pipe.id, d.pipe.id);
            expected_witness += 1;
            try t.expectEqual(expected_witness, ot.witness_calls.load(.monotonic));
        }
        for (c.unverified) |rows| {
            const d = my.observeAndDispatchDay0(c.kind, 1024, 2048, c.bits, c.group, "kernel void k() {}", base_pipe, rows);
            try t.expectEqual(base_pipe.id, d.pipe.id);
            try t.expectEqual(expected_witness, ot.witness_calls.load(.monotonic));
        }
    }

    // Defense in depth: a narrower active_verified_rows mask on an OpenTarget still clamps dispatch.
    const gemm_ot = &my.tx.open_targets[2];
    const gemm_base: mtl.Pipeline = .{ .id = 104 };
    const gemm_evo: mtl.Pipeline = .{ .id = 105 };
    gemm_ot.active_verified_rows = open.VerifiedRows.of(&.{16});
    try t.expectEqual(gemm_evo.id, my.observeAndDispatchDay0(.day0_gemm, 1024, 2048, 16, 0, "", gemm_base, 16).pipe.id);
    try t.expectEqual(gemm_base.id, my.observeAndDispatchDay0(.day0_gemm, 1024, 2048, 16, 0, "", gemm_base, 64).pipe.id);
}

test "hardening #2: concurrent install and uninstall API calls serialize without overwrite, cross-talk, or leak" {
    const a = t.allocator;
    const io = t.io;
    var my = rig(a, io, null);
    defer {
        my.tx.deinit(a);
        my.state.deinit();
    }
    my.tx.wait_slice_ms = 5;

    const worker_count = 4;
    var done_workers: std.atomic.Value(usize) = .init(0);
    var failed: std.atomic.Value(bool) = .init(false);

    const Ctx = struct {
        my: *rt.Myelin,
        done: *std.atomic.Value(usize),
        failed: *std.atomic.Value(bool),

        fn engineLoop(self: *@This()) void {
            while (self.done.load(.acquire) < worker_count) {
                if (!tx.stepTxOnEngineThread(self.my, null)) {
                    std.Io.sleep(self.my.io, .fromMilliseconds(1), .awake) catch {};
                }
            }
        }

        fn installWorker(self: *@This(), idx: usize) void {
            defer _ = self.done.fetchAdd(1, .acq_rel);
            const tid: u32 = @intCast(500 + idx);
            for (0..4) |_| {
                const owned = self.my.gpa.dupe(u8, "kernel void day0_silu_mul() {}") catch {
                    self.failed.store(true, .release);
                    return;
                };
                const json = tx.dispatchPendingInstall(self.my, self.my.gpa, .{
                    .seq = 0,
                    .kind = .open_kernel,
                    .target_id = tid,
                    .spec_force = false,
                    .t0_ns = 0,
                    .open_res = .{
                        .pipe = .{ .id = 700 + idx },
                        .launch = .{},
                        .source_owned = owned,
                        .code_sha256 = rc.sha256Hex(owned),
                        .compile_ms = 1.0,
                    },
                }, "CONCURRENT") catch {
                    self.failed.store(true, .release);
                    return;
                };
                defer self.my.gpa.free(json);
                var want_buf: [32]u8 = undefined;
                const want = std.fmt.bufPrint(&want_buf, "\"target_id\":{d}", .{tid}) catch unreachable;
                if (std.mem.indexOf(u8, json, want) == null or std.mem.indexOf(u8, json, "\"outcome\":\"not_found\"") == null) {
                    self.failed.store(true, .release);
                    return;
                }
            }
        }

        fn uninstallWorker(self: *@This(), idx: usize) void {
            defer _ = self.done.fetchAdd(1, .acq_rel);
            const tid: u32 = @intCast(900 + idx);
            for (0..4) |_| {
                const json = tx.uninstallTarget(self.my, tid, 0, self.my.gpa) catch {
                    self.failed.store(true, .release);
                    return;
                };
                defer self.my.gpa.free(json);
                var want_buf: [32]u8 = undefined;
                const want = std.fmt.bufPrint(&want_buf, "\"target_id\":{d}", .{tid}) catch unreachable;
                if (std.mem.indexOf(u8, json, want) == null) {
                    self.failed.store(true, .release);
                    return;
                }
            }
        }
    };

    var ctx: Ctx = .{ .my = &my, .done = &done_workers, .failed = &failed };
    var engine = try std.Thread.spawn(.{}, Ctx.engineLoop, .{&ctx});
    var threads: [worker_count]std.Thread = undefined;
    threads[0] = try std.Thread.spawn(.{}, Ctx.installWorker, .{ &ctx, 0 });
    threads[1] = try std.Thread.spawn(.{}, Ctx.installWorker, .{ &ctx, 1 });
    threads[2] = try std.Thread.spawn(.{}, Ctx.uninstallWorker, .{ &ctx, 2 });
    threads[3] = try std.Thread.spawn(.{}, Ctx.uninstallWorker, .{ &ctx, 3 });
    for (&threads) |*th| th.join();
    engine.join();
    try t.expect(!failed.load(.acquire));

    // Timeout path cleans up only its own pending payload cleanly without leaking.
    my.tx.install_wait_iters = 2;
    const owned = try a.dupe(u8, "kernel void day0_silu_mul() {}");
    const to_json = try tx.dispatchPendingInstall(&my, a, .{
        .seq = 0,
        .kind = .open_kernel,
        .target_id = 42,
        .spec_force = false,
        .t0_ns = 0,
        .open_res = .{ .pipe = .{ .id = 999 }, .launch = .{}, .source_owned = owned, .code_sha256 = rc.sha256Hex(owned), .compile_ms = 0.5 },
    }, "TIMEOUT");
    defer a.free(to_json);
    try t.expect(std.mem.indexOf(u8, to_json, "\"outcome\":\"timeout\"") != null);
    try t.expect(my.tx.pending_install == null);
}

test "hardening #3: slot init ordering, locked checkTarget, and reset_epoch discard stale pre-reset compiles" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const cache_path = try std.fs.path.join(a, &.{ root, "model.myelin" });

    var my = rig(a, io, cache_path);
    defer {
        for (my.slots[0..my.slot_count]) |*sl| {
            sl.journal.clear(a, null);
            if (sl.evolved) |*p| p.deinit();
        }
        if (my.ready_slot) |*rcand| rcand.compiled.deinit(a);
        if (my.ready_day0) |*rd| rd.deinit(a);
        my.day0_tuner.deinit(a);
        my.tx.deinit(a);
        my.state.deinit();
    }

    const base = stubProj(1, lane.max_reg_rows);
    const key: fg.ShapeKey = .{ .n = 64, .k = 64, .phase = .decode };
    _ = my.observeAndDispatch(key, 1, false, dummy_wt, &base);
    try t.expectEqual(@as(usize, 1), my.slot_count);
    try t.expect(my.slots[0].has_baseline);
    try t.expectEqualDeep(key, my.slots[0].key);

    // Promote a winner and save disk cache; verify checkTarget reads under state.mutex cleanly.
    my.state.mutex.lockUncancelable(io);
    widen.install(&my.slots[0], stubProj(2, 16), 16, exact.blockBit(1));
    my.state.shapes[0].promotions = 1;
    my.state.shapes[0].active_genome = .{ .pf = 0 };
    my.state.saveCacheLocked();
    my.cached_count = 1;
    my.state.mutex.unlock(io);

    const chk = try tx.checkTarget(&my, 1, 0, a);
    defer a.free(chk);
    try t.expect(std.mem.indexOf(u8, chk, "\"evolved\":true") != null);
    try t.expect((std.Io.Dir.cwd().statFile(io, cache_path, .{}) catch null) != null);

    // Capture pre-reset epoch, then run full reset clearing disk cache.
    const stale_epoch = my.reset_epoch.load(.acquire);
    my.requestReset(true);
    try t.expect(my.stepEngineThread(null, null));
    try t.expect(my.reset_epoch.load(.acquire) > stale_epoch);
    try t.expectEqual(@as(usize, 0), my.cached_count);
    try t.expect(my.slots[0].evolved == null);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, cache_path, .{}));

    // Stale pre-reset matmul and Day-0 compiles must be discarded cleanly and never resurrect the cleared cache.
    const stale_src = try a.dupe(u8, "kernel void tf_lane_reg() {}");
    my.ready_slot = .{
        .shape_idx = 0,
        .key = key,
        .genome = .{ .pf = 0 },
        .origin = .stage1,
        .reset_epoch = stale_epoch,
        .compiled = .{ .projection = stubProj(3, 16), .source = stale_src, .compile_ms = 2.0 },
    };
    try t.expect(my.stepEngineThread(null, null));
    try t.expect(my.ready_slot == null);
    try t.expect(my.slots[0].evolved == null);
    try t.expectEqual(@as(u64, 0), my.state.total_promoted);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, cache_path, .{}));

    const stale_d0_src = try a.dupe(u8, "kernel void day0_silu_mul() {}");
    my.ready_day0 = .{
        .target_idx = 0,
        .target_id = 1,
        .key = .{ .kind = .day0_silu_mul, .k = 1024, .n = 1, .xs = false },
        .genome = .{},
        .origin = .sweep,
        .reset_epoch = stale_epoch,
        .compiled = .{ .pipe = .{ .id = 4 }, .launch = .{}, .source_owned = stale_d0_src, .code_sha256 = rc.sha256Hex(stale_d0_src), .compile_ms = 1.0 },
    };
    try t.expect(rt_day0.stepOnEngineThread(&my, null));
    try t.expect(my.ready_day0 == null);
    try t.expectEqual(@as(u64, 0), my.state.total_promoted);
}

test "hardening #4: force_if_exact only marks timed block and widening requires real stable wins" {
    // force_if_exact must never paint fast/timed = 0xff across untimed block counts.
    try t.expectEqual(exact.blockBit(16), widen.installMask(16, 64, true));
    try t.expectEqual(exact.blockBit(64), widen.installMask(64, 64, true));
    try t.expectEqual(exact.blockBit(16), widen.installMask(16, 64, false));

    var sl: rt.EngineSlot = .{
        .key = .{ .n = 64, .k = 64, .phase = .prefill },
        .baseline = stubProj(1, 128),
        .has_baseline = true,
    };
    _ = sl.widen.peak_rows.rmw(.Max, 64, .monotonic);
    widen.install(&sl, stubProj(2, 16), 128, widen.installMask(16, 16, true));
    try t.expectEqual(exact.blockBit(16), sl.widen.timed);
    try t.expectEqual(exact.blockBit(16), sl.widen.fast);
    try t.expectEqual(@as(?u32, 32), widen.target(&sl)); // higher block counts still undergo normal widening

    // Widening timing gate: need_wins >= 3, strictly faster + stablePairs, keeping timed distinct from fast.
    try t.expect(widen.widen_need_wins >= 3);

    // 1. Equal timings (cand == base): timed bit set, fast bit NOT set.
    var slot: widen.Slot = .{};
    const tie_tm = bench.scorePairs(.{ 100e-6, 100e-6, 100e-6, 100e-6 }, .{ 100e-6, 100e-6, 100e-6, 100e-6 }, widen.widen_need_wins);
    try t.expect(!widen.acceptsTiming(tie_tm));
    try t.expect(!widen.recordTimed(&slot, exact.blockBit(32), tie_tm));
    try t.expectEqual(exact.blockBit(32), slot.timed);
    try t.expectEqual(@as(u8, 0), slot.fast);

    // 2. Only 2 of 4 wins: rejected, timed bit set, fast bit NOT set.
    const two_wins = bench.scorePairs(.{ 100e-6, 100e-6, 100e-6, 100e-6 }, .{ 90e-6, 90e-6, 105e-6, 105e-6 }, widen.widen_need_wins);
    try t.expect(!widen.recordTimed(&slot, exact.blockBit(48), two_wins));
    try t.expect((slot.timed & exact.blockBit(48)) != 0);
    try t.expect((slot.fast & exact.blockBit(48)) == 0);

    // 3. Unstable noisy spread (fails stablePairs despite 3 wins): rejected.
    const noisy = bench.scorePairs(.{ 100e-6, 100e-6, 100e-6, 100e-6 }, .{ 70e-6, 99.5e-6, 99.5e-6, 115e-6 }, widen.widen_need_wins);
    try t.expect(!widen.recordTimed(&slot, exact.blockBit(64), noisy));
    try t.expect((slot.timed & exact.blockBit(64)) != 0);
    try t.expect((slot.fast & exact.blockBit(64)) == 0);

    // 4. Real stable win (4 of 4 pairs ~15% faster): accepted, both timed and fast set.
    const real_win = bench.scorePairs(.{ 100e-6, 101e-6, 99e-6, 100e-6 }, .{ 85e-6, 86e-6, 84e-6, 85e-6 }, widen.widen_need_wins);
    try t.expect(widen.recordTimed(&slot, exact.blockBit(80), real_win));
    try t.expect((slot.timed & exact.blockBit(80)) != 0);
    try t.expect((slot.fast & exact.blockBit(80)) != 0);
}

test "hardening #5: LaunchSpec.totalThreads uses checked multiplication and rejects overflow or oversized axes" {
    const ovf1: open.LaunchSpec = .{ .has_tg = true, .tg_x = 0xffff_ffff, .tg_y = 0xffff_ffff, .tg_z = 0xffff_ffff };
    try t.expectEqual(@as(?u64, null), ovf1.totalThreads());
    try t.expect(open.validateLaunchSpec(ovf1, 1024) != null);

    // 2^32 * 2^32 = 2^64 wraps to 0 in unchecked u64 arithmetic, or 2^16 * 2^16 * 2^32 wraps to 0!
    const ovf2: open.LaunchSpec = .{ .has_tg = true, .tg_x = 1 << 24, .tg_y = 1 << 24, .tg_z = 1 << 16 };
    try t.expectEqual(@as(?u64, null), ovf2.totalThreads());
    try t.expect(open.validateLaunchSpec(ovf2, 1024) != null);

    try t.expect(open.validateLaunchSpec(.{ .has_tg = true, .tg_x = 1025, .tg_y = 1, .tg_z = 1 }, 1024) != null);
    try t.expect(open.validateLaunchSpec(.{ .has_tg = true, .tg_x = 1, .tg_y = 1025, .tg_z = 1 }, 1024) != null);
    try t.expect(open.validateLaunchSpec(.{ .has_tg = true, .tg_x = 1, .tg_y = 1, .tg_z = 1025 }, 1024) != null);
    try t.expect(open.validateLaunchSpec(.{ .has_tg = true, .tg_x = 513, .tg_y = 1, .tg_z = 1 }, 512) != null);
    try t.expectEqual(@as(?u64, 256), (open.LaunchSpec{ .has_tg = true, .tg_x = 64, .tg_y = 2, .tg_z = 2 }).totalThreads());
    try t.expectEqual(@as(?[]const u8, null), open.validateLaunchSpec(.{ .has_tg = true, .tg_x = 64, .tg_y = 2, .tg_z = 2 }, 1024));
}

test "hardening #6: cache_path ownership transfer into Myelin.init never double-frees on post-init error" {
    const a = t.allocator;
    const io = t.io;
    const Helper = struct {
        fn attach(gpa: std.mem.Allocator, hio: std.Io, fail_before_init: bool, fail_after_init: bool) !void {
            var owned_cache_path: ?[]u8 = try gpa.dupe(u8, "/tmp/nonexistent-myelin-ownership-check.myelin");
            errdefer if (owned_cache_path) |p| gpa.free(p);
            if (fail_before_init) return error.FailBeforeInit;

            const myelin = try rt.Myelin.init(gpa, hio, undefined, undefined, .{
                .chip_name = "Apple M5 Max",
                .model_name = "ownership-test",
                .cache_path = owned_cache_path,
            });
            owned_cache_path = null;
            errdefer myelin.deinit(null);

            if (fail_after_init) return error.FailAfterInit;
            myelin.deinit(null);
        }
    };
    try t.expectError(error.FailBeforeInit, Helper.attach(a, io, true, false));
    try t.expectError(error.FailAfterInit, Helper.attach(a, io, false, true));
    try Helper.attach(a, io, false, false);
}

test "hardening #7: atomic non-symlink writes and model-isolated Day-0 Metal cache paths" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    // Distinct model dirs produce distinct Day-0 Metal cache filenames with <model_hash>; trailing slashes match.
    const p_a = (try tuner_mod.cachePathFromBase(a, "/tmp/c/m.myelin", "Apple M5 Max", "/models/alpha")).?;
    defer a.free(p_a);
    const p_a_slash = (try tuner_mod.cachePathFromBase(a, "/tmp/c/m.myelin", "Apple M5 Max", "/models/alpha/")).?;
    defer a.free(p_a_slash);
    const p_b = (try tuner_mod.cachePathFromBase(a, "/tmp/c/m.myelin", "Apple M5 Max", "/models/beta")).?;
    defer a.free(p_b);
    try t.expectEqualStrings(p_a, p_a_slash);
    try t.expect(!std.mem.eql(u8, p_a, p_b));
    try t.expect(std.mem.startsWith(u8, p_a, "/tmp/c/day0-apple-m5-max-"));
    try t.expect(std.mem.endsWith(u8, p_a, ".myelin"));

    // Symlink safety: state.saveCacheLocked, sandbox.persistCustomKernel, and day0_tuner never follow symlinks.
    const victim_path = try std.fs.path.join(a, &.{ root, "victim.txt" });
    defer a.free(victim_path);
    try tmp.dir.writeFile(io, .{ .sub_path = "victim.txt", .data = "UNTOUCHED" });

    // 1. State cache symlink target
    try tmp.dir.symLink(io, victim_path, "state.myelin", .{});
    const state_path = try std.fs.path.join(a, &.{ root, "state.myelin" });
    var state = st.State.init(a, io, "Apple M5 Max", "sym-test", false, state_path);
    defer state.deinit();
    state.policy.commit_every = 8;
    state.saveCacheLocked();
    const after1 = try tmp.dir.readFileAlloc(io, "victim.txt", a, .limited(64));
    defer a.free(after1);
    try t.expectEqualStrings("UNTOUCHED", after1);

    // 2. Day-0 tuner cache symlink target
    try tmp.dir.symLink(io, victim_path, "day0.myelin", .{});
    const day0_path = try std.fs.path.join(a, &.{ root, "day0.myelin" });
    defer a.free(day0_path);
    var tr = tuner_mod.Day0Tuner.initWithPath(a, io, day0_path);
    defer tr.deinit(a);
    tr.upsertCache(io, .{ .kind = .day0_gemv, .k = 1024, .n = 2048, .genome = .{}, .base_us = 10, .best_us = 8, .gain_pct = 20, .bit_exact = true });
    tr.saveCache(a, io);
    const after2 = try tmp.dir.readFileAlloc(io, "victim.txt", a, .limited(64));
    defer a.free(after2);
    try t.expectEqualStrings("UNTOUCHED", after2);

    // 3. Sandbox persistCustomKernel symlink target
    try tmp.dir.createDirPath(io, "custom");
    const src = "kernel void tf_lane_reg() {}";
    const sha = rc.sha256Hex(src);
    const custom_rel = try std.fmt.allocPrint(a, "custom/{s}.metal", .{sha[0..16]});
    defer a.free(custom_rel);
    try tmp.dir.symLink(io, victim_path, custom_rel, .{});
    sb.persistCustomKernel(a, io, state_path, sha, src);
    const after3 = try tmp.dir.readFileAlloc(io, "victim.txt", a, .limited(64));
    defer a.free(after3);
    try t.expectEqualStrings("UNTOUCHED", after3);
}

test "hardening #8: explore prefill countReachable and sweep enumerate long_dispatch consistently" {
    const prefill_key: fg.ShapeKey = .{ .n = 32, .k = 512, .bits = 8, .group = 64, .sk = 4, .phase = .prefill, .external_sums = true };
    const total = exp.countReachable(prefill_key, 64, false);
    try t.expect(total > 0);

    // Fill visited with all long_dispatch=false prefill genomes; sweep must still yield long_dispatch=true.
    var visited: exp.VisitedSet = .{};
    var false_count: usize = 0;
    for ([_]u8{ 1, 2, 4 }) |rm| {
        for ([_]u8{ 0, 1, 2 }) |pf| {
            for ([_]u8{ 0, 2, 4 }) |ur| {
                for ([_]u8{ 1, 2, 4, 8 }) |sw| {
                    for ([_]bool{ false, true }) |mtg| {
                        const g: fg.Genome = .{ .rm = rm, .pf = pf, .unroll = ur, .swizzle = sw, .max_tg = mtg, .long_dispatch = false };
                        if (g.isValid(prefill_key, false) and visited.insert(g)) false_count += 1;
                    }
                }
            }
        }
    }
    try t.expect(false_count > 0 and visited.count < exp.max_explored_per_shape);

    var rng: u64 = 7;
    const prop = exp.nextForageCandidate(prefill_key, 64, false, fg.Genome.baseline(false), &.{}, &.{}, &visited, &rng) orelse return error.MissingLongDispatch;
    try t.expect(prop.genome.long_dispatch);
    try t.expect(prop.genome.isValid(prefill_key, false));

    // Decode shapes must NEVER propose long_dispatch = true.
    const decode_key: fg.ShapeKey = .{ .n = 5120, .k = 5120, .bits = 4, .group = 64, .sk = 4, .phase = .decode, .external_sums = true };
    var dvis: exp.VisitedSet = .{};
    var drng: u64 = 99;
    while (exp.nextForageCandidate(decode_key, 16, false, fg.Genome.baseline(false), &.{}, &.{}, &dvis, &drng)) |dp| {
        try t.expect(!dp.genome.long_dispatch);
        try t.expect(dvis.insert(dp.genome));
    }
}
