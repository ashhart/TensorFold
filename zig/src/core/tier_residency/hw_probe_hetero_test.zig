//! Host unit tests for hardware probe deadlines, exclusive files, hetero floor, JSON, and OOM sweeps.

const std = @import("std");
const hetero_gpu = @import("hetero_gpu.zig");
const hw_probe = @import("hw_probe.zig");
const status_json = @import("status_json.zig");

const gib: u64 = hw_probe.gib;

const ExitWaiter = struct {
    io: std.Io,
    exited: std.Io.Event = .unset,

    fn onExit(ctx: *anyopaque) void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        self.exited.set(self.io);
    }

    fn waitIfDetached(self: *@This(), detached: bool) void {
        if (detached) self.exited.waitUncancelable(self.io);
    }
};

test "hw probe: T01-3 exclusive unique file preserves existing files and validates config" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fixed = hw_probe.FixedProbe{ .ram_bw_gbps = 68.4, .nvme_bw_gbps = 6.2, .nvme_direct_io = true };
    const det = try fixed.backend().measure(hw_probe.default_probe_bytes);
    try std.testing.expect(det.probed);
    try std.testing.expect(det.nvme_direct_io);
    try std.testing.expect(!det.timed_out);
    try std.testing.expectError(error.InvalidProbeSize, fixed.backend().measure(1024));

    // FixedProbe RAM timeout propagates cleanly through ProbeBackend.measure without calling NVMe.
    var ram_to = hw_probe.FixedProbe{ .ram_bw_gbps = 40.0, .nvme_bw_gbps = 6.2, .ram_timed_out = true };
    const ram_res = try ram_to.backend().measure(hw_probe.default_probe_bytes);
    try std.testing.expect(ram_res.timed_out and !ram_res.probed);
    try std.testing.expectEqual(@as(u32, 0), ram_to.nvme_calls);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const sentinel = "pre-existing-user-file-must-never-be-overwritten-or-deleted";
    try tmp.dir.writeFile(io, .{ .sub_path = ".tf-hw-probe.tmp", .data = sentinel });

    var exit_waiter = ExitWaiter{ .io = io };
    var real = hw_probe.RealProbe{
        .gpa = gpa,
        .io = io,
        .dir = tmp.dir,
        .ram_passes = 2,
        .max_duration_ns = 30 * std.time.ns_per_s,
        .forced_first_name = ".tf-hw-probe.tmp",
        .fault_hook = .{ .ctx = &exit_waiter, .onWorkerExitFn = ExitWaiter.onExit },
    };
    defer exit_waiter.waitIfDetached(real.last_worker_detached);
    const measured = try real.runBounded(128 * 1024);
    try std.testing.expect(measured.probed and !measured.timed_out);
    try std.testing.expect(std.math.isFinite(measured.ram_bw_gbps) and measured.ram_bw_gbps > 0.0);
    try std.testing.expect(std.math.isFinite(measured.nvme_bw_gbps) and measured.nvme_bw_gbps > 0.0);

    const kept = try tmp.dir.readFileAlloc(io, ".tf-hw-probe.tmp", gpa, .limited(256));
    defer gpa.free(kept);
    try std.testing.expectEqualStrings(sentinel, kept);
    try std.testing.expect(real.lastCreatedName().len > 0);
    try std.testing.expect(!std.mem.eql(u8, ".tf-hw-probe.tmp", real.lastCreatedName()));
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, real.lastCreatedName(), .{}));

    var bad_cfg = hw_probe.RealProbe{ .gpa = gpa, .io = io, .dir = tmp.dir, .ram_passes = 99 };
    try std.testing.expectError(error.InvalidProbeConfig, bad_cfg.runBounded(128 * 1024));
    bad_cfg.ram_passes = 2;
    bad_cfg.max_duration_ns = 0;
    try std.testing.expectError(error.InvalidProbeConfig, bad_cfg.runBounded(128 * 1024));
}

test "hw probe: R01-2 shared deadline catches slow setup, delayed final read, and backend RAM timeout" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const SimClock = struct {
        now: u64 = 1_000_000,
        trigger: hw_probe.ProbePhase,
        jump_ns: u64 = 3 * std.time.ns_per_s,

        fn readNow(ctx: *anyopaque) u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.now += 1000;
            return self.now;
        }

        fn onPhase(ctx: *anyopaque, phase: hw_probe.ProbePhase) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (phase == self.trigger) self.now += self.jump_ns;
        }
    };

    // Case 1: slow setup write crosses the 2-second deadline; temp file must still be deleted.
    var setup_clk = SimClock{ .trigger = .after_setup_write };
    var p_setup = hw_probe.RealProbe{
        .gpa = gpa,
        .io = io,
        .dir = tmp.dir,
        .ram_passes = 1,
        .hooks = .{ .ctx = &setup_clk, .nowNsFn = SimClock.readNow, .onPhaseFn = SimClock.onPhase },
    };
    const r_setup = try p_setup.runBounded(128 * 1024);
    try std.testing.expect(r_setup.timed_out and !r_setup.probed);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, p_setup.lastCreatedName(), .{}));

    // Case 2: single 64 KiB read finishes AFTER the 2s deadline (final-operation overrun must timeout).
    var final_clk = SimClock{ .trigger = .after_nvme_read };
    var p_final = hw_probe.RealProbe{
        .gpa = gpa,
        .io = io,
        .dir = tmp.dir,
        .ram_passes = 1,
        .hooks = .{ .ctx = &final_clk, .nowNsFn = SimClock.readNow, .onPhaseFn = SimClock.onPhase },
    };
    const r_final = try p_final.runBounded(64 * 1024);
    try std.testing.expect(r_final.timed_out and !r_final.probed);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, p_final.lastCreatedName(), .{}));

    // Case 3: RealProbe.backend().measure() shares the combined deadline and propagates RAM timeout.
    var ram_clk = SimClock{ .trigger = .after_ram_pass };
    var p_backend = hw_probe.RealProbe{
        .gpa = gpa,
        .io = io,
        .dir = tmp.dir,
        .ram_passes = 2,
        .hooks = .{ .ctx = &ram_clk, .nowNsFn = SimClock.readNow, .onPhaseFn = SimClock.onPhase },
    };
    const r_backend = try p_backend.backend().measure(64 * 1024);
    try std.testing.expect(r_backend.timed_out and !r_backend.probed);
    try std.testing.expectEqual(@as(usize, 0), p_backend.lastCreatedName().len);
}

test "hw probe: R01-2 hard caller deadline on blocked read/sync boundaries and concurrency-unavailable fallback" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const sentinel = "keep-sentinel-across-hard-deadline";
    try tmp.dir.writeFile(io, .{ .sub_path = ".tf-hw-probe.tmp", .data = sentinel });

    const BlockingGate = struct {
        io: std.Io,
        target: hw_probe.IoStage,
        entered: std.Io.Event = .unset,
        release: std.Io.Event = .unset,
        exited: std.Io.Event = .unset,

        fn onStage(ctx: *anyopaque, stage_io: std.Io, stage: hw_probe.IoStage) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (stage != self.target) return;
            self.entered.set(stage_io);
            self.release.waitUncancelable(stage_io);
        }

        fn onExit(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.exited.set(self.io);
        }
    };

    const RunSummary = struct {
        result: hw_probe.ProbeResult,
        elapsed_ns: u64,
        budget_ns: u64,
        detached: bool,
        name_len: usize,
        name: [64]u8,
    };

    const runBlocked = struct {
        fn call(
            alloc: std.mem.Allocator,
            worker_alloc: std.mem.Allocator,
            run_io: std.Io,
            dir: std.Io.Dir,
            gate: *BlockingGate,
            budget_ns: u64,
        ) !RunSummary {
            var caller_dir = try dir.openDir(run_io, ".", .{});
            defer caller_dir.close(run_io);
            var rp = hw_probe.RealProbe{
                .gpa = alloc,
                .worker_gpa = worker_alloc,
                .io = run_io,
                .dir = caller_dir,
                .ram_passes = 1,
                .max_duration_ns = budget_ns,
                .forced_first_name = ".tf-hw-probe.tmp",
                .fault_hook = .{ .ctx = gate, .onStageFn = BlockingGate.onStage, .onWorkerExitFn = BlockingGate.onExit },
            };
            const t0 = std.Io.Clock.awake.now(run_io).toNanoseconds();
            const res = try rp.runBounded(64 * 1024);
            const t1 = std.Io.Clock.awake.now(run_io).toNanoseconds();
            var out = RunSummary{
                .result = res,
                .elapsed_ns = if (t1 > t0) @intCast(t1 - t0) else 0,
                .budget_ns = budget_ns,
                .detached = rp.last_worker_detached,
                .name_len = rp.lastCreatedName().len,
                .name = undefined,
            };
            @memcpy(out.name[0..out.name_len], rp.lastCreatedName());
            return out;
        }
    }.call;

    const runUntilEntered = struct {
        fn call(
            use_ephemeral: bool,
            base_gpa: std.mem.Allocator,
            worker_alloc: std.mem.Allocator,
            run_io: std.Io,
            dir: std.Io.Dir,
            gate: *BlockingGate,
        ) !RunSummary {
            for ([_]u64{ 150 * std.time.ns_per_ms, 1500 * std.time.ns_per_ms }) |budget| {
                gate.* = .{ .io = run_io, .target = gate.target };
                const sum = if (use_ephemeral) blk: {
                    var ephemeral = std.heap.ArenaAllocator.init(base_gpa);
                    defer ephemeral.deinit();
                    break :blk try runBlocked(ephemeral.allocator(), worker_alloc, run_io, dir, gate, budget);
                } else try runBlocked(base_gpa, worker_alloc, run_io, dir, gate, budget);
                if (gate.entered.isSet()) return sum;
                gate.release.set(run_io);
                gate.exited.waitUncancelable(run_io);
            }
            return error.TestUnexpectedResult;
        }
    }.call;

    // Case 1: the final read boundary stalls past deadline; caller returns before the operation proceeds.
    var read_gate = BlockingGate{ .io = io, .target = .before_nvme_read };
    const read_sum = try runUntilEntered(false, gpa, gpa, io, tmp.dir, &read_gate);
    defer {
        read_gate.release.set(io);
        read_gate.exited.waitUncancelable(io);
    }
    try std.testing.expect(read_gate.entered.isSet() and !read_gate.exited.isSet() and read_sum.detached);
    try std.testing.expect(read_sum.result.timed_out and !read_sum.result.probed);
    try std.testing.expectEqual(hw_probe.fallback_nvme_bw_gbps, read_sum.result.nvme_bw_gbps);
    try std.testing.expect(read_sum.elapsed_ns < read_sum.budget_ns + 2 * std.time.ns_per_s);
    try std.testing.expect(read_sum.name_len > 0);
    read_gate.release.set(io);
    read_gate.exited.waitUncancelable(io);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, read_sum.name[0..read_sum.name_len], .{}));

    // Case 2: the sync boundary stalls; the caller closes its directory and arena before worker release.
    var sync_gate = BlockingGate{ .io = io, .target = .before_setup_sync };
    const sync_sum = try runUntilEntered(true, gpa, std.heap.page_allocator, io, tmp.dir, &sync_gate);
    defer {
        sync_gate.release.set(io);
        sync_gate.exited.waitUncancelable(io);
    }
    try std.testing.expect(sync_gate.entered.isSet() and !sync_gate.exited.isSet() and sync_sum.detached);
    try std.testing.expect(sync_sum.result.timed_out and !sync_sum.result.probed);
    try std.testing.expect(sync_sum.elapsed_ns < sync_sum.budget_ns + 2 * std.time.ns_per_s);
    try std.testing.expect(sync_sum.name_len > 0);
    sync_gate.release.set(io);
    sync_gate.exited.waitUncancelable(io);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, sync_sum.name[0..sync_sum.name_len], .{}));

    // Case 3: unsupported concurrency returns conservative fallback without running an unbounded inline probe.
    var single_threaded: std.Io.Threaded = .init_single_threaded;
    var rp_st = hw_probe.RealProbe{ .gpa = gpa, .io = single_threaded.io(), .dir = tmp.dir, .ram_passes = 1 };
    const r_st = try rp_st.runBounded(64 * 1024);
    try std.testing.expect(r_st.timed_out and !r_st.probed and rp_st.lastCreatedName().len == 0);
    try std.testing.expectEqual(hw_probe.fallback_ram_bw_gbps, r_st.ram_bw_gbps);
    try std.testing.expectEqual(hw_probe.fallback_nvme_bw_gbps, r_st.nvme_bw_gbps);

    var rp_no_conc = hw_probe.RealProbe{ .gpa = gpa, .io = io, .dir = tmp.dir, .ram_passes = 1, .use_concurrent_deadline = false };
    const r_no_conc = try rp_no_conc.runBounded(64 * 1024);
    try std.testing.expect(r_no_conc.timed_out and !r_no_conc.probed and rp_no_conc.lastCreatedName().len == 0);

    var rp_no_spawn = hw_probe.RealProbe{ .gpa = gpa, .io = io, .dir = tmp.dir, .ram_passes = 1, .force_spawn_unavailable = true };
    const r_no_spawn = try rp_no_spawn.runBounded(64 * 1024);
    try std.testing.expect(r_no_spawn.timed_out and !r_no_spawn.probed and rp_no_spawn.lastCreatedName().len == 0);

    const kept = try tmp.dir.readFileAlloc(io, ".tf-hw-probe.tmp", gpa, .limited(256));
    defer gpa.free(kept);
    try std.testing.expectEqualStrings(sentinel, kept);
}

test "hw probe: R01-4 pending cancellation during owned-file data read still deletes temp file" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const sentinel = "keep-sentinel-across-pending-cancel";
    try tmp.dir.writeFile(io, .{ .sub_path = ".tf-hw-probe.tmp", .data = sentinel });

    const CancelProbeCtx = struct {
        entered: std.Io.Event = .unset,
        wait_cancel: std.Io.Event = .unset,
        reached_stage: bool = false,
        observed_cancel: bool = false,
        still_pending_after_cleanup: bool = false,
        probe: hw_probe.RealProbe,

        fn onStage(raw: *anyopaque, stage_io: std.Io, stage: hw_probe.IoStage) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (stage != .during_nvme_read) return;
            self.reached_stage = true;
            self.entered.set(stage_io);
            self.wait_cancel.wait(stage_io) catch |err| {
                if (err == error.Canceled) {
                    self.observed_cancel = true;
                    stage_io.recancel();
                }
            };
        }

        fn runTask(self: *@This()) void {
            defer self.entered.set(self.probe.io);
            const be = self.probe.backend();
            _ = be.measureNvmeFn(be.ctx, 64 * 1024) catch {};
            self.probe.io.checkCancel() catch |err| {
                if (err == error.Canceled) self.still_pending_after_cleanup = true;
            };
        }
    };

    var ctx = CancelProbeCtx{
        .probe = .{
            .gpa = gpa,
            .io = io,
            .dir = tmp.dir,
            .ram_passes = 1,
            .max_duration_ns = 30 * std.time.ns_per_s,
            .forced_first_name = ".tf-hw-probe.tmp",
        },
    };
    ctx.probe.fault_hook = .{ .ctx = &ctx, .onStageFn = CancelProbeCtx.onStage };

    var fut = try io.concurrent(CancelProbeCtx.runTask, .{&ctx});
    ctx.entered.waitUncancelable(io);
    fut.cancel(io);

    try std.testing.expect(ctx.reached_stage and ctx.observed_cancel);
    try std.testing.expect(ctx.still_pending_after_cleanup);
    try std.testing.expect(ctx.probe.lastCreatedName().len > 0);
    try std.testing.expect(!std.mem.eql(u8, ".tf-hw-probe.tmp", ctx.probe.lastCreatedName()));
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, ctx.probe.lastCreatedName(), .{}));

    const kept = try tmp.dir.readFileAlloc(io, ".tf-hw-probe.tmp", gpa, .limited(256));
    defer gpa.free(kept);
    try std.testing.expectEqualStrings(sentinel, kept);
}

test "hw probe: bandwidth-informed fit ratings distinguish fast NVMe from slow storage" {
    const gpa = std.testing.allocator;
    const model = hw_probe.ModelFootprint{
        .name = "DeepSeek-V4.1-TFQ",
        .dense_shared_bytes = 6 * gib,
        .total_experts = 100,
        .expert_slab_bytes = 1 * gib,
        .kv_bytes_per_token = 32768,
        .context_tokens = 131072,
        .engram_table_bytes = 16 * gib,
    };

    const fast = try hw_probe.computeFitCard(.{
        .gpu_vram_bytes = 32 * gib,
        .gpu_reserve_bytes = 2 * gib,
        .ram_bytes = 64 * gib,
        .ram_reserve_bytes = 8 * gib,
        .nvme_free_bytes = 256 * gib,
        .probe = .{ .ram_bw_gbps = 68.4, .nvme_bw_gbps = 6.5, .probe_bytes = hw_probe.default_probe_bytes, .probed = true, .nvme_direct_io = true },
    }, model);
    try std.testing.expect(fast.fits and !fast.bw_limited);
    try std.testing.expectEqual(hw_probe.FitRating.M, fast.rating);

    const slow = try hw_probe.computeFitCard(.{
        .gpu_vram_bytes = 32 * gib,
        .gpu_reserve_bytes = 2 * gib,
        .ram_bytes = 64 * gib,
        .ram_reserve_bytes = 8 * gib,
        .nvme_free_bytes = 256 * gib,
        .probe = .{ .ram_bw_gbps = 68.4, .nvme_bw_gbps = 1.0, .probe_bytes = hw_probe.default_probe_bytes, .probed = true, .nvme_direct_io = true },
    }, model);
    try std.testing.expect(slow.fits and slow.bw_limited);
    try std.testing.expectEqual(hw_probe.FitRating.S, slow.rating);

    var term: std.Io.Writer.Allocating = .init(gpa);
    defer term.deinit();
    try hw_probe.writeTerminalCard(fast, &term.writer);
    try std.testing.expect(std.mem.indexOf(u8, term.written(), "RAM 68.4 GB/s, NVMe 6.5 GB/s (direct)") != null);
}

test "hetero gpu: T01-5 ceiling floor, 2x5090 + 1x4090 split, and R01-3 complete planSplit OOM sweep" {
    const gpa = std.testing.allocator;

    const small_gpu = hetero_gpu.GpuSpec{ .device_index = 0, .name = "Small", .vram_bytes = 1000, .min_headroom_bytes = 0, .pcie_bw_gbps = 32.0 };
    try std.testing.expectEqual(@as(u64, 900), hetero_gpu.requiredFloor(small_gpu, .{ .total_experts = 1, .expert_slab_bytes = 10, .total_kv_bytes = 0, .shared_replicated_bytes = 0, .total_layers = 1, .floor_fraction_num = 900, .floor_fraction_den = 1001 }));
    try std.testing.expectEqual(@as(u64, 334), hetero_gpu.requiredFloor(small_gpu, .{ .total_experts = 1, .expert_slab_bytes = 10, .total_kv_bytes = 0, .shared_replicated_bytes = 0, .total_layers = 1, .floor_fraction_num = 1, .floor_fraction_den = 3 }));
    try std.testing.expectError(error.InsufficientTotalVram, hetero_gpu.planSplit(gpa, &.{small_gpu}, .{ .total_experts = 1, .expert_slab_bytes = 10, .total_kv_bytes = 150, .shared_replicated_bytes = 0, .total_layers = 1, .floor_fraction_num = 900, .floor_fraction_den = 1001 }));

    const gpus_a = [_]hetero_gpu.GpuSpec{
        .{ .device_index = 2, .name = "RTX 4090", .vram_bytes = 24 * gib, .min_headroom_bytes = 2 * gib, .pcie_bw_gbps = 31.5 },
        .{ .device_index = 1, .name = "RTX 5090", .vram_bytes = 32 * gib, .min_headroom_bytes = 2 * gib, .pcie_bw_gbps = 63.0 },
        .{ .device_index = 0, .name = "RTX 5090", .vram_bytes = 32 * gib, .min_headroom_bytes = 2 * gib, .pcie_bw_gbps = 63.0 },
    };
    const gpus_b = [_]hetero_gpu.GpuSpec{ gpus_a[2], gpus_a[0], gpus_a[1] };
    const req = hetero_gpu.SplitRequest{
        .total_experts = 128,
        .expert_slab_bytes = 400 * 1024 * 1024,
        .total_kv_bytes = 12 * gib,
        .shared_replicated_bytes = 2 * gib,
        .total_layers = 64,
    };

    var plan_a = try hetero_gpu.planSplit(gpa, &gpus_a, req);
    defer plan_a.deinit();
    var plan_b = try hetero_gpu.planSplit(gpa, &gpus_b, req);
    defer plan_b.deinit();

    try std.testing.expectEqual(@as(u32, 128), plan_a.assigned_experts);
    try std.testing.expectEqual(@as(u64, 12 * gib), plan_a.assigned_kv_bytes);
    try std.testing.expect(plan_a.ranks[0].expert_count > plan_a.ranks[2].expert_count);
    for (plan_a.ranks, plan_b.ranks) |ra, rb| {
        try std.testing.expectEqual(ra.device_index, rb.device_index);
        try std.testing.expectEqual(ra.expert_count, rb.expert_count);
        try std.testing.expect(ra.headroom_bytes >= 2 * gib);
    }

    // R01-3: restore exhaustive OOM sweep across cands, weights, fracs, and ranks allocations.
    var h_fail: usize = 0;
    var h_failures: usize = 0;
    var h_ok = false;
    while (h_fail < 12) : (h_fail += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = h_fail, .resize_fail_index = 0 });
        if (hetero_gpu.planSplit(failing.allocator(), &gpus_a, req)) |*p| {
            var owned = p.*;
            owned.deinit();
            h_ok = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            h_failures += 1;
        }
    }
    try std.testing.expect(h_failures >= 4 and h_ok);
}

test "status json and RealProbe: R01-1 truthful direct_io flag and complete OOM sweeps" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const card = try hw_probe.computeFitCard(
        .{ .gpu_vram_bytes = 32 * gib, .gpu_reserve_bytes = 2 * gib, .ram_bytes = 64 * gib, .ram_reserve_bytes = 8 * gib, .nvme_free_bytes = 400 * gib, .probe = .{ .ram_bw_gbps = 72.5, .nvme_bw_gbps = 6.8, .probe_bytes = hw_probe.default_probe_bytes, .probed = true, .nvme_direct_io = true } },
        .{ .name = "DeepSeek-V4.1-TFQ", .dense_shared_bytes = 6 * gib, .total_experts = 100, .expert_slab_bytes = 1 * gib, .kv_bytes_per_token = 32768, .context_tokens = 131072, .engram_table_bytes = 20 * gib },
    );
    const gpus = [_]hetero_gpu.GpuSpec{
        .{ .device_index = 0, .name = "RTX 5090", .vram_bytes = 32 * gib, .min_headroom_bytes = 2 * gib, .pcie_bw_gbps = 63.0 },
    };
    var split = try hetero_gpu.planSplit(gpa, &gpus, .{ .total_experts = 16, .expert_slab_bytes = 512 * 1024 * 1024, .total_kv_bytes = 4 * gib, .shared_replicated_bytes = 2 * gib, .total_layers = 32 });
    defer split.deinit();

    // R01-1: when engram_direct_io is unset/false, JSON emits direct_io=false even if policy requested it.
    var snap = status_json.StatusSnapshot{
        .active = true,
        .model = card.model_name,
        .context_tokens = card.context_tokens,
        .census = .{
            .vram_hot_experts = card.vram_hot_experts,
            .ram_warm_experts = card.ram_warm_experts,
            .ssd_cold_experts = card.ssd_cold_experts,
            .total_experts = card.total_experts,
            .vram_hot_pct = card.vram_hot_pct,
            .ram_warm_pct = card.ram_warm_pct,
            .ssd_cold_pct = card.ssd_cold_pct,
            .vram_bytes = card.vram_bytes,
            .ram_bytes = card.ram_bytes,
            .ssd_bytes = card.ssd_bytes,
            .pinned_vram = 2,
            .pinned_ram = 1,
        },
        .telemetry = .{ .vram_hits = 800, .ram_hits = 150, .ssd_hits = 50, .promotions = 42, .evictions = 38, .bytes_moved = 512 * 1024 * 1024 },
        .elapsed_ns = 10 * std.time.ns_per_s,
        .engram = card.engram,
        .engram_direct_io = null,
        .fit_card = card,
        .hetero_ranks = split.ranks,
    };

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try status_json.writeStatusJsonPtr(&snap, gpa, &out.writer);

    const parsed_unapplied = try std.json.parseFromSlice(std.json.Value, gpa, out.written(), .{});
    defer parsed_unapplied.deinit();
    const eng_u = parsed_unapplied.value.object.get("engram_ssd").?.object;
    try std.testing.expect(!eng_u.get("direct_io").?.bool);
    try std.testing.expect(eng_u.get("requested_direct_io").?.bool);

    // Setting engram_direct_io=true from a live DirectFile handle emits direct_io=true.
    snap.engram_direct_io = true;
    var out2: std.Io.Writer.Allocating = .init(gpa);
    defer out2.deinit();
    try status_json.writeStatusJsonPtr(&snap, gpa, &out2.writer);
    const parsed_applied = try std.json.parseFromSlice(std.json.Value, gpa, out2.written(), .{});
    defer parsed_applied.deinit();
    try std.testing.expect(parsed_applied.value.object.get("engram_ssd").?.object.get("direct_io").?.bool);

    // Complete OOM sweep across both JSON rank staging and writer allocations (resize_fail_index = 0).
    var j_fail: usize = 0;
    var j_failures: usize = 0;
    var j_ok = false;
    while (j_fail < 32) : (j_fail += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = j_fail, .resize_fail_index = 0 });
        const fa = failing.allocator();
        var jout: std.Io.Writer.Allocating = .init(fa);
        defer jout.deinit();
        if (status_json.writeStatusJson(fa, snap, &jout.writer)) |_| {
            j_ok = true;
            break;
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory or err == error.WriteFailed);
            j_failures += 1;
        }
    }
    try std.testing.expect(j_failures > 0 and j_ok);

    // Complete OOM sweep inside RealProbe.runBounded with zero leaked buffers or leftover temp files.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var p_fail: usize = 0;
    var p_failures: usize = 0;
    var p_ok = false;
    while (p_fail < 12) : (p_fail += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = p_fail, .resize_fail_index = 0 });
        var exit_waiter = ExitWaiter{ .io = io };
        var rp = hw_probe.RealProbe{
            .gpa = failing.allocator(),
            .worker_gpa = failing.allocator(),
            .io = io,
            .dir = tmp.dir,
            .ram_passes = 1,
            .max_duration_ns = 30 * std.time.ns_per_s,
            .fault_hook = .{ .ctx = &exit_waiter, .onWorkerExitFn = ExitWaiter.onExit },
        };
        defer exit_waiter.waitIfDetached(rp.last_worker_detached);
        if (rp.runBounded(64 * 1024)) |res| {
            exit_waiter.waitIfDetached(rp.last_worker_detached);
            try std.testing.expect(res.probed and !res.timed_out and !rp.last_worker_detached);
            p_ok = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            p_failures += 1;
        }
        if (rp.lastCreatedName().len > 0) {
            try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, rp.lastCreatedName(), .{}));
        }
    }
    try std.testing.expect(p_failures >= 4 and p_ok);
    var iter_dir = try tmp.dir.openDir(io, ".", .{ .iterate = true });
    defer iter_dir.close(io);
    var it = iter_dir.iterate();
    try std.testing.expect((try it.next(io)) == null);
}
