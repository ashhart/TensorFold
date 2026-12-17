//! First-run hardware bandwidth micro-probe with isolated hard deadline and cancel-safe temp cleanup.

const std = @import("std");
const builtin = @import("builtin");
const cache = @import("cache.zig");
const direct_file = @import("direct_file.zig");
const fit_card = @import("fit_card.zig");
const bootstrap = @import("probe_bootstrap.zig");

const Allocator = std.mem.Allocator;

pub const gib = fit_card.gib;
pub const FitRating = fit_card.FitRating;
pub const HardwareSpec = fit_card.HardwareSpec;
pub const ModelFootprint = fit_card.ModelFootprint;
pub const FitCard = fit_card.FitCard;
pub const computeFitCard = fit_card.computeFitCard;
pub const formatContext = fit_card.formatContext;
pub const writeHeadline = fit_card.writeHeadline;
pub const writeTerminalCard = fit_card.writeTerminalCard;

/// Minimum allowed micro-probe transfer size (64 KiB).
pub const min_probe_bytes: usize = 64 * 1024;

/// Default micro-probe transfer size (4 MiB) for fast first-run startup.
pub const default_probe_bytes: usize = 4 * 1024 * 1024;

/// Hard upper cap for a single micro-probe transfer (16 MiB).
pub const max_probe_bytes: usize = 16 * 1024 * 1024;

/// Hard upper cap for RAM streaming probe passes.
pub const max_ram_passes: u32 = 16;

/// Default shared wall-clock budget for first-run hardware probing (2 seconds).
pub const default_max_duration_ns: u64 = 2 * std.time.ns_per_s;

/// Aligned chunk size used between write/read deadline checks (64 KiB).
const io_chunk_bytes: usize = 64 * 1024;

/// Conservative fallback RAM bandwidth returned when a probe exceeds its wall-clock budget.
pub const fallback_ram_bw_gbps: f64 = 40.0;

/// Conservative fallback NVMe read bandwidth returned when a probe exceeds its wall-clock budget.
pub const fallback_nvme_bw_gbps: f64 = 3.5;

var probe_name_seq = std.atomic.Value(u64).init(1);

/// Measured or injected host RAM and NVMe read bandwidths.
pub const ProbeResult = struct {
    ram_bw_gbps: f64,
    nvme_bw_gbps: f64,
    probe_bytes: usize,
    probed: bool,
    nvme_direct_io: bool = false,
    timed_out: bool = false,
};

/// RAM micro-probe sample carrying explicit timeout status.
pub const RamSample = struct { bw_gbps: f64, timed_out: bool = false };

/// Detailed NVMe probe measurement including truthful OS cache-bypass and timeout status.
pub const NvmeSample = struct { bw_gbps: f64, direct_io: bool, timed_out: bool = false };

/// Probe phase notified to optional deterministic test hooks.
pub const ProbePhase = enum(u8) { after_ram_pass, after_setup_write, after_setup_sync, after_nvme_read };

/// Optional clock and phase hook allowing zero-flake deterministic timeout tests.
pub const ProbeHooks = struct {
    ctx: *anyopaque,
    nowNsFn: *const fn (*anyopaque) u64,
    onPhaseFn: ?*const fn (*anyopaque, ProbePhase) void = null,
};

/// Blocking or cancellation test stage observed around real probe I/O operations.
pub const IoStage = enum(u8) {
    before_worker_setup,
    before_setup_sync,
    before_nvme_read,
    during_setup_write,
    during_setup_sync,
    during_nvme_read,
};

/// Optional test-only I/O fault observer injected into real probe stages and worker exit.
pub const IoFaultHook = struct {
    ctx: *anyopaque,
    onStageFn: ?*const fn (*anyopaque, std.Io, IoStage) void = null,
    onWorkerExitFn: ?*const fn (*anyopaque) void = null,
};

/// Injectable hardware probe backend allowing zero-flake deterministic unit tests.
pub const ProbeBackend = struct {
    ctx: *anyopaque,
    measureRamFn: *const fn (*anyopaque, usize) anyerror!RamSample,
    measureNvmeFn: *const fn (*anyopaque, usize) anyerror!NvmeSample,
    measureAllFn: ?*const fn (*anyopaque, usize) anyerror!ProbeResult = null,

    pub fn measure(self: ProbeBackend, probe_bytes: usize) !ProbeResult {
        if (probe_bytes < min_probe_bytes or probe_bytes > max_probe_bytes) return error.InvalidProbeSize;
        if (self.measureAllFn) |run_all| return run_all(self.ctx, probe_bytes);
        const ram = try self.measureRamFn(self.ctx, probe_bytes);
        if (!std.math.isFinite(ram.bw_gbps) or ram.bw_gbps <= 0.0) return error.InvalidMeasurement;
        if (ram.timed_out) {
            return .{
                .ram_bw_gbps = ram.bw_gbps,
                .nvme_bw_gbps = fallback_nvme_bw_gbps,
                .probe_bytes = probe_bytes,
                .probed = false,
                .nvme_direct_io = false,
                .timed_out = true,
            };
        }
        const nvme = try self.measureNvmeFn(self.ctx, probe_bytes);
        if (!std.math.isFinite(nvme.bw_gbps) or nvme.bw_gbps <= 0.0) return error.InvalidMeasurement;
        return .{
            .ram_bw_gbps = ram.bw_gbps,
            .nvme_bw_gbps = nvme.bw_gbps,
            .probe_bytes = probe_bytes,
            .probed = !nvme.timed_out,
            .nvme_direct_io = nvme.direct_io,
            .timed_out = nvme.timed_out,
        };
    }
};

/// Deterministic probe backend returning fixed bandwidth values for CI verification.
pub const FixedProbe = struct {
    ram_bw_gbps: f64,
    nvme_bw_gbps: f64,
    nvme_direct_io: bool = true,
    ram_timed_out: bool = false,
    timed_out: bool = false,
    ram_calls: u32 = 0,
    nvme_calls: u32 = 0,
    last_bytes: usize = 0,

    pub fn backend(self: *FixedProbe) ProbeBackend {
        return .{ .ctx = self, .measureRamFn = measureRam, .measureNvmeFn = measureNvme };
    }

    fn measureRam(ctx: *anyopaque, probe_bytes: usize) !RamSample {
        const self: *FixedProbe = @ptrCast(@alignCast(ctx));
        self.ram_calls += 1;
        self.last_bytes = probe_bytes;
        return .{ .bw_gbps = self.ram_bw_gbps, .timed_out = self.ram_timed_out };
    }

    fn measureNvme(ctx: *anyopaque, probe_bytes: usize) !NvmeSample {
        const self: *FixedProbe = @ptrCast(@alignCast(ctx));
        self.nvme_calls += 1;
        self.last_bytes = probe_bytes;
        return .{ .bw_gbps = self.nvme_bw_gbps, .direct_io = self.nvme_direct_io, .timed_out = self.timed_out };
    }
};

const RunCtx = struct {
    gpa: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    ram_passes: u32,
    max_duration_ns: u64,
    start_ns: ?u64 = null,
    hooks: ?ProbeHooks = null,
    fault_hook: ?IoFaultHook = null,
    forced_first_name: ?[]const u8 = null,
    created_name: *[64]u8,
    created_name_len: *std.atomic.Value(usize),
    cancel: *const std.atomic.Value(bool),
};

const ProbeJob = struct {
    worker_gpa: Allocator,
    dir: std.Io.Dir,
    aligned_bytes: usize,
    ram_passes: u32,
    max_duration_ns: u64,
    start_ns: u64,
    fault_hook: ?IoFaultHook = null,
    forced_name_len: usize = 0,
    forced_name_buf: [64]u8 = undefined,
    refs: std.atomic.Value(u32) = .init(2),
    cancel: std.atomic.Value(bool) = .init(false),
    done: std.Io.Event = .unset,
    created_name_len: std.atomic.Value(usize) = .init(0),
    created_name: [64]u8 = undefined,
    outcome: anyerror!ProbeResult = error.TimedOut,

    fn release(self: *ProbeJob) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const alloc = self.worker_gpa;
            alloc.destroy(self);
        }
    }
};

/// Bounded, exclusive-file, cache-bypassing real RAM and NVMe micro-probe.
pub const RealProbe = struct {
    gpa: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    ram_passes: u32 = 4,
    max_duration_ns: u64 = default_max_duration_ns,
    use_concurrent_deadline: bool = true,
    /// Custom worker allocators must be nonblocking, thread-safe, and outlive detached completion.
    worker_gpa: Allocator = std.heap.page_allocator,
    /// Synthetic-clock hooks run inline for deterministic tests and must not block.
    hooks: ?ProbeHooks = null,
    /// Fault-hook contexts must outlive their final worker callback.
    fault_hook: ?IoFaultHook = null,
    force_spawn_unavailable: bool = false,
    forced_first_name: ?[]const u8 = null,
    last_created_name_len: usize = 0,
    last_created_name: [64]u8 = undefined,

    pub fn backend(self: *RealProbe) ProbeBackend {
        return .{
            .ctx = self,
            .measureRamFn = measureRamCb,
            .measureNvmeFn = measureNvmeCb,
            .measureAllFn = runBoundedCb,
        };
    }

    /// Runs RAM and NVMe probes on an isolated worker enforcing a hard caller deadline.
    pub fn runBounded(self: *RealProbe, probe_bytes: usize) !ProbeResult {
        var watchdog: std.Io.Threaded = .init_single_threaded;
        const watch_io = watchdog.io();
        const start_ns = nowNs(watch_io, self.hooks);
        if (probe_bytes < min_probe_bytes or probe_bytes > max_probe_bytes) return error.InvalidProbeSize;
        if (self.ram_passes == 0 or self.ram_passes > max_ram_passes or self.max_duration_ns == 0) {
            return error.InvalidProbeConfig;
        }
        const aligned_bytes = std.mem.alignBackward(usize, probe_bytes, cache.direct_alignment);
        if (aligned_bytes < min_probe_bytes) return error.InvalidProbeSize;
        self.last_created_name_len = 0;

        if (self.hooks != null) {
            var cancel_flag = std.atomic.Value(bool).init(false);
            var name_len = std.atomic.Value(usize).init(0);
            defer self.last_created_name_len = name_len.load(.acquire);
            return runSharedCore(self.inlineCtx(&cancel_flag, &name_len), aligned_bytes);
        }

        if (builtin.single_threaded or !self.use_concurrent_deadline or self.force_spawn_unavailable or
            !bootstrap.supportsDeadline(self.io))
        {
            return fallbackResult(aligned_bytes);
        }
        return self.runIsolated(aligned_bytes, start_ns, watch_io);
    }

    pub fn lastCreatedName(self: *const RealProbe) []const u8 {
        return self.last_created_name[0..self.last_created_name_len];
    }

    fn runIsolated(self: *RealProbe, aligned_bytes: usize, start_ns: u64, watch_io: std.Io) !ProbeResult {
        var owned_dir = bootstrap.duplicateDir(self.dir) orelse return fallbackResult(aligned_bytes);
        const job = self.worker_gpa.create(ProbeJob) catch |err| {
            owned_dir.close(watch_io);
            return err;
        };
        job.* = .{
            .worker_gpa = self.worker_gpa,
            .dir = owned_dir,
            .aligned_bytes = aligned_bytes,
            .ram_passes = self.ram_passes,
            .max_duration_ns = self.max_duration_ns,
            .start_ns = start_ns,
            .fault_hook = self.fault_hook,
        };
        if (self.forced_first_name) |fname| {
            const n = @min(fname.len, job.forced_name_buf.len);
            @memcpy(job.forced_name_buf[0..n], fname[0..n]);
            job.forced_name_len = n;
        }

        const thread = std.Thread.spawn(.{}, workerMain, .{job}) catch {
            job.dir.close(watch_io);
            self.worker_gpa.destroy(job);
            return fallbackResult(aligned_bytes);
        };

        while (!job.done.isSet()) {
            const elapsed = elapsedSince(watch_io, null, start_ns);
            if (elapsed >= self.max_duration_ns) break;
            const rem_ns: i96 = @intCast(@min(self.max_duration_ns - elapsed, std.math.maxInt(i64)));
            job.done.waitTimeout(watch_io, .{
                .duration = .{ .raw = .fromNanoseconds(rem_ns), .clock = .awake },
            }) catch |err| switch (err) {
                error.Timeout => continue,
                error.Canceled => break,
            };
        }

        self.copyCreatedName(job);
        if (job.done.isSet()) {
            const outcome = job.outcome;
            thread.join();
            job.release();
            if (outcome) |res| {
                if (elapsedSince(watch_io, null, start_ns) >= self.max_duration_ns and !res.timed_out) {
                    var timed = res;
                    timed.timed_out = true;
                    timed.probed = false;
                    return timed;
                }
                return res;
            } else |err| return err;
        }

        job.cancel.store(true, .release);
        thread.detach();
        job.release();
        return fallbackResult(aligned_bytes);
    }

    fn copyCreatedName(self: *RealProbe, job: *const ProbeJob) void {
        const n = @min(job.created_name_len.load(.acquire), self.last_created_name.len);
        self.last_created_name_len = n;
        if (n > 0) @memcpy(self.last_created_name[0..n], job.created_name[0..n]);
    }

    fn inlineCtx(self: *RealProbe, cancel: *const std.atomic.Value(bool), name_len: *std.atomic.Value(usize)) RunCtx {
        return .{
            .gpa = self.gpa,
            .io = self.io,
            .dir = self.dir,
            .ram_passes = self.ram_passes,
            .max_duration_ns = self.max_duration_ns,
            .hooks = self.hooks,
            .fault_hook = self.fault_hook,
            .forced_first_name = self.forced_first_name,
            .created_name = &self.last_created_name,
            .created_name_len = name_len,
            .cancel = cancel,
        };
    }

    fn fallbackResult(aligned_bytes: usize) ProbeResult {
        return .{
            .ram_bw_gbps = fallback_ram_bw_gbps,
            .nvme_bw_gbps = fallback_nvme_bw_gbps,
            .probe_bytes = aligned_bytes,
            .probed = false,
            .nvme_direct_io = false,
            .timed_out = true,
        };
    }

    fn runBoundedCb(ctx: *anyopaque, probe_bytes: usize) !ProbeResult {
        const self: *RealProbe = @ptrCast(@alignCast(ctx));
        return self.runBounded(probe_bytes);
    }

    fn measureRamCb(ctx: *anyopaque, probe_bytes: usize) !RamSample {
        const self: *RealProbe = @ptrCast(@alignCast(ctx));
        if (self.ram_passes == 0 or self.ram_passes > max_ram_passes or self.max_duration_ns == 0) {
            return error.InvalidProbeConfig;
        }
        var cancel = std.atomic.Value(bool).init(false);
        var name_len = std.atomic.Value(usize).init(0);
        return runRamCore(self.inlineCtx(&cancel, &name_len), probe_bytes, nowNs(self.io, self.hooks));
    }

    fn measureNvmeCb(ctx: *anyopaque, probe_bytes: usize) !NvmeSample {
        const self: *RealProbe = @ptrCast(@alignCast(ctx));
        if (self.max_duration_ns == 0) return error.InvalidProbeConfig;
        var cancel = std.atomic.Value(bool).init(false);
        var name_len = std.atomic.Value(usize).init(0);
        defer self.last_created_name_len = name_len.load(.acquire);
        return runNvmeCore(self.inlineCtx(&cancel, &name_len), probe_bytes, nowNs(self.io, self.hooks));
    }
};

fn workerMain(job: *ProbeJob) void {
    var worker_threaded: std.Io.Threaded = .init_single_threaded;
    const wio = worker_threaded.io();
    const exit_fn = if (job.fault_hook) |fh| fh.onWorkerExitFn else null;
    const exit_ctx = if (job.fault_hook) |fh| fh.ctx else null;
    defer if (exit_fn) |cb| cb(exit_ctx.?);
    defer job.release();
    defer job.done.set(wio);
    defer job.dir.close(wio);

    notifyStage(job.fault_hook, wio, .before_worker_setup);
    if (job.cancel.load(.acquire) or elapsedSince(wio, null, job.start_ns) >= job.max_duration_ns) {
        job.outcome = RealProbe.fallbackResult(job.aligned_bytes);
        return;
    }
    const forced: ?[]const u8 = if (job.forced_name_len > 0) job.forced_name_buf[0..job.forced_name_len] else null;
    job.outcome = runSharedCore(.{
        .gpa = job.worker_gpa,
        .io = wio,
        .dir = job.dir,
        .ram_passes = job.ram_passes,
        .max_duration_ns = job.max_duration_ns,
        .start_ns = job.start_ns,
        .fault_hook = job.fault_hook,
        .forced_first_name = forced,
        .created_name = &job.created_name,
        .created_name_len = &job.created_name_len,
        .cancel = &job.cancel,
    }, job.aligned_bytes);
}

fn deleteOwnedTempUncancelable(io: std.Io, dir: std.Io.Dir, name: []const u8) void {
    const prev = io.swapCancelProtection(.blocked);
    defer _ = io.swapCancelProtection(prev);
    dir.deleteFile(io, name) catch {};
}

fn nowNs(io: std.Io, hooks: ?ProbeHooks) u64 {
    if (hooks) |h| return h.nowNsFn(h.ctx);
    const raw = std.Io.Clock.awake.now(io).toNanoseconds();
    return if (raw <= 0) 0 else @intCast(@min(raw, std.math.maxInt(u64)));
}

fn elapsedSince(io: std.Io, hooks: ?ProbeHooks, start_ns: u64) u64 {
    return nowNs(io, hooks) -| start_ns;
}

fn notifyPhase(hooks: ?ProbeHooks, phase: ProbePhase) void {
    if (hooks) |h| if (h.onPhaseFn) |cb| cb(h.ctx, phase);
}

fn notifyStage(fault_hook: ?IoFaultHook, io: std.Io, stage: IoStage) void {
    if (fault_hook) |fh| if (fh.onStageFn) |cb| cb(fh.ctx, io, stage);
}

fn overBudget(ctx: RunCtx, start_ns: u64) bool {
    return ctx.cancel.load(.acquire) or elapsedSince(ctx.io, ctx.hooks, start_ns) >= ctx.max_duration_ns;
}

fn runSharedCore(ctx: RunCtx, aligned_bytes: usize) !ProbeResult {
    const start_ns = ctx.start_ns orelse nowNs(ctx.io, ctx.hooks);
    const ram = try runRamCore(ctx, aligned_bytes, start_ns);
    if (ram.timed_out or overBudget(ctx, start_ns)) {
        return .{
            .ram_bw_gbps = ram.bw_gbps,
            .nvme_bw_gbps = fallback_nvme_bw_gbps,
            .probe_bytes = aligned_bytes,
            .probed = false,
            .nvme_direct_io = false,
            .timed_out = true,
        };
    }
    const nvme = try runNvmeCore(ctx, aligned_bytes, start_ns);
    const expired = nvme.timed_out or overBudget(ctx, start_ns);
    return .{
        .ram_bw_gbps = ram.bw_gbps,
        .nvme_bw_gbps = nvme.bw_gbps,
        .probe_bytes = aligned_bytes,
        .probed = !expired,
        .nvme_direct_io = nvme.direct_io,
        .timed_out = expired,
    };
}

fn runRamCore(ctx: RunCtx, probe_bytes: usize, budget_start: u64) !RamSample {
    const src = try ctx.gpa.alignedAlloc(u8, .fromByteUnits(64), probe_bytes);
    defer ctx.gpa.free(src);
    const dst = try ctx.gpa.alignedAlloc(u8, .fromByteUnits(64), probe_bytes);
    defer ctx.gpa.free(dst);
    for (src, 0..) |*b, i| b.* = @truncate((i *% 131) ^ (i >> 5));
    @memset(dst, 0);

    const ram_budget = @max(ctx.max_duration_ns / 2, 1);
    const t0 = nowNs(ctx.io, ctx.hooks);
    var acc: u8 = 0;
    var done_passes: u32 = 0;
    var timed_out = false;
    for (0..ctx.ram_passes) |p| {
        if (ctx.cancel.load(.acquire) or elapsedSince(ctx.io, ctx.hooks, budget_start) >= ram_budget) {
            timed_out = true;
            break;
        }
        var copied: usize = 0;
        while (copied < probe_bytes) {
            const step = @min(io_chunk_bytes, probe_bytes - copied);
            @memcpy(dst[copied .. copied + step], src[copied .. copied + step]);
            copied += step;
            if (copied < probe_bytes and overBudget(ctx, budget_start)) {
                timed_out = true;
                break;
            }
        }
        if (timed_out) break;
        acc ^= dst[(p * 997) % dst.len];
        std.mem.doNotOptimizeAway(&acc);
        std.mem.doNotOptimizeAway(dst.ptr);
        done_passes += 1;
        notifyPhase(ctx.hooks, .after_ram_pass);
        if (overBudget(ctx, budget_start)) {
            timed_out = true;
            break;
        }
    }
    if (done_passes == 0) return .{ .bw_gbps = fallback_ram_bw_gbps, .timed_out = true };
    const ns: f64 = @floatFromInt(@max(elapsedSince(ctx.io, ctx.hooks, t0), 1));
    const moved: f64 = @floatFromInt(@as(u64, probe_bytes) * @as(u64, done_passes) * 2);
    return .{ .bw_gbps = moved / ns, .timed_out = timed_out };
}

fn runNvmeCore(ctx: RunCtx, probe_bytes: usize, budget_start: u64) !NvmeSample {
    const aligned_bytes = std.mem.alignBackward(usize, probe_bytes, cache.direct_alignment);
    if (aligned_bytes == 0) return error.InvalidProbeSize;
    if (overBudget(ctx, budget_start)) {
        return .{ .bw_gbps = fallback_nvme_bw_gbps, .direct_io = false, .timed_out = true };
    }
    const buf = try ctx.gpa.alignedAlloc(u8, .fromByteUnits(cache.direct_alignment), aligned_bytes);
    defer ctx.gpa.free(buf);
    for (buf, 0..) |*b, i| b.* = @truncate((i *% 73) ^ 0x5A);

    var name_buf: [64]u8 = undefined;
    var created_name: ?[]const u8 = null;
    var created_file: ?std.Io.File = null;
    for (0..16) |attempt| {
        const candidate = if (attempt == 0 and ctx.forced_first_name != null)
            ctx.forced_first_name.?
        else blk: {
            const seq = probe_name_seq.fetchAdd(1, .monotonic);
            const ts = nowNs(ctx.io, ctx.hooks);
            break :blk try std.fmt.bufPrint(&name_buf, ".tf-hw-probe-{d}-{x}.tmp", .{ seq, ts ^ attempt });
        };
        const f = ctx.dir.createFile(ctx.io, candidate, .{ .exclusive = true }) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return err,
        };
        created_name = candidate;
        created_file = f;
        break;
    }
    const name = created_name orelse return error.ProbeTempCollision;
    const nlen = @min(name.len, ctx.created_name.len);
    @memcpy(ctx.created_name[0..nlen], name[0..nlen]);
    ctx.created_name_len.store(nlen, .release);
    defer deleteOwnedTempUncancelable(ctx.io, ctx.dir, name);

    // Write in aligned chunks so slow storage setup checks the shared deadline repeatedly.
    {
        const wf = created_file.?;
        defer wf.close(ctx.io);
        var written: usize = 0;
        while (written < aligned_bytes) {
            if (overBudget(ctx, budget_start)) {
                return .{ .bw_gbps = fallback_nvme_bw_gbps, .direct_io = false, .timed_out = true };
            }
            const step = @min(io_chunk_bytes, aligned_bytes - written);
            try wf.writeStreamingAll(ctx.io, buf[written .. written + step]);
            notifyStage(ctx.fault_hook, ctx.io, .during_setup_write);
            written += step;
            notifyPhase(ctx.hooks, .after_setup_write);
        }
        if (overBudget(ctx, budget_start)) {
            return .{ .bw_gbps = fallback_nvme_bw_gbps, .direct_io = false, .timed_out = true };
        }
        notifyStage(ctx.fault_hook, ctx.io, .before_setup_sync);
        try wf.sync(ctx.io);
        notifyStage(ctx.fault_hook, ctx.io, .during_setup_sync);
        notifyPhase(ctx.hooks, .after_setup_sync);
    }

    if (overBudget(ctx, budget_start)) {
        return .{ .bw_gbps = fallback_nvme_bw_gbps, .direct_io = false, .timed_out = true };
    }

    var df = try direct_file.DirectFile.openInDir(ctx.io, ctx.dir, name);
    defer df.close(ctx.io);

    const t0 = nowNs(ctx.io, ctx.hooks);
    var total_read: usize = 0;
    var timed_out = false;
    while (total_read < aligned_bytes) {
        if (overBudget(ctx, budget_start)) {
            timed_out = true;
            break;
        }
        const step = @min(io_chunk_bytes, aligned_bytes - total_read);
        notifyStage(ctx.fault_hook, ctx.io, .before_nvme_read);
        const got = try df.readPositionalAll(ctx.io, buf[total_read .. total_read + step], @intCast(total_read));
        notifyStage(ctx.fault_hook, ctx.io, .during_nvme_read);
        if (got < step) return error.UnexpectedEof;
        total_read += got;
        std.mem.doNotOptimizeAway(buf[total_read - 1]);
        notifyPhase(ctx.hooks, .after_nvme_read);
        if (overBudget(ctx, budget_start)) {
            timed_out = true;
            break;
        }
    }
    if (total_read == 0) {
        return .{ .bw_gbps = fallback_nvme_bw_gbps, .direct_io = df.isDirect(), .timed_out = true };
    }
    const ns: f64 = @floatFromInt(@max(elapsedSince(ctx.io, ctx.hooks, t0), 1));
    const moved: f64 = @floatFromInt(total_read);
    return .{ .bw_gbps = moved / ns, .direct_io = df.isDirect(), .timed_out = timed_out };
}
