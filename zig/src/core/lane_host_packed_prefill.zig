//! Live LaneHost multi-request packed prefill dispatch, descriptor validation, and empirical cost feedback.
const std = @import("std");
const lanes = @import("lanes");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const load = @import("lane_host_load.zig");
const pp = @import("packed_prefill/root.zig");

/// Per-lane ownership report updated by `PackedExecutor.execute` as lanes acquire or finish backend state.
pub const ExecutionReport = struct {
    owned_mask: u16 = 0,
    prefilled_mask: u16 = 0,

    pub fn markOwned(self: *ExecutionReport, lane: usize) void {
        self.owned_mask |= @as(u16, 1) << @intCast(lane);
    }

    pub fn markPrefilled(self: *ExecutionReport, lane: usize) void {
        const bit = @as(u16, 1) << @intCast(lane);
        self.owned_mask |= bit;
        self.prefilled_mask |= bit;
    }

    pub fn clearLane(self: *ExecutionReport, lane: usize) void {
        const bit = @as(u16, 1) << @intCast(lane);
        self.owned_mask &= ~bit;
        self.prefilled_mask &= ~bit;
    }

    pub fn isOwned(self: ExecutionReport, lane: usize) bool {
        return (self.owned_mask & (@as(u16, 1) << @intCast(lane))) != 0;
    }

    pub fn isPrefilled(self: ExecutionReport, lane: usize) bool {
        return (self.prefilled_mask & (@as(u16, 1) << @intCast(lane))) != 0;
    }
};

/// Optional family kernel hook receiving a validated `PackedPrefillBatch` with explicit partial-failure ownership.
pub const PackedExecutor = struct {
    ctx: *anyopaque,
    execute: *const fn (
        ctx: *anyopaque,
        batch: *const pp.PackedPrefillBatch,
        streams: []const *lanes.Stream,
        report: *ExecutionReport,
    ) anyerror!bool,
    rollback: ?*const fn (ctx: *anyopaque, streams: []const *lanes.Stream, owned_mask: u16) void = null,
};

pub const Stats = struct {
    cohorts_dispatched: u64 = 0,
    packed_lanes: u64 = 0,
    packed_tokens: u64 = 0,
    solo_fallbacks: u64 = 0,
    vision_fallbacks: u64 = 0,
    audio_fallbacks: u64 = 0,
    efficiency_fallbacks: u64 = 0,
    skew_fallbacks: u64 = 0,
    cost_fallbacks: u64 = 0,
    concurrency_disabled: u64 = 0,
    isolated_failures: u64 = 0,
    descriptor_rejects: u64 = 0,
    partial_rollbacks: u64 = 0,
};

pub const State = struct {
    enabled: bool = false,
    config: pp.PackerConfig = .{},
    shapes: []const pp.PackedShape = &pp.default_shapes,
    cost: pp.CostTracker = pp.CostTracker.init(pp.CostModel.moeBandwidthBound()),
    executor: ?PackedExecutor = null,
    stats: Stats = .{},

    pub fn enable(self: *State, cfg: pp.PackerConfig, model: pp.CostModel) void {
        self.enabled = true;
        self.config = cfg;
        self.cost = pp.CostTracker.init(model);
        self.stats = .{};
    }

    pub fn disable(self: *State) void {
        self.enabled = false;
    }

    pub fn setShapes(self: *State, shapes: []const pp.PackedShape) void {
        self.shapes = shapes;
    }

    pub fn setExecutor(self: *State, exec: ?PackedExecutor) void {
        self.executor = exec;
    }

    pub fn active(self: *const State, h: *const LaneHost) bool {
        return self.enabled and self.config.effectiveConcurrency() >= pp.min_batch and h.info_.lanes >= pp.min_batch;
    }

    pub fn canBatch(self: *const State, h: *const LaneHost) bool {
        if (!self.active(h)) return false;
        if (self.executor != null) return true;
        if (!h.core.batchesPrompts()) return false;
        if (h.core.fills() and h.core.backend.vtable.many_rows == 0) return false;
        return true;
    }

    /// Compare solo backend work with packed backend work without charging idle time to the solo EMA.
    pub fn notePrefilled(self: *State, job: *const Job, filled_new: usize, elapsed_ns: u64) void {
        if (!self.enabled or job.packed_pass or filled_new == 0 or elapsed_ns == 0) return;
        const r = job.request;
        if (r.scope != 0 or r.mongrel_kv != null or r.images.len > 0 or r.audios.len > 0 or r.promptOnly()) return;
        if (job.stream.cached > 0 and !self.config.allow_resumed) return;
        const toks: u32 = @intCast(@min(filled_new, std.math.maxInt(u32)));
        if (self.cost.solo_ema[pp.CostTracker.soloBucket(toks)].samples == 0) {
            std.log.info("packed prefill: measured solo {d} input tokens in {d} ns", .{ toks, elapsed_ns });
        }
        self.cost.observeSolo(toks, elapsed_ns);
    }
};

/// Expose the existing cohort planner only to hosts that can actually run native batched prefill.
pub fn configureFromEnv(h: *LaneHost) !void {
    if (h.packed_prefill.enabled) return;
    const enabled = try @import("sys").environment.read(bool, "TF_PACKED_PREFILL", false);
    if (!enabled) return;
    if (configureNative(h)) {
        std.log.info("packed prefill: cohort admission enabled", .{});
    } else {
        std.log.warn("TF_PACKED_PREFILL=1: native batch admission unavailable, keeping ordinary prefill", .{});
    }
}

pub fn configureNative(h: *LaneHost) bool {
    const vtable = h.core.backend.vtable;
    if (h.rounds != null or h.info_.lanes < pp.min_batch or !h.core.batchesPrompts()) return false;
    if (h.core.fills() and vtable.many_rows == 0) return false;
    if (vtable.many_streams == 1 or vtable.many_max == 1) return false;
    h.packed_prefill.enable(.{ .allow_resumed = vtable.many_resumed }, pp.CostModel.moeBandwidthBound());
    return true;
}

const Pending = struct {
    job: *Job,
    began: i96,
};

/// Admits pending requests into cohort-packed prefill batches with fail-closed solo fallback and EMA tracking.
pub fn admitMany(h: *LaneHost) bool {
    var pending: std.ArrayList(Pending) = .empty;
    defer pending.deinit(h.gpa);
    var took = false;

    const eff_cfg = effectiveConfig(h);
    const take_cap = takeLimit(h, eff_cfg);
    while (take_cap == 0 or pending.items.len < take_cap) {
        const job = switch (h.takeJob()) {
            .none => break,
            .failed => {
                took = true;
                continue;
            },
            .job => |j| j,
        };
        took = true;
        const at = h.setup(job) orelse continue;
        // Scoped and MongrelKV requests use the ordinary launch path's explicit restore check.
        if (job.request.scope != 0 or job.request.mongrel_kv != null or h.startsAlone(job)) {
            _ = h.launch(job, at);
            continue;
        }
        pending.append(h.gpa, .{ .job = job, .began = at }) catch {
            _ = h.launch(job, at);
        };
    }

    if (pending.items.len == 0) return took;
    if (pending.items.len == 1) {
        h.packed_prefill.stats.solo_fallbacks += 1;
        _ = h.launch(pending.items[0].job, pending.items[0].began);
        return took;
    }

    const offers = h.gpa.alloc(pp.PrefillOffer, pending.items.len) catch {
        launchAllSolo(h, pending.items);
        return took;
    };
    defer h.gpa.free(offers);

    for (pending.items, offers, 0..) |p, *o, i| {
        const total: u32 = @intCast(@min(p.job.stream.prompt().len, std.math.maxInt(u32)));
        const cached: u32 = if (p.job.stream.reuse.saved != null) @min(p.job.stream.reuse.at, total) else 0;
        o.* = .{
            .offer_index = @intCast(i),
            .request_id = p.job.id,
            .total_prompt_tokens = total,
            .cached_prefix_tokens = cached,
            .uncached_tokens = total -| cached,
            .has_vision = p.job.request.images.len > 0,
            .has_audio = p.job.request.audios.len > 0,
            .is_background = p.job.request.background,
            .prompt_only = p.job.stream.promptOnly(),
            .cancelled = p.job.stream.isCancelled(),
            .arrival_seq = p.job.seq,
            .age_ticks = @intCast(@min(p.job.fill_wait, std.math.maxInt(u32))),
        };
    }

    var plan = pp.planCohorts(h.gpa, offers, h.packed_prefill.shapes, eff_cfg, &h.packed_prefill.cost) catch {
        launchAllSolo(h, pending.items);
        return took;
    };
    defer plan.deinit(h.gpa);

    for (plan.cohorts.items) |cohort| {
        dispatchCohort(h, &cohort, pending.items);
    }
    for (plan.solo.items) |s| {
        recordFallback(&h.packed_prefill.stats, s.reason);
        const p = pending.items[s.offer_index];
        _ = h.launch(p.job, p.began);
    }
    return took;
}

fn effectiveConfig(h: *const LaneHost) pp.PackerConfig {
    var cfg = h.packed_prefill.config;
    var conc: u32 = @min(cfg.max_concurrency, h.info_.lanes);
    if (h.memory_lanes) |m| conc = @min(conc, @as(u32, @intCast(@min(m, std.math.maxInt(u32)))));
    if (h.packed_prefill.executor == null) {
        const vt = h.core.backend.vtable;
        if (vt.many_streams > 0) conc = @min(conc, vt.many_streams);
        if (h.core.fills() and vt.many_rows > 0) {
            const row_lim = if (h.core.live.items.len > 0) @min(vt.many_rows, 512) else vt.many_rows;
            cfg.max_token_budget = @min(cfg.max_token_budget, row_lim);
        }
        if (!vt.many_resumed) cfg.allow_resumed = false;
    }
    cfg.max_concurrency = conc;
    return cfg;
}

fn takeLimit(h: *const LaneHost, cfg: pp.PackerConfig) usize {
    const many_max = h.core.backend.vtable.many_max;
    const conc: usize = cfg.effectiveConcurrency();
    if (many_max > 0) return @min(@as(usize, many_max), conc);
    return conc;
}

fn launchAllSolo(h: *LaneHost, pending: []const Pending) void {
    for (pending) |p| {
        h.packed_prefill.stats.solo_fallbacks += 1;
        _ = h.launch(p.job, p.began);
    }
}

fn recordFallback(stats: *Stats, reason: pp.RejectReason) void {
    stats.solo_fallbacks += 1;
    switch (reason) {
        .vision_fallback => stats.vision_fallbacks += 1,
        .audio_fallback => stats.audio_fallbacks += 1,
        .padding_inefficient => stats.efficiency_fallbacks += 1,
        .skew_rejected => stats.skew_fallbacks += 1,
        .cost_unprofitable => stats.cost_fallbacks += 1,
        .concurrency_disabled => stats.concurrency_disabled += 1,
        else => {},
    }
}

fn dispatchCohort(h: *LaneHost, cohort: *const pp.Cohort, pending: []const Pending) void {
    const n: usize = cohort.lane_count;
    var inputs: [pp.max_batch]pp.LaneInput = undefined;
    var cohort_jobs: [pp.max_batch]*Job = undefined;
    var cohort_began: [pp.max_batch]i96 = undefined;
    var streams: [pp.max_batch]*lanes.Stream = undefined;
    var errs: [pp.max_batch]?anyerror = @splat(null);
    var done: [pp.max_batch]bool = @splat(false);

    var kv_cursor: u64 = 0;
    for (cohort.offers(), 0..) |idx, i| {
        const p = pending[idx];
        const prompt = p.job.stream.prompt();
        const cached = cohort.cached_lens[i];
        const tail = prompt[cached..];
        const cap: u64 = @as(u64, @intCast(prompt.len)) + @as(u64, p.job.request.max_tokens) + 1;
        cohort_jobs[i] = p.job;
        cohort_began[i] = p.began;
        streams[i] = &p.job.stream;
        inputs[i] = .{
            .request_id = p.job.id,
            .lane_id = @intCast(i),
            .offer_index = idx,
            .tokens = tail,
            .pos_offset = cached,
            .kv_base = kv_cursor,
            .kv_capacity = cap,
            .has_vision = p.job.request.images.len > 0,
            .has_audio = p.job.request.audios.len > 0,
        };
        kv_cursor += cap;
    }

    var batch = pp.PackedPrefillBatch.build(h.gpa, cohort.shape, inputs[0..n], .{}) catch {
        h.packed_prefill.stats.descriptor_rejects += 1;
        for (cohort_jobs[0..n], cohort_began[0..n]) |job, at| {
            h.packed_prefill.stats.solo_fallbacks += 1;
            _ = h.launch(job, at);
        }
        return;
    };
    defer batch.deinit(h.gpa);

    for (cohort_jobs[0..n]) |job| job.packed_pass = true;
    const t0 = load.clock(h);
    var ran_packed = true;
    if (h.packed_prefill.executor) |exec| {
        switch (runExecutor(h, exec, &batch, streams[0..n], errs[0..n], done[0..n])) {
            .completed => {},
            .failed_all => ran_packed = false,
            .fallback_solo => {
                for (cohort_jobs[0..n], cohort_began[0..n]) |job, at| {
                    job.packed_pass = false;
                    h.packed_prefill.stats.solo_fallbacks += 1;
                    _ = h.launch(job, at);
                }
                return;
            },
        }
    } else {
        ran_packed = h.core.addStreamsBatched(streams[0..n], errs[0..n], done[0..n]) == n;
        // The per-stream elapsed times are measured after this group, so declined groups cannot train solo timings.
        if (!ran_packed) h.packed_prefill.stats.solo_fallbacks += n;
    }
    const elapsed_ns: i96 = @max(1, load.clock(h) - t0);
    load.creditBatch(h, cohort_jobs[0..n], done[0..n], t0);

    var statuses: [pp.max_batch]pp.LaneStatus = undefined;
    var commits: [pp.max_batch]pp.LaneCommit = undefined;
    var ok_lanes: usize = 0;
    for (errs[0..n], 0..) |err, i| {
        if (err) |e| {
            statuses[i] = if (e == error.Cancelled) .cancelled else .failed;
            h.packed_prefill.stats.isolated_failures += 1;
        } else {
            statuses[i] = .ok;
            ok_lanes += 1;
        }
    }
    batch.commitConsumedTokens(statuses[0..n], commits[0..n]) catch {};

    if (ran_packed and ok_lanes >= pp.min_batch) {
        if (ok_lanes == n) h.packed_prefill.cost.observePacked(cohort.shape.id, batch.active_tokens, batch.lane_count, @intCast(elapsed_ns));
        if (h.packed_prefill.stats.cohorts_dispatched == 0 and h.packed_prefill.executor == null) {
            std.log.info("packed prefill: backend accepted {d} prompts and {d} input tokens in {d} ns", .{ n, batch.active_tokens, elapsed_ns });
        }
        h.packed_prefill.stats.cohorts_dispatched += 1;
        h.packed_prefill.stats.packed_lanes += ok_lanes;
        for (commits[0..n]) |c| h.packed_prefill.stats.packed_tokens += c.consumed_tokens;
    }

    for (cohort_jobs[0..n], cohort_began[0..n], errs[0..n]) |job, at, err| {
        if (err) |e| {
            _ = h.failedPass(job, e);
            continue;
        }
        if (job.refusesHandover()) {
            _ = h.drop(job, job.refusedReason());
            continue;
        }
        h.prefilled(job, at);
        _ = h.deliver(job);
    }
}

const ExecutorOutcome = enum { completed, fallback_solo, failed_all };

fn runExecutor(
    h: *LaneHost,
    exec: PackedExecutor,
    batch: *const pp.PackedPrefillBatch,
    streams: []const *lanes.Stream,
    errs: []?anyerror,
    done: []bool,
) ExecutorOutcome {
    h.core.settle() catch |err| {
        for (errs) |*x| x.* = err;
        return .failed_all;
    };
    const all_mask: u16 = @intCast((@as(u32, 1) << @intCast(streams.len)) - 1);
    var report: ExecutionReport = .{};
    const accepted = exec.execute(exec.ctx, batch, streams, &report) catch |err| {
        // Release every lane reported as owned, or defensively all cohort lanes if an executor errored unreported.
        const mask: u16 = if (report.owned_mask != 0) (report.owned_mask & all_mask) else all_mask;
        rollbackStreams(h, exec, streams, mask);
        std.log.warn("packed prefill executor ({d} lanes): {s}; rolled back 0x{x} before solo retry", .{ streams.len, @errorName(err), mask });
        return .fallback_solo;
    };
    if (!accepted) {
        const mask: u16 = report.owned_mask & all_mask;
        if (mask != 0) rollbackStreams(h, exec, streams, mask);
        return .fallback_solo;
    }
    const tracked = report.prefilled_mask != 0 or report.owned_mask != 0;
    const prefilled: u16 = if (tracked) (report.prefilled_mask & all_mask) else all_mask;
    const unprefilled_owned: u16 = if (tracked) ((report.owned_mask & ~prefilled) & all_mask) else 0;
    if (unprefilled_owned != 0) rollbackStreams(h, exec, streams, unprefilled_owned);
    for (streams, errs, done, 0..) |s, *x, *d, i| {
        const bit = @as(u16, 1) << @intCast(i);
        if ((prefilled & bit) == 0) {
            d.* = false;
            x.* = if (s.isCancelled()) error.Cancelled else error.PrefillFailed;
            continue;
        }
        d.* = true;
        h.core.opened(s) catch |err| {
            x.* = err;
        };
    }
    return .completed;
}

fn rollbackStreams(h: *LaneHost, exec: PackedExecutor, streams: []const *lanes.Stream, mask: u16) void {
    if (mask == 0) return;
    if (exec.rollback) |rb| {
        rb(exec.ctx, streams, mask);
    } else {
        for (streams, 0..) |s, i| {
            if ((mask & (@as(u16, 1) << @intCast(i))) != 0) h.core.backend.release(s);
        }
    }
    for (streams, 0..) |s, i| {
        if ((mask & (@as(u16, 1) << @intCast(i))) == 0) continue;
        s.cached = 0;
        s.reuse_failed = false;
        s.fill_at.store(if (s.reuse.saved != null) s.reuse.at else 0, .release);
    }
    h.packed_prefill.stats.partial_rollbacks += 1;
}
