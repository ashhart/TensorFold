//! Opt-in self-healing memory pressure governor coordinating hysteresis, committed prefill, and backpressure.
const std = @import("std");
const Allocator = std.mem.Allocator;
const pressure = @import("pressure.zig");
const prefill = @import("prefill.zig");
const policy = @import("policy.zig");
const rapid_drop = @import("rapid_drop.zig");

pub const PressureStage = pressure.PressureStage;
pub const MemoryTelemetry = pressure.MemoryTelemetry;
pub const HysteresisConfig = pressure.HysteresisConfig;
pub const SampleOutcome = pressure.SampleOutcome;
pub const PressureMachine = pressure.PressureMachine;
pub const PrefillLedger = prefill.PrefillLedger;
pub const PrefillSession = prefill.PrefillSession;
pub const RollbackReceipt = prefill.RollbackReceipt;
pub const SnapshotPool = policy.SnapshotPool;
pub const EvictedSnapshot = policy.EvictedSnapshot;
pub const DecodeRegistry = policy.DecodeRegistry;
pub const AdmissionRequest = policy.AdmissionRequest;
pub const AdmissionDecision = policy.AdmissionDecision;
pub const BackpressureResponse = policy.BackpressureResponse;
pub const RapidDropConfig = rapid_drop.RapidDropConfig;
pub const RapidDropOutcome = rapid_drop.RapidDropOutcome;
pub const RapidDropGuard = rapid_drop.RapidDropGuard;

pub const GovernorError = pressure.ConfigError || prefill.PrefillError ||
    policy.PolicyError || rapid_drop.RapidDropError;

/// Opt-in governor configuration; default (`enabled = false`, `total_budget_bytes = 0`) has zero overhead.
pub const GovernorConfig = struct {
    enabled: bool = false,
    total_budget_bytes: u64 = 0,
    hysteresis: HysteresisConfig = .{},
    rapid_drop: RapidDropConfig = .{},
    min_retry_after_s: u32 = 1,
    max_retry_after_s: u32 = 30,

    pub fn active(total_budget_bytes: u64) GovernorConfig {
        return .{
            .enabled = total_budget_bytes > 0,
            .total_budget_bytes = total_budget_bytes,
        };
    }

    pub fn isEnabled(self: GovernorConfig) bool {
        return self.enabled and self.total_budget_bytes > 0;
    }

    pub fn validate(self: GovernorConfig) (pressure.ConfigError || rapid_drop.RapidDropError)!void {
        if (!self.isEnabled()) return;
        try self.hysteresis.validate();
        try self.rapid_drop.validate();
    }
};

/// Ordered report of every deterministic shedding action taken during one governor reconcile pass.
pub const ReconcileReport = struct {
    initial_stage: PressureStage = .normal,
    final_stage: PressureStage = .normal,
    initial_pressure_bps: u16 = 0,
    final_pressure_bps: u16 = 0,
    evicted_snapshots: std.ArrayListUnmanaged(EvictedSnapshot) = .empty,
    paused_prefills: std.ArrayListUnmanaged(RollbackReceipt) = .empty,
    reclaimed_snapshot_bytes: u64 = 0,
    reclaimed_prefill_scratch_bytes: u64 = 0,
    preserved_committed_prefill_tokens: u64 = 0,
    active_decode_streams_preserved: usize = 0,
    aborted_decode_streams: usize = 0,
    backpressure_active: bool = false,
    suggested_retry_after_s: u32 = 0,

    pub fn deinit(self: *ReconcileReport, a: Allocator) void {
        self.evicted_snapshots.deinit(a);
        self.paused_prefills.deinit(a);
        self.* = undefined;
    }

    pub fn totalReclaimedBytes(self: *const ReconcileReport) u64 {
        return self.reclaimed_snapshot_bytes +| self.reclaimed_prefill_scratch_bytes;
    }
};

/// Cumulative counters exposed for observability and verification.
pub const GovernorStats = struct {
    reconciles: u64 = 0,
    snapshots_evicted: u64 = 0,
    snapshot_bytes_reclaimed: u64 = 0,
    prefills_paused: u64 = 0,
    prefill_scratch_bytes_reclaimed: u64 = 0,
    admissions_allowed: u64 = 0,
    admissions_rejected_503: u64 = 0,
    aborted_decode_streams: u64 = 0,
};

/// Self-healing memory pressure governor preserving healthy decode streams and committed prefill progress.
pub const Governor = struct {
    config: GovernorConfig,
    machine: PressureMachine,
    rapid_drop_guard: RapidDropGuard = .{},
    snapshots: SnapshotPool = .{},
    prefills: PrefillLedger = .{},
    decodes: DecodeRegistry = .{},
    stats: GovernorStats = .{},

    pub fn init(config: GovernorConfig) (pressure.ConfigError || rapid_drop.RapidDropError)!Governor {
        try config.validate();
        const machine = if (config.isEnabled())
            try PressureMachine.init(config.hysteresis)
        else
            PressureMachine{ .config = config.hysteresis };
        const rd = if (config.isEnabled())
            try RapidDropGuard.init(config.rapid_drop)
        else
            RapidDropGuard{};
        return .{
            .config = config,
            .machine = machine,
            .rapid_drop_guard = rd,
        };
    }

    /// Feeds one timestamped memory telemetry sample into the rapid-RAM-drop cooldown detector.
    pub fn observeRapidDrop(
        self: *Governor,
        a: Allocator,
        now_ms: u64,
        telemetry: MemoryTelemetry,
    ) Allocator.Error!RapidDropOutcome {
        if (!self.isEnabled()) return .{};
        return self.rapid_drop_guard.observe(a, now_ms, telemetry);
    }

    /// Zero-overhead default constructor: disabled until explicitly configured with a positive budget.
    pub fn initDisabled() Governor {
        return .{
            .config = .{},
            .machine = .{ .config = .{} },
        };
    }

    pub fn deinit(self: *Governor, a: Allocator) void {
        self.rapid_drop_guard.deinit(a);
        self.snapshots.deinit(a);
        self.prefills.deinit(a);
        self.decodes.deinit(a);
        self.* = undefined;
    }

    pub fn isEnabled(self: *const Governor) bool {
        return self.config.isEnabled();
    }

    pub fn currentStage(self: *const Governor) PressureStage {
        if (!self.isEnabled()) return .normal;
        return self.machine.currentStage();
    }

    /// Builds exact byte telemetry from tracked decode KV, committed prefill KV, snapshots, and scratch.
    pub fn measureTelemetry(self: *const Governor, other_reserved_bytes: u64) MemoryTelemetry {
        return .{
            .total_budget_bytes = self.config.total_budget_bytes,
            .active_kv_bytes = self.decodes.totalKvBytes() +| self.prefills.committedBytes(),
            .prefix_cache_bytes = self.snapshots.totalBytes(),
            .inflight_prefill_bytes = self.prefills.inflightScratchBytes(),
            .other_reserved_bytes = other_reserved_bytes,
        };
    }

    /// Evaluates admission against current stage and projected post-admission pressure before hitting OOM.
    pub fn checkAdmission(
        self: *Governor,
        req: AdmissionRequest,
        other_reserved_bytes: u64,
    ) AdmissionDecision {
        if (!self.isEnabled()) return .admit;
        const tel = self.measureTelemetry(other_reserved_bytes);
        return self.checkAdmissionWithTelemetry(req, tel);
    }

    /// Evaluates admission using caller-supplied measured telemetry; never aborts running decode streams.
    pub fn checkAdmissionWithTelemetry(
        self: *Governor,
        req: AdmissionRequest,
        telemetry: MemoryTelemetry,
    ) AdmissionDecision {
        if (!self.isEnabled()) return .admit;
        if (req.kind == .decode_continuation) {
            self.stats.admissions_allowed += 1;
            return .admit;
        }
        const stage = self.machine.currentStage();
        const cur_bps = telemetry.pressureBps();
        const proj_bps = telemetry.projectedPressureBps(req.estimated_bytes);
        const h = self.config.hysteresis;

        if (stage == .critical) {
            return self.rejectAdmission(.pressure_critical, stage, cur_bps, proj_bps);
        }
        if (self.rapid_drop_guard.isCooldownActive()) {
            self.stats.admissions_rejected_503 += 1;
            const hold_s = self.rapid_drop_guard.remainingRetryAfterSeconds(self.rapid_drop_guard.last_ts_ms);
            const retry = @max(hold_s, @max(self.config.min_retry_after_s, 1));
            return .{
                .reject = .{
                    .http_status = 503,
                    .retry_after_seconds = retry,
                    .reason = .rapid_ram_drop_cooldown,
                    .stage = stage,
                    .pressure_bps = cur_bps,
                    .projected_pressure_bps = proj_bps,
                },
            };
        }
        if (proj_bps >= h.oom_guard_bps or proj_bps >= h.critical_enter_bps) {
            return self.rejectAdmission(.projected_oom, stage, cur_bps, proj_bps);
        }
        if (stage == .shed) {
            return self.rejectAdmission(.pressure_shed, stage, cur_bps, proj_bps);
        }
        if (req.kind == .prefill and proj_bps >= h.shed_enter_bps) {
            return self.rejectAdmission(.prefill_paused, stage, cur_bps, proj_bps);
        }
        self.stats.admissions_allowed += 1;
        return .admit;
    }

    fn rejectAdmission(
        self: *Governor,
        reason: policy.BackpressureReason,
        stage: PressureStage,
        cur_bps: u16,
        proj_bps: u16,
    ) AdmissionDecision {
        self.stats.admissions_rejected_503 += 1;
        const effective_bps = @max(cur_bps, proj_bps);
        const retry = policy.computeRetryAfter(
            stage,
            effective_bps,
            self.config.hysteresis,
            self.config.min_retry_after_s,
            self.config.max_retry_after_s,
        );
        return .{
            .reject = .{
                .http_status = 503,
                .retry_after_seconds = retry,
                .reason = reason,
                .stage = stage,
                .pressure_bps = cur_bps,
                .projected_pressure_bps = proj_bps,
            },
        };
    }

    /// Runs one ordered self-healing reconcile step using live tracked telemetry plus `other_reserved_bytes`.
    pub fn reconcile(
        self: *Governor,
        a: Allocator,
        other_reserved_bytes: u64,
        reclaimed_pages: ?*std.ArrayListUnmanaged(u32),
    ) GovernorError!ReconcileReport {
        if (!self.isEnabled()) return .{};
        return self.reconcileWithBaseTelemetry(a, self.measureTelemetry(other_reserved_bytes), reclaimed_pages);
    }

    /// Plans shedding with durable pending records; only owner acknowledgments reduce measured resource bytes.
    pub fn reconcileWithBaseTelemetry(
        self: *Governor,
        a: Allocator,
        initial_telemetry: MemoryTelemetry,
        reclaimed_pages: ?*std.ArrayListUnmanaged(u32),
    ) GovernorError!ReconcileReport {
        if (!self.isEnabled()) return .{};
        var report: ReconcileReport = .{
            .active_decode_streams_preserved = self.decodes.count(),
            .aborted_decode_streams = 0,
        };
        errdefer report.deinit(a);

        // Every fallible reservation precedes registry, machine, statistics and output mutations.
        try report.evicted_snapshots.ensureTotalCapacity(a, self.snapshots.count());
        try report.paused_prefills.ensureTotalCapacity(a, self.prefills.sessions.count());
        var pages: usize = 0;
        var sessions = self.prefills.sessions.valueIterator();
        while (sessions.next()) |sess| if (sess.staged) |staged| {
            pages = std.math.add(usize, pages, staged.scratch_page_ids.len) catch return error.OutOfMemory;
        };
        if (reclaimed_pages) |out| try out.ensureUnusedCapacity(a, pages);
        var tel = initial_telemetry;
        var snapshots = self.snapshots.entries.valueIterator();
        while (snapshots.next()) |entry| if (entry.pending_reclaim) {
            report.evicted_snapshots.appendAssumeCapacity(.{
                .snapshot_id = entry.snapshot_id,
                .reclaimed_bytes = entry.bytes,
            });
            tel.prefix_cache_bytes -|= entry.bytes;
        };
        sessions = self.prefills.sessions.valueIterator();
        while (sessions.next()) |sess| if (sess.pending_reclaim) {
            report.paused_prefills.appendAssumeCapacity(sess.pendingReceipt());
            tel.inflight_prefill_bytes -|= sess.scratchBytes();
            if (reclaimed_pages) |out| if (sess.staged) |staged|
                out.appendSliceAssumeCapacity(staged.scratch_page_ids);
        };
        const initial_sample = self.machine.sample(initial_telemetry);
        self.stats.reconciles += 1;
        report.initial_stage = initial_sample.stage;
        report.initial_pressure_bps = initial_sample.pressure_bps;

        const h = self.config.hysteresis;
        if (initial_sample.stage.isAtLeast(.warn)) {
            const snap_target_bps = switch (initial_sample.stage) {
                .normal, .warn, .critical => h.warn_exit_bps,
                .shed => h.shed_exit_bps,
            };
            while (tel.pressureBps() > snap_target_bps) {
                const evicted = self.snapshots.evictNextIdle() orelse break;
                report.evicted_snapshots.appendAssumeCapacity(evicted);
                report.reclaimed_snapshot_bytes +|= evicted.reclaimed_bytes;
                self.stats.snapshots_evicted += 1;
                self.stats.snapshot_bytes_reclaimed +|= evicted.reclaimed_bytes;
                tel.prefix_cache_bytes -|= evicted.reclaimed_bytes;
            }
        }

        if (initial_sample.stage.isAtLeast(.shed)) {
            const prefill_target_bps = h.shed_exit_bps;
            while (tel.pressureBps() > prefill_target_bps) {
                const victim_id = self.prefills.selectPreemptionVictim() orelse break;
                const sess = self.prefills.get(victim_id).?;
                const receipt = sess.journalPause();
                if (reclaimed_pages) |out| if (sess.staged) |staged|
                    out.appendSliceAssumeCapacity(staged.scratch_page_ids);
                report.paused_prefills.appendAssumeCapacity(receipt);
                report.reclaimed_prefill_scratch_bytes +|= receipt.reclaimed_scratch_bytes;
                report.preserved_committed_prefill_tokens +|= receipt.preserved_committed_tokens;
                self.stats.prefills_paused += 1;
                self.stats.prefill_scratch_bytes_reclaimed +|= receipt.reclaimed_scratch_bytes;
                tel.inflight_prefill_bytes -|= receipt.reclaimed_scratch_bytes;
            }
        }

        const final_bps = tel.pressureBps();

        report.final_stage = self.machine.currentStage();
        report.final_pressure_bps = final_bps;
        report.active_decode_streams_preserved = self.decodes.count();
        report.aborted_decode_streams = 0;

        if (report.final_stage.isAtLeast(.shed) or final_bps >= h.shed_enter_bps) {
            report.backpressure_active = true;
            report.suggested_retry_after_s = policy.computeRetryAfter(
                report.final_stage,
                final_bps,
                h,
                self.config.min_retry_after_s,
                self.config.max_retry_after_s,
            );
        }
        return report;
    }
};
