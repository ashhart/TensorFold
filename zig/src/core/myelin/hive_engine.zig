//! Hive operations serialize through a busy gate; injected callbacks always run outside the state mutex.
const std = @import("std");
const types = @import("hive_engine_types.zig");
pub const max_genome_id_bytes = types.max_genome_id_bytes;
pub const max_recent_verifications = types.max_recent_verifications;
pub const max_last_error_bytes = types.max_last_error_bytes;
pub const max_registry_url_bytes = types.max_registry_url_bytes;
pub const max_model_key_bytes = types.max_model_key_bytes;
pub const max_sync_candidates = types.max_sync_candidates;
pub const thermal_window_ms = types.thermal_window_ms;
pub const idle_cadence_min_s = types.idle_cadence_min_s;
pub const idle_cadence_max_s = types.idle_cadence_max_s;
pub const thermal_budget_min_ms_per_min = types.thermal_budget_min_ms_per_min;
pub const thermal_budget_max_ms_per_min = types.thermal_budget_max_ms_per_min;
pub const default_idle_cadence_s = types.default_idle_cadence_s;
pub const default_thermal_budget_ms_per_min = types.default_thermal_budget_ms_per_min;
pub const backoff_base_s = types.backoff_base_s;
pub const backoff_max_s = types.backoff_max_s;
pub const EngineError = types.EngineError;
pub const Config = types.Config;
pub const BenchmarkResult = types.BenchmarkResult;
pub const VerificationOutcome = types.VerificationOutcome;
pub const VerificationRecord = types.VerificationRecord;
pub const SkipReason = types.SkipReason;
pub const TickResult = types.TickResult;
pub const SyncResult = types.SyncResult;
pub const StatusSnapshot = types.StatusSnapshot;
pub const StoreVTable = types.StoreVTable;
pub const ClientVTable = types.ClientVTable;
pub const VerifierVTable = types.VerifierVTable;
pub const ClockVTable = types.ClockVTable;
pub const validGenomeId = types.validGenomeId;
pub const backoffSeconds = types.backoffSeconds;
const copySlice = types.copySlice;
const clampCadence = types.clampCadence;
const clampThermal = types.clampThermal;
const recordOf = types.recordOf;

pub const HiveEngine = struct {
    io: std.Io,
    store: StoreVTable,
    client: ClientVTable,
    verifier: VerifierVTable,
    clock: ClockVTable,
    mutex: std.Io.Mutex = .init,
    in_flight: bool = false,
    config_changed: bool = false,
    enabled: bool = false,
    publish_enabled: bool = false,
    verify_enabled: bool = true,
    idle_cadence_s: f64 = default_idle_cadence_s,
    thermal_budget_ms_per_min: f64 = default_thermal_budget_ms_per_min,
    registry_url_buf: [max_registry_url_bytes]u8 = @splat(0),
    registry_url_len: u16 = 0,
    model_key_buf: [max_model_key_bytes]u8 = @splat(0),
    model_key_len: u16 = 0,
    has_window: bool = false,
    window_start_ms: i64 = 0,
    spent_ms_this_window: f64 = 0,
    has_tick: bool = false,
    last_tick_ms: i64 = 0,
    ticks: u64 = 0,
    syncs: u64 = 0,
    verifications: u64 = 0,
    votes: u64 = 0,
    promotions: u64 = 0,
    publications: u64 = 0,
    consecutive_failures: u32 = 0,
    last_error_buf: [max_last_error_bytes]u8 = @splat(0),
    last_error_len: u16 = 0,
    recent: [max_recent_verifications]VerificationRecord = undefined,
    recent_len: usize = 0,

    pub fn init(io: std.Io, store: StoreVTable, client: ClientVTable, verifier: VerifierVTable, clock: ClockVTable) HiveEngine {
        return .{
            .io = io,
            .store = store,
            .client = client,
            .verifier = verifier,
            .clock = clock,
        };
    }

    pub fn setConfig(self: *HiveEngine, cfg: Config) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.in_flight) self.config_changed = true;
        if (!std.mem.eql(u8, self.registry_url_buf[0..self.registry_url_len], cfg.registry_url) or
            !std.mem.eql(u8, self.model_key_buf[0..self.model_key_len], cfg.model_key)) self.recent_len = 0;
        self.enabled = cfg.enabled;
        self.publish_enabled = cfg.publish_enabled;
        self.verify_enabled = cfg.verify_enabled;
        self.idle_cadence_s = clampCadence(cfg.idle_cadence_s);
        self.thermal_budget_ms_per_min = clampThermal(cfg.thermal_budget_ms_per_min);
        self.registry_url_len = @intCast(copySlice(&self.registry_url_buf, cfg.registry_url));
        self.model_key_len = @intCast(copySlice(&self.model_key_buf, cfg.model_key));
    }

    pub fn recordError(self: *HiveEngine, message: []const u8) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.setErrorLocked(message);
    }

    fn setErrorLocked(self: *HiveEngine, message: []const u8) void {
        self.last_error_len = @intCast(copySlice(&self.last_error_buf, message));
    }

    fn failLocked(self: *HiveEngine, message: []const u8) void {
        self.consecutive_failures +|= 1;
        self.setErrorLocked(message);
    }

    fn failErrorLocked(self: *HiveEngine, err: EngineError) void {
        self.failLocked(@errorName(err));
    }

    fn clearErrorLocked(self: *HiveEngine) void {
        self.last_error_len = 0;
        @memset(&self.last_error_buf, 0);
    }

    pub fn statusSnapshot(self: *HiveEngine, for_owner: bool) StatusSnapshot {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var snap = StatusSnapshot{
            .for_owner = for_owner,
            .enabled = self.enabled,
            .publish_enabled = self.publish_enabled,
            .verify_enabled = self.verify_enabled,
            .idle_cadence_s = self.idle_cadence_s,
            .thermal_budget_ms_per_min = self.thermal_budget_ms_per_min,
            .spent_ms_this_window = self.spent_ms_this_window,
            .consecutive_failures = self.consecutive_failures,
            .next_backoff_s = if (self.consecutive_failures == 0) 0 else backoffSeconds(self.consecutive_failures),
            .ticks = self.ticks,
            .syncs = self.syncs,
            .verifications = self.verifications,
            .votes = self.votes,
            .promotions = self.promotions,
            .publications = self.publications,
        };
        @memset(std.mem.asBytes(&snap.recent), 0);
        if (!for_owner) return snap;
        const err_n = @min(@as(usize, self.last_error_len), max_last_error_bytes);
        @memcpy(snap.last_error_buf[0..err_n], self.last_error_buf[0..err_n]);
        snap.last_error_len = @intCast(err_n);
        const url_n = @min(@as(usize, self.registry_url_len), max_registry_url_bytes);
        @memcpy(snap.registry_url_buf[0..url_n], self.registry_url_buf[0..url_n]);
        snap.registry_url_len = @intCast(url_n);
        const key_n = @min(@as(usize, self.model_key_len), max_model_key_bytes);
        @memcpy(snap.model_key_buf[0..key_n], self.model_key_buf[0..key_n]);
        snap.model_key_len = @intCast(key_n);
        @memcpy(snap.recent[0..self.recent_len], self.recent[0..self.recent_len]);
        snap.recent_len = @intCast(self.recent_len);
        return snap;
    }

    fn rollWindowLocked(self: *HiveEngine, now_ms: i64) void {
        if (!self.has_window) {
            self.has_window = true;
            self.window_start_ms = now_ms;
        } else if (now_ms < self.window_start_ms) {
            // Clock rollback rebases the window without granting a fresh thermal budget.
            self.window_start_ms = now_ms;
        } else if (@as(i128, now_ms) - self.window_start_ms >= thermal_window_ms) {
            self.window_start_ms = now_ms;
            self.spent_ms_this_window = 0;
        }
    }

    fn thermalExhaustedLocked(self: *const HiveEngine) bool {
        return self.spent_ms_this_window >= self.thermal_budget_ms_per_min;
    }

    fn appendRecordLocked(self: *HiveEngine, rec: VerificationRecord) void {
        if (self.recent_len < max_recent_verifications) {
            self.recent[self.recent_len] = rec;
            self.recent_len += 1;
        } else {
            std.mem.copyForwards(VerificationRecord, self.recent[0 .. max_recent_verifications - 1], self.recent[1..]);
            self.recent[max_recent_verifications - 1] = rec;
        }
    }

    fn hasVerifiedReceiptLocked(self: *const HiveEngine, genome_id: []const u8) bool {
        var i = self.recent_len;
        while (i > 0) {
            i -= 1;
            const rec = &self.recent[i];
            if (!std.mem.eql(u8, rec.genomeId(), genome_id)) continue;
            // Only the newest retained attempt can authorize publication.
            return rec.outcome == .verified and rec.bit_exact and std.math.isFinite(rec.gain_pct) and
                rec.gain_pct >= 0 and rec.gain_pct <= 500;
        }
        return false;
    }

    fn checkLocked(self: *const HiveEngine, publishing: bool) EngineError!void {
        if (!self.enabled) return error.HiveDisabled;
        if (self.config_changed) return error.ConfigChanged;
        if (publishing) {
            if (!self.publish_enabled) return error.PublishDisabled;
        } else if (!self.verify_enabled) return error.VerifyDisabled;
    }

    fn check(self: *HiveEngine, publishing: bool) EngineError!void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.checkLocked(publishing);
    }

    fn begin(self: *HiveEngine, publishing: bool) EngineError!void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (!self.enabled) return error.HiveDisabled;
        if (publishing and !self.publish_enabled) return error.PublishDisabled;
        if (!publishing and !self.verify_enabled) return error.VerifyDisabled;
        if (self.in_flight) return error.HiveBusy;
        self.in_flight = true;
        self.config_changed = false;
    }

    fn finish(self: *HiveEngine) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.in_flight = false;
    }

    fn noteInvalidId(self: *HiveEngine) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.failLocked("invalid genome id");
    }

    fn invalidId(self: *HiveEngine) EngineError {
        self.noteInvalidId();
        return error.InvalidGenomeId;
    }

    fn failedRecordLocked(self: *HiveEngine, rec: VerificationRecord, err: EngineError) EngineError {
        self.recent[self.recent_len - 1] = rec;
        self.failErrorLocked(err);
        return err;
    }

    fn refused(self: *HiveEngine, rec: VerificationRecord, err: EngineError) EngineError {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.checkLocked(false) catch |cancelled| return cancelled;
        return self.failedRecordLocked(rec, err);
    }

    pub fn tick(self: *HiveEngine, now_ms: i64, active_requests: u32) EngineError!TickResult {
        return self.run(now_ms, active_requests, true);
    }

    pub fn sync(self: *HiveEngine, now_ms: i64, active_requests: u32) EngineError!SyncResult {
        return self.run(now_ms, active_requests, false);
    }

    fn run(self: *HiveEngine, now_ms: i64, active_requests: u32, cadence: bool) EngineError!TickResult {
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            if (!self.enabled) return error.HiveDisabled;
            if (self.in_flight) return error.HiveBusy;
            if (active_requests > 0) return .{ .skipped = .busy, .budget_used_ms = self.spent_ms_this_window };
            self.rollWindowLocked(now_ms);
            if (!self.verify_enabled) return .{ .skipped = .verify_disabled, .budget_used_ms = self.spent_ms_this_window };
            if (cadence and self.has_tick) {
                const backwards = now_ms < self.last_tick_ms;
                if (backwards) self.last_tick_ms = now_ms;
                const wait: i64 = @intFromFloat(@round(self.idle_cadence_s * 1000));
                if (backwards or @as(i128, now_ms) - self.last_tick_ms < wait)
                    return .{ .skipped = .cadence, .budget_used_ms = self.spent_ms_this_window };
            }
            if (self.thermalExhaustedLocked()) return .{ .skipped = .thermal, .throttled = true, .budget_used_ms = self.spent_ms_this_window };
            if (cadence) {
                self.has_tick = true;
                self.last_tick_ms = now_ms;
                self.ticks +|= 1;
            } else self.syncs +|= 1;
            self.in_flight = true;
            self.config_changed = false;
        }
        defer self.finish();
        return self.pullAndVerify(now_ms);
    }

    pub fn verifyGenome(self: *HiveEngine, genome_id: []const u8) EngineError!VerificationRecord {
        try self.begin(false);
        defer self.finish();
        if (!validGenomeId(genome_id)) return self.invalidId();
        var owned: [max_genome_id_bytes]u8 = undefined;
        @memcpy(owned[0..genome_id.len], genome_id);
        const now_ms = self.clock.nowMs();
        return self.verifyAt(now_ms, owned[0..genome_id.len]);
    }

    fn verifyAt(self: *HiveEngine, now_ms: i64, genome_id: []const u8) EngineError!VerificationRecord {
        if (!validGenomeId(genome_id)) return self.invalidId();
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            try self.checkLocked(false);
            self.rollWindowLocked(now_ms);
            if (self.thermalExhaustedLocked()) return error.ThermalBudgetExhausted;
            // Pending work revokes earlier authorization before entering an external callback.
            self.appendRecordLocked(recordOf(genome_id, now_ms, .refused_error, false, 0, 0));
        }
        self.verifier.verifySignature(genome_id) catch |err| {
            const outcome: VerificationOutcome = if (err == error.SignatureInvalid or err == error.DigestInvalid) .refused_signature else .refused_error;
            return self.refused(recordOf(genome_id, now_ms, outcome, false, 0, 0), err);
        };
        try self.check(false);
        const bench = self.verifier.benchmark(genome_id) catch |err|
            return self.refused(recordOf(genome_id, now_ms, .refused_error, false, 0, 0), err);
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            try self.checkLocked(false);
            // A duration must fit the clock's signed millisecond range before it can be charged.
            if (!std.math.isFinite(bench.elapsed_ms) or bench.elapsed_ms < 0 or bench.elapsed_ms >= 0x1p63)
                return self.failedRecordLocked(recordOf(genome_id, now_ms, .refused_error, false, 0, 0), error.InvalidElapsed);
            self.spent_ms_this_window = @min(@as(f64, thermal_window_ms), self.spent_ms_this_window + @min(@as(f64, thermal_window_ms), bench.elapsed_ms));
            const gain = if (std.math.isFinite(bench.gain_pct)) bench.gain_pct else 0;
            if (!bench.bit_exact)
                return self.failedRecordLocked(recordOf(genome_id, now_ms, .refused_exactness, false, gain, bench.elapsed_ms), error.NotBitExact);
            if (!std.math.isFinite(bench.gain_pct) or bench.gain_pct < 0 or bench.gain_pct > 500)
                return self.failedRecordLocked(recordOf(genome_id, now_ms, .refused_gain, false, gain, bench.elapsed_ms), error.InvalidGain);
        }
        self.client.vote(genome_id, bench.gain_pct) catch |err|
            return self.refused(recordOf(genome_id, now_ms, .refused_error, false, bench.gain_pct, bench.elapsed_ms), err);
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            try self.checkLocked(false);
            self.votes +|= 1;
        }
        self.store.promote(genome_id, bench.gain_pct) catch |err|
            return self.refused(recordOf(genome_id, now_ms, .refused_error, false, bench.gain_pct, bench.elapsed_ms), err);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.checkLocked(false);
        self.promotions +|= 1;
        self.verifications +|= 1;
        self.consecutive_failures = 0;
        self.clearErrorLocked();
        const rec = recordOf(genome_id, now_ms, .verified, true, bench.gain_pct, bench.elapsed_ms);
        self.recent[self.recent_len - 1] = rec;
        return rec;
    }

    pub fn publishGenome(self: *HiveEngine, genome_id: []const u8) EngineError!void {
        try self.begin(true);
        defer self.finish();
        if (!validGenomeId(genome_id)) return self.invalidId();
        var owned: [max_genome_id_bytes]u8 = undefined;
        @memcpy(owned[0..genome_id.len], genome_id);
        return self.publish(owned[0..genome_id.len]);
    }

    fn publish(self: *HiveEngine, genome_id: []const u8) EngineError!void {
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            try self.checkLocked(true);
            if (!self.hasVerifiedReceiptLocked(genome_id)) {
                self.failLocked("not verified");
                return error.NotVerified;
            }
        }
        self.client.publish(genome_id) catch |err| {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            self.failErrorLocked(err);
            return err;
        };
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.checkLocked(true);
        self.publications +|= 1;
        self.clearErrorLocked();
    }

    fn pullAndVerify(self: *HiveEngine, now_ms: i64) EngineError!TickResult {
        var result: TickResult = .{ .ran = true };
        for (0..max_sync_candidates) |_| {
            {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                try self.checkLocked(false);
                if (self.thermalExhaustedLocked()) {
                    result.throttled = true;
                    break;
                }
            }
            var id_buf: [max_genome_id_bytes]u8 = @splat(0);
            var id_len: u8 = 0;
            const has = self.client.nextCandidate(&id_buf, &id_len) catch |err| {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                self.failErrorLocked(err);
                return err;
            };
            try self.check(false);
            if (!has) break;
            result.pulled += 1;
            if (id_len > max_genome_id_bytes) {
                self.noteInvalidId();
                continue;
            }
            const id = id_buf[0..id_len];
            _ = self.verifyAt(now_ms, id) catch |err| {
                if (err == error.HiveDisabled or err == error.VerifyDisabled or err == error.ConfigChanged) return err;
                if (err == error.ThermalBudgetExhausted) {
                    result.throttled = true;
                    break;
                }
                continue;
            };
            result.verified += 1;
            result.voted += 1;
            result.promoted += 1;
            const publishing = blk: {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                break :blk self.publish_enabled;
            };
            if (publishing) {
                self.publish(id) catch |err| {
                    if (err == error.HiveDisabled or err == error.ConfigChanged) return err;
                    continue;
                };
                result.published += 1;
            }
        }
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        result.budget_used_ms = self.spent_ms_this_window;
        return result;
    }
};
