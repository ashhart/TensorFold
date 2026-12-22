//! Pure-Zig idle-time Hive daemon controller with injected engine, transport and clock interfaces.
const std = @import("std");
const config_module = @import("hive_config.zig");
const HiveConfig = config_module.HiveConfig;
const Allocator = std.mem.Allocator;
pub const max_retry_entries: usize = 512;
pub const max_published_entries: usize = 512;
pub const max_budget_entries: usize = 1024;
pub const budget_window_ms: i64 = 60_000;
pub const max_error_bytes: usize = 200;
pub const VerifyResult = enum { verified, refused_signature, refused_exactness, busy, transient_error };
pub const ActivateResult = enum { activated, busy, transient_error };
pub const PublishResult = enum { published, refused, transient_error };
pub const SyncResult = enum { synced, transient_error };
pub const VerifyCandidate = struct { genome_id: []const u8, gain_pct: f64 = 0 };
pub const PublishItem = struct { geometry_digest: []const u8, genome_id: []const u8 };
pub const Engine = struct {
    ctx: *anyopaque,
    idle_fn: *const fn (*anyopaque) bool,
    model_key_fn: *const fn (*anyopaque, *[64]u8) bool,
    candidate_count_fn: *const fn (*anyopaque) usize,
    candidate_at_fn: *const fn (*anyopaque, usize) ?VerifyCandidate,
    verify_fn: *const fn (*anyopaque, VerifyCandidate) VerifyResult,
    activate_fn: *const fn (*anyopaque, VerifyCandidate) ActivateResult,
    publish_count_fn: *const fn (*anyopaque) usize,
    publish_at_fn: *const fn (*anyopaque, usize) ?PublishItem,
    publish_fn: *const fn (*anyopaque, PublishItem) PublishResult,
    pub fn isIdle(self: Engine) bool {
        return self.idle_fn(self.ctx);
    }
    pub fn modelKey(self: Engine, out: *[64]u8) bool {
        return self.model_key_fn(self.ctx, out);
    }
    pub fn candidateCount(self: Engine) usize {
        return self.candidate_count_fn(self.ctx);
    }
    pub fn candidateAt(self: Engine, index: usize) ?VerifyCandidate {
        return self.candidate_at_fn(self.ctx, index);
    }
    pub fn verify(self: Engine, candidate: VerifyCandidate) VerifyResult {
        return self.verify_fn(self.ctx, candidate);
    }
    pub fn activate(self: Engine, candidate: VerifyCandidate) ActivateResult {
        return self.activate_fn(self.ctx, candidate);
    }
    pub fn publishCount(self: Engine) usize {
        return self.publish_count_fn(self.ctx);
    }
    pub fn publishAt(self: Engine, index: usize) ?PublishItem {
        return self.publish_at_fn(self.ctx, index);
    }
    pub fn publish(self: Engine, item: PublishItem) PublishResult {
        return self.publish_fn(self.ctx, item);
    }
};
pub const Transport = struct {
    ctx: *anyopaque,
    sync_fn: *const fn (*anyopaque) SyncResult,
};
pub const Clock = struct {
    ctx: ?*anyopaque = null,
    monotonic_fn: ?*const fn (?*anyopaque) i64 = null,
    wall_fn: ?*const fn (?*anyopaque) i64 = null,
    io: std.Io = undefined,
    pub fn monotonicMs(self: *const Clock) i64 {
        if (self.monotonic_fn) |f| return f(self.ctx);
        return std.Io.Clock.awake.now(self.io).toMilliseconds();
    }
    pub fn wallMs(self: *const Clock) i64 {
        if (self.wall_fn) |f| return f(self.ctx);
        return std.Io.Clock.real.now(self.io).toMilliseconds();
    }
};
pub const TickOutcome = struct {
    ok: bool = true,
    skipped_disabled: bool = false,
    skipped_busy: bool = false,
    activated: u32 = 0,
    published: u32 = 0,
    budget_throttled: bool = false,
};
const RetryEntry = struct { key: [64]u8 = undefined, attempts: u16 = 0, permanent: bool = false, next_retry_ms: i64 = 0, last_seq: u64 = 0 };
const PublishedEntry = struct { key: [64]u8, seq: u64 };
const BudgetSample = struct { at_ms: i64, ms: f64 };
const RetryState = enum { due, backoff, permanent };
pub const HiveDaemon = struct {
    io: std.Io,
    engine: Engine,
    transport: Transport,
    clock: Clock,
    cfg: HiveConfig = .{},
    tick_mutex: std.Io.Mutex = .init,
    state_mutex: std.Io.Mutex = .init,
    running: bool = false,
    ticks: u64 = 0,
    last_sync_ts: i64 = 0,
    auto_activated: u64 = 0,
    auto_published: u64 = 0,
    budget_throttled: bool = false,
    publish_ms: f64 = 0,
    verify_ms: f64 = 0,
    has_scheduler_tick: bool = false,
    last_scheduler_ms: i64 = 0,
    retry_len: usize = 0,
    retry_seq: u64 = 0,
    published_len: usize = 0,
    published_seq: u64 = 0,
    budget_len: usize = 0,
    error_len: usize = 0,
    retry_entries: [max_retry_entries]RetryEntry = undefined,
    published_entries: [max_published_entries]PublishedEntry = undefined,
    budget_entries: [max_budget_entries]BudgetSample = undefined,
    error_bytes: [max_error_bytes]u8 = undefined,
    pub fn init(io: std.Io, engine: Engine, transport: Transport, clock: ?Clock) HiveDaemon {
        return .{
            .io = io,
            .engine = engine,
            .transport = transport,
            .clock = clock orelse Clock{ .io = io },
        };
    }
    pub fn setConfig(self: *HiveDaemon, cfg: HiveConfig) void {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        self.cfg = cfg;
        self.cfg.idle_cadence_s = config_module.clampCadence(cfg.idle_cadence_s);
        self.cfg.thermal_budget_ms_per_min = config_module.clampThermalBudget(cfg.thermal_budget_ms_per_min);
    }
    pub fn config(self: *HiveDaemon) HiveConfig {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        return self.cfg;
    }
    pub fn start(self: *HiveDaemon) void {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        self.running = true;
    }
    pub fn stop(self: *HiveDaemon) void {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        self.running = false;
    }
    pub fn cadenceMs(self: *HiveDaemon) i64 {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        return @intFromFloat(@round(self.cfg.idle_cadence_s * 1000.0));
    }
    pub fn tickIfDue(self: *HiveDaemon, now_ms: i64) ?TickOutcome {
        self.tick_mutex.lockUncancelable(self.io);
        defer self.tick_mutex.unlock(self.io);
        self.state_mutex.lockUncancelable(self.io);
        const cadence = @as(i64, @intFromFloat(@round(self.cfg.idle_cadence_s * 1000.0)));
        const due = !self.has_scheduler_tick or now_ms -| self.last_scheduler_ms >= cadence;
        if (!due) {
            self.state_mutex.unlock(self.io);
            return null;
        }
        self.has_scheduler_tick = true;
        self.last_scheduler_ms = now_ms;
        self.state_mutex.unlock(self.io);
        return self.tickLocked();
    }
    pub fn tick(self: *HiveDaemon) TickOutcome {
        self.tick_mutex.lockUncancelable(self.io);
        defer self.tick_mutex.unlock(self.io);
        return self.tickLocked();
    }
    fn tickLocked(self: *HiveDaemon) TickOutcome {
        const cfg = self.config();
        if (!cfg.enabled or !(cfg.auto_pull or cfg.auto_publish)) {
            self.state_mutex.lockUncancelable(self.io);
            self.budget_throttled = false;
            self.state_mutex.unlock(self.io);
            return .{ .ok = false, .skipped_disabled = true };
        }
        if (!self.engine.isIdle()) {
            self.state_mutex.lockUncancelable(self.io);
            self.clearAllRetriesLocked();
            self.budget_throttled = false;
            self.clearErrorLocked();
            self.ticks += 1;
            self.state_mutex.unlock(self.io);
            return .{ .ok = true, .skipped_busy = true };
        }
        var out: TickOutcome = .{};
        var model_key: [64]u8 = @splat('0');
        _ = self.engine.modelKey(&model_key);
        var tick_error = false;
        var throttled = false;
        var idle = true;
        var skipped_busy = false;
        if (cfg.auto_pull) {
            switch (self.transport.sync_fn(self.transport.ctx)) {
                .synced => {
                    self.state_mutex.lockUncancelable(self.io);
                    self.last_sync_ts = self.clock.wallMs();
                    self.state_mutex.unlock(self.io);
                },
                .transient_error => {
                    self.state_mutex.lockUncancelable(self.io);
                    self.setErrorLocked("sync failed");
                    self.state_mutex.unlock(self.io);
                    tick_error = true;
                },
            }
        }
        if (cfg.auto_pull and cfg.auto_activate_verified and idle) {
            var i: usize = 0;
            while (i < self.engine.candidateCount()) : (i += 1) {
                const cand = self.engine.candidateAt(i) orelse continue;
                if (cand.genome_id.len == 0) continue;
                const rk = retryKey(&model_key, cand.genome_id);
                const now = self.clock.monotonicMs();
                self.state_mutex.lockUncancelable(self.io);
                const used = self.budgetUsedLocked(now);
                self.state_mutex.unlock(self.io);
                if (used >= cfg.thermal_budget_ms_per_min) {
                    throttled = true;
                    break;
                }
                self.state_mutex.lockUncancelable(self.io);
                const state = self.retryStateLocked(&rk, now);
                self.state_mutex.unlock(self.io);
                if (state != .due) continue;
                if (!self.engine.isIdle()) {
                    self.state_mutex.lockUncancelable(self.io);
                    self.clearRetryKeyLocked(&rk);
                    self.state_mutex.unlock(self.io);
                    idle = false;
                    skipped_busy = true;
                    break;
                }
                const verify_start = self.clock.monotonicMs();
                const vr = self.engine.verify(cand);
                const verify_end = self.clock.monotonicMs();
                const verify_elapsed = elapsedMs(verify_start, verify_end);
                self.state_mutex.lockUncancelable(self.io);
                self.verify_ms = verify_elapsed;
                self.chargeBudgetLocked(verify_end, verify_elapsed);
                self.state_mutex.unlock(self.io);
                switch (vr) {
                    .verified => {
                        if (!self.engine.isIdle()) {
                            self.state_mutex.lockUncancelable(self.io);
                            self.clearRetryKeyLocked(&rk);
                            self.state_mutex.unlock(self.io);
                            idle = false;
                            skipped_busy = true;
                            break;
                        }
                        const activate_start = self.clock.monotonicMs();
                        const ar = self.engine.activate(cand);
                        const activate_end = self.clock.monotonicMs();
                        const activate_elapsed = elapsedMs(activate_start, activate_end);
                        self.state_mutex.lockUncancelable(self.io);
                        self.verify_ms += activate_elapsed;
                        self.chargeBudgetLocked(activate_end, activate_elapsed);
                        switch (ar) {
                            .activated => {
                                self.clearRetryKeyLocked(&rk);
                                self.auto_activated += 1;
                                self.state_mutex.unlock(self.io);
                                out.activated += 1;
                            },
                            .busy => {
                                self.clearRetryKeyLocked(&rk);
                                self.state_mutex.unlock(self.io);
                                idle = false;
                                skipped_busy = true;
                                break;
                            },
                            .transient_error => {
                                self.setErrorLocked("activation failed");
                                self.recordRetryLocked(&rk, activate_end, cfg.idle_cadence_s);
                                self.state_mutex.unlock(self.io);
                                tick_error = true;
                            },
                        }
                        if (skipped_busy) break;
                    },
                    .refused_signature, .refused_exactness => {
                        self.state_mutex.lockUncancelable(self.io);
                        self.markPermanentLocked(&rk, verify_end);
                        self.state_mutex.unlock(self.io);
                    },
                    .busy => {
                        self.state_mutex.lockUncancelable(self.io);
                        self.clearRetryKeyLocked(&rk);
                        self.state_mutex.unlock(self.io);
                        idle = false;
                        skipped_busy = true;
                        break;
                    },
                    .transient_error => {
                        self.state_mutex.lockUncancelable(self.io);
                        self.setErrorLocked("verify failed");
                        self.recordRetryLocked(&rk, verify_end, cfg.idle_cadence_s);
                        self.state_mutex.unlock(self.io);
                        tick_error = true;
                    },
                }
            }
        }
        if (cfg.auto_publish and idle) {
            var i: usize = 0;
            while (i < self.engine.publishCount()) : (i += 1) {
                const item = self.engine.publishAt(i) orelse continue;
                const pk = publishKey(&model_key, item.geometry_digest, item.genome_id);
                const now = self.clock.monotonicMs();
                self.state_mutex.lockUncancelable(self.io);
                const already = self.isPublishedLocked(&pk);
                const retry = self.retryStateLocked(&pk, now);
                const used = self.budgetUsedLocked(now);
                self.state_mutex.unlock(self.io);
                if (already or retry != .due) continue;
                if (used >= cfg.thermal_budget_ms_per_min) {
                    throttled = true;
                    break;
                }
                if (!self.engine.isIdle()) {
                    self.state_mutex.lockUncancelable(self.io);
                    self.clearRetryKeyLocked(&pk);
                    self.state_mutex.unlock(self.io);
                    idle = false;
                    skipped_busy = true;
                    break;
                }
                const publish_start = self.clock.monotonicMs();
                const pr = self.engine.publish(item);
                const publish_end = self.clock.monotonicMs();
                const publish_elapsed = elapsedMs(publish_start, publish_end);
                self.state_mutex.lockUncancelable(self.io);
                self.publish_ms = publish_elapsed;
                self.chargeBudgetLocked(publish_end, publish_elapsed);
                switch (pr) {
                    .published => {
                        self.markPublishedLocked(&pk);
                        self.clearRetryKeyLocked(&pk);
                        self.auto_published += 1;
                        self.state_mutex.unlock(self.io);
                        out.published += 1;
                    },
                    .refused => {
                        self.markPermanentLocked(&pk, publish_end);
                        self.state_mutex.unlock(self.io);
                    },
                    .transient_error => {
                        self.setErrorLocked("publish failed");
                        self.recordRetryLocked(&pk, publish_end, cfg.idle_cadence_s);
                        self.state_mutex.unlock(self.io);
                        tick_error = true;
                    },
                }
            }
        }
        const final_now = self.clock.monotonicMs();
        self.state_mutex.lockUncancelable(self.io);
        if (!tick_error) self.clearErrorLocked();
        self.ticks += 1;
        if (self.budgetUsedLocked(final_now) >= cfg.thermal_budget_ms_per_min) throttled = true;
        self.budget_throttled = throttled;
        self.state_mutex.unlock(self.io);
        out.ok = !tick_error;
        out.skipped_busy = skipped_busy;
        out.budget_throttled = throttled;
        return out;
    }
    pub fn retryCount(self: *HiveDaemon) usize {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        return self.retry_len;
    }
    pub fn publishedCount(self: *HiveDaemon) usize {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        return self.published_len;
    }
    pub fn budgetUsedMs(self: *HiveDaemon, now_ms: i64) f64 {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        return self.budgetUsedLocked(now_ms);
    }
    pub fn renderStatusJson(self: *HiveDaemon, allocator: Allocator) ![]u8 {
        self.state_mutex.lockUncancelable(self.io);
        defer self.state_mutex.unlock(self.io);
        const used = self.budgetUsedLocked(self.clock.monotonicMs());
        var w: std.Io.Writer.Allocating = .init(allocator);
        errdefer w.deinit();
        const o = &w.writer;
        try o.writeAll("{\"running\":");
        try o.writeAll(if (self.running) "true" else "false");
        try o.print(
            ",\"ticks\":{d},\"last_sync_ts\":{d},\"auto_activated\":{d},\"auto_published\":{d}," ++
                "\"budget_used_ms_last_60s\":{d:.2},\"budget_cap_ms_per_min\":{d:.2}," ++
                "\"budget_throttled\":{s},\"publish_ms\":{d:.2},\"last_error\":",
            .{
                self.ticks,
                self.last_sync_ts,
                self.auto_activated,
                self.auto_published,
                used,
                self.cfg.thermal_budget_ms_per_min,
                if (self.budget_throttled) "true" else "false",
                self.publish_ms,
            },
        );
        try std.json.Stringify.value(self.error_bytes[0..self.error_len], .{}, o);
        try o.writeAll("}");
        return w.toOwnedSlice();
    }
    fn setErrorLocked(self: *HiveDaemon, message: []const u8) void {
        const n = @min(message.len, max_error_bytes);
        @memcpy(self.error_bytes[0..n], message[0..n]);
        self.error_len = n;
    }
    fn clearErrorLocked(self: *HiveDaemon) void {
        self.error_len = 0;
    }
    fn findRetryLocked(self: *const HiveDaemon, key: *const [64]u8) ?usize {
        for (self.retry_entries[0..self.retry_len], 0..) |entry, i| {
            if (std.mem.eql(u8, &entry.key, key)) return i;
        }
        return null;
    }
    fn clearRetryKeyLocked(self: *HiveDaemon, key: *const [64]u8) void {
        const at = self.findRetryLocked(key) orelse return;
        for (at..self.retry_len - 1) |i| self.retry_entries[i] = self.retry_entries[i + 1];
        self.retry_len -= 1;
    }
    fn clearAllRetriesLocked(self: *HiveDaemon) void {
        var keep: usize = 0;
        for (self.retry_entries[0..self.retry_len]) |entry| {
            if (entry.permanent) {
                self.retry_entries[keep] = entry;
                keep += 1;
            }
        }
        self.retry_len = keep;
    }
    fn retryStateLocked(self: *const HiveDaemon, key: *const [64]u8, now_ms: i64) RetryState {
        const at = self.findRetryLocked(key) orelse return .due;
        const entry = self.retry_entries[at];
        if (entry.permanent) return .permanent;
        if (now_ms < entry.next_retry_ms) return .backoff;
        return .due;
    }
    fn insertRetryLocked(self: *HiveDaemon, key: *const [64]u8) usize {
        if (self.findRetryLocked(key)) |at| {
            self.retry_seq += 1;
            self.retry_entries[at].last_seq = self.retry_seq;
            return at;
        }
        if (self.retry_len < max_retry_entries) {
            const at = self.retry_len;
            self.retry_len += 1;
            self.retry_seq += 1;
            self.retry_entries[at] = .{ .key = key.*, .last_seq = self.retry_seq };
            return at;
        }
        var oldest: usize = 0;
        for (self.retry_entries[0..self.retry_len], 0..) |entry, i| {
            if (entry.last_seq < self.retry_entries[oldest].last_seq) oldest = i;
        }
        self.retry_seq += 1;
        self.retry_entries[oldest] = .{ .key = key.*, .last_seq = self.retry_seq };
        return oldest;
    }
    fn recordRetryLocked(self: *HiveDaemon, key: *const [64]u8, now_ms: i64, cadence_s: f64) void {
        const at = self.insertRetryLocked(key);
        const entry = &self.retry_entries[at];
        entry.permanent = false;
        entry.attempts = @min(entry.attempts + 1, 1000);
        const backoff_ms: i64 = @intFromFloat(@round(backoffSeconds(entry.attempts, cadence_s) * 1000.0));
        entry.next_retry_ms = now_ms +| backoff_ms;
    }
    fn markPermanentLocked(self: *HiveDaemon, key: *const [64]u8, now_ms: i64) void {
        const at = self.insertRetryLocked(key);
        const entry = &self.retry_entries[at];
        _ = now_ms;
        entry.permanent = true;
        entry.next_retry_ms = 0;
    }
    fn isPublishedLocked(self: *const HiveDaemon, key: *const [64]u8) bool {
        for (self.published_entries[0..self.published_len]) |entry| {
            if (std.mem.eql(u8, &entry.key, key)) return true;
        }
        return false;
    }
    fn markPublishedLocked(self: *HiveDaemon, key: *const [64]u8) void {
        if (self.isPublishedLocked(key)) return;
        self.published_seq += 1;
        if (self.published_len < max_published_entries) {
            self.published_entries[self.published_len] = .{ .key = key.*, .seq = self.published_seq };
            self.published_len += 1;
            return;
        }
        var oldest: usize = 0;
        for (self.published_entries[0..self.published_len], 0..) |entry, i| {
            if (entry.seq < self.published_entries[oldest].seq) oldest = i;
        }
        self.published_entries[oldest] = .{ .key = key.*, .seq = self.published_seq };
    }
    fn pruneBudgetLocked(self: *HiveDaemon, now_ms: i64) void {
        var keep: usize = 0;
        for (self.budget_entries[0..self.budget_len]) |sample| {
            if (now_ms -| sample.at_ms < budget_window_ms) {
                self.budget_entries[keep] = sample;
                keep += 1;
            }
        }
        self.budget_len = keep;
    }
    fn budgetUsedLocked(self: *HiveDaemon, now_ms: i64) f64 {
        self.pruneBudgetLocked(now_ms);
        var total: f64 = 0;
        for (self.budget_entries[0..self.budget_len]) |sample| total += sample.ms;
        return total;
    }
    fn chargeBudgetLocked(self: *HiveDaemon, at_ms: i64, ms: f64) void {
        self.pruneBudgetLocked(at_ms);
        const charge = if (std.math.isFinite(ms) and ms > 0) ms else 0;
        if (charge == 0) return;
        if (self.budget_len >= max_budget_entries) {
            // Keep every live charge; coalescing delays expiry to the newer sample.
            self.budget_entries[1].ms += self.budget_entries[0].ms;
            for (0..max_budget_entries - 1) |i| self.budget_entries[i] = self.budget_entries[i + 1];
            self.budget_len = max_budget_entries - 1;
        }
        self.budget_entries[self.budget_len] = .{ .at_ms = at_ms, .ms = charge };
        self.budget_len += 1;
    }
};
fn elapsedMs(start_ms: i64, end_ms: i64) f64 {
    const delta = end_ms -| start_ms;
    if (delta <= 0) return 0;
    return @floatFromInt(delta);
}
fn backoffSeconds(attempts: u16, cadence_s: f64) f64 {
    const exponent: u6 = @intCast(@min(attempts, 30));
    const factor: f64 = @floatFromInt(@as(u64, 1) << exponent);
    return @min(60.0, factor * cadence_s);
}
fn hashParts(parts: []const []const u8) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (parts) |part| hasher.update(part);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}
pub fn geometryDigestKey(geometry: []const u8) [64]u8 {
    return hashParts(&.{geometry});
}
fn retryKey(model_key: *const [64]u8, genome_id: []const u8) [64]u8 {
    return hashParts(&.{ model_key[0..], "|", genome_id });
}
fn publishKey(model_key: *const [64]u8, geometry_digest: []const u8, genome_id: []const u8) [64]u8 {
    return hashParts(&.{ model_key[0..], "|", geometry_digest, "|", genome_id });
}
