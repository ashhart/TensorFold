//! Rapid-RAM-drop admission cooldown guard (>=12% drop within 15s -> 60s healthy recovery hold).
const std = @import("std");
const Allocator = std.mem.Allocator;
const pressure = @import("pressure.zig");

pub const RapidDropError = error{
    InvalidRapidDropConfig,
};

/// Inline fast-path deque capacity before spilling seamlessly to an exact dynamic ring buffer.
pub const inline_deque_capacity: usize = 64;

/// Configuration for sharp free-memory drop detection and healthy-recovery cooldown holds.
pub const RapidDropConfig = struct {
    enabled: bool = false,
    window_ms: u64 = 15_000,
    drop_threshold_bps: u16 = 1_200,
    hold_ms: u64 = 60_000,
    healthy_pressure_bps: u16 = 7_500,

    pub fn active() RapidDropConfig {
        return .{ .enabled = true };
    }

    pub fn validate(self: RapidDropConfig) RapidDropError!void {
        if (!self.enabled) return;
        if (self.window_ms == 0 or self.hold_ms == 0) return error.InvalidRapidDropConfig;
        if (self.drop_threshold_bps == 0 or self.drop_threshold_bps > pressure.bps_scale) {
            return error.InvalidRapidDropConfig;
        }
        if (self.healthy_pressure_bps == 0 or self.healthy_pressure_bps > pressure.bps_scale) {
            return error.InvalidRapidDropConfig;
        }
    }
};

/// Outcome reported after evaluating one timestamped memory telemetry observation.
pub const RapidDropOutcome = struct {
    drop_bps: u16 = 0,
    triggered: bool = false,
    cooldown_active: bool = false,
    recovered: bool = false,
    remaining_hold_ms: u64 = 0,
};

const DequeSample = struct {
    ts_ms: u64 = 0,
    free_bytes: u64 = 0,
};

/// Exact monotonic-max deque sliding detector holding admissions after sudden RAM drops.
pub const RapidDropGuard = struct {
    cfg: RapidDropConfig = .{},
    inline_buf: [inline_deque_capacity]DequeSample = @splat(.{}),
    heap_buf: []DequeSample = &.{},
    head: usize = 0,
    len: usize = 0,
    last_ts_ms: u64 = 0,
    cooldown_active: bool = false,
    healthy_since_ms: ?u64 = null,
    triggers: u64 = 0,
    recoveries: u64 = 0,

    pub fn init(cfg: RapidDropConfig) RapidDropError!RapidDropGuard {
        try cfg.validate();
        return .{ .cfg = cfg };
    }

    /// Releases any dynamic deque storage allocated beyond the inline fast-path buffer.
    pub fn deinit(self: *RapidDropGuard, a: Allocator) void {
        if (self.heap_buf.len > 0) a.free(self.heap_buf);
        self.heap_buf = &.{};
        self.head = 0;
        self.len = 0;
    }

    pub fn isEnabled(self: *const RapidDropGuard) bool {
        return self.cfg.enabled;
    }

    pub fn isCooldownActive(self: *const RapidDropGuard) bool {
        return self.cfg.enabled and self.cooldown_active;
    }

    /// Evaluates one timestamped sample against the exact inclusive `[ts - window_ms, ts]` peak.
    pub fn observe(
        self: *RapidDropGuard,
        a: Allocator,
        now_ms: u64,
        tel: pressure.MemoryTelemetry,
    ) Allocator.Error!RapidDropOutcome {
        if (!self.cfg.enabled) return .{};
        const ts = @max(now_ms, self.last_ts_ms);
        const cutoff = ts -| self.cfg.window_ms;
        const cur_free = tel.freeBytes();

        // Preflight capacity growth before mutating any guard state so OOM is atomic.
        if (self.wouldNeedGrowth(cutoff, ts, cur_free)) {
            try self.grow(a);
        }

        self.last_ts_ms = ts;
        self.evictOlderThan(cutoff);

        const buf = self.activeSlice();
        const peak_free: u64 = if (self.len > 0)
            @max(buf[self.head].free_bytes, cur_free)
        else
            cur_free;

        const drop_bytes = peak_free -| cur_free;
        const drop_bps = if (tel.total_budget_bytes == 0)
            0
        else
            pressure.ratioBps(drop_bytes, tel.total_budget_bytes);

        self.pushMonotonicAssumeCapacity(ts, cur_free);

        var triggered = false;
        var recovered = false;
        if (drop_bps >= self.cfg.drop_threshold_bps) {
            self.cooldown_active = true;
            self.healthy_since_ms = null;
            self.triggers +|= 1;
            triggered = true;
        } else if (self.cooldown_active) {
            const healthy = tel.pressureBps() <= self.cfg.healthy_pressure_bps;
            if (healthy) {
                if (self.healthy_since_ms) |since| {
                    if (ts -| since >= self.cfg.hold_ms) {
                        self.cooldown_active = false;
                        self.healthy_since_ms = null;
                        self.recoveries +|= 1;
                        recovered = true;
                    }
                } else {
                    self.healthy_since_ms = ts;
                }
            } else {
                self.healthy_since_ms = null;
            }
        }

        return .{
            .drop_bps = drop_bps,
            .triggered = triggered,
            .cooldown_active = self.cooldown_active,
            .recovered = recovered,
            .remaining_hold_ms = self.remainingHoldMs(ts),
        };
    }

    /// Returns milliseconds remaining in the active healthy-recovery hold, or 0 when clear.
    pub fn remainingHoldMs(self: *const RapidDropGuard, now_ms: u64) u64 {
        if (!self.isCooldownActive()) return 0;
        const since = self.healthy_since_ms orelse return self.cfg.hold_ms;
        const elapsed = @max(now_ms, self.last_ts_ms) -| since;
        return self.cfg.hold_ms -| elapsed;
    }

    /// Returns ceiling seconds remaining in the cooldown hold for HTTP Retry-After responses.
    pub fn remainingRetryAfterSeconds(self: *const RapidDropGuard, now_ms: u64) u32 {
        const rem_ms = self.remainingHoldMs(now_ms);
        if (rem_ms == 0) return 0;
        const secs: u64 = (rem_ms + 999) / 1_000;
        return @intCast(@min(secs, std.math.maxInt(u32)));
    }

    fn activeSlice(self: *const RapidDropGuard) []const DequeSample {
        return if (self.heap_buf.len > 0) self.heap_buf else &self.inline_buf;
    }

    fn activeSliceMut(self: *RapidDropGuard) []DequeSample {
        return if (self.heap_buf.len > 0) self.heap_buf else &self.inline_buf;
    }

    fn wouldNeedGrowth(self: *const RapidDropGuard, cutoff_ms: u64, ts_ms: u64, free_bytes: u64) bool {
        const buf = self.activeSlice();
        if (self.len < buf.len) return false;
        if (self.len > 0 and buf[self.head].ts_ms < cutoff_ms) return false;
        const back = buf[(self.head + self.len - 1) % buf.len];
        if (back.free_bytes <= free_bytes or back.ts_ms == ts_ms) return false;
        return true;
    }

    fn grow(self: *RapidDropGuard, a: Allocator) Allocator.Error!void {
        const cur = self.activeSlice();
        const new_cap = std.math.mul(usize, cur.len, 2) catch return error.OutOfMemory;
        const next = try a.alloc(DequeSample, new_cap);
        const first = @min(self.len, cur.len - self.head);
        @memcpy(next[0..first], cur[self.head .. self.head + first]);
        const second = self.len - first;
        if (second > 0) {
            @memcpy(next[first .. first + second], cur[0..second]);
        }
        if (self.heap_buf.len > 0) a.free(self.heap_buf);
        self.heap_buf = next;
        self.head = 0;
    }

    fn evictOlderThan(self: *RapidDropGuard, cutoff_ms: u64) void {
        const buf = self.activeSlice();
        while (self.len > 0) {
            if (buf[self.head].ts_ms >= cutoff_ms) break;
            self.head = (self.head + 1) % buf.len;
            self.len -= 1;
        }
    }

    fn pushMonotonicAssumeCapacity(self: *RapidDropGuard, ts_ms: u64, free_bytes: u64) void {
        const buf = self.activeSliceMut();
        while (self.len > 0) {
            const back = buf[(self.head + self.len - 1) % buf.len];
            if (back.free_bytes <= free_bytes) {
                self.len -= 1;
                continue;
            }
            if (back.ts_ms == ts_ms) return;
            break;
        }
        buf[(self.head + self.len) % buf.len] = .{ .ts_ms = ts_ms, .free_bytes = free_bytes };
        self.len += 1;
    }
};
