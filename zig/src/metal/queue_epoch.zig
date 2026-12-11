//! Monotonic Metal command-queue epoch tracking, fault telemetry, and bounded recovery circuit breaker.
const std = @import("std");
const builtin = @import("builtin");

pub const Error = error{
    MetalQueueEpochStale,
    MetalQueueQuarantined,
};

pub const State = enum {
    active,
    faulted,
    quarantined,
};

/// Bounded policy: exhausting `max_recoveries` attempts within `window_ns` permanently quarantines the queue.
pub const Config = struct {
    max_recoveries: u8 = 3,
    window_ns: u64 = 60 * std.time.ns_per_s,
};

/// Snapshot of a command-queue fault with inline text storage safe across autorelease pool teardown.
pub const FaultRecord = struct {
    epoch: u64 = 0,
    timestamp_ns: u64 = 0,
    reason_buf: [128]u8 = @splat(0),
    reason_len: usize = 0,
    label_buf: [64]u8 = @splat(0),
    label_len: usize = 0,

    pub fn init(epoch: u64, timestamp_ns: u64, reason: []const u8, label: []const u8) FaultRecord {
        var rec: FaultRecord = .{ .epoch = epoch, .timestamp_ns = timestamp_ns };
        const rlen = @min(reason.len, rec.reason_buf.len);
        @memcpy(rec.reason_buf[0..rlen], reason[0..rlen]);
        rec.reason_len = rlen;
        const llen = @min(label.len, rec.label_buf.len);
        @memcpy(rec.label_buf[0..llen], label[0..llen]);
        rec.label_len = llen;
        return rec;
    }

    pub fn reasonText(self: *const FaultRecord) []const u8 {
        return self.reason_buf[0..self.reason_len];
    }

    pub fn labelText(self: *const FaultRecord) []const u8 {
        return self.label_buf[0..self.label_len];
    }
};

/// Monotonic host clock in nanoseconds for recovery window enforcement on POSIX hosts.
pub fn monotonicNs() u64 {
    if (comptime builtin.os.tag == .windows) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Tracks command-queue epoch identity, last fault details, and sliding-window recovery quarantine.
pub const EpochTracker = struct {
    pub const max_window_cap: usize = 16;

    config: Config = .{},
    epoch: u64 = 0,
    state: State = .active,
    fault_count: u64 = 0,
    recovery_total: u64 = 0,
    last_fault: ?FaultRecord = null,
    window_times: [max_window_cap]u64 = @splat(0),
    window_len: usize = 0,

    pub fn init(config: Config) EpochTracker {
        return .{ .config = config };
    }

    pub fn currentEpoch(self: *const EpochTracker) u64 {
        return self.epoch;
    }

    pub fn lastFault(self: *const EpochTracker) ?FaultRecord {
        return self.last_fault;
    }

    pub fn isQuarantined(self: *const EpochTracker) bool {
        return self.state == .quarantined;
    }

    /// Reject any caller handle or submission tagged with a superseded queue epoch.
    pub fn requireEpoch(self: *const EpochTracker, epoch: u64) error{MetalQueueEpochStale}!void {
        if (epoch != self.epoch) return error.MetalQueueEpochStale;
    }

    /// Record a device/queue fault against the current epoch; stale-epoch faults are ignored.
    pub fn recordFault(self: *EpochTracker, epoch: u64, now_ns: u64, reason: []const u8, label: []const u8) void {
        if (epoch != self.epoch) return;
        self.fault_count += 1;
        self.last_fault = FaultRecord.init(epoch, now_ns, reason, label);
        if (self.state != .quarantined) self.state = .faulted;
    }

    /// Drop recovery timestamps strictly older than `config.window_ns` before `now_ns`.
    pub fn pruneWindow(self: *EpochTracker, now_ns: u64) void {
        if (self.window_len == 0) return;
        var keep: usize = 0;
        for (self.window_times[0..self.window_len]) |ts| {
            if (now_ns -| ts < self.config.window_ns) {
                self.window_times[keep] = ts;
                keep += 1;
            }
        }
        self.window_len = keep;
    }

    /// Number of recovery attempts recorded inside the active sliding window as of `now_ns`.
    pub fn recoveriesInWindow(self: *EpochTracker, now_ns: u64) usize {
        self.pruneWindow(now_ns);
        return self.window_len;
    }

    /// Check whether another recovery is permitted at `now_ns`, tripping permanent quarantine if exhausted.
    pub fn checkRecoveryAllowed(self: *EpochTracker, now_ns: u64) error{MetalQueueQuarantined}!void {
        if (self.state == .quarantined) return error.MetalQueueQuarantined;
        self.pruneWindow(now_ns);
        const cap: usize = @min(@as(usize, self.config.max_recoveries), max_window_cap);
        if (self.window_len >= cap) {
            self.state = .quarantined;
            return error.MetalQueueQuarantined;
        }
    }

    /// Record an admitted attempt, including a failed wait, so repeated timeouts also exhaust the breaker.
    pub fn recordRecoveryAttempt(self: *EpochTracker, now_ns: u64) void {
        self.window_times[self.window_len] = now_ns;
        self.window_len += 1;
    }

    /// Advance the epoch after an admitted attempt finishes queue replacement and residency rebind.
    pub fn completeRecovery(self: *EpochTracker, now_ns: u64) error{MetalQueueQuarantined}!u64 {
        try self.checkRecoveryAllowed(now_ns);
        self.recordRecoveryAttempt(now_ns);
        self.epoch += 1;
        self.recovery_total += 1;
        self.state = .active;
        return self.epoch;
    }
};
