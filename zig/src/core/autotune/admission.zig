//! Shared exclusion for admission, reservations and quiescent trial ownership.

const std = @import("std");
const gov = @import("governor.zig");

pub const Signals = struct {
    active_requests: std.atomic.Value(u32) = .init(0),
    generation: std.atomic.Value(u64) = .init(0),
    thermal_blocked: std.atomic.Value(bool) = .init(false),
    waiting: std.atomic.Value(bool) = .init(false),
    owned: std.atomic.Value(bool) = .init(false),
    pending: ?gov.TrialRunner = null,

    pub fn acquire(self: *Signals) bool {
        return self.owned.cmpxchgStrong(false, true, .acquire, .monotonic) == null;
    }

    pub fn release(self: *Signals) void {
        self.owned.store(false, .release);
    }

    /// Busy means unadmitted: retry before serving; a waiting request prevents further tuning work.
    pub fn requestBegin(self: *Signals) error{ Busy, SignalOverflow }!void {
        self.waiting.store(true, .release);
        if (!self.acquire()) return error.Busy;
        defer self.release();
        self.waiting.store(false, .release);
        const count = self.active_requests.load(.acquire);
        if (count == std.math.maxInt(u32)) return error.SignalOverflow;
        self.cancelPending();
        _ = self.generation.fetchAdd(1, .release);
        _ = self.active_requests.fetchAdd(1, .release);
    }

    /// Caller must hold ownership; the runner and signals must outlive pending trials or owner stop().
    pub fn cancelPending(self: *Signals) void {
        if (self.pending) |runner| runner.vtable.cancel(runner.ptr);
        self.pending = null;
    }

    pub fn requestEnd(self: *Signals) error{NoRequest}!void {
        var count = self.active_requests.load(.acquire);
        while (true) {
            if (count == 0) return error.NoRequest;
            count = self.active_requests.cmpxchgWeak(count, count - 1, .acq_rel, .acquire) orelse break;
        }
    }
};
