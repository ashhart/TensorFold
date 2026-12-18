const std = @import("std");

pub const Verdict = enum { ok, timeout_408 };

pub const Config = struct {
    min_bytes_per_sec: u64 = 262_144,
    grace_period_ns: u64 = std.time.ns_per_s,
    body_read_timeout_ns: u64 = 30 * std.time.ns_per_s,
};

/// Poll with a monotonic timestamp even when no bytes arrive; timeout_408 means close and release buffers.
pub const Guard = struct {
    config: Config,
    started_ns: u64,
    last_now_ns: u64,
    elapsed_ns: u64 = 0,
    received_bytes: u64 = 0,
    timed_out: bool = false,

    pub fn init(config: Config, started_ns: u64) Guard {
        return .{ .config = config, .started_ns = started_ns, .last_now_ns = started_ns };
    }

    /// After grace, compare cumulative bytes against the full elapsed interval without rounding or division.
    pub fn observe(self: *Guard, now_ns: u64, additional_bytes: u64) Verdict {
        if (self.timed_out) return .timeout_408;
        if (now_ns < self.last_now_ns) return self.expire();
        self.elapsed_ns = std.math.sub(u64, now_ns, self.started_ns) catch return self.expire();
        self.last_now_ns = now_ns;
        self.received_bytes = std.math.add(u64, self.received_bytes, additional_bytes) catch
            return self.expire();
        if (self.elapsed_ns >= self.config.body_read_timeout_ns) return self.expire();
        if (self.elapsed_ns <= self.config.grace_period_ns) return .ok;
        const delivered = std.math.mul(u128, self.received_bytes, std.time.ns_per_s) catch
            return self.expire();
        const required = std.math.mul(u128, self.config.min_bytes_per_sec, self.elapsed_ns) catch
            return self.expire();
        if (delivered < required) return self.expire();
        return .ok;
    }

    fn expire(self: *Guard) Verdict {
        self.timed_out = true;
        return .timeout_408;
    }
};
