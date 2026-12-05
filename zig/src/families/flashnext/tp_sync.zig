//! A completed producer and a CPU publication precede every consumer command buffer.
const std = @import("std");
const poll = @import("tp_poll.zig");
const State = @import("tp_host_wait.zig").State;

pub fn Session(comptime Metal: type, comptime Clock: type) type {
    return struct {
        const Self = @This();
        pub const Timer = Clock;
        pub const timeout_ns = 30 * std.time.ns_per_s;
        metrics: @import("tp_sync_stats.zig").Stats = .{},
        event: ?Metal.SharedEvent = null,
        ticket: u64 = 0,
        active: bool = false,
        abandoned: bool = false,
        drop_ready: bool = false,
        failure: ?anyerror = null,
        guard: ?State = null,
        seconds: f64 = 0,

        pub fn check(s: *const Self) !void {
            try s.checkOwn();
            if (s.guard) |guard| try guard.checkFlags();
        }

        fn checkOwn(s: *const Self) !void {
            if (s.failure) |err| return err;
            if (s.abandoned) return error.TpGpuTimeout;
        }

        /// An incomplete refusal retains the buffer, its owner all backing; a stop never refuses: the buffer ends.
        pub fn submit(s: *Self, buffer: Metal.CommandBuffer) !void {
            return s.submitInner(buffer) catch |err| {
                s.failure = err;
                return err;
            };
        }

        fn submitInner(s: *Self, buffer: Metal.CommandBuffer) !void {
            try s.check();
            const cb = buffer.retain();
            cb.commit();
            var completed = false;
            defer if (completed) cb.release() else {
                s.abandoned = true;
            };
            const began = try Clock.now();
            var backoff: poll.Backoff = .{};
            var gate: @import("../../core/peer_failure.zig").Gate = .{};
            var polls: u64 = 0;
            while (polls <= timeout_ns / poll.sleep_ns + poll.spin_polls + 1) : (polls += 1) {
                try s.checkOwn();
                if (s.guard) |guard| try guard.checkFailed();
                switch (cb.status()) {
                    .completed => {
                        completed = true;
                        if (cb.gpuTimes()) |t| s.seconds += t[1] - t[0];
                        return;
                    },
                    .@"error" => {
                        completed = true;
                        return error.TpGpuFailed;
                    },
                    else => {},
                }
                const now = try Clock.now();
                if (now < began) return error.TpClockFailed;
                if (s.guard) |guard| if (gate.due(now - began)) try guard.checkPeer();
                if (now - began >= timeout_ns) return error.TpGpuTimeout;
                backoff.pause(Clock, now - began);
            }
            return error.TpGpuTimeout;
        }

        /// Only the caller that confirmed the peer's payload may publish this next buffer's dependency.
        pub fn resumeAfterPublication(s: *Self, queue: Metal.Queue, mode: Metal.DispatchType) !Metal.ComputeEncoder {
            try s.check();
            if (s.ticket == std.math.maxInt(u64)) return error.TpEventExhausted;
            s.ticket += 1;
            s.event.?.set(s.ticket);
            const next = queue.commandBuffer();
            next.waitFor(s.event.?, s.ticket);
            s.active = true;
            return next.compute(mode);
        }

        pub fn takeSeconds(s: *Self) f64 {
            const seconds = s.seconds;
            s.seconds = 0;
            return seconds;
        }

        pub fn end(s: *Self, enc: Metal.ComputeEncoder) void {
            if (s.active) enc.end();
            s.active = false;
        }
    };
}
