//! The expert pipe's view of the GPU's gate.
const std = @import("std");

/// The host side of the GPU's gate (an MTLSharedEvent): the GPU sets it after a route, the host after the demand.
pub const Gate = struct {
    ctx: *anyopaque,
    value: *const fn (*anyopaque) u64,
    set: *const fn (*anyopaque, u64) void,
    wait: *const fn (*anyopaque, u64, u64) bool,

    pub fn of(comptime Ev: type, ev: Ev) Gate {
        const F = struct {
            fn get(c: *anyopaque) Ev {
                return .{ .id = @ptrCast(@alignCast(c)) };
            }
            fn value(c: *anyopaque) u64 {
                return get(c).value();
            }
            fn set(c: *anyopaque, v: u64) void {
                get(c).set(v);
            }
            fn wait(c: *anyopaque, v: u64, ms: u64) bool {
                return get(c).wait(v, ms);
            }
        };
        return .{ .ctx = @ptrCast(ev.id), .value = F.value, .set = F.set, .wait = F.wait };
    }

    /// Spins briefly (the route usually lands within microseconds of the host asking), then blocks.
    pub fn reach(g: Gate, v: u64) bool {
        var spins: usize = 0;
        blocked = false;
        while (spins < 4000) : (spins += 1) {
            if (g.value(g.ctx) >= v) return true;
            std.atomic.spinLoopHint();
        }
        // TF_QWEN4_GPU_WARM=2: keep polling instead of sleeping, so no wake-up lies between the route and its demand.
        if (poll_ns != 0) {
            const until = now() + poll_ns;
            while (now() < until) for (0..64) |_| {
                if (g.value(g.ctx) >= v) return true;
                std.atomic.spinLoopHint();
            };
        }
        blocked = true;
        return g.wait(g.ctx, v, 20_000);
    }
};

/// Diagnostics (the pipe thread's): whether its last `reach` ran out of spins and blocked.
pub var blocked: bool = false;
/// How long `reach` polls after its spins before it blocks (gpu_warm.zig sets it; 0: not at all).
pub var poll_ns: u64 = 0;

fn now() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}
