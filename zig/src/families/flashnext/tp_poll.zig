//! Short handoffs poll briefly before sleeping; both time and count bound the CPU spin.
const std = @import("std");

pub const spin_ns = 100_000;
pub const spin_polls = 4096;
pub const sleep_ns = 50_000;
/// The step both ranks take spins through a normal step's skew before it sleeps: decode never waits on a sleep.
pub const step_spin_ns = 50 * std.time.ns_per_ms;
pub const step_spin_polls = 1 << 22;

pub const Backoff = struct {
    spins: u32 = 0,
    limit_ns: u64 = spin_ns,
    limit_polls: u32 = spin_polls,

    pub fn pause(b: *Backoff, comptime Clock: type, elapsed_ns: u64) void {
        if (elapsed_ns < b.limit_ns and b.spins < b.limit_polls) {
            b.spins += 1;
            std.atomic.spinLoopHint();
        } else Clock.pause(sleep_ns);
    }
};
