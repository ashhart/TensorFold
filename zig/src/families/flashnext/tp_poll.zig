//! Short handoffs poll briefly before sleeping; both time and count bound the CPU spin.
const std = @import("std");

pub const spin_ns = 100_000;
pub const spin_polls = 4096;
pub const sleep_ns = 50_000;

pub const Backoff = struct {
    spins: u32 = 0,

    pub fn pause(b: *Backoff, comptime Clock: type, elapsed_ns: u64) void {
        if (elapsed_ns < spin_ns and b.spins < spin_polls) {
            b.spins += 1;
            std.atomic.spinLoopHint();
        } else Clock.pause(sleep_ns);
    }
};
