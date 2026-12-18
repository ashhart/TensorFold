//! Short handoffs poll briefly before sleeping; both time and count bound the CPU spin.
const std = @import("std");

pub const spin_ns = 100_000;
pub const spin_polls = 4096;
pub const sleep_ns = 50_000;
/// The step both ranks take spins through a normal step's skew before it sleeps: decode never waits on a sleep.
pub const step_spin_ns = 50 * std.time.ns_per_ms;
pub const step_spin_polls = 1 << 22;
/// TF_FLASHNEXT_TP_HOST_NAP=1: a wait for the next request or its answer doubles its sleeps up to this.
pub const nap_max_ns = std.time.ns_per_ms;
/// TF_FLASHNEXT_TP_HOST_NAP=1: the step both ranks take spins through this much skew, then sleeps as a handoff does.
pub const nap_step_spin_ns = std.time.ns_per_ms;

pub const Backoff = struct {
    spins: u32 = 0,
    limit_ns: u64 = spin_ns,
    limit_polls: u32 = spin_polls,
    max_sleep_ns: u64 = sleep_ns, // sleep_ns: every sleep is sleep_ns; more: each sleep doubles until it reaches this
    next_sleep_ns: u64 = sleep_ns,

    pub fn pause(b: *Backoff, comptime Clock: type, elapsed_ns: u64) void {
        if (elapsed_ns < b.limit_ns and b.spins < b.limit_polls) {
            b.spins += 1;
            std.atomic.spinLoopHint();
        } else {
            Clock.pause(b.next_sleep_ns);
            b.next_sleep_ns = @min(b.next_sleep_ns *| 2, @max(b.max_sleep_ns, sleep_ns));
        }
    }

    /// The same spin, then sleeps doubling from sleep_ns to nap_max_ns: a long idle wait wakes ~1,000 times a second.
    pub fn napping(b: Backoff) Backoff {
        var out = b;
        out.max_sleep_ns = nap_max_ns;
        return out;
    }
};
