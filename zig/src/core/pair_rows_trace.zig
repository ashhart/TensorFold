//! Host-side relay-stage timings for TF_Q27_PAIR_TRACE: the seam loop's wall-time ledger.
const std = @import("std");

const ticks_per_ms: u64 = 24_000;

/// Host-side atomic-step timings for TF_Q27_PAIR_TRACE: where a relayed seam's wall time goes.
pub const Trace = struct {
    n: u64 = 0,
    /// Step 1: from the loop top to posted(x) — encode/commit lag while the seam is queued.
    post_wait: u64 = 0,
    /// Step 2: the writeSignalFrom call itself (kext submit, no flush).
    submit: u64 = 0,
    /// Step 3: from submit to the peer's flag word reaching x (the peer land RTT).
    peer_wait: u64 = 0,

    /// The mean over the last `n` exchanges, the TF_Q27_PAIR_TRACE_EVERY that ended them.
    pub fn log(t: *Trace, rank: u32, n: u64) void {
        const us = struct {
            fn f(ticks: u64, count: u64) u64 {
                return if (count == 0) 0 else ticks * 1000 / (count * ticks_per_ms);
            }
        }.f;
        std.log.info("pair rank {d}: trace n={d} post_wait={d}us submit={d}us peer_wait={d}us sum={d}us/exchange", .{
            rank, t.n, us(t.post_wait, n), us(t.submit, n), us(t.peer_wait, n), us(t.post_wait + t.submit + t.peer_wait, n),
        });
        t.post_wait = 0;
        t.submit = 0;
        t.peer_wait = 0;
    }
};
