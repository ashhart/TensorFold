//! Opt-in auto-serve latency evidence per stream: queue wait, measured TTFT and inter-token delivery gaps.
const std = @import("std");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;

/// Samples older than this leave a window.
pub const window_ns: i96 = 2 * std.time.ns_per_s;
/// A decoding stream silent this long counts as stalled, and its open gap joins the inter-token samples.
pub const stall_ns: i96 = std.time.ns_per_s;

/// One timestamped duration, in microseconds.
const Sample = struct { at: i64, us: u32 };

fn micros(ns: i96) u32 {
    return @intCast(std.math.clamp(@divTrunc(ns, std.time.ns_per_us), 0, std.math.maxInt(u32)));
}

/// The newest `cap` samples; a full ring drops its oldest, so heavy traffic keeps the latest part of a window.
fn Ring(comptime cap: usize) type {
    return struct {
        const Self = @This();
        buf: [cap]Sample = undefined,
        len: usize = 0,
        next: usize = 0,

        fn push(r: *Self, at: i96, ns: i96) void {
            r.buf[r.next] = .{ .at = @intCast(at), .us = micros(ns) };
            r.next = (r.next + 1) % cap;
            r.len = @min(r.len + 1, cap);
        }

        fn collect(r: *const Self, from: i96, out: *Bag) void {
            for (r.buf[0..r.len]) |s| if (s.at >= from) out.add(s.us);
        }
    };
}

/// A window's durations; `p95` sorts them in place.
const Bag = struct {
    buf: [1280]u32 = undefined,
    n: u32 = 0,

    fn add(b: *Bag, us: u32) void {
        if (b.n == b.buf.len) return;
        b.buf[b.n] = us;
        b.n += 1;
    }

    /// Nearest-rank 95th percentile in whole milliseconds, rounded up; 0 with no sample.
    fn p95(b: *Bag) u32 {
        if (b.n == 0) return 0;
        const v = b.buf[0..b.n];
        std.mem.sort(u32, v, {}, std.sort.asc(u32));
        const rank = (@as(usize, b.n) * 95 + 99) / 100;
        return @intCast((@as(u64, v[rank - 1]) + 999) / 1000);
    }
};

/// Every sample the host took while auto-serve is on; written and read under the host mutex.
pub const Recorder = struct {
    tpot: Ring(1024) = .{}, // a stream's gap between deliveries, over the tokens the later one carried
    ttft: Ring(256) = .{}, // first delivery minus admission
    queue: Ring(256) = .{}, // admission minus arrival
    singles: u64 = 0, // deliveries of one token after a stream's first
    bursts: u64 = 0, // deliveries of several tokens at once (accepted drafts), counted apart from single tokens
    burst_tokens: u64 = 0,

    /// The job left the queue at `at`: its wait is `at - submitted`.
    pub fn admitted(r: *Recorder, job: *const Job, at: i96) void {
        r.queue.push(at, at - job.submitted);
    }

    /// `n` tokens reached the job's sink at `now`: the first delivery is its TTFT, each later one a gap per token.
    pub fn delivered(r: *Recorder, job: *Job, n: usize, now: i96) void {
        if (n == 0) return;
        defer job.served_ns = now;
        const last = job.served_ns orelse {
            if (job.admitted_ns) |at| r.ttft.push(now, now - at);
            return;
        };
        if (n == 1) r.singles += 1 else {
            r.bursts += 1;
            r.burst_tokens += n;
        }
        r.tpot.push(now, @divTrunc(now - last, @as(i96, @intCast(n))));
    }
};

/// A window's latency statistics, each a nearest-rank p95 with the count of samples behind it.
pub const Snapshot = struct {
    p95_tpot_ms: u32 = 0,
    tpot_samples: u32 = 0,
    p95_ttft_ms: u32 = 0,
    ttft_samples: u32 = 0,
    p95_queue_ms: u32 = 0,
    queue_samples: u32 = 0,
    stalled: u32 = 0,
    singles: u64 = 0,
    bursts: u64 = 0,
    burst_tokens: u64 = 0,
};

/// A job whose reply streams tokens (a warm pass, a prompt-only or a zero-token request never delivers any).
fn streams(job: *const Job) bool {
    return !job.request.background and job.request.max_tokens > 0 and !job.request.promptOnly();
}

/// The window to `now`: recorded samples plus open waits (lower bounds) of queued, unanswered and stalled jobs.
pub fn measure(r: *const Recorder, queued: []const *Job, admitted: []const *Job, now: i96) Snapshot {
    const from = now - window_ns;
    var tpot: Bag = .{};
    var ttft: Bag = .{};
    var queue: Bag = .{};
    r.tpot.collect(from, &tpot);
    r.ttft.collect(from, &ttft);
    r.queue.collect(from, &queue);
    for (queued) |job| queue.add(micros(now - job.submitted));
    var stalled: u32 = 0;
    for (admitted) |job| {
        if (!streams(job)) continue;
        if (job.served_ns) |last| {
            if (now - last < stall_ns) continue;
            stalled += 1;
            tpot.add(micros(now - last));
        } else if (job.admitted_ns) |at| ttft.add(micros(now - at));
    }
    return .{
        .tpot_samples = tpot.n,
        .p95_tpot_ms = tpot.p95(),
        .ttft_samples = ttft.n,
        .p95_ttft_ms = ttft.p95(),
        .queue_samples = queue.n,
        .p95_queue_ms = queue.p95(),
        .stalled = stalled,
        .singles = r.singles,
        .bursts = r.bursts,
        .burst_tokens = r.burst_tokens,
    };
}

/// What one auto-serve sample reads from the host's shared lists and counters, copied under the host mutex.
pub const Taken = struct {
    lat: Snapshot = .{},
    queued: usize = 0,
    admitted: usize = 0,
    decoded_tokens: u64 = 0, // every stream's tokens in the window: aggregate throughput, never a latency
    prefill_rate: f64 = 0,
    prefill_at: i96 = 0,
    failures: u64 = 0, // requests the host ended failed, all reasons, since it opened
};

/// Copies the sample's inputs under the host mutex, so a submit or cancel on another thread cannot move them.
pub fn take(h: *LaneHost, now: i96) Taken {
    h.mutex.lockUncancelable(h.io);
    defer h.mutex.unlock(h.io);
    var decoded: u64 = 0;
    for (h.decoded.items) |m| if (m.at >= now - window_ns) {
        decoded += m.tokens;
    };
    var failures: u64 = 0;
    for (h.load.failures) |n| failures += n;
    return .{
        .lat = measure(&h.auto_serve.lat, h.queued.items, h.admitted.items, now),
        .queued = h.queued.items.len,
        .admitted = h.admitted.items.len,
        .decoded_tokens = decoded,
        .prefill_rate = h.st.prefill_rate,
        .prefill_at = h.st.prefill_at,
        .failures = failures,
    };
}

/// Records a delivery of `n` tokens to `job` (auto-serve on); the caller does not hold the host mutex.
pub fn noteDelivered(h: *LaneHost, job: *Job, n: usize) void {
    const now = std.Io.Clock.awake.now(h.io).toNanoseconds();
    h.mutex.lockUncancelable(h.io);
    defer h.mutex.unlock(h.io);
    h.auto_serve.lat.delivered(job, n, now);
}
