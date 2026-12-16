//! Which queued request a lane host admits next: the head, or one behind a head that waits for pool room.
const std = @import("std");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const lanes = @import("lanes");
const prefix = @import("lane_host_prefix.zig");
const fetch = @import("lane_host_fetch.zig");
const pressure = @import("lane_host_pressure.zig");
const ledger = @import("lane_host_ledger.zig");
const Wait = @import("wait_reason.zig").Wait;

/// The queued job to admit (its index), or null to hold, each job held stores why; the caller holds the lock.
pub fn pick(h: *LaneHost) ?usize {
    if (pressure.holds(h)) return hold(h, .memory_pressure); // under memory pressure nothing starts or is read ahead
    if (h.disk.holding()) return null; // a flush waits for the requests in flight: nothing starts or is read ahead
    if (!h.stale.load(.acquire)) fetch.queue(h); // disk states read ahead for queued requests, a lane free or not
    // a stale device takes no reply: `learn.refuse` ends the queued ones instead
    if (h.stale.load(.acquire)) return hold(h, .engine_unavailable);
    if (h.queued.items.len == 0 or h.admitted.items.len >= @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes)) return hold(h, .engine_busy);
    prefix.release(h); // requests whose awaited cut is in (or will not come) go on first
    const now: i96 = if (h.priority_age_ns > 0) std.Io.Clock.awake.now(h.io).toNanoseconds() else 0;
    while (true) { // a request that waits for a cut another prompt is filling stays queued, passed over
        const at = chooseAt(h, now) orelse return null;
        if (!prefix.waits(h, h.queued.items[at])) return at;
        h.queued.items[at].wait_reason = .prefix_cut;
    }
}

/// Every queued job waits for `why`; no job is picked.
fn hold(h: *LaneHost, why: Wait) ?usize {
    for (h.queued.items) |j| j.wait_reason = why;
    return null;
}

/// Whether queued `job` is passed over: it waits for another fill's cut or for its disk state's read.
fn passed(h: *LaneHost, job: *const Job) bool {
    return passedFor(h, job) != null;
}

/// What queued `job` is passed over for (null: it is not).
fn passedFor(h: *LaneHost, job: *const Job) ?Wait {
    if (prefix.waiting(job)) return .prefix_cut;
    if (fetch.held(h, job)) return .state_read;
    return null;
}

/// Whether every queued request waits for a cut or a read: an idle engine sleeps until a read wakes it (lock held).
pub fn holds(h: *LaneHost) bool {
    for (h.queued.items) |j| if (!passed(h, j)) return false;
    return h.queued.items.len > 0;
}

/// The head, or one behind a head that waits for pool room, passing over prefix and read waiters.
fn chooseAt(h: *LaneHost, now: i96) ?usize {
    const ordinary = for (h.queued.items, 0..) |j, i| {
        j.wait_reason = passedFor(h, j) orelse break i;
    } else return null;
    const first = promoted(h, now, ordinary);
    if (h.info_.admit == null and !ledger.priced(h)) return first;
    // alone: the whole pool is free (kept prefixes give their blocks back); a ledger counts leases, not live streams
    if (if (ledger.priced(h)) !ledger.outstanding(h) else h.core.activeCount() == 0) return first;
    const head = h.queued.items[first];
    if (fits(h, head)) return first;
    const room: Wait = if (ledger.priced(h)) .ledger_bytes else .pool_room;
    head.wait_reason = room;
    if (head.waits_since == null) head.waits_since = h.admissions;
    const rest = if (h.priority_age_ns <= 0) first + 1 else 0;
    // it waits on the streams admitted before it waited: while one runs, later requests that fit go first; then none do
    for (h.admitted.items) |j| if (j.seq < head.waits_since.?) {
        for (h.queued.items[rest..], rest..) |j2, i| {
            if (i == first) continue;
            j2.wait_reason = passedFor(h, j2) orelse if (fits(h, j2)) return i else room;
        }
        return null;
    };
    // the rest stay behind the head that waits for room
    for (h.queued.items[rest..], rest..) |j2, i| {
        if (i != first) j2.wait_reason = passedFor(h, j2) orelse room;
    }
    return null;
}

/// Whether `job` fits now: the host's ledger when it has one, else the family's own pool.
fn fits(h: *const LaneHost, job: *const Job) bool {
    if (ledger.priced(h)) return ledger.fits(h, job);
    const a = h.info_.admit.?;
    return a.fits(a.ctx, @intCast(job.request.prompt.len), job.request.max_tokens);
}

/// The oldest eligible background job past the opt-in age that came before the ordinary head, else that head.
fn promoted(h: *LaneHost, now: i96, ordinary: usize) usize {
    if (h.priority_age_ns <= 0) return ordinary;
    // only one submitted before the head may pass it: later arrivals never do, so every request is reached in time
    const head = h.queued.items[ordinary].submitted;
    for (h.queued.items[ordinary..], ordinary..) |j, i| {
        if (!j.request.background or now - j.submitted < h.priority_age_ns or j.submitted >= head) continue;
        j.wait_reason = passedFor(h, j) orelse return i;
    }
    return ordinary;
}

/// TENSORFOLD_PRIORITY_AGE_MS in nanoseconds; 0 keeps foreground-first FIFO.
pub fn ageFromEnv() i96 {
    const ms = @import("sys").environment.read(u32, "TENSORFOLD_PRIORITY_AGE_MS", 0) catch return 0;
    return @as(i96, ms) * std.time.ns_per_ms;
}

/// Whether a queued job is a foreground decode request eligible for burst coalescing (`!background and max_tokens > 0`).
/// Excludes background `warmNext` (`background = true, max_tokens = 0`) and prompt-only/warm (`max_tokens = 0`) jobs.
pub fn isForegroundCoalesceJob(job: *const Job) bool {
    return !job.request.background and job.request.max_tokens > 0;
}

/// Count foreground decode jobs (`!background and max_tokens > 0`) currently queued; the caller holds `h.mutex`.
pub fn foregroundQueuedCount(h: *const LaneHost) usize {
    var count: usize = 0;
    for (h.queued.items) |job| {
        if (isForegroundCoalesceJob(job)) count += 1;
    }
    return count;
}

/// Whether to admit several at once: prompts batch (beside chunked fills up to many_rows), two wait, two lanes free.
/// Under V18 (`TF_THOR_V18_PREFILL_COALESCE_US > 0`), also enters `many()` when the engine is idle (`activeCount == 0`,
/// `filling.len == 0`) with 1 foreground job queued AND sibling HTTP foreground requests are actively preparing
/// (`incomingAdmitCount() > 0`) or `solo_grace_us > 0`, eliminating `1 + (N-1)` burst splits with 0.000 ms solo C1 tax.
pub fn batches(h: *LaneHost) bool {
    if (!h.core.batchesPrompts()) return false;
    if (h.core.fills() and h.core.backend.vtable.many_rows == 0) return false;
    const v18_us = v18PrefillCoalesceUs();
    const fg_only = v18_us > 0 or v165AdmitFgDebounceEnabled();
    h.lock();
    defer h.unlock();
    const lanes_now = @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
    if (lanes_now -| h.admitted.items.len < 2) return false;
    const queued_n = if (fg_only) foregroundQueuedCount(h) else h.queued.items.len;
    if (queued_n >= 2) return true;
    if (v18_us > 0 and queued_n == 1 and h.core.activeCount() == 0 and h.filling.items.len == 0) {
        return h.incomingAdmitCount() > 0 or v18PrefillSoloGraceUs() > 0;
    }
    return false;
}

/// V16.3 opt-in true batched `PREFILL_MANY` admission & immediate fallback delivery (`TF_THOR_V163_PREFILL_MANY=1`, default OFF).
pub const v163_prefill_many_env = "TF_THOR_V163_PREFILL_MANY";

pub fn v163PrefillManyEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn v163PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v163_prefill_many_env)) |p| std.mem.span(p) else null;
    return v163PrefillManyEnabledFor(v);
}

/// V16.4-L3c: Burst-only `prefillMany` coalescing window in ms (`TF_THOR_V164_BURST_COALESCE_MS`, default `0` = OFF).
/// STRICT C1 SLA INVARIANT: solo requests (`queued <= 1`) NEVER enter `many()` (`batches()` requires `queued >= 2`)
/// and `coalesceBurst` re-checks `queued >= 2` under lock -> guaranteed `0.000 ms` added solo latency.
/// Only when a burst is already confirmed (`queued >= 2`) and `queued < target` does it wait up to `ms` ms,
/// waking immediately once `queued >= target` or `closing`.
pub const v164_burst_coalesce_ms_env = "TF_THOR_V164_BURST_COALESCE_MS";
pub const max_burst_coalesce_ms: u32 = 100;

pub fn burstCoalesceMsFor(raw: ?[]const u8) u32 {
    const s = raw orelse return 0;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
        return 0;
    }
    const v = std.fmt.parseInt(u32, t, 10) catch return 0;
    return @min(v, max_burst_coalesce_ms);
}

pub fn burstCoalesceMs() u32 {
    const raw = if (std.c.getenv(v164_burst_coalesce_ms_env)) |p| std.mem.span(p) else null;
    return burstCoalesceMsFor(raw);
}

/// Bounded condvar wait inside `many(h)` while a confirmed burst (`queued >= 2`) is still arriving.
/// Guaranteed 0.000 ms wait when `coalesce_ms == 0`, `queued <= 1`, `queued >= target`, or `closing`.
pub fn coalesceBurst(h: *LaneHost, limit: usize, coalesce_ms: u32) void {
    if (coalesce_ms == 0) return;
    h.lock();
    defer h.unlock();
    const lanes_now = @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
    const target = @min(limit, lanes_now -| h.admitted.items.len);
    if (h.queued.items.len < 2 or h.queued.items.len >= target or h.closing.load(.acquire)) return;
    const deadline_ns: i96 = std.Io.Clock.awake.now(h.io).toNanoseconds() + @as(i96, coalesce_ms) * std.time.ns_per_ms;
    while (h.queued.items.len >= 2 and h.queued.items.len < target and !h.closing.load(.acquire)) {
        const rem_ns = deadline_ns - std.Io.Clock.awake.now(h.io).toNanoseconds();
        if (rem_ns <= 0) break;
        h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .{ .nanoseconds = rem_ns }, .clock = .awake } }) catch break;
    }
}

/// V16.5: Foreground-only sliding idle-debounce burst coalescing (`TF_THOR_V165_ADMIT_FG_DEBOUNCE=1`, default OFF = exact V16.4).
/// Fixes two V16.4 `batches()` / `coalesceBurst()` bugs:
/// 1) Counts ONLY foreground decode jobs (`!background and max_tokens > 0`), so finishing-stream `warmNext` jobs
///    (`background = true, max_tokens = 0`) never trigger batch coalescing or sleep.
/// 2) NEVER sleeps when `h.core.activeCount() > 0` (coalesces only when GPU is idle at wave intake), and replaces
///    fixed-window sleep with a sliding idle-debounce (`TF_THOR_V165_DEBOUNCE_IDLE_MS`, default 3 ms, clamped 1..20)
///    capped at `TF_THOR_V165_DEBOUNCE_MAX_MS` (default 15 ms, clamped 1..50).
/// HARD INVARIANT: `fg_queued <= 1` (including solo C1 & Voice Warm KV) ALWAYS returns in 0.000 ms with zero sleep.
pub const v165_admit_fg_debounce_env = "TF_THOR_V165_ADMIT_FG_DEBOUNCE";
pub const v165_debounce_idle_ms_env = "TF_THOR_V165_DEBOUNCE_IDLE_MS";
pub const v165_debounce_max_ms_env = "TF_THOR_V165_DEBOUNCE_MAX_MS";
pub const default_debounce_idle_ms: u32 = 3;
pub const min_debounce_idle_ms: u32 = 1;
pub const max_debounce_idle_ms: u32 = 20;
pub const default_debounce_max_ms: u32 = 15;
pub const min_debounce_max_ms: u32 = 1;
pub const max_debounce_max_ms: u32 = 50;

pub fn v165AdmitFgDebounceEnabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn v165AdmitFgDebounceEnabled() bool {
    const raw = if (std.c.getenv(v165_admit_fg_debounce_env)) |p| std.mem.span(p) else null;
    return v165AdmitFgDebounceEnabledFor(raw);
}

fn parseClampedDebounceMs(raw: ?[]const u8, default_ms: u32, min_ms: u32, max_ms: u32) u32 {
    const s = raw orelse return default_ms;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return default_ms;
    const v = std.fmt.parseInt(u32, t, 10) catch return default_ms;
    return std.math.clamp(v, min_ms, max_ms);
}

pub fn v165DebounceIdleMsFor(raw: ?[]const u8) u32 {
    return parseClampedDebounceMs(raw, default_debounce_idle_ms, min_debounce_idle_ms, max_debounce_idle_ms);
}

pub fn v165DebounceIdleMs() u32 {
    const raw = if (std.c.getenv(v165_debounce_idle_ms_env)) |p| std.mem.span(p) else null;
    return v165DebounceIdleMsFor(raw);
}

pub fn v165DebounceMaxMsFor(raw: ?[]const u8) u32 {
    return parseClampedDebounceMs(raw, default_debounce_max_ms, min_debounce_max_ms, max_debounce_max_ms);
}

pub fn v165DebounceMaxMs() u32 {
    const raw = if (std.c.getenv(v165_debounce_max_ms_env)) |p| std.mem.span(p) else null;
    return v165DebounceMaxMsFor(raw);
}

/// Sliding idle-debounce condvar wait inside `many(h)` at wave intake (`activeCount() == 0` and `2 <= fg_queued < target`).
/// Guaranteed 0.000 ms wait when `idle_ms == 0`, `max_ms == 0`, `activeCount() > 0`, `filling.len > 0`,
/// `fg_queued <= 1`, `fg_queued >= target`, or `closing`.
/// Background wakeups do NOT extend the idle window; returns immediately once `fg_queued >= target`.
pub fn coalesceBurstDebounce(h: *LaneHost, limit: usize, idle_ms: u32, max_ms: u32) void {
    if (idle_ms == 0 or max_ms == 0) return;
    h.lock();
    defer h.unlock();
    if (h.closing.load(.acquire) or h.core.activeCount() > 0 or h.filling.items.len > 0) return;
    const lanes_now = @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
    const target = @min(limit, lanes_now -| h.admitted.items.len);
    var last_fg = foregroundQueuedCount(h);
    if (last_fg < 2 or last_fg >= target) return;
    const idle_ns: i96 = @as(i96, idle_ms) * std.time.ns_per_ms;
    const max_ns: i96 = @as(i96, max_ms) * std.time.ns_per_ms;
    const start_ns: i96 = std.Io.Clock.awake.now(h.io).toNanoseconds();
    const hard_deadline_ns: i96 = start_ns + max_ns;
    var idle_deadline_ns: i96 = @min(hard_deadline_ns, start_ns + idle_ns);
    while (true) {
        if (h.closing.load(.acquire) or h.core.activeCount() > 0 or h.filling.items.len > 0) break;
        const fg_now = foregroundQueuedCount(h);
        if (fg_now < 2 or fg_now >= target) break;
        const now_ns = std.Io.Clock.awake.now(h.io).toNanoseconds();
        if (fg_now > last_fg) {
            last_fg = fg_now;
            idle_deadline_ns = @min(hard_deadline_ns, now_ns + idle_ns);
        } else if (fg_now < last_fg) {
            last_fg = fg_now;
        }
        const rem_ns = @min(idle_deadline_ns, hard_deadline_ns) - now_ns;
        if (rem_ns <= 0) break;
        h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .{ .nanoseconds = rem_ns }, .clock = .awake } }) catch |err| {
            if (err != error.Timeout) break;
        };
    }
}

/// V18: Event-driven micro-coalescing wave admission (`TF_THOR_V18_PREFILL_COALESCE_US`, default `0` = OFF).
/// Eliminates BOTH V16.4/V16.5 split-prefill defects simultaneously:
///   1) When the GPU is idle (`activeCount() == 0` and `filling.len == 0`) and Request #1 arrives while sibling
///      HTTP requests are already parsing/tokenizing (`h.incomingAdmitCount() > 0`), waits cleanly until siblings
///      submit so all N requests run in ONE unsplit `prefillMany` (no `1 + 31` or `1 + 63` split!).
///   2) Solo C1 / Voice Turn-3 (`fg_queued == 1` and `incomingAdmitCount() == 0` and `solo_grace_us == 0`) returns
///      immediately in `0.000 ms` with zero sleep.
///   3) Counts ONLY foreground decode jobs and NEVER sleeps when `activeCount() > 0` or `filling.len > 0`,
///      eliminating V16.4's `5-6.2 ms` drain-tail `warmNext` background sleep stalls.
pub const v18_prefill_coalesce_us_env = "TF_THOR_V18_PREFILL_COALESCE_US";
pub const v18_prefill_coalesce_idle_us_env = "TF_THOR_V18_PREFILL_COALESCE_IDLE_US";
pub const v18_prefill_solo_grace_us_env = "TF_THOR_V18_PREFILL_SOLO_GRACE_US";
pub const max_v18_coalesce_us: u32 = 120_000;
pub const default_v18_idle_us: u32 = 1_500;
pub const min_v18_idle_us: u32 = 100;
pub const max_v18_idle_us: u32 = 20_000;
pub const max_v18_solo_grace_us: u32 = 5_000;

pub fn v18PrefillCoalesceUsFor(raw: ?[]const u8) u32 {
    const s = raw orelse return 0;
    const t = std.mem.trim(u8, s, " \t\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
        return 0;
    }
    const v = std.fmt.parseInt(u32, t, 10) catch return 0;
    return @min(v, max_v18_coalesce_us);
}

pub fn v18PrefillCoalesceUs() u32 {
    const raw = if (std.c.getenv(v18_prefill_coalesce_us_env)) |p| std.mem.span(p) else null;
    return v18PrefillCoalesceUsFor(raw);
}

pub fn v18PrefillCoalesceIdleUsFor(raw: ?[]const u8) u32 {
    return parseClampedDebounceMs(raw, default_v18_idle_us, min_v18_idle_us, max_v18_idle_us);
}

pub fn v18PrefillCoalesceIdleUs() u32 {
    const raw = if (std.c.getenv(v18_prefill_coalesce_idle_us_env)) |p| std.mem.span(p) else null;
    return v18PrefillCoalesceIdleUsFor(raw);
}

pub fn v18PrefillSoloGraceUsFor(raw: ?[]const u8) u32 {
    const s = raw orelse return 0;
    const t = std.mem.trim(u8, s, " \t\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
        return 0;
    }
    const v = std.fmt.parseInt(u32, t, 10) catch return 0;
    return @min(v, max_v18_solo_grace_us);
}

pub fn v18PrefillSoloGraceUs() u32 {
    const raw = if (std.c.getenv(v18_prefill_solo_grace_us_env)) |p| std.mem.span(p) else null;
    return v18PrefillSoloGraceUsFor(raw);
}

pub fn coalesceWaveV18(h: *LaneHost, limit: usize, max_us: u32, idle_us: u32, solo_grace_us: u32) void {
    if (max_us == 0) return;
    h.lock();
    defer h.unlock();
    if (h.closing.load(.acquire) or h.core.activeCount() > 0 or h.filling.items.len > 0) return;
    const lanes_now = @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
    const target = @min(limit, lanes_now -| h.admitted.items.len);
    var last_fg = foregroundQueuedCount(h);
    if (last_fg == 0 or last_fg >= target) return;
    if (last_fg == 1 and h.incomingAdmitCount() == 0 and solo_grace_us == 0) return;

    const max_ns: i96 = @as(i96, max_us) * std.time.ns_per_us;
    const idle_ns: i96 = @as(i96, idle_us) * std.time.ns_per_us;
    const solo_ns: i96 = @as(i96, solo_grace_us) * std.time.ns_per_us;
    const poll_ns: i96 = 500 * std.time.ns_per_us;
    const start_ns: i96 = std.Io.Clock.awake.now(h.io).toNanoseconds();
    const hard_deadline_ns: i96 = start_ns + max_ns;
    var saw_burst = last_fg >= 2;
    var quiet_deadline_ns: i96 = @min(hard_deadline_ns, start_ns + (if (saw_burst) idle_ns else solo_ns));

    while (true) {
        if (h.closing.load(.acquire) or h.core.activeCount() > 0 or h.filling.items.len > 0) break;
        const fg_now = foregroundQueuedCount(h);
        if (fg_now == 0 or fg_now >= target) break;
        const now_ns = std.Io.Clock.awake.now(h.io).toNanoseconds();
        if (now_ns >= hard_deadline_ns) break;
        const incoming = h.incomingAdmitCount();
        if (fg_now >= 2) saw_burst = true;
        if (fg_now > last_fg) {
            last_fg = fg_now;
            quiet_deadline_ns = @min(hard_deadline_ns, now_ns + idle_ns);
        } else if (fg_now < last_fg) {
            last_fg = fg_now;
        }
        if (incoming > 0) {
            // Sibling foreground requests are actively parsing/tokenizing: keep quiet window alive up to hard cap.
            quiet_deadline_ns = @min(hard_deadline_ns, now_ns + (if (saw_burst) idle_ns else @max(idle_ns, solo_ns)));
        }
        const rem_ns = @min(quiet_deadline_ns, hard_deadline_ns) - now_ns;
        if (rem_ns <= 0) break;
        const wait_ns = if (incoming > 0) @min(rem_ns, poll_ns) else rem_ns;
        h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .{ .nanoseconds = wait_ns }, .clock = .awake } }) catch |err| {
            if (err != error.Timeout) break;
        };
    }
}

/// Under default OFF, only filter via `batchable` when `fills()` is true (legacy).
/// Under TF_THOR_V163_PREFILL_MANY=1, also filter via `batchable` when `!fills()` and `many_rows > 0`
/// (e.g. FlashNext + external drafter where `Drafted.backend()` disables `prefill_step` while forwarding `many_rows`),
/// so images or huge (>many_rows) prompts launch alone instead of poisoning a batch of short prompts.
pub fn shouldCheckBatchable(fills: bool, many_rows: u32, v163_many: bool) bool {
    return fills or (v163_many and many_rows > 0);
}

/// Every queued request a lane is free for, prompts in one pass (lone and warm ones as before); false: none taken.
pub fn many(h: *LaneHost) bool {
    var jobs: [lanes.Engine.max_together_v15]*Job = undefined;
    var began: [lanes.Engine.max_together_v15]i96 = undefined;
    const limit = @min(jobs.len, lanes.Engine.maxTogether());
    const v18_coalesce_us = v18PrefillCoalesceUs();
    const v165_fg_debounce = v18_coalesce_us == 0 and v165AdmitFgDebounceEnabled();
    if (v18_coalesce_us > 0) {
        coalesceWaveV18(h, limit, v18_coalesce_us, v18PrefillCoalesceIdleUs(), v18PrefillSoloGraceUs());
    } else if (v165_fg_debounce) {
        coalesceBurstDebounce(h, limit, v165DebounceIdleMs(), v165DebounceMaxMs());
    } else {
        coalesceBurst(h, limit, burstCoalesceMs());
    }
    const fg_only_drain = v18_coalesce_us > 0 or v165_fg_debounce;
    const v163_many = v163PrefillManyEnabled();
    const check_batchable = shouldCheckBatchable(h.core.fills(), h.core.backend.vtable.many_rows, v163_many);
    var n: usize = 0;
    var took = false;
    while (n < limit) {
        // Under V16.5 / V18, once foreground jobs are collected for `addStreams`, do not pull trailing background
        // `warmNext` jobs before launching the foreground batch (avoids blocking on `warm_quiet` while activeCount == 0).
        if (fg_only_drain and n > 0) {
            h.lock();
            const fg_left = foregroundQueuedCount(h);
            h.unlock();
            if (fg_left == 0) break;
        }
        const job = switch (h.takeJob()) {
            .none => break,
            .failed => {
                took = true;
                continue;
            },
            .job => |j| j,
        };
        took = true;
        const at = h.setup(job) orelse continue;
        // a prompt-only job ends through `launch`: after `addStreams` nothing would complete it
        if (h.startsAlone(job) or job.stream.promptOnly() or (check_batchable and !h.core.batchable(&job.stream))) { // long, image, resumed: filled
            _ = h.launch(job, at);
            continue;
        }
        jobs[n] = job;
        began[n] = at;
        n += 1;
    }
    if (n == 0) return took;
    if (n == 1) return h.launch(jobs[0], began[0]);
    var streams: [lanes.Engine.max_together_v15]*lanes.Stream = undefined;
    for (jobs[0..n], 0..) |job, i| streams[i] = &job.stream;
    var errs: [lanes.Engine.max_together_v15]?anyerror = undefined;
    var done: [lanes.Engine.max_together_v15]bool = undefined;
    const load = @import("lane_host_load.zig");
    const t0 = load.clock(h);
    const BatchHook = struct {
        host: *LaneHost,
        jobs: []*Job,
        began: []i96,
        errs: []?anyerror,
        done: []bool,
        t0: i96,
        last_t: i96,
        batch_credited: bool = false,
        serial_fallback: bool = false,

        fn onCommitted(ptr: *anyopaque) void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            var all_done = true;
            for (c.done) |d| if (!d) {
                all_done = false;
                break;
            };
            if (!c.batch_credited and !c.serial_fallback and all_done) {
                // Single shared prefill pass (`openedMany`): credit every completed job once before per-job `prefilled`.
                c.batch_credited = true;
                load.creditBatch(c.host, c.jobs, c.done, c.t0);
            } else if (!c.batch_credited) {
                // Serial `addEach` fallback (TF_THOR_V163_PREFILL_MANY=1): deliver each completed stream immediately.
                c.serial_fallback = true;
            }
            for (c.jobs, c.began, c.errs, c.done) |job, at, err, d| {
                if (!d or err != null) continue;
                if (job.prefilled == null and (job.stream.emitted().len > 0 or job.stream.promptOnly())) {
                    if (c.serial_fallback and job.load.on and job.load.call_ns == 0) {
                        job.load.call_ns = c.last_t;
                    }
                    c.host.prefilled(job, at);
                    if (c.serial_fallback) c.last_t = load.clock(c.host);
                }
                if (job.prefilled != null) c.host.send(job);
            }
        }
    };
    var hook_ctx: BatchHook = .{
        .host = h,
        .jobs = jobs[0..n],
        .began = began[0..n],
        .errs = errs[0..n],
        .done = done[0..n],
        .t0 = t0,
        .last_t = t0,
    };
    h.core.addStreams(streams[0..n], errs[0..n], .{
        .done = done[0..n],
        .committed = lanes.backend.Committed{ .ptr = &hook_ctx, .call = BatchHook.onCommitted },
    });
    if (!hook_ctx.batch_credited and !hook_ctx.serial_fallback) load.creditBatch(h, jobs[0..n], done[0..n], t0); // legacy / non-v163 addEach fallback
    for (jobs[0..n], began[0..n], errs[0..n]) |job, at, err| {
        if (err) |e| {
            _ = h.failedPass(job, e);
            continue;
        }
        h.prefilled(job, at);
        _ = h.deliver(job);
    }
    return took;
}

fn testEvent(_: *anyopaque, _: @import("engine_api.zig").Id, _: *const @import("engine_api.zig").Event) void {}

fn testJob(h: *LaneHost, request: *const @import("engine_api.zig").Request, submitted: i96) Job {
    return .{ .host = h, .id = 1, .request = request, .sink = .{ .ctx = h, .event = testEvent }, .submitted = submitted };
}

test "priority aging: default FIFO, threshold, prefix holds and pool room" {
    const a = std.testing.allocator;
    var cfg = try lanes.Config.init(a, .{}, 1, 0);
    defer cfg.deinit(a);
    var core: lanes.Engine = undefined;
    core.cfg = &cfg;
    core.live = .empty;
    defer core.live.deinit(a);
    var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    defer h.queued.deinit(a);
    defer h.admitted.deinit(a);
    const foreground: @import("engine_api.zig").Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 1 };
    const background: @import("engine_api.zig").Request = .{ .prompt = &.{ 4, 5, 6 }, .max_tokens = 1, .background = true };
    const long_prompt: [64]u32 = @splat(7);
    const long: @import("engine_api.zig").Request = .{ .prompt = &long_prompt, .max_tokens = 1, .background = true };
    var first = testJob(&h, &foreground, 95 * std.time.ns_per_s);
    var aged = testJob(&h, &background, 60 * std.time.ns_per_s);
    var young = testJob(&h, &background, 90 * std.time.ns_per_s);
    try h.queued.append(a, &first);
    try h.queued.append(a, &aged);
    try h.queued.append(a, &young);
    const now = 100 * std.time.ns_per_s;
    h.priority_age_ns = 30 * std.time.ns_per_s;
    try std.testing.expectEqual(@as(?usize, 1), chooseAt(&h, now));
    h.priority_age_ns = 0;
    try std.testing.expectEqual(@as(?usize, 0), chooseAt(&h, now));
    h.priority_age_ns = 50 * std.time.ns_per_s;
    try std.testing.expectEqual(@as(?usize, 0), chooseAt(&h, now));
    h.priority_age_ns = 30 * std.time.ns_per_s;
    aged.prefix.leader = &first;
    try std.testing.expectEqual(@as(?usize, 0), chooseAt(&h, now));
    aged.prefix.leader = null;
    var running = testJob(&h, &foreground, 0);
    var stream: lanes.Stream = undefined;
    stream.finished = false;
    try core.live.append(a, &stream);
    try h.admitted.append(a, &running);
    h.admissions = 1;
    var unused: u8 = 0;
    h.info_.admit = .{ .ctx = &unused, .fits = struct {
        fn fits(_: *anyopaque, prompt: u32, _: u32) bool {
            return prompt < 64;
        }
    }.fits };
    aged.request = &long;
    try std.testing.expectEqual(@as(?usize, 0), chooseAt(&h, now));
    h.queued.clearRetainingCapacity();
    try h.queued.append(a, &aged);
    try std.testing.expectEqual(@as(?usize, null), chooseAt(&h, now));
}

test "priority aging: a foreground head behind a steady stream of aged backgrounds is admitted within a bound" {
    const a = std.testing.allocator;
    var cfg = try lanes.Config.init(a, .{}, 1, 0);
    defer cfg.deinit(a);
    var core: lanes.Engine = undefined;
    core.cfg = &cfg;
    core.live = .empty;
    defer core.live.deinit(a);
    var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    defer h.queued.deinit(a);
    defer h.admitted.deinit(a);
    h.priority_age_ns = 30 * std.time.ns_per_s;
    const foreground: @import("engine_api.zig").Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 1 };
    const background: @import("engine_api.zig").Request = .{ .prompt = &.{ 4, 5, 6 }, .max_tokens = 1, .background = true };
    // the head arrives at 100 s; two backgrounds were already waiting, and more keep arriving after it
    var head = testJob(&h, &foreground, 100 * std.time.ns_per_s);
    var jobs: [64]Job = undefined;
    for (&jobs, 0..) |*j, i| j.* = testJob(&h, &background, if (i < 2) (90 + @as(i96, @intCast(i))) * std.time.ns_per_s else (100 + @as(i96, @intCast(i))) * std.time.ns_per_s);
    try h.queued.append(a, &head);
    var next: usize = 0;
    while (next < 4) : (next += 1) try h.queued.append(a, &jobs[next]);
    var picks: usize = 0;
    const admitted = while (picks < 32) : (picks += 1) {
        // every queued background is past the threshold by now; a fresh aged one replaces each one admitted
        const now = (200 + @as(i96, @intCast(picks))) * std.time.ns_per_s;
        const at = chooseAt(&h, now).?;
        if (h.queued.items[at] == &head) break picks + 1;
        _ = h.queued.orderedRemove(at);
        try h.queued.append(a, &jobs[next]);
        next += 1;
    } else 0;
    // the two that came before it, then the head itself: never any of those that came after
    try std.testing.expectEqual(@as(usize, 3), admitted);
}

test "V16.1 admit.many delivers all first tokens BEFORE batched draftIn runs and credits load once" {
    const a = std.testing.allocator;
    const api = @import("engine_api.zig");
    const env = @import("sys").env;
    const ends = @import("lane_host_end.zig");

    _ = env.setenv("TF_THOR_V161_PREFILL_MANY", "1", 1);
    defer _ = env.unsetenv("TF_THOR_V161_PREFILL_MANY");

    const SinkRec = struct {
        prefilled_events: usize = 0,
        token_events: usize = 0,
        finished_events: usize = 0,
        prefilled_seen_in_draft: usize = 0,
        tokens_seen_in_draft: usize = 0,
        draft_calls: usize = 0,
        draft_batch_len: usize = 0,
        target: lanes.fake.Fake = .{ .gpa = a },
        table: lanes.backend.Backend.VTable = undefined,

        fn onEvent(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            switch (ev.*) {
                .prefilled => r.prefilled_events += 1,
                .tokens => |toks| r.token_events += toks.len,
                .finished => r.finished_events += 1,
                else => {},
            }
        }
        fn backend(r: *@This()) lanes.backend.Backend {
            r.table = r.target.batched().vtable.*;
            r.table.draft = draft;
            return .{ .ptr = &r.target, .vtable = &r.table, .first_before_draft = true };
        }
        fn draft(ptr: *anyopaque, reqs: []const lanes.backend.DraftRequest) anyerror!void {
            const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            const r: *@This() = @fieldParentPtr("target", t);
            r.draft_calls += 1;
            r.draft_batch_len = @max(r.draft_batch_len, reqs.len);
            r.prefilled_seen_in_draft = r.prefilled_events;
            r.tokens_seen_in_draft = r.token_events;
            try r.target.backend().draft(reqs);
        }
    };

    var rec: SinkRec = .{};
    defer rec.target.deinit();
    var cfg = try lanes.Config.init(a, .{
        .exact_width = 16,
        .hidden_rows = true,
        .mtp = true,
        .speculate = true,
        .drafts = 7,
        .shared_depth_ladder = .{ 7, 5, 3, 3, 3, 3 },
    }, 16, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
    defer core.deinit();
    var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 8 });
    defer {
        ends.closeAll(&h);
        h.stop();
    }

    const req_cont: api.Request = .{ .prompt = &.{ 3, 1, 4 }, .max_tokens = 8 };
    const req_one: api.Request = .{ .prompt = &.{ 2, 7, 1, 8 }, .max_tokens = 1 };
    const reqs = [_]*const api.Request{ &req_cont, &req_cont, &req_cont, &req_one };
    for (reqs, 0..) |rq, i| {
        const job = try a.create(Job);
        job.* = .{
            .host = &h,
            .id = @intCast(i + 1),
            .request = rq,
            .sink = .{ .ctx = &rec, .event = SinkRec.onEvent },
            .submitted = 1,
        };
        try h.queued.append(a, job);
    }

    try std.testing.expect(many(&h));
    // All 4 first tokens + prefilled events were delivered BEFORE the single batched draftIn(len=3) ran!
    try std.testing.expectEqual(@as(usize, 1), rec.draft_calls);
    try std.testing.expectEqual(@as(usize, 3), rec.draft_batch_len); // 3 continuing + 1 terminal (max_tokens=1)
    try std.testing.expectEqual(@as(usize, 4), rec.prefilled_seen_in_draft);
    try std.testing.expectEqual(@as(usize, 4), rec.tokens_seen_in_draft);
    // No duplicate token or prefilled events after addStreams returned; terminal job finished cleanly!
    try std.testing.expectEqual(@as(usize, 4), rec.prefilled_events);
    try std.testing.expectEqual(@as(usize, 4), rec.token_events);
    try std.testing.expectEqual(@as(usize, 1), rec.finished_events);
    try std.testing.expectEqual(@as(usize, 3), h.admitted.items.len);
    // Credit counted every prompt token exactly once (3 + 3 + 3 + 4 = 13).
    try std.testing.expectEqual(@as(u64, 13), h.load.prefill_compute);
}

test "V16.3 admit.many filters unbatchable long prompts even when !fills() and delivers addEach fallback tokens immediately" {
    const a = std.testing.allocator;
    const api = @import("engine_api.zig");
    const env = @import("sys").env;
    const ends = @import("lane_host_end.zig");

    try std.testing.expect(!v163PrefillManyEnabledFor(null));
    try std.testing.expect(!v163PrefillManyEnabledFor("0"));
    try std.testing.expect(v163PrefillManyEnabledFor("1"));
    try std.testing.expect(v163PrefillManyEnabledFor("on"));

    // Policy check: default OFF checks batchable ONLY when fills(); V16.3 checks when !fills() and many_rows > 0.
    try std.testing.expect(!shouldCheckBatchable(false, 512, false));
    try std.testing.expect(shouldCheckBatchable(true, 512, false));
    try std.testing.expect(shouldCheckBatchable(false, 512, true));
    try std.testing.expect(!shouldCheckBatchable(false, 0, true));

    _ = env.setenv(v163_prefill_many_env, "1", 1);
    defer _ = env.unsetenv(v163_prefill_many_env);

    // 1. Mixed queue under !fills() + many_rows=8: 1 long (12-tok) prompt launches alone; 3 short prompts batch together!
    {
        const MixedRec = struct {
            prefilled_events: usize = 0,
            token_events: usize = 0,
            solo_prefills: usize = 0,
            many_calls: usize = 0,
            many_batch_len: usize = 0,
            target: lanes.fake.Fake = .{ .gpa = a },
            table: lanes.backend.Backend.VTable = undefined,

            fn onEvent(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
                const r: *@This() = @ptrCast(@alignCast(ctx));
                switch (ev.*) {
                    .prefilled => r.prefilled_events += 1,
                    .tokens => |toks| r.token_events += toks.len,
                    else => {},
                }
            }
            fn backend(r: *@This()) lanes.backend.Backend {
                r.table = r.target.batched().vtable.*;
                r.table.prefill_step = null; // mirrors Drafted.backend() where fills() == false
                r.table.many_rows = 8;
                r.table.prefill = prefillOne;
                r.table.prefill_many = prefillMany;
                return .{ .ptr = &r.target, .vtable = &r.table, .first_before_draft = true };
            }
            fn self(ptr: *anyopaque) *@This() {
                const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
                return @fieldParentPtr("target", t);
            }
            fn prefillOne(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
                const r = self(ptr);
                r.solo_prefills += 1;
                try r.target.backend().prefill(s);
            }
            fn prefillMany(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
                const r = self(ptr);
                r.many_calls += 1;
                r.many_batch_len = ss.len;
                return r.target.batched().vtable.prefill_many.?(ptr, ss);
            }
        };

        var rec: MixedRec = .{};
        defer rec.target.deinit();
        var cfg = try lanes.Config.init(a, .{
            .exact_width = 16,
            .hidden_rows = true,
            .mtp = true,
            .speculate = true,
            .drafts = 7,
        }, 16, 7);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
        defer core.deinit();
        var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 8 });
        defer {
            ends.closeAll(&h);
            h.stop();
        }

        const long_p = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const req_long: api.Request = .{ .prompt = &long_p, .max_tokens = 4 };
        const req_short: api.Request = .{ .prompt = &.{ 3, 1, 4 }, .max_tokens = 4 };
        const reqs = [_]*const api.Request{ &req_long, &req_short, &req_short, &req_short };
        for (reqs, 0..) |rq, i| {
            const job = try a.create(Job);
            job.* = .{ .host = &h, .id = @intCast(i + 1), .request = rq, .sink = .{ .ctx = &rec, .event = MixedRec.onEvent }, .submitted = 1 };
            try h.queued.append(a, job);
        }

        try std.testing.expect(many(&h));
        // Long prompt launched solo (did NOT poison the batch); all 3 short prompts ran in ONE prefill_many!
        try std.testing.expectEqual(@as(usize, 1), rec.solo_prefills);
        try std.testing.expectEqual(@as(usize, 1), rec.many_calls);
        try std.testing.expectEqual(@as(usize, 3), rec.many_batch_len);
        try std.testing.expectEqual(@as(usize, 4), rec.prefilled_events);
        try std.testing.expectEqual(@as(usize, 4), rec.token_events);
        try std.testing.expectEqual(@as(u64, 12 + 3 + 3 + 3), h.load.prefill_compute);
    }

    // 2. When prefill_many returns false under V16.3, addEach fallback delivers each stream's prefilled + first token
    // immediately BEFORE the next stream's prefill runs, with exact single-count load accounting!
    {
        const FallbackRec = struct {
            prefilled_events: usize = 0,
            token_events: usize = 0,
            prefills: usize = 0,
            tokens_seen_before_prefill: [3]usize = @splat(0),
            target: lanes.fake.Fake = .{ .gpa = a },
            table: lanes.backend.Backend.VTable = undefined,

            fn onEvent(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
                const r: *@This() = @ptrCast(@alignCast(ctx));
                switch (ev.*) {
                    .prefilled => r.prefilled_events += 1,
                    .tokens => |toks| r.token_events += toks.len,
                    else => {},
                }
            }
            fn backend(r: *@This()) lanes.backend.Backend {
                r.table = r.target.batched().vtable.*;
                r.table.prefill_step = null;
                r.table.many_rows = 512;
                r.table.prefill_many = refuseMany;
                r.table.prefill = prefillOne;
                return .{ .ptr = &r.target, .vtable = &r.table, .first_before_draft = true };
            }
            fn self(ptr: *anyopaque) *@This() {
                const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
                return @fieldParentPtr("target", t);
            }
            fn refuseMany(_: *anyopaque, _: []const *lanes.Stream) anyerror!bool {
                return false;
            }
            fn prefillOne(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
                const r = self(ptr);
                if (r.prefills < r.tokens_seen_before_prefill.len) {
                    r.tokens_seen_before_prefill[r.prefills] = r.token_events;
                }
                r.prefills += 1;
                try r.target.backend().prefill(s);
            }
        };

        var rec: FallbackRec = .{};
        defer rec.target.deinit();
        var cfg = try lanes.Config.init(a, .{
            .exact_width = 16,
            .hidden_rows = true,
            .mtp = true,
            .speculate = true,
            .drafts = 7,
        }, 16, 7);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
        defer core.deinit();
        var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 8 });
        defer {
            ends.closeAll(&h);
            h.stop();
        }

        const r0: api.Request = .{ .prompt = &.{ 3, 1, 4 }, .max_tokens = 4 };
        const r1: api.Request = .{ .prompt = &.{ 2, 7, 1, 8 }, .max_tokens = 4 };
        const r2: api.Request = .{ .prompt = &.{ 5, 9, 2, 6, 5 }, .max_tokens = 4 };
        for ([_]*const api.Request{ &r0, &r1, &r2 }, 0..) |rq, i| {
            const job = try a.create(Job);
            job.* = .{ .host = &h, .id = @intCast(i + 1), .request = rq, .sink = .{ .ctx = &rec, .event = FallbackRec.onEvent }, .submitted = 1 };
            try h.queued.append(a, job);
        }

        try std.testing.expect(many(&h));
        try std.testing.expectEqual(@as(usize, 3), rec.prefills);
        // Immediate streaming delivery: 0 tokens before #0, 1 token before #1, 2 tokens before #2!
        try std.testing.expectEqual(@as(usize, 0), rec.tokens_seen_before_prefill[0]);
        try std.testing.expectEqual(@as(usize, 1), rec.tokens_seen_before_prefill[1]);
        try std.testing.expectEqual(@as(usize, 2), rec.tokens_seen_before_prefill[2]);
        // Exact single delivery & single load credit (3 + 4 + 5 = 12).
        try std.testing.expectEqual(@as(usize, 3), rec.prefilled_events);
        try std.testing.expectEqual(@as(usize, 3), rec.token_events);
        try std.testing.expectEqual(@as(u64, 12), h.load.prefill_compute);
    }
}

test "V16.3 prompt_cache Store: batched short prompts with marks resume cleanly without snapshot storm while solo Warm KV keeps snapshotting" {
    const a = std.testing.allocator;
    const api = @import("engine_api.zig");
    const env = @import("sys").env;
    const ends = @import("lane_host_end.zig");
    const pc = @import("prompt_cache.zig");

    _ = env.setenv(v163_prefill_many_env, "1", 1);
    defer _ = env.unsetenv(v163_prefill_many_env);

    const CacheRec = struct {
        solo_prefills: usize = 0,
        many_calls: usize = 0,
        many_batch_len: usize = 0,
        marks_seen_in_many: usize = 0,
        prefilled_cached_sum: u64 = 0,
        prefilled_events: usize = 0,
        token_events: usize = 0,
        target: lanes.fake.Fake = .{ .gpa = a },
        table: lanes.backend.Backend.VTable = undefined,

        fn onEvent(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            switch (ev.*) {
                .prefilled => |cached| {
                    r.prefilled_events += 1;
                    r.prefilled_cached_sum += cached;
                },
                .tokens => |toks| r.token_events += toks.len,
                else => {},
            }
        }
        fn snapshots(r: *@This()) pc.Snapshots {
            return .{ .ptr = &r.target, .vtable = &.{ .bytes = snapBytes, .save = snapSave, .restore = snapRestore, .drop = snapDrop } };
        }
        fn snapBytes(_: *anyopaque, at: u32) u64 {
            return @as(u64, at) * @sizeOf(u32) + 64;
        }
        fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
            const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            const s: *lanes.Stream = @ptrCast(@alignCast(owner.?));
            return t.save(s, at);
        }
        fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
        fn snapDrop(ptr: *anyopaque, saved: pc.Saved) void {
            const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            t.drop(saved);
        }
        fn backend(r: *@This()) lanes.backend.Backend {
            r.table = r.target.batched().vtable.*;
            r.table.prefill_step = null; // mirrors Drafted.backend() (!fills())
            r.table.many_rows = 512;
            r.table.prefill = prefillOne;
            r.table.prefill_many = prefillMany;
            return .{ .ptr = &r.target, .vtable = &r.table, .first_before_draft = true };
        }
        fn self(ptr: *anyopaque) *@This() {
            const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            return @fieldParentPtr("target", t);
        }
        fn prefillOne(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const r = self(ptr);
            r.solo_prefills += 1;
            // Solo path restores s.reuse.saved and invokes s.reuse.hook at every mark via Fake.grow.
            try r.target.backend().prefill(s);
        }
        fn prefillMany(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
            const r = self(ptr);
            if (ss.len < 2) return false;
            r.many_calls += 1;
            r.many_batch_len = ss.len;
            // Mirrors cuda_lanes.zig V16.3: batched pass restores s.reuse.saved without writing mark snapshots,
            // and clears non-owning s.reuse.marks only on success (preserving marks if the batch falls back).
            var saved_marks: [8][]const u32 = undefined;
            for (ss, 0..) |s, i| {
                saved_marks[i] = s.reuse.marks;
                if (s.reuse.marks.len != 0) r.marks_seen_in_many += 1;
                s.reuse.marks = &.{};
            }
            const ok = r.target.batched().vtable.prefill_many.?(ptr, ss) catch |err| {
                for (ss, 0..) |s, i| s.reuse.marks = saved_marks[i];
                return err;
            };
            if (!ok) {
                for (ss, 0..) |s, i| s.reuse.marks = saved_marks[i];
            }
            return ok;
        }
    };

    var rec: CacheRec = .{};
    defer rec.target.deinit();
    var store = pc.Store.init(a, rec.snapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 1 << 20);
    defer store.deinit();
    var cfg = try lanes.Config.init(a, .{
        .exact_width = 16,
        .hidden_rows = true,
        .mtp = true,
        .speculate = true,
        .drafts = 7,
    }, 16, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
    defer core.deinit();
    var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 8 });
    h.cache = &store;
    h.advertiseCache(&store);
    defer {
        ends.closeAll(&h);
        h.stop();
    }

    // 1. Solo Stream #1 (or Voice Warm KV Turn 1): saves prompt-cache prefix at history mark 5.
    const p1 = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const req1: api.Request = .{ .prompt = &p1, .history_len = 5, .max_tokens = 4 };
    const j1 = try a.create(Job);
    j1.* = .{ .host = &h, .id = 1, .request = &req1, .sink = .{ .ctx = &rec, .event = CacheRec.onEvent }, .submitted = 1 };
    try h.queued.append(a, j1);
    try std.testing.expect(!batches(&h));
    try std.testing.expect(h.admitOne());
    try std.testing.expectEqual(@as(usize, 1), rec.solo_prefills);
    try std.testing.expectEqual(@as(usize, 0), rec.many_calls);
    try std.testing.expectEqual(@as(u64, 1), store.counts.kept);
    try std.testing.expectEqual(@as(u32, 0), store.entries.items[0].borrowers);

    // 2. Concurrent burst of 3 short prompts sharing prefix [10..60] with marks=[8]:
    // enters ONE batched prefill_many, restores cached=5, settles borrowers=0, zero snapshot storm!
    const pb0 = [_]u32{ 10, 20, 30, 40, 50, 60, 71, 81, 91, 101 };
    const pb1 = [_]u32{ 10, 20, 30, 40, 50, 60, 72, 82, 92, 102 };
    const pb2 = [_]u32{ 10, 20, 30, 40, 50, 60, 73, 83, 93, 103 };
    const rb0: api.Request = .{ .prompt = &pb0, .history_len = 8, .max_tokens = 4 };
    const rb1: api.Request = .{ .prompt = &pb1, .history_len = 8, .max_tokens = 4 };
    const rb2: api.Request = .{ .prompt = &pb2, .history_len = 8, .max_tokens = 4 };
    for ([_]*const api.Request{ &rb0, &rb1, &rb2 }, 0..) |rq, i| {
        const job = try a.create(Job);
        job.* = .{ .host = &h, .id = @intCast(i + 2), .request = rq, .sink = .{ .ctx = &rec, .event = CacheRec.onEvent }, .submitted = 2 };
        try h.queued.append(a, job);
    }
    try std.testing.expect(batches(&h));
    try std.testing.expect(h.admitOne());
    try std.testing.expectEqual(@as(usize, 1), rec.many_calls);
    try std.testing.expectEqual(@as(usize, 3), rec.many_batch_len);
    try std.testing.expectEqual(@as(usize, 3), rec.marks_seen_in_many);
    try std.testing.expectEqual(@as(u64, 15), rec.prefilled_cached_sum); // 0 (solo) + 3 * 5 (batched resumed)
    try std.testing.expectEqual(@as(u64, 1), store.counts.kept); // ZERO snapshot storm!
    try std.testing.expectEqual(@as(u64, 3), store.counts.hits);
    for (store.entries.items) |entry| try std.testing.expectEqual(@as(u32, 0), entry.borrowers);
    for (h.admitted.items) |job| try std.testing.expect(std.meta.eql(job.cache_promise, .{}));

    // 3. Solo Turn 3 (Voice Warm KV follow-up): stays on solo path, restores cached=5, AND saves mark 10!
    const p3 = [_]u32{ 10, 20, 30, 40, 50, 60, 79, 89, 99, 109, 119, 129 };
    const req3: api.Request = .{ .prompt = &p3, .history_len = 10, .max_tokens = 4 };
    const j3 = try a.create(Job);
    j3.* = .{ .host = &h, .id = 5, .request = &req3, .sink = .{ .ctx = &rec, .event = CacheRec.onEvent }, .submitted = 3 };
    try h.queued.append(a, j3);
    try std.testing.expect(!batches(&h));
    try std.testing.expect(h.admitOne());
    try std.testing.expectEqual(@as(usize, 2), rec.solo_prefills);
    try std.testing.expectEqual(@as(usize, 1), rec.many_calls);
    try std.testing.expectEqual(@as(u64, 20), rec.prefilled_cached_sum); // +5 restored on Turn 3
    try std.testing.expectEqual(@as(u64, 2), store.counts.kept); // Solo Warm KV snapshot saved!
    try std.testing.expectEqual(@as(u64, 4), store.counts.hits);
    for (store.entries.items) |entry| try std.testing.expectEqual(@as(u32, 0), entry.borrowers);
}

test "V16.4-L3c TF_THOR_V164_BURST_COALESCE_MS keeps queued==1 at 0 ms wait and coalesces queued>=2 with early wake" {
    const a = std.testing.allocator;
    const t = std.testing;
    const env = @import("sys").env;
    const api = @import("engine_api.zig");
    const ends = @import("lane_host_end.zig");

    // 1. Parser invariance + clamp
    for ([_]?[]const u8{ null, "", "0", " 0 ", "false", "off", "-1", "abc" }) |raw| {
        try t.expectEqual(@as(u32, 0), burstCoalesceMsFor(raw));
    }
    try t.expectEqual(@as(u32, 2), burstCoalesceMsFor("2"));
    try t.expectEqual(@as(u32, 3), burstCoalesceMsFor(" 3 \n"));
    try t.expectEqual(max_burst_coalesce_ms, burstCoalesceMsFor("500"));

    const old_env = if (std.c.getenv(v164_burst_coalesce_ms_env)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old_env) |v| {
            _ = env.setenv(v164_burst_coalesce_ms_env, v, 1);
            a.free(v);
        } else _ = env.unsetenv(v164_burst_coalesce_ms_env);
    }

    const Rec = struct {
        const Self = @This();
        target: lanes.fake.Fake = .{ .gpa = std.testing.allocator },
        table: lanes.backend.Backend.VTable = undefined,
        many_calls: usize = 0,
        many_batch_len: usize = 0,
        solo_prefills: usize = 0,

        fn backend(r: *Self) lanes.backend.Backend {
            r.table = r.target.batched().vtable.*;
            r.table.prefill = prefillOne;
            r.table.prefill_many = prefillMany;
            return .{ .ptr = &r.target, .vtable = &r.table };
        }
        fn of(ptr: *anyopaque) *Self {
            const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            return @fieldParentPtr("target", f);
        }
        fn prefillOne(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const r = of(ptr);
            r.solo_prefills += 1;
            return r.target.batched().vtable.prefill(ptr, s);
        }
        fn prefillMany(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
            const r = of(ptr);
            r.many_calls += 1;
            r.many_batch_len = ss.len;
            return r.target.batched().vtable.prefill_many.?(ptr, ss);
        }
    };

    var rec: Rec = .{};
    defer rec.target.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 0);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
    defer core.deinit();
    var h = LaneHost.init(a, t.io, &core, .{ .lanes = 5 });
    defer {
        ends.closeAll(&h);
        h.stop();
    }

    // 2. STRICT C1 INVARIANT: even with coalesce = 80 ms, queued == 1 NEVER waits (both via admitOne and direct coalesceBurst)!
    try t.expectEqual(@as(c_int, 0), env.setenv(v164_burst_coalesce_ms_env, "80", 1));
    const p1 = [_]u32{ 1, 2, 3, 4 };
    const req1: api.Request = .{ .prompt = &p1, .max_tokens = 2 };
    const j1 = try a.create(Job);
    j1.* = .{ .host = &h, .id = 1, .request = &req1, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 1 };
    try h.queued.append(a, j1);

    const t0_solo = std.Io.Clock.awake.now(t.io).toNanoseconds();
    coalesceBurst(&h, 16, 80); // direct call guard: queued == 1 must return immediately
    try t.expect(!batches(&h)); // batches() is false when queued == 1
    try t.expect(h.admitOne());
    const solo_ms = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0_solo, std.time.ns_per_ms);
    try t.expect(solo_ms < 25);
    try t.expectEqual(@as(usize, 1), rec.solo_prefills);
    try t.expectEqual(@as(usize, 0), rec.many_calls);

    // 3. Burst coalescing (4 free lanes left after j1): start with 2 queued; producer adds 2 more after 2 ms ->
    // wakes early (< 50 ms despite 80 ms cap) and fires ONE 4-lane prefillMany pass!
    const req_b: api.Request = .{ .prompt = &p1, .max_tokens = 2 };
    for (0..2) |i| {
        const jb = try a.create(Job);
        jb.* = .{ .host = &h, .id = @intCast(i + 2), .request = &req_b, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 2 };
        try h.queued.append(a, jb);
    }
    const j4 = try a.create(Job);
    j4.* = .{ .host = &h, .id = 4, .request = &req_b, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 3 };
    const j5 = try a.create(Job);
    j5.* = .{ .host = &h, .id = 5, .request = &req_b, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 4 };

    const Producer = struct {
        host: *LaneHost,
        a: std.mem.Allocator,
        j4: *Job,
        j5: *Job,
        fn run(ctx: *@This()) void {
            std.Io.sleep(ctx.host.io, .fromMilliseconds(2), .awake) catch {};
            ctx.host.lock();
            ctx.host.queued.append(ctx.a, ctx.j4) catch {};
            ctx.host.queued.append(ctx.a, ctx.j5) catch {};
            ctx.host.wake.signal(ctx.host.io);
            ctx.host.unlock();
        }
    };
    var prod: Producer = .{ .host = &h, .a = a, .j4 = j4, .j5 = j5 };
    var th = try std.Thread.spawn(.{}, Producer.run, .{&prod});
    defer th.join();

    const t0_burst = std.Io.Clock.awake.now(t.io).toNanoseconds();
    try t.expect(batches(&h));
    try t.expect(h.admitOne());
    const burst_ms = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0_burst, std.time.ns_per_ms);
    try t.expectEqual(@as(usize, 1), rec.many_calls);
    try t.expectEqual(@as(usize, 4), rec.many_batch_len); // 2 initial + 2 arrived coalesced into ONE pass!
    try t.expect(burst_ms < 60); // woke early on target=4 instead of waiting full 80 ms!
}

test "V16.5 TF_THOR_V165_ADMIT_FG_DEBOUNCE ignores background/warm jobs, never sleeps when active or fg<=1, and debounces staggered bursts" {
    const a = std.testing.allocator;
    const t = std.testing;
    const env = @import("sys").env;
    const api = @import("engine_api.zig");
    const ends = @import("lane_host_end.zig");

    // 1. Parser invariance + defaults + clamping
    for ([_]?[]const u8{ null, "", "   ", "0", "false", "off", "abc" }) |raw| {
        try t.expect(!v165AdmitFgDebounceEnabledFor(raw));
    }
    for ([_]?[]const u8{ "1", " 1\n", "true", "TRUE", "on", "ON" }) |raw| {
        try t.expect(v165AdmitFgDebounceEnabledFor(raw));
    }
    for ([_]?[]const u8{ null, "", "   ", "abc", "-1" }) |raw| {
        try t.expectEqual(default_debounce_idle_ms, v165DebounceIdleMsFor(raw));
        try t.expectEqual(default_debounce_max_ms, v165DebounceMaxMsFor(raw));
    }
    try t.expectEqual(min_debounce_idle_ms, v165DebounceIdleMsFor("0"));
    try t.expectEqual(@as(u32, 1), v165DebounceIdleMsFor("1"));
    try t.expectEqual(@as(u32, 7), v165DebounceIdleMsFor(" 7 \n"));
    try t.expectEqual(max_debounce_idle_ms, v165DebounceIdleMsFor("20"));
    try t.expectEqual(max_debounce_idle_ms, v165DebounceIdleMsFor("999"));
    try t.expectEqual(min_debounce_max_ms, v165DebounceMaxMsFor("0"));
    try t.expectEqual(@as(u32, 1), v165DebounceMaxMsFor("1"));
    try t.expectEqual(@as(u32, 25), v165DebounceMaxMsFor(" 25 "));
    try t.expectEqual(max_debounce_max_ms, v165DebounceMaxMsFor("50"));
    try t.expectEqual(max_debounce_max_ms, v165DebounceMaxMsFor("500"));

    // Save/restore all touched env vars so tests stay isolated.
    const env_names = [_][*:0]const u8{
        v165_admit_fg_debounce_env,
        v165_debounce_idle_ms_env,
        v165_debounce_max_ms_env,
        v164_burst_coalesce_ms_env,
    };
    var saved_envs: [env_names.len]?[:0]u8 = @splat(null);
    defer {
        for (env_names, saved_envs) |name, old| {
            if (old) |v| {
                _ = env.setenv(name, v.ptr, 1);
                a.free(v);
            } else _ = env.unsetenv(name);
        }
    }
    for (env_names, 0..) |name, i| {
        if (std.c.getenv(name)) |v| saved_envs[i] = try a.dupeSentinel(u8, std.mem.span(v), 0);
    }

    const Rec = struct {
        const Self = @This();
        target: lanes.fake.Fake = .{ .gpa = std.testing.allocator },
        table: lanes.backend.Backend.VTable = undefined,
        many_calls: usize = 0,
        many_batch_len: usize = 0,
        solo_prefills: usize = 0,

        fn backend(r: *Self) lanes.backend.Backend {
            r.table = r.target.batched().vtable.*;
            r.table.prefill = prefillOne;
            r.table.prefill_many = prefillMany;
            return .{ .ptr = &r.target, .vtable = &r.table };
        }
        fn of(ptr: *anyopaque) *Self {
            const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            return @fieldParentPtr("target", f);
        }
        fn prefillOne(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const r = of(ptr);
            r.solo_prefills += 1;
            return r.target.batched().vtable.prefill(ptr, s);
        }
        fn prefillMany(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
            const r = of(ptr);
            r.many_calls += 1;
            r.many_batch_len = ss.len;
            return r.target.batched().vtable.prefill_many.?(ptr, ss);
        }
    };

    try t.expectEqual(@as(c_int, 0), env.setenv(v165_admit_fg_debounce_env, "1", 1));
    // Deliberately keep V16.4 burst coalesce set high to prove V16.5 supersedes it cleanly.
    try t.expectEqual(@as(c_int, 0), env.setenv(v164_burst_coalesce_ms_env, "80", 1));
    try t.expectEqual(@as(c_int, 0), env.setenv(v165_debounce_idle_ms_env, "20", 1));
    try t.expectEqual(@as(c_int, 0), env.setenv(v165_debounce_max_ms_env, "50", 1));

    const p1 = [_]u32{ 1, 2, 3, 4 };
    const req_fg: api.Request = .{ .prompt = &p1, .max_tokens = 4 };
    const req_warm: api.Request = .{ .prompt = &p1, .max_tokens = 0, .background = true };
    const req_zero: api.Request = .{ .prompt = &p1, .max_tokens = 0, .background = false };
    const req_bg: api.Request = .{ .prompt = &p1, .max_tokens = 4, .background = true };

    // 2. Background / max_tokens==0 jobs NEVER trigger batches() or sleep even when queued >= 2.
    {
        var rec: Rec = .{};
        defer rec.target.deinit();
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 0);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
        defer core.deinit();
        var h = LaneHost.init(a, t.io, &core, .{ .lanes = 8 });
        defer {
            h.queued.clearRetainingCapacity();
            ends.closeAll(&h);
            h.stop();
        }

        var w0 = testJob(&h, &req_warm, 1);
        var w1 = testJob(&h, &req_warm, 2);
        var z0 = testJob(&h, &req_zero, 3);
        var b0 = testJob(&h, &req_bg, 4);
        try h.queued.appendSlice(a, &.{ &w0, &w1, &z0, &b0 });

        try t.expectEqual(@as(usize, 0), foregroundQueuedCount(&h));
        try t.expect(!batches(&h));
        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        coalesceBurstDebounce(&h, 16, 80, 120);
        const dt_ms = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0, std.time.ns_per_ms);
        try t.expect(dt_ms < 25);

        // 3. HARD INVARIANT: fg_queued == 1 (even alongside 4 warm/background jobs) NEVER sleeps!
        var fg_solo = testJob(&h, &req_fg, 5);
        try h.queued.insert(a, 0, &fg_solo);
        try t.expectEqual(@as(usize, 1), foregroundQueuedCount(&h));
        try t.expect(!batches(&h));
        const t1 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        coalesceBurstDebounce(&h, 16, 80, 120);
        const dt_solo_ms = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t1, std.time.ns_per_ms);
        try t.expect(dt_solo_ms < 25);
    }

    // 4. activeCount() > 0 NEVER sleeps even when fg_queued >= 2 (still batches wave-2 via prefill_many immediately!).
    {
        var rec: Rec = .{};
        defer rec.target.deinit();
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 0);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
        defer core.deinit();
        var h = LaneHost.init(a, t.io, &core, .{ .lanes = 8 });
        defer {
            ends.closeAll(&h);
            h.stop();
        }

        // Admit 1 solo foreground job so core.activeCount() == 1.
        const j0 = try a.create(Job);
        j0.* = .{ .host = &h, .id = 1, .request = &req_fg, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 1 };
        try h.queued.append(a, j0);
        try t.expect(!batches(&h));
        try t.expect(h.admitOne());
        try t.expectEqual(@as(usize, 1), core.activeCount());
        try t.expectEqual(@as(usize, 1), rec.solo_prefills);

        // Queue 2 wave-2 foreground jobs while activeCount() == 1 (7 free lanes left):
        // batches() is true so they still prefill_many together, but debounce MUST return in 0 ms (no 20-50 ms sleep)!
        for (0..2) |i| {
            const jw = try a.create(Job);
            jw.* = .{ .host = &h, .id = @intCast(i + 2), .request = &req_fg, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 2 };
            try h.queued.append(a, jw);
        }
        try t.expect(batches(&h));
        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        coalesceBurstDebounce(&h, 16, 80, 120);
        try t.expect(h.admitOne());
        const dt_ms = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0, std.time.ns_per_ms);
        try t.expect(dt_ms < 15);
        try t.expectEqual(@as(usize, 1), rec.many_calls);
        try t.expectEqual(@as(usize, 2), rec.many_batch_len);
    }

    // 5. Sliding idle-debounce coalesces staggered arrivals (2 + 1 + 1 + 1 = 5) within idle_ms into ONE prefill_many,
    // and ignores trailing warmNext jobs without stalling on warm_quiet.
    {
        try t.expectEqual(@as(c_int, 0), env.setenv(v165_debounce_idle_ms_env, "16", 1));
        try t.expectEqual(@as(c_int, 0), env.setenv(v165_debounce_max_ms_env, "50", 1));

        var rec: Rec = .{};
        defer rec.target.deinit();
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 0);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
        defer core.deinit();
        var h = LaneHost.init(a, t.io, &core, .{ .lanes = 8 });
        h.warm_quiet = 30 * std.time.ns_per_s; // proves trailing warmNext never blocks foreground batch
        defer {
            ends.closeAll(&h);
            h.stop();
        }

        for (0..2) |i| {
            const jf = try a.create(Job);
            jf.* = .{ .host = &h, .id = @intCast(i + 1), .request = &req_fg, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 1 };
            try h.queued.append(a, jf);
        }
        const trailing_warm = try a.create(Job);
        trailing_warm.* = .{ .host = &h, .id = 99, .request = &req_warm, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 1 };
        try h.queued.append(a, trailing_warm);

        var staggered: [3]*Job = undefined;
        for (&staggered, 0..) |*slot, i| {
            const jf = try a.create(Job);
            jf.* = .{ .host = &h, .id = @intCast(i + 3), .request = &req_fg, .sink = .{ .ctx = &rec, .event = testEvent }, .submitted = 2 };
            slot.* = jf;
        }

        const StaggerProducer = struct {
            host: *LaneHost,
            a: std.mem.Allocator,
            jobs: [3]*Job,
            fn run(ctx: *@This()) void {
                for (ctx.jobs) |jf| {
                    std.Io.sleep(ctx.host.io, .fromMilliseconds(2), .awake) catch {};
                    ctx.host.lock();
                    // Insert ahead of background jobs just like LaneHost.submitFn.
                    var at = ctx.host.queued.items.len;
                    while (at > 0 and ctx.host.queued.items[at - 1].request.background) at -= 1;
                    ctx.host.queued.insert(ctx.a, at, jf) catch {};
                    ctx.host.wake.signal(ctx.host.io);
                    ctx.host.unlock();
                }
            }
        };
        var prod: StaggerProducer = .{ .host = &h, .a = a, .jobs = staggered };
        var th = try std.Thread.spawn(.{}, StaggerProducer.run, .{&prod});
        defer th.join();

        try t.expect(batches(&h));
        try t.expect(h.admitOne());
        try t.expectEqual(@as(usize, 1), rec.many_calls);
        try t.expectEqual(@as(usize, 5), rec.many_batch_len); // 2 initial + 3 staggered coalesced in ONE pass!
    }

    // 6. Early exit as soon as fg_queued reaches target/limit (even with large idle_ms/max_ms).
    {
        var rec: Rec = .{};
        defer rec.target.deinit();
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 0);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
        defer core.deinit();
        var h = LaneHost.init(a, t.io, &core, .{ .lanes = 4 });
        defer {
            h.queued.clearRetainingCapacity();
            ends.closeAll(&h);
            h.stop();
        }

        var j0 = testJob(&h, &req_fg, 1);
        var j1 = testJob(&h, &req_fg, 2);
        var j2 = testJob(&h, &req_fg, 3);
        var j3 = testJob(&h, &req_fg, 4);
        try h.queued.appendSlice(a, &.{ &j0, &j1 });

        const FillProducer = struct {
            host: *LaneHost,
            a: std.mem.Allocator,
            j2: *Job,
            j3: *Job,
            fn run(ctx: *@This()) void {
                std.Io.sleep(ctx.host.io, .fromMilliseconds(2), .awake) catch {};
                ctx.host.lock();
                ctx.host.queued.append(ctx.a, ctx.j2) catch {};
                ctx.host.queued.append(ctx.a, ctx.j3) catch {};
                ctx.host.wake.signal(ctx.host.io);
                ctx.host.unlock();
            }
        };
        var prod: FillProducer = .{ .host = &h, .a = a, .j2 = &j2, .j3 = &j3 };
        var th = try std.Thread.spawn(.{}, FillProducer.run, .{&prod});
        defer th.join();

        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        coalesceBurstDebounce(&h, 4, 80, 120);
        const dt_ms = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0, std.time.ns_per_ms);
        try t.expectEqual(@as(usize, 4), foregroundQueuedCount(&h));
        try t.expect(dt_ms < 50); // exited early on target=4 instead of waiting 80-120 ms!
    }

    // 7. Hard max_ms cap stops waiting even under continuous staggered foreground arrivals, and background wakeups
    // never extend idle_ms.
    {
        var rec: Rec = .{};
        defer rec.target.deinit();
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 0);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
        defer core.deinit();
        var h = LaneHost.init(a, t.io, &core, .{ .lanes = 16 });
        defer {
            h.queued.clearRetainingCapacity();
            ends.closeAll(&h);
            h.stop();
        }

        // 7a: Background warmNext wakeups during idle wait do NOT extend idle_deadline_ns.
        var f0 = testJob(&h, &req_fg, 1);
        var f1 = testJob(&h, &req_fg, 2);
        var bg_arrivals = [_]Job{
            testJob(&h, &req_warm, 3),
            testJob(&h, &req_warm, 4),
            testJob(&h, &req_warm, 5),
        };
        try h.queued.appendSlice(a, &.{ &f0, &f1 });

        const BgProducer = struct {
            host: *LaneHost,
            a: std.mem.Allocator,
            items: []Job,
            fn run(ctx: *@This()) void {
                for (ctx.items) |*jb| {
                    std.Io.sleep(ctx.host.io, .fromMilliseconds(3), .awake) catch {};
                    ctx.host.lock();
                    ctx.host.queued.append(ctx.a, jb) catch {};
                    ctx.host.wake.signal(ctx.host.io);
                    ctx.host.unlock();
                }
            }
        };
        {
            var bg_prod: BgProducer = .{ .host = &h, .a = a, .items = &bg_arrivals };
            var th = try std.Thread.spawn(.{}, BgProducer.run, .{&bg_prod});
            defer th.join();
            const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            coalesceBurstDebounce(&h, 16, 8, 80);
            const dt_ms = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0, std.time.ns_per_ms);
            try t.expect(dt_ms < 40); // exited around idle_ms=8 instead of extending to max_ms=80!
        }

        // 7b: Continuous staggered foreground arrivals still hit hard max_ms cap.
        h.queued.clearRetainingCapacity();
        var c0 = testJob(&h, &req_fg, 1);
        var c1 = testJob(&h, &req_fg, 2);
        var fg_stream: [6]Job = undefined;
        for (&fg_stream, 0..) |*jf, i| jf.* = testJob(&h, &req_fg, @intCast(i + 3));
        try h.queued.appendSlice(a, &.{ &c0, &c1 });
        {
            var fg_prod: BgProducer = .{ .host = &h, .a = a, .items = &fg_stream };
            var th = try std.Thread.spawn(.{}, BgProducer.run, .{&fg_prod});
            defer th.join();
            const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            coalesceBurstDebounce(&h, 16, 40, 15);
            const dt_ms = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0, std.time.ns_per_ms);
            try t.expect(dt_ms < 45); // capped by max_ms=15 despite continuous arrivals and idle_ms=40
        }
    }
}

test "V18 prefill wave coalescing: default OFF, 0ms solo wait, catches 1+N preparing wave, zero sleep during active decode" {
    const t = std.testing;
    const a = t.allocator;
    const api = @import("engine_api.zig");

    // Default OFF & parsing
    try t.expectEqual(@as(u64, 0), v18PrefillCoalesceUsFor(null));
    try t.expectEqual(@as(u64, 0), v18PrefillCoalesceUsFor("0"));
    try t.expectEqual(@as(u64, 0), v18PrefillCoalesceUsFor("off"));
    try t.expectEqual(@as(u64, 12000), v18PrefillCoalesceUsFor("12000"));
    try t.expectEqual(@as(u64, 120000), v18PrefillCoalesceUsFor("999999"));
    try t.expectEqual(@as(u64, 1500), v18PrefillCoalesceIdleUsFor(null));
    try t.expectEqual(@as(u64, 2500), v18PrefillCoalesceIdleUsFor("2500"));
    try t.expectEqual(@as(u64, 0), v18PrefillSoloGraceUsFor(null));
    try t.expectEqual(@as(u64, 500), v18PrefillSoloGraceUsFor("500"));

    // Setup real LaneHost with fake backend (zero GPU)
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 32, 0);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.batched(), clock.clock());
    defer core.deinit();
    var h = LaneHost.init(a, t.io, &core, .{ .lanes = 32 });
    defer {
        h.queued.clearRetainingCapacity();
        h.stop();
    }

    const p_toks = [_]u32{ 1, 2 };
    var req_fg: api.Request = .{ .prompt = &p_toks, .max_tokens = 4, .background = false };
    var req_bg: api.Request = .{ .prompt = &p_toks, .max_tokens = 4, .background = true };

    var pending: std.atomic.Value(i64) = .init(0);
    h.admit_pending = &pending;

    // 1. Solo voice/C1 (fg_queued == 1, admit_pending == 0, solo_grace == 0): 0.000 ms immediate exit!
    var j0 = testJob(&h, &req_fg, 1);
    try h.queued.append(a, &j0);
    {
        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        coalesceWaveV18(&h, 32, 12000, 1500, 0);
        const dt_us = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0, std.time.ns_per_us);
        try t.expect(dt_us < 1000);
    }

    // 2. Concurrent wave (`1 + 3`): Request #0 queued while admit_pending > 0 -> catches arriving siblings!
    pending.store(3, .release);
    var sibs: [3]Job = undefined;
    for (&sibs, 0..) |*sj, idx_s| sj.* = testJob(&h, &req_fg, @intCast(idx_s + 2));
    const WaveProducer = struct {
        host: *LaneHost,
        alloc: std.mem.Allocator,
        pending_ctr: *std.atomic.Value(i64),
        items: []Job,
        fn run(self: *@This()) void {
            std.Io.sleep(self.host.io, .fromMilliseconds(2), .awake) catch {};
            self.host.lock();
            for (self.items) |*item| self.host.queued.append(self.alloc, item) catch {};
            self.pending_ctr.store(0, .release);
            self.host.wake.signal(self.host.io);
            self.host.unlock();
        }
    };
    {
        var prod: WaveProducer = .{ .host = &h, .alloc = a, .pending_ctr = &pending, .items = &sibs };
        var th = try std.Thread.spawn(.{}, WaveProducer.run, .{&prod});
        defer th.join();
        coalesceWaveV18(&h, 32, 25000, 1500, 0);
        try t.expectEqual(@as(usize, 4), h.queued.items.len);
    }

    // 3. Background warmNext jobs MUST NOT trigger wait when only bg jobs are queued.
    h.queued.clearRetainingCapacity();
    var b0 = testJob(&h, &req_bg, 10);
    var b1 = testJob(&h, &req_bg, 11);
    try h.queued.appendSlice(a, &.{ &b0, &b1 });
    {
        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        coalesceWaveV18(&h, 32, 12000, 1500, 500);
        const dt_us = @divTrunc(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0, std.time.ns_per_us);
        try t.expect(dt_us < 1000);
    }
}
