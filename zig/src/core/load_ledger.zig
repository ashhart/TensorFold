//! The server's load ledger: scheduler load a host publishes as it happens, read whole by /metrics and /v1/load.
const std = @import("std");
const api = @import("engine_api.zig");
/// The fixed wait, refusal and failure reasons the ledger counts by (wait_reason.zig).
pub const reasons = @import("wait_reason.zig");

/// The model routes `http_requests_active` counts apart; a fixed set, so the label never grows.
pub const RouteGroup = enum { chat_completions, completions, responses, messages, embeddings, speech, other };
const groups = @backingInt(RouteGroup.other) + 1; // `other` stays last

/// How an engine holds its KV state: a window a lane, one page pool, or both.
pub const Mode = enum { window, paged, mixed };

/// The `requests` group: counts, queued prompt work and the host's lane give-ups.
pub const Requests = struct {
    running: u32 = 0,
    prefilling: ?u32 = null, // active requests in prompt prefill; null when a host does not split phases
    decoding: ?u32 = null,
    waiting: u32 = 0,
    waiting_prompt_tokens: u64 = 0,
    /// Prompt tokens left in the passes filling now: 0 when none fills, null when one fills without progress.
    filling_left: ?u64 = 0,
    fill_unknown: bool = false,
    started: u64 = 0,
    requeued: u64 = 0,
    yields: u64 = 0,
    /// The queued requests by their stored wait reason: they sum to `waiting`.
    waiting_by_reason: [reasons.waits]u32 = @splat(0),
    /// Requests the host took and ended failed, by reason.
    failures: [reasons.failures]u64 = @splat(0),
    /// Saved prefixes that could not be restored, so the request prefilled from zero and was served.
    restore_fallbacks: u64 = 0,

    /// The queued requests over every wait reason: `waiting` when each queued request holds one reason.
    pub fn waitingTotal(r: Requests) u64 {
        var n: u64 = 0;
        for (r.waiting_by_reason) |x| n += x;
        return n;
    }
};

/// The `work` group: prompt and output tokens as they are computed, and the engine time of their prompt calls.
pub const Work = struct { prefill_compute: u64 = 0, prefill_cache: u64 = 0, decode: u64 = 0, prefill_busy_ns: u64 = 0 };

/// A page pool's logical token counts; optional physical fields retain the family's page-class census.
pub const Pool = struct {
    /// Healthy-pool aggregate token capacity before active use; zero while quarantined.
    capacity: u64 = 0,
    /// Configured logical context limit, independent of physical pool sizing.
    logical_context_tokens: ?u64 = null,
    /// Maximum one-request length under the current physical plan; zero while quarantined.
    effective_single_request_tokens: ?u64 = null,
    /// Aggregate token-page capacity after standing-state pages, before active use.
    aggregate_physical_tokens: ?u64 = null,
    /// Whole-pool quarantine freezes scheduling even when the physical census has free pages.
    quarantined: ?bool = null,
    available: u64 = 0,
    reclaimable: u64 = 0,
    promised: u64 = 0,
    run: ?bool = null,
    physical_total_pages: ?u64 = null,
    /// Free-list pages; includes pages already promised to streams.
    physical_free_pages: ?u64 = null,
    /// Free-list pages not promised; a subset of `physical_free_pages`.
    physical_available_pages: ?u64 = null,
    physical_reclaimable_pages: ?u64 = null,
    /// Kept may overlap leased; it counts an additional non-lease holder.
    physical_kept_pages: ?u64 = null,
    /// Unique pages mapped by at least one lease; it may overlap kept.
    physical_leased_pages: ?u64 = null,
    /// Retired pages waiting for their readers to finish.
    physical_pending_pages: ?u64 = null,
    /// Promised pages are a subset of free-list pages and are excluded from available.
    physical_promised_pages: ?u64 = null,
    standing_state_pages: ?u64 = null,
    standing_state_useful_bytes_per_lane: ?u64 = null,
    standing_state_allocated_bytes_per_lane: ?u64 = null,
    standing_state_padding_bytes_per_lane: ?u64 = null,
    standing_state_frames_per_lane: ?u64 = null,
    standing_state_lanes: ?u64 = null,
    snapshot_pages: ?u64 = null,
    active_token_pages: ?u64 = null,
    /// Soft prefix-cache target; active streams can reclaim and borrow this room.
    cache_target_pages: ?u64 = null,
    /// Load-time host metadata payload lower bound; dynamic lease/radix/staging allocations are excluded.
    host_metadata_lower_bound_bytes: ?u64 = null,
    dynamic_radix_metadata_bytes: ?u64 = null,
    dynamic_page_list_bytes: ?u64 = null,
    retirement_capacity_bytes: ?u64 = null,
    /// Sampled retained upload-source bytes; excludes active stages and has no custody breakdown or peak.
    sampled_retained_upload_source_pinned_bytes: ?u64 = null,
    /// Radix metadata refreshes performed by the pool observer since this host was opened.
    radix_observer_invocations: ?u64 = null,
    /// Thread CPU nanoseconds spent refreshing committed radix metadata estimates.
    radix_observer_cpu_ns: ?u64 = null,
    allocator_rounding_bytes: ?u64 = null,
    device_resident_bytes: ?u64 = null,
};

/// The `capacity` group's host part; a paged mode also needs a published pool.
pub const Capacity = struct { mode: Mode, lanes_free: u32 };

/// A host's handle on the ledger, valid until the next attach or detach.
pub const Producer = struct {
    ledger: *Ledger,
    epoch: u64,

    /// The host's groups (null: a group it does not fill); dropped when the handle is stale.
    pub fn publish(p: Producer, requests: ?Requests, work: ?Work, capacity: ?Capacity) void {
        const l = p.ledger;
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        if (p.epoch != l.epoch) return;
        l.cur.requests = requests;
        l.cur.work = work;
        l.cur.capacity = capacity;
    }

    /// The pool's census, from the thread that changed the pool; dropped when the handle is stale.
    pub fn publishPool(p: Producer, pool: Pool) void {
        const l = p.ledger;
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        if (p.epoch != l.epoch) return;
        l.cur.pool = pool;
    }
};

/// One read of the whole ledger: server values always, each engine group when an attached host fills it.
pub const Snapshot = struct {
    instance: [32]u8,
    start_s: i64,
    parked: bool,
    lanes: u32,
    http: [groups]u32,
    /// What clients were refused, by code: the server counts these, attached engine or not.
    refusals: [reasons.refusals]u64 = @splat(0),
    /// Failures the server answered without the host (`engine_stale`); `failed` adds the host's.
    failures: [reasons.failures]u64 = @splat(0),
    requests: ?Requests = null,
    work: ?Work = null,
    capacity: ?Capacity = null,
    pool: ?Pool = null,

    pub fn active(s: Snapshot, g: RouteGroup) u32 {
        return s.http[@backingInt(g)];
    }

    /// Requests that ended failed for `r`: the server's count and the attached host's.
    pub fn failed(s: Snapshot, r: reasons.Failure) u64 {
        const host: u64 = if (s.requests) |q| q.failures[@backingInt(r)] else 0;
        return s.failures[@backingInt(r)] + host;
    }
};

const Groups = struct { requests: ?Requests = null, work: ?Work = null, capacity: ?Capacity = null, pool: ?Pool = null };

pub const Ledger = struct {
    io: std.Io,
    /// Held across a whole attach or detach, host callback included; hosts never take it.
    life: std.Io.Mutex = .init,
    mutex: std.Io.Mutex = .init,
    instance: [32]u8,
    start_s: i64,
    parked: bool = false,
    lanes: u32 = 0,
    http: [groups]u32 = @splat(0),
    refusals: [reasons.refusals]u64 = @splat(0),
    failures: [reasons.failures]u64 = @splat(0),
    /// Raised by every attach and detach: a handle from before it writes nothing.
    epoch: u64 = 0,
    attached: ?api.Engine = null,
    cur: Groups = .{},
    /// Counters of hosts detached before, added to every read.
    base: Groups = .{ .requests = .{}, .work = .{} },

    /// A ledger with a fresh instance id and the process's start time.
    pub fn init(io: std.Io) Ledger {
        var bytes: [16]u8 = undefined;
        io.random(&bytes); // an identity, not a secret: request seeds keep the secure source to themselves
        return .{ .io = io, .instance = std.fmt.bytesToHex(bytes, .lower), .start_s = std.Io.Clock.real.now(io).toSeconds() };
    }

    /// `engine` becomes the producer: a new epoch, no engine values until it publishes, its handle through `load`.
    pub fn attach(l: *Ledger, engine: api.Engine) void {
        l.life.lockUncancelable(l.io);
        defer l.life.unlock(l.io);
        l.detachHeld(false); // one producer at a time: an engine still attached stops first
        const lanes = engine.info().lanes;
        l.mutex.lockUncancelable(l.io);
        l.epoch +%= 1;
        l.cur = .{};
        l.parked = false;
        l.lanes = lanes;
        l.attached = engine;
        const p: Producer = .{ .ledger = l, .epoch = l.epoch };
        l.mutex.unlock(l.io);
        if (engine.vtable.load) |f| f(engine.ctx, p);
    }

    /// The attached engine stops producing before it closes: its counters fold into `base`, its gauges go absent.
    pub fn detach(l: *Ledger, parked: bool) void {
        l.life.lockUncancelable(l.io);
        defer l.life.unlock(l.io);
        l.detachHeld(parked);
    }

    /// `detach` under `life`, which keeps a whole attach or detach, callback included, apart from another.
    fn detachHeld(l: *Ledger, parked: bool) void {
        l.mutex.lockUncancelable(l.io);
        const engine = l.attached orelse return l.mutex.unlock(l.io);
        l.attached = null;
        l.mutex.unlock(l.io);
        if (engine.vtable.load) |f| f(engine.ctx, null); // the host drops its handle before this returns
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        l.epoch +%= 1;
        fold(&l.base, l.cur);
        l.cur = .{};
        l.parked = parked;
    }

    /// The idle unload's close is done and a request can reload the engine: only now does the ledger read parked.
    pub fn markParked(l: *Ledger) void {
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        if (l.attached == null) l.parked = true;
    }

    /// A model request of `g` starts; `leave` ends it.
    pub fn enter(l: *Ledger, g: RouteGroup) void {
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        l.http[@backingInt(g)] += 1;
    }

    pub fn leave(l: *Ledger, g: RouteGroup) void {
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        l.http[@backingInt(g)] -|= 1;
    }

    /// A client was refused with `r`'s code.
    pub fn refused(l: *Ledger, r: reasons.Refusal) void {
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        l.refusals[@backingInt(r)] += 1;
    }

    /// A request ended failed for `r` before the host took it (the server's own count).
    pub fn failed(l: *Ledger, r: reasons.Failure) void {
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        l.failures[@backingInt(r)] += 1;
    }

    /// The ledger at one instant; counters carry every earlier host's.
    pub fn read(l: *Ledger) Snapshot {
        l.mutex.lockUncancelable(l.io);
        defer l.mutex.unlock(l.io);
        var s: Snapshot = .{ .instance = l.instance, .start_s = l.start_s, .parked = l.parked, .lanes = l.lanes, .http = l.http, .refusals = l.refusals, .failures = l.failures };
        if (l.cur.requests) |r| {
            std.debug.assert(r.waitingTotal() == r.waiting); // one stored reason a queued request
            std.debug.assert((r.prefilling == null) == (r.decoding == null));
            if (r.prefilling) |p| std.debug.assert(p + r.decoding.? == r.running);
            s.requests = addRequests(r, l.base.requests.?);
        }
        if (l.cur.work) |w| s.work = addWork(w, l.base.work.?);
        if (l.cur.capacity) |c| if (c.mode == .window or l.cur.pool != null) {
            s.capacity = c;
            s.pool = l.cur.pool;
        };
        return s;
    }
};

/// A detached host's counters into `base`; its gauges are dropped.
fn fold(base: *Groups, cur: Groups) void {
    if (cur.requests) |r| {
        const b = &base.requests.?;
        b.started += r.started;
        b.requeued += r.requeued;
        b.yields += r.yields;
        for (&b.failures, r.failures) |*x, y| x.* += y;
        b.restore_fallbacks += r.restore_fallbacks;
    }
    if (cur.work) |w| base.work = addWork(w, base.work.?);
}

/// `r`'s gauges with `base`'s counters added to its own.
fn addRequests(r: Requests, base: Requests) Requests {
    var out = r;
    out.started += base.started;
    out.requeued += base.requeued;
    out.yields += base.yields;
    for (&out.failures, base.failures) |*x, y| x.* += y;
    out.restore_fallbacks += base.restore_fallbacks;
    return out;
}

fn addWork(w: Work, base: Work) Work {
    return .{ .prefill_compute = w.prefill_compute + base.prefill_compute, .prefill_cache = w.prefill_cache + base.prefill_cache, .decode = w.decode + base.decode, .prefill_busy_ns = w.prefill_busy_ns + base.prefill_busy_ns };
}

test {
    _ = @import("load_ledger_test.zig");
}
