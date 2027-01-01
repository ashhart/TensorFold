//! Questions about kept states (/v1/imprint, /v1/prompt_cache/flush), answered on the engine thread.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const rows = pc.rows;
const modes = @import("cache_modes.zig");
const radix = @import("prompt_radix.zig");

/// flush: every kept state dropped, in RAM and on disk, once no request is in flight (a waiting one holds admissions).
pub const Op = enum {
    where,
    load,
    forget,
    forget_one,
    flush,
    scope_open, // #2349: a handover scope's store on this engine
    scope_drop,
    export_state, // the scope's longest state matching the prompt, written into a bundle
    import_state, // a bundle's state read into the scope's store
    park_one, // a session's own RAM states expire between rounds; a disk tier keeps them (prompt_park.zig)
    touch, // touch a durable state by its exact request cache ticket

    pub fn quiescent(op: Op) bool {
        return op == .flush or op == .forget_one;
    }

    pub fn handover(op: Op) bool {
        return switch (op) {
            .scope_open, .scope_drop, .export_state, .import_state => true,
            else => false,
        };
    }
};

/// Which of a request's keys the host's cache lookups pass: its chunk starts, its decoded spans.
pub const Keys = struct { starts: bool = true, spans: bool = true };

/// A flush's claim: the engine thread takes a queued one, or its caller withdraws it first and it never runs.
pub const Claim = enum(u8) { queued, taken, withdrawn };
/// Family caches supply the full radix identity or reject; TF_KV_SHARE keeps its legacy lookup.
pub const SharedPolicy = struct {
    ctx: *anyopaque,
    query: *const fn (ctx: *anyopaque, ask: *const Ask, namespace: u64) ?radix.Query,
};

/// One question: a rendered conversation (its tokens, chunk starts and decoded spans), and the answer once `done`.
pub const Ask = struct {
    op: Op,
    owner: ?std.mem.Allocator = null, // selective forget: caller and engine each hold a reference
    owners: std.atomic.Value(u8) = .init(1),
    retain: u32 = 0,
    salt: ?u64 = null,
    disk_dropped: u32 = 0,
    prompt: []const u32 = &.{},
    raw_prompt: []const u32 = &.{}, // the rendered words before any family cache-key transform
    starts: []const u32 = &.{},
    message_starts: []const u32 = &.{},
    spans: []const [2]u32 = &.{},
    images: []const radix.Identity = &.{},
    image_frame: u32 = 0,
    prompt_only: bool = false,
    prompt_logprobs: bool = false,
    has_audio: bool = false,
    untaught: bool = false,
    memory_modified: bool = false,
    keep_seconds: u32 = 0,
    out: rows.read.Resume = .{},
    loaded: u32 = 0, // load: the tokens a disk read brought into RAM (0: none was needed, or it did not pay)
    load_seconds: f64 = 0,
    freed: u64 = 0, // forget, forget_one, flush: bytes removed from disk
    dropped: u32 = 0, // forget_one, flush: states invalidated in RAM
    ram_freed: u64 = 0, // forget_one, flush: the bytes those states held in the cache's budget
    disk: bool = false, // the engine keeps conversation states on disk
    claim: std.atomic.Value(Claim) = .init(.queued),
    // #2349 handover asks
    scope: u64 = 0,
    id_hex: []const u8 = &.{},
    token_sha256: []const u8 = &.{}, // hex
    model: []const u8 = &.{},
    now_ms: i64 = 0,
    expires_ms: i64 = 0,
    at: u32 = 0, // export: the state's tokens; import: the tokens loaded
    identity: u64 = 0, // export: the bundle's build identity
    detail: [128]u8 = @splat(0), // import: the file a corrupt bundle failed on
    ticket: [32]u8 = @splat(0), // touch: opaque exact cache point
    found: bool = false, // touch: the durable point existed and was touched
    proven: bool = false, // import: the bundle was found and the token is its own, so a failure keeps the id
    failed: ?anyerror = error.HandoverUnanswered, // null only when the engine did what was asked
    done: std.atomic.Value(bool) = .init(false),

    /// The engine thread's answer from its kept states (`store` null: it keeps none), keyed as its lookups are.
    pub fn answer(a: *Ask, store: ?*pc.Store, keys: Keys) void {
        defer a.releaseOwned();
        if (a.withdrawn()) return;
        defer a.done.store(true, .release);
        if (a.op == .forget_one) a.failed = null;
        if (a.op == .touch) {
            a.failed = null;
            return;
        }
        const s = store orelse return;
        a.disk = s.disk != null;
        const starts: []const u32 = if (keys.starts) a.starts else &.{};
        const spans: []const [2]u32 = if (keys.spans) a.spans else &.{};
        switch (a.op) {
            .scope_open, .scope_drop, .export_state, .import_state => { // a lane host sends these to handover_engine
                a.failed = error.HandoverUnsupported; // a host that answers here has no scope stores: 501
                return;
            },
            .where => {},
            .load => {
                const have = s.find(a.prompt, starts, spans);
                const t0 = rows.write.nowNs();
                const got = rows.read.recall(s, a.prompt, @intCast(a.prompt.len), starts, spans, have);
                if (got != null and got != have) {
                    a.loaded = got.?.at;
                    a.load_seconds = @as(f64, @floatFromInt(rows.write.nowNs() - t0)) / 1e9;
                }
            },
            .forget => if (s.disk) |r| {
                a.freed = r.forgetAll();
            },
            .forget_one => return @import("prompt_forget.zig").answer(a, s),
            .park_one => return @import("prompt_park.zig").answer(a, s),
            .flush => return flush(a, s),
            .touch => return,
        }
        a.out = rows.read.resumable(s, a.prompt, starts, spans);
    }

    /// Answer one touch on the engine thread; null keeps the ask pending until its write resolves.
    pub fn answerTouch(a: *Ask, store: ?*pc.Store) ?bool {
        if (a.canceled()) {
            a.releaseOwned();
            return false;
        }
        const status: rows.write.Touch = if (store) |s| if (s.disk) |r| rows.write.touchPoint(r, a.ticket) else .missing else .missing;
        if (status == .pending) {
            if (a.canceled()) {
                a.releaseOwned();
                return false;
            }
            return null;
        }
        const touched = status == .found;
        a.found = touched;
        a.failed = null;
        a.done.store(true, .release);
        a.releaseOwned();
        return touched;
    }

    /// The answer from TF_KV_SHARE's store over pool pages: no disk; flush keeps its newest `retain` states.
    pub fn answerShared(a: *Ask, s: *radix.Store, namespace: u64, policy: ?SharedPolicy) bool {
        if (a.op == .flush and !s.canFlush(a.retain)) return false;
        defer a.releaseOwned();
        if (a.withdrawn()) return true;
        defer a.done.store(true, .release);
        if (a.op == .forget_one) {
            if (policy) |family| {
                const q = family.query(family.ctx, a, namespace) orelse {
                    a.failed = error.PrefixIdentityUnsupported;
                    return true;
                };
                @import("prompt_forget.zig").answerSharedKey(a, s, q.key, q.salt);
            } else @import("prompt_forget.zig").answerShared(a, s);
            return true;
        }
        if (a.op == .park_one) {
            a.failed = error.ParkUnsupported; // pool pages have no disk tier: nothing parks
            return true;
        }
        if (a.op == .flush) {
            const c = s.flush(a.retain) catch unreachable;
            a.dropped = @intCast(c.states);
            a.ram_freed = c.bytes;
            return true;
        }
        // Generic TF_KV_SHARE identity stays unchanged; family callbacks own added identity and eligibility rules.
        const q = if (policy) |family|
            (family.query(family.ctx, a, namespace) orelse {
                a.out = .{ .tokens = promptLength(a), .from = .none };
                return true;
            })
        else
            radix.Query{ .key = a.prompt, .prompt_len = @intCast(a.prompt.len), .starts = a.starts };
        const ram: u32 = if (s.find(q)) |f| f.at() else 0;
        const tokens = if (policy == null) @as(u32, @intCast(a.prompt.len)) else promptLength(a);
        a.out = .{ .tokens = tokens, .ram = ram, .from = if (ram > 0) .ram else .none };
        return true;
    }

    pub fn retainOwned(a: *Ask) void {
        if (a.owner != null) _ = a.owners.fetchAdd(1, .monotonic);
    }

    pub fn releaseOwned(a: *Ask) void {
        const gpa = a.owner orelse return;
        if (a.owners.fetchSub(1, .acq_rel) != 1) return;
        gpa.free(a.prompt);
        gpa.free(a.raw_prompt);
        gpa.free(a.starts);
        gpa.free(a.message_starts);
        gpa.free(a.spans);
        gpa.free(a.images);
        gpa.destroy(a);
    }

    fn withdrawn(a: *Ask) bool {
        return a.op.quiescent() and a.claim.cmpxchgStrong(.queued, .taken, .acq_rel, .acquire) != null;
    }

    pub fn canceled(a: *const Ask) bool {
        return a.claim.load(.acquire) == .withdrawn;
    }

    /// A flush's caller stops waiting: true when the engine had not taken it, so nothing is dropped and nothing holds.
    pub fn withdraw(a: *Ask) bool {
        return a.claim.cmpxchgStrong(.queued, .withdrawn, .acq_rel, .acquire) == null;
    }

    /// The answer within `ms` milliseconds (false: none came).
    pub fn wait(a: *const Ask, io: std.Io, ms: u32) bool {
        var waited: u32 = 0;
        while (!a.done.load(.acquire)) : (waited += 2) {
            if (waited >= ms) return false;
            std.Io.sleep(io, .fromMilliseconds(2), .awake) catch {};
        }
        return true;
    }
};

fn promptLength(a: *const Ask) u32 {
    return @intCast(if (a.raw_prompt.len == 0) a.prompt.len else a.raw_prompt.len);
}

fn newer(a: *const pc.Entry, b: *const pc.Entry) bool {
    return a.used > b.used or (a.used == b.used and a.serial > b.serial);
}

/// Whether a disk state or staged write is a kept entry's own: the same position, tokens and decoded spans.
fn ownOf(entries: []const *pc.Entry, at: u32, tokens: []const u32, spans: []const modes.Span) bool {
    for (entries) |e| {
        if (e.expired or e.salt != null or e.at != at or !std.mem.eql(u32, e.tokens, tokens)) continue;
        if (modes.equal(e.decode_spans, spans, at)) return true;
    }
    return false;
}

fn forgetExcept(r: *rows.Rows, entries: []const *pc.Entry) u64 {
    const before = r.held();
    if (r.worker) |w| {
        var jobs: [rows.write.io.max_jobs]?*rows.write.io.Job = undefined;
        w.cancellations(&jobs);
        for (jobs) |job| if (job) |j| if (!ownOf(entries, j.at, j.tokens, j.spans)) {
            rows.write.fence(r); // a dropped entry's staged write must not publish; ones not yet staged went with it
            break;
        };
    }
    var i = r.states.items.len;
    while (i > 0) {
        i -= 1;
        const s = &r.states.items[i];
        if (!ownOf(entries, s.at, s.tokens, s.spans)) r.remove(i);
    }
    return before - r.held();
}

/// Every state except the newest `retain` complete states dropped, with their Rows disk states; the plans reset.
fn flush(a: *Ask, s: *pc.Store) void {
    const n = s.entries.items.len;
    const bytes = s.held;
    var cutoff: ?*pc.Entry = null;
    for (0..a.retain) |_| {
        var best: ?*pc.Entry = null;
        for (s.entries.items) |e| {
            if (e.expired or (cutoff != null and !newer(cutoff.?, e))) continue;
            if (best == null or newer(e, best.?)) best = e;
        }
        cutoff = best orelse break;
    }
    for (s.entries.items) |e| {
        if (a.retain == 0 or (cutoff != null and newer(cutoff.?, e))) e.expired = true; // expired first: nothing is staged on its way out
    }
    s.collectExpired(); // a borrowed one (none while no request is in flight) goes when its lookup ends
    a.dropped = @intCast(n - s.entries.items.len);
    a.ram_freed = bytes - s.held;
    s.shared_keys.clearRetainingCapacity();
    s.repeat_log.keys.clearRetainingCapacity();
    s.active_rewind_at = 0;
    s.active_rewind_key = 0;
    if (s.disk) |r| a.freed = if (a.retain == 0) r.forgetAll() else forgetExcept(r, s.entries.items); // the store's own folder and names
}

/// A host's side of disk states: the asks waiting for its engine thread, and when the engine last went quiet.
pub const Disk = struct {
    asks: std.ArrayList(*Ask) = .empty,
    flushes: std.ArrayList(*Ask) = .empty, // while one waits unwithdrawn, the host admits nothing new
    touches: std.ArrayList(*Ask) = .empty, // durable-point touch queries, FIFO and deferred until resolved
    seen: u64 = 0, // the host's admissions when the writer last looked: a new one restarts the quiet
    since: ?i96 = null,
    shared: ?*radix.Store = null, // a family's page store (no host cache then): asks and flushes reach it
    shared_namespace: u64 = 0, // its engine identity; zero is the ordinary TF_KV_SHARE namespace

    pub const touch_limit: usize = 64;

    /// The quiet after the last admission before the first write: a client's next turn often comes sooner.
    pub const quiet_ns: i96 = 150 * std.time.ns_per_ms;

    /// Queue `a` (the host's lock held).
    pub fn push(d: *Disk, gpa: std.mem.Allocator, a: *Ask) bool {
        if (a.op == .touch) return d.pushTouch(gpa, a);
        (if (a.op.quiescent()) &d.flushes else &d.asks).append(gpa, a) catch return false;
        return true;
    }

    pub fn pushTouch(d: *Disk, gpa: std.mem.Allocator, a: *Ask) bool {
        if (d.touches.items.len >= touch_limit or a.canceled()) return false;
        d.touches.append(gpa, a) catch return false;
        return true;
    }

    pub fn removeTouch(d: *Disk, a: *Ask) bool {
        for (d.touches.items, 0..) |queued, i| if (queued == a) {
            _ = d.touches.orderedRemove(i);
            return true;
        };
        return false;
    }

    pub fn takeTouches(d: *Disk) std.ArrayList(*Ask) {
        const out = d.touches;
        d.touches = .empty;
        return out;
    }

    /// Whether a flush waits for the requests in flight: admissions hold until it is answered (the host's lock held).
    pub fn holding(d: *const Disk) bool {
        for (d.flushes.items) |a| if (a.claim.load(.acquire) == .queued) return true;
        return false;
    }

    /// Whether any ask waits, a flush or another (the host's lock held).
    pub fn waiting(d: *const Disk) bool {
        return d.asks.items.len > 0 or d.flushes.items.len > 0 or d.touches.items.len > 0;
    }

    /// The waiting flushes, taken whole once no request is in flight (the host's lock held); the caller frees the list.
    pub fn takeFlushes(d: *Disk) std.ArrayList(*Ask) {
        const list = d.flushes;
        d.flushes = .empty;
        return list;
    }

    /// The queued asks, taken (the host's lock held); the caller frees the list.
    pub fn take(d: *Disk, gpa: std.mem.Allocator) []*Ask {
        if (d.asks.items.len == 0) return &.{};
        const list = gpa.dupe(*Ask, d.asks.items) catch return &.{};
        d.asks.clearRetainingCapacity();
        return list;
    }

    /// Whether the writer may run now: no admission since `quiet_ns` ago (`admissions`: the host's count so far).
    pub fn quiet(d: *Disk, admissions: u64, now: i96) bool {
        if (d.seen != admissions or d.since == null) {
            d.seen = admissions;
            d.since = now;
            return false;
        }
        return now - d.since.? >= quiet_ns;
    }

    /// Asks left when the engine stops, answered as having no states; the list freed.
    pub fn close(d: *Disk, gpa: std.mem.Allocator) void {
        for (d.asks.items) |a| a.answer(null, .{});
        d.asks.deinit(gpa);
        for (d.flushes.items) |a| a.answer(null, .{});
        d.flushes.deinit(gpa);
        for (d.touches.items) |a| a.answer(null, .{});
        d.touches.deinit(gpa);
    }
};

test "a handover ask on a host without scope stores answers unsupported; one left at a stop stays unanswered" {
    var f: @import("prompt_cache_fake.zig").Fake = .{ .gpa = std.testing.allocator };
    var store = pc.Store.init(std.testing.allocator, f.snapshots(), .{}, 1000);
    defer store.deinit();
    for ([_]Op{ .scope_open, .scope_drop, .export_state, .import_state }) |op| {
        var a: Ask = .{ .op = op };
        a.answer(&store, .{});
        try std.testing.expect(a.done.load(.acquire));
        try std.testing.expectEqual(@as(?anyerror, error.HandoverUnsupported), a.failed);
    }
    var left: Ask = .{ .op = .import_state };
    left.answer(null, .{});
    try std.testing.expect(left.done.load(.acquire));
    try std.testing.expectEqual(@as(?anyerror, error.HandoverUnanswered), left.failed);
}
