//! Protect queued and admitted prompt resumptions during the host's cache lookups and saves.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const media = @import("cache_media.zig");
const warm = @import("lane_host_warm.zig");

const reserve = @import("prompt_cache_reserve.zig");
/// Under test: this many of the next protection copies fail as an allocation would (lane_cache_lookup_fail_test.zig).
pub var fail_snapshots: if (@import("builtin").is_test) u32 else void = if (@import("builtin").is_test) 0 else {};
pub const Snapshot = struct {
    entries: std.ArrayList(*const pc.Entry) = .empty,
    promised: reserve.Room = .{},
    replacement: ?u32 = null,
    warming: ?*const Job = null,
    at: u32 = 0,

    fn init(h: *LaneHost, current: *Job, replacement: ?u32, at: u32) !Snapshot {
        if (@import("builtin").is_test and fail_snapshots > 0) { // a test's injected copy failure
            fail_snapshots -= 1;
            return error.OutOfMemory;
        }
        h.lock();
        defer h.unlock();
        return initLocked(h, current, replacement, at);
    }

    fn initLocked(h: *LaneHost, current: *Job, replacement: ?u32, at: u32) !Snapshot {
        var out: Snapshot = .{ .replacement = replacement, .warming = if (warm.isWarm(current)) current else null, .at = at };
        errdefer out.entries.deinit(h.gpa);
        for (h.queued.items) |job| {
            if (job.request.scope == 0) try out.protect(h, current, job);
        }
        for (h.admitted.items) |job| {
            if (job == current or job.request.scope != 0) continue;
            try out.protect(h, current, job);
            out.promised.bytes +|= job.cache_promise.bytes;
            out.promised.slots +|= job.cache_promise.slots;
        }
        return out;
    }

    pub fn protect(out: *Snapshot, h: *LaneHost, current: *Job, job: *Job) !void {
        if (warm.isWarm(job)) return; // idle-only warm passes wait behind foreground work and never pin cached states
        if (job.lent) |serial| if (job != current) { // the very state it resumes at its first call, however long another
            for (h.cache.?.entries.items) |e| if (e.serial == serial and !e.expired) {
                if (h.cache.?.draftCompatibleFor(e, job.request.drafts) and std.mem.indexOfScalar(*const pc.Entry, out.entries.items, e) == null) try out.entries.append(h.gpa, e);
                return;
            };
        };
        for (h.cache.?.by_position.items) |e| if (!e.expired and
            @import("prompt_cache_splice.zig").usableEntry(h.cache.?, e, job.request.chunks) and
            h.cache.?.draftCompatibleFor(e, job.request.drafts) and extends(current, job, e))
        {
            if (out.replacement) |at| if (at > e.at and
                (!job.request.drafts or h.cache.?.draftableAt(at, current.request.drafts)) and
                takesPrefix(h, current, job, at)) continue;
            if (std.mem.indexOfScalar(*const pc.Entry, out.entries.items, e) == null) try out.entries.append(h.gpa, e);
            break;
        };
    }

    fn needed(ptr: *anyopaque, e: *const pc.Entry) bool {
        const snapshot: *const Snapshot = @ptrCast(@alignCast(ptr));
        // Idle work may deepen its own turn, but cannot displace another retained request.
        if (snapshot.warming) |job| if (!replaceable(job, e, snapshot.at)) return true;
        return std.mem.indexOfScalar(*const pc.Entry, snapshot.entries.items, e) != null;
    }

    pub fn guard(snapshot: *Snapshot) reserve.Guard {
        return .{ .ctx = snapshot, .needed = needed, .exact = true, .promised = snapshot.promised };
    }
};

fn replaceable(job: *const Job, e: *const pc.Entry, at: u32) bool {
    const r = job.request;
    const key = job.cacheKey();
    const store = job.host.cache.?;
    if (r.drafts and (!store.draftCompatibleFor(e, true) or !store.draftableAt(at, r.drafts))) return false;
    return e.at < at and e.salt == r.cacheSalt() and e.image_frame == job.frame and
        (e.last.len <= r.bornLen() or std.mem.eql(u32, e.last, key)) and
        @import("prompt_cache_policy.zig").own(e, null, key) and
        @import("cache_modes.zig").equal(e.decode_spans, job.host.spans(r), e.at) and
        media.equal(e.images, r.images, r.audios, @intCast(e.tokens.len));
}

/// Check read-ahead feasibility with the admission guard while the caller holds the host lock.
pub fn prefetchChoice(h: *LaneHost, job: *Job, key: []const u32) ?usize {
    const store = h.cache orelse return null;
    var snapshot = Snapshot.initLocked(h, job, null, @intCast(job.request.prompt.len)) catch return null;
    defer snapshot.entries.deinit(h.gpa);
    const before = store.reservation_guard;
    store.reservation_guard = snapshot.guard();
    defer store.reservation_guard = before;
    return @import("rows_prefetch_representation.zig").chooseFor(store, key, job.request.chunks, h.spans(job.request), job.request.drafts);
}

pub fn lookup(h: *LaneHost, job: *Job) !pc.Lookup {
    const store = h.cache.?;
    var snapshot = try Snapshot.init(h, job, null, @intCast(job.request.prompt.len));
    defer snapshot.entries.deinit(h.gpa);
    const before = store.reservation_guard;
    store.reservation_guard = snapshot.guard();
    store.reservation_guard.?.promise = &job.cache_promise;
    defer store.reservation_guard = before;
    errdefer job.cache_promise = .{};
    errdefer job.fork = .{};
    const r = job.request;
    const previous_salt = store.salt;
    store.salt = r.cacheSalt();
    defer store.salt = previous_salt;
    const previous_messages = store.message_starts;
    store.message_starts = r.message_starts;
    defer store.message_starts = previous_messages;
    const previous_reasoning_at = store.reasoning_open_at;
    store.reasoning_open_at = r.reasoning_open_at;
    defer store.reasoning_open_at = previous_reasoning_at;
    const previous_reasoning_tok = store.reasoning_open_token;
    store.reasoning_open_token = r.reasoning_open_token;
    defer store.reasoning_open_token = previous_reasoning_tok;
    const previous_gen = store.request_gen;
    defer store.request_gen = previous_gen;
    const previous_draft_query = store.draft_query;
    store.draft_query = r.drafts;
    defer store.draft_query = previous_draft_query;
    const query = try media.query(h.gpa, r.images, r.audios);
    defer media.release(h.gpa, query, r.audios);
    const out = try store.lookupUserFrame(h.gpa, job.cacheKey(), r.bornLen(), r.history_len, r.rewind_len, r.user_end, r.shared_prefixes, r.chunks, h.spans(r), query, job.frame, r.drafts);
    job.fork = out.fork;
    if (job.request_gen == 0) job.request_gen = store.next_request | (if (warmContinuation(job)) pc.Store.continuation_bit else 0);
    return out;
}

/// A shared reply save has no handoff credit. Install in place: the guard points into this snapshot.
pub const ReplyGuard = struct {
    snapshot: Snapshot,
    before: ?reserve.Guard,

    pub fn install(self: *ReplyGuard, job: *Job, stands: u32) !void {
        const h = job.host;
        const store = h.cache.?;
        self.snapshot = try Snapshot.init(h, job, null, stands);
        self.before = store.reservation_guard;
        store.reservation_guard = self.snapshot.guard();
    }

    pub fn deinit(self: *ReplyGuard, h: *LaneHost) void {
        h.cache.?.reservation_guard = self.before;
        self.snapshot.entries.deinit(h.gpa);
    }
};

/// End one lent request while preserving serials still named by other queued or admitted jobs.
pub fn abandonLent(h: *LaneHost, job: *Job) void {
    const serial = job.lent orelse return;
    const pinned = job.lent_pinned;
    defer {
        job.lent = null;
        job.lent_pinned = false;
    }
    const store = h.cache orelse return;
    if (!store.representationAware()) {
        if (pinned) store.releaseLent(serial, false);
        return;
    }
    var snapshot = Snapshot.init(h, job, null, @intCast(job.request.prompt.len)) catch {
        if (pinned) store.releaseLent(serial, false); // keep any duplicate if its queue guard could not be copied
        return;
    };
    defer snapshot.entries.deinit(h.gpa);
    const before = store.reservation_guard;
    store.reservation_guard = snapshot.guard();
    defer store.reservation_guard = before;
    @import("prompt_cache_lifetime.zig").abandonedLent(store, serial, pinned);
}

/// Complete a promised keep without spending room another admitted pass has already claimed.
pub fn keep(h: *LaneHost, job: *Job, stream: *anyopaque, at: u32) void {
    keepAt(h, job, stream, at, false, false);
}

/// A cancelled pass releases its unused promise; a warm pass can also hand its prefix to a queued follow-up.
pub fn interrupted(h: *LaneHost, job: *Job, stream: *anyopaque, at: u32) void {
    var handoff = false;
    if (h.info_.warm_turns and job.request.background and job.request.max_tokens == 0) {
        h.lock();
        for (h.queued.items) |next| if (takesPrefix(h, job, next, at)) {
            handoff = true;
            break;
        };
        h.unlock();
    }
    job.cache_promise = .{};
    keepAt(h, job, stream, at, true, handoff);
}

fn takesPrefix(h: *const LaneHost, current: *const Job, next: *const Job, at: u32) bool {
    const store = h.cache orelse return false;
    const r = next.request;
    if (current.request.cacheSalt() != r.cacheSalt()) return false;
    const previous_salt = store.salt;
    store.salt = r.cacheSalt();
    defer store.salt = previous_salt;
    if (next.started or r.background or r.promptOnly() or r.prompt_logprobs != null or r.untaught or
        r.images.len != 0 or current.request.images.len != 0 or r.audios.len != 0 or
        current.request.audios.len != 0 or !store.usable(at, r.chunks)) return false;
    if (r.drafts and !store.draftableAt(at, current.request.drafts)) return false;
    if (store.findFor(next.cacheKey(), r.chunks, h.spans(r), r.drafts)) |e| if (e.at >= at) return false;
    return store.wouldServe(next.cacheKey(), r.chunks, h.spans(r), current.cacheKey(), h.spans(current.request), at);
}

fn keepAt(h: *LaneHost, job: *Job, stream: *anyopaque, at: u32, cancelled: bool, handoff: bool) void {
    const store = h.cache orelse return;
    if (store.confidential_keep and job.request.keep_s == 0) return; // opt-in only: it asked no keep
    const previous_salt = store.salt;
    store.salt = job.request.cacheSalt();
    defer store.salt = previous_salt;
    const previous_draft_query = store.draft_query;
    store.draft_query = job.request.drafts;
    defer store.draft_query = previous_draft_query;
    if (job.request_gen == 0) {
        store.next_request += 1;
        job.request_gen = store.next_request | (if (warmContinuation(job)) pc.Store.continuation_bit else 0);
    }
    const previous_gen = store.request_gen;
    store.request_gen = job.request_gen;
    defer store.request_gen = previous_gen;
    var snapshot = Snapshot.init(h, job, if (handoff) at else null, at) catch {
        job.cache_promise = .{};
        store.counts.failed += 1;
        pc.note("keeping {d} tokens failed (OutOfMemory); queue protection could not be copied", .{at});
        return;
    };
    defer snapshot.entries.deinit(h.gpa);
    const before = store.reservation_guard;
    store.reservation_guard = snapshot.guard();
    defer store.reservation_guard = before;
    const keep_others = store.keep_others;
    store.keep_others = keep_others or handoff;
    defer store.keep_others = keep_others;
    const planned = cancelled or handoff or std.mem.indexOfScalar(u32, job.marks, at) != null or
        (warm.isWarm(job) and at == job.request.prompt.len);
    if (cancelled or warm.isWarm(job)) {
        const bytes = store.family.vtable.bytes(store.family.ptr, at);
        const can = reserve.evictable(store, null, job.cacheKey(), .after_fence);
        const held = store.held +| if (store.family.vtable.trim == null) store.spare() else 0;
        if (bytes > store.budget -| snapshot.promised.bytes or
            held -| can.bytes +| bytes > store.budget -| snapshot.promised.bytes or
            store.entries.items.len -| can.slots >= store.most -| snapshot.promised.slots) return;
    }
    if (!planned) {
        const bytes = store.family.vtable.bytes(store.family.ptr, at);
        const promised = snapshot.promised;
        // A fallback checkpoint may use free room only; it neither evicts states nor spends this job's promise.
        if (store.held +| (if (store.family.vtable.trim == null) store.spare() else 0) +| bytes +| job.cache_promise.bytes > store.budget -| promised.bytes or
            store.entries.items.len +| job.cache_promise.slots >= store.most -| promised.slots) return;
    }
    const held = store.held;
    const slots = store.entries.items.len;
    const serials = store.serials;
    const query = media.query(h.gpa, job.request.images, job.request.audios) catch {
        job.cache_promise = .{};
        store.counts.failed += 1;
        return;
    };
    defer media.release(h.gpa, query, job.request.audios);
    const previous_fork_at = store.active_fork_at;
    const previous_fork_key = store.active_fork_key;
    store.active_fork_at = job.fork.at;
    store.active_fork_key = job.fork.key;
    defer {
        store.active_fork_at = previous_fork_at;
        store.active_fork_key = previous_fork_key;
    }
    _ = store.keepBornFrame(job.cacheKey(), job.request.bornLen(), at, stream, job.request.chunks, h.spans(job.request), query, job.frame);
    if (store.confidential_keep) store.confine(serials, job.request.keep_s);
    if (!planned) return;
    job.cache_promise.bytes -|= store.held -| held;
    job.cache_promise.slots -|= store.entries.items.len -| slots;
    if (job.marks.len == 0 or at >= job.marks[job.marks.len - 1]) job.cache_promise = .{};
}

fn warmContinuation(job: *const Job) bool {
    return if (comptime @hasDecl(@TypeOf(job.request.*), "isWarmContinuation")) job.request.isWarmContinuation() else false;
}

fn extends(current: *const Job, job: *const Job, e: *const pc.Entry) bool {
    const r = job.request;
    if (e.salt != r.cacheSalt()) return false;
    if (job == current or warm.isWarm(job) or r.promptOnly() or r.prompt_logprobs != null or r.untaught) return false;
    if (job.started and job.entry == null and job.lent == null) return false; // a lent state stays protected
    const key = job.cacheKey();
    if (e.at >= key.len or e.tokens.len == 0 or e.tokens.len > key.len) return false;
    if (!media.equal(e.images, r.images, r.audios, @intCast(e.tokens.len))) return false;
    if (!@import("cache_modes.zig").equal(e.decode_spans, job.host.spans(r), e.at)) return false;
    // A queued image job has not prepared its frame key yet; compare the same first word without allocating it.
    const frame = if (r.images.len > 0) if (job.host.frame_key) |f| f(r.images) else 0 else 0;
    if (e.image_frame != frame) return false;
    if (frame != 0 and job.key.len == 0) {
        const first = 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(frame, std.mem.asBytes(&key[0])) & 0x7fff_ffff));
        return e.tokens[0] == first and std.mem.eql(u32, e.tokens[1..], key[1..e.tokens.len]);
    }
    return std.mem.eql(u32, e.tokens, key[0..e.tokens.len]);
}

test "media prefix: queued audio cannot extend a text-only state with colliding words" {
    const api = @import("engine_api.zig");
    const words = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const request: api.Request = .{ .prompt = &words, .cache_key = &words, .max_tokens = 1, .audios = &.{.{ .samples = &.{1}, .at = 2, .tokens = 1, .hash = 17 }} };
    var h: LaneHost = undefined;
    h.frame_key = null;
    h.decoded_rows = false;
    var current: Job = .{ .host = &h, .id = 1, .request = &request, .sink = undefined };
    var queued: Job = .{ .host = &h, .id = 2, .request = &request, .sink = undefined };
    var prefix = [_]u32{ 1, 2, 3 };
    const e: pc.Entry = .{ .tokens = &prefix, .at = 3, .saved = undefined, .bytes = 1, .born = 3, .used = 1, .last = &prefix };
    try std.testing.expect(!extends(&current, &queued, &e));
}

test "queued cache: an image protects only its own prefix and exact frame before admission" {
    const api = @import("engine_api.zig");
    const image: @import("lanes").stream.Image = .{ .pixels = &.{}, .gh = 1, .gw = 1, .at = 2, .tokens = 1, .hash = 17 };
    const words = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const request: api.Request = .{ .prompt = &words, .cache_key = &words, .max_tokens = 1, .images = &.{image} };
    var h: LaneHost = undefined;
    h.frame_key = null;
    h.decoded_rows = false;
    var current: Job = .{ .host = &h, .id = 1, .request = &request, .sink = undefined };
    var queued: Job = .{ .host = &h, .id = 2, .request = &request, .sink = undefined };
    var prefix = [_]u32{ 1, 2, 3 };
    var ids = [_]@import("cache_images.zig").Identity{.{ .at = 2, .tokens = 1, .gh = 1, .gw = 1, .hash = 17 }};
    var e: pc.Entry = .{ .tokens = &prefix, .images = &ids, .at = 3, .saved = undefined, .bytes = 1, .born = 3, .used = 1, .last = &prefix };
    try std.testing.expect(extends(&current, &queued, &e));
    prefix[1] = 99;
    try std.testing.expect(!extends(&current, &queued, &e));
    prefix[1] = 2;
    ids[0].hash += 1;
    try std.testing.expect(!extends(&current, &queued, &e));
    ids[0].hash = 17;
    const Frame = struct {
        fn of(_: []const @import("lanes").stream.Image) u32 {
            return 7;
        }
    };
    h.frame_key = Frame.of;
    e.image_frame = 7;
    prefix[0] = 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(7, std.mem.asBytes(&words[0])) & 0x7fff_ffff));
    try std.testing.expect(extends(&current, &queued, &e));
    prefix[1] = 99;
    try std.testing.expect(!extends(&current, &queued, &e));
}

test "queued cache: one snapshot protects each job's deepest usable prefix including a shorter fork" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    for ([_]u32{ 8, 12 }) |at| {
        _ = f.pass(&store, words[0..at], .{});
        try std.testing.expect(store.keepBorn(&words, at, at, null, &.{}, &.{}));
    }
    var h: LaneHost = undefined;
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    h.gpa = a;
    const request: @import("engine_api.zig").Request = .{ .prompt = &words, .max_tokens = 1 };
    const short: @import("engine_api.zig").Request = .{ .prompt = words[0..10], .max_tokens = 1 };
    var current: Job = .{ .host = &h, .id = 1, .request = &request, .sink = undefined };
    var queued: Job = .{ .host = &h, .id = 2, .request = &request, .sink = undefined };
    var fork: Job = .{ .host = &h, .id = 3, .request = &short, .sink = undefined };
    var snapshot: Snapshot = .{};
    defer snapshot.entries.deinit(a);
    try snapshot.protect(&h, &current, &queued);
    try std.testing.expectEqual(@as(usize, 1), snapshot.entries.items.len);
    try std.testing.expectEqual(@as(u32, 12), snapshot.entries.items[0].at);
    try snapshot.protect(&h, &current, &fork);
    try std.testing.expectEqual(@as(usize, 2), snapshot.entries.items.len);
    try std.testing.expectEqual(@as(u32, 8), snapshot.entries.items[1].at);
}

test "queued drafted request keeps its full checkpoint against a target-only replacement" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    f.at = 4;
    f.draft_state = true;
    store.draft_query = true;
    try std.testing.expect(store.keepBorn(&words, 4, 4, null, &.{}, &.{}));

    f.at = 8;
    f.draft_state = false;
    var h: LaneHost = undefined;
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    h.gpa = a;
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    const drafted: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = true };
    var current: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined };
    var queued: Job = .{ .host = &h, .id = 2, .request = &drafted, .sink = undefined };
    var snapshot: Snapshot = .{ .replacement = 8 };
    defer snapshot.entries.deinit(a);
    try snapshot.protect(&h, &current, &queued);
    try std.testing.expectEqual(@as(usize, 1), snapshot.entries.items.len);
    try std.testing.expect(snapshot.entries.items[0].draftable);
}

test {
    _ = @import("lane_cache_promise_test.zig");
    _ = @import("cache_media_test.zig");
    _ = @import("lane_cache_queue_lent_test.zig");
}

test "queued cache: a lent job's own state stays protected when a longer prefix is kept after it lent" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    _ = f.pass(&store, words[0..8], .{});
    try std.testing.expect(store.keepBorn(&words, 8, 8, null, &.{}, &.{}));
    const lent = store.entries.items[0];
    var h: LaneHost = undefined;
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    h.gpa = a;
    const request: @import("engine_api.zig").Request = .{ .prompt = &words, .max_tokens = 1 };
    var current: Job = .{ .host = &h, .id = 1, .request = &request, .sink = undefined };
    var waiting: Job = .{ .host = &h, .id = 2, .request = &request, .sink = undefined, .started = true, .lent = lent.serial };
    // another pass keeps a longer prefix of the same prompt before the lent job's first call
    _ = f.pass(&store, words[0..12], .{});
    try std.testing.expect(store.keepBorn(&words, 12, 12, null, &.{}, &.{}));
    var snapshot: Snapshot = .{};
    defer snapshot.entries.deinit(a);
    try snapshot.protect(&h, &current, &waiting);
    try std.testing.expectEqual(@as(usize, 1), snapshot.entries.items.len);
    try std.testing.expectEqual(lent, @constCast(snapshot.entries.items[0])); // the state it resumes, not the longer one
}
