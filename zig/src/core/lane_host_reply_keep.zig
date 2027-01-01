//! Generic opt-in reply-end exact snapshot capture on LaneHost before slot release.
const std = @import("std");
const lanes = @import("lanes");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const VTable = lanes.backend.Backend.VTable;

/// Per-host backend release hook wrapping `h.core.backend` without editing `core/lanes`.
pub const Hook = struct {
    host: ?*LaneHost = null,
    inner: lanes.backend.Backend = undefined,
    vtable: VTable = undefined,
};

/// Wrap `h.core.backend.release` when `h.keep_reply` is enabled so clean replies snapshot before slot free.
pub fn attach(h: *LaneHost) void {
    if (!h.keep_reply or h.reply_hook.host != null) return;
    h.reply_hook = .{ .host = h, .inner = h.core.backend, .vtable = buildVTable(h.core.backend.vtable) };
    h.core.backend.ptr, h.core.backend.vtable = .{ &h.reply_hook, &h.reply_hook.vtable };
}

/// Restore the original `h.core.backend` after the engine thread stops (or if startup fails).
pub fn detach(h: *LaneHost) void {
    if (h.reply_hook.host == null) return;
    h.core.backend, h.reply_hook.host = .{ h.reply_hook.inner, null };
}

fn releaseHook(ptr: *anyopaque, s: *lanes.Stream) void {
    const k: *Hook = @ptrCast(@alignCast(ptr));
    keepReply(k.host.?, s);
    k.inner.vtable.release(k.inner.ptr, s);
}

fn buildVTable(inner: *const VTable) VTable {
    var out = inner.*;
    const si = @typeInfo(VTable).@"struct";
    inline for (si.field_names, si.field_types) |name, FType| {
        if (comptime std.mem.eql(u8, name, "release")) {
            out.release = releaseHook;
        } else if (comptime isFnPtr(FType)) {
            @field(out, name) = wrapFn(name, FType);
        } else if (comptime @typeInfo(FType) == .optional and isFnPtr(@typeInfo(FType).optional.child)) {
            @field(out, name) = if (@field(inner.*, name) == null) null else wrapFn(name, @typeInfo(FType).optional.child);
        }
    }
    return out;
}

fn isFnPtr(comptime T: type) bool {
    return @typeInfo(T) == .pointer and @typeInfo(@typeInfo(T).pointer.child) == .@"fn";
}

fn retOf(comptime name: []const u8) type {
    const F = @FieldType(VTable, name);
    const P = if (@typeInfo(F) == .optional) @typeInfo(F).optional.child else F;
    return @typeInfo(@typeInfo(P).pointer.child).@"fn".return_type.?;
}

inline fn call(comptime name: []const u8, ptr: *anyopaque, rest: anytype) retOf(name) {
    const k: *Hook = @ptrCast(@alignCast(ptr));
    const raw = @field(k.inner.vtable.*, name);
    return @call(.auto, if (@typeInfo(@TypeOf(raw)) == .optional) raw.? else raw, .{k.inner.ptr} ++ rest);
}

fn wrapFn(comptime name: []const u8, comptime FnPtr: type) FnPtr {
    const info = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const R, const P = .{ info.return_type.?, info.param_types };
    return switch (P.len) {
        1 => &struct {
            fn f(p: *anyopaque) R {
                return call(name, p, .{});
            }
        }.f,
        2 => &struct {
            fn f(p: *anyopaque, a: P[1].?) R {
                return call(name, p, .{a});
            }
        }.f,
        3 => &struct {
            fn f(p: *anyopaque, a: P[1].?, b: P[2].?) R {
                return call(name, p, .{ a, b });
            }
        }.f,
        4 => &struct {
            fn f(p: *anyopaque, a: P[1].?, b: P[2].?, c: P[3].?) R {
                return call(name, p, .{ a, b, c });
            }
        }.f,
        5 => &struct {
            fn f(p: *anyopaque, a: P[1].?, b: P[2].?, c: P[3].?, d: P[4].?) R {
                return call(name, p, .{ a, b, c, d });
            }
        }.f,
        7 => &struct {
            fn f(p: *anyopaque, a: P[1].?, b: P[2].?, c: P[3].?, d: P[4].?, e: P[5].?, g: P[6].?) R {
                return call(name, p, .{ a, b, c, d, e, g });
            }
        }.f,
        else => @compileError("unsupported Backend.VTable arity for " ++ name),
    };
}

/// Only the actual pre-reply history mark gets an optional dual-fit pin when both states fit in budget and slots.
pub fn pinReplyHistory(store: *const pc.Store, entry: *const pc.Entry, history: u32, at: u32) bool {
    if (entry.at != history) return false;
    var bytes = entry.bytes +| store.family.vtable.bytes(store.family.ptr, at);
    var slots: usize = 2;
    if (store.reservation_guard) |g| {
        bytes +|= g.promised.bytes;
        slots +|= g.promised.slots;
    }
    for (store.entries.items) |other| {
        if (other == entry) continue;
        const protected = if (store.reservation_guard) |g| g.protects(store, other) else false;
        if (other.borrowers == 0 and other.spill_pins == 0 and !protected and !store.keep_others) continue;
        bytes +|= other.bytes;
        slots +|= 1;
    }
    return bytes <= store.budget and slots <= store.most;
}

/// Save exact reply-end state on clean finish after speculative rollback settles and before slot release.
pub fn keepReply(h: *LaneHost, s: *lanes.Stream) void {
    if (!h.keep_reply or !s.finished or (s.reason != .stop and s.reason != .length)) return;
    if (s.memory_active or s.external_splice.active() or s.promptOnly() or s.untaught or s.emitted().len == 0) return;
    const job = findJob(h, s) orelse return;
    job.reported();
    const store = job.promptStore() orelse return;
    if (store.hold) return;
    const prompt_len: u32 = @intCast(s.prompt_len);
    const tokens = s.context.items;
    if (tokens.len <= prompt_len or s.cache_len < prompt_len or s.cache_len + 1 < tokens.len or s.cache_len > tokens.len) return;
    const stands: u32 = @intCast(s.cache_len);
    if (stands > prompt_len and !store.rules.allow_decoded_reply) return;
    if (@as(usize, stands) + store.rules.lookahead > tokens.len) return;
    const spans: []const modes.Span = if (h.decoded_rows) modes.reply(h.gpa, s.decode_spans, prompt_len, stands) catch return else &.{};
    defer if (h.decoded_rows) h.gpa.free(spans);
    const key_prefix = job.cacheKey();
    const keyed = if (key_prefix.len == prompt_len and key_prefix.ptr != tokens.ptr) h.gpa.dupe(u32, tokens) catch return else tokens;
    defer if (keyed.ptr != tokens.ptr) h.gpa.free(keyed);
    if (keyed.ptr != tokens.ptr) @memcpy(keyed[0..prompt_len], key_prefix);
    const prev_salt, const prev_gen, const prev_spliced = .{ store.salt, store.request_gen, store.keep_spliced };
    store.salt = job.request.cacheSalt();
    store.keep_spliced = s.reuse.spliced and !s.reuse_failed;
    if (job.request_gen != 0) store.request_gen = job.request_gen else if (s.reuse.generation != 0) store.request_gen = s.reuse.generation;
    defer {
        store.salt, store.request_gen, store.keep_spliced = .{ prev_salt, prev_gen, prev_spliced };
    }
    var guard: @import("lane_cache_queue.zig").ReplyGuard = undefined;
    if (job.request.scope == 0) guard.install(job, stands) catch |err| {
        _ = store.fail(stands, err);
        return;
    };
    defer if (job.request.scope == 0) guard.deinit(h);
    const previous_draft_query = store.draft_query;
    store.draft_query = job.request.drafts;
    defer store.draft_query = previous_draft_query;
    const born = job.request.bornLen();
    const target: u32 = if (s.history_len == 0) 0 else if (s.history_len == prompt_len and store.rules.lookahead > 0) prompt_len -| store.rules.lookahead else s.history_len;
    const pin = (if (target > 0 and target < stands) findHistory(store, keyed, target, job.request.chunks, spans, job.request.images, job.frame, stands) else null) orelse
        findSameTurnAnchor(store, keyed, prompt_len, born, spans, job.request.images, job.frame, stands);
    if (pin) |e| e.borrowers += 1;
    defer if (pin) |e| {
        e.borrowers -= 1;
    };
    const kept = store.keepBornFramePoint(keyed, born, stands, s, job.request.chunks, spans, job.request.images, job.frame);
    if (kept.ok and kept.ticket != null) job.cache_ticket = kept.ticket;
}

fn findJob(h: *LaneHost, s: *lanes.Stream) ?*LaneHost.Job {
    h.lock();
    defer h.unlock();
    for (h.admitted.items) |j| if (&j.stream == s) return j;
    return null;
}

fn findHistory(store: *pc.Store, keyed: []const u32, target: u32, chunks: []const u32, spans: []const modes.Span, images: []const lanes.stream.Image, frame: u32, stands: u32) ?*pc.Entry {
    const prev_q, const prev_f = .{ store.image_query, store.image_frame };
    store.image_query, store.image_frame = .{ images, frame };
    defer {
        store.image_query, store.image_frame = .{ prev_q, prev_f };
    }
    const probe = keyed[0..@min(keyed.len, @as(usize, target) + @max(@as(usize, 1), store.rules.lookahead))];
    const entry = store.find(probe, chunks, spans) orelse return null;
    return if (pinReplyHistory(store, entry, target, stands)) entry else null;
}

/// Deepest same-turn pre-reply anchor (e.born == born) so keepReply protects it ahead of idle entries.
fn findSameTurnAnchor(store: *pc.Store, keyed: []const u32, prompt_len: u32, born: u32, spans: []const modes.Span, images: []const lanes.stream.Image, frame: u32, stands: u32) ?*pc.Entry {
    const prev_q, const prev_f = .{ store.image_query, store.image_frame };
    store.image_query, store.image_frame = .{ images, frame };
    defer {
        store.image_query, store.image_frame = .{ prev_q, prev_f };
    }
    const cache_images = @import("cache_images.zig");
    var best: ?*pc.Entry = null;
    for (store.entries.items) |e| {
        if (e.expired or e.salt != store.salt or e.born != born or e.at == 0 or e.at >= stands) continue;
        if (e.tokens.len > prompt_len or !std.mem.eql(u32, keyed[0..e.tokens.len], e.tokens)) continue;
        if (!modes.equal(e.decode_spans, spans, e.at) or !cache_images.matches(store, e)) continue;
        if (best == null or e.at > best.?.at) best = e;
    }
    const anchor = best orelse return null;
    return if (pinReplyHistory(store, anchor, anchor.at, stands)) anchor else null;
}

test {
    _ = @import("lane_host_reply_keep_test.zig");
}
