//! The identity and ownership of a completed prompt boundary in a NemoChonk Metal slot.
const std = @import("std");

pub const Identity = struct {
    scope: u64 = 0,
    salt: ?u64 = null,
    revision: [32]u8 = @splat(0),
    layout: u64 = 0,
    reasoning: u64 = 0,

    pub fn from(s: anytype) Identity {
        return .{
            .scope = s.scope,
            .salt = s.cache_salt,
            .revision = s.checkpoint_meta.weight_revision_hash,
            .layout = s.checkpoint_meta.kv_layout_tag,
            .reasoning = s.checkpoint_meta.reasoning_boundary_tag,
        };
    }
};

pub const Key = struct {
    ids: []const u32,
    identity: Identity,

    pub fn matches(key: Key, identity: Identity, prompt: []const u32) bool {
        return key.ids.len != 0 and std.meta.eql(key.identity, identity) and std.mem.startsWith(u32, prompt, key.ids);
    }
};

/// Only an unused slot may be claimed. Prefer the deepest complete match, then an empty slot.
pub fn choose(slots: anytype, identity: Identity, prompt: []const u32, copied_at: u32, allow: bool) ?usize {
    var best: ?usize = null;
    var best_at: usize = 0;
    var empty: ?usize = null;
    var free: ?usize = null;
    for (slots, 0..) |slot, i| {
        if (slot.stream != null) continue;
        free = free orelse i;
        if (slot.prefix) |prefix| {
            if (allow and prefix.key.ids.len >= copied_at and prefix.key.ids.len > best_at and prefix.key.matches(identity, prompt)) {
                best = i;
                best_at = prefix.key.ids.len;
            }
        } else empty = empty orelse i;
    }
    return best orelse empty orelse free;
}

pub fn eligible(s: anytype) bool {
    return s.scope == 0 and !s.memory_active and !s.untaught and !s.promptOnly() and s.prompt_logprobs == null and
        s.images.len == 0 and s.audios.len == 0 and !s.reuse.remote and !s.reuse.spliced and
        s.key.len == 0;
}

pub fn cleanRelease(s: anytype, healthy: bool, has_open_window: bool) bool {
    if (!healthy or has_open_window or s.isCancelled() or s.yields()) return false;
    if (s.finished) return s.reason == .stop or s.reason == .length;
    return s.max_new == 0 and s.fill_at.load(.acquire) == s.prompt_len;
}

test "idle prefix excludes an explicit cache key equal to the prompt" {
    const Request = struct {
        const ids = [_]u32{ 1, 2, 3 };
        scope: u64 = 0,
        memory_active: bool = false,
        untaught: bool = false,
        prompt_logprobs: ?u8 = null,
        images: []const u8 = &.{},
        audios: []const u8 = &.{},
        reuse: struct { remote: bool = false, spliced: bool = false } = .{},
        key: []const u32 = &.{},

        fn promptOnly(_: @This()) bool {
            return false;
        }

        fn prompt(_: @This()) []const u32 {
            return &ids;
        }
    };
    const implicit: Request = .{};
    try std.testing.expect(eligible(implicit));
    try std.testing.expect(!eligible(Request{ .key = implicit.prompt() }));
}

test "idle prefix uses exact identities and never takes a live slot" {
    const t = std.testing;
    const P = struct { key: Key };
    const S = struct { stream: ?u32 = null, prefix: ?P = null };
    const identity: Identity = .{ .salt = 19, .layout = 2 };
    const short: P = .{ .key = .{ .ids = &.{ 1, 2 }, .identity = identity } };
    const long: P = .{ .key = .{ .ids = &.{ 1, 2, 3 }, .identity = identity } };
    const slots = [_]S{ .{ .stream = 1, .prefix = long }, .{ .prefix = short }, .{} };
    try t.expectEqual(@as(?usize, 1), choose(&slots, identity, &.{ 1, 2, 3, 4 }, 0, true));
    try t.expectEqual(@as(?usize, 1), choose(&slots, identity, &.{ 1, 2 }, 0, true));
    try t.expectEqual(@as(?usize, 2), choose(&slots, identity, &.{1}, 0, true));
    try t.expectEqual(@as(?usize, 2), choose(&slots, identity, &.{ 1, 7 }, 0, true));
    try t.expectEqual(@as(?usize, 2), choose(&slots, .{}, &.{ 1, 2 }, 0, true));
    var different = identity;
    different.revision[0] = 1;
    try t.expectEqual(@as(?usize, 2), choose(&slots, different, &.{ 1, 2 }, 0, true));
    different = identity;
    different.scope = 42;
    try t.expectEqual(@as(?usize, 2), choose(&slots, different, &.{ 1, 2 }, 0, true));
    try t.expectEqual(@as(?usize, 2), choose(&slots, identity, &.{ 1, 2, 3 }, 3, true));
    try t.expectEqual(@as(?usize, null), choose(slots[0..1], identity, &.{ 1, 2, 3 }, 0, true));
}

test "idle prefix rejects cancelled, aborted, faulted and incomplete releases" {
    const t = std.testing;
    const S = struct {
        reason: enum { none, stop, length, @"error", cancelled } = .none,
        finished: bool = false,
        max_new: u32 = 4,
        prompt_len: u32 = 3,
        fill_at: std.atomic.Value(u32) = .init(3),
        cancelled: bool = false,
        yielding: bool = false,
        fn isCancelled(s: @This()) bool {
            return s.cancelled;
        }
        fn yields(s: @This()) bool {
            return s.yielding;
        }
    };
    try t.expect(!cleanRelease(S{}, true, false));
    try t.expect(cleanRelease(S{ .finished = true, .reason = .length }, true, false));
    try t.expect(!cleanRelease(S{ .finished = true, .reason = .cancelled }, true, false));
    try t.expect(!cleanRelease(S{ .finished = true, .reason = .@"error" }, true, false));
    try t.expect(!cleanRelease(S{ .finished = true, .reason = .stop }, false, false));
    try t.expect(!cleanRelease(S{ .finished = true, .reason = .stop }, true, true));
    try t.expect(!cleanRelease(S{ .max_new = 0, .fill_at = .init(2) }, true, false));
    try t.expect(!cleanRelease(S{ .max_new = 0, .cancelled = true }, true, false));
    try t.expect(!cleanRelease(S{ .max_new = 0, .yielding = true }, true, false));
    try t.expect(cleanRelease(S{ .max_new = 0 }, true, false));
}
