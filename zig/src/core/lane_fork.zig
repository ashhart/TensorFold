const std = @import("std");
const pc = @import("prompt_cache.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const Room = @import("prompt_cache_reserve.zig").Room;
const Waiting = @import("lane_host_prefix.zig").Waiting;
const Share = @import("lane_host_fill.zig").Share;

fn eligible(j: *const Job) bool {
    const r = j.request;
    return !r.background and r.scope == 0 and !r.promptOnly() and r.prompt_logprobs == null and
        !r.untaught and r.handoff == null and r.images.len == 0 and r.audios.len == 0 and
        r.cache_key.len == 0 and r.memory_query.len == 0 and r.prompt.len > 1;
}

fn earlier(starts: []const u32, at: u32) []const u32 {
    for (starts, 0..) |v, i| if (v >= at) return starts[0..i];
    return starts;
}

fn commonCut(grid: u32, left: []const u32, right: []const u32, limit: u32) u32 {
    if (left.len == 0 and right.len == 0) return if (grid > 0) limit - limit % grid else 0;
    const at = @import("prompt_cuts.zig").floorStart(left, limit);
    if (at == 0 or std.mem.indexOfScalar(u32, right, at) == null) return 0;
    return if (std.mem.eql(u32, earlier(left, at), earlier(right, at))) at else 0;
}

fn free(h: *LaneHost, s: *pc.Store) Room {
    var bytes = s.budget -| s.held -| s.spare();
    var slots = s.most -| s.entries.items.len;
    for (h.admitted.items) |j| {
        bytes -|= j.cache_promise.bytes;
        slots -|= j.cache_promise.slots;
    }
    return .{ .bytes = bytes, .slots = slots };
}

fn candidate(h: *LaneHost, s: *pc.Store, leader: *Job, follower: *Job, least: u32) u32 {
    if (!leader.started or leader.prefilled != null or leader.fork_mark or !eligible(leader)) return 0;
    const l = leader.request;
    const r = follower.request;
    if (h.prefix.discover_raw_grid) {
        // Retain an existing cold cut. Request starts and a capped visit can move the forward boundary.
        if (l.chunks.len != 0 or r.chunks.len != 0 or @max(l.prompt.len, r.prompt.len) >= Share.default_arm_rows) return 0;
        if (h.share.policy != .stock or h.share.rows != 0 or (h.share.p < 1 and !h.share.defaulted)) return 0;
    }
    if (l.cacheSalt() != r.cacheSalt()) return 0;
    const stream = &leader.stream;
    if (stream.reuse.pulled or stream.reuse.remote or stream.reuse.hook == null or leader.key.len != 0) return 0;
    const matching = std.mem.indexOfDiff(u32, l.prompt, r.prompt) orelse @min(l.prompt.len, r.prompt.len);
    const limit = @min(matching -| s.rules.lookahead, @min(l.prompt.len, r.prompt.len) - 1);
    if (limit < least) return 0;
    const at = commonCut(s.rules.grid, l.chunks, r.chunks, @intCast(limit));
    const position = @max(leader.reached, stream.cached, stream.reuse.at, stream.fill_at.load(.monotonic));
    if (at < least or at <= position or !s.usable(at, l.chunks)) return 0;
    if (!s.wouldServe(r.prompt, r.chunks, h.spans(r), l.prompt, h.spans(l), at)) return 0;
    return at;
}

// Admission holds the host lock between steps. Both slices point to the job's one owned allocation.
pub fn extend(h: *LaneHost, follower: *Job, least: u32) ?Waiting {
    const s = h.cache orelse return null;
    if (!s.rules.planned or s.hold or s.confidential_keep or s.keep_others or !eligible(follower)) return null;
    if (s.reservation_guard != null or h.scoped.slots.items.len != 0) return null;
    const room = free(h, s);
    if (room.slots == 0 or room.bytes == 0) return null;
    var best: u32 = 0;
    var producer: ?*Job = null;
    for (h.filling.items) |l| {
        const at = candidate(h, s, l, follower, least);
        if (at <= best or s.family.vtable.bytes(s.family.ptr, at) > room.bytes) continue;
        if (std.mem.indexOfScalar(u32, l.marks, at) != null) continue;
        best = at;
        producer = l;
    }
    const l = producer orelse return null;
    const marks = h.gpa.alloc(u32, l.marks.len + 1) catch return null;
    const i = for (l.marks, 0..) |m, idx| {
        if (m > best) break idx;
    } else l.marks.len;
    @memcpy(marks[0..i], l.marks[0..i]);
    marks[i] = best;
    @memcpy(marks[i + 1 ..], l.marks[i..]);
    h.gpa.free(l.marks);
    l.marks = marks;
    l.stream.reuse.marks = marks;
    l.cache_promise.bytes += s.family.vtable.bytes(s.family.ptr, best);
    l.cache_promise.slots += 1;
    l.fork_mark = true;
    return .{ .leader = l, .id = l.id, .at = best };
}

test "prefix fork: both passes must use the same arithmetic boundaries" {
    const t = std.testing;
    try t.expectEqual(1024, commonCut(512, &.{}, &.{}, 1306));
    try t.expectEqual(0, commonCut(0, &.{}, &.{}, 3072));
    try t.expectEqual(512, commonCut(512, &.{ 512, 1024 }, &.{ 512, 880 }, 800));
    try t.expectEqual(0, commonCut(512, &.{ 512, 1024 }, &.{ 400, 1024 }, 1040));
    try t.expectEqual(0, commonCut(512, &.{ 512, 1024 }, &.{ 512, 990 }, 1040));
    try t.expectEqual(0, commonCut(512, &.{ 512, 1024 }, &.{}, 1040));
}
