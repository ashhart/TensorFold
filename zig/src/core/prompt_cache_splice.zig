//! Store integration for copy-on-write zero-RoPE delete-only KV splice (default off when splice_min_tail == 0).
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Store = pc.Store;
const Entry = pc.Entry;
const modes = @import("cache_modes.zig");
const index = @import("prompt_cache_index.zig");
const policy = @import("prompt_cache_policy.zig");
const splice = @import("prompt_splice.zig");

/// Whether kept entry `e` can be resumed: spliced entries carry arbitrary shifted positions `old_at - delta`.
pub fn usableEntry(s: *const Store, e: *const Entry, starts: []const u32) bool {
    return e.at > 0 and (e.spliced or s.rules.any_endpoint or s.usable(e.at, starts));
}

pub fn trySplice(
    s: *Store,
    prompt: []const u32,
    born: u32,
    spans: []const modes.Span,
    have: ?*Entry,
) ?*Entry {
    const splice_fn = s.family.vtable.splice orelse return have;
    const min_tail = s.rules.splice_min_tail;
    if (min_tail == 0 or s.hold or s.image_frame != 0 or spans.len != 0) return have;
    if (s.image_query) |iq| if (iq.len != 0) return have;

    // Opt-in 0-length hole parity gate: route an exact hit through copy-on-write splice([mid, mid)).
    if (s.rules.splice_zero_test) {
        if (have) |src| {
            if (!src.expired and !src.spliced and src.at >= min_tail and src.at < prompt.len and
                src.images.len == 0 and src.decode_spans.len == 0)
            {
                const holes = splice.zeroHole(src.at);
                if (materialize(s, splice_fn, src, &holes, src.at, prompt, born, have)) |e| return e;
            }
        }
    }

    const exact_at: u32 = if (have) |x| x.at else 0;
    var best_src: ?*Entry = null;
    var best_plan: splice.Plan = .{};
    var best_new_at: u32 = exact_at;

    // Scan longest kept entries first; note src.at may exceed prompt.len on a compaction turn.
    for (s.by_position.items) |src| {
        if (src.at <= best_new_at) break;
        if (src.expired or src.salt != s.salt or src.image_frame != 0 or src.images.len != 0 or src.decode_spans.len != 0) continue;
        if (src.at < min_tail + 1 or src.tokens.len < src.at) continue;
        const plan = splice.detect(src.tokens[0..src.at], prompt, min_tail, splice.default_min_anchor, false) orelse continue;
        if (plan.new_at > best_new_at and plan.new_at < prompt.len) {
            best_src = src;
            best_plan = plan;
            best_new_at = plan.new_at;
        }
    }

    if (best_src) |src| {
        if (materialize(s, splice_fn, src, best_plan.holes(), best_plan.new_at, prompt, born, have)) |e| return e;
    }
    return have;
}

fn materialize(
    s: *Store,
    splice_fn: *const fn (ptr: *anyopaque, saved: pc.Saved, holes: []const splice.Hole) anyerror!pc.Saved,
    src: *Entry,
    holes: []const splice.Hole,
    new_at: u32,
    prompt: []const u32,
    born: u32,
    have: ?*Entry,
) ?*Entry {
    const n = @as(usize, new_at) + s.rules.lookahead;
    if (new_at == 0 or n > prompt.len) return null;

    // Reuse an existing spliced entry with the exact same compacted token prefix if one already exists.
    for (s.entries.items) |existing| {
        if (!existing.expired and existing.salt == s.salt and existing.spliced and existing.at == new_at and
            existing.images.len == 0 and existing.decode_spans.len == 0 and
            existing.tokens.len == n and std.mem.eql(u32, existing.tokens, prompt[0..n]))
        {
            return existing;
        }
    }

    const bytes = s.family.vtable.bytes(s.family.ptr, new_at);
    if (bytes > s.budget or s.most == 0) return null;
    const promised = if (s.reservation_guard) |g| g.promised else @import("prompt_cache_reserve.zig").Room{};
    const limit = s.budget -| promised.bytes;
    const slots = s.most -| promised.slots;
    if (bytes > limit or slots == 0) return null;

    // Pin source and fallback exact hit while evicting and performing copy-on-write splice.
    src.borrowers += 1;
    defer src.borrowers -= 1;
    const pin_have = if (have) |h| h != src else false;
    if (pin_have) have.?.borrowers += 1;
    defer if (pin_have) {
        have.?.borrowers -= 1;
    };

    while (s.entries.items.len > 0) {
        const free_ = s.spare();
        if (s.held + free_ + bytes <= limit and s.entries.items.len < slots) break;
        if (free_ > 0) {
            if (s.family.vtable.trim) |f| f(s.family.ptr, limit -| s.held -| bytes);
            if (s.spare() < free_) continue;
        }
        const victim = @import("rows_pin.zig").victimOthers(s, src, prompt, born, bytes, 1) orelse return null;
        s.remove(victim);
        s.counts.evicted += 1;
    }
    if (s.held + s.spare() + bytes > limit or s.entries.items.len >= slots) return null;

    const e = s.gpa.create(Entry) catch return null;
    const last = s.gpa.dupe(u32, prompt) catch {
        s.gpa.destroy(e);
        return null;
    };
    const saved = splice_fn(s.family.ptr, src.saved, holes) catch |err| {
        @import("prompt_cache_lifetime.zig").freeTokens(s, last);
        s.gpa.destroy(e);
        pc.note("KV splice {d} -> {d} failed ({s}); falling back to normal prefill", .{ src.at, new_at, @errorName(err) });
        return null;
    };
    const charged = if (s.family.vtable.charged) |f| f(s.family.ptr, saved) else bytes;
    s.clock += 1;
    defer s.clock_published.store(s.clock, .release);
    e.* = .{
        .salt = s.salt,
        .tokens = last[0..n],
        .at = new_at,
        .saved = saved,
        .bytes = charged,
        .born = born,
        .used = s.clock,
        .seen = .of(s, last[0..n], &.{}, &.{}, new_at),
        .last = last,
        .shared = false,
        .spliced = true,
        .own = last,
        .remote = false,
    };
    index.add(s, e) catch {
        s.free(e);
        return null;
    };
    policy.link(s, e);
    @import("prompt_cache_decay.zig").kept(s, e, prompt);
    s.held += charged;
    s.counts.kept += 1;
    s.counts.spliced += 1;
    if (!@import("builtin").is_test) {
        std.log.info("prompt cache: KV splice {d} -> {d} tokens (deleted {d} tokens across {d} span(s))", .{
            src.at, new_at, src.at - new_at, holes.len,
        });
    }
    return e;
}

const SpliceFake = struct {
    gpa: std.mem.Allocator,
    splice_calls: usize = 0,
    last_holes: [splice.max_holes]splice.Hole = undefined,
    last_holes_len: usize = 0,

    const State = struct {
        tokens: []u32,
        at: u32,
    };

    fn snapshots(f: *SpliceFake) pc.Snapshots {
        return .{
            .ptr = f,
            .vtable = &.{
                .bytes = bytesFn,
                .save = saveFn,
                .restore = restoreFn,
                .drop = dropFn,
                .splice = spliceFn,
            },
        };
    }

    fn bytesFn(_: *anyopaque, at: u32) u64 {
        return @as(u64, at) * 4;
    }

    fn saveFn(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const f: *SpliceFake = @ptrCast(@alignCast(ptr));
        const src_tokens: [*]const u32 = @ptrCast(@alignCast(owner.?));
        const st = try f.gpa.create(State);
        st.* = .{ .tokens = try f.gpa.dupe(u32, src_tokens[0..at]), .at = at };
        return st;
    }

    fn restoreFn(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}

    fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
        const f: *SpliceFake = @ptrCast(@alignCast(ptr));
        const st: *State = @ptrCast(@alignCast(saved));
        f.gpa.free(st.tokens);
        f.gpa.destroy(st);
    }

    fn spliceFn(ptr: *anyopaque, saved: pc.Saved, holes: []const splice.Hole) anyerror!pc.Saved {
        const f: *SpliceFake = @ptrCast(@alignCast(ptr));
        const src: *const State = @ptrCast(@alignCast(saved));
        f.splice_calls += 1;
        f.last_holes_len = holes.len;
        @memcpy(f.last_holes[0..holes.len], holes);

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(f.gpa);
        var cur: usize = 0;
        for (holes) |h| {
            if (h[0] < cur or h[1] < h[0] or h[1] > src.at) return error.InvalidHole;
            try out.appendSlice(f.gpa, src.tokens[cur..h[0]]);
            cur = h[1];
        }
        try out.appendSlice(f.gpa, src.tokens[cur..src.at]);
        const owned = try out.toOwnedSlice(f.gpa);
        const dst = try f.gpa.create(State);
        dst.* = .{ .tokens = owned, .at = @intCast(owned.len) };
        return dst;
    }
};

test "prompt_cache_splice: default-off rules (splice_min_tail == 0) never invoke splice and stay bit-exact" {
    const a = std.testing.allocator;
    var fake: SpliceFake = .{ .gpa = a };
    const rules: pc.Rules = .{ .lookahead = 0, .planned = true, .grid = 256, .min_prompt = 0 };
    try std.testing.expectEqual(@as(u32, 0), rules.splice_min_tail);
    try std.testing.expect(!rules.splice_zero_test);
    var store = pc.Store.init(a, fake.snapshots(), rules, 1024 * 1024);
    defer store.deinit();

    const u_prompt = try a.alloc(u32, 4096);
    defer a.free(u_prompt);
    for (u_prompt, 0..) |*t, i| t.* = @intCast(1000 + i);
    try std.testing.expect(store.keep(u_prompt, 3840, u_prompt.ptr, &.{}, &.{}));

    var compacted: std.ArrayList(u32) = .empty;
    defer compacted.deinit(a);
    try compacted.appendSlice(a, u_prompt[0..600]);
    try compacted.appendSlice(a, u_prompt[1339..3840]);
    try compacted.appendSlice(a, &.{ 99001, 99002 });
    const l = try store.lookupUser(a, compacted.items, @intCast(compacted.items.len), 0, 0, 0, &.{}, &.{}, &.{});
    defer a.free(l.marks);
    try std.testing.expectEqual(@as(?*Entry, null), l.entry);
    try std.testing.expectEqual(@as(usize, 0), fake.splice_calls);
    try std.testing.expectEqual(@as(u64, 0), store.counts.spliced);
}

test "prompt_cache_splice: copy-on-write splice hits compacted prompt, never mutates ancestor, stays non-shared, and resumes off-grid" {
    const a = std.testing.allocator;
    var fake: SpliceFake = .{ .gpa = a };
    const rules: pc.Rules = .{
        .lookahead = 0,
        .planned = true,
        .grid = 256,
        .min_prompt = 0,
        .splice_min_tail = splice.inkling2_min_tail,
    };
    var store = pc.Store.init(a, fake.snapshots(), rules, 1024 * 1024);
    defer store.deinit();

    // Turn 1: 4096-token prompt, snapshotted at 3840 (on the 256 grid).
    const u_prompt = try a.alloc(u32, 4096);
    defer a.free(u_prompt);
    for (u_prompt, 0..) |*t, i| t.* = @intCast(1000 + i);
    try std.testing.expect(store.keep(u_prompt, 3840, u_prompt.ptr, &.{}, &.{}));
    const ancestor = store.entries.items[0];
    try std.testing.expect(!ancestor.spliced);

    // Turn 2: delete [600, 1339) (739 tokens, off-grid) ending at 1339 <= 3840 - 1027, plus 200 suffix tokens.
    var compacted: std.ArrayList(u32) = .empty;
    defer compacted.deinit(a);
    try compacted.appendSlice(a, u_prompt[0..600]);
    try compacted.appendSlice(a, u_prompt[1339..3840]);
    for (0..200) |i| try compacted.append(a, @intCast(50000 + i));

    const l = try store.lookupUser(a, compacted.items, @intCast(compacted.items.len), @intCast(compacted.items.len - 2), 0, 0, &.{}, &.{}, &.{});
    defer a.free(l.marks);
    const spliced_e = l.entry orelse return error.TestUnexpectedResult;
    defer store.release(spliced_e);

    // Verify copy-on-write splice occurred, new_at = 3101 (off 256 grid), ancestor untouched.
    try std.testing.expectEqual(@as(usize, 1), fake.splice_calls);
    try std.testing.expectEqual(@as(u32, 3101), spliced_e.at);
    try std.testing.expect(spliced_e.spliced);
    try std.testing.expect(!spliced_e.shared);
    try std.testing.expect(spliced_e.saved != ancestor.saved);
    try std.testing.expectEqual(@as(u32, 3840), ancestor.at);
    try std.testing.expect(!ancestor.spliced);
    const dst_state: *const SpliceFake.State = @ptrCast(@alignCast(spliced_e.saved));
    try std.testing.expectEqualSlices(u32, compacted.items[0..3101], dst_state.tokens);

    // Turn 3: follow-up append hits spliced_e directly even though 3101 % 256 != 0.
    var turn3: std.ArrayList(u32) = .empty;
    defer turn3.deinit(a);
    try turn3.appendSlice(a, compacted.items);
    for (0..50) |i| try turn3.append(a, @intCast(60000 + i));
    const l3 = try store.lookupUser(a, turn3.items, @intCast(turn3.items.len), @intCast(turn3.items.len - 2), 0, 0, &.{}, &.{}, &.{});
    defer a.free(l3.marks);
    try std.testing.expectEqual(spliced_e, l3.entry.?);
    try std.testing.expectEqual(@as(usize, 1), fake.splice_calls); // no re-splice
    store.release(l3.entry.?);
}

test "prompt_cache_splice: tail < 1027 and insertions fall back cleanly without calling splice" {
    const a = std.testing.allocator;
    var fake: SpliceFake = .{ .gpa = a };
    const rules: pc.Rules = .{ .lookahead = 0, .planned = true, .grid = 256, .min_prompt = 0, .splice_min_tail = splice.inkling2_min_tail };
    var store = pc.Store.init(a, fake.snapshots(), rules, 1024 * 1024);
    defer store.deinit();

    const u_prompt = try a.alloc(u32, 4096);
    defer a.free(u_prompt);
    for (u_prompt, 0..) |*t, i| t.* = @intCast(1000 + i);
    try std.testing.expect(store.keep(u_prompt, 3840, u_prompt.ptr, &.{}, &.{}));

    // Deletion ending at 3840 - 1026 = 2814 (tail = 1026 < 1027): must fall back to miss.
    var bad_tail: std.ArrayList(u32) = .empty;
    defer bad_tail.deinit(a);
    try bad_tail.appendSlice(a, u_prompt[0..2500]);
    try bad_tail.appendSlice(a, u_prompt[2814..3840]);
    try bad_tail.appendSlice(a, &.{ 99991, 99992 });
    const l1 = try store.lookupUser(a, bad_tail.items, @intCast(bad_tail.items.len), 0, 0, 0, &.{}, &.{}, &.{});
    defer a.free(l1.marks);
    try std.testing.expectEqual(@as(?*Entry, null), l1.entry);
    try std.testing.expectEqual(@as(usize, 0), fake.splice_calls);

    // Deletion with inserted marker: must fall back to miss.
    var with_marker: std.ArrayList(u32) = .empty;
    defer with_marker.deinit(a);
    try with_marker.appendSlice(a, u_prompt[0..600]);
    try with_marker.appendSlice(a, &.{ 777777, 777778 });
    try with_marker.appendSlice(a, u_prompt[1200..3840]);
    try with_marker.appendSlice(a, &.{ 99991, 99992 });
    const l2 = try store.lookupUser(a, with_marker.items, @intCast(with_marker.items.len), 0, 0, 0, &.{}, &.{}, &.{});
    defer a.free(l2.marks);
    try std.testing.expectEqual(@as(?*Entry, null), l2.entry);
    try std.testing.expectEqual(@as(usize, 0), fake.splice_calls);
}

test "prompt_cache_splice: zero-hole test mode routes exact hit through splice([mid, mid))" {
    const a = std.testing.allocator;
    var fake: SpliceFake = .{ .gpa = a };
    const rules: pc.Rules = .{
        .lookahead = 0,
        .planned = true,
        .grid = 256,
        .min_prompt = 0,
        .splice_min_tail = splice.inkling2_min_tail,
        .splice_zero_test = true,
    };
    var store = pc.Store.init(a, fake.snapshots(), rules, 1024 * 1024);
    defer store.deinit();

    const u_prompt = try a.alloc(u32, 3072);
    defer a.free(u_prompt);
    for (u_prompt, 0..) |*t, i| t.* = @intCast(1000 + i);
    try std.testing.expect(store.keep(u_prompt, 2560, u_prompt.ptr, &.{}, &.{}));
    const orig = store.entries.items[0];

    const l = try store.lookupUser(a, u_prompt, @intCast(u_prompt.len), 2560, 0, 0, &.{}, &.{}, &.{});
    defer a.free(l.marks);
    const zero_e = l.entry orelse return error.TestUnexpectedResult;
    defer store.release(zero_e);
    try std.testing.expectEqual(@as(usize, 1), fake.splice_calls);
    try std.testing.expectEqual(@as(usize, 1), fake.last_holes_len);
    try std.testing.expectEqual(splice.Hole{ 1280, 1280 }, fake.last_holes[0]);
    try std.testing.expectEqual(@as(u32, 2560), zero_e.at);
    try std.testing.expect(zero_e.saved != orig.saved);
    try std.testing.expect(zero_e.spliced);
}
