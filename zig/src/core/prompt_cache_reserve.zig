//! Protect queued resumptions, keep the next endpoint and rewind state, trim optional copies to the room left.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const images = @import("cache_images.zig");
const policy = @import("prompt_cache_policy.zig");
const rows_pin = @import("rows_pin.zig");
pub const Room = struct { bytes: u64 = 0, slots: usize = 0 };
/// Free family storage retained for later saves.
pub fn spare(s: *const pc.Store) u64 {
    return if (s.family.vtable.spare) |f| f(s.family.ptr) else 0;
}

pub const Guard = struct {
    ctx: *anyopaque,
    needed: *const fn (*anyopaque, *const pc.Entry) bool,
    exact: bool = false, // true: the callback already selects each job's deepest match
    promised: Room = .{}, // net room promised to other admitted passes
    promise: ?*Room = null, // this lookup's net promise, owned by its job

    pub fn protects(g: Guard, s: *const pc.Store, e: *const pc.Entry) bool {
        if (!g.needed(g.ctx, e)) return false;
        if (g.exact) return true;
        for (s.by_position.items) |o| {
            if (o.at <= e.at) break;
            if (!o.expired and o.tokens.len >= e.tokens.len and o.image_frame == e.image_frame and
                std.mem.eql(u32, o.tokens[0..e.tokens.len], e.tokens) and
                modes.equal(o.decode_spans, e.decode_spans, e.at) and g.needed(g.ctx, o)) return false;
        }
        return true;
    }
};

/// Bytes a new state at `at` would take: 0 when it is already kept.
fn newBytes(s: *const pc.Store, prompt: []const u32, at: u32, spans: []const modes.Span) u64 {
    return if (exists(s, prompt, at, spans, s.draft_query)) 0 else s.family.vtable.bytes(s.family.ptr, at);
}

fn exists(s: *const pc.Store, prompt: []const u32, at: u32, spans: []const modes.Span, drafted: bool) bool {
    const n = @as(usize, at) + s.rules.lookahead;
    for (s.entries.items) |e| {
        if (!e.expired and e.salt == s.salt and s.representationSufficientFor(e, at, drafted) and e.at == at and e.tokens.len == n and n <= prompt.len and
            std.mem.eql(u32, e.tokens, prompt[0..n]) and modes.equal(e.decode_spans, spans, at) and images.matches(s, e))
            return true;
    }
    return false;
}

/// The current restore funds its replacement only when no borrow, spill pin or branch will still need it.
fn reclaimable(s: *const pc.Store, from: ?*pc.Entry, prompt: []const u32, born: u32, replacement_at: ?u32) Room {
    const e = from orelse return .{};
    const replacement_draftable = if (replacement_at) |at| s.draftableAt(at, s.draft_query) else !s.draft_query;
    if (e.borrowers > 0 or e.spill_pins > 0 or !policy.redundantAt(s, e, prompt, born, replacement_at, replacement_draftable)) return .{};
    if (policy.continuedLater(s, e) and !std.mem.eql(u32, prompt, e.last)) return .{};
    if (s.reservation_guard) |g| if (g.protects(s, e)) return .{};
    return .{ .bytes = e.bytes, .slots = 1 };
}

/// Bytes and slots available to a caller that can either evict immediately or fence a spill first.
pub fn evictable(s: *const pc.Store, skip: ?*pc.Entry, prompt: []const u32, spill: enum { immediate, after_fence }) Room {
    var out: Room = .{};
    for (s.entries.items) |e| {
        if (e.borrowers > 0 or e == skip or (spill == .immediate and e.spill_pins > 0)) continue;
        if (s.reservation_guard) |g| if (g.protects(s, e)) continue;
        if (s.keep_others and !policy.own(e, skip, prompt)) continue;
        out.bytes += e.bytes;
        out.slots += 1;
    }
    return out;
}

fn future(s: *const pc.Store, from: ?*pc.Entry, prompt: []const u32, born: u32, replacement_at: ?u32) Room {
    const credit = reclaimable(s, from, prompt, born, replacement_at);
    const promised: Room = if (s.reservation_guard) |g| g.promised else .{};
    return .{ .bytes = (s.budget -| s.held) +| credit.bytes -| promised.bytes, .slots = (s.most -| s.entries.items.len) +| credit.slots -| promised.slots };
}

/// The primary history mark follows the same warm/lookahead and short-prompt cuts as marksRewind.
pub fn endpointFor(s: *const pc.Store, prompt: []const u32, from: u32, history: u32, starts: []const u32, spans: []const modes.Span) u32 {
    var at = history;
    if (s.rules.warm != .off and history == prompt.len and s.rules.lookahead > 0)
        at = @intCast(prompt.len -| s.rules.lookahead);
    if (!s.rules.planned and prompt.len < s.rules.min_prompt and s.rules.chunk > 0)
        return @import("prompt_cuts.zig").chunkEnd(s.rules.chunk, from, at, prompt.len, starts, spans);
    if (history == 0 and s.rules.tail) at = @intCast(prompt.len -| @max(1, s.rules.lookahead));
    if (!s.rules.planned) return at;
    if (starts.len == 0 and s.rules.grid > 0) return at - at % s.rules.grid;
    return @import("prompt_cuts.zig").floorStart(starts, at);
}

fn priority(marks: []const u32, endpoint: u32) ?u32 {
    if (std.mem.indexOfScalar(u32, marks, endpoint) != null) return endpoint;
    return null;
}

/// With message starts, a repeating client's rewind state at the last user message's start: its next question's state.
pub fn rewindPriority(s: *const pc.Store, marks: []const u32, endpoint: u32) ?u32 {
    if (s.rules.message_starts == 0 or !s.active_rewind_repeat or s.active_rewind_at == 0 or s.active_rewind_at == endpoint) return null;
    return priority(marks, s.active_rewind_at);
}

/// With the fork rule, the learned shared-prefix fork mark: reserved under pressure alongside the endpoint.
pub fn forkPriority(s: *const pc.Store, marks: []const u32, endpoint: u32) ?u32 {
    if (!s.rules.fork or s.active_fork_at == 0 or s.active_fork_at == endpoint or rewindPriority(s, marks, endpoint) == s.active_fork_at) return null;
    return priority(marks, s.active_fork_at);
}

/// A guarded reservation makes room for the endpoint, repeating rewind state and learned fork; nothing else.
pub fn reserve(s: *pc.Store, prompt: []const u32, born: u32, from: ?*pc.Entry, marks: []const u32, spans: []const modes.Span, endpoint: u32) void {
    if (s.reservation_guard != null) {
        const end = priority(marks, endpoint);
        reserveOneCount(s, prompt, born, from, end, spans, 0, 0);
        var ahead = if (end) |at| newBytes(s, prompt, at, spans) else 0;
        var ahead_slots: usize = @intFromBool(ahead > 0);
        // Other rewind states are protected too, so clients asking in turn never evict each other's.
        const outer = s.reservation_guard.?;
        var keep: KeepRewinds = .{ .outer = outer };
        // exact: whatever either guard needs stays, even beside a deeper needed copy (only ever protects more).
        s.reservation_guard = .{ .ctx = &keep, .needed = KeepRewinds.needed, .exact = true, .promised = outer.promised };
        defer s.reservation_guard = outer;
        const rw = rewindPriority(s, marks, endpoint);
        reserveOneCount(s, prompt, born, from, rw, spans, ahead, ahead_slots);
        if (rw) |at| {
            const b = newBytes(s, prompt, at, spans);
            ahead += b;
            ahead_slots += @intFromBool(b > 0);
        }
        reserveOneCount(s, prompt, born, from, forkPriority(s, marks, endpoint), spans, ahead, ahead_slots);
        return;
    }
    var need: u64 = 0;
    var new: usize = 0;
    for (marks) |at| if (!exists(s, prompt, at, spans, s.draft_query)) {
        need += s.family.vtable.bytes(s.family.ptr, at);
        new += 1;
    };
    while ((!s.family.vtable.compressed_ram and s.held + need > s.budget) or s.entries.items.len + @min(new, s.most) > s.most) {
        const at: ?u32 = if (marks.len == 0) null else marks[marks.len - 1];
        const can_draft = if (at) |p| s.draftableAt(p, s.draft_query) else !s.draft_query;
        const i = rows_pin.victimOthersAt(s, from, prompt, born, need, @min(new, s.most), at, can_draft) orelse return;
        s.remove(i);
        s.counts.evicted += 1;
    }
}

/// The outer guard's needs plus every kept rewind state.
const KeepRewinds = struct {
    outer: Guard,

    fn needed(ctx: *anyopaque, e: *const pc.Entry) bool {
        const self: *KeepRewinds = @ptrCast(@alignCast(ctx));
        return e.rewind or self.outer.needed(self.outer.ctx, e);
    }
};

/// Evict for one guarded priority state at `at` (null: none), after earlier priority states.
fn reserveOneCount(s: *pc.Store, prompt: []const u32, born: u32, from: ?*pc.Entry, place: ?u32, spans: []const modes.Span, ahead: u64, ahead_slots: usize) void {
    const at = place orelse return;
    if (exists(s, prompt, at, spans, s.draft_query)) return;
    const need = Room{ .bytes = s.family.vtable.bytes(s.family.ptr, at) + ahead, .slots = ahead_slots + 1 };
    makeRoom(s, prompt, born, from, need, reclaimable(s, from, prompt, born, at), at);
}

// Kept for the explicit budget-fallback module and its regression tests; lookup admission uses `fitting` directly.
fn fallbackCredit(s: *const pc.Store, from: ?*pc.Entry, prompt: []const u32, born: u32, marks: []const u32) Room {
    const replacement_at: ?u32 = if (marks.len == 0) null else marks[marks.len - 1];
    const replacement_draftable = if (replacement_at) |at| s.draftableAt(at, s.draft_query) else !s.draft_query;
    const e = from orelse return .{};
    if (born < e.born or (born == e.born and e.rewind) or prompt.len <= e.tokens.len) return .{};
    if (e.borrowers > 0 or e.spill_pins > 0 or !policy.redundantAt(s, e, prompt, born, replacement_at, replacement_draftable)) return .{};
    if (policy.continuedLater(s, e) and !std.mem.eql(u32, prompt, e.last)) return .{};
    if (s.reservation_guard) |g| if (g.protects(s, e)) return .{};
    return .{ .bytes = e.bytes, .slots = 1 };
}

/// Room left for one earlier fallback after admitted marks, promises and unreusable spare storage.
pub fn fallbackRoom(s: *const pc.Store, prompt: []const u32, born: u32, from: ?*pc.Entry, marks: []const u32, spans: []const modes.Span) Room {
    const reusable = s.family.vtable.reuses != null and s.family.vtable.charged != null;
    const fixed_spare = s.family.vtable.trim == null and !reusable;
    const credit = fallbackCredit(s, from, prompt, born, marks);
    const can = evictable(s, from, prompt, .immediate);
    const promised: Room = if (s.reservation_guard) |g| g.promised else .{};
    const freeable = !fixed_spare or s.family.vtable.spare == null;
    var bytes: i128 = @as(i128, s.budget) - s.held - promised.bytes;
    var slots: i128 = @as(i128, s.most) - s.entries.items.len + credit.slots + can.slots - promised.slots;
    if (freeable) bytes += credit.bytes + can.bytes;
    if (fixed_spare) bytes -= s.spare();
    for (marks) |at| {
        const n = newBytes(s, prompt, at, spans);
        bytes -= n;
        slots -= @intFromBool(n > 0);
    }
    return .{ .bytes = @intCast(@max(0, bytes)), .slots = @intCast(@max(0, slots)) };
}

fn makeRoom(s: *pc.Store, prompt: []const u32, born: u32, from: ?*pc.Entry, need: Room, credit: Room, replacement_at: ?u32) void {
    if (need.bytes > s.budget or need.slots > s.most) return;
    const promised = s.reservation_guard.?.promised;
    var bytes: i128 = @as(i128, s.budget) - s.held + credit.bytes - promised.bytes;
    var slots: i128 = @as(i128, s.most) - s.entries.items.len + credit.slots - promised.slots;
    const need_bytes: i128 = @intCast(need.bytes);
    const need_slots: i128 = @intCast(need.slots);
    var can = evictable(s, from, prompt, .immediate);
    if (bytes + @as(i128, @intCast(can.bytes)) < need_bytes or slots + @as(i128, @intCast(can.slots)) < need_slots) {
        const after_fence = evictable(s, from, prompt, .after_fence);
        if (bytes + @as(i128, @intCast(after_fence.bytes)) < need_bytes or slots + @as(i128, @intCast(after_fence.slots)) < need_slots) return;
        if (!rows_pin.finishAndFence(s)) return;
        can = evictable(s, from, prompt, .immediate);
        if (bytes + @as(i128, @intCast(can.bytes)) < need_bytes or slots + @as(i128, @intCast(can.slots)) < need_slots) return;
    }
    while (bytes < need_bytes or slots < need_slots) {
        const draftable = if (replacement_at) |at| s.draftableAt(at, s.draft_query) else !s.draft_query;
        const i = rows_pin.victimInAt(s, from, prompt, born, s.keep_others, replacement_at, draftable) orelse return;
        bytes += s.entries.items[i].bytes;
        slots += 1;
        s.remove(i);
        s.counts.evicted += 1;
    }
}

/// Reserve the admitted cold cuts together before asking the fitting planner for a fallback.
pub fn reserveFallback(s: *pc.Store, prompt: []const u32, born: u32, from: ?*pc.Entry, marks: []const u32, spans: []const modes.Span) void {
    if (s.reservation_guard == null) return reserve(s, prompt, born, from, marks, spans, 0);
    var need: Room = .{};
    for (marks) |at| {
        const n = newBytes(s, prompt, at, spans);
        need.bytes +|= n;
        need.slots +|= @intFromBool(n > 0);
    }
    const replacement_at: ?u32 = if (marks.len == 0) null else marks[marks.len - 1];
    makeRoom(s, prompt, born, from, need, fallbackCredit(s, from, prompt, born, marks), replacement_at);
}

/// The bytes and slots `marks` take as new states: what a lookup's promise holds for them.
pub fn roomFor(s: *const pc.Store, prompt: []const u32, marks: []const u32, spans: []const modes.Span) Room {
    var used: Room = .{};
    for (marks) |at| if (!exists(s, prompt, at, spans, s.draft_query)) {
        used.bytes +|= s.family.vtable.bytes(s.family.ptr, at);
        used.slots +|= 1;
    };
    return used;
}

/// Plan the mark at `at` if it is kept already or fits the room left.
fn admit(s: *const pc.Store, a: std.mem.Allocator, out: *std.ArrayList(u32), room: *Room, prompt: []const u32, at: u32, spans: []const modes.Span) !void {
    const bytes = newBytes(s, prompt, at, spans);
    if (bytes != 0 and (bytes > room.bytes or room.slots == 0)) return;
    try out.append(a, at);
    room.bytes -= bytes;
    if (bytes > 0) room.slots -= 1;
}

/// The endpoint first; interior, rewind and extra shared cuts compete for the room after it, ladder rungs last.
pub fn fitting(s: *pc.Store, a: std.mem.Allocator, prompt: []const u32, marks: []const u32, spans: []const modes.Span, from: ?*pc.Entry, born: u32, endpoint: u32) ![]const u32 {
    if (s.reservation_guard == null) return marks;
    defer a.free(marks);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    var room = future(s, from, prompt, born, endpoint);
    const end = priority(marks, endpoint);
    if (end) |at| try admit(s, a, &out, &room, prompt, at, spans);
    const rewind = rewindPriority(s, marks, endpoint); // with message starts: the next question's state
    if (rewind) |at| try admit(s, a, &out, &room, prompt, at, spans);
    const fork = forkPriority(s, marks, endpoint); // with fork: the shared prefix this prompt parted at
    if (fork) |at| try admit(s, a, &out, &room, prompt, at, spans);
    for ([_]bool{ false, true }) |rungs| for (marks) |at| { // ladder checkpoints take only what every other mark leaves
        if (end == at or rewind == at or fork == at or @import("prompt_intermediate.zig").is(s.rules, prompt.len, at) != rungs) continue;
        try admit(s, a, &out, &room, prompt, at, spans);
    };
    const fitted = try out.toOwnedSlice(a);
    s.counts.trimmed += marks.len - fitted.len;
    if (s.reservation_guard.?.promise) |promise| {
        const used = roomFor(s, prompt, fitted, spans);
        const credit = reclaimable(s, from, prompt, born, endpoint);
        promise.* = .{ .bytes = used.bytes -| credit.bytes, .slots = used.slots -| credit.slots };
    }
    std.mem.sort(u32, fitted, {}, std.sort.asc(u32));
    return fitted;
}

test "reservation treats a matching prefix from another cache salt as a new checkpoint" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a, .draft_state = true, .full_extra_bytes = 100 };
    var s = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    s.salt = 41;
    f.at = 4;
    try std.testing.expect(s.keepBorn(&prompt, 8, 4, null, &.{}, &.{}));
    const borrowed = s.entries.items[0];
    borrowed.borrowers = 1;
    s.salt = 42;
    s.draft_query = true;

    try std.testing.expect(!exists(&s, &prompt, 4, &.{}, true));
    try std.testing.expectEqual(s.family.vtable.bytes(s.family.ptr, 4), newBytes(&s, &prompt, 4, &.{}));
    s.release(borrowed);
}
