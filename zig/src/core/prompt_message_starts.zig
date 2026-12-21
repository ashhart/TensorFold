//! States at a chat request's message starts (Request.message_starts): an edit of message N resumes from N's start.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const interior = @import("prompt_interior.zig");
const policy = @import("prompt_cache_policy.zig");
const Allocator = std.mem.Allocator;

/// A start inside the prompt, clear of the resume point, history end and existing marks.
fn eligible(r: pc.Rules, prompt_len: usize, history: u32, from: u32, at: u32, marks: []const u32) bool {
    if (at == 0 or at >= history or history - at < r.min_gap) return false;
    if (at <= from or at - from < r.min_gap) return false;
    if (@as(usize, at) + r.lookahead > prompt_len) return false;
    for (marks) |m| if (@max(m, at) - @min(m, at) < r.min_gap) return false;
    return true;
}

/// Apply the shared opt-in count once when a store opens; startup validation refuses malformed settings.
pub fn configured(r: pc.Rules) pc.Rules {
    var out = r;
    out.head_message_starts = @import("sys").environment.read(u8, "TF_PROMPT_MESSAGE_STARTS_HEAD", r.head_message_starts) catch r.head_message_starts;
    return out;
}

/// Earliest starts, then latest starts within the total cap, under `history` and apart from `from` and the marks.
pub fn cuts(a: Allocator, r: pc.Rules, prompt_len: usize, history: u32, from: u32, messages: []const u32, marks: []const u32) ![]u32 {
    return cutsExcluding(a, r, prompt_len, history, from, messages, marks, 0);
}

/// Like `cuts`, skipping an uneconomical boundary deferred by the anchor planner (`excluded == 0`: none).
fn cutsExcluding(a: Allocator, r: pc.Rules, prompt_len: usize, history: u32, from: u32, messages: []const u32, marks: []const u32, excluded: u32) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    const head_cap = @min(r.head_message_starts, r.message_starts);
    if (head_cap > 0) for (messages) |at| {
        if (out.items.len >= head_cap) break;
        if (excluded > 0 and at == excluded) continue;
        if (!eligible(r, prompt_len, history, from, at, marks)) continue;
        const near = for (marks) |m| {
            if (m == at) break true;
        } else for (out.items) |m| {
            if (m == at or @max(m, at) - @min(m, at) < r.min_gap) break true;
        } else false;
        if (!near) try out.append(a, at);
    };
    const head_len = out.items.len;
    var i = messages.len;
    while (i > 0 and out.items.len < @as(usize, r.message_starts)) {
        i -= 1;
        const at = messages[i];
        if (at <= from or at - from < r.min_gap) break; // ascending starts: every earlier one is nearer still
        if (excluded > 0 and at == excluded) continue;
        if (!eligible(r, prompt_len, history, from, at, marks)) continue;
        const near = for (marks) |m| {
            if (head_cap > 0 and m == at) break true;
        } else for (out.items) |m| {
            if ((head_cap > 0 and m == at) or @max(m, at) - @min(m, at) < r.min_gap) break true;
        } else false;
        if (!near) try out.append(a, at);
    }
    std.mem.reverse(u32, out.items[head_len..]);
    return out.toOwnedSlice(a);
}

/// The latest eligible message start before `before` that fits `room` bytes.
fn earlier(
    s: *const pc.Store,
    prompt_len: usize,
    history: u32,
    from: u32,
    starts: []const u32,
    required: []const u32,
    before: u32,
    room: u64,
) ?u32 {
    var i = s.message_starts.len;
    while (i > 0) {
        i -= 1;
        const at = s.message_starts[i];
        if (at >= before) continue;
        if (s.deferred_anchor_at > 0 and at == s.deferred_anchor_at) continue;
        if (at == 0 or at <= from or at - from < s.rules.min_gap) break;
        if (i + 1 < s.message_starts.len and s.message_starts[i + 1] == at) continue;
        if (!eligible(s.rules, prompt_len, history, from, at, required)) continue;
        if (!s.usable(at, starts)) continue;
        if (std.mem.indexOfScalar(u32, required, at) != null) continue;
        const bytes = s.family.vtable.bytes(s.family.ptr, at);
        if (bytes > 0 and bytes <= room) return at;
    }
    return null;
}

/// The rewind state sits at its message's start, role header included, so a replaced last message resumes there too.
pub fn rewind(s: *const pc.Store, rewind_len: u32) u32 {
    if (s.rules.message_starts == 0 or rewind_len == 0) return rewind_len;
    var i = s.message_starts.len;
    while (i > 0) {
        i -= 1;
        const at = s.message_starts[i];
        if (at > rewind_len) continue;
        return if (rewind_len - at < s.rules.min_gap) at else rewind_len;
    }
    return rewind_len;
}

/// Append the starts that fit in room only redundant states hold: they never displace another conversation's state.
pub fn add(
    s: *pc.Store,
    a: Allocator,
    prompt: []const u32,
    born: u32,
    from: u32,
    history: u32,
    starts: []const u32,
    spans: []const modes.Span,
    marks: []const u32,
    endpoint: u32,
    endpoint_bytes: u64,
    restored: ?*pc.Entry,
) ![]const u32 {
    if (s.rules.message_starts == 0 or s.hold or s.message_starts.len == 0) return marks;
    if (endpoint_bytes > 0 and endpoint_bytes > s.budget) return marks;
    var rules_for_starts = s.rules;
    if (s.anchor_used_msg_slot) rules_for_starts.message_starts -|= 1;
    if (rules_for_starts.message_starts == 0) return marks;
    const candidates = try cutsExcluding(a, rules_for_starts, prompt.len, history, from, s.message_starts, marks, s.deferred_anchor_at);
    defer a.free(candidates);
    if (candidates.len == 0) return marks;
    var required: std.ArrayList(u32) = .empty;
    defer required.deinit(a);
    try required.appendSlice(a, marks);
    for ([_]u32{ if (endpoint_bytes > 0) endpoint else 0, s.active_rewind_at }) |p| {
        if (p > 0 and std.mem.indexOfScalar(u32, required.items, p) == null) try required.append(a, p);
    }
    var used: u64 = 0;
    var slots: usize = required.items.len;
    for (required.items) |p| used +|= s.family.vtable.bytes(s.family.ptr, p);
    const required_bytes = used;
    for (s.entries.items) |e| {
        if (e.expired) continue;
        const required_ = for (required.items) |p| {
            if (interior.same(s, e, prompt, p, s.rules.lookahead, spans)) break true;
        } else false;
        if (required_) continue; // charged above at its new size
        const protected = if (s.reservation_guard) |g| g.protects(s, e) else false;
        if (e.borrowers == 0 and e != restored and !protected and policy.redundant(s, e, prompt, born)) continue;
        used +|= e.bytes;
        slots +|= 1;
    }
    // A family without trim owns its spare storage until it reuses it; conservative admission leaves it charged.
    if (s.family.vtable.trim == null) used +|= s.spare();
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, marks);
    var i = candidates.len; // the latest first: an edit near the end is the likelier one
    while (i > 0) {
        i -= 1;
        const at = candidates[i];
        if (slots >= s.most) break;
        if (!s.usable(at, starts)) continue;
        const bytes = s.family.vtable.bytes(s.family.ptr, at);
        if (used > s.budget or bytes > s.budget - used) continue;
        try out.append(a, at);
        used +|= bytes;
        slots +|= 1;
    }
    if (out.items.len == marks.len) {
        if (s.rules.planned or s.rules.chunk_marks or s.rules.lookahead != 0 or
            s.rules.message_starts == 0 or candidates.len != @as(usize, s.rules.message_starts) or
            endpoint_bytes == 0 or endpoint != history or std.mem.indexOfScalar(u32, marks, endpoint) == null) return marks;
        const promised_bytes: u64 = if (s.reservation_guard) |g| g.promised.bytes else 0;
        const promised_slots: usize = if (s.reservation_guard) |g| g.promised.slots else 0;
        if (s.most -| s.entries.items.len -| promised_slots <= required.items.len) return marks;
        const room = @min(s.budget -| used, s.room() -| promised_bytes -| required_bytes);
        if (room == 0) return marks;
        const at = earlier(s, prompt.len, history, from, starts, required.items, candidates[0], room) orelse return marks;
        try out.append(a, at);
    }
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
    const kept = try out.toOwnedSlice(a);
    a.free(marks);
    return kept;
}
