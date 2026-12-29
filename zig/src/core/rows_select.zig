//! Select a compatible disk restore by feasible memory and estimated time saved over the RAM prefix.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const rows = @import("rows_store.zig");
const policy = @import("prompt_cache_policy.zig");

pub const Choice = struct {
    disk: ?usize = null,
    restore: ?usize = null,
    read_seconds: f64 = 0,
};

pub fn choose(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, have: ?*pc.Entry) Choice {
    return chooseFor(s, prompt, starts, spans, have, s.draft_query);
}

pub fn chooseFor(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, have: ?*pc.Entry, drafted: bool) Choice {
    return chooseAt(s, prompt, starts, spans, have, null, drafted);
}

/// A refused disk restore gets only the next-longest compatible, affordable state strictly below it.
pub fn shorter(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, have: ?*pc.Entry, before: u32) Choice {
    return chooseAt(s, prompt, starts, spans, have, before, s.draft_query);
}

pub fn shorterFor(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, have: ?*pc.Entry, before: u32, drafted: bool) Choice {
    return chooseAt(s, prompt, starts, spans, have, before, drafted);
}

fn chooseAt(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, have: ?*pc.Entry, before: ?u32, drafted: bool) Choice {
    const r = s.disk orelse return .{};
    const room = capacity(s, r, prompt, have) orelse return .{};
    const from = if (have) |e| e.at else 0;
    var out: Choice = .{};
    var best_saved: f64 = 0;
    for (r.states.items, 0..) |*state, i| {
        if (before) |at| if (state.at >= at) continue;
        if (!s.diskDraftCompatibleFor(state.at, drafted)) continue;
        if (r.blankBytes(state.at) > room) continue;
        if (!r.matches(state, prompt, starts, spans)) continue;
        if (out.disk == null or state.at > r.states.items[out.disk.?].at) out.disk = i;
        if (state.at <= from) continue;
        if (before != null) {
            if (out.restore == null or state.at > r.states.items[out.restore.?].at) out.restore = i;
            continue;
        }
        if (savedSeconds(r, i, from)) |saved| {
            if (!(saved > 0)) continue;
            if (out.restore != null and (saved < best_saved or
                (saved == best_saved and state.at <= r.states.items[out.restore.?].at))) continue;
            best_saved = saved;
        } else if (out.restore != null and state.at <= r.states.items[out.restore.?].at) continue;
        out.restore = i;
        out.read_seconds = readSeconds(r, i) orelse 0;
    }
    if (out.restore) |i| {
        out.disk = i;
        out.read_seconds = readSeconds(r, i) orelse 0;
    }
    return out;
}

fn capacity(s: *const pc.Store, r: *const rows.Rows, prompt: []const u32, have: ?*pc.Entry) ?u64 {
    var reclaimable: u64 = 0;
    var protected: usize = 0;
    const f = s.family.vtable;
    const spare_only = f.spare != null and f.trim == null and f.reuses == null;
    const fenced = if (!r.stopped and !r.sync_writes) r.sliced.active else null;
    const eviction: Eviction = .{ .store = s, .prompt = prompt, .have = have, .fenced = if (fenced) |act| act.entry else null };
    for (s.entries.items) |e| {
        if (!eviction.allows(e)) {
            protected += 1;
        } else if (!spare_only or !heldByProtected(eviction, e)) {
            reclaimable +|= e.bytes;
        }
    }
    const promised: @import("prompt_cache_reserve.zig").Room = if (s.reservation_guard) |g| g.promised else .{};
    if (protected +| promised.slots >= s.most) return null;
    // a pool that reuses spare storage without trimming it (GLM's snapshot pages): a read takes spare or evicted pages
    if (f.reuses != null and f.trim == null) return (s.spare() +| reclaimable) -| promised.bytes;
    const fixed = (s.held -| reclaimable) +| promised.bytes +| if (f.trim == null) s.spare() else 0;
    if (fixed > s.budget) return null;
    return s.budget - fixed;
}

const Eviction = struct {
    store: *const pc.Store,
    prompt: []const u32,
    have: ?*pc.Entry,
    fenced: ?*pc.Entry,

    fn allows(eviction: Eviction, e: *const pc.Entry) bool {
        const s = eviction.store;
        if (e == eviction.have or e.borrowers != 0) return false;
        // The restore's existing spill fence can release a sliced gather's one pin.
        if (e.spill_pins != 0 and !(e == eviction.fenced and e.spill_pins == 1)) return false;
        if (s.reservation_guard) |g| if (g.protects(s, e)) return false;
        return !s.keep_others or policy.own(e, eviction.have, eviction.prompt);
    }
};

/// Scan protected entries for prefix matches, conservatively counting separately backed matches as held.
fn heldByProtected(eviction: Eviction, e: *const pc.Entry) bool {
    for (eviction.store.entries.items) |p| {
        if (p == e or eviction.allows(p)) continue;
        if (p.at > e.at and p.tokens.len >= e.at and e.tokens.len >= e.at and std.mem.eql(u32, p.tokens[0..e.at], e.tokens[0..e.at])) return true;
    }
    return false;
}

pub fn knownRate(value: f64) bool {
    return std.math.isFinite(value) and value > 0;
}

pub fn readSeconds(r: *const rows.Rows, i: usize) ?f64 {
    if (!knownRate(r.read_rate)) return null;
    const state = r.states.items[i];
    const seconds = @as(f64, @floatFromInt(state.own +| state.rows)) / r.read_rate;
    return if (std.math.isFinite(seconds)) seconds else null;
}

pub fn savedSeconds(r: *const rows.Rows, i: usize, from: u32) ?f64 {
    if (!knownRate(r.prefill_rate) or !knownRate(r.read_rate)) return null;
    const read = readSeconds(r, i) orelse return -std.math.inf(f64);
    const prefill = @as(f64, @floatFromInt(r.states.items[i].at -| from)) / r.prefill_rate;
    return if (std.math.isFinite(prefill)) prefill - read else -std.math.inf(f64);
}

test {
    _ = @import("rows_select_test.zig");
}
