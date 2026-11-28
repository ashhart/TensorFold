//! POST /v1/imprint/forget on the engine thread: a conversation's own kept states leave RAM and disk; shared ones stay.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const rows = pc.rows;
const ask = @import("rows_ask.zig");
const images = @import("cache_images.zig");

/// The named conversation: its cache words as the host's lookups key them (a framed image request's first word apart).
const Named = struct {
    key: []const u32,
    frame: ?u32 = null, // a framed family's first word for this image request, which its states carry for key[0]

    /// On the conversation's path: a prefix of its prompt, or past it (a later turn's).
    fn related(n: Named, t: []const u32) bool {
        return n.with(t, n.key[0], false) or (if (n.frame) |w| n.with(t, w, false) else false);
    }

    /// At or below the named prompt: a state that prompt itself resumes from.
    fn below(n: Named, t: []const u32) bool {
        return n.with(t, n.key[0], true) or (if (n.frame) |w| n.with(t, w, true) else false);
    }

    fn with(n: Named, t: []const u32, first: u32, inside: bool) bool {
        const m = @min(t.len, n.key.len);
        if (m == 0 or (inside and t.len > n.key.len) or t[0] != first) return false;
        return std.mem.eql(u32, t[1..m], n.key[1..m]);
    }
};

/// A later framed request has a new first word and frame; its earlier words still name the path.
fn continued(n: Named, e: *const pc.Entry) bool {
    if (n.related(e.tokens)) return true;
    return e.image_frame != 0 and e.tokens[0] & 0x8000_0000 != 0 and n.with(e.tokens, e.tokens[0], false);
}

fn selected(s: *const pc.Store, n: Named, e: *const pc.Entry) bool {
    if (!continued(n, e)) return false;
    if (e.tokens.len > n.key.len) return images.continues(s, e, @intCast(n.key.len));
    if ((s.image_query == null or s.image_query.?.len == 0) and s.image_frame == 0 and e.image_frame != 0)
        return images.continues(s, e, @intCast(e.tokens.len));
    return images.matches(s, e);
}

/// The conversation keyed by `a.prompt` dropped: each of its states no other conversation builds on, then its answer.
pub fn drop(a: *ask.Ask, s: *pc.Store, keys: ask.Keys) void {
    const frame: u32 = if (keys.frame) |f| (if (a.images.len > 0) f(a.images) else 0) else 0;
    defer resumes(a, s, keys, frame);
    if (a.prompt.len == 0) return;
    const n: Named = .{ .key = a.prompt, .frame = if (frame != 0) pc.framed(a.prompt[0], frame) else null };
    s.image_query = a.images;
    s.image_frame = frame;
    defer {
        s.image_query = null;
        s.image_frame = 0;
    }
    const r = s.disk;
    if (r) |d| settle(d); // every save lands and is indexed before any state is selected
    for (s.entries.items) |e| if (!e.expired and e.salt == a.salt and selected(s, n, e)) {
        const target: Target = .{ .tokens = e.tokens, .salt = e.salt, .frame = e.image_frame, .images = e.images };
        if (stays(s, n, target, e.shared)) {
            a.shared += 1;
            continue;
        }
        e.expired = true; // expired first: nothing is staged for disk on its way out, and a queued save of it goes
        a.dropped += 1;
        a.ram_freed += e.bytes;
    };
    s.collectExpired(); // no request is in flight, so nothing borrows them
    const d = r orelse return;
    if (a.salt != null) return; // disk states carry no exact salt with which to disambiguate another tenant
    const held = d.held();
    var i = d.states.items.len;
    while (i > 0) {
        i -= 1;
        const st = d.states.items[i];
        if (!n.related(st.tokens)) continue;
        const target: Target = .{ .tokens = st.tokens, .salt = null };
        if (stays(s, n, target, st.shared)) {
            a.shared += 1;
            continue;
        }
        if (d.fetch) |f| f.forget(st.name); // its read ahead goes with it
        d.remove(i); // the index's own name in the store's folder, and the blocks no other state names
        a.disk_dropped += 1;
    }
    a.freed = held -| d.held();
}

const Target = struct {
    tokens: []const u32,
    salt: ?u64,
    frame: u32 = 0,
    images: []const images.Identity = &.{},
};

/// Whether a state of the conversation stays: past the named prompt only a shared cut; below it, one another uses.
fn stays(s: *const pc.Store, n: Named, target: Target, flagged: bool) bool {
    if (flagged) return true;
    if (!n.below(target.tokens)) return false;
    for (s.entries.items) |e| if (!e.expired and prefixOf(target.tokens, e.tokens) and
        compatible(target, e) and others(n, e)) return true;
    // Disk states have no salt, frame or image identity; they are evidence only for a target with the same absence.
    if (target.salt != null or target.frame != 0 or target.images.len != 0 or !images.diskSafe(target.tokens)) return false;
    const d = s.disk orelse return false;
    for (d.states.items) |st| if (prefixOf(target.tokens, st.tokens) and (st.shared or !n.related(st.tokens))) return true;
    return false;
}

/// A dependent can resume through this exact target: tenant, frame and stored images agree through their common prefix.
fn compatible(target: Target, e: *const pc.Entry) bool {
    if (target.salt != e.salt or target.frame != e.image_frame or e.images.len < target.images.len) return false;
    for (target.images, 0..) |image, i| if (!std.meta.eql(image, e.images[i])) return false;
    return e.images.len == target.images.len or e.images[target.images.len].at >= target.tokens.len;
}

/// A RAM state other conversations use: theirs, a shared cut, or below the prompt a branch point (policy.own's rule).
fn others(n: Named, e: *const pc.Entry) bool {
    return e.shared or !continued(n, e) or (n.below(e.tokens) and e.branched);
}

fn prefixOf(p: []const u32, t: []const u32) bool {
    return p.len <= t.len and std.mem.eql(u32, t[0..p.len], p);
}

/// All outstanding writes publish before targeted selection; no unrelated job is fenced.
fn settle(d: *rows.Rows) void {
    while (rows.write.pending(d)) {
        if (rows.write.ready(d)) {
            _ = rows.write.step(d);
        } else {
            rows.write.reap(d);
            rows.write.io.nap();
        }
    }
}

/// Where the conversation's next request would now resume, keyed as the host's lookups key it.
fn resumes(a: *ask.Ask, s: *pc.Store, keys: ask.Keys, frame: u32) void {
    const starts: []const u32 = if (keys.starts) a.starts else &.{};
    const spans: []const [2]u32 = if (keys.spans) a.spans else &.{};
    const own: ?[]u32 = if (frame != 0 and a.prompt.len > 0) s.gpa.dupe(u32, a.prompt) catch null else null;
    defer if (own) |k| s.gpa.free(k);
    if (own) |k| k[0] = pc.framed(k[0], frame);
    s.image_query = a.images;
    s.image_frame = frame;
    defer {
        s.image_query = null;
        s.image_frame = 0;
    }
    const previous_salt = s.salt;
    s.salt = a.salt;
    defer s.salt = previous_salt;
    a.out = rows.read.resumable(s, own orelse a.prompt, starts, spans);
}
