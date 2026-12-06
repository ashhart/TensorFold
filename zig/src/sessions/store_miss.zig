//! The `find` miss account (#3686): the reason names, the remembered removals, and the diagnosis.

const std = @import("std");
const prefix = @import("prefix.zig");
const Digest = prefix.Digest;
const store_mod = @import("store.zig");
const Store = store_mod.Store;

/// Why a `find` resumed no further (#3686); the reply maps the names onto the shared prompt-cache reasons.
pub const Reason = enum {
    none, // resumed as deep as any stored or removed path shares
    cold, // nothing stored shares the prompt
    prompt_changed, // a stored path shares `shared` tokens, then the prompt parts from it
    ends_inside, // a kept entry holds the whole prompt: a resume must leave a row to compute
    between_marks, // the prompt extends a kept entry but nothing was kept between its end and `shared`
    evicted, // the deeper entry was removed for room (RAM or the NVMe budget)
    expired, // the deeper entry's restore failed earlier and it was dropped (or its file could not be read)
    not_kept, // the deeper entry was never kept on its own: a newer entry covered it
};

/// A removed entry's identity; a later lookup recomputes its key over the prompt to name it.
pub const Gone = struct { pos: u64 = 0, key: Digest = @splat(0), reason: Reason = .none };

/// The last `find`'s account: `shared` the deepest stored-or-removed shared prefix, `resumed` the hit's pos.
pub const Miss = struct { reason: Reason = .none, shared: u32 = 0, resumed: u32 = 0 };

/// An entry's removal on record, keyed so a later prompt can recompute it; same entry renames.
pub fn note(s: *Store, pos: u64, key: Digest, reason: Reason) void {
    for (&s.removed) |*g| if (g.pos == pos and std.mem.eql(u8, &g.key, &key)) {
        g.reason = reason;
        return;
    };
    s.removed[s.removed_next] = .{ .pos = pos, .key = key, .reason = reason };
    s.removed_next = @intCast((@as(usize, s.removed_next) + 1) % s.removed.len);
}

/// The deepest recorded removal that still prefixes `prompt` past `shared` (its key recomputed over it).
fn goneMatch(s: *const Store, tag: u32, prompt: []const i32, d: []const Digest, shared: u32) ?Gone {
    var best: ?Gone = null;
    for (s.removed) |g| {
        if (g.pos == 0 or g.pos > prompt.len or g.pos <= shared or (best != null and g.pos <= best.?.pos)) continue;
        const full: usize = @intCast(g.pos / s.pool.page);
        const node = if (full == 0) prefix.root(tag) else d[full - 1];
        const key = prefix.entryKey(node, g.pos, prompt[full * s.pool.page .. @intCast(g.pos)]);
        if (std.mem.eql(u8, &key, &g.key)) best = g;
    }
    return best;
}

/// `find`'s account of the lookup (its `look` result): a removal past `shared` names it, else the path's shape does.
pub fn missOf(s: *Store, tag: u32, prompt: []const i32, d: []const Digest, l: anytype) Miss {
    const resumed: u32 = if (l.best) |id| @intCast(s.index.get(id).pos) else 0;
    var shared = @max(l.shared, resumed);
    if (l.inside) shared = @intCast(prompt.len);
    const g = goneMatch(s, tag, prompt, d, shared);
    if (g) |r| shared = @intCast(@max(shared, r.pos));
    const reason: Reason = if (g) |r|
        r.reason
    else if (l.inside)
        .ends_inside
    else if (l.best == null)
        if (l.shared == 0) .cold else .prompt_changed
    else if (shared > resumed)
        .between_marks
    else
        .none;
    return .{ .reason = reason, .shared = shared, .resumed = resumed };
}
