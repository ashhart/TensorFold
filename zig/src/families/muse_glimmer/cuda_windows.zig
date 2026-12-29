//! A verify's windows checked against their lanes, the engine and the round, before any lane changes.
const lanes = @import("lanes");
const tree_mod = @import("cuda_tree.zig");
const be = lanes.backend;

/// The round's rows, every lane with room for its own; an error leaves the lanes as they were.
pub fn check(x: anytype, windows: []const be.Window, out: []const be.Verified, most: usize) !usize {
    if (windows.len != out.len) return error.BadWindow;
    const e = x.engine;
    const mixes = windows.len == 1 or x.sharesTrees();
    var total: usize = 0;
    for (windows, out, 0..) |w, o, i| {
        if (w.held != 0 and e.drafter == null) return error.NoHeldDrafts;
        if (w.parents != null and !mixes) return error.ChainsOnly;
        const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
        for (windows[0..i]) |before| if (before.stream == w.stream) return error.BadChain;
        const n = w.rows();
        if (w.held > l.held_count) return error.BadWindow;
        if (n > x.windowCap()) return error.WindowTooWide;
        if (w.positions.len != n or o.sampled.len < n or o.drafts.len < n - 1) return error.BadWindow;
        if (w.parents) |parents| {
            if (!e.takesTrees() or parents.len != n) return error.BadWindow;
            var rope: [tree_mod.max_tree_rows]i64 = undefined;
            var masks: [tree_mod.max_tree_rows]u16 = undefined;
            try tree_mod.buildTreeMeta(l.len, parents, &rope, &masks);
            for (w.positions, rope[0..n]) |pos, at| if (pos != @as(u64, @intCast(at)) + 1) return error.PositionMismatch;
        } else for (w.positions, l.len + 1..) |pos, at| if (pos != at) return error.PositionMismatch;
        if (l.len + n > e.kv.plan.context) return error.PastContext;
        if (w.pending >= e.w.config.vocab) return error.InvalidConfig;
        for ([_][]const u32{ l.held[0..w.held], w.tokens }) |ids| for (ids) |id| if (id >= e.w.config.vocab) return error.InvalidConfig;
        try l.rows.ensureTotalCapacity(x.gpa, n);
        total += n;
    }
    if (total > most) return error.RoundTooWide;
    if (total > e.max_logit_rows) return error.BadWindow;
    return total;
}
