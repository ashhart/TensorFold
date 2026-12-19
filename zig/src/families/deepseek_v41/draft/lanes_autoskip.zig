//! Observe completed draft windows and measured commits for the autoskip policy.
const std = @import("std");
const ln = @import("lanes.zig");
const iface = @import("iface.zig");
const be = @import("lanes").backend;
const core = @import("lanes");
const siblings = @import("lanes_siblings.zig");

fn replyLeft(left: i64) u32 {
    return if (left > 0) @intCast(@min(left, @as(i64, std.math.maxInt(u32)))) else 0;
}

/// A lone measured commit (the trimmed lane engine): the timing includes the verified window.
pub fn observeCommit(x: *ln.Lanes, c: core.trim.Commit) void {
    if (x.autoskip != 1 or !c.alone) return;
    if (!c.drafted and c.rows != 1) return; // a copied window is neither a draft probe nor a plain round
    const st = x.state(c.stream) orelse return;
    _ = st.autoskip.observe(x.autoskip, 1, c.rows, @intCast(c.path.len - 1), &x.policy.depth.costs, c.ms, replyLeft(c.stream.budgetLeft()));
}

/// The lane-alloc fallback: no trim commit, so the verified window's host time is the measured round.
pub fn observe(x: *ln.Lanes, windows: []const be.Window, segs: []const iface.Segment, choices: []const []u32, ms: f64) !void {
    if (x.autoskip != 1 or x.autoskip_measured or windows.len != 1) return;
    for (windows, segs, choices) |w, g, c| {
        const st = x.state(w.stream) orelse return error.UnknownStream;
        const drafted = ln.Lanes.dsparkRound(st, w, g.parents) or ln.Lanes.dsparkTreeRound(st, w, g.parents);
        if (!drafted and g.tokens.len != 1) continue;
        var acc: u32 = 0;
        if (drafted) {
            if (g.parents) |ps| {
                var path: [@import("spec.zig").max_path]u32 = undefined;
                acc = @intCast(siblings.treeWinPath(g.tokens, ps, c, &path).len - 1);
            } else {
                while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == c[acc]) acc += 1;
            }
        }
        _ = st.autoskip.observe(x.autoskip, windows.len, g.tokens.len, acc, &x.policy.depth.costs, ms, replyLeft(w.stream.budgetLeft()));
    }
}
