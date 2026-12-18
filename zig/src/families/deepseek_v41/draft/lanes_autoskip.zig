//! Observe completed draft windows before optional next-pass decisions.
const ln = @import("lanes.zig");
const iface = @import("iface.zig");
const be = @import("lanes").backend;
const siblings = @import("lanes_siblings.zig");

pub fn observe(x: *ln.Lanes, windows: []const be.Window, segs: []const iface.Segment, choices: []const []u32) !void {
    if (x.autoskip != 1 or windows.len != 1) return;
    for (windows, segs, choices) |w, g, c| {
        const st = x.state(w.stream) orelse return error.UnknownStream;
        if (!ln.Lanes.dsparkRound(st, w, g.parents) and !ln.Lanes.dsparkTreeRound(st, w, g.parents)) continue;
        var acc: u32 = 0;
        if (g.parents) |ps| {
            var path: [@import("spec.zig").max_path]u32 = undefined;
            acc = @intCast(siblings.treeWinPath(g.tokens, ps, c, &path).len - 1);
        } else {
            while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == c[acc]) acc += 1;
        }
        _ = st.autoskip.observe(x.autoskip, windows.len, g.tokens.len, acc, &x.policy.depth.costs);
    }
}
