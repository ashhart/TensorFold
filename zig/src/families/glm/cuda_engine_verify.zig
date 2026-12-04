//! GLM's shared verify windows, kept beside Engine to keep cuda_engine.zig bounded.
const fw = @import("cuda_forward.zig");
const window_graph = @import("cuda_window_graph.zig");
const sampler = @import("cuda_sampler.zig");
const engine = @import("cuda_engine.zig");
const Engine = engine.Engine;
const Part = engine.Part;
const max_shared = engine.max_shared;
const shared_rows = engine.shared_rows;

/// Several streams' windows in one forward: shared row ops, per-part attention and KDA.
pub fn verifyShared(e: *Engine, parts: []const Part) !void {
    const b = if (e.bs) |*x| x else return error.NoSharedWindows;
    if (e.local.len > 0) return error.SharesOneRankEach;
    if (parts.len == 0 or parts.len > max_shared) return error.WindowTooWide;
    var segs: [max_shared]fw.Seg = undefined;
    var slots: [max_shared]u32 = undefined;
    var ids: [shared_rows]u32 = undefined;
    var rows: usize = 0;
    var sampled: sampler.RowRules = .{};
    var processed = false;
    for (parts, 0..) |p, i| {
        if (p.ids.len == 0 or p.ids.len > fw.window_rows or rows + p.ids.len > shared_rows) return error.WindowTooWide;
        for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
        try e.bind(p.slot);
        segs[i] = .{ .st = &e.cur.st, .row0 = rows, .rows = p.ids.len };
        slots[i] = p.slot;
        @memcpy(ids[rows..][0..p.ids.len], p.ids);
        if (!e.structured) {
            if (e.cur.sampling) |r| sampled.append(p.ids.len, e.cur.st.pos + 1, sampler.rule(r));
            if (try e.processor(p.ids.len, e.cur.st.pos + 1) != null) processed = true;
        }
        rows += p.ids.len;
    }
    var one: [1]fw.Rank = .{.{ .w = &e.w, .st = segs[0].st, .b = b, .segs = segs[0..parts.len] }};
    const f: fw.Forward = .{ .d = e.d, .m = &e.m, .stream = e.stream, .ranks = &one, .exchange = e.exchange(), .pieces = null, .split = e.settings.split, .ring = e.settings.ring, .bi = e.settings.bi, .kda_wide = e.settings.kda_wide, .taps = if (e.drafter) |dr| dr.taps(false) else null, .shared_side = if (e.shared_side) |*side| side else null, .l2pf = if (e.l2pf) |*p| p else null };
    try window_graph.windows(e, &f, @ptrCast(ids[0..rows]), slots[0..parts.len]);
    if (e.drafter) |dr| for (parts, segs[0..parts.len], 0..) |p, g, i| try dr.noteVerify(p.slot, g.row0, g.rows, g.st.pos, i == 0);
    var picks: [shared_rows]u32 = undefined;
    const shared = sampled.len == rows and !processed;
    if (shared) try sampler.drawShared(e, b.logits, &sampled, &picks);
    for (parts, segs[0..parts.len]) |p, g| {
        try e.bind(p.slot);
        e.cur.rows_at = b.fnormed + g.row0 * e.c.hidden * 2;
        if (shared) {
            @memcpy(p.out[0..g.rows], picks[g.row0..][0..g.rows]);
        } else {
            try e.draw(b.logits + g.row0 * e.share.vocab.len() * 2, g.rows, g.st.pos + 1, p.bits, p.out);
        }
    }
}
