//! GLM's shared verify windows, kept beside Engine to keep cuda_engine.zig bounded.
const fw = @import("cuda_forward.zig");
const window_graph = @import("cuda_window_graph.zig");
const sampler = @import("cuda_sampler.zig");
const engine = @import("cuda_engine.zig");
const Engine = engine.Engine;
const Part = engine.Part;
const max_shared = engine.max_shared;
const shared_rows = engine.shared_rows;

/// Logged once: the first shared window TF_GLM_INDEX_SHARE put in another order.
var reordered_said = false;

/// Several streams' windows in one forward (TF_GLM_INDEX_SHARE: in their page lists' order), each part's draws its own.
pub fn verifyShared(e: *Engine, parts: []const Part) !void {
    try @import("cuda_kv_ranks.zig").refuseShared(&e.c);
    const b = if (e.bs) |*x| x else return error.NoSharedWindows;
    if (e.local.len > 0) return error.SharesOneRankEach;
    if (parts.len == 0 or parts.len > max_shared) return error.WindowTooWide;
    var own: [max_shared]fw.Seg = undefined; // each part's sequence and rows, in the parts' order
    var pages: [max_shared][]const u32 = undefined;
    var rules: [max_shared]?sampler.Rule = @splat(null);
    var rows: usize = 0;
    var processed = false;
    for (parts, 0..) |p, i| {
        if (p.ids.len == 0 or p.ids.len > fw.window_rows or rows + p.ids.len > shared_rows) return error.WindowTooWide;
        for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
        try e.bind(p.slot);
        if (e.cur.st.pos == 0) @import("cuda_snapshots.zig").copyOut(e, p.slot, null);
        own[i] = .{ .st = &e.cur.st, .row0 = 0, .rows = p.ids.len, .image_slot = p.slot };
        pages[i] = e.cur.st.pages;
        if (!e.structured) {
            if (e.cur.sampling) |r| rules[i] = sampler.rule(r);
            if (try e.processor(p.ids.len, e.cur.st.pos + 1) != null) processed = true;
        }
        rows += p.ids.len;
    }
    var order: [max_shared]usize = undefined;
    for (order[0..parts.len], 0..) |*o, i| o.* = i;
    if (e.settings.index_share) @import("cuda_index_share.zig").byPrefix(pages[0..parts.len], order[0..parts.len]);
    var segs: [max_shared]fw.Seg = undefined;
    var slots: [max_shared]u32 = undefined;
    var ids: [shared_rows]u32 = undefined;
    var sampled: sampler.RowRules = .{};
    rows = 0;
    for (order[0..parts.len], 0..) |i, k| {
        if (i != k and !reordered_said) {
            reordered_said = true;
            @import("std").log.info("glm: TF_GLM_INDEX_SHARE put a shared window's streams in their page lists' order", .{});
        }
        own[i].row0 = rows;
        segs[k] = own[i];
        slots[k] = parts[i].slot;
        @memcpy(ids[rows..][0..parts[i].ids.len], parts[i].ids);
        if (rules[i]) |r| sampled.append(parts[i].ids.len, own[i].st.pos + 1, r);
        rows += parts[i].ids.len;
    }
    var one: [1]fw.Rank = .{.{ .w = &e.w, .st = segs[0].st, .b = b, .segs = segs[0..parts.len] }};
    const f: fw.Forward = .{ .d = e.d, .m = &e.m, .stream = e.stream, .ranks = &one, .exchange = e.exchange(), .pieces = null, .split = e.settings.split, .ring = e.settings.ring, .bi = e.settings.bi, .kda_wide = e.settings.kda_wide, .index_share = e.settings.index_share, .taps = if (e.drafter) |dr| dr.taps(false) else null, .shared_side = if (e.shared_side) |*side| side else null, .l2pf = if (e.l2pf) |*p| p else null };
    try window_graph.windows(e, &f, @ptrCast(ids[0..rows]), slots[0..parts.len]);
    if (e.drafter) |dr| for (parts, own[0..parts.len], 0..) |p, g, i| try dr.noteVerify(p.slot, g.row0, g.rows, g.st.pos, i == 0);
    var picks: [shared_rows]u32 = undefined;
    const shared = sampled.len == rows and !processed;
    if (shared) try sampler.drawShared(e, b.logits, &sampled, &picks);
    for (parts, own[0..parts.len]) |p, g| {
        try e.bind(p.slot);
        e.cur.rows_at = b.fnormed + g.row0 * e.c.hidden * 2;
        if (shared) {
            @memcpy(p.out[0..g.rows], picks[g.row0..][0..g.rows]);
        } else {
            try e.draw(b.logits + g.row0 * e.share.vocab.len() * 2, g.rows, g.st.pos + 1, p.bits, p.out);
        }
    }
    @import("cuda_prefill_trace.zig").poll(e.prefill_trace);
}
