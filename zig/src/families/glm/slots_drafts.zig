//! A sampled stream's keyed draft rules, kept beside Slots to keep slots.zig bounded.
const fwd = @import("forward.zig");
const draw_rule = @import("draw_rule.zig");
const lanes = @import("lanes");
const Slots = @import("slots.zig").Slots;
const Draft = @import("slots.zig").Draft;

/// Level `level`'s rules in `order`: a sampled stream's keyed draw at the row its draft fills, else the argmax.
pub fn draftDraws(sl: *const Slots, d: *fwd.Draws, order: []const u32, reqs: []const Draft, level: u32) ?*const fwd.Draws {
    const e = sl.e;
    if (!e.keyed_drafts or e.ep != null) return null;
    var any = false;
    d.n = order.len;
    for (order, d.rules[0..order.len]) |k, *rule| { // the window's row keys: the cache's length + 1 + level
        const r = reqs[k];
        const p = r.sampling orelse lanes.Sampling{ .seed = 0, .temperature = 0 };
        rule.* = if (p.temperature > 0) draw_rule.draftRule(p, sl.length(r.slot) + 1 + level, e.draft_vocab) else draw_rule.Rule.greedy(e.draft_vocab);
        any = any or p.temperature > 0;
    }
    return if (any) d else null;
}
