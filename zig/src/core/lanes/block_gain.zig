//! Whether a lone stream's blocks pay (Model.lone_chances): what their landed drafts saved less what they took.
const depth = @import("depth.zig");
const price = @import("window_price.zig");
const win = @import("windows.zig");

/// A mean over a stream's blocks at the load's prices, not a clock's: one load drafts a reply the same way each time.
pub const Gain = struct { ms: f64 = 0, blocks: f64 = 0 };

/// The whole block while blocks pay, the first one too; then none but a probe after each growing run of plain rounds.
pub fn ask(r: *const depth.Rule, st: *depth.State, most: i64) i64 {
    const pays = st.gain.blocks == 0 or st.gain.ms > 0;
    if (pays) st.plain, st.wait = .{ 0, r.k.depth_probe_every };
    return if (pays or r.probePlain(st)) most else 0;
}

/// A round that held a block, `path` of its `rows` kept: only the block's own rows teach its chances and its gain.
pub fn observe(e: anytype, s: anytype, plan: win.Plan, rows: usize, path: usize, may_reject: bool) !void {
    const own = @import("window_cut.zig").ownRows(plan, rows);
    price.selected(e, s, own - 1, e.cfg.verifyCosts(1)); // a grammar may have cut the drafts that were priced
    price.observe(e, s, own - 1, @min(own, path) -| 1, may_reject);
    try landed(&e.rule, win.who(s), own, path);
}

/// `path` of a block's `own` rows kept; no row of its own took the block's time all the same.
pub fn landed(r: *depth.Rule, who: depth.Who, own: usize, path: usize) !void {
    const plain = r.family_costs.get(1) orelse return;
    const round = r.family_costs.get(@intCast(own)) orelse return;
    _ = try r.rates(who);
    const g = &who.state.*.?.gain;
    const ms = @as(f64, @floatFromInt(@min(own, path))) * plain - round - r.draftHeadMs(r.most_drafts);
    if (g.ms <= 0 and ms > 0) g.blocks = 0; // a probe that paid starts the mean over
    g.blocks += 1;
    g.ms += (ms - g.ms) * @max(1 / g.blocks, r.k.gain_rate);
}
