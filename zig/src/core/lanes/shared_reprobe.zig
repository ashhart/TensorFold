//! Zero-grant shared streams get no verify, so no new acceptance: one at a time, a bounded re-probe with backoff.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const win = @import("windows.zig");
const ctx = @import("ctx_bucket.zig");

/// A stream's zero-grant run and its re-probes, kept with its depth state (dropped with the stream's round state).
pub const Track = struct {
    idle: u64 = 0, // eligible shared rounds since its last feedback or re-probe
    peers: u64 = 0, // the most streams a shared round of this idle run held: the lost-feedback bound's width
    wait: u64 = 0, // rounds the next re-probe waits (0: k.reprobe_after)
    rows: ?u32 = null, // a re-probe's drafts, asked this round and kept at the next verify
    probed: bool = false, // this round's verify holds a re-probe: its observation leaves the wait doubled
    returned: bool = false, // priced grants paid after a re-probe: the engine's spacing starts over
    streak: u64 = 0, // priced verifies in a row since the last zero-grant round
    kept: f64 = 0, // drafts those verifies kept
    priced: f64 = 0, // drafts their prices expected
    requested: u64 = 0, // re-probes asked of the head
    held: u64 = 0, // re-probes the head proposed (a verify found drafts held)
    verified: u64 = 0, // re-probes a verify kept rows of
    landed: bool = false, // a draft of the stream's own head was kept

    /// A verified head draft: feedback. `enough` priced grants in a row that kept what they priced end the backoff.
    pub fn observed(t: *Track, expected: f64, accepted: i64, enough: u64) void {
        t.idle = 0;
        t.peers = 0;
        t.landed = t.landed or accepted > 0;
        if (t.probed) {
            t.probed = false;
            return;
        }
        t.streak += 1;
        t.kept += @floatFromInt(@max(accepted, 0));
        t.priced += expected;
        if (t.wait != 0 and t.streak >= enough and t.kept >= t.priced) {
            t.returned = true;
            t.wait = 0;
        }
    }

    fn broken(t: *Track) void {
        t.streak = 0;
        t.kept = 0;
        t.priced = 0;
    }
};

/// A shared stream with drafts but no grant, verify or (under a confidence floor) fresh hold this long: a bug.
pub const Error = error{SharedFeedbackLost};

/// The most drafts the backend lets this stream hold now (Backend.draft_capacity; else the model's).
fn capacity(e: *Engine, s: *Stream) u32 {
    return if (e.backend.vtable.draft_capacity) |f| f(e.backend.ptr, s) else e.cfg.most_drafts;
}

/// Whether a stream's shared round counts toward its zero-grant run: it could have drafted and was not forced.
fn eligible(e: *Engine, p: win.Plan) bool {
    const s = p.stream;
    return s.drafts and !s.finished and !s.paused and s.force.items.len == 0 and s.draftRoom() > 1 and
        p.kind != .copy and !p.context_copy and e.cfg.most_drafts > 0 and capacity(e, s) > 0 and @import("block_pay.zig").worthwhile(e, s, s.draftRoom());
}

/// After a shared round's budgets: count each eligible head stream's run, ask one re-probe, refuse a lost stream.
pub fn apply(e: *Engine, plans: []const win.Plan, heads: []const usize, budgets: []i64) !void {
    const k = e.rule.k;
    if (plans.len < 2 or !e.cfg.headsAt(plans.len + e.arriving.*) or (e.cfg.plain_streams > 0 and plans.len >= e.cfg.plain_streams)) return;
    // granted depths price their own zero-grant probe (depth.zig grantDepth, hold_price.zig payHolds)
    if (e.cfg.granted_depth) return;
    // a family row policy (Engine.trim) owns every window's rows and never runs keep(): its zero-draft runs are its own
    if (e.trim != null) return;
    // Flash Next's untimed CUDA profile used node chances without shared re-probes.
    if (e.cfg.shared_price_policy == .flashnext_cuda_mtp) return;
    // a paired plain price re-trials drafting once its drafted point goes stale (shared_price.zig)
    if (e.rule.sharedPriceAt(plans.len, ctx.ofPlans(plans), win.anySampled(plans)) != null) return;
    // one re-probe in flight: its rows wait for a verify; a stream that left drafting drops them
    var inflight = false;
    for (plans) |p| if (p.stream.depth) |*st| if (st.reprobe.rows != null) {
        if (eligible(e, p)) inflight = true else st.reprobe.rows = null;
    };
    var pick: ?usize = null;
    var longest: u64 = 0;
    var any = false;
    for (heads, 0..) |i, h| {
        if (!eligible(e, plans[i])) continue;
        _ = try e.rule.rates(win.who(plans[i].stream));
        const t = &plans[i].stream.depth.?.reprobe;
        t.idle += 1;
        t.peers = @max(t.peers, plans.len);
        if (budgets[h] == 0) t.broken(); // a zero grant ends the run of priced verifies
        any = true;
        const wait = if (t.wait == 0) k.reprobe_after else t.wait;
        if (k.reprobe_after == 0 or t.idle < wait or t.idle <= longest) continue;
        pick = h;
        longest = t.idle;
    }
    // one re-probe an engine a spacing, doubled by each until a stream drafts priced again (no block a stream)
    const base = @max(1, k.reprobe_after / 2);
    const cap = @max(k.reprobe_after, k.plain_wait_most);
    for (heads) |i| if (plans[i].stream.depth) |*st| if (st.reprobe.returned) {
        st.reprobe.returned = false;
        e.reprobe_spacing = 0;
    };
    const spacing = if (e.reprobe_spacing == 0) base else e.reprobe_spacing;
    if (any) e.reprobe_clock += 1; // the engine's clock runs on eligible shared rounds only
    if (inflight or (e.reprobe_round > 0 and e.reprobe_clock -| e.reprobe_round < spacing)) pick = null;
    if (pick) |h| {
        e.reprobe_round = e.reprobe_clock;
        e.reprobe_spacing = @min(2 * spacing, cap);
        const s = plans[heads[h]].stream;
        const t = &s.depth.?.reprobe;
        const shared = if (e.cfg.shared_drafts > 0) e.cfg.shared_drafts else e.cfg.most_drafts;
        const chain = if (e.cfg.shared_mtp_cap > 0) e.cfg.shared_mtp_cap else e.cfg.most_drafts;
        const top = @min(s.draftRoom() - 1, @as(i64, @min(e.cfg.most_drafts, shared, chain, capacity(e, s))));
        const rows: u32 = @intCast(@max(1, @min(k.draft_slack, top)));
        // a drafter's own chances price the stream's next holds: its re-probe proposes them whole, verifies `rows`
        budgets[h] = @max(budgets[h], if (e.cfg.node_probabilities) @max(rows, top) else rows);
        t.rows = rows;
        t.requested += 1;
        t.idle = 0;
        t.peers = 0;
        t.wait = @min(2 * (if (t.wait == 0) k.reprobe_after else t.wait), @max(k.reprobe_after, k.plain_wait_most));
    }
    if (k.reprobe_after == 0) return; // re-probes off: no stream is owed one
    // every eligible stream is reached within the widest wait for each peer its idle run saw (a later drop keeps it)
    for (heads) |i| if (eligible(e, plans[i])) if (plans[i].stream.depth) |st| if (st.reprobe.idle > cap + cap * st.reprobe.peers) {
        std.log.warn("lanes: shared stream {s} took no draft feedback for {d} rounds", .{ plans[i].stream.id, st.reprobe.idle });
        return error.SharedFeedbackLost;
    };
}

/// At a shared verify: a held re-probe keeps its rows (those over a confidence floor) while the round has room.
pub fn keep(e: *const Engine, plans: []win.Plan, counts: []u32, probs: []const []const f64) void {
    var total: u64 = 0;
    for (plans, counts) |p, c| total += 1 + (if (p.kind == .forced) p.count() else c);
    const room = @max(plans.len, e.cfg.batch_rows);
    for (plans, counts, probs) |p, *c, chances| {
        const st = &(p.stream.depth orelse continue);
        const t = &st.reprobe;
        const head = p.kind == .head and p.count() > 0;
        // a drafter's own chances (a floor's too) price its rows: a fresh proposal is evidence, verified or not
        if (head and e.cfg.node_probabilities) t.idle = 0;
        const rows = t.rows orelse continue;
        t.rows = null;
        if (!head) continue;
        t.held += 1;
        const want: u32 = @intCast(@min(rows, p.count(), chances.len));
        if (want > c.* and total + want - c.* <= room) {
            total += want - c.*;
            c.* = want;
        }
        if (c.* == 0) continue;
        t.verified += 1;
        t.probed = true;
    }
}

test {
    _ = @import("shared_reprobe_test.zig");
}
