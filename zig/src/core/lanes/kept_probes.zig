//! keep_probes: a stream whose drafts stop asks again after a wait, and a sampled one's probe is verified.
const depth = @import("depth.zig");
const Plan = @import("windows.zig").Plan;

/// One miss says little, so the wait stops doubling early: earlier with more streams, whose rounds take longer.
pub fn limitWait(r: *const depth.Rule, who: depth.Who) void {
    if (!r.k.keep_probes or !who.sampled) return;
    const st = &who.state.*.?;
    if (st.wait) |w| st.wait = @min(w, @max(r.k.depth_probe_every, r.k.keep_wait_most / who.streams));
}

pub fn ask(r: *const depth.Rule, who: depth.Who, most: i64, slack: i64) i64 {
    const st = &who.state.*.?;
    const granted: i64 = who.granted.?;
    st.probes = if (granted > 0) 0 else if (st.landed) st.probes + 1 else 1;
    st.landed = false;
    if (granted > 0) {
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        return @min(most, granted + slack);
    }
    const asks = @min(most, r.k.draft_slack);
    if (r.k.keep_probes and r.plain_guard and who.sampled and st.probes <= r.k.depth_probe_every) st.probe = asks;
    return asks;
}

/// A stream's wait as a shared round finds it: the depth rule starts it over at every positive grant.
pub const Wait = struct {
    plain: ?u64 = null,
    wait: ?u64 = null,

    pub fn of(who: depth.Who) Wait {
        const st = if (who.state.*) |*s| s else return .{};
        return .{ .plain = st.plain, .wait = st.wait };
    }
};

/// The drafts a shared round reserves for a stream: those that pay, else a probe's once its wait `held` has run.
pub fn reserve(r: *depth.Rule, who: depth.Who, held: Wait, priced: u32, most: usize) i64 {
    const granted = who.granted orelse return priced;
    if (!r.k.keep_probes or !r.plain_guard) return priced;
    if (granted == 0) return @intCast(most); // the depth rule has run its wait
    if (priced > 0) return priced;
    const st = if (who.state.*) |*s| s else return 0;
    st.plain = held.plain;
    st.wait = held.wait;
    limitWait(r, who);
    if (most == 0 or !r.probePlain(st)) return 0;
    return @intCast(@min(most, r.k.draft_slack));
}

/// What the last grants let streams hold where no shared price picks the drafts; a hold that does not pay waits on.
pub fn budgets(r: *depth.Rule, whos: []depth.Who, probe: depth.Probe, top: i64, sampled: bool, out: []i64, streams: usize, bucket: u8) !void {
    const n = if (r.k.hold_costs.len > 0 and r.k.keep_probes and r.plain_guard) whos.len else 0;
    const found = try r.gpa.alloc(struct { wait: Wait, asked: i64 = 0 }, n);
    defer r.gpa.free(found);
    for (found, whos[0..n]) |*f, w| f.* = .{ .wait = .of(w) };
    for (whos, out) |*w, *d| d.* = @min(try r.headDepth(w, null, probe), top);
    depth.Rule.capPass(out, r.batch_rows);
    if (r.k.hold_costs.len == 0) return;
    for (found, out[0..n]) |*f, d| f.asked = d;
    try r.payHoldsForAt(whos, sampled, out, streams, bucket);
    for (found, whos[0..n], out[0..n]) |f, w, *d| {
        if (d.* <= 0) d.* = reserve(r, w, f.wait, 0, @intCast(f.asked));
    }
}

fn spare(plans: []const Plan, counts: []const u32, rows: u64) usize {
    var left: usize = @intCast(rows);
    for (plans, counts) |p, c| left -|= 1 + (if (p.kind == .forced) p.count() else @as(usize, c));
    return left;
}

/// Spend only the rows the price had to spare, on the drafts it could choose from. The grant stays what the price gave.
pub fn keep(p: *Plan, priced: u32, eligible: usize, plans: []const Plan, counts: []const u32, rows: u64, room: *?usize) u32 {
    const asked = @min(p.probe_rows orelse return priced, eligible);
    p.probe_rows = null;
    if (p.kind != .head or p.context_copy or asked <= priced or asked > p.count()) return priced;
    if (p.stream.granted != 0) return priced;
    if (room.* == null) room.* = spare(plans, counts, rows);
    if (room.*.? < asked - priced) return priced;
    room.*.? -= asked - priced;
    p.probe_rows = asked;
    return asked;
}

/// A kept probe that landed brings the next one forward, for as many rounds as the first wait; then the price decides.
pub fn landed(p: *const Plan, kept: usize) void {
    if (p.probe_rows != null and kept > 0) p.stream.depth.?.landed = true;
}
