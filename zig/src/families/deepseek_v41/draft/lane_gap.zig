//! TF_DSV41_GAP: deferred lone collect, eager matched keep, shared early keep, and pre-settle pending-row warms.
const be = @import("lanes").backend;
const iface = @import("iface.zig");
const ln = @import("lanes.zig");
const gap = @import("gap.zig");
const Why = gap.Why;

/// Backend.draft_begun: true when the running pass is `r`'s; what the round still owes the target goes out beside it.
pub fn begun(ptr: *anyopaque, r: be.DraftRequest, timed: bool) anyerror!bool {
    const x: *ln.Lanes = @ptrCast(@alignCast(ptr));
    const g = if (x.gap) |*g| g else return false;
    if (!g.set.collect) return false;
    g.asked = true;
    const st = x.state(r.stream) orelse return error.UnknownStream;
    if (blocked(x, st, r, timed)) |why| {
        // even when collect stays, a full window already ingested by the running pass keeps safely beside it
        if (!r.stream.finished and st.window_open) if (r.rows) |path| if (x.spec) |*sp| {
            if (sp.matchesIngest(st.slot, r.start, path)) {
                try x.target.keep(st.slot, path);
                st.window_open = false;
                st.len = st.base + path.len;
                g.kept += 1;
            }
        };
        g.stay(why);
        return false;
    }
    const path = r.rows.?;
    if (st.window_open) { // a whole window: its keep would start the next one
        try x.target.keep(st.slot, path);
        st.window_open = false;
        st.len = st.base + path.len;
        g.kept += 1;
    }
    const at = r.start + path.len;
    const anchor = r.follow[r.follow.len - 1];
    if (!g.set.spec_warm or g.consumeWarmed(st.slot, at, anchor) != .hit) {
        x.target.warm(&.{.{ .slot = st.slot, .start = at, .ids = r.follow[r.follow.len - 1 ..] }});
    }
    st.warmed = true; // `draft` sends no second one
    g.moved += 1;
    return true;
}

/// Why `r`'s draft runs now; null: the running pass is its own, and nothing but the round's end comes before it.
fn blocked(x: *ln.Lanes, st: *const ln.St, r: be.DraftRequest, timed: bool) ?Why {
    if (timed) return .timed;
    if (r.stream.finished) return .ended;
    if (r.stream.grammar != null or r.stream.logprobs != null) return .structured;
    if (r.depth == 0 or x.wideRound()) return .undrafted;
    const sp = if (x.spec) |*sp| sp else return .no_pass;
    if (!sp.begun) return .no_pass;
    if (r.first != null or r.early or r.lanes != null or r.plan != null or r.ranks) return .other_pass;
    const path = r.rows orelse return .other_pass;
    const ask: iface.Ask = x.askOf(st, r, r.follow[r.follow.len - 1], r.start + path.len);
    return if (sp.covers(r.start, path, ask)) null else .other_pass;
}

/// Backend.keep_before_draft: shared rounds keep beside DSpark when the running pass already ingested every window.
pub fn keepBeforeDraft(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) bool {
    const x: *ln.Lanes = @ptrCast(@alignCast(ptr));
    const g = if (x.gap) |*g| g else return false;
    if (!g.set.shared_keep) return false;
    const sp = if (x.spec) |*sp| sp else {
        g.noteSharedFallback();
        return false;
    };
    if (!sp.begun) {
        g.noteSharedFallback();
        return false;
    }
    for (windows, paths) |w, path| {
        const st = x.state(w.stream) orelse {
            g.noteSharedFallback();
            return false;
        };
        if (!sp.matchesIngest(st.slot, st.base, path)) {
            g.noteSharedFallback();
            return false;
        }
    }
    g.shared_kept += 1;
    return true;
}

/// At `draft`: counts early flushes and shared stays, reconciles `spec_warm`, and sends pending-row warms pre-settle.
pub fn drafting(x: *ln.Lanes, requests: []const be.DraftRequest) void {
    const g = if (x.gap) |*g| g else return;
    defer g.asked = false;
    if (requests.len == 1 and requests[0].early_flush) g.early_flushed += 1;
    const sp = if (x.spec) |*sp| sp else null;
    const running = if (sp) |s| s.begun else false;
    if (g.set.collect and running and !g.asked) g.stay(.shared);
    if (g.set.spec_warm) return draftSpecWarm(x, g, running, requests);
    if (!g.set.collect or !running) return;
    if (x.target.vtable.warm == null or requests.len == 0 or requests.len > 16) return;
    var ws: [16]iface.Warm = undefined;
    var ids: [16]u32 = undefined;
    var whose: [16]*ln.St = undefined;
    var m: usize = 0;
    for (requests) |r| {
        const st = x.state(r.stream) orelse return;
        if (st.warmed) continue;
        if (r.first != null) return;
        const path = r.rows orelse return;
        if (r.start != st.base or r.position != r.start + path.len + 1) return;
        if (!sp.?.matchesIngest(st.slot, r.start, path)) return;
        ids[m] = r.follow[r.follow.len - 1];
        ws[m] = .{ .slot = st.slot, .start = r.start + path.len, .ids = ids[m..][0..1] };
        whose[m] = st;
        m += 1;
    }
    if (m == 0) return;
    x.target.warm(ws[0..m]);
    for (whose[0..m]) |st| st.warmed = true;
    g.warmed += 1;
}

/// `spec_warm` pre-settle reconciliation: consume hits, forget finished streams, re-warm mismatches before `settle`.
fn draftSpecWarm(x: *ln.Lanes, g: *gap.Rounds, running: bool, requests: []const be.DraftRequest) void {
    var ws: [16]iface.Warm = undefined;
    var ids: [16]u32 = undefined;
    var whose: [16]*ln.St = undefined;
    var m: usize = 0;
    for (requests) |r| {
        const st = x.state(r.stream) orelse continue;
        if (st.warmed) continue;
        if (r.stream.finished) {
            if (g.warmed_slots[st.slot] != null) {
                g.forget(st.slot);
                st.warmed = true;
            }
            continue;
        }
        const at = if (r.rows) |path| blk: {
            if (r.start != st.base) continue;
            break :blk r.start + path.len;
        } else st.len;
        if (r.position != at + 1 or r.first != null) continue;
        const anchor = r.follow[r.follow.len - 1];
        if (g.consumeWarmed(st.slot, at, anchor) == .hit) {
            st.warmed = true;
            continue;
        }
        if (running and x.target.vtable.warm != null and m < ws.len) {
            ids[m] = anchor;
            ws[m] = .{ .slot = st.slot, .start = at, .ids = ids[m..][0..1] };
            whose[m] = st;
            m += 1;
        }
    }
    if (m > 0) {
        x.target.warm(ws[0..m]);
        for (whose[0..m]) |st| st.warmed = true;
        g.warmed += 1;
    }
}

const spec_mod = @import("spec.zig");
const dspark = @import("dspark.zig");
const Allocator = @import("std").mem.Allocator;
/// After a window: the next round's pass for its DSpark windows (spec.zig), their kept rows ingested first.
pub fn speculate(x: *ln.Lanes, a: Allocator, windows: []const be.Window, segs: []const iface.Segment, choices: []const []u32) !void {
    const sp = &x.spec.?;
    var nucleus = false;
    for (windows) |w| nucleus = nucleus or spec_mod.isNucleus(w.stream.sampling);
    if (!sp.speculateAllowed(nucleus)) return sp.clear();
    if (x.plainRound(windows)) return sp.clear(); // the plain switch: this round drafted none, the next won't
    const cands = try a.alloc(spec_mod.Candidate, windows.len);
    const path_pool = try a.alloc([spec_mod.max_path]u32, windows.len);
    var n: usize = 0;
    for (windows, segs, choices) |w, g, c| {
        const st = try x.get(w.stream);
        if ((!ln.Lanes.dsparkRound(st, w, g.parents) and !ln.Lanes.dsparkTreeRound(st, w, g.parents)) or st.autoskip.blocks(x.autoskip, windows.len)) continue;
        const ts = dspark.adaptiveScale(x.draft_temp_scale, x.draft_temp_adapt, st.conf_ema);
        if (g.parents) |ps| {
            const wp = @import("lanes_siblings.zig").treeWinPath(g.tokens, ps, c, &path_pool[n]);
            if (!@import("lane_ingest.zig").tapsReady(x, st.slot, wp)) continue;
            cands[n] = .{ .slot = st.slot, .start = g.start, .accepted = @intCast(wp.len - 1), .bonus = c[wp[wp.len - 1]], .sampling = g.sampling, .temp_scale = ts, .path = wp };
        } else {
            var acc: u32 = 0;
            while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == c[acc]) acc += 1;
            if (x.gap) |*k| if (windows.len == 1) k.guess(st.held[0..st.n], g.tokens.len - 1, acc, c[acc]);
            cands[n] = .{ .slot = st.slot, .start = g.start, .accepted = acc, .bonus = c[acc], .sampling = g.sampling, .temp_scale = ts };
        }
        n += 1;
    }
    const asks = sp.launch(cands[0..n]);
    if (asks.len == 0) return;
    const rows = try a.alloc(u32, lanes_max_rows);
    for (rows, 0..) |*r, i| r.* = @intCast(i);
    for (asks) |ask| {
        const st = x.by_slot[ask.slot] orelse return error.UnknownStream;
        try @import("lane_ingest.zig").ingest(x, st, st.base, sp.winPath(ask.slot) orelse rows[0 .. ask.start - st.base]);
    }
    try sp.run(x.pass, x.opts.siblings > 0 and asks.len == 1);
    if (x.gap) |*g| g.warmSpeculated(x.target, asks);
}

const lanes_max_rows = 64;
