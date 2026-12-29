//! Shared verification and draft scheduling, with bounded all-plain calibration rounds.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const Plan = win.Plan;
const Outcome = @import("engine.zig").Outcome;
const LogRow = @import("logprob.zig").Row;
const win = @import("windows.zig");
const be = @import("backend.zig");
const depth = @import("depth.zig");
const ctx = @import("ctx_bucket.zig");
const ev = @import("events.zig");
const trail = @import("trail.zig");
const price_log = @import("price_log.zig");
const f = ev.f;
const str = trail.str;
const int = trail.int;

/// A shared round's windows in one forward, each verified, committed and drafted alone; `ask` drafts their heads.
pub fn run(e: *Engine, entries: []*Stream, comptime ask: anytype) !void {
    return if (e.cfg.plain_guard) runPriced(e, entries, true, ask) else runPriced(e, entries, false, ask);
}

fn runPriced(e: *Engine, entries: []*Stream, comptime independent: bool, comptime ask: anytype) !void {
    var r = (try open(e, entries, independent, ask)) orelse return;
    errdefer abort(e);
    @import("outgrown.zig").mark(e, r.windows);
    try e.backend.verify(r.windows, r.out);
    try close(e, &r, independent, ask, true);
}

/// A shared round between its plan and its conclusion; its slices live in the arena that was `e.arena` at `open`.
pub const Open = struct {
    entries: []*Stream,
    plans: []Plan,
    windows: []be.Window,
    out: []be.Verified,
    total: u64,
    sampled: bool,
    calibration: bool,
    round_ctx: u8,
    work_clock_started: bool,
};

/// A round observer's abort (attribution builds), for a round that failed after `open`.
pub fn abort(e: *Engine) void {
    if (comptime @import("profile").round_attribution.enabled) if (e.backend.round_observer) |o| if (o.abort) |stop| stop(o.ptr);
}

/// The round's windows planned and fitted, ready to verify; null when none run (every stream paused or cut).
pub fn open(e: *Engine, entries: []*Stream, comptime independent: bool, comptime ask: anytype) !?Open {
    if (comptime @import("profile").round_attribution.enabled) if (e.backend.round_observer) |o| if (o.begin) |begin| begin(o.ptr, entries);
    errdefer abort(e);
    if (comptime @import("profile").round_attribution.enabled) if (e.clock.vtable.policy != null) e.clock.policy(.round, @import("policy_clock.zig").roundKey(entries));
    var sampled_before = false;
    if (independent) for (entries) |s| {
        sampled_before = sampled_before or s.sampling != null;
    };
    const ctx_before = ctx.ofStreams(entries);
    const measured = independent and e.rule.sharedPriceAt(entries.len, ctx_before, sampled_before) != null;
    if (!measured) e.clock.start();
    try e.late.flushEarly(e, ask);
    // An unmeasured plain price retains the original clock boundary.
    if (measured) e.clock.start();
    const a = e.arena.allocator();
    var plans = try a.alloc(Plan, entries.len);
    for (entries, plans) |s, *p| p.* = try win.plan(e, s, null);
    const sampled = win.anySampled(plans);
    const calibration = independent and e.cfg.k.lane_depth == 0 and try @import("shared_price.zig").calibrate(e, plans);
    if (calibration) {
        for (plans) |*p| try @import("window_cut.zig").prefix(a, p, 0);
    } else try win.allocate(e, plans);
    try @import("grammar_parallel.zig").run(e, plans, calibration);
    for (plans) |*p| try @import("window_cut.zig").applyDraftBudgetWithEntropy(a, p.stream, p, e.cfg.k.lane_depth == 0);
    var windows = try a.alloc(be.Window, plans.len);
    var out = try a.alloc(be.Verified, plans.len);
    var total: u64 = 0;
    for (plans, windows, out) |p, *w, *o| {
        w.* = try win.build(e, p, false);
        o.* = .{ .sampled = try a.alloc(u32, w.rows()), .drafts = try a.alloc(u32, w.rows() - 1), .rows = if (p.stream.logprobs != null) try a.alloc(LogRow, w.rows()) else &.{} };
        total += w.rows();
    }
    if (!try @import("outgrown.zig").shared(e, &plans, &windows, &out, &total)) return null;
    const round_ctx = ctx.ofPlans(plans);
    return .{
        .entries = entries,
        .plans = plans,
        .windows = windows,
        .out = out,
        .total = total,
        .sampled = sampled,
        .calibration = calibration,
        .round_ctx = round_ctx,
        .work_clock_started = measured and ctx_before == round_ctx and sampled_before == sampled,
    };
}

/// The verified round concluded: each window committed, heads drafted, caches kept; `timed` prices it (one in flight).
pub fn close(e: *Engine, round: *const Open, comptime independent: bool, comptime ask: anytype, timed: bool) !void {
    const a = e.arena.allocator();
    const entries, const plans, const windows, const out = .{ round.entries, round.plans, round.windows, round.out };
    const total, const sampled, const calibration, const round_ctx = .{ round.total, round.sampled, round.calibration, round.round_ctx };
    const outcomes = try a.alloc(Outcome, plans.len);
    const paths = try a.alloc([]const u32, plans.len);
    for (plans, windows, out, outcomes, paths) |p, w, o, *oc, *path| {
        const tokens = try win.tokens(e, w, o);
        oc.* = try e.conclude(p.stream, p, o.sampled, o.rows, tokens, try win.rowParents(e, w), w.positions);
        path.* = oc.path;
        const rows: u32 = @intCast(w.rows());
        p.stream.min_rows = if (p.stream.min_rows == 0) rows else @min(p.stream.min_rows, rows);
    }
    var heads: std.ArrayList(usize) = .empty;
    for (plans, 0..) |p, i| {
        if (e.cfg.family_mtp and p.stream.drafts) try heads.append(a, i);
    }
    const whos = try a.alloc(depth.Who, heads.items.len);
    for (whos, heads.items) |*w, i| w.* = win.who(plans[i].stream);
    const budgets = try a.alloc(i64, heads.items.len);
    const next_ctx = ctx.ofPlans(plans);
    // A zero-depth request still absorbs verified rows for a stream that later runs alone.
    const lanes = e.cfg.k.lane_depth > 0;
    var copy_hits: []bool = &.{};
    if (calibration or !e.cfg.shared_heads)
        @memset(budgets, 0)
    else if (lanes)
        try @import("lane_depth.zig").budgets(e, plans, heads.items, budgets)
    else if (e.cfg.allocate_shared_drafts)
        try @import("shared_drafts.zig").budgets(e, plans, heads.items, budgets)
    else {
        const ed = @import("entropy_depth.zig");
        const n_streams = if (independent) plans.len else whos.len;
        if (ed.anyActive(e, plans, heads.items)) {
            copy_hits = try a.alloc(bool, heads.items.len);
            @memset(copy_hits, false);
            var track: ed.CopySet = .{ .inner = win.probe(e), .heads = heads.items, .plans = plans, .hits = copy_hits };
            try e.rule.budgetsForAt(whos, track.probe(), sampled, budgets, n_streams, next_ctx);
        } else {
            try e.rule.budgetsForAt(whos, win.probe(e), sampled, budgets, n_streams, next_ctx);
        }
    }
    if (!calibration and !lanes) try @import("shared_reprobe.zig").apply(e, plans, heads.items, budgets);
    if (!calibration and !lanes) @import("shared_drafts.zig").pairCap(e.cfg.pair_drafts, budgets);
    if (!calibration and !lanes) @import("entropy_depth.zig").applySharedWithCopies(e, plans, heads.items, budgets, copy_hits);
    const ids = try a.alloc(ev.Value, heads.items.len);
    for (ids, heads.items) |*id, i| id.* = str(plans[i].stream.id);
    try trail.event(e, &.{ f("ev", str("budgets")), f("streams", .{ .list = ids }), f("depths", .{ .i64s = budgets }) });
    const early_keep = if (e.backend.vtable.keep_before_draft) |kb| kb(e.backend.ptr, windows, paths) else false;
    if (early_keep) try e.backend.keep(windows, paths);
    const held = try a.dupe(i64, budgets); // the depths the holds took once resolved (serial drafts below)
    if (heads.items.len > 0 and e.cfg.draft_streams) {
        // every stream's head in one batch (the backend drafts a depth for all of them at once)
        const requests = try a.alloc(be.DraftRequest, heads.items.len);
        for (requests, heads.items, budgets) |*r, i, d| {
            const s = plans[i].stream;
            r.* = .{ .stream = s, .follow = outcomes[i].follow, .rows = outcomes[i].path, .start = plans[i].position, .position = s.cache_len + 1, .depth = @intCast(d) };
        }
        try ask(e, requests);
    } else {
        // heads granted no drafts hold nothing: one call reads all their kept rows (serial heads still hold apart)
        var zero: usize = 0;
        for (budgets) |d| zero += @intFromBool(d == 0);
        if (e.cfg.zero_streams and zero > 1) {
            const requests = try a.alloc(be.DraftRequest, zero);
            var n: usize = 0;
            for (heads.items, budgets) |i, d| if (d == 0) {
                const s = plans[i].stream;
                s.held_levels = 0; // as a lone request's: no head levels drafted for its next window
                requests[n] = .{ .stream = s, .follow = outcomes[i].follow, .rows = outcomes[i].path, .start = plans[i].position, .position = s.cache_len + 1, .depth = 0 };
                n += 1;
            };
            try ask(e, requests);
        }
        for (heads.items, budgets, held) |i, d, *h| if (d != 0 or zero <= 1 or !e.cfg.zero_streams) {
            h.* = try e.draftLate(plans[i].stream, plans[i].position, outcomes[i].follow, outcomes[i].path, d);
        };
    }
    if (e.cfg.root_copies) for (heads.items, budgets, held) |i, *d, *h| {
        if (plans[i].stream.next) |next| if (next.count == 0) {
            d.* = 0;
            h.* = 0;
        };
    };
    if (!early_keep) try e.backend.keep(windows, paths);
    if (timed and e.cfg.timed) {
        // the drafts budgets priced past each stream's first are no part of the round's overhead
        var steps: i64 = 0;
        for (budgets) |d| steps = if (e.cfg.draft_streams and depth.pricedBatched()) @max(steps, d - 1) else steps + @max(0, d - 1);
        const round_ms = e.clock.elapsedMs(.overhead);
        const ms = round_ms - e.cfg.draft_step_ms * @as(f64, @floatFromInt(steps));
        try trail.event(e, &.{ f("ev", str("overhead")), f("streams", int(plans.len)), f("rows", int(total)), f("ms", ev.bits(ms)) });
        // the log covers both grant paths; only the plain guard's price observes them
        const head_ms = e.rule.pricedHeadMs(e.rule.heldDepths(budgets, held));
        if (try price_log.enabled(e)) try price_log.round(e, plans, windows, outcomes, .{
            .trial = calibration,
            .sampled = sampled,
            .ctx_bucket = round_ctx,
            .ms = ms,
            .head_ms = head_ms,
            .round_ms = round_ms,
            .heads = heads.items,
            .depths = budgets,
        });
        if (independent) {
            var plain = total == plans.len;
            for (budgets) |d| plain = plain and d == 0;
            try e.rule.observeSharedPriceAt(@intCast(plans.len), round_ctx, total, ms, sampled, head_ms, plain, calibration);
            if (round.work_clock_started and !calibration and plans.len == entries.len and @import("shared_verify.zig").eligible(e, plans)) {
                var committed: u64 = 0;
                for (outcomes) |o| committed += @intCast(o.got.len);
                e.rule.shared_price.observeWork(plans.len, round_ctx, committed, round_ms);
            }
        }
        try e.rule.observeOverheadAt(@intCast(plans.len), round_ctx, total, ms, sampled, e.rule.headMs(e.rule.heldDepths(budgets, held)));
    }
    if (e.backend.round_observer != null) e.backend.observed(paths);
    if (comptime @import("profile").round_attribution.enabled) if (e.clock.vtable.policy != null) {
        e.clock.policy(.commit, @import("policy_clock.zig").roundKey(entries));
        e.clock.policy(.done, 0);
    };
}
