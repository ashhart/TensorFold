//! TF_DSV41_CALIB=measure (or `zig` without a stored table): the engine's draft-cost table, measured at boot.
const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const lanes = @import("lanes");
const model = @import("cuda_model.zig");
const iface = @import("draft/iface.zig");
const cm = @import("draft/calib_measure.zig");
const calib_env = @import("draft/calib_env.zig");
const costs_mod = @import("draft/costs.zig");
const dspark = @import("draft/dspark.zig");
const rowtab = @import("rowtab.zig");
const gate_lanes = @import("gate_lanes.zig");
const ph = @import("phases.zig");
const tokenizer = @import("tokenizer");
const Allocator = std.mem.Allocator;

const log = std.log.scoped(.dsv41);

pub const Measured = struct {
    costs: costs_mod.Costs,
    /// rank 0's rows 1..rows as kept (the lower of sweep and recheck), ms
    kept: [cm.max_rows]f64 = @splat(0.0),
    rows: u32 = 0,
    /// slots the windows used, timed runs
    n: u32 = 0,
    runs: usize = 0,
};

/// The calibration prompt (rank 0): the calibration text's ids over the checkpoint's tokenizer. gpa-owned.
pub fn promptOf(gpa: Allocator, io: std.Io, dir: []const u8, vocab: u32) ![]u32 {
    var fb: [64]u32 = undefined;
    const tok_dir = if (@import("sys").environment.Process.get(.{}, "TF_DSV41_GRAMMAR_TOKENIZER")) |d| d else dir;
    var t = tokenizer.loadTokenizer(io, gpa, tok_dir) catch |e| {
        if (!quiet) log.warn("calibration: no tokenizer in {s} ({t}); the fixed fallback ids", .{ tok_dir, e });
        return gpa.dupe(u32, cm.fallbackIds(vocab, &fb));
    };
    defer t.deinit();
    const ids = t.encode(gpa, cm.text) catch |e| {
        if (!quiet) log.warn("calibration: the text did not encode ({t}); the fixed fallback ids", .{e});
        return gpa.dupe(u32, cm.fallbackIds(vocab, &fb));
    };
    defer gpa.free(ids);
    return gpa.dupe(u32, cm.promptIds(ids, vocab, &fb));
}

/// Disjoint prompt slices for multi-slot calibration so slots exercise distinct KV, Engram, and MoE paths.
fn slotSlice(ids: []const u32, i: usize, n: usize) []const u32 {
    if (n >= 2 and ids.len >= 120) {
        const chunk = ids.len / n;
        const a = i * chunk;
        const b = if (i + 1 == n) ids.len else a + chunk;
        if (b > a + 8) return ids[a..b];
    }
    const l = cm.cutOf(ids.len, @intCast(i));
    return ids[0..l];
}

/// Rank 0: the measurement on the loaded engine; the followers run it through the plan link.
pub fn measure(gpa: Allocator, m: *model.Model, ids: []const u32, how: cm.Method, rows_cap: u64) !Measured {
    const t_measure_start = ph.nowNs();
    const soft_deadline_ns = t_measure_start + 24 * std.time.ns_per_s;
    const gt = &m.gt;
    const f = &m.f;
    const tgt = gt.target();
    const pass = m.draftPass();
    const rows: u32 = @min(cm.max_rows, if (gt.rows != null) rowtab.seg_max else gt.max_rows);
    var plan = try cm.Plan.init(gpa, m.slots, rows_cap, rows, how, pass != null);
    defer plan.deinit(gpa);
    if (ids.len < 2) return error.CalibPrompt;
    // Provision up to 4 slots so sampled D[S,W] and V[S,R] cover S=1..4 even when plan.n < 4.
    const n_calib: u32 = @max(plan.n, @min(m.slots, costs_mod.max_draft_slots));
    var slot_ids: [4][]const u32 = undefined;
    var lens: [4]usize = undefined;
    for (0..n_calib) |i| {
        slot_ids[i] = slotSlice(ids, i, n_calib);
        lens[i] = slot_ids[i].len;
        if (lens[i] + rows + 2 > f.opts.limit) return error.CalibContext;
    }
    // rank 0's session store detached: a calibration text is neither resumed nor saved
    const store = gt.sessions;
    gt.sessions = null;
    defer gt.sessions = store;
    try prefillAll(tgt, gt, pass, slot_ids[0..n_calib], false);
    // each slot's continuation, 1-row windows kept one by one (distinct sampled continuations when n_calib >= 2)
    var conts: [4][cm.max_rows]u32 = undefined;
    for (0..n_calib) |i| {
        const slot: u32 = @intCast(i);
        const l = lens[i];
        var pend = slot_ids[i][l - 1];
        for (0..rows - 1) |j| {
            const at: u64 = l - 1 + j;
            var one: [1]u32 = undefined;
            var out = [_][]u32{&one};
            const smp: ?lanes.Sampling = if (i == 0) null else .{ .seed = 700 + i * 37, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 };
            try tgt.window(&.{.{ .slot = slot, .start = at, .tokens = &.{pend}, .parents = null, .draws = &.{at + 1}, .sampling = smp }}, &out);
            try tgt.keep(slot, &.{0});
            pend = one[0];
            conts[i][j] = pend;
        }
    }
    try prefillAll(tgt, gt, pass, slot_ids[0..n_calib], true);
    // the timed runs, in the plan's order; each between two marks on every rank
    const samples = try gpa.alloc(i64, plan.runs.items.len);
    defer gpa.free(samples);
    var toks: [4][cm.max_rows]u32 = undefined;
    for (0..n_calib) |i| {
        toks[i][0] = slot_ids[i][lens[i] - 1];
        @memcpy(toks[i][1..rows], conts[i][0 .. rows - 1]);
    }
    const shape = gate_lanes.shapeOf(f);
    if (shape.block > cm.max_rows) return error.CalibBlock;
    var drafts: [cm.max_rows]u32 = undefined;
    var conf: [cm.max_rows]f32 = undefined;
    var chosen: [4][cm.max_rows]u32 = undefined;
    for (plan.runs.items, samples) |run, *x| {
        if (run.what == .draft) {
            const p0: u64 = lens[0] - 1;
            const asks = [_]iface.Ask{.{ .slot = 0, .anchor = slot_ids[0][lens[0] - 1], .start = p0, .params = dspark.Params.of(null, p0) }};
            var props = [_]iface.Proposal{.{ .drafts = drafts[0..shape.block], .conf = conf[0..shape.block] }};
            const t0 = try f.calibMark();
            try pass.?.propose(&asks, &props);
            x.* = @intCast((try f.calibMark()) - t0);
            continue;
        }
        var segs: [4]iface.Segment = undefined;
        var outs: [4][]u32 = undefined;
        const draws: [cm.max_rows]u64 = @splat(0);
        for (run.segments(), segs[0..run.nsegs], outs[0..run.nsegs]) |s, *sg, *o| {
            if (s.slot >= n_calib) return error.CalibPlan;
            sg.* = .{ .slot = s.slot, .start = lens[s.slot] - 1, .tokens = toks[s.slot][0..s.rows], .parents = null, .draws = draws[0..s.rows], .sampling = null };
            o.* = chosen[s.slot][0..s.rows];
        }
        const t0 = try f.calibMark();
        try tgt.window(segs[0..run.nsegs], outs[0..run.nsegs]);
        x.* = @intCast((try f.calibMark()) - t0);
        for (run.segments()) |s| try gt.dropWindow(s.slot);
    }
    // Gather the main sweep samples BEFORE running additional D[S, W] / V[S, R] marks so follower mark counts stay paired.
    const w: usize = f.comm.world();
    const all = try gpa.alloc(i64, samples.len * w);
    defer gpa.free(all);
    try f.calibGather(samples, all);
    // Direct interleaved graphed sampled D[S, W] (portfolio W=1..5) + sparse sampled V[S, R] calibration (burst-immune).
    var draft_narrow: [costs_mod.max_draft_slots]f64 = @splat(0.0);
    var draft_wide: [costs_mod.max_draft_slots]f64 = @splat(0.0);
    var draft_by_w: [costs_mod.max_draft_widths][costs_mod.max_draft_slots]f64 = @splat(@splat(0.0));
    var verify_multi: [costs_mod.max_draft_slots][costs_mod.slot_rows]f64 = @splat(@splat(0.0));
    const have_dsw = try measureSampledMatrices(
        gpa,
        f,
        m.slot_pass,
        pass,
        tgt,
        gt,
        slot_ids[0..n_calib],
        &toks,
        &lens,
        n_calib,
        shape.block,
        @min(rows, @as(u32, @intCast(@min(rows_cap, cm.max_rows)))),
        soft_deadline_ns,
        &draft_narrow,
        &draft_wide,
        &draft_by_w,
        &verify_multi,
    );
    for (0..n_calib) |i| {
        const slot: u32 = @intCast(i);
        tgt.release(slot);
        if (pass) |p| p.reset(slot);
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const ranks = try a.alloc([]const f64, w);
    for (ranks, 0..) |*r, k| {
        const ms = try a.alloc(f64, samples.len);
        for (ms, all[k * samples.len ..][0..samples.len]) |*y, ns| {
            if (ns < 0) return error.CalibFollower; // a follower's marks did not pair up with ours
            y.* = @as(f64, @floatFromInt(ns)) / 1e6;
        }
        const v = try a.alloc(f64, plan.entries());
        try plan.values(ms, v);
        r.* = v;
    }
    var out: Measured = .{ .costs = try plan.build(gpa, ranks), .rows = rows, .n = n_calib, .runs = plan.runs.items.len };
    if (have_dsw) {
        out.costs.draft_narrow = draft_narrow;
        out.costs.draft_wide = draft_wide;
        out.costs.draft_by_w = draft_by_w;
        if (draft_narrow[0] > 0.0) {
            out.costs.draft = draft_narrow[0];
        } else if (draft_wide[0] > 0.0) {
            out.costs.draft = draft_wide[0];
        }
    }
    out.costs.verify_multi = verify_multi;
    @memcpy(out.kept[0..rows], ranks[0][1 .. rows + 1]);
    return out;
}

/// Measures graphed sampled D[S, W] and sparse sampled multi-stream V[S, R] interleaved across
/// repetition-major passes (~1.2s/pass) so every cell's reps span ~5s and median_rep(max_rank(t))
/// is immune to ~2s host memory-bandwidth bursts. Returns true if D[S, W] was measured.
fn measureSampledMatrices(
    gpa: Allocator,
    f: *@import("forward.zig").Forward,
    slot_pass_opt: anytype,
    pass_opt: ?iface.Pass,
    tgt: iface.Target,
    gt: anytype,
    slot_ids: []const []const u32,
    toks: *const [4][cm.max_rows]u32,
    lens: *const [4]usize,
    n_calib: u32,
    block: u32,
    max_r: u32,
    deadline_ns: u64,
    draft_narrow: *[costs_mod.max_draft_slots]f64,
    draft_wide: *[costs_mod.max_draft_slots]f64,
    draft_by_w: *[costs_mod.max_draft_widths][costs_mod.max_draft_slots]f64,
    verify_out: *[costs_mod.max_draft_slots][costs_mod.slot_rows]f64,
) !bool {
    const dsd = @import("dspark_dev.zig");
    const DShape = struct { s: u32, w: u32 };
    const VCell = struct { s: u32, r: u32 };

    // 1. Prepare active D[S, W] shapes if DSpark device path is active.
    var dbuf: [4][cm.max_rows]u32 = undefined;
    var cbuf: [4][cm.max_rows]f32 = undefined;
    var greedy_asks: [4]iface.Ask = undefined;
    var samp_asks: [4]iface.Ask = undefined;
    var nuc_asks: [4]iface.Ask = undefined;
    var props: [4]iface.Proposal = undefined;
    const max_s: u32 = @min(n_calib, costs_mod.max_draft_slots);
    for (0..max_s) |i| {
        const l = slot_ids[i].len;
        const p0: u64 = l - 1;
        greedy_asks[i] = .{ .slot = @intCast(i), .anchor = slot_ids[i][l - 1], .start = p0, .params = dspark.Params.of(null, p0) };
        const smp: lanes.Sampling = .{ .seed = 1001 + i * 97, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 };
        samp_asks[i] = .{ .slot = @intCast(i), .anchor = slot_ids[i][l - 1], .start = p0, .params = dspark.Params.of(smp, p0) };
        const nsmp: lanes.Sampling = .{ .seed = 1001 + i * 97, .temperature = 1.0, .top_k = 0, .top_p = 0.95, .min_p = 0.0 };
        nuc_asks[i] = .{ .slot = @intCast(i), .anchor = slot_ids[i][l - 1], .start = p0, .params = dspark.Params.of(nsmp, p0) };
        props[i] = .{ .drafts = dbuf[i][0..block], .conf = cbuf[i][0..block] };
    }
    var d_shapes: [16]DShape = undefined;
    var n_d: usize = 0;
    var use_full_asks = false;
    var have_dsw = false;
    if (slot_pass_opt) |sp| if (pass_opt) |pp| if (sp.devOn()) {
        const d = sp.dev.?;
        var guard: usize = 0;
        while (guard < 16 and (!sp.devReady() or (d.chain != null and d.chain.?.stats.rounds <= dsd.Chain.check_rounds))) : (guard += 1) {
            try pp.propose(greedy_asks[0..1], props[0..1]);
        }
        use_full_asks = (d.mk_full > 0 and f.cfg.dspark_markov_rank == 256 and !sp.draft_temp_adapt and sp.draft_temp_scale > 0.0);
        // Enumerate runtime-selectable (S, W) cells cleanly within 16-slot budget.
        for (1..max_s + 1) |s_usize| {
            const s: u32 = @intCast(s_usize);
            const ws = [_]u32{ 1, 2, 3, block };
            for (ws) |w_cand| {
                if (w_cand == 0 or w_cand > block or !sp.hasWidth(w_cand) or s > sp.activeGroup(w_cand)) continue;
                // Keep only economically relevant portfolio cells (or forced width).
                const relevant = (sp.force_w == w_cand) or
                    (w_cand == 1 and sp.w1_on and s >= 3) or
                    (w_cand == 2 and sp.w2_on and s >= 2) or
                    (w_cand == sp.narrow and sp.narrow > 0) or
                    (w_cand == block and (s <= 2 or sp.narrow == 0));
                if (!relevant) continue;
                var dup = false;
                for (d_shapes[0..n_d]) |ex| {
                    if (ex.s == s and ex.w == w_cand) {
                        dup = true;
                        break;
                    }
                }
                if (!dup and n_d < d_shapes.len) {
                    d_shapes[n_d] = .{ .s = s, .w = w_cand };
                    n_d += 1;
                }
            }
        }
        have_dsw = n_d > 0;
    };
    const d_asks = if (use_full_asks) &samp_asks else &greedy_asks;

    // 2. Prepare active sparse V[S, R] cells (including padded-bucket cells V[*,9]/V[*,11] when TF_DSV41_BUCKET_VERIFY=1).
    const bucket_verify = @import("sys").environment.read(bool, "TF_DSV41_BUCKET_VERIFY", true) catch true;
    const v_spec = [_]VCell{
        .{ .s = 1, .r = 1 }, .{ .s = 1, .r = 2 }, .{ .s = 1, .r = 3 }, .{ .s = 1, .r = 4 }, .{ .s = 1, .r = 5 }, .{ .s = 1, .r = 6 },
        .{ .s = 2, .r = 2 }, .{ .s = 2, .r = 3 }, .{ .s = 2, .r = 4 }, .{ .s = 2, .r = 6 }, .{ .s = 2, .r = 8 }, .{ .s = 2, .r = 9 }, .{ .s = 2, .r = 10 }, .{ .s = 2, .r = 12 },
        .{ .s = 3, .r = 3 }, .{ .s = 3, .r = 6 }, .{ .s = 3, .r = 8 }, .{ .s = 3, .r = 9 }, .{ .s = 3, .r = 10 }, .{ .s = 3, .r = 11 }, .{ .s = 3, .r = 12 }, .{ .s = 3, .r = 16 },
        .{ .s = 4, .r = 4 }, .{ .s = 4, .r = 6 }, .{ .s = 4, .r = 7 }, .{ .s = 4, .r = 8 }, .{ .s = 4, .r = 9 }, .{ .s = 4, .r = 10 }, .{ .s = 4, .r = 11 }, .{ .s = 4, .r = 12 }, .{ .s = 4, .r = 16 },
    };
    var v_cells: [v_spec.len]VCell = undefined;
    var n_v: usize = 0;
    for (v_spec) |c| {
        if (!bucket_verify and c.r == 11) continue;
        if (c.s <= n_calib and c.r <= max_r and c.r >= c.s) {
            v_cells[n_v] = c;
            n_v += 1;
        }
    }
    const stride = n_d + n_v;
    if (stride == 0) return false;

    const max_passes: usize = 5;
    const min_passes: usize = 3;
    const mine = try gpa.alloc(i64, max_passes * stride);
    defer gpa.free(mine);

    var chosen: [4][cm.max_rows]u32 = undefined;
    var draws: [4][cm.max_rows]u64 = undefined;
    var seg_rows: [4]u32 = undefined;
    var segs: [4]iface.Segment = undefined;
    var outs: [4][]u32 = undefined;

    defer if (slot_pass_opt) |sp| {
        sp.calib_width_override = null;
    };

    // 3. Untimed warmup of every active D shape (2x) and V cell (1x) so graph capture & caches settle first.
    if (have_dsw) {
        const sp = slot_pass_opt.?;
        const pp = pass_opt.?;
        const warm_nuc = use_full_asks and sp.dev.?.fullNucReady();
        for (d_shapes[0..n_d]) |sh| {
            sp.calib_width_override = sh.w;
            for (0..2) |_| try pp.propose(d_asks[0..sh.s], props[0..sh.s]);
            if (warm_nuc and sp.dev.?.fullReady(sh.w, sh.s)) {
                try pp.propose(nuc_asks[0..sh.s], props[0..sh.s]);
            }
        }
        sp.calib_width_override = null;
    }
    for (v_cells[0..n_v]) |c| {
        cm.split(c.r, seg_rows[0..c.s]);
        for (0..c.s) |si| {
            const sr = seg_rows[si];
            const p0: u64 = lens[si] - 1;
            for (0..sr) |j| draws[si][j] = p0 + 1 + j;
            segs[si] = .{
                .slot = @intCast(si),
                .start = p0,
                .tokens = toks[si][0..sr],
                .parents = null,
                .draws = draws[si][0..sr],
                .sampling = .{ .seed = 2001 + @as(u64, c.s) * 31 + si * 7, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 },
            };
            outs[si] = chosen[si][0..sr];
        }
        try tgt.window(segs[0..c.s], outs[0..c.s]);
        for (0..c.s) |si| try gt.dropWindow(@intCast(si));
    }

    // 4. Repetition-major interleaved passes over all D shapes and V cells.
    var expected_full_total: u64 = 0;
    const fp_start: u64 = if (have_dsw) slot_pass_opt.?.dev.?.stats.full_passes else 0;
    var done_passes: usize = 0;
    var idx: usize = 0;
    for (0..max_passes) |rep| {
        if (rep >= min_passes and ph.nowNs() >= deadline_ns) break;
        if (have_dsw) {
            const sp = slot_pass_opt.?;
            const pp = pass_opt.?;
            const d = sp.dev.?;
            for (d_shapes[0..n_d]) |sh| {
                const target_w: u32 = sh.w;
                sp.calib_width_override = target_w;
                if (use_full_asks and d.fullReady(target_w, sh.s)) expected_full_total += 1;
                const t0 = try f.calibMark();
                try pp.propose(d_asks[0..sh.s], props[0..sh.s]);
                mine[idx] = @intCast((try f.calibMark()) - t0);
                idx += 1;
            }
            sp.calib_width_override = null;
        }
        for (v_cells[0..n_v]) |c| {
            cm.split(c.r, seg_rows[0..c.s]);
            for (0..c.s) |si| {
                const sr = seg_rows[si];
                const p0: u64 = lens[si] - 1;
                for (0..sr) |j| draws[si][j] = p0 + 1 + j;
                segs[si] = .{
                    .slot = @intCast(si),
                    .start = p0,
                    .tokens = toks[si][0..sr],
                    .parents = null,
                    .draws = draws[si][0..sr],
                    .sampling = .{ .seed = 2001 + @as(u64, c.s) * 31 + si * 7, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 },
                };
                outs[si] = chosen[si][0..sr];
            }
            const t0 = try f.calibMark();
            try tgt.window(segs[0..c.s], outs[0..c.s]);
            mine[idx] = @intCast((try f.calibMark()) - t0);
            idx += 1;
            for (0..c.s) |si| try gt.dropWindow(@intCast(si));
        }
        done_passes += 1;
    }
    if (have_dsw and expected_full_total > 0 and !quiet) {
        const obs = slot_pass_opt.?.dev.?.stats.full_passes - fp_start;
        if (obs < expected_full_total) {
            log.warn("calibration: FULL expected {d} passes across {d} interleaved reps, observed {d}", .{ expected_full_total, done_passes, obs });
        }
    }
    if (done_passes == 0) return false;

    const total = done_passes * stride;
    const w: usize = f.comm.world();
    const all = try gpa.alloc(i64, total * w);
    defer gpa.free(all);
    try f.calibGather(mine[0..total], all);

    // 5. Reduce median_rep(max_rank(t_{rank, rep, item})) over completed passes.
    var buf: [max_passes]f64 = undefined;
    if (have_dsw) {
        const sp = slot_pass_opt.?;
        for (d_shapes[0..n_d], 0..) |sh, di| {
            for (0..done_passes) |rep| {
                var rep_max: i64 = 0;
                for (0..w) |rk| {
                    const ns = all[rk * total + rep * stride + di];
                    if (ns < 0) return error.CalibFollower;
                    rep_max = @max(rep_max, ns);
                }
                buf[rep] = @as(f64, @floatFromInt(rep_max)) / 1e6;
            }
            const med = try cm.statistic(buf[0..done_passes], .median);
            const ms = @as(f64, @floatFromInt(costs_mod.roundEven(med * 1000.0))) / 1000.0;
            if (sh.w < costs_mod.max_draft_widths) draft_by_w[sh.w][sh.s - 1] = ms;
            if (sh.w == block) {
                draft_wide[sh.s - 1] = ms;
                if (sp.narrow == 0) draft_narrow[sh.s - 1] = ms;
            } else if (sh.w == sp.narrow) {
                draft_narrow[sh.s - 1] = ms;
            }
        }
    }
    for (v_cells[0..n_v], 0..) |c, vi| {
        const item_i = n_d + vi;
        for (0..done_passes) |rep| {
            var rep_max: i64 = 0;
            for (0..w) |rk| {
                const ns = all[rk * total + rep * stride + item_i];
                if (ns < 0) return error.CalibFollower;
                rep_max = @max(rep_max, ns);
            }
            buf[rep] = @as(f64, @floatFromInt(rep_max)) / 1e6;
        }
        const med = try cm.statistic(buf[0..done_passes], .median);
        verify_out[c.s - 1][c.r - 1] = @as(f64, @floatFromInt(costs_mod.roundEven(med * 1000.0))) / 1000.0;
    }
    // Interpolate interior gaps per S (bucket-aware for shared physical buckets) and enforce monotonicity.
    for (0..n_calib) |si| {
        var row = &verify_out[si];
        var last_idx: ?usize = null;
        for (0..costs_mod.slot_rows) |ri| {
            if (row[ri] > 0.0) {
                if (last_idx) |lo| {
                    if (ri > lo + 1) {
                        const y0 = row[lo];
                        const y1 = @max(row[ri], y0);
                        row[ri] = y1;
                        const bk_ri = rowtab.bucketRows(@intCast(ri + 1), max_r);
                        for (lo + 1..ri) |k| {
                            const bk_k = rowtab.bucketRows(@intCast(k + 1), max_r);
                            const val = if (bucket_verify and bk_k != null and bk_ri != null and bk_k.? == bk_ri.?)
                                @max(y0, y1 - 0.15 * @as(f64, @floatFromInt(ri - k)))
                            else blk: {
                                const frac = @as(f64, @floatFromInt(k - lo)) / @as(f64, @floatFromInt(ri - lo));
                                break :blk y0 + (y1 - y0) * frac;
                            };
                            row[k] = @as(f64, @floatFromInt(costs_mod.roundEven(val * 1000.0))) / 1000.0;
                        }
                    } else if (row[ri] < row[lo]) {
                        row[ri] = row[lo];
                    }
                }
                last_idx = ri;
            }
        }
    }
    return have_dsw;
}

/// Every text slot released and prefilled again (drafter reset, text but its last token, pending tail kept & ingested).
fn prefillAll(tgt: iface.Target, gt: anytype, pass: ?iface.Pass, slot_ids: []const []const u32, again: bool) !void {
    for (slot_ids, 0..) |sids, i| {
        const l = sids.len;
        const slot: u32 = @intCast(i);
        if (again) tgt.release(slot);
        if (pass) |p| p.reset(slot);
        _ = try tgt.prefill(slot, sids[0 .. l - 1], null, l - 1);
        if (gt.hasPending(slot)) try tgt.keep(slot, &.{0});
        if (pass) |p| {
            const tp = tgt.taps(slot);
            const tr: usize = @min(tp.rows, l - 1);
            if (tr > 0) {
                var rbuf: [512]u32 = undefined;
                const take = @min(tr, rbuf.len);
                for (rbuf[0..take], 0..) |*rv, ri| rv.* = @intCast(ri);
                try p.ingest(slot, l - 1 - take, tp, rbuf[0..take]);
            }
        }
    }
}

/// TF_DSV41_CALIB=measure / zig at open: prompt, measurement, stored entry, boot lines; table + stored file (or null).
pub fn boot(gpa: Allocator, io: std.Io, m: *model.Model, dir: []const u8, k: calib_env.Knobs, want: calib_env.Shape) !struct { costs: costs_mod.Costs, path: ?[]u8 } {
    const how = try cm.method(&calib_env.env);
    const rows_cap = (try calib_env.depthSettings(&calib_env.env)).max_rows;
    const ids = try promptOf(gpa, io, dir, @intCast(m.f.cfg.vocab));
    defer gpa.free(ids);
    const t0 = ph.nowNs();
    var got = try measure(gpa, m, ids, how, rows_cap);
    errdefer got.costs.deinit(gpa);
    const secs = @as(f64, @floatFromInt(ph.nowNs() - t0)) / 1e9;
    log.info("dsv41 calib method (zig): table {t}, {t} of {d} after {d} warm-up(s), rows 1-{d} cycled, rows 1-{d} rechecked, rows 9+ {d} runs; {d} slots, {d} timed runs, a {d}-token text; rows 1-4 kept {d:.3} / {d:.3} / {d:.3} / {d:.3} ms (rank 0)", .{ how.shape, how.stat, how.reps, how.warm, how.cycle, how.recheck, how.deep, got.n, got.runs, ids.len, got.kept[0], got.kept[1], got.kept[2], got.kept[3] });
    var path: ?[]u8 = null;
    var db: [std.fs.max_path_bytes]u8 = undefined;
    if (calib_env.dirOf(k, &db)) |d| {
        path = calib_env.store(gpa, io, d, want, got.costs, .{ .method = how, .seconds = secs, .kept = got.kept[0..got.rows], .tokens = ids.len }, std.Io.Clock.real.now(io).toSeconds()) catch |e| blk: {
            if (!quiet) log.warn("calibration: the table was not stored in {s} ({t})", .{ d, e });
            break :blk null;
        };
    }
    var line: [512]u8 = undefined;
    var wr = std.Io.Writer.fixed(&line);
    var first = true;
    for ([_]u32{ 1, 2, 4, 6, 8, 16, 24, 32, 48, 64 }) |r| if (r <= got.costs.verify.len) {
        wr.print("{s}{d}", .{ if (first) "" else "/", r }) catch {};
        first = false;
    };
    wr.writeAll(" rows ") catch {};
    first = true;
    for ([_]u32{ 1, 2, 4, 6, 8, 16, 24, 32, 48, 64 }) |r| if (r <= got.costs.verify.len) {
        wr.print("{s}{d:.1}", .{ if (first) "" else ", ", got.costs.windowMs(r) }) catch {};
        first = false;
    };
    var s4buf: [128]u8 = undefined;
    const s4str = std.fmt.bufPrint(&s4buf, "S3(6/9/10)={d:.1}/{d:.1}/{d:.1} S4(6/7/8/9/10/11/12)={d:.1}/{d:.1}/{d:.1}/{d:.1}/{d:.1}/{d:.1}/{d:.1}", .{
        got.costs.verify_multi[2][5], got.costs.verify_multi[2][8], got.costs.verify_multi[2][9],
        got.costs.verify_multi[3][5], got.costs.verify_multi[3][6], got.costs.verify_multi[3][7], got.costs.verify_multi[3][8], got.costs.verify_multi[3][9], got.costs.verify_multi[3][10], got.costs.verify_multi[3][11],
    }) catch "";
    log.info("dsv41 calibration (zig): draft {d:.2} ms (W1=[{d:.2},{d:.2}] W2=[{d:.2},{d:.2},{d:.2}] W3=[{d:.2},{d:.2},{d:.2},{d:.2}] W5=[{d:.2},{d:.2}]), slot {d:.2} ms, verify {s} ms, sampled V[S,R] S1(1/4/6)={d:.1}/{d:.1}/{d:.1} S2(3/4/8)={d:.1}/{d:.1}/{d:.1} {s} ms, measured in {d:.1} s{s}{s}{s}", .{
        got.costs.draft,
        got.costs.draft_by_w[1][2], got.costs.draft_by_w[1][3],
        got.costs.draft_by_w[2][1], got.costs.draft_by_w[2][2], got.costs.draft_by_w[2][3],
        got.costs.draft_by_w[3][0], got.costs.draft_by_w[3][1], got.costs.draft_by_w[3][2], got.costs.draft_by_w[3][3],
        got.costs.draft_by_w[5][0], got.costs.draft_by_w[5][1],
        got.costs.slot, wr.buffered(),
        got.costs.verify_multi[0][0], got.costs.verify_multi[0][3], got.costs.verify_multi[0][5],
        got.costs.verify_multi[1][2], got.costs.verify_multi[1][3], got.costs.verify_multi[1][7],
        s4str,
        secs, if (path != null) " (stored " else " (not stored", path orelse "", ")",
    });
    return .{ .costs = got.costs, .path = path };
}
