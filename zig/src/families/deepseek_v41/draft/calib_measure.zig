//! TF_DSV41_CALIB=measure host side: the boot calibration run plan, its samples -> `Costs`; calib_gpu.zig runs it.
const std = @import("std");
const Allocator = std.mem.Allocator;
const costs_mod = @import("costs.zig");
const Costs = costs_mod.Costs;

pub const max_rows = 16; // depth.MAX_ROWS: rows 1..16 each timed
pub const early = 8; // EARLY: rows timed with WARM warm-ups and REPS runs
pub const light_reps = 3; // REPS: the wide buckets and the DSpark pass, after one warm-up
pub const cut = 7; // CUT: slot i's text is the calibration text less its last CUT x i tokens
pub const slot_rows = costs_mod.slot_rows; // SLOT_ROWS
pub const wide = costs_mod.wide; // WIDE
pub const deep_from = 8; // rows past this fit a line of their own (the `fit` shape)
pub const max_samples = 64; // a statistic's runs at most (REPS / DEEP_REPS <= 50)

pub const Shape = enum { raw, fit };
pub const Stat = enum { median, min };

/// The timing method (TF_DSV41_CALIB_SHAPE / _REPS / _WARM / _STAT / _RECHECK / _CYCLE / _DEEP_REPS).
pub const Method = struct {
    reps: u32 = 5,
    warm: u32 = 3,
    stat: Stat = .median,
    recheck: u32 = 8,
    shape: Shape = .raw,
    cycle: u32 = 8,
    deep: u32 = 5,
    /// timed repetitions stop once the run has taken this long, each entry keeping its first timed run (0: no limit)
    budget_ms: u32 = 0,
    /// only `sparse_rows` are timed, once per pass over a list; the rows between are interpolated
    sparse: bool = false,
};

/// Extra timed pairs of the entries the slot term is made of, run past any budget.
pub const essential_reps = 2;

/// The rows a sparse plan times: every window a lone stream's drafts (at most five) can make, then a spread to 16.
pub const sparse_rows = [_]u32{ 1, 2, 3, 4, 5, 6, 8, 12, 16 };

/// A run that was not timed because the budget was spent (a sample's ns).
pub const skipped: i64 = std.math.minInt(i64);

/// The method for a backend whose launch carries at most 16 rows: a sparse sweep, passes repeated while time remains.
pub const launch_bound: Method = .{ .reps = 3, .warm = 1, .stat = .min, .recheck = 0, .budget_ms = 1000, .sparse = true };

/// The shared windows a launch-bound backend times: the second launch's first row and the widest two-launch window.
pub const launch_wide = [_]u32{ 17, 32 };

/// The defaults by shape (raw: G15; fit: G14, VERSION 3), then the explicit knobs, each range-checked.
pub fn method(get: *const fn ([*:0]const u8) ?[]const u8) !Method {
    return methodFrom(get, .{});
}

/// `method` where a backend's own defaults (`base`) stand in for the reference's when the shape is not named.
pub fn methodFrom(get: *const fn ([*:0]const u8) ?[]const u8, base: Method) !Method {
    const env = @import("sys").environment;
    const named = try env.parse("TF_DSV41_CALIB_SHAPE", get("TF_DSV41_CALIB_SHAPE"));
    const shape: Shape = if (named) |n| @fromBackingInt(@intCast(n)) else base.shape;
    const d: Method = if (named == null) base else if (shape == .raw) .{} else .{ .shape = .fit, .warm = 2, .recheck = 2, .cycle = 0, .deep = 3 };
    const stat: Stat = @fromBackingInt(@intCast(try env.value(u8, "TF_DSV41_CALIB_STAT", get("TF_DSV41_CALIB_STAT"), @backingInt(d.stat))));
    return .{
        .reps = try env.value(u32, "TF_DSV41_CALIB_REPS", get("TF_DSV41_CALIB_REPS"), d.reps),
        .warm = try env.value(u32, "TF_DSV41_CALIB_WARM", get("TF_DSV41_CALIB_WARM"), d.warm),
        .stat = stat,
        .recheck = try env.value(u32, "TF_DSV41_CALIB_RECHECK", get("TF_DSV41_CALIB_RECHECK"), d.recheck),
        .shape = shape,
        .cycle = try env.value(u32, "TF_DSV41_CALIB_CYCLE", get("TF_DSV41_CALIB_CYCLE"), d.cycle),
        .deep = try env.value(u32, "TF_DSV41_CALIB_DEEP_REPS", get("TF_DSV41_CALIB_DEEP_REPS"), d.deep),
        .budget_ms = try env.value(u32, "TF_DSV41_CALIB_BUDGET_MS", get("TF_DSV41_CALIB_BUDGET_MS"), d.budget_ms),
        .sparse = d.sparse,
    };
}

/// The median (the mean of the middle two when even) or the minimum of a window's timed runs.
pub fn statistic(samples: []const f64, stat: Stat) !f64 {
    if (samples.len == 0) return error.NoRuns;
    if (samples.len > max_samples) return error.TooManyRuns;
    var buf: [max_samples]f64 = undefined;
    const xs = buf[0..samples.len];
    @memcpy(xs, samples);
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    if (stat == .min) return xs[0];
    const m = xs.len / 2;
    return if (xs.len % 2 == 1) xs[m] else (xs[m - 1] + xs[m]) / 2.0;
}

/// The median of a slice (sorted in place).
fn median(xs: []f64) f64 {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    const m = xs.len / 2;
    return if (xs.len % 2 == 1) xs[m] else (xs[m - 1] + xs[m]) / 2.0;
}

/// The median of pairwise slopes, then the median intercept.
pub fn fitLine(gpa: Allocator, rows: []const f64, ys: []const f64) !struct { base: f64, slope: f64 } {
    var slopes: std.ArrayList(f64) = .empty;
    defer slopes.deinit(gpa);
    for (0..rows.len) |i| for (i + 1..rows.len) |j| try slopes.append(gpa, (ys[j] - ys[i]) / (rows[j] - rows[i]));
    const slope = median(slopes.items);
    const bases = try gpa.alloc(f64, rows.len);
    defer gpa.free(bases);
    for (bases, rows, ys) |*b, r, y| b.* = y - slope * r;
    return .{ .base = median(bases), .slope = slope };
}

/// VERSION 3's table: 1 row as measured, 2..8 on a fitted line, 9+ on their own line from the 8-row value, monotone.
pub fn fit(gpa: Allocator, v: []const f64) ![]f64 {
    if (v.len < 3) return gpa.dupe(f64, v);
    const first = @min(v.len, deep_from);
    var xs: [max_rows]f64 = undefined;
    var ys: [max_rows]f64 = undefined;
    if (v.len > max_rows) return error.TooManyRows;
    for (2..first + 1, 0..) |r, i| {
        xs[i] = @floatFromInt(r);
        ys[i] = v[r - 1];
    }
    const l = try fitLine(gpa, xs[0 .. first - 1], ys[0 .. first - 1]);
    const out = try gpa.alloc(f64, v.len);
    errdefer gpa.free(out);
    out[0] = v[0];
    for (2..first + 1) |r| out[r - 1] = l.base + l.slope * @as(f64, @floatFromInt(r));
    if (v.len > first) {
        for (first..v.len + 1, 0..) |r, i| {
            xs[i] = @floatFromInt(r);
            ys[i] = v[r - 1];
        }
        const l2 = try fitLine(gpa, xs[0 .. v.len - first + 1], ys[0 .. v.len - first + 1]);
        for (first + 1..v.len + 1) |r| out[r - 1] = out[first - 1] + @max(l2.slope, 0.0) * @as(f64, @floatFromInt(r - first));
    }
    for (1..out.len) |i| out[i] = @max(out[i], out[i - 1]);
    return out;
}

/// `raw` = monotone, `fit` = fit.
pub fn tableOf(gpa: Allocator, times: []const f64, shape: Shape) ![]f64 {
    if (shape == .fit) return fit(gpa, times);
    const t = try gpa.dupe(f64, times);
    errdefer gpa.free(t);
    try costs_mod.monotone(gpa, t);
    return t;
}

/// `total` rows over `out.len` slots, as even as can be (the first slots one more).
pub fn split(total: u32, out: []u32) void {
    const n: u32 = @intCast(out.len);
    for (out, 0..) |*o, i| o.* = total / n + @intFromBool(i < total % n);
}

/// The wide buckets `slots` slots can time (at most SLOT_ROWS rows a slot), past `rows`, from `list` (ascending).
pub fn pickWide(slots: u32, rows_cap: u64, rows: u32, list: []const u32, out: *[wide.len]u32) []u32 {
    var n: usize = 0;
    const top = @min(rows_cap, @as(u64, slot_rows) * @max(1, slots));
    for (list) |b| if (rows < b and b <= top and n < out.len) {
        out[n] = b;
        n += 1;
    };
    return out[0..n];
}

/// The reference's wide buckets.
pub fn wideBuckets(slots: u32, rows_cap: u64, rows: u32, out: *[wide.len]u32) []u32 {
    return pickWide(slots, rows_cap, rows, &wide, out);
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// One timed run's segments (slot, rows), a DSpark pass when `draft`.
pub const Seg = struct { slot: u32, rows: u32 };
pub const What = union(enum) { sweep: u32, recheck: u32, shared: u32, draft };
pub const Run = struct {
    segs: [4]Seg = undefined,
    nsegs: u8 = 0,
    warm: bool,
    what: What,
    /// kept whatever the budget: the entries the slot term is made of
    must: bool = false,

    pub fn segments(r: *const Run) []const Seg {
        return r.segs[0..r.nsegs];
    }
};

/// Rows marked -1 take the line between their timed neighbours (the last row is always timed).
fn interpolate(v: []f64) !void {
    if (v.len == 0 or v[v.len - 1] < 0 or v[0] < 0) return error.NoRuns;
    var lo: usize = 0;
    for (1..v.len) |i| {
        if (v[i] < 0) continue;
        for (lo + 1..i) |k| v[k] = v[lo] + (v[i] - v[lo]) * @as(f64, @floatFromInt(k - lo)) / @as(f64, @floatFromInt(i - lo));
        lo = i;
    }
}

/// The measurement's timed runs, in the reference order.
pub const Plan = struct {
    rows: u32,
    /// the slots the windows use
    n: u32,
    wide_buf: [wide.len]u32 = undefined,
    nwide: u32 = 0,
    /// the 2-slot 4 + 4 window (Costs.slot) is timed
    per_slot: bool,
    draft: bool,
    m: Method,
    runs: std.ArrayList(Run) = .empty,

    /// `slots`: engine slots; `rows_cap`: TF_DSV41_GRAPH_ROWS_MAX (64); `rows`: widest window (16); `draft`: DSpark.
    pub fn init(gpa: Allocator, slots: u32, rows_cap: u64, rows: u32, m: Method, draft: bool) !Plan {
        return initWide(gpa, slots, rows_cap, rows, m, draft, &wide);
    }

    /// `init` timing the shared windows of `list` (ascending, at most `wide.len`) in place of the reference's.
    pub fn initWide(gpa: Allocator, slots: u32, rows_cap: u64, rows: u32, m: Method, draft: bool, list: []const u32) !Plan {
        if (rows == 0 or rows > max_rows) return error.BadRows;
        var p: Plan = .{ .rows = rows, .n = 1, .per_slot = false, .draft = draft, .m = m };
        errdefer p.runs.deinit(gpa);
        const w = pickWide(slots, rows_cap, rows, list, &p.wide_buf);
        p.nwide = @intCast(w.len);
        const want: u32 = if (w.len > 0) @max(2, ceilDiv(w[w.len - 1], slot_rows)) else 2;
        p.n = @min(@max(1, slots), want);
        p.per_slot = p.n >= 2 and rows >= 8;
        if (m.sparse) {
            try p.sparsePasses(gpa, w);
            return p;
        }
        try p.block(gpa, @min(rows, early), false);
        var j: u32 = 0;
        const per_slot_j: u32 = j;
        if (p.per_slot) j += 1;
        // Interleave rows 9..rows and 4+4 (per_slot) across passes so transient host bursts cannot poison one row or slot.
        {
            var r: u32 = early + 1;
            while (r <= rows) : (r += 1) try p.add(gpa, &.{.{ .slot = 0, .rows = r }}, .{ .sweep = r }, 1, 0);
            if (p.per_slot) try p.add(gpa, &.{ .{ .slot = 0, .rows = 4 }, .{ .slot = 1, .rows = 4 } }, .{ .shared = per_slot_j }, 2, 0);
            const deep_passes: u32 = @max(m.deep, if (p.per_slot) @as(u32, 5) else @as(u32, 0));
            for (0..deep_passes) |pass_i| {
                r = early + 1;
                while (r <= rows) : (r += 1) {
                    if (pass_i < m.deep) try p.add(gpa, &.{.{ .slot = 0, .rows = r }}, .{ .sweep = r }, 0, 1);
                }
                if (p.per_slot and pass_i < 5) {
                    try p.add(gpa, &.{ .{ .slot = 0, .rows = 4 }, .{ .slot = 1, .rows = 4 } }, .{ .shared = per_slot_j }, 0, 1);
                }
            }
        }
        if (w.len > 0) {
            const w_base = j;
            for (w, 0..) |b, wi| {
                const wr = wideRun(b, w_base + @as(u32, @intCast(wi)), false);
                try p.add(gpa, wr.segments(), .{ .shared = w_base + @as(u32, @intCast(wi)) }, 1, 0);
            }
            for (0..light_reps) |_| {
                for (w, 0..) |b, wi| {
                    const wr = wideRun(b, w_base + @as(u32, @intCast(wi)), false);
                    try p.add(gpa, wr.segments(), .{ .shared = w_base + @as(u32, @intCast(wi)) }, 0, 1);
                }
            }
            j += @intCast(w.len);
        }
        try p.block(gpa, @min(m.recheck, rows), true);
        if (draft) try p.add(gpa, &.{}, .draft, 2, 5);
        return p;
    }

    /// An untimed window and pass, then `reps` passes timing each sparse row, the 4 + 4 window, wide windows and pass.
    fn sparsePasses(p: *Plan, gpa: Allocator, w: []const u32) !void {
        try p.runs.append(gpa, one(1, true, false));
        if (p.draft) try p.runs.append(gpa, .{ .warm = true, .what = .draft, .nsegs = 0 });
        for (0..p.m.reps) |_| {
            for (sparse_rows) |r| if (r <= p.rows) try p.runs.append(gpa, one(r, false, false));
            var j: u32 = 0;
            if (p.per_slot) {
                var x: Run = .{ .warm = false, .what = .{ .shared = j }, .nsegs = 2 };
                x.segs[0..2].* = .{ .{ .slot = 0, .rows = 4 }, .{ .slot = 1, .rows = 4 } };
                try p.runs.append(gpa, x);
                j += 1;
            }
            for (w) |b| {
                try p.runs.append(gpa, wideRun(b, j, false));
                j += 1;
            }
            if (p.draft) try p.runs.append(gpa, .{ .warm = false, .what = .draft, .nsegs = 0 });
        }
        // the slot term is the 4 + 4 window less the 8-row one: both again, side by side, whatever the budget
        if (p.per_slot) for (0..essential_reps) |_| {
            var eight = one(8, false, false);
            eight.must = true;
            try p.runs.append(gpa, eight);
            var pair: Run = .{ .warm = false, .what = .{ .shared = 0 }, .nsegs = 2, .must = true };
            pair.segs[0..2].* = .{ .{ .slot = 0, .rows = 4 }, .{ .slot = 1, .rows = 4 } };
            try p.runs.append(gpa, pair);
        };
    }

    pub fn deinit(p: *Plan, gpa: Allocator) void {
        p.runs.deinit(gpa);
    }

    pub fn wideBucketsOf(p: *const Plan) []const u32 {
        return p.wide_buf[0..p.nwide];
    }

    /// Entries a rank gathers: [draft, rows 1..rows, the shared windows...].
    pub fn entries(p: *const Plan) usize {
        return 1 + p.rows + p.nwide + @intFromBool(p.per_slot);
    }

    /// Rows 1..min(cycle, hi) as interleaved cycles (`warm` dropped, `reps` timed), the rest up to `hi` row by row.
    fn block(p: *Plan, gpa: Allocator, hi: u32, recheck: bool) !void {
        const cyc = @min(p.m.cycle, hi);
        for (0..p.m.warm + p.m.reps) |k| {
            var r: u32 = 1;
            while (r <= cyc) : (r += 1) try p.runs.append(gpa, one(r, k < p.m.warm, recheck));
        }
        var r: u32 = cyc + 1;
        while (r <= hi) : (r += 1) for (0..p.m.warm + p.m.reps) |k| try p.runs.append(gpa, one(r, k < p.m.warm, recheck));
    }

    /// A shared window of `b` rows over as many slots as it needs.
    fn wideRun(b: u32, j: u32, warm: bool) Run {
        const k = ceilDiv(b, slot_rows);
        var parts: [4]u32 = undefined;
        split(b, parts[0..k]);
        var x: Run = .{ .warm = warm, .what = .{ .shared = j }, .nsegs = @intCast(k) };
        for (x.segs[0..k], parts[0..k], 0..) |*s, rows, i| s.* = .{ .slot = @intCast(i), .rows = rows };
        return x;
    }

    fn one(r: u32, warm: bool, recheck: bool) Run {
        var x: Run = .{ .warm = warm, .what = if (recheck) .{ .recheck = r } else .{ .sweep = r } };
        x.segs[0] = .{ .slot = 0, .rows = r };
        x.nsegs = 1;
        return x;
    }

    fn add(p: *Plan, gpa: Allocator, segs: []const Seg, what: What, warm: u32, reps: u32) !void {
        for (0..warm + reps) |k| {
            var x: Run = .{ .warm = k < warm, .what = what, .nsegs = @intCast(segs.len) };
            @memcpy(x.segs[0..segs.len], segs);
            try p.runs.append(gpa, x);
        }
    }

    /// One rank's kept ms [draft, rows 1..rows (lower of sweep, recheck), shared...] from `runs`-order samples.
    pub fn values(p: *const Plan, samples: []const f64, out: []f64) !void {
        if (samples.len != p.runs.items.len or out.len != p.entries()) return error.BadSamples;
        var buf: [max_samples]f64 = undefined;
        // each entry's timed samples in run order: rows (sweep), rows (recheck), shared, draft
        out[0] = 0.0;
        for (0..p.rows) |i| out[1 + i] = (try p.stat(samples, .{ .sweep = @intCast(i + 1) }, &buf)) orelse if (p.m.sparse) -1.0 else return error.NoRuns;
        if (p.m.sparse) try interpolate(out[1 .. 1 + p.rows]);
        for (0..p.rows) |i| if (try p.stat(samples, .{ .recheck = @intCast(i + 1) }, &buf)) |x| {
            out[1 + i] = @min(out[1 + i], x);
        };
        const ns = p.nwide + @intFromBool(p.per_slot);
        for (0..ns) |j| out[1 + p.rows + j] = (try p.stat(samples, .{ .shared = @intCast(j) }, &buf)) orelse return error.NoRuns;
        if (p.draft) out[0] = (try p.stat(samples, .draft, &buf)) orelse return error.NoRuns;
    }

    /// Run `at` repeats an entry an earlier run timed, so dropping it leaves the entry a sample.
    pub fn repeat(p: *const Plan, at: usize) bool {
        const run = p.runs.items[at];
        for (p.runs.items[0..at]) |r| if (!r.warm and std.meta.eql(r.what, run.what)) return true;
        return false;
    }

    fn stat(p: *const Plan, samples: []const f64, what: What, buf: *[max_samples]f64) !?f64 {
        var n: usize = 0;
        for (p.runs.items, samples) |r, x| if (!r.warm and x >= 0 and std.meta.eql(r.what, what)) {
            if (n == buf.len) return error.TooManyRuns;
            buf[n] = x;
            n += 1;
        };
        if (n == 0) return null;
        return try statistic(buf[0..n], p.m.stat);
    }

    /// The shared table: per-rank microsecond ints, max over ranks, table_of, Costs.slot, wide buckets, extended.
    pub fn build(p: *const Plan, gpa: Allocator, ranks: []const []const f64) !Costs {
        const e = p.entries();
        const both = try gpa.alloc(f64, e);
        defer gpa.free(both);
        for (0..e) |i| {
            var hi: i64 = std.math.minInt(i64);
            for (ranks) |v| {
                if (v.len != e) return error.BadSamples;
                hi = @max(hi, costs_mod.roundEven(v[i] * 1000.0));
            }
            both[i] = @as(f64, @floatFromInt(hi)) / 1000.0;
        }
        const table = try tableOf(gpa, both[1 .. p.rows + 1], p.m.shape);
        defer gpa.free(table);
        var rest = both[p.rows + 1 ..];
        var per_slot: f64 = 0.0;
        if (p.per_slot) {
            per_slot = @max(0.0, rest[0] - table[7]);
            rest = rest[1..];
        }
        var pts: [wide.len]costs_mod.Point = undefined;
        for (p.wideBucketsOf(), rest, pts[0..p.nwide]) |b, t, *pt| pt.* = .{ .rows = b, .ms = t - per_slot * @as(f64, @floatFromInt(ceilDiv(b, slot_rows) - 1)) };
        return .{ .verify = try costs_mod.extend(gpa, table, pts[0..p.nwide]), .draft = both[0], .slot = per_slot };
    }
};

/// The calibration text (prose, a numbered explanation and code); calib_gpu.zig tokenizes it, first PROMPT_MAX ids.
pub const text =
    \\The committee met on Tuesday to review the quarterly results. Revenue grew by eleven percent, driven mostly
    \\by the new subscription plans, while operating costs stayed flat. Two questions remained open: whether to expand
    \\the support team before the summer, and how to price the enterprise tier for customers with more than fifty seats.
    \\
    \\Here is a short function that answers the second question from the usage data:
    \\
    \\```python
    \\def enterprise_price(seats: int, base: float = 12.0, discount: float = 0.15) -> float:
    \\    """Monthly price for a team: the first fifty seats at the base rate, the rest discounted."""
    \\    if seats <= 50:
    \\        return seats * base
    \\    return 50 * base + (seats - 50) * base * (1.0 - discount)
    \\
    \\
    \\for team in (10, 50, 120):
    \\    print(f"{team} seats: ${enterprise_price(team):,.2f} a month")
    \\```
    \\
    \\In summary, the pricing keeps small teams unchanged and rewards larger ones, and the
;
pub const prompt_max = 256;

/// Ids below `vocab` (filtered in place), the first PROMPT_MAX, or `fallbackIds` into `fb` when fewer than 16 remain.
pub fn promptIds(ids: []u32, vocab: u32, fb: *[64]u32) []const u32 {
    var n: usize = 0;
    for (ids) |t| if (t < vocab and n < prompt_max) {
        ids[n] = t;
        n += 1;
    };
    if (n >= 16) return ids[0..n];
    return fallbackIds(vocab, fb);
}

/// 64 ids spread over the vocabulary by a fixed rule.
pub fn fallbackIds(vocab: u32, out: *[64]u32) []const u32 {
    const m: u64 = @intCast(@max(@as(i64, vocab) - 2, 1));
    for (out, 0..) |*o, i| o.* = @intCast((7919 * (@as(u64, i) + 1) + 104729) % m + 1);
    return out;
}

/// Slot i's prompt is `prompt` less its last CUT x i tokens (when more than 8 remain).
pub fn cutOf(prompt_len: usize, i: u32) usize {
    const c = @as(usize, cut) * i;
    return if (prompt_len > c + 8) prompt_len - c else prompt_len;
}
