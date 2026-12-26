//! KVQSA: hybrid SWA/Global KV layout diagnostics and sparse global-layer page routing for Muse-Glimmer.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");

const Config = cfg_mod.Config;

pub const LayerLine = struct {
    index: u16,
    kind: cfg_mod.LayerKind,
    slots: u64,
    tensor_bytes: u64,
};

/// Hybrid-vs-dense KV footprint for one stream at `context` tokens.
pub const LayoutReport = struct {
    context: usize,
    chunk_rows: usize,
    layers: usize,
    full_layers: usize,
    sliding_layers: usize,
    window: usize,
    ring_slots: u64,
    stream_bytes: u64, // K+V bytes the hybrid plan reserves per stream, alignment included.
    dense_bytes: u64, // K+V bytes a dense layout (every layer at `context` slots) reserves.
    dense_over_hybrid: f64, // dense_bytes / stream_bytes: the bloat a dense fallback would pay.
    lines: [cfg_mod.max_layers]LayerLine,
    line_count: usize,
};

/// Per-stream KV layout diagnostics for `cfg` at `context` tokens and prefill chunk `chunk_rows`.
pub fn diagnose(cfg: *const Config, context: usize, chunk_rows: usize) !LayoutReport {
    const plan = try layout.kvPlanForChunk(cfg, context, chunk_rows);
    var report: LayoutReport = .{
        .context = context,
        .chunk_rows = chunk_rows,
        .layers = cfg.layers,
        .full_layers = cfg.fullCount(),
        .sliding_layers = cfg.slidingCount(),
        .window = cfg.sliding_window,
        .ring_slots = 0,
        .stream_bytes = plan.stream_bytes,
        .dense_bytes = 0,
        .dense_over_hybrid = 0,
        .lines = undefined,
        .line_count = cfg.layers,
    };
    const elem: u64 = cfg.dtype.byteSize();
    const kv_dim = try std.math.mul(u64, cfg.kv_heads, cfg.head_dim);
    const dense_tensor = try std.math.mul(u64, try std.math.mul(u64, @intCast(context), kv_dim), elem);
    var dense_cursor: u64 = 0;
    for (0..cfg.layers) |i| {
        const lp = plan.per_layer[i];
        const kind: cfg_mod.LayerKind = if (lp.is_full) .full else .sliding;
        report.lines[i] = .{
            .index = @intCast(i),
            .kind = kind,
            .slots = lp.slots,
            .tensor_bytes = lp.tensor_bytes,
        };
        if (kind == .sliding) report.ring_slots = @max(report.ring_slots, lp.slots);
        const k_off = try layout.alignUpChecked(dense_cursor, layout.kv_align);
        const v_off = try layout.alignUpChecked(try std.math.add(u64, k_off, dense_tensor), layout.kv_align);
        dense_cursor = try std.math.add(u64, v_off, dense_tensor);
    }
    report.dense_bytes = try layout.alignUpChecked(dense_cursor, layout.kv_align);
    report.dense_over_hybrid = if (report.stream_bytes == 0)
        0
    else
        @as(f64, @floatFromInt(report.dense_bytes)) / @as(f64, @floatFromInt(report.stream_bytes));
    return report;
}

/// Routing inputs for one sparse global-layer decision; sliding layers never route.
pub const RouteConfig = struct {
    page_tokens: u32 = 128, // KV positions per page; page ids index ceil(valid_tokens / page_tokens).
    top_k: u32 = 64, // Scored pages admitted per step, after sinks and pins.
    sink_pages: u32 = 1, // Leading pages always routed (attention sinks).
    pinned_recent_tokens: u32 = 512, // Trailing valid tokens whose pages are always routed (recency pin).
};

pub const Selection = struct {
    written: usize, // Pages written to `out`, ascending by page id.
    pinned: usize, // Pages admitted without scores (sinks + recency pins), including pins that did not fit `out`.
    scored: usize, // Pages admitted by score.
};

pub fn pageCount(valid_tokens: u32, page_tokens: u32) u32 {
    if (valid_tokens == 0 or page_tokens == 0) return 0;
    return 1 + (valid_tokens - 1) / page_tokens;
}

fn firstPinnedPage(valid_tokens: u32, cfg: RouteConfig) u32 {
    if (cfg.pinned_recent_tokens == 0 or valid_tokens == 0) return std.math.maxInt(u32);
    const keep = @min(valid_tokens, cfg.pinned_recent_tokens);
    return (valid_tokens - keep) / cfg.page_tokens;
}

pub const Rank = struct { page: u32, score: f32 };

/// Total order for page scores: higher first, NaN last, ties by lower page id.
fn rankBefore(_: void, a: Rank, b: Rank) bool {
    const an = std.math.isNan(a.score);
    const bn = std.math.isNan(b.score);
    if (an or bn) {
        if (an and bn) return a.page < b.page;
        return bn;
    }
    if (a.score != b.score) return a.score > b.score;
    return a.page < b.page;
}

/// Select the pages one global layer routes to; `scores` has one score per page, `out` gets ascending page ids.
pub fn selectPages(
    cfg: RouteConfig,
    valid_tokens: u32,
    scores: []const f32,
    out: []u32,
    scratch: []Rank,
    marks: []bool,
) !Selection {
    if (cfg.page_tokens == 0) return error.BadRouteConfig;
    const pages = pageCount(valid_tokens, cfg.page_tokens);
    if (scores.len != pages) return error.ScoreCount;
    const n: usize = pages;
    if (marks.len < n) return error.MarkScratch;
    const picked = marks[0..n];
    @memset(picked, false);

    var pinned: usize = 0;
    const sink_pages = @min(@as(usize, cfg.sink_pages), n);
    for (0..sink_pages) |p| {
        if (!picked[p]) {
            picked[p] = true;
            pinned += 1;
        }
    }
    const first_pin = firstPinnedPage(valid_tokens, cfg);
    if (first_pin != std.math.maxInt(u32)) {
        var p: usize = first_pin;
        while (p < n) : (p += 1) {
            if (!picked[p]) {
                picked[p] = true;
                pinned += 1;
            }
        }
    }

    const scored_budget = out.len -| pinned;
    const scored_wanted = @min(@as(usize, cfg.top_k), scored_budget);
    var scored: usize = 0;
    if (scored_wanted > 0) {
        var candidates: usize = 0;
        for (picked) |is_set| candidates += @intFromBool(!is_set);
        if (candidates > scratch.len) return error.RankScratch;
        var m: usize = 0;
        for (0..n) |p| {
            if (!picked[p]) {
                scratch[m] = .{ .page = @intCast(p), .score = scores[p] };
                m += 1;
            }
        }
        const ranked = scratch[0..m];
        std.sort.pdq(Rank, ranked, {}, rankBefore);
        for (ranked[0..@min(scored_wanted, m)]) |r| {
            picked[r.page] = true;
            scored += 1;
        }
    }

    var written: usize = 0;
    for (picked, 0..) |is_set, p| {
        if (is_set and written < out.len) {
            out[written] = @intCast(p);
            written += 1;
        }
    }
    return .{ .written = written, .pinned = pinned, .scored = scored };
}

/// Fraction of `valid_tokens` covered by one routing decision, for reports.
pub fn coverage(cfg: RouteConfig, valid_tokens: u32, sel: Selection) f64 {
    if (valid_tokens == 0) return 0;
    const covered = @min(@as(u64, valid_tokens), @as(u64, sel.written) *| @as(u64, cfg.page_tokens));
    return @as(f64, @floatFromInt(covered)) / @as(f64, @floatFromInt(valid_tokens));
}

fn fixtureConfig(layers: usize, full_every: usize) Config {
    var cfg = Config{
        .layers = layers,
        .hidden = 4096,
        .heads = 32,
        .kv_heads = 8,
        .head_dim = 128,
        .intermediate = 14336,
        .vocab = 131072,
        .max_position = 131072,
        .sliding_window = 2048,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-5,
        .qk_scale_factor = 1.0,
        .output_multiplier = 1.0,
        .final_logit_softcapping = 0.0,
    };
    for (0..layers) |i| cfg.layer_kind[i] = if (i % full_every == full_every - 1) .full else .sliding;
    return cfg;
}

test "KVQSA diagnose: dense layout pays the full-context price on every layer" {
    var cfg = fixtureConfig(8, 4);
    const report = try diagnose(&cfg, 65536, 512);
    try std.testing.expectEqual(@as(usize, 8), report.layers);
    try std.testing.expectEqual(@as(usize, 2), report.full_layers);
    try std.testing.expectEqual(@as(usize, 6), report.sliding_layers);
    for (report.lines[0..report.line_count]) |line| {
        if (line.kind == .full) {
            try std.testing.expectEqual(@as(u64, 65536), line.slots);
        } else {
            try std.testing.expectEqual(@as(u64, 2048 + 512), line.slots);
        }
    }
    try std.testing.expect(report.dense_bytes > report.stream_bytes);
    try std.testing.expect(report.dense_over_hybrid > 3.0);
}

test "KVQSA diagnose: chunk rows widen only the sliding ring" {
    var cfg = fixtureConfig(4, 4);
    const tight = try diagnose(&cfg, 8192, 1);
    const chunked = try diagnose(&cfg, 8192, 1024);
    for (chunked.lines[0..chunked.line_count]) |line| {
        if (line.kind == .sliding) {
            try std.testing.expectEqual(@as(u64, 2048 + 1024), line.slots);
        } else {
            try std.testing.expectEqual(tight.lines[line.index].slots, line.slots);
        }
    }
    try std.testing.expect(chunked.stream_bytes > tight.stream_bytes);
}

test "KVQSA selectPages: sinks, recency pins and top-K cover the budget exactly" {
    const page_tokens = 128;
    const valid: u32 = 4096;
    var scores: [32]f32 = undefined;
    for (&scores, 0..) |*s, i| s.* = @floatFromInt(i);
    const cfg = RouteConfig{ .page_tokens = page_tokens, .top_k = 4, .sink_pages = 1, .pinned_recent_tokens = 512 };
    var out: [16]u32 = undefined;
    var scratch: [32]Rank = undefined;
    var marks: [32]bool = undefined;
    const sel = try selectPages(cfg, valid, &scores, &out, &scratch, &marks);
    try std.testing.expectEqual(@as(usize, 9), sel.written);
    try std.testing.expectEqual(@as(usize, 5), sel.pinned);
    try std.testing.expectEqual(@as(usize, 4), sel.scored);
    const want = [_]u32{ 0, 24, 25, 26, 27, 28, 29, 30, 31 };
    try std.testing.expectEqualSlices(u32, &want, out[0..sel.written]);
    try std.testing.expect(coverage(cfg, valid, sel) > 0.28 and coverage(cfg, valid, sel) < 0.30);
}

test "KVQSA selectPages: NaN scores rank last and ties break by page id" {
    const scores = [_]f32{ 0.5, std.math.nan(f32), 0.5, -1.0 };
    const cfg = RouteConfig{ .page_tokens = 1, .top_k = 3, .sink_pages = 0, .pinned_recent_tokens = 0 };
    var out: [4]u32 = undefined;
    var scratch: [4]Rank = undefined;
    var marks: [4]bool = undefined;
    const sel = try selectPages(cfg, 4, &scores, &out, &scratch, &marks);
    try std.testing.expectEqual(@as(usize, 3), sel.written);
    try std.testing.expectEqual(@as(usize, 0), sel.pinned);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3 }, out[0..sel.written]);
}

test "KVQSA selectPages: budget smaller than pins keeps pins, drops scores" {
    const scores = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const cfg = RouteConfig{ .page_tokens = 1, .top_k = 8, .sink_pages = 1, .pinned_recent_tokens = 4 };
    var out: [3]u32 = undefined;
    var scratch: [8]Rank = undefined;
    var marks: [8]bool = undefined;
    const sel = try selectPages(cfg, 8, &scores, &out, &scratch, &marks);
    try std.testing.expectEqual(@as(usize, 3), sel.written);
    try std.testing.expectEqual(@as(usize, 5), sel.pinned);
    try std.testing.expectEqual(@as(usize, 0), sel.scored);
    try std.testing.expectEqualSlices(u32, &.{ 0, 4, 5 }, out[0..sel.written]);
}

test "KVQSA selectPages: refuses a score count that does not match the page count" {
    const cfg = RouteConfig{ .page_tokens = 4, .top_k = 2, .sink_pages = 0, .pinned_recent_tokens = 0 };
    var out: [4]u32 = undefined;
    var scratch: [8]Rank = undefined;
    var marks: [8]bool = undefined;
    try std.testing.expectError(error.ScoreCount, selectPages(cfg, 8, &.{ 1, 2, 3 }, &out, &scratch, &marks));
    const sel = try selectPages(cfg, 0, &.{}, &out, &scratch, &marks);
    try std.testing.expectEqual(@as(usize, 0), sel.written);
}
