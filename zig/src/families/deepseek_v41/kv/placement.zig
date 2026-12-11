//! TF_CUDA_CARVEOUT=1: first-fit placement of a pool of any size, so a largest-pool hint is checked at its own size.

const std = @import("std");
const cuda = @import("cuda");
const sessions = @import("sessions");
const budget = @import("budget.zig");
const Spans = cuda.carveout.Spans;

/// What DevicePool.init places in a carveout: the families in order (unnamed), page, TP world, the free spans (a copy).
pub const Placement = struct {
    fams: [32]sessions.Family = undefined,
    n: usize = 0,
    page: u32,
    world: u32,
    spans: Spans,

    pub fn of(layout: sessions.Layout, world: u32, spans: Spans) Placement {
        var p: Placement = .{ .page = layout.page, .world = world, .spans = spans };
        for (layout.families) |f| {
            p.fams[p.n] = .{ .name = "", .ratio = f.ratio, .row_bytes = f.row_bytes, .split = f.split };
            p.n += 1;
        }
        return p;
    }

    /// The families and page as serveCheck prices them.
    pub fn poolLayout(p: *const Placement) sessions.Layout {
        return .{ .families = p.fams[0..p.n], .page = p.page };
    }

    /// Bytes a `tokens` pool places in the spans (Pool.familyTensorPages and DevicePool.carvedBytes, no pool built).
    pub fn carved(p: *const Placement, tokens: u64) u64 {
        var spans = p.spans;
        const npages = tokens / p.page;
        var n: u64 = 0;
        for (p.fams[0..p.n]) |f| {
            const pages = if (f.split and p.world > 1) npages / p.world + 2 else npages + 1;
            const len = pages * f.pageBytes(p.page);
            if (spans.take(len) != null) n += len;
        }
        return n;
    }

    /// The most any pool can place: the spans' free bytes.
    pub fn cap(p: *const Placement) u64 {
        return p.spans.free();
    }
};

/// The load-time hint: the largest whole-page pool that passes serveCheck with its own placement (0: none).
pub fn largestAtLoad(k: budget.Knobs, m: budget.Measured, p: *const Placement) u64 {
    const layout = p.poolLayout();
    const world = p.world;
    const step = stepOf(layout, world);
    const per = budget.tokenBytes(layout, world);
    // no pool past this fits even with the whole carveout carved; one more step covers rounding
    var tokens = budget.largestPool(m.avail_gib + gib(p.cap()), m.terms, k.hard_gib, per) / step * step + step;
    while (tokens > 0) : (tokens -= step) {
        var at = m;
        at.carved = p.carved(tokens);
        if (budget.serveCheck(k, at, layout, world, tokens).ok) return tokens;
    }
    return 0;
}

/// The post-boot hint: the largest whole-page pool whose device part leaves the measured worst point >= hard.
pub fn largestAfterBoot(worst: f64, hard: f64, device_gib: f64, p: *const Placement) u64 {
    const layout = p.poolLayout();
    const world = p.world;
    const step = stepOf(layout, world);
    const per = budget.tokenBytes(layout, world);
    const room = @max(0.0, worst - hard + device_gib + gib(p.cap()));
    var tokens = @as(u64, @intFromFloat(@floor(room * budget.GiB / per))) / step * step + step;
    while (tokens > 0) : (tokens -= step) if (worst - (deviceGib(p, tokens) - device_gib) >= hard) return tokens;
    return 0;
}

/// GiB of a `tokens` pool outside the carveout, as serveCheck charges it.
fn deviceGib(p: *const Placement, tokens: u64) f64 {
    const bytes = budget.poolBytes(p.poolLayout(), p.world, tokens);
    return gib(bytes - @min(p.carved(tokens), bytes));
}

/// Tokens in a whole page of every residue (serveCheck's step).
fn stepOf(layout: sessions.Layout, world: u32) u64 {
    var split = false;
    for (layout.families) |f| split = split or (f.split and world > 1);
    return @as(u64, layout.page) * (if (split) world else 1);
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / budget.GiB;
}

/// The three published config fields of #3592's checkpoint: 40 layers, KV sources 2/8/14/20, 43 compress ratios.
const Pinned = struct {
    layers: u32 = 40,
    const ratios = [43]u32{ 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0 };
    pub fn isKvSource(_: Pinned, layer: u32) bool {
        return layer == 2 or layer == 8 or layer == 14 or layer == 20;
    }
    pub fn compressRatio(_: Pinned, layer: u32) u32 {
        return ratios[layer];
    }
};

const testing = std.testing;
const layout_mod = @import("layout.zig");

test "placement at any size matches DevicePool.carvedBytes over the real pool" {
    var l = try layout_mod.Layout.fromConfig(Pinned{}, .{ .split = true });
    const spans: Spans = .{ .size = 1792 << 20 };
    const p = Placement.of(l.pool(), 2, spans);
    var c: cuda.Carveout = .{ .d = undefined, .fd = -1, .handle = 0, .host = undefined, .dev = 0, .flags = 0, .spans = spans };
    for ([_]u64{ 512, 3_000_320, 9_809_408, 10_072_064 }) |tokens| {
        var pool = try sessions.Pool.init(testing.allocator, l.pool(), tokens, 2, 0);
        defer pool.deinit();
        try testing.expectEqual(@import("device.zig").DevicePool.carvedBytes(&pool, &c), p.carved(tokens));
    }
    try testing.expectEqual(@as(u64, 1_710_664_704), p.carved(3_000_320)); // 3 comp + 2 index tensors
    try testing.expectEqual(@as(u64, 1_470_670_848), p.carved(10_072_064)); // the first comp tensor alone
}

// the pinned fields, FP8, TP=2 split, rank 0, an empty 1792 MiB carveout, 11.25 GiB available, growth 0, dip 0.9
fn stated(spans_size: usize) struct { k: budget.Knobs, m: budget.Measured, l: layout_mod.Layout, p: Placement } {
    var l = layout_mod.Layout.fromConfig(Pinned{}, .{ .split = true }) catch unreachable;
    const p = Placement.of(l.pool(), 2, .{ .size = spans_size });
    return .{ .k = .{ .hard_gib = 2.0 }, .m = .{ .rank = 0, .avail_gib = 11.25, .terms = .{ .growth = 0, .dip = 0.9 } }, .l = l, .p = p };
}

/// The hint as #3592's head gave it: the current pool's carved bytes carried to every size.
fn carriedHint(s: anytype, current: u64) u64 {
    var m = s.m;
    m.carved = s.p.carved(current);
    var l = s.l;
    return budget.serveCheck(s.k, m, l.pool(), 2, current).largest_paged;
}

/// bootCheck's Measured: the current pool's carved bytes, which the admission decision uses.
fn atCurrent(s: anytype) budget.Measured {
    var m = s.m;
    m.carved = s.p.carved(3_000_320);
    return m;
}

fn passes(s: anytype, tokens: u64) bool {
    var m = s.m;
    m.carved = s.p.carved(tokens);
    var l = s.l;
    return budget.serveCheck(s.k, m, l.pool(), 2, tokens).ok;
}

test "the largest-pool hint recomputes placement at its own size (the 10,072,064-token case)" {
    var s = stated(1792 << 20);
    try testing.expectEqual(@as(u64, 10_072_064), carriedHint(s, 3_000_320)); // the carried figure
    try testing.expect(!passes(s, 10_072_064)); // which the load-time check refuses (worst 1.78 GiB)
    const hint = largestAtLoad(s.k, atCurrent(s), &s.p);
    try testing.expectEqual(@as(u64, 9_809_408), hint);
    try testing.expect(passes(s, hint));
    try testing.expect(!passes(s, hint + 512));
}

test "a planted control: a 64 MiB carveout holds no tensor at either size, so the carried figure is right" {
    var s = stated(64 << 20);
    try testing.expectEqual(@as(u64, 0), s.p.carved(3_000_320));
    const old = carriedHint(s, 3_000_320);
    try testing.expectEqual(@as(u64, 8_458_240), old);
    try testing.expect(passes(s, old));
    try testing.expectEqual(old, largestAtLoad(s.k, atCurrent(s), &s.p));
    try testing.expect(!passes(s, old + 512));
}

test "a 16 GiB carveout: the carried figure passes but is not the largest at its own placement" {
    var s = stated(16 << 30);
    const old = carriedHint(s, 3_000_320);
    try testing.expectEqual(@as(u64, 11_458_560), old);
    try testing.expect(passes(s, old));
    const hint = largestAtLoad(s.k, atCurrent(s), &s.p);
    try testing.expectEqual(@as(u64, 22_368_768), hint);
    try testing.expect(passes(s, hint));
    try testing.expect(!passes(s, hint + 512));
}

test "the post-boot hint holds the measured worst point and reprices placement at each size" {
    var s = stated(1792 << 20);
    const pool = budget.poolBytes(s.l.pool(), 2, 3_000_320);
    const device_gib = gib(pool - s.p.carved(3_000_320));
    // measured worst = the load-time prediction: the same pool is the largest at its own placement
    const worst = budget.worstAt(11.25, device_gib, .{ .growth = 0, .dip = 0.9 });
    try testing.expectEqual(@as(u64, 9_809_408), largestAfterBoot(worst, 2.0, device_gib, &s.p));
    // the carried estimate (pool + room at the full price, the placement held): its whole pages fail the check
    const carried = budget.afterBoot(11.25, device_gib, 11.25 - device_gib, 0, 0.9, 2.0, 3_000_320, 1060).largest;
    try testing.expectEqual(@as(u64, 10_072_083), carried);
    try testing.expect(!passes(s, carried / 512 * 512));
}
