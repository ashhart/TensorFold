//! HotBP, opt-in and off by default: dual-plane routed-expert plans for speculative decode windows (host side).
const std = @import("std");
const coal4 = @import("coal4.zig");

/// A routed expert's three EXL3 projections in names.zig order: gate (w1), down (w2) and up (w3).
pub const projections = 3;

pub const Config = struct {
    /// Off unless asked for: every slot reads the pack's own plane and every expert stays resident in it.
    on: bool = false,
    /// Routed experts a layer keeps hot: resident in the pack's own (hi) plane and read there by every row.
    hot: u32 = 64,
    /// The cold (lo) plane's int16 words a 16x16 tile, 16 x bits: 32 is 2 bits; a narrower pack width is kept.
    lo_words: u16 = 32,
    /// The interior layers it may touch; DeepSeek-V4.1's last three layers feed the MTP drafter and stay exact.
    first_layer: u32 = 2,
    last_layer: u32 = 36,
    /// Leading rows that read only the hi plane: the committed root token's row stays exact by default.
    exact_rows: u32 = 1,
    /// Layers of staged hi-plane cold experts held at once: one being read while the next is filled.
    stage_depth: u32 = 2,
};

pub const Error = error{ HotBPConfig, HotBPEnergy, HotBPShape, HotBPBudget, OutOfMemory, Coal4Shape, Coal4Pick };

/// Words a tile EXL3 can store, as core/exl3_layout.zig's Group.fromShape admits them: 1 to 8 bits in half steps.
pub fn validWords(words: u16) bool {
    return words >= 16 and words <= 128 and words % 8 == 0;
}

/// A config the planner can honour: a cold width EXL3 stores, ordered layers, and at least one layer staged.
pub fn validate(cfg: Config) Error!void {
    if (!validWords(cfg.lo_words) or cfg.first_layer > cfg.last_layer or cfg.stage_depth == 0)
        return error.HotBPConfig;
}

/// The cold plane's words for a projection the pack stores at `hi` words: never wider than the pack itself.
pub fn loWords(cfg: Config, hi: u16) u16 {
    return @min(cfg.lo_words, hi);
}

/// Whether HotBP changes where this layer reads at all: on, an interior layer, and a cold expert to serve.
pub fn layerApplies(cfg: Config, layer: u32, experts: usize) bool {
    return cfg.on and layer >= cfg.first_layer and layer <= cfg.last_layer and cfg.hot < experts;
}

/// The `hot` experts with the most calibration routing energy, ties to the lower id: one bit an expert.
pub fn select(gpa: std.mem.Allocator, energy: []const f64, hot: u32) Error!std.DynamicBitSetUnmanaged {
    if (energy.len == 0 or energy.len > coal4.max_experts) return error.HotBPShape;
    if (hot > energy.len) return error.HotBPConfig;
    for (energy) |e| if (!std.math.isFinite(e) or e < 0) return error.HotBPEnergy;
    const order = try gpa.alloc(u32, energy.len);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    std.sort.pdq(u32, order, energy, struct {
        fn before(en: []const f64, a: u32, b: u32) bool {
            return en[a] > en[b] or (en[a] == en[b] and a < b);
        }
    }.before);
    var set = try std.DynamicBitSetUnmanaged.initEmpty(gpa, energy.len);
    for (order[0..hot]) |e| set.set(e);
    return set;
}

/// The share of all routing energy the hot experts carry, in [0, 1]; zero total energy of either sign gives +0.
pub fn captured(energy: []const f64, hot: *const std.DynamicBitSetUnmanaged) Error!f64 {
    if (hot.bit_length != energy.len) return error.HotBPShape;
    var top: f64 = 0;
    for (energy) |e| {
        if (!std.math.isFinite(e) or e < 0) return error.HotBPEnergy;
        top = @max(top, e);
    }
    if (top == 0) return 0;
    // Scaled by a power of two that puts the largest below 1: no sum of finite energies overflows.
    const shift = -std.math.frexp(top).exponent;
    var all: f64 = 0;
    var kept: f64 = 0;
    for (energy, 0..) |e, i| {
        if (e == 0) continue; // either signed zero adds nothing, and std's ldexp scales a zero to a nonzero value
        const scaled = std.math.ldexp(e, shift);
        all += scaled;
        if (hot.isSet(i)) kept += scaled;
    }
    return kept / all;
}

/// Where one slot's expert is read: no expert (a dropped slot), the pack's own plane, or the cold transcode.
pub const Plane = enum(u8) { none, hi, lo };

/// What one window's plan did: slots on each plane, and cold experts staged at hi for the exact rows.
pub const Stats = struct { hi: u32 = 0, lo: u32 = 0, staged: u32 = 0 };

/// Cold experts one window may stage at hi: every routed slot of the exact rows, at most every cold expert.
pub fn stageSlots(cfg: Config, k: usize, experts: usize) usize {
    if (!cfg.on or cfg.hot >= experts) return 0;
    return @min(std.math.mul(usize, cfg.exact_rows, k) catch std.math.maxInt(usize), experts - cfg.hot);
}

/// Each slot's plane in `planes` ([rows, slots]) and staged cold ids ascending in `stage`; reads the window only.
pub fn plan(
    gpa: std.mem.Allocator,
    cfg: Config,
    layer: u32,
    w: coal4.Window,
    hot: *const std.DynamicBitSetUnmanaged,
    planes: []Plane,
    stage: []i32,
) Error!Stats {
    try validate(cfg);
    try coal4.check(w);
    if (hot.bit_length != w.experts or planes.len != w.pick.len) return error.HotBPShape;
    if (hot.count() != @min(cfg.hot, w.experts) and cfg.on) return error.HotBPShape;
    if (stage.len < stageSlots(cfg, w.k, w.experts)) return error.HotBPShape;
    var stats: Stats = .{};
    for (w.pick, planes) |p, *q| {
        q.* = if (p == w.drop()) .none else .hi;
        stats.hi += @intFromBool(q.* == .hi);
    }
    if (!layerApplies(cfg, layer, w.experts)) return stats;
    var root = try std.DynamicBitSetUnmanaged.initEmpty(gpa, w.experts);
    defer root.deinit(gpa);
    const exact: usize = @min(cfg.exact_rows, w.rows);
    // Pass 1: the exact rows, even a window of only exact rows, read every expert at hi; cold ones are staged.
    for (0..exact) |r| for (w.pick[r * w.slots ..][0..w.k]) |p| if (p != w.drop()) root.set(@intCast(p));
    var it = root.iterator(.{});
    while (it.next()) |e| if (!hot.isSet(e)) {
        stage[stats.staged] = @intCast(e);
        stats.staged += 1;
    };
    // Pass 2: a draft row's routed slot reads lo only when its expert is cold and no exact row reads it.
    for (exact..w.rows) |r| for (0..w.k) |t| {
        const i = r * w.slots + t;
        if (w.pick[i] == w.drop()) continue;
        const e: usize = @intCast(w.pick[i]);
        if (hot.isSet(e) or root.isSet(e)) continue;
        planes[i] = .lo;
        stats.hi -= 1;
        stats.lo += 1;
    };
    return stats;
}

/// Routed experts' geometry on one tensor-parallel rank: names.zig splits gate and up by columns, down by rows.
pub const Geometry = struct {
    hidden: u32,
    /// The routed expert's intermediate width (moe_intermediate_size).
    width: u32,
    experts: u32,
    /// Routed slots a row.
    k: u32,
    world: u32 = 1,

    /// Tiles whole, and every rank's share of the width on 128-value Hadamard blocks, a single rank's included.
    pub fn check(g: Geometry) Error!void {
        if (g.hidden == 0 or g.width == 0 or g.hidden % 16 != 0 or g.world == 0) return error.HotBPShape;
        if (g.experts == 0 or g.experts > coal4.max_experts or g.k == 0 or g.k > coal4.max_topk or g.k > g.experts)
            return error.HotBPShape;
        const block = std.math.mul(u32, g.world, 128) catch return error.HotBPShape;
        if (g.width % block != 0) return error.HotBPShape;
    }

    /// One routed expert's trellis, suh and svh bytes on a rank at `words` a tile for gate, down and up.
    pub fn expertBytes(g: Geometry, words: [projections]u16) Error!u64 {
        try g.check();
        const tiles = (@as(u64, g.hidden) / 16) * (@as(u64, g.width) / 16 / g.world);
        // Either split keeps the hidden side's scales whole and cuts the width side's: 2 * (hidden + width/world).
        const scales = 2 * (@as(u64, g.hidden) + @as(u64, g.width) / g.world);
        var sum: u64 = 0;
        for (words) |wd| {
            if (!validWords(wd)) return error.HotBPShape;
            const trellis = tiles * 2 * wd;
            sum = std.math.add(u64, sum, std.math.add(u64, trellis, scales) catch return error.HotBPShape) catch
                return error.HotBPShape;
        }
        return sum;
    }

    /// One expert's cold-plane bytes: each projection at the cold width, or the pack's own when that is narrower.
    pub fn loBytes(g: Geometry, cfg: Config, hi: [projections]u16) Error!u64 {
        var lo: [projections]u16 = undefined;
        for (&lo, hi) |*l, h| l.* = loWords(cfg, h);
        return g.expertBytes(lo);
    }
};

/// One layer as the pack stores it: each routed expert's words a tile, and the hot set when HotBP applies.
pub const Layer = struct {
    hi: []const [projections]u16,
    hot: ?*const std.DynamicBitSetUnmanaged = null,
};

/// A rank's routed-expert bytes: hi and lo plane residents, the staging pool, and the pack-only charge to compare.
pub const Charge = struct {
    hi: u64 = 0,
    lo: u64 = 0,
    stage: u64 = 0,
    /// Every expert of every layer in the pack's own plane: what the rank holds with HotBP off.
    uniform: u64 = 0,

    pub fn total(c: Charge) u64 {
        return c.hi + c.lo + c.stage;
    }

    /// Bytes HotBP frees against the pack-only charge; zero when staging costs more than the cold plane saves.
    pub fn reclaimed(c: Charge) u64 {
        return c.uniform -| c.total();
    }
};

/// The rank's routed-expert charge, layer `i` being `layers[i]`; off or outside the interior, every expert is hi.
pub fn charge(cfg: Config, g: Geometry, layers: []const Layer) Error!Charge {
    try validate(cfg);
    try g.check();
    var c: Charge = .{};
    var widest_stage: u64 = 0;
    for (layers, 0..) |l, i| {
        if (l.hi.len != g.experts) return error.HotBPShape;
        const layer = std.math.cast(u32, i) orelse return error.HotBPShape;
        const split = layerApplies(cfg, layer, g.experts);
        if (split) {
            const hot = l.hot orelse return error.HotBPShape;
            if (hot.bit_length != g.experts or hot.count() != cfg.hot) return error.HotBPShape;
        }
        var widest_cold: u64 = 0;
        for (l.hi, 0..) |words, e| {
            const hi = try g.expertBytes(words);
            c.uniform = std.math.add(u64, c.uniform, hi) catch return error.HotBPShape;
            if (!split or l.hot.?.isSet(e)) {
                c.hi = std.math.add(u64, c.hi, hi) catch return error.HotBPShape;
            } else {
                c.lo = std.math.add(u64, c.lo, try g.loBytes(cfg, words)) catch return error.HotBPShape;
                widest_cold = @max(widest_cold, hi);
            }
        }
        if (split) {
            const slots: u64 = stageSlots(cfg, g.k, g.experts);
            widest_stage = @max(widest_stage, std.math.mul(u64, slots, widest_cold) catch return error.HotBPShape);
        }
    }
    c.stage = std.math.mul(u64, widest_stage, cfg.stage_depth) catch return error.HotBPShape;
    _ = std.math.add(u64, c.hi + c.lo, c.stage) catch return error.HotBPShape;
    return c;
}

/// `charge`, refused with HotBPBudget when the rank's routed experts and staging do not fit `budget` bytes.
pub fn admit(cfg: Config, g: Geometry, layers: []const Layer, budget: u64) Error!Charge {
    const c = try charge(cfg, g, layers);
    if (c.total() > budget) return error.HotBPBudget;
    return c;
}
