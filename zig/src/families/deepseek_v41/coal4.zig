//! Coal4, opt-in and off by default: free-ride MoE coalescing of a decode window's router picks (host contract).
const std = @import("std");

/// router_gemv.cu: KMAX routed slots a row, EPL * 32 experts, GE_MAX grouped ids; members code `row * 32 + slot`.
pub const max_topk = 8;
pub const max_experts = 512;
pub const max_slots = 32;

/// Rows whose members all code in i32: the last, `(max_rows - 1) * 32 + 31`, is `maxInt(i32)`.
pub const max_rows: usize = (@as(usize, std.math.maxInt(i32)) + 1) / max_slots;

/// Whether every `row * 32 + slot` of `rows` rows fits the kernel's i32 member codes.
pub fn rowsFit(rows: usize) bool {
    return rows <= max_rows;
}

pub const Config = struct {
    /// Off unless asked for: every window keeps exact top-k routing.
    on: bool = false,
    /// Leading routed slots every row keeps; Coal4 keeps 4 of DeepSeek-V4.1's 6.
    mandatory: u8 = 4,
    /// The interior layers it may touch; DeepSeek-V4.1's last three layers feed the MTP drafter and stay exact.
    first_layer: u32 = 2,
    last_layer: u32 = 36,
    /// Leading rows that keep every slot: the committed root token's row stays exact by default.
    exact_rows: u32 = 1,
};

/// One window's router output, in router_gemv.cu's layout; Coal4 rewrites `pick` and `wts` in place.
pub const Window = struct {
    pick: []i32,
    wts: []f32,
    rows: usize,
    /// Routed slots a row.
    k: usize,
    /// `k`, or `k + 1` with the shared expert last.
    slots: usize,
    /// Routed experts: ids 0 .. experts - 1, the shared expert `experts`.
    experts: usize,

    /// The prune's drop marker: the grouping table's size, which no grouped id reaches.
    pub fn drop(w: Window) i32 {
        return @intCast(w.experts + 1);
    }
};

pub const Error = error{ Coal4Shape, Coal4Pick, OutOfMemory };

/// What one window's pass did: tail slots kept because their expert was active, and tail slots dropped.
pub const Stats = struct { rode: u32 = 0, dropped: u32 = 0 };

/// A window's layout and picks as the router writes them: distinct routed ids a row, the shared id last.
pub fn check(w: Window) error{ Coal4Shape, Coal4Pick }!void {
    if (w.k == 0 or w.k > max_topk or w.experts == 0 or w.experts > max_experts) return error.Coal4Shape;
    if (w.slots != w.k and w.slots != w.k + 1) return error.Coal4Shape;
    if (!rowsFit(w.rows)) return error.Coal4Shape;
    const n = std.math.mul(usize, w.rows, w.slots) catch return error.Coal4Shape;
    if (w.pick.len != n or w.wts.len != n) return error.Coal4Shape;
    for (0..w.rows) |r| {
        const row = w.pick[r * w.slots ..][0..w.slots];
        for (row[0..w.k], 0..) |p, t| {
            if (p == w.drop()) continue;
            if (p < 0 or p >= w.experts) return error.Coal4Pick;
            for (row[0..t]) |q| if (q == p) return error.Coal4Pick;
        }
        if (w.slots > w.k and row[w.k] != w.experts) return error.Coal4Pick;
    }
}

/// Whether Coal4 touches this window at all: on, an interior layer, a tail to drop and a row it may drop from.
pub fn applies(cfg: Config, layer: u32, w: Window) bool {
    if (!cfg.on or layer < cfg.first_layer or layer > cfg.last_layer) return false;
    return cfg.mandatory < w.k and w.rows > cfg.exact_rows and w.rows >= 2;
}

/// Active experts keep later slots that ride on them, others drop unscaled; off or not applicable, no byte moves.
pub fn apply(gpa: std.mem.Allocator, cfg: Config, layer: u32, w: Window) Error!Stats {
    try check(w);
    if (!applies(cfg, layer, w)) return .{};
    var active = try std.DynamicBitSetUnmanaged.initEmpty(gpa, w.experts);
    defer active.deinit(gpa);
    // Pass 1: every expert the window reads anyway, mandatory slots and the exact rows' whole rows.
    for (0..w.rows) |r| {
        const keep = if (r < cfg.exact_rows) w.k else cfg.mandatory;
        for (w.pick[r * w.slots ..][0..keep]) |p| if (p != w.drop()) active.set(@intCast(p));
    }
    // Pass 2: the other rows' tails ride on an active expert or drop.
    var stats: Stats = .{};
    for (cfg.exact_rows..w.rows) |r| for (cfg.mandatory..w.k) |t| {
        const i = r * w.slots + t;
        if (w.pick[i] == w.drop()) continue;
        if (active.isSet(@intCast(w.pick[i]))) {
            stats.rode += 1;
        } else {
            w.pick[i] = w.drop();
            w.wts[i] = 0.0;
            stats.dropped += 1;
        }
    };
    return stats;
}

/// router_gemv.cu's folded grouping: distinct ids below `ge` ascending, each with its members in flat pick order.
pub const Groups = struct {
    ids: []i32,
    /// `starts[g] .. starts[g + 1]` index `members` for `ids[g]`.
    starts: []usize,
    /// `row * 32 + slot`, as the kernel codes them.
    members: []i32,

    pub fn deinit(g: Groups, gpa: std.mem.Allocator) void {
        gpa.free(g.ids);
        gpa.free(g.starts);
        gpa.free(g.members);
    }

    pub fn of(g: Groups, i: usize) []const i32 {
        return g.members[g.starts[i]..g.starts[i + 1]];
    }
};

/// The router tail's grouping of `pick` ([rows, slots]) over a `ge`-entry table: what the expert kernels read.
pub fn group(gpa: std.mem.Allocator, pick: []const i32, slots: usize, ge: usize) Error!Groups {
    if (slots == 0 or slots > max_slots or pick.len % slots != 0 or ge == 0 or ge > max_experts + 1)
        return error.Coal4Shape;
    if (!rowsFit(pick.len / slots)) return error.Coal4Shape;
    const count = try gpa.alloc(usize, ge);
    defer gpa.free(count);
    @memset(count, 0);
    var total: usize = 0;
    for (pick) |p| if (p >= 0 and p < ge) {
        count[@intCast(p)] += 1;
        total += 1;
    };
    var distinct: usize = 0;
    for (count) |c| distinct += @intFromBool(c > 0);
    const ids = try gpa.alloc(i32, distinct);
    errdefer gpa.free(ids);
    const starts = try gpa.alloc(usize, distinct + 1);
    errdefer gpa.free(starts);
    const members = try gpa.alloc(i32, total);
    errdefer gpa.free(members);
    // `place[e]`: the next member index of expert e; ids ascend, members follow flat pick order.
    const place = try gpa.alloc(usize, ge);
    defer gpa.free(place);
    var g: usize = 0;
    var at: usize = 0;
    for (count, 0..) |c, e| if (c > 0) {
        ids[g] = @intCast(e);
        starts[g] = at;
        place[e] = at;
        at += c;
        g += 1;
    };
    starts[distinct] = total;
    for (pick, 0..) |p, i| if (p >= 0 and p < ge) {
        const e: usize = @intCast(p);
        members[place[e]] = @intCast((i / slots) * 32 + i % slots);
        place[e] += 1;
    };
    return .{ .ids = ids, .starts = starts, .members = members };
}
