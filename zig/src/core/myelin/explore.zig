//! Continuous evolutionary foraging: zero-duplicate visited memory, multi-gene leaps, and space exhaustion proof.
const std = @import("std");
const fg = @import("genome.zig");
const pol = @import("policy.zig");

pub const visited_cap: usize = 512;
pub const visited_mask: usize = visited_cap - 1;
pub const max_explored_per_shape: u16 = 384;

/// Fixed-size zero-allocation hash table of packed u32 genome fingerprints (never retries a dead-end genome).
pub const VisitedSet = struct {
    slots: [visited_cap]u32 = @splat(0),
    count: u16 = 0,

    pub fn reset(v: *VisitedSet) void {
        @memset(&v.slots, 0);
        v.count = 0;
    }

    pub fn contains(v: *const VisitedSet, g: fg.Genome) bool {
        const key = g.pack();
        var idx = hashSlot(key);
        for (0..visited_cap) |_| {
            const cur = v.slots[idx];
            if (cur == 0) return false;
            if (cur == key) return true;
            idx = (idx + 1) & visited_mask;
        }
        return false;
    }

    pub fn insert(v: *VisitedSet, g: fg.Genome) bool {
        if (v.count >= max_explored_per_shape) return false;
        const key = g.pack();
        var idx = hashSlot(key);
        for (0..visited_cap) |_| {
            const cur = v.slots[idx];
            if (cur == key) return false;
            if (cur == 0) {
                v.slots[idx] = key;
                v.count += 1;
                return true;
            }
            idx = (idx + 1) & visited_mask;
        }
        return false;
    }

    fn hashSlot(key: u32) usize {
        const mixed = (key ^ (key >> 16)) *% 0x45d9f3b;
        return @as(usize, mixed ^ (mixed >> 16)) & visited_mask;
    }
};

pub const ForageProposal = struct {
    genome: fg.Genome,
    origin: pol.JobOrigin,
    donor_id: u32 = 0,
};

const TileMode = struct { rm: u8 = 1, sg_m: u8 = 1, tn: u8 = 1, compact_m1: bool = false };

const prefill_tiles = [_]TileMode{
    .{ .rm = 1, .tn = 1 },
    .{ .rm = 1, .tn = 2 },
    .{ .rm = 1, .tn = 4 },
    .{ .rm = 2, .tn = 1 },
    .{ .rm = 2, .tn = 2 },
    .{ .rm = 4, .tn = 1 },
    .{ .sg_m = 2, .tn = 1 },
    .{ .sg_m = 2, .tn = 2 },
    .{ .sg_m = 4, .tn = 1 },
    .{ .sg_m = 4, .tn = 2 },
};

const decode_m1_tiles = [_]TileMode{
    .{ .tn = 1, .compact_m1 = false },
    .{ .tn = 2, .compact_m1 = false },
    .{ .tn = 1, .compact_m1 = true },
    .{ .tn = 2, .compact_m1 = true },
    .{ .tn = 4, .compact_m1 = true },
};

const decode_batch_tiles = [_]TileMode{
    .{ .tn = 1, .compact_m1 = false },
    .{ .tn = 2, .compact_m1 = false },
    .{ .tn = 4, .compact_m1 = false },
};

const pf_vals = [_]u8{ 0, 1, 2 };
const unroll_vals = [_]u8{ 0, 2, 4 };
const swizzle_vals = [_]u8{ 1, 2, 4, 8 };
const sk_vals_all = [_]u8{ 0, 1, 2, 4, 8 };

/// Counts the exact number of valid reachable genomes for a pathway under its current row regime.
pub fn countReachable(key: fg.ShapeKey, last_rows: u32, allow_sk: bool) u16 {
    var total: u32 = 0;
    const tiles = tilesFor(key, last_rows);
    const swizzles: []const u8 = if (key.phase == .prefill) &swizzle_vals else &.{1};
    const longs = longDispatchVals(key);
    const ixs_opts: []const bool = if (key.phase == .decode and !key.external_sums) &.{ false, true } else &.{false};
    const sk_opts: []const u8 = if (allow_sk) &sk_vals_all else &.{0};
    for (tiles) |t| {
        for (pf_vals) |pf| {
            for (unroll_vals) |ur| {
                for (swizzles) |sw| {
                    for (longs) |ld| {
                        for (ixs_opts) |ix| {
                            for ([_]bool{ false, true }) |mtg| {
                                for (sk_opts) |sk| {
                                    if (sk == key.sk) continue;
                                    const g: fg.Genome = .{
                                        .rm = t.rm,
                                        .sg_m = t.sg_m,
                                        .tn = t.tn,
                                        .pf = pf,
                                        .unroll = ur,
                                        .swizzle = sw,
                                        .inline_sums = ix,
                                        .max_tg = mtg,
                                        .long_dispatch = ld,
                                        .compact_m1 = t.compact_m1,
                                        .sk_override = sk,
                                    };
                                    if (g.isValid(key, allow_sk)) total += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return @intCast(@min(total, max_explored_per_shape));
}

/// Proposes the next never-before-tested evolutionary candidate (Elite/Hall crossover -> multi-gene leap -> sweep).
pub fn nextForageCandidate(
    key: fg.ShapeKey,
    last_rows: u32,
    allow_sk: bool,
    champion: fg.Genome,
    elites: []const fg.Genome,
    hall: []const pol.HallEntry,
    visited: *const VisitedSet,
    rng_state: *u64,
) ?ForageProposal {
    if (visited.count >= max_explored_per_shape) return null;

    var bred: [8]fg.Genome = undefined;
    for (elites) |el| {
        if (el.eql(champion)) continue;
        const nb = fg.Genome.crossoverBreed(key, champion, el, allow_sk, &bred);
        for (bred[0..nb]) |cand| {
            if (isAllowedRegime(cand, key, last_rows) and !visited.contains(cand)) {
                return .{ .genome = cand, .origin = .breed };
            }
        }
    }
    if (elites.len >= 3) {
        const nb = fg.Genome.crossoverBreed(key, elites[1], elites[2], allow_sk, &bred);
        for (bred[0..nb]) |cand| {
            if (isAllowedRegime(cand, key, last_rows) and !visited.contains(cand)) {
                return .{ .genome = cand, .origin = .breed };
            }
        }
    }
    for (hall) |he| {
        if (isAllowedRegime(he.genome, key, last_rows) and he.genome.isValid(key, allow_sk) and !visited.contains(he.genome)) {
            return .{ .genome = he.genome, .origin = .transfer, .donor_id = he.source_id };
        }
        const nb = fg.Genome.crossoverBreed(key, champion, he.genome, allow_sk, &bred);
        for (bred[0..nb]) |cand| {
            if (isAllowedRegime(cand, key, last_rows) and !visited.contains(cand)) {
                return .{ .genome = cand, .origin = .breed, .donor_id = he.source_id };
            }
        }
    }

    for (0..28) |attempt| {
        const flips: usize = if (attempt < 16) 2 else 3;
        const cand = mutateMulti(champion, key, last_rows, allow_sk, flips, attempt >= 20, rng_state);
        if (cand.isValid(key, allow_sk) and isAllowedRegime(cand, key, last_rows) and !visited.contains(cand)) {
            return .{ .genome = cand, .origin = .forage };
        }
    }

    return deterministicSweep(key, last_rows, allow_sk, visited, nextRand(rng_state));
}

fn mutateMulti(base: fg.Genome, key: fg.ShapeKey, last_rows: u32, allow_sk: bool, flips: usize, escape_tile: bool, rng: *u64) fg.Genome {
    var g = base;
    const tiles = tilesFor(key, last_rows);
    if (escape_tile and tiles.len > 1) {
        const t = tiles[@intCast(nextRand(rng) % tiles.len)];
        g.rm = t.rm;
        g.sg_m = t.sg_m;
        g.tn = t.tn;
        g.compact_m1 = t.compact_m1;
    }
    const max_gene: u64 = if (allow_sk) 7 else 6;
    for (0..flips) |_| {
        switch (nextRand(rng) % max_gene) {
            0 => {
                const t = tiles[@intCast(nextRand(rng) % tiles.len)];
                g.rm = t.rm;
                g.sg_m = t.sg_m;
                g.tn = t.tn;
                g.compact_m1 = t.compact_m1;
            },
            1 => g.pf = pf_vals[@intCast(nextRand(rng) % pf_vals.len)],
            2 => g.unroll = unroll_vals[@intCast(nextRand(rng) % unroll_vals.len)],
            3 => g.max_tg = !g.max_tg,
            4 => if (key.phase == .prefill) {
                g.swizzle = swizzle_vals[@intCast(nextRand(rng) % swizzle_vals.len)];
            } else if (!key.external_sums) {
                g.inline_sums = !g.inline_sums;
            } else {
                g.pf = pf_vals[@intCast(nextRand(rng) % pf_vals.len)];
            },
            5 => if (key.phase == .prefill) {
                g.long_dispatch = !g.long_dispatch;
            } else if (last_rows <= 1) {
                g.compact_m1 = !g.compact_m1;
            } else {
                g.tn = if (g.tn == 2) 1 else 2;
            },
            else => {
                const sk = sk_vals_all[@intCast(nextRand(rng) % sk_vals_all.len)];
                g.sk_override = if (sk == key.sk) 0 else sk;
            },
        }
    }
    return g;
}

fn deterministicSweep(key: fg.ShapeKey, last_rows: u32, allow_sk: bool, visited: *const VisitedSet, start_seed: u64) ?ForageProposal {
    const tiles = tilesFor(key, last_rows);
    const swizzles: []const u8 = if (key.phase == .prefill) &swizzle_vals else &.{1};
    const longs = longDispatchVals(key);
    const ixs_opts: []const bool = if (key.phase == .decode and !key.external_sums) &.{ false, true } else &.{false};
    const sk_opts: []const u8 = if (allow_sk) &sk_vals_all else &.{0};
    const t_off = @as(usize, @intCast(start_seed % tiles.len));
    for (0..tiles.len) |ti| {
        const t = tiles[(ti + t_off) % tiles.len];
        for (pf_vals) |pf| {
            for (unroll_vals) |ur| {
                for (swizzles) |sw| {
                    for (longs) |ld| {
                        for (ixs_opts) |ix| {
                            for ([_]bool{ false, true }) |mtg| {
                                for (sk_opts) |sk| {
                                    if (sk == key.sk) continue;
                                    const g: fg.Genome = .{
                                        .rm = t.rm,
                                        .sg_m = t.sg_m,
                                        .tn = t.tn,
                                        .pf = pf,
                                        .unroll = ur,
                                        .swizzle = sw,
                                        .inline_sums = ix,
                                        .max_tg = mtg,
                                        .long_dispatch = ld,
                                        .compact_m1 = t.compact_m1,
                                        .sk_override = sk,
                                    };
                                    if (g.isValid(key, allow_sk) and !visited.contains(g)) {
                                        return .{ .genome = g, .origin = .forage };
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return null;
}

fn longDispatchVals(key: fg.ShapeKey) []const bool {
    return if (key.phase == .prefill) &.{ false, true } else &.{false};
}

fn tilesFor(key: fg.ShapeKey, last_rows: u32) []const TileMode {
    if (key.phase == .prefill) return &prefill_tiles;
    return if (last_rows <= 1) &decode_m1_tiles else &decode_batch_tiles;
}

fn isAllowedRegime(g: fg.Genome, key: fg.ShapeKey, last_rows: u32) bool {
    if (key.phase == .decode and last_rows > 1 and g.compact_m1) return false;
    return true;
}

fn nextRand(state: *u64) u64 {
    var x = if (state.* == 0) 0x9e3779b97f4a7c15 else state.*;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state.* = x;
    return x;
}

test "explore: visited dedup, hall breeding, and full space exhaustion proof" {
    const key = fg.ShapeKey{ .n = 5120, .k = 5120, .bits = 4, .group = 64, .sk = 4, .phase = .decode, .external_sums = true };
    const total = countReachable(key, 16, false);
    try std.testing.expectEqual(@as(u16, 48), total);

    var visited: VisitedSet = .{};
    const base = fg.Genome.baseline(false);
    try std.testing.expect(visited.insert(base));
    try std.testing.expect(!visited.insert(base));

    var rng: u64 = 42;
    var hall: pol.HallOfFame = .{};
    hall.record(.decode_batch, .{ .tn = 2, .pf = 0, .unroll = 4, .max_tg = true }, 7.5, 2);

    var found: u16 = 1;
    while (nextForageCandidate(key, 16, false, base, &.{}, hall.slice(.decode_batch), &visited, &rng)) |prop| {
        try std.testing.expect(prop.genome.isValid(key, false));
        try std.testing.expect(!prop.genome.compact_m1);
        try std.testing.expect(visited.insert(prop.genome));
        found += 1;
        try std.testing.expect(found <= total);
    }
    try std.testing.expectEqual(total, found);
}
