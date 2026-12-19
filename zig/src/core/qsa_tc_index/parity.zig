//! ULP/relative score parity, masked-cell sentinel checks, and deterministic top-K block agreement for QSA.
const std = @import("std");
const tp = @import("tile_plan.zig");

pub const Error = tp.Error;

pub const ParityStats = struct {
    checked_cells: usize = 0,
    exact_zero_ulp: usize = 0,
    max_ulp: u32 = 0,
    max_abs_err: f64 = 0.0,
    max_rel_err: f64 = 0.0,
};

pub const TopKAgreement = struct {
    k: usize,
    exact_rank_matches: usize,
    set_overlap: usize,
};

fn floatToOrdered(x: f32) i64 {
    if (x == 0.0) return 0;
    const bits: u32 = @bitCast(x);
    if ((bits & 0x8000_0000) != 0) {
        return -@as(i64, @intCast(bits & 0x7FFF_FFFF));
    }
    return @as(i64, @intCast(bits));
}

/// Exact IEEE-754 ULP distance between two finite f32 values (`+0.0` and `-0.0` have distance `0`).
pub fn ulpDistance(a: f32, b: f32) Error!u32 {
    if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteInput;
    const oa = floatToOrdered(a);
    const ob = floatToOrdered(b);
    const diff = if (oa >= ob) oa - ob else ob - oa;
    return @intCast(diff);
}

/// Compares `cand` against `ref` strictly across unmasked `(r, b)` QSA cells (`complete > top and b < complete`).
pub fn compareScores(
    ref: []const f32,
    cand: []const f32,
    rows: usize,
    nb: usize,
    pos0: usize,
    ratio: usize,
    top: usize,
) Error!ParityStats {
    if (rows == 0 or nb == 0) return error.InvalidShape;
    const need = std.math.mul(usize, rows, nb) catch return error.DimensionOverflow;
    if (ref.len < need or cand.len < need) return error.BufferSizeMismatch;

    var stats: ParityStats = .{};
    for (0..rows) |r| {
        const complete = try tp.completeBlocks(pos0, r, ratio);
        if (complete <= top) continue;
        if (complete > nb) return error.BufferSizeMismatch;
        for (0..complete) |b| {
            const idx = r * nb + b;
            const rv = ref[idx];
            const cv = cand[idx];
            const ulp = try ulpDistance(rv, cv);
            const abs_err = @abs(@as(f64, rv) - @as(f64, cv));
            const denom = @max(@abs(@as(f64, rv)), 1.0e-30);
            const rel_err = if (abs_err == 0.0) 0.0 else abs_err / denom;
            stats.checked_cells += 1;
            if (ulp == 0) stats.exact_zero_ulp += 1;
            if (ulp > stats.max_ulp) stats.max_ulp = ulp;
            if (abs_err > stats.max_abs_err) stats.max_abs_err = abs_err;
            if (rel_err > stats.max_rel_err) stats.max_rel_err = rel_err;
        }
    }
    return stats;
}

/// Verifies every masked QSA cell (`complete <= top` or `b >= complete`) still equals `sentinel_bits`.
pub fn verifyMaskedUntouched(
    sc: []const f32,
    rows: usize,
    nb: usize,
    pos0: usize,
    ratio: usize,
    top: usize,
    sentinel_bits: u32,
) Error!usize {
    if (rows == 0 or nb == 0) return error.InvalidShape;
    const need = std.math.mul(usize, rows, nb) catch return error.DimensionOverflow;
    if (sc.len < need) return error.BufferSizeMismatch;

    var masked_count: usize = 0;
    for (0..rows) |r| {
        const complete = try tp.completeBlocks(pos0, r, ratio);
        const start_masked: usize = if (complete <= top) 0 else @min(complete, nb);
        for (start_masked..nb) |b| {
            const got_bits: u32 = @bitCast(sc[r * nb + b]);
            if (got_bits != sentinel_bits) return error.ScoreMismatch;
            masked_count += 1;
        }
    }
    return masked_count;
}

const ScoredIdx = struct {
    score: f32,
    idx: u32,
};

fn betterBlock(_: void, a: ScoredIdx, b: ScoredIdx) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.idx < b.idx;
}

/// Selects top-`k` block indices from `scores_row[0..complete]` (descending score, ascending index tie-break).
pub fn selectTopKBlocks(
    allocator: std.mem.Allocator,
    scores_row: []const f32,
    complete: usize,
    k: usize,
    out_indices: []u32,
) Error!void {
    if (k == 0 or complete == 0 or k > complete) return error.InvalidShape;
    if (scores_row.len < complete or out_indices.len < k) return error.BufferSizeMismatch;
    if (complete > std.math.maxInt(u32)) return error.DimensionOverflow;

    for (scores_row[0..complete]) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }

    const items = try allocator.alloc(ScoredIdx, complete);
    defer allocator.free(items);
    for (0..complete) |i| {
        items[i] = .{ .score = scores_row[i], .idx = @intCast(i) };
    }
    std.mem.sort(ScoredIdx, items, {}, betterBlock);
    for (0..k) |i| out_indices[i] = items[i].idx;
}

/// Computes rank-exact and unordered set-overlap agreement between two top-`k` selections.
pub fn compareTopK(ref_top: []const u32, cand_top: []const u32) Error!TopKAgreement {
    if (ref_top.len == 0 or ref_top.len != cand_top.len) return error.InvalidShape;
    var rank_matches: usize = 0;
    var set_overlap: usize = 0;
    for (ref_top, cand_top, 0..) |r_idx, c_idx, i| {
        for (ref_top[0..i]) |prev| if (prev == r_idx) return error.InvalidShape;
        for (cand_top[0..i]) |prev| if (prev == c_idx) return error.InvalidShape;
        if (r_idx == c_idx) rank_matches += 1;
        for (cand_top) |other| {
            if (other == r_idx) {
                set_overlap += 1;
                break;
            }
        }
    }
    return .{
        .k = ref_top.len,
        .exact_rank_matches = rank_matches,
        .set_overlap = set_overlap,
    };
}
