//! Draft-only tree helpers: online branch calibration, confidence shift and the full-vocab tree sentinel.
const std = @import("std");
const dspark = @import("dspark.zig");

/// Sentinel a full-vocab GPU Markov tree pick writes to `cand[row * c + c - 1]`.
pub const full_tree_magic: i32 = -1462842178;

/// True when `cand` carries full-vocab multi-branch Markov tree outputs for `c >= 32`.
pub fn hasFullTree(cand: []const i32, c: usize) bool {
    return c >= 32 and cand.len >= c and cand[c - 1] == full_tree_magic;
}

extern "c" fn log(x: f64) f64;
extern "c" fn exp(x: f64) f64;

/// Moves DSpark's confidence `sigmoid(h . w + e[prev] . w_mk)` from `main_prev` to `alt_prev` in logit space.
pub fn shiftConfidence(m: dspark.Markov, main_conf: f64, main_prev: u32, alt_prev: u32) f64 {
    const cw = m.conf orelse return main_conf;
    const rank: usize = m.rank;
    if (cw.len < rank) return main_conf;
    const dim = cw.len - rank;
    if (@as(usize, main_prev) * rank + rank > m.w1.len or @as(usize, alt_prev) * rank + rank > m.w1.len) return main_conf;
    const p = @min(@max(main_conf, 1e-4), 1.0 - 1e-4);
    const logit0 = log(p / (1.0 - p));
    const em0 = m.w1[@as(usize, main_prev) * rank ..][0..rank];
    const em1 = m.w1[@as(usize, alt_prev) * rank ..][0..rank];
    var delta: f64 = 0.0;
    for (0..rank) |i| delta += (@as(f64, dspark.bf16(em1[i])) - @as(f64, dspark.bf16(em0[i]))) * @as(f64, cw[dim + i]);
    return 1.0 / (1.0 + exp(-(logit0 + delta)));
}

/// Online calibration of tree branch roots and continuations, counting only trials whose parent was accepted.
pub const TreeCal = struct {
    root_pred: f64 = 0.0,
    root_hit: f64 = 0.0,
    cont_pred: f64 = 0.0,
    cont_hit: f64 = 0.0,

    const root_prior: f64 = 6.0;
    const cont_prior: f64 = 6.0;
    const cap_obs: f64 = 160.0;

    /// Records every reached branch root and continuation step of one verified tree window.
    pub fn recordWindow(
        tc: *TreeCal,
        attach: [3]u8,
        root_tok: [3]u32,
        cond_q: [3]f64,
        cont_q: [3][5]f64,
        lens: [3]u8,
        tokens: []const u32,
        win_path: []const u32,
        main_keep: usize,
    ) void {
        for (0..3) |j| {
            if (lens[j] == 0) continue;
            const att: usize = attach[j];
            if (att >= main_keep) continue;
            const won = att + 1 < win_path.len and win_path[att + 1] != att + 1 and tokens[win_path[att + 1]] == root_tok[j];
            tc.observeRoot(cond_q[j], won);
            if (!won) continue;
            const steps = @min(@as(usize, lens[j]) - 1, cont_q[j].len);
            for (0..steps) |s| {
                const hit = att + 2 + s < win_path.len;
                tc.observeCont(cont_q[j][s], hit);
                if (!hit) break;
            }
        }
    }

    pub fn rootFactor(tc: TreeCal) f64 {
        const f = (root_prior * 1.0 + tc.root_hit) / (root_prior + tc.root_pred);
        return @min(@max(f, 0.35), 1.35);
    }

    pub fn contFactor(tc: TreeCal) f64 {
        const f = (cont_prior * 0.92 + tc.cont_hit) / (cont_prior + tc.cont_pred);
        return @min(@max(f, 0.45), 1.20);
    }

    /// One reached branch root: called only when the branch's parent was accepted.
    pub fn observeRoot(tc: *TreeCal, pred: f64, hit: bool) void {
        if (pred <= 0.0) return;
        tc.root_pred += pred;
        if (hit) tc.root_hit += 1.0;
        if (tc.root_pred > cap_obs) {
            tc.root_pred *= 0.5;
            tc.root_hit *= 0.5;
        }
    }

    /// One reached continuation step: called only when its parent node in the branch was accepted.
    pub fn observeCont(tc: *TreeCal, pred: f64, hit: bool) void {
        if (pred <= 0.0) return;
        tc.cont_pred += pred;
        if (hit) tc.cont_hit += 1.0;
        if (tc.cont_pred > cap_obs) {
            tc.cont_pred *= 0.5;
            tc.cont_hit *= 0.5;
        }
    }
};

const t = std.testing;

test "TreeCal tracks reached root and continuation outcomes without depth-0 bias" {
    var tc: TreeCal = .{};
    try t.expectApproxEqAbs(@as(f64, 1.0), tc.rootFactor(), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.92), tc.contFactor(), 1e-9);
    for (0..20) |_| tc.observeRoot(0.25, true);
    try t.expect(tc.rootFactor() > 1.2);
    for (0..20) |_| tc.observeCont(0.70, false);
    try t.expect(tc.contFactor() < 0.65);
    for (0..1000) |_| tc.observeRoot(0.9, false);
    try t.expect(tc.root_pred <= TreeCal.cap_obs);
    try t.expectApproxEqAbs(@as(f64, 0.35), tc.rootFactor(), 1e-9);
    tc.observeRoot(0.0, true);
    tc.observeCont(-1.0, true);
    try t.expect(tc.cont_hit == 0.0);
}

test "TreeCal.recordWindow counts a won branch's root and reached steps, skips unreached and losing branches" {
    var tc: TreeCal = .{};
    const tokens = [_]u32{ 100, 101, 7, 8, 9, 55 };
    // Path: row 0, then the branch root at tree row 2 (not the main row 1), then rows 3 and 4 under it.
    const path = [_]u32{ 0, 2, 3, 4 };
    const cont: [3][5]f64 = .{ .{ 0.5, 0.5, 0.5, 0.5, 0.5 }, @splat(0.25), @splat(0.25) };
    tc.recordWindow(.{ 0, 0, 3 }, .{ 7, 55, 7 }, .{ 0.5, 0.25, 0.75 }, cont, .{ 4, 1, 2 }, &tokens, &path, 2);
    // Branch 0 won and reached 2 of its 3 steps, branch 1 lost, branch 2 attaches past main_keep: no trial.
    try t.expectApproxEqAbs(@as(f64, 0.75), tc.root_pred, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 1.0), tc.root_hit, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 1.5), tc.cont_pred, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 2.0), tc.cont_hit, 1e-12);
    // A branch longer than its five recorded continuation steps reads only those five.
    var long: TreeCal = .{};
    const deep = [_]u32{ 0, 2, 3, 4, 5, 6, 7, 8, 9 };
    const toks = [_]u32{ 0, 0, 7, 0, 0, 0, 0, 0, 0, 0 };
    long.recordWindow(.{ 0, 0, 0 }, .{ 7, 0, 0 }, .{ 0.5, 0, 0 }, .{ @splat(0.1), @splat(0), @splat(0) }, .{ 200, 0, 0 }, &toks, &deep, 1);
    try t.expectApproxEqAbs(@as(f64, 0.5), long.cont_pred, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 5.0), long.cont_hit, 1e-12);
}

test "shiftConfidence keeps the confidence without a head, for the same token, and for ids past the table" {
    const rank = 32;
    var w1: [3 * rank]u16 = @splat(0);
    for (w1[rank .. 2 * rank]) |*v| v.* = 0x3f80; // bf16 1.0 for token 1
    var conf: [8 + rank]f32 = @splat(0);
    for (conf[8..]) |*v| v.* = 0.125;
    const m: dspark.Markov = .{ .w1 = &w1, .w2 = &.{}, .rank = rank, .conf = &conf };
    try t.expectApproxEqAbs(@as(f64, 0.3), shiftConfidence(.{ .w1 = &w1, .w2 = &.{}, .rank = rank }, 0.3, 0, 1), 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0.3), shiftConfidence(m, 0.3, 2, 2), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.3), shiftConfidence(m, 0.3, 0, 3), 1e-12);
    // Token 1 adds rank * 1.0 * 0.125 = 4 to the logit; token 0 back from token 1 takes it away again.
    const up = shiftConfidence(m, 0.3, 0, 1);
    const logit = @log(0.3 / 0.7) + 4.0;
    try t.expectApproxEqAbs(1.0 / (1.0 + @exp(-logit)), up, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.3), shiftConfidence(m, up, 1, 0), 1e-9);
}

test "hasFullTree reads the sentinel only in the last slot of a 32-wide row" {
    var cand: [32]i32 = @splat(-1);
    try t.expect(!hasFullTree(&cand, 32));
    cand[31] = full_tree_magic;
    try t.expect(hasFullTree(&cand, 32));
    try t.expect(!hasFullTree(cand[0..16], 16));
    try t.expect(!hasFullTree(cand[0..31], 32));
}
