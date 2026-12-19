//! Throughput-optimal cost-model draft tree and block verify-window selector (<2 us on CPU).
const std = @import("std");

pub const max_draft_nodes: usize = 15;
pub const max_candidates: usize = 160;

pub const Candidate = struct {
    token: u32,
    parent: i32,
    depth: u32,
    cum_p: f32,
};

pub const Selection = struct {
    count: usize = 0,
    order: [max_draft_nodes]u32 = @splat(0),
    expected_tokens: f32 = 1.0,
    expected_tps: f32 = 0.0,
};

/// Picks M in 1..min(max_nodes, cands.len) maximizing (1 + sum_{i<M} cal * cum_p[i]) / (t_draft_ms + verify_ms[1+M]).
pub fn selectOptimalTree(
    cands: []const Candidate,
    max_nodes: usize,
    cal: f32,
    t_draft_ms: f32,
    verify_ms: []const f32,
) Selection {
    const nc = @min(cands.len, max_candidates);
    const max_m = @min(@min(max_nodes, max_draft_nodes), nc);
    if (max_m == 0 or verify_ms.len < 2) return .{};

    var ord: [max_candidates]u32 = undefined;
    for (0..nc) |i| ord[i] = @intCast(i);
    for (0..max_m) |i| {
        var best = i;
        for (i + 1..nc) |j| {
            const ca = cands[ord[j]];
            const cb = cands[ord[best]];
            if (ca.cum_p > cb.cum_p or (ca.cum_p == cb.cum_p and ca.depth < cb.depth)) best = j;
        }
        const tmp = ord[i];
        ord[i] = ord[best];
        ord[best] = tmp;
    }

    var best_m: usize = 1;
    var best_ev: f32 = 1.0;
    var best_tps: f32 = -1.0;
    var ev: f32 = 0.0;
    for (0..max_m) |i| {
        ev += cal * cands[ord[i]].cum_p;
        const rows = i + 2;
        const vms = verify_ms[@min(rows, verify_ms.len - 1)];
        const denom = @max(t_draft_ms + vms, 1e-3);
        const tps = (1.0 + ev) / denom;
        if (tps > best_tps) {
            best_tps = tps;
            best_ev = 1.0 + ev;
            best_m = i + 1;
        }
    }

    var out: Selection = .{ .count = best_m, .expected_tokens = best_ev, .expected_tps = best_tps };
    for (0..best_m) |i| out.order[i] = ord[i];
    return out;
}

/// Picks optimal chain/block verify length K in 0..min(chances.len, verify_ms.len-1) for sequential drafters.
pub fn optimalBlockDepth(chances: []const f32, cal: f32, t_draft_ms: f32, verify_ms: []const f32) usize {
    if (verify_ms.len == 0) return 0;
    var best_k: usize = 0;
    var best_tps: f32 = 1.0 / @max(verify_ms[0], 1e-3);
    var run: f32 = 1.0;
    var ev: f32 = 0.0;
    const cap = @min(chances.len, verify_ms.len - 1);
    for (0..cap) |i| {
        run *= std.math.clamp(chances[i], 0.0, 1.0);
        ev += cal * run;
        const tps = (1.0 + ev) / @max(t_draft_ms + verify_ms[i + 1], 1e-3);
        if (tps > best_tps) {
            best_tps = tps;
            best_k = i + 1;
        }
    }
    return best_k;
}

test "tree_prune: keeps deep confident tree and prunes low-confidence tails" {
    const vms = [_]f32{ 9.5, 9.6, 10.6, 11.4, 12.1, 12.8, 13.5, 14.1 };
    const hi = [_]Candidate{
        .{ .token = 10, .parent = -1, .depth = 1, .cum_p = 0.92 },
        .{ .token = 11, .parent = 0, .depth = 2, .cum_p = 0.85 },
        .{ .token = 12, .parent = 1, .depth = 3, .cum_p = 0.78 },
        .{ .token = 13, .parent = 2, .depth = 4, .cum_p = 0.70 },
        .{ .token = 14, .parent = 3, .depth = 5, .cum_p = 0.60 },
    };
    const sel_hi = selectOptimalTree(&hi, 5, 1.0, 2.0, &vms);
    try std.testing.expectEqual(@as(usize, 5), sel_hi.count);

    const lo = [_]Candidate{
        .{ .token = 20, .parent = -1, .depth = 1, .cum_p = 0.55 },
        .{ .token = 21, .parent = 0, .depth = 2, .cum_p = 0.04 },
        .{ .token = 22, .parent = 1, .depth = 3, .cum_p = 0.01 },
        .{ .token = 23, .parent = 2, .depth = 4, .cum_p = 0.005 },
    };
    const sel_lo = selectOptimalTree(&lo, 4, 1.0, 2.0, &vms);
    try std.testing.expectEqual(@as(usize, 1), sel_lo.count);
    try std.testing.expectEqual(@as(usize, 0), optimalBlockDepth(&.{ 0.05, 0.02 }, 1.0, 3.0, &vms));
    try std.testing.expect(optimalBlockDepth(&.{ 0.9, 0.9, 0.85, 0.8 }, 1.0, 1.5, &vms) >= 3);
}
