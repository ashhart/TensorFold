//! Host reference of the Semi-AR selector's keyed draw over sixteen candidates: a Gumbel race inside a top-p nucleus.
const std = @import("std");
const t = std.testing;
const lanes = @import("lanes");
const abi = @import("semiar_abi.zig");
const c = @import("../semiar_config.zig");
const policy = @import("semiar_policy.zig");

/// The candidate a stream's key draws for drafted row `row`, and the law it drew from when `law` is given.
pub fn selectSampled(
    scores: *const [c.top_k]f32,
    ids: *const [c.top_k]i32,
    softcap: f32,
    key: abi.DraftKey,
    row: u32,
    law: ?*[c.top_k]f32,
) usize {
    var softened: [c.top_k]f32 = undefined;
    var weight: [c.top_k]f32 = undefined;
    var order: [c.top_k]usize = undefined;
    var high = -std.math.inf(f32);
    for (scores, &softened) |score, *soft| {
        soft.* = softcap * std.math.tanh(score / softcap);
        high = @max(high, soft.*);
    }
    const cut = key.top_p > 0 and key.top_p < 1;
    var total: f32 = 0;
    if (cut or key.law != 0) {
        for (softened, &weight) |soft, *w| {
            w.* = @exp((soft - high) * key.inv_t);
            total += w.*;
        }
    }
    var kept: u32 = (@as(u32, 1) << c.top_k) - 1;
    var kept_mass = total;
    if (cut) {
        for (&order, 0..) |*at, i| at.* = i;
        for (1..c.top_k) |i| {
            const next = order[i];
            var j = i;
            while (j > 0 and softened[order[j - 1]] < softened[next]) : (j -= 1) order[j] = order[j - 1];
            order[j] = next;
        }
        kept = 0;
        var cumulative: f32 = 0;
        const threshold = key.top_p * total;
        for (order) |at| {
            if (cumulative < threshold) {
                kept |= @as(u32, 1) << @intCast(at);
                cumulative += weight[at];
            } else break;
        }
        kept_mass = cumulative;
    }
    var best: usize = 0;
    var best_id: i32 = std.math.maxInt(i32);
    var best_value = -std.math.inf(f32);
    for (0..c.top_k) |i| {
        if (kept & (@as(u32, 1) << @intCast(i)) == 0) continue;
        const id = ids[i];
        const uniform = lanes.gpu_full.raceUniform(key.seed, key.pos + row, @bitCast(id));
        const value = softened[i] * key.inv_t - @log(-@log(uniform));
        if (value > best_value or (value == best_value and id < best_id)) {
            best_value = value;
            best = i;
            best_id = id;
        }
    }
    if (law) |out| {
        for (out, 0..) |*q, i| q.* = if (kept & (@as(u32, 1) << @intCast(i)) != 0 and kept_mass > 0) weight[i] / kept_mass else 0;
    }
    return best;
}

fn streamKey(seed: u64, top_p: f32) abi.DraftKey {
    return .{ .seed = seed, .inv_t = 1.0 / 0.7, .pos = 123, .law = 2, .top_p = top_p };
}

test "Semi-AR reference: a peaked selector keeps its two leaders and no tail candidate, and its law sums to one" {
    const scores = [_]f32{ -10, 5.0, -10, 4.5, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10 };
    var ids: [c.top_k]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(100 + i);
    var law: [c.top_k]f32 = undefined;
    var leaders: usize = 0;
    for (0..64) |seed| {
        const best = selectSampled(&scores, &ids, @floatCast(c.softcap), streamKey(seed + 1, policy.proposal_top_p), 0, &law);
        try t.expect(best == 1 or best == 3);
        leaders += @intFromBool(best == 1);
        var sum: f64 = 0;
        for (law, 0..) |q, i| {
            if (i != 1 and i != 3) try t.expectEqual(@as(f32, 0), q);
            sum += q;
        }
        try t.expectApproxEqAbs(@as(f64, 1), sum, 1e-5);
    }
    try t.expect(leaders > 0 and leaders < 64);
    // One candidate holding nearly all the mass is the whole nucleus, whatever small cut is asked for.
    const peak = [_]f32{ -20, -20, -20, -20, -20, -20, -20, 25.0, -20, -20, -20, -20, -20, -20, -20, -20 };
    try t.expectEqual(@as(usize, 7), selectSampled(&peak, &ids, @floatCast(c.softcap), streamKey(42, 0.001), 2, &law));
    try t.expectApproxEqAbs(@as(f32, 1), law[7], 1e-6);
}

test "Semi-AR reference: the law is the nucleus renormalized, the candidate crossing the cut included" {
    // Scores are log masses under a softcap too large to bend them, so the softmax is the masses themselves.
    const softcap: f32 = 1e6;
    var masses: [c.top_k]f64 = undefined;
    masses[0] = 0.5;
    masses[1] = 0.3;
    masses[2] = 0.15;
    for (3..c.top_k) |i| masses[i] = 0.05 / 13.0;
    var scores: [c.top_k]f32 = undefined;
    for (masses, &scores) |mass, *score| score.* = @floatCast(@log(mass));
    var ids: [c.top_k]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(100 + i);
    var law: [c.top_k]f32 = undefined;
    for (0..32) |seed| {
        var at_one = abi.DraftKey{ .seed = seed, .inv_t = 1.0, .pos = 123, .law = 2, .top_p = 0.90 };
        const best = selectSampled(&scores, &ids, softcap, at_one, 0, &law);
        try t.expect(best < 3);
        for (masses, law, 0..) |mass, q, i| try t.expectApproxEqAbs(@as(f32, @floatCast(if (i < 3) mass / 0.95 else 0)), q, 1e-6);
        at_one.top_p = 0;
        try t.expect(selectSampled(&scores, &ids, softcap, at_one, 0, &law) < c.top_k);
        for (masses, law) |mass, q| try t.expectApproxEqAbs(@as(f32, @floatCast(mass)), q, 2e-6);
    }
    const flat: [c.top_k]f32 = @splat(0);
    _ = selectSampled(&flat, &ids, softcap, streamKey(7, policy.proposal_top_p), 0, &law);
    for (law, 0..) |q, i| try t.expectApproxEqAbs(if (i < 15) @as(f32, 1.0 / 15.0) else 0, q, 1e-7);
}

test "Semi-AR reference: the draw follows the stream's seed and the drafted row, and flat scores reach every candidate" {
    const flat: [c.top_k]f32 = @splat(0);
    var ids: [c.top_k]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(100 + i);
    const softcap: f32 = @floatCast(c.softcap);
    const sampled = streamKey(7, 0);
    try t.expectEqual(selectSampled(&flat, &ids, softcap, sampled, 4, null), selectSampled(&flat, &ids, softcap, sampled, 4, null));
    var drawn: [c.top_k]bool = @splat(false);
    var moved = false;
    for (0..200) |seed| {
        const here = selectSampled(&flat, &ids, softcap, streamKey(seed, 0), 9, null);
        drawn[here] = true;
        moved = moved or here != selectSampled(&flat, &ids, softcap, streamKey(seed, 0), 10, null);
    }
    for (drawn) |seen| try t.expect(seen);
    try t.expect(moved);
}
