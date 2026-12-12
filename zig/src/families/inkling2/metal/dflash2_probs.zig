//! Per-slot candidate-selector probabilities for Inkling 2 Mini DFlash 2 (matching walk and walk_sample kernels).
const std = @import("std");
const w = @import("dflash2_weights.zig");
const df2_tree = @import("../dflash2_tree.zig");

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn bf16Round(x: f32) f32 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7f800000) == 0x7f800000) return x;
    return @bitCast((u +% (0x7fff + ((u >> 16) & 1))) & 0xffff0000);
}

/// Computes per-slot softmax probabilities over the top-k walk candidates using the exact softcap walk score.
pub fn computeSlotProbs(
    tval: []const f32,
    tid: []const u32,
    hid: []const u16,
    pred_cb: [*]align(1) const u16,
    succ_cb: [*]align(1) const u16,
    seq: []const u32,
    depth: usize,
    rank: usize,
    top: usize,
    vocab: usize,
    softcap: f32,
    out: []f32,
) void {
    var ah: [w.rank]f32 = undefined;
    var scores: [w.top_k]f64 = undefined;
    for (0..depth) |e| {
        const prev = seq[e];
        const chosen = seq[1 + e];
        if (prev >= vocab or chosen >= vocab) {
            out[e] = 0;
            continue;
        }
        const a_row = pred_cb[@as(usize, prev) * rank ..][0..rank];
        const h_row = hid[e * rank ..][0..rank];
        for (0..rank) |t| ah[t] = bf16Round(bf16ToF32(a_row[t]) * bf16ToF32(h_row[t]));
        var max_s: f64 = -std.math.inf(f64);
        var chosen_s: f64 = -std.math.inf(f64);
        for (0..top) |c| {
            const cand = tid[e * top + c];
            if (cand >= vocab) {
                scores[c] = -std.math.inf(f64);
                continue;
            }
            const b_row = succ_cb[@as(usize, cand) * rank ..][0..rank];
            var s: f32 = tval[e * top + c];
            for (0..rank) |t| s += ah[t] * bf16ToF32(b_row[t]);
            var sf: f64 = s;
            if (softcap > 0) sf = @as(f64, softcap) * std.math.tanh(sf / @as(f64, softcap));
            if (!std.math.isFinite(sf)) {
                scores[c] = -std.math.inf(f64);
                continue;
            }
            scores[c] = sf;
            if (sf > max_s) max_s = sf;
            if (cand == chosen and sf > chosen_s) chosen_s = sf;
        }
        if (!std.math.isFinite(max_s) or !std.math.isFinite(chosen_s)) {
            out[e] = 0;
            continue;
        }
        var sum_exp: f64 = 0;
        for (scores[0..top]) |sf| if (std.math.isFinite(sf)) {
            sum_exp += @exp(sf - max_s);
        };
        out[e] = if (sum_exp > 0) @floatCast(@min(1.0, @max(0.0, @exp(chosen_s - max_s) / sum_exp))) else 0;
    }
}

/// walk_sample's raw score: each SIMD group's 32-lane partial dot product, added to `unary` in group order.
fn sampleRaw(unary: f32, ah: []const f32, b_row: []align(1) const u16) f32 {
    var raw = unary;
    var g: usize = 0;
    while (g < ah.len) : (g += 32) {
        var part: f32 = 0;
        for (ah[g..@min(g + 32, ah.len)], b_row[g..@min(g + 32, ah.len)]) |x, b| part += x * bf16ToF32(b);
        raw += part;
    }
    return raw;
}

/// Computes per-slot sampled probabilities matching `tf_ink2_df2_walk_sample` (keyed Gumbel posterior or softmax).
pub fn computeCoupledSlotProbs(
    tval: []const f32,
    tid: []const u32,
    hid: []const u16,
    pred_cb: [*]align(1) const u16,
    succ_cb: [*]align(1) const u16,
    seq: []const u32,
    depth: usize,
    rank: usize,
    top: usize,
    vocab: usize,
    softcap: f32,
    gctx: df2_tree.GumbelCtx,
    coupled: bool,
    out: []f32,
) void {
    // Scaling, ordering and the top_k/top_p/min_p cut run in f32 like the kernel; only the posterior widens.
    const Entry = struct { tok: u32, sc: f32, z: f32 };
    var ah: [w.rank]f32 = undefined;
    var entries: [w.top_k]Entry = undefined;
    const lim = @min(top, w.top_k);
    const t_scale = 1.0 / @max(gctx.inv_t, 1e-6);
    const inv_t: f32 = @floatCast(gctx.inv_t);
    const top_p: f32 = @floatCast(gctx.top_p);
    const min_log: f32 = @floatCast(gctx.min_log);
    for (0..depth) |e| {
        const prev = seq[e];
        const chosen = seq[1 + e];
        if (prev >= vocab or chosen >= vocab or lim == 0) {
            out[e] = 0;
            continue;
        }
        const a_row = pred_cb[@as(usize, prev) * rank ..][0..rank];
        const h_row = hid[e * rank ..][0..rank];
        for (0..rank) |t| ah[t] = bf16Round(bf16ToF32(a_row[t]) * bf16ToF32(h_row[t]));
        var n: usize = 0;
        for (0..lim) |c| {
            const cand = tid[e * top + c];
            if (cand >= vocab) continue;
            const b_row = succ_cb[@as(usize, cand) * rank ..][0..rank];
            var sc = sampleRaw(tval[e * top + c], ah[0..rank], b_row);
            if (softcap > 0) sc = softcap * std.math.tanh(sc / softcap);
            const z = sc * inv_t;
            if (!std.math.isFinite(z)) continue;
            var dup = false;
            for (entries[0..n]) |en| if (en.tok == cand) {
                dup = true;
                break;
            };
            if (dup) continue;
            var ins = n;
            while (ins > 0 and (z > entries[ins - 1].z or (z == entries[ins - 1].z and cand < entries[ins - 1].tok))) : (ins -= 1) {
                entries[ins] = entries[ins - 1];
            }
            entries[ins] = .{ .tok = cand, .sc = sc, .z = z };
            n += 1;
        }
        if (n == 0) {
            out[e] = 0;
            continue;
        }
        var keep: usize = n;
        if (gctx.top_k > 0 and gctx.top_k < keep) keep = gctx.top_k;
        const slack: f32 = @floatCast(df2_tree.coupled_top_p_slack);
        const eff_top_p = if (top_p > 0.0 and top_p < 1.0) @min(1.0, top_p + slack) else top_p;
        if (eff_top_p > 0.0 and eff_top_p < 1.0) {
            var weights: [w.top_k]f32 = undefined;
            var total: f32 = 0.0;
            for (0..keep) |j| {
                weights[j] = @exp(entries[j].z - entries[0].z);
                total += weights[j];
            }
            if (total > 0.0 and std.math.isFinite(total)) {
                var cum: f32 = 0.0;
                var below: usize = 0;
                for (0..keep) |j| {
                    cum += weights[j] / total;
                    if (cum < eff_top_p) below += 1;
                }
                keep = @min(keep, below + 1);
            }
        }
        if (std.math.isFinite(min_log)) {
            const fl = entries[0].z + min_log;
            var m: usize = 0;
            for (0..keep) |j| {
                if (entries[j].z >= fl) m += 1 else break;
            }
            keep = @max(1, m);
        }
        if (keep == 1) {
            if (entries[0].tok != chosen) {
                out[e] = 0;
            } else {
                var full_mass: f64 = 0.0;
                for (0..n) |j| full_mass += @exp(@as(f64, entries[j].z) - entries[0].z);
                const raw_q = if (full_mass > 0.0 and std.math.isFinite(full_mass)) 1.0 / full_mass else 0.0;
                out[e] = @floatCast(@min(raw_q, 0.995));
            }
            continue;
        }
        var scores: [w.top_k]f64 = undefined;
        var max_s: f64 = -std.math.inf(f64);
        if (coupled) {
            const kb = df2_tree.keyBase(gctx.seed, gctx.pos0 + @as(u32, @intCast(e)));
            for (0..keep) |j| {
                const sc = @as(f64, entries[j].sc) + gctx.alpha * t_scale * df2_tree.gumbelNoise(kb, entries[j].tok);
                scores[j] = sc;
                if (sc > max_s) max_s = sc;
            }
        } else {
            for (0..keep) |j| {
                scores[j] = entries[j].z;
                if (scores[j] > max_s) max_s = scores[j];
            }
        }
        var mass: f64 = 0.0;
        var mine: f64 = 0.0;
        for (0..keep) |j| {
            const ex = if (std.math.isFinite(scores[j]) and std.math.isFinite(max_s)) @exp(scores[j] - max_s) else 0.0;
            mass += ex;
            if (entries[j].tok == chosen) mine = ex;
        }
        out[e] = if (mass > 0.0 and std.math.isFinite(mass)) @floatCast(@min(0.995, @max(0.0, mine / mass))) else 0;
    }
}

test "DFlash2 computeSlotProbs matches walk softcap softmax and guards invalid tokens" {
    const f32ToBf16 = struct {
        fn call(x: f32) u16 {
            return @truncate(@as(u32, @bitCast(bf16Round(x))) >> 16);
        }
    }.call;
    const rank = 4;
    const top = 3;
    const vocab = 4;
    var pred: [vocab * rank]u16 = @splat(0);
    var succ: [vocab * rank]u16 = @splat(0);
    var hid: [2 * rank]u16 = @splat(0);
    for (0..rank) |t| {
        pred[1 * rank + t] = f32ToBf16(1.0);
        hid[0 * rank + t] = f32ToBf16(0.5);
        succ[2 * rank + t] = f32ToBf16(1.0);
        succ[3 * rank + t] = f32ToBf16(0.0);
    }
    const tval = [_]f32{ 1.0, 1.0, std.math.nan(f32), 0.5, 0.5, 0.5 };
    const tid = [_]u32{ 2, 3, 0, 1, 99, 2 };
    const seq = [_]u32{ 1, 2, 1 };
    var out = [_]f32{ -1, -1 };
    computeSlotProbs(&tval, &tid, &hid, &pred, &succ, &seq, 2, rank, top, vocab, 30.0, &out);
    const s2 = 30.0 * std.math.tanh(@as(f64, 3.0 / 30.0));
    const s3 = 30.0 * std.math.tanh(@as(f64, 1.0 / 30.0));
    const expect0: f32 = @floatCast(1.0 / (1.0 + @exp(s3 - s2)));
    try std.testing.expectApproxEqAbs(expect0, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[1], 1e-6);
    const bad_seq = [_]u32{ 99, 2 };
    var bad_out = [_]f32{-1};
    computeSlotProbs(&tval, &tid, &hid, &pred, &succ, &bad_seq, 1, rank, top, vocab, 30.0, &bad_out);
    try std.testing.expectEqual(@as(f32, 0), bad_out[0]);
}

test "DFlash2 computeCoupledSlotProbs computes keyed Gumbel posterior and falls back to temperature softmax when uncoupled" {
    const f32ToBf16 = struct {
        fn call(x: f32) u16 {
            return @truncate(@as(u32, @bitCast(bf16Round(x))) >> 16);
        }
    }.call;
    const rank = 4;
    const top = 3;
    const vocab = 8;
    var pred: [vocab * rank]u16 = @splat(0);
    var succ: [vocab * rank]u16 = @splat(0);
    var hid: [2 * rank]u16 = @splat(0);
    for (0..rank) |t| {
        pred[1 * rank + t] = f32ToBf16(1.0);
        hid[0 * rank + t] = f32ToBf16(0.5);
        succ[2 * rank + t] = f32ToBf16(1.0);
        succ[3 * rank + t] = f32ToBf16(0.5);
    }
    const tval = [_]f32{ 1.0, 1.0, 0.2, 0.5, 0.5, 0.0 };
    const tid = [_]u32{ 2, 3, 4, 5, 6, 7 };
    const seq = [_]u32{ 1, 2, 5 };
    const gctx: df2_tree.GumbelCtx = .{ .seed = 42, .pos0 = 10, .inv_t = 1.0, .top_p = 1.0, .min_log = -std.math.inf(f64), .top_k = 0, .alpha = 0.85 };
    var coupled_out = [_]f32{ -1, -1 };
    var uncoupled_out = [_]f32{ -1, -1 };
    computeCoupledSlotProbs(&tval, &tid, &hid, &pred, &succ, &seq, 2, rank, top, vocab, 30.0, gctx, true, &coupled_out);
    computeCoupledSlotProbs(&tval, &tid, &hid, &pred, &succ, &seq, 2, rank, top, vocab, 30.0, gctx, false, &uncoupled_out);
    for (coupled_out) |p| try std.testing.expect(p > 0.0 and p <= 0.995);
    for (uncoupled_out) |p| try std.testing.expect(p > 0.0 and p <= 0.995);
    // Coupled posterior incorporates keyed Gumbel noise, so it differs from uncoupled temperature softmax on slot 0.
    try std.testing.expect(@abs(coupled_out[0] - uncoupled_out[0]) > 1e-4);
    // Exact manual verification on slot 1 (zero bilinear terms, softcap=30, T=1.0).
    const kb1 = df2_tree.keyBase(42, 11);
    const sc5 = 30.0 * std.math.tanh(@as(f64, 0.5 / 30.0)) + 0.85 * df2_tree.gumbelNoise(kb1, 5);
    const sc6 = 30.0 * std.math.tanh(@as(f64, 0.5 / 30.0)) + 0.85 * df2_tree.gumbelNoise(kb1, 6);
    const sc7 = 0.0 + 0.85 * df2_tree.gumbelNoise(kb1, 7);
    const m = @max(sc5, @max(sc6, sc7));
    const want1: f32 = @floatCast(@min(0.995, @exp(sc5 - m) / (@exp(sc5 - m) + @exp(sc6 - m) + @exp(sc7 - m))));
    try std.testing.expectApproxEqAbs(want1, coupled_out[1], 1e-6);
}

test "DFlash2 computeCoupledSlotProbs sums the selector dot product in walk_sample's SIMD-group order" {
    const rank = w.rank;
    const one: u16 = 0x3f80; // bf16 1.0
    const tiny: u16 = 0x3380; // bf16 2^-24
    const pred: [2 * rank]u16 = @splat(one);
    var succ: [2 * rank]u16 = @splat(0);
    for (succ[rank..]) |*b| b.* = tiny;
    const hid: [rank]u16 = @splat(one);
    const ah: [rank]f32 = @splat(1.0);
    // 256 serial f32 adds of 2^-24 to 1.0 all round away; eight 32-lane partials of 2^-19 do not.
    try std.testing.expectEqual(@as(f32, 1.0000152587890625), sampleRaw(1.0, &ah, succ[rank..]));
    const tval = [_]f32{ 1.0, 1.0 };
    const tid = [_]u32{ 0, 1 };
    const seq = [_]u32{ 0, 1 };
    const gctx: df2_tree.GumbelCtx = .{ .seed = 42, .pos0 = 10, .inv_t = 1.0, .top_p = 1.0, .min_log = -std.math.inf(f64), .top_k = 1, .alpha = 0.85 };
    var out = [_]f32{-1};
    computeCoupledSlotProbs(&tval, &tid, &hid, &pred, &succ, &seq, 1, rank, 2, 2, 0.0, gctx, true, &out);
    try std.testing.expect(out[0] > 0.49 and out[0] < 0.51);
}

test "DFlash2 computeCoupledSlotProbs breaks an f32 scaling tie like walk_sample" {
    // 1.75 + 2^-23 and 1.75 + 2^-22 both scale by 1.25 to 2.1875 + 2^-22 in f32, so the kernel keeps token 0 first.
    const rank = 4;
    const one: u16 = 0x3f80; // bf16 1.0
    var pred: [3 * rank]u16 = @splat(0);
    var succ: [3 * rank]u16 = @splat(0);
    var hid: [rank]u16 = @splat(0);
    pred[2 * rank] = one;
    hid[0] = one;
    succ[0 * rank] = 0x3400; // bf16 2^-23
    succ[1 * rank] = 0x3480; // bf16 2^-22
    const tval = [_]f32{ 1.75, 1.75 };
    const tid = [_]u32{ 0, 1 };
    const seq = [_]u32{ 2, 0 };
    const gctx: df2_tree.GumbelCtx = .{ .seed = 42, .pos0 = 10, .inv_t = 1.25, .top_p = 1.0, .min_log = -std.math.inf(f64), .top_k = 1, .alpha = 0.85 };
    var out = [_]f32{-1};
    computeCoupledSlotProbs(&tval, &tid, &hid, &pred, &succ, &seq, 1, rank, 2, 3, 0.0, gctx, true, &out);
    try std.testing.expectEqual(@as(f32, 0.5), out[0]);
}

test "DFlash2 computeCoupledSlotProbs cuts top_p in f32 like walk_sample" {
    // 16 equal logits, top_k 12: f32 cum after 11 of 12 stays below top_p + 0.03, so token 11 survives the cut.
    const rank = 4;
    const top = 16;
    const pred: [top * rank]u16 = @splat(0);
    const succ: [top * rank]u16 = @splat(0);
    const hid: [rank]u16 = @splat(0);
    const tval: [top]f32 = @splat(0.0);
    var tid: [top]u32 = undefined;
    for (&tid, 0..) |*id, i| id.* = @intCast(i);
    const seq = [_]u32{ 0, 11 };
    const gctx: df2_tree.GumbelCtx = .{ .seed = 1, .pos0 = 10, .inv_t = 1.0, .top_p = @as(f32, 0.88666666), .min_log = -std.math.inf(f64), .top_k = 12, .alpha = 0.85 };
    var out = [_]f32{-1};
    computeCoupledSlotProbs(&tval, &tid, &hid, &pred, &succ, &seq, 1, rank, top, top, 0.0, gctx, true, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.24323952), out[0], 1e-6);
}
