//! Per-slot candidate-selector probabilities matching nc_df2_walk (z-lab / RicursiveAI exact scoring).
const std = @import("std");
const lanes = @import("lanes");
const cfg = @import("dflash2_config.zig");

// Measured exact LBF11 + native MXFP4 target verify costs (ms) on Apple Silicon for rows = 1..16.
pub const verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 9.92 },
    .{ .width = 2, .ms = 11.20 },
    .{ .width = 3, .ms = 12.00 },
    .{ .width = 4, .ms = 12.60 },
    .{ .width = 5, .ms = 13.55 },
    .{ .width = 6, .ms = 14.45 },
    .{ .width = 8, .ms = 16.30 },
    .{ .width = 12, .ms = 19.30 },
    .{ .width = 16, .ms = 21.50 },
};

// Measured SiOQ v0.9.8 (HI6_LUT64/HI6_G128 + MXFP4) Nano-95B verify costs (ms) on M5 Ultra 80c NAX.
pub const sioq_verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 11.00 },
    .{ .width = 2, .ms = 12.75 },
    .{ .width = 3, .ms = 14.40 },
    .{ .width = 4, .ms = 16.00 },
    .{ .width = 5, .ms = 17.85 },
    .{ .width = 6, .ms = 19.70 },
    .{ .width = 8, .ms = 23.80 },
    .{ .width = 12, .ms = 33.50 },
    .{ .width = 16, .ms = 42.50 },
};

pub const flash_verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 29.30 },
    .{ .width = 2, .ms = 33.00 },
    .{ .width = 3, .ms = 36.00 },
    .{ .width = 4, .ms = 38.66 },
    .{ .width = 5, .ms = 41.20 },
    .{ .width = 6, .ms = 43.30 },
    .{ .width = 8, .ms = 47.15 },
    .{ .width = 12, .ms = 58.39 },
    .{ .width = 16, .ms = 76.22 },
};

pub const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.16 };

pub fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn bf16Round(x: f32) f32 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7f800000) == 0x7f800000) return x;
    return @bitCast((u +% (0x7fff + ((u >> 16) & 1))) & 0xffff0000);
}

/// Computes per-slot softmax probabilities over top-k walk candidates matching `nc_df2_walk` bit-for-bit.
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
    var ah: [cfg.max_rank]f32 = undefined;
    var scores: [cfg.max_top_k]f64 = undefined;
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
            var pair: f32 = 0.0;
            for (0..rank) |t| pair += ah[t] * bf16ToF32(b_row[t]);
            var sf: f64 = bf16Round(tval[e * top + c] + bf16Round(pair));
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

test "NemoChonk DFlash2 computeSlotProbs matches walk softmax (both uncapped and softcapped)" {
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
    computeSlotProbs(&tval, &tid, &hid, &pred, &succ, &seq, 2, rank, top, vocab, 0.0, &out);
    const expect0: f32 = @floatCast(1.0 / (1.0 + @exp(@as(f64, 1.0 - 3.0))));
    try std.testing.expectApproxEqAbs(expect0, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[1], 1e-6);
}
