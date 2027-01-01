//! Exact single-pass SIMD host sampling for bounded top-k and unbounded no-nucleus rows, 0-ULP vs gpu_full/gpu_rule.
const std = @import("std");
const sampling = @import("sampling.zig");
const Sampling = sampling.Sampling;
const rule = @import("gpu_rule.zig");

/// Maximum top_k accelerated by the stack-allocated single-pass bounded selector.
pub const max_k: usize = 128;

/// Matches gpu_full.never: tokens this far below max (in logits / T) never enter the race.
const never: f32 = 24.0;
const below_one: f32 = @bitCast(@as(u32, 0x3F7F_FFFF));
const surv_cap: usize = 512;

const F4 = @Vector(4, f32);
const U4 = @Vector(4, u32);
const abs_mask: U4 = @splat(0x7FFF_FFFF);
const inf_bits: u32 = 0x7F80_0000;

pub const Entry = struct { key: u32, v: f32, i: u32 };

/// Keyed 24-bit uniform clamped below 1.0, using a precomputed position base; bit-exact with gpu_full.raceUniform.
inline fn raceUniformFromBase(base: u64, id: u32) f32 {
    const x = sampling.mix(base ^ @as(u64, id));
    const top: u32 = @intCast(x >> 40);
    const u = (@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0);
    return @min(u, below_one);
}

/// Keyed 24-bit uniform without clamp, using a precomputed position base; bit-exact with gpu_rule.uniform24.
inline fn ruleUniformFromBase(base: u64, id: u32) f32 {
    const x = sampling.mix(base ^ @as(u64, id));
    const top: u32 = @intCast(x >> 40);
    return (@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0);
}

inline fn beats(s: f32, k: u32, i: u32, bs: f32, bk: u32, bi: u32) bool {
    return s > bs or (s == bs and (k > bk or (k == bk and i < bi)));
}

/// Raw logit floor such that every non-NaN l <= raw_floor has key(l * inv_t) <= key(raw_worst * inv_t).
inline fn rawFloorOf(raw_worst: f32) f32 {
    if (@as(u32, @bitCast(raw_worst)) == 0x8000_0000) return std.math.nextAfter(f32, -0.0, -std.math.inf(f32));
    return raw_worst;
}

/// Conservative raw logit bound guaranteeing every non-NaN l <= bound satisfies l * inv_t < lo.
inline fn rawLowerBound(lo: f32, inv_t: f32) f32 {
    if (!std.math.isFinite(lo)) return -std.math.inf(f32);
    var r = lo / inv_t;
    if (!std.math.isFinite(r)) return -std.math.inf(f32);
    if (r * inv_t >= lo) r = std.math.nextAfter(f32, r, -std.math.inf(f32));
    if (r * inv_t >= lo) r = std.math.nextAfter(f32, r, -std.math.inf(f32));
    return if (r * inv_t < lo) r else -std.math.inf(f32);
}

/// Inserts a strictly-better entry into a descending-key sorted top-k buffer, preserving id-asc order on ties.
inline fn insertSorted(top: []Entry, rk: u32, v: f32, id: u32) void {
    var at = top.len - 1;
    while (at > 0 and rk > top[at - 1].key) : (at -= 1) top[at] = top[at - 1];
    top[at] = .{ .key = rk, .v = v, .i = id };
}

/// Single-pass SIMD top-k selection in exact (key desc, id asc) order; returns null on NaN or invalid inv_t.
fn findBoundedTopK(logits: []const f32, inv_t: f32, k: usize, out: *[max_k]Entry) ?usize {
    if (logits.len == 0 or k == 0 or k > max_k or k > logits.len) return null;
    if (!(inv_t > 0.0) or !std.math.isFinite(inv_t)) return null;
    for (logits[0..k], 0..) |l, i| {
        if (std.math.isNan(l)) return null;
        const v = l * inv_t;
        const rk = rule.key(v);
        var at = i;
        while (at > 0 and rk > out[at - 1].key) : (at -= 1) out[at] = out[at - 1];
        out[at] = .{ .key = rk, .v = v, .i = @intCast(i) };
    }
    if (k == logits.len) return k;
    const top = out[0..k];
    var floor_key = top[k - 1].key;
    var raw_floor = rawFloorOf(logits[top[k - 1].i]);
    var abs_max: U4 = @splat(0);
    var at: usize = k;
    while (at + 16 <= logits.len) : (at += 16) {
        const x0: F4 = logits[at..][0..4].*;
        const x1: F4 = logits[at + 4 ..][0..4].*;
        const x2: F4 = logits[at + 8 ..][0..4].*;
        const x3: F4 = logits[at + 12 ..][0..4].*;
        const a01 = @max(@as(U4, @bitCast(x0)) & abs_mask, @as(U4, @bitCast(x1)) & abs_mask);
        const a23 = @max(@as(U4, @bitCast(x2)) & abs_mask, @as(U4, @bitCast(x3)) & abs_mask);
        abs_max = @max(abs_max, @max(a01, a23));
        const m01 = @max(x0, x1);
        const m23 = @max(x2, x3);
        if (@reduce(.Max, @max(m01, m23)) > raw_floor) {
            for (logits[at..][0..16], at..) |l, id| {
                if (l > raw_floor) {
                    const v = l * inv_t;
                    const rk = rule.key(v);
                    if (rk > floor_key) {
                        insertSorted(top, rk, v, @intCast(id));
                        floor_key = top[k - 1].key;
                        raw_floor = rawFloorOf(logits[top[k - 1].i]);
                    }
                }
            }
        }
    }
    if (@reduce(.Max, abs_max) > inf_bits) return null;
    for (logits[at..], at..) |l, id| {
        if (std.math.isNan(l)) return null;
        if (l > raw_floor) {
            const v = l * inv_t;
            const rk = rule.key(v);
            if (rk > floor_key) {
                insertSorted(top, rk, v, @intCast(id));
                floor_key = top[k - 1].key;
                raw_floor = rawFloorOf(logits[top[k - 1].i]);
            }
        }
    }
    return k;
}

/// Exact 32-lane butterfly reduction matching gpu_rule.lanesSum's per-simdgroup sum bit-for-bit.
inline fn reduceGroup32(g: *const [32]f32) f32 {
    const V16 = @Vector(16, f32);
    const V8 = @Vector(8, f32);
    const V4 = @Vector(4, f32);
    const a: [16]f32 = @as(V16, g[0..16].*) + @as(V16, g[16..32].*);
    const b: [8]f32 = @as(V8, a[0..8].*) + @as(V8, a[8..16].*);
    const c: [4]f32 = @as(V4, b[0..4].*) + @as(V4, b[4..8].*);
    return (c[0] + c[2]) + (c[1] + c[3]);
}

/// Exact gpu_full.mass normalizer over `top[0..k]` in ascending-id, mod-1024 lane, lanesSum order.
pub fn boundedLanesNorm(top: []const Entry, m: f32) f32 {
    var by_id: [max_k]Entry = undefined;
    const n = top.len;
    for (top, 0..) |c, idx| {
        var at = idx;
        while (at > 0 and c.i < by_id[at - 1].i) : (at -= 1) by_id[at] = by_id[at - 1];
        by_id[at] = c;
    }
    var lanes: [1024]f32 = undefined;
    var active_groups: u32 = 0;
    for (by_id[0..n]) |c| {
        const lane: usize = c.i % 1024;
        const g: u5 = @intCast(lane >> 5);
        const bit = @as(u32, 1) << g;
        if ((active_groups & bit) == 0) {
            @memset(lanes[@as(usize, g) * 32 ..][0..32], 0.0);
            active_groups |= bit;
        }
        lanes[lane] += @exp(c.v - m);
    }
    var z: f32 = 0.0;
    var mask = active_groups;
    while (mask != 0) : (mask &= mask - 1) {
        const g: usize = @ctz(mask);
        z += reduceGroup32(lanes[g * 32 ..][0..32]);
    }
    return z;
}

/// Bounded top-k fast path matching gpu_full.sample bit-for-bit for 1 <= top_k <= max_k.
fn sampleFullBoundedTopK(logits: []const f32, s: Sampling, position: u32, ids: ?[]const u32) ?u32 {
    const r = rule.rule(s);
    if (s.top_k == 0 or s.top_k > max_k) return null;
    var buf: [max_k]Entry = undefined;
    const k = findBoundedTopK(logits, r.inv_t, @min(logits.len, s.top_k), &buf) orelse return null;
    const top = buf[0..k];
    const m = top[0].v;
    if (!std.math.isFinite(m)) return null;
    const lo = @max(m + r.min_log, m - never);
    var keep: usize = k;
    if (r.top_p > 0.0 and r.top_p < 1.0) {
        // min_p never filters the nucleus normalizer or prefix in gpu_full.nucleus; only top_k bounds norm.
        const norm = boundedLanesNorm(top, m);
        var cum: f32 = 0.0;
        for (top, 0..) |c, j| {
            cum += @exp(c.v - m) / norm;
            if (cum >= r.top_p) {
                keep = j + 1;
                break;
            }
        }
    }
    const base = sampling.keyBase(s.seed, position);
    var bs = -std.math.inf(f32);
    var bk: u32 = 0;
    var bi: u32 = 0xFFFF_FFFF;
    for (top[0..keep]) |c| {
        if (!(c.v >= lo)) break;
        const tok = if (ids) |map| map[c.i] else c.i;
        const score = c.v - @log(-@log(raceUniformFromBase(base, tok)));
        if (beats(score, c.key, c.i, bs, bk, bi)) {
            bs = score;
            bk = c.key;
            bi = c.i;
        }
    }
    const pick = @min(bi, logits.len - 1);
    return if (ids) |map| map[pick] else @intCast(pick);
}

fn compactSurvivors(surv: []Entry, lo: f32) usize {
    var out: usize = 0;
    for (surv) |e| {
        if (e.v >= lo) {
            surv[out] = e;
            out += 1;
        }
    }
    return out;
}

/// SIMD max scan over logits[start..] starting from `init_m`; returns non-finite on +inf.
fn simdMaxFrom(logits: []const f32, start: usize, inv_t: f32, init_m: f32) f32 {
    var mv: F4 = @splat(-std.math.inf(f32));
    var at = start;
    while (at + 16 <= logits.len) : (at += 16) {
        const x0: F4 = logits[at..][0..4].*;
        const x1: F4 = logits[at + 4 ..][0..4].*;
        const x2: F4 = logits[at + 8 ..][0..4].*;
        const x3: F4 = logits[at + 12 ..][0..4].*;
        mv = @max(mv, @max(@max(x0, x1), @max(x2, x3)));
    }
    var raw_m = @reduce(.Max, mv);
    for (logits[at..]) |l| raw_m = @max(raw_m, l);
    return @max(init_m, raw_m * inv_t);
}

/// SIMD-filtered direct race when m and lo are already finalized (zero survivor buffer needed).
fn simdRaceDirect(logits: []const f32, inv_t: f32, lo: f32, seed: u64, position: u32, ids: ?[]const u32) u32 {
    const raw_lo = rawLowerBound(lo, inv_t);
    const base = sampling.keyBase(seed, position);
    var bs = -std.math.inf(f32);
    var bk: u32 = 0;
    var bi: u32 = 0xFFFF_FFFF;
    var at: usize = 0;
    while (at + 16 <= logits.len) : (at += 16) {
        const x0: F4 = logits[at..][0..4].*;
        const x1: F4 = logits[at + 4 ..][0..4].*;
        const x2: F4 = logits[at + 8 ..][0..4].*;
        const x3: F4 = logits[at + 12 ..][0..4].*;
        if (@reduce(.Max, @max(@max(x0, x1), @max(x2, x3))) > raw_lo) {
            for (logits[at..][0..16], at..) |l, i| {
                if (l > raw_lo) {
                    const v = l * inv_t;
                    if (!(v >= lo)) continue;
                    const id: u32 = @intCast(i);
                    const k = rule.key(v);
                    const tok = if (ids) |map| map[i] else id;
                    const score = v - @log(-@log(raceUniformFromBase(base, tok)));
                    if (beats(score, k, id, bs, bk, bi)) {
                        bs = score;
                        bk = k;
                        bi = id;
                    }
                }
            }
        }
    }
    for (logits[at..], at..) |l, i| {
        const v = l * inv_t;
        if (!(v >= lo)) continue;
        const id: u32 = @intCast(i);
        const k = rule.key(v);
        const tok = if (ids) |map| map[i] else id;
        const score = v - @log(-@log(raceUniformFromBase(base, tok)));
        if (beats(score, k, id, bs, bk, bi)) {
            bs = score;
            bk = k;
            bi = id;
        }
    }
    const pick = @min(bi, logits.len - 1);
    return if (ids) |map| map[pick] else @intCast(pick);
}

/// Unbounded no-nucleus fast path matching gpu_full.sample bit-for-bit (e.g. top_k=0, top_p=1.0, min_p>=0).
fn sampleFullUnboundedNoTopP(logits: []const f32, s: Sampling, position: u32, ids: ?[]const u32, gpu_argmax: ?u32) ?u32 {
    const r = rule.rule(s);
    if (s.top_k != 0 and s.top_k < logits.len) return null;
    if (r.top_p > 0.0 and r.top_p < 1.0) return null;
    if (!(r.inv_t > 0.0) or !std.math.isFinite(r.inv_t) or !(r.min_log <= 0.0)) return null;

    var cur_m: f32 = -std.math.inf(f32);
    if (gpu_argmax) |hint| if (hint < logits.len) {
        const hv = logits[hint] * r.inv_t;
        if (std.math.isFinite(hv)) cur_m = hv;
    };
    var at: usize = 0;
    var surv: [surv_cap]Entry = undefined;
    var surv_len: usize = 0;

    if (!std.math.isFinite(cur_m)) {
        while (at < logits.len) : (at += 1) {
            const v = logits[at] * r.inv_t;
            if (std.math.isNan(v) or v == -std.math.inf(f32)) continue;
            if (!std.math.isFinite(v)) return null;
            cur_m = v;
            surv[0] = .{ .key = rule.key(v), .v = v, .i = @intCast(at) };
            surv_len = 1;
            at += 1;
            break;
        }
        if (!std.math.isFinite(cur_m)) return null;
    }

    var cur_lo = @max(cur_m + r.min_log, cur_m - never);
    if (!std.math.isFinite(cur_lo)) return null;
    var raw_lo = rawLowerBound(cur_lo, r.inv_t);
    var overflowed = false;

    while (at + 16 <= logits.len) : (at += 16) {
        const x0: F4 = logits[at..][0..4].*;
        const x1: F4 = logits[at + 4 ..][0..4].*;
        const x2: F4 = logits[at + 8 ..][0..4].*;
        const x3: F4 = logits[at + 12 ..][0..4].*;
        if (@reduce(.Max, @max(@max(x0, x1), @max(x2, x3))) > raw_lo) {
            for (logits[at..][0..16], at..) |l, i| {
                if (l > raw_lo) {
                    const v = l * r.inv_t;
                    if (v > cur_m) {
                        if (!std.math.isFinite(v)) return null;
                        cur_m = v;
                        cur_lo = @max(cur_m + r.min_log, cur_m - never);
                        if (!std.math.isFinite(cur_lo)) return null;
                        raw_lo = rawLowerBound(cur_lo, r.inv_t);
                    }
                    if (v >= cur_lo) {
                        if (surv_len == surv_cap) {
                            surv_len = compactSurvivors(surv[0..surv_len], cur_lo);
                            if (surv_len == surv_cap) {
                                overflowed = true;
                                break;
                            }
                        }
                        surv[surv_len] = .{ .key = rule.key(v), .v = v, .i = @intCast(i) };
                        surv_len += 1;
                    }
                }
            }
            if (overflowed) break;
        }
    }

    if (overflowed) {
        const m = simdMaxFrom(logits, at, r.inv_t, cur_m);
        if (!std.math.isFinite(m)) return null;
        const lo = @max(m + r.min_log, m - never);
        if (!std.math.isFinite(lo)) return null;
        return simdRaceDirect(logits, r.inv_t, lo, s.seed, position, ids);
    }

    for (logits[at..], at..) |l, i| {
        if (l > raw_lo) {
            const v = l * r.inv_t;
            if (v > cur_m) {
                if (!std.math.isFinite(v)) return null;
                cur_m = v;
                cur_lo = @max(cur_m + r.min_log, cur_m - never);
                if (!std.math.isFinite(cur_lo)) return null;
                raw_lo = rawLowerBound(cur_lo, r.inv_t);
            }
            if (v >= cur_lo) {
                if (surv_len == surv_cap) {
                    surv_len = compactSurvivors(surv[0..surv_len], cur_lo);
                    if (surv_len == surv_cap) {
                        const m = simdMaxFrom(logits, i, r.inv_t, cur_m);
                        if (!std.math.isFinite(m)) return null;
                        const lo = @max(m + r.min_log, m - never);
                        if (!std.math.isFinite(lo)) return null;
                        return simdRaceDirect(logits, r.inv_t, lo, s.seed, position, ids);
                    }
                }
                surv[surv_len] = .{ .key = rule.key(v), .v = v, .i = @intCast(i) };
                surv_len += 1;
            }
        }
    }

    const base = sampling.keyBase(s.seed, position);
    var bs = -std.math.inf(f32);
    var bk: u32 = 0;
    var bi: u32 = 0xFFFF_FFFF;
    for (surv[0..surv_len]) |c| {
        if (!(c.v >= cur_lo)) continue;
        const tok = if (ids) |map| map[c.i] else c.i;
        const score = c.v - @log(-@log(raceUniformFromBase(base, tok)));
        if (beats(score, c.key, c.i, bs, bk, bi)) {
            bs = score;
            bk = c.key;
            bi = c.i;
        }
    }
    const pick = @min(bi, logits.len - 1);
    return if (ids) |map| map[pick] else @intCast(pick);
}

/// Exact fast path for gpu_full.sample; returns null to defer to the full reference path.
pub fn sample(logits: []const f32, s: Sampling, position: u32, ids: ?[]const u32, gpu_argmax: ?u32) ?u32 {
    if (logits.len == 0) return null;
    if (s.top_k != 0 and s.top_k <= max_k) return sampleFullBoundedTopK(logits, s, position, ids);
    return sampleFullUnboundedNoTopP(logits, s, position, ids, gpu_argmax);
}

/// Exact fast path for gpu_rule.sample when 1 <= top_k <= max_k; returns null to defer to gpu_rule.
pub fn sampleRule(logits: []const f32, s: Sampling, position: u32, ids: ?[]const u32) ?u32 {
    if (logits.len == 0 or s.top_k == 0 or s.top_k > max_k) return null;
    const r = rule.rule(s);
    var buf: [max_k]Entry = undefined;
    const k = findBoundedTopK(logits, r.inv_t, @min(logits.len, s.top_k), &buf) orelse return null;
    const top = buf[0..k];
    const m = top[0].v;
    if (!std.math.isFinite(m)) return null;
    var norm: f32 = 0.0;
    for (top) |c| norm += @exp(c.v - m);
    var keep: usize = k;
    if (r.top_p > 0.0 and r.top_p < 1.0) {
        var cum: f32 = 0.0;
        for (top, 0..) |c, j| {
            cum += @exp(c.v - m) / norm;
            if (cum >= r.top_p) {
                keep = j + 1;
                break;
            }
        }
    }
    if (r.min_log > -std.math.inf(f32)) {
        const floor = m + r.min_log;
        var j: usize = 0;
        while (j < keep and top[j].v >= floor) j += 1;
        keep = j;
    }
    const base = sampling.keyBase(s.seed, position);
    var best: usize = 0;
    var best_score = -std.math.inf(f32);
    for (top[0..keep], 0..) |c, idx| {
        const tok = if (ids) |map| map[c.i] else c.i;
        const score = c.v - @log(-@log(ruleUniformFromBase(base, tok)));
        if (idx == 0 or score > best_score) {
            best = idx;
            best_score = score;
        }
    }
    const pick = top[best].i;
    return if (ids) |map| map[pick] else pick;
}
