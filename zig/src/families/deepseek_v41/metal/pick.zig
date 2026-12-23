//! Exact greedy and keyed picks over a logits row, bit-identical to lanes.sampling.choose without vocab f64 sorts.
const std = @import("std");
const host = @import("dsv41");
const target_ = @import("target.zig");
const lanes = host.lanes;
const Target = target_.Target;

extern "c" fn exp(x: f64) f64;
extern "c" fn log(x: f64) f64;

const Cand32 = struct { val: f32, id: u32 };
const max_fast_topk = 512;
const max_nuc_head = 4096;

/// The keyed choice of a logits row over the whole vocabulary (greedy: the first maximum, ties to the lower id).
pub fn choose(t: *const Target, row: []const f32, draw: u64, smp: ?lanes.Sampling) !u32 {
    return chooseRow(t.a, row, t.pick_vals[0..row.len], t.pick_ids[0..row.len], draw, smp);
}

/// Exact row picker shared by single-row `choose` and multi-row worker pool in `picks.zig`.
pub fn chooseRow(a: std.mem.Allocator, row: []const f32, vals: []f64, ids: []const u64, draw: u64, smp: ?lanes.Sampling) !u32 {
    const s = smp orelse return argmax(row);
    if (s.temperature <= 0) return argmax(row);
    if (row.len == 0) return error.NoAllowedToken;
    if (chooseFast(row, draw, s)) |id| return id;
    for (vals, row) |*v, x| v.* = x;
    return @intCast(try lanes.sampling.choose(a, vals, ids, draw, s));
}

/// Fast bit-exact paths for finite f32 rows; null hands nonfinite or rare boundary rows to lanes.sampling.choose.
pub fn chooseFast(row: []const f32, draw: u64, s: lanes.Sampling) ?u32 {
    const width = row.len;
    if (width == 0) return null;
    if (s.temperature <= 0) return argmax(row);
    const has_topk = s.top_k > 0 and s.top_k < width;
    const has_topp = s.top_p > 0.0 and s.top_p < 1.0;
    if (has_topk and s.top_k <= width / 2 and s.top_k <= max_fast_topk) {
        return fastTopK(row, draw, s);
    }
    if (!has_topk and !has_topp) {
        return fastRace(row, draw, s);
    }
    if (!has_topk and has_topp) {
        return fastNucleus(row, draw, s);
    }
    return null;
}

/// The first maximum, ties to the lower id, in 16-wide steps; a row holding a NaN takes the scalar scan.
pub fn argmax(row: []const f32) u32 {
    const L = 16;
    const V = @Vector(L, f32);
    var top: V = @splat(-std.math.inf(f32));
    var nan = false;
    var i: usize = 0;
    while (i + L <= row.len) : (i += L) {
        const v: V = row[i..][0..L].*;
        nan = nan or @reduce(.Or, v != v);
        top = @max(top, v);
    }
    var m = @reduce(.Max, top);
    for (row[i..]) |x| {
        nan = nan or x != x;
        m = @max(m, x);
    }
    if (nan) return scan(row);
    var j: usize = 0;
    while (j + L <= row.len) : (j += L) {
        const v: V = row[j..][0..L].*;
        if (@reduce(.Or, v == @as(V, @splat(m)))) break;
    }
    while (j < row.len) : (j += 1) if (row[j] == m) return @intCast(j);
    return 0;
}

pub fn scan(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |x, i| if (x > row[best]) {
        best = i;
    };
    return @intCast(best);
}

const MaxScan = struct { vmax: f32, imax: u32 };

/// Fast 16-wide SIMD finiteness check and exact first argmax; null if any entry is NaN or +/-Inf.
fn finiteMax(row: []const f32) ?MaxScan {
    const L = 16;
    const V = @Vector(L, f32);
    var top: V = @splat(-std.math.inf(f32));
    var bot: V = @splat(std.math.inf(f32));
    var nan = false;
    var i: usize = 0;
    while (i + L <= row.len) : (i += L) {
        const v: V = row[i..][0..L].*;
        nan = nan or @reduce(.Or, v != v);
        top = @max(top, v);
        bot = @min(bot, v);
    }
    var vmax = @reduce(.Max, top);
    var vmin = @reduce(.Min, bot);
    for (row[i..]) |x| {
        nan = nan or x != x;
        vmax = @max(vmax, x);
        vmin = @min(vmin, x);
    }
    if (nan or !std.math.isFinite(vmax) or !std.math.isFinite(vmin)) return null;
    var j: usize = 0;
    while (j + L <= row.len) : (j += L) {
        const v: V = row[j..][0..L].*;
        if (@reduce(.Or, v == @as(V, @splat(vmax)))) break;
    }
    while (j < row.len) : (j += 1) if (row[j] == vmax) return .{ .vmax = vmax, .imax = @intCast(j) };
    return .{ .vmax = vmax, .imax = 0 };
}

inline fn candBefore(a: Cand32, b: Cand32) bool {
    return a.val > b.val or (a.val == b.val and a.id < b.id);
}

fn sinkMin(heap: []Cand32, start: usize) void {
    var at = start;
    while (at < heap.len / 2) {
        var child = 2 * at + 1;
        const right = child + 1;
        if (right < heap.len and candBefore(heap[child], heap[right])) child = right;
        if (!candBefore(heap[at], heap[child])) break;
        std.mem.swap(Cand32, &heap[at], &heap[child]);
        at = child;
    }
}

fn candDesc(_: void, a: Cand32, b: Cand32) bool {
    return candBefore(a, b);
}

/// Exact top-k + optional top_p + min_p + Gumbel on stack without vocab-wide f64 copy or heap allocations.
fn fastTopK(row: []const f32, draw: u64, s: lanes.Sampling) ?u32 {
    const k: usize = s.top_k;
    var heap: [max_fast_topk]Cand32 = undefined;
    for (row[0..k], heap[0..k], 0..) |v, *h, i| {
        if (!std.math.isFinite(v)) return null;
        h.* = .{ .val = v, .id = @intCast(i) };
    }
    var parent = k / 2;
    while (parent > 0) {
        parent -= 1;
        sinkMin(heap[0..k], parent);
    }
    var min_val = heap[0].val;
    const L = 16;
    const V = @Vector(L, f32);
    const U = @Vector(L, u32);
    const abs_mask: U = @splat(0x7FFFFFFF);
    const inf_bits: U = @splat(0x7F800000);
    var i: usize = k;
    while (i + L <= row.len) : (i += L) {
        const v: V = row[i..][0..L].*;
        if (@reduce(.Or, (@as(U, @bitCast(v)) & abs_mask) >= inf_bits)) return null;
        if (@reduce(.Max, v) >= min_val) {
            for (row[i..][0..L], i..) |x, idx| {
                const c: Cand32 = .{ .val = x, .id = @intCast(idx) };
                if (candBefore(c, heap[0])) {
                    heap[0] = c;
                    sinkMin(heap[0..k], 0);
                    min_val = heap[0].val;
                }
            }
        }
    }
    for (row[i..], i..) |x, idx| {
        if (!std.math.isFinite(x)) return null;
        const c: Cand32 = .{ .val = x, .id = @intCast(idx) };
        if (candBefore(c, heap[0])) {
            heap[0] = c;
            sinkMin(heap[0..k], 0);
            min_val = heap[0].val;
        }
    }
    std.mem.sort(Cand32, heap[0..k], {}, candDesc);
    return finishOrdered(heap[0..k], draw, s);
}

/// Exact chooseOrdered over <= max_fast_topk sorted Cand32 items using stack buffers and C libm exp/log.
fn finishOrdered(order: []const Cand32, draw: u64, s: lanes.Sampling) u32 {
    const k = order.len;
    const t = @max(s.temperature, 1e-6);
    var scaled: [max_fast_topk]f64 = undefined;
    for (scaled[0..k], order) |*x, o| x.* = @as(f64, o.val) / t;
    var keep = k;
    if (s.top_p > 0.0 and s.top_p < 1.0) {
        var probs: [max_fast_topk]f64 = undefined;
        for (probs[0..k], scaled[0..k]) |*p, x| p.* = exp(x - scaled[0]);
        const total = lanes.sampling.pairwiseSum(probs[0..k]);
        var cum: f64 = 0.0;
        var below: usize = 0;
        for (probs[0..k]) |*p| {
            p.* /= total;
            cum += p.*;
            if (cum < s.top_p) below += 1;
        }
        keep = @min(keep, below + 1);
    }
    if (s.min_p > 0.0) {
        const floor = scaled[0] + s.minLog();
        var n: usize = 0;
        for (scaled[0..keep]) |x| {
            if (x >= floor) n += 1;
        }
        keep = n;
    }
    return gumbelOrdered(order, scaled[0..k], keep, draw, s);
}

inline fn uniformOf(x: u64) f64 {
    return @as(f64, @floatFromInt(x >> 11)) * 0x1p-53 + 0x1p-54;
}

fn gumbelOrdered(order: []const Cand32, scaled: []const f64, keep: usize, draw: u64, s: lanes.Sampling) u32 {
    const base = lanes.sampling.keyBase(s.seed, draw);
    var best: usize = 0;
    var best_score = -std.math.inf(f64);
    for (0..keep) |j| {
        const u = uniformOf(lanes.sampling.mix(base ^ order[j].id));
        const score = scaled[j] + -log(-log(u));
        if (j == 0 or score > best_score) {
            best = j;
            best_score = score;
        }
    }
    return order[best].id;
}

inline fn mixVec4(v: @Vector(4, u64)) @Vector(4, u64) {
    var x = v;
    x ^= x >> @splat(30);
    x *%= @splat(0xBF58476D1CE4E5B9);
    x ^= x >> @splat(27);
    x *%= @splat(0x94D049BB133111EB);
    return x ^ (x >> @splat(31));
}

inline fn gumbelSkipBound(lead: f64, t: f64) f32 {
    if (!(@abs(lead) <= 1e6)) return -std.math.inf(f32);
    const cut = (lead - 38.0) * t;
    if (!std.math.isFinite(cut)) return -std.math.inf(f32);
    return @floatCast(cut);
}

inline fn uCutOf(bound: f64) u64 {
    if (!(bound > 0.0 and bound < 1.0)) return 0;
    const raw: u64 = @intFromFloat(@floor((bound - 0x1p-54) * 0x1p53));
    return raw -| 2;
}

/// Exact raced / min_p-only sampler directly on f32 with SIMD floor/gap skipping and 4-wide integer Gumbel filter.
fn fastRace(row: []const f32, draw: u64, s: lanes.Sampling) ?u32 {
    const ms = finiteMax(row) orelse return null;
    const t = @max(s.temperature, 1e-6);
    const x_max = @as(f64, ms.vmax) / t;
    if (!std.math.isFinite(x_max)) return null;
    const floor = if (s.min_p > 0.0) x_max + s.minLog() else -std.math.inf(f64);
    if (!(x_max >= floor)) return ms.imax;
    const base = lanes.sampling.keyBase(s.seed, draw);
    const bounds = lanes.sampling.skipBounds();
    const u_cut16 = uCutOf(bounds[2]);
    const u_cut8 = uCutOf(bounds[3]);
    var lead_val: f64 = ms.vmax;
    var lead_id: u32 = ms.imax;
    var lead_score: f64 = x_max + -log(-log(uniformOf(lanes.sampling.mix(base ^ ms.imax))));
    const floor_f32: f32 = if (s.min_p > 0.0 and std.math.isFinite(floor)) blk: {
        const fl = (floor - 1e-4) * t;
        break :blk if (std.math.isFinite(fl)) @floatCast(fl) else -std.math.inf(f32);
    } else -std.math.inf(f32);
    var skip_f32 = @max(floor_f32, gumbelSkipBound(lead_score, t));
    var lim16_f32: f32 = if (@abs(lead_score) <= 1e5) @floatCast((lead_score - 16.01) * t) else -std.math.inf(f32);
    var lim8_f32: f32 = if (@abs(lead_score) <= 1e5) @floatCast((lead_score - 8.01) * t) else -std.math.inf(f32);
    const V4u = @Vector(4, u64);
    const base_v: V4u = @splat(base);
    const cut16_v: V4u = @splat(u_cut16);
    const cut8_v: V4u = @splat(u_cut8);
    const L16 = 16;
    const V16 = @Vector(L16, f32);
    var i: usize = 0;
    while (i + L16 <= row.len) : (i += L16) {
        const chunk: V16 = row[i..][0..L16].*;
        const cmax = @reduce(.Max, chunk);
        if (cmax < skip_f32) continue;
        const all_under16 = cmax <= lim16_f32 and @abs(lead_score) <= 1e5;
        const all_under8 = cmax <= lim8_f32 and @abs(lead_score) <= 1e5;
        var off: usize = 0;
        while (off < L16) : (off += 4) {
            const p: @Vector(4, f32) = row[i + off ..][0..4].*;
            const pmax = @reduce(.Max, p);
            if (pmax < skip_f32) continue;
            const id0: u64 = i + off;
            const bits_v = mixVec4(base_v ^ V4u{ id0, id0 + 1, id0 + 2, id0 + 3 });
            const top53 = bits_v >> @splat(11);
            if (all_under16 or (pmax <= lim16_f32 and @abs(lead_score) <= 1e5)) {
                if (@reduce(.And, top53 < cut16_v)) continue;
            } else if (all_under8 or (pmax <= lim8_f32 and @abs(lead_score) <= 1e5)) {
                if (@reduce(.And, top53 < cut8_v)) continue;
            }
            const bits: [4]u64 = bits_v;
            inline for (0..4) |lane| {
                const v = row[i + off + lane];
                if (v >= skip_f32) {
                    const id: u32 = @intCast(i + off + lane);
                    const x = @as(f64, v) / t;
                    if (x >= floor and id != lead_id) {
                        const u = uniformOf(bits[lane]);
                        if (!beneath(bounds, lead_score - x, u, x, lead_score)) {
                            const sc = x + -log(-log(u));
                            const first = v > lead_val or (v == lead_val and id < lead_id);
                            if (sc > lead_score or (sc == lead_score and first)) {
                                lead_val = v;
                                lead_id = id;
                                lead_score = sc;
                                skip_f32 = @max(floor_f32, gumbelSkipBound(lead_score, t));
                                if (@abs(lead_score) <= 1e5) {
                                    lim16_f32 = @floatCast((lead_score - 16.01) * t);
                                    lim8_f32 = @floatCast((lead_score - 8.01) * t);
                                } else {
                                    lim16_f32 = -std.math.inf(f32);
                                    lim8_f32 = -std.math.inf(f32);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (row[i..], i..) |v, idx| {
        if (v < skip_f32) continue;
        const id: u32 = @intCast(idx);
        const x = @as(f64, v) / t;
        if (!(x >= floor) or id == lead_id) continue;
        const u = uniformOf(lanes.sampling.mix(base ^ id));
        if (beneath(bounds, lead_score - x, u, x, lead_score)) continue;
        const sc = x + -log(-log(u));
        const first = v > lead_val or (v == lead_val and id < lead_id);
        if (sc > lead_score or (sc == lead_score and first)) {
            lead_val = v;
            lead_id = id;
            lead_score = sc;
        }
    }
    return lead_id;
}

inline fn beneath(bounds: [lanes.sampling.skip_gaps.len]f64, d: f64, u: f64, x: f64, lead: f64) bool {
    if (!(@abs(x) <= 1e6 and @abs(lead) <= 1e6)) return false;
    inline for (lanes.sampling.skip_gaps, 0..) |g, idx| {
        if (d >= g) return u < bounds[idx];
    }
    return false;
}

/// Vectorized degree-6 exp(dx) for dx in [-40, 0] with < 3e-6 max relative error vs libm exp(f64).
pub inline fn fastExp8(dx: @Vector(8, f32)) @Vector(8, f32) {
    const V8 = @Vector(8, f32);
    const I8 = @Vector(8, i32);
    const U8 = @Vector(8, u32);
    const log2e: V8 = @splat(1.4426950408889634);
    const y = dx * log2e;
    const n_f = @round(y);
    const f = y - n_f;
    const n_i: I8 = @intFromFloat(n_f);
    const p = @mulAdd(V8, f, @mulAdd(V8, f, @mulAdd(V8, f, @mulAdd(V8, f, @mulAdd(V8, f, @mulAdd(V8, f, @as(V8, @splat(0.00015403530)), @as(V8, @splat(0.00133335581))), @as(V8, @splat(0.00961812911))), @as(V8, @splat(0.05550410866))), @as(V8, @splat(0.24022650696))), @as(V8, @splat(0.69314718056))), @as(V8, @splat(1.0)));
    const exp_bits: U8 = @as(U8, @bitCast(n_i + @as(I8, @splat(127)))) << @splat(23);
    return p * @as(V8, @bitCast(exp_bits));
}

const NucAttempt = union(enum) { picked: u32, overflow, too_narrow, ambiguous };

/// Exact f64 tail exp sum below `thresh_f32` (used only on rare boundary ambiguities to avoid a full vocab sort).
fn exactTailSum(row: []const f32, thresh_f32: f32, x0: f64, t: f64) f64 {
    var sum: f64 = 0.0;
    for (row) |val| {
        if (val < thresh_f32) sum += exp(@as(f64, val) / t - x0);
    }
    return sum;
}

/// Interval-proved nucleus pass at cutoff `delta_x` below vmax: matches choose exactly or signals a retry.
fn tryNucleus(row: []const f32, vmax: f32, x0: f64, t: f64, draw: u64, s: lanes.Sampling, delta_x: f64) NucAttempt {
    const thresh_f64 = @as(f64, vmax) - delta_x * t;
    if (!std.math.isFinite(thresh_f64)) return .ambiguous;
    const thresh_f32: f32 = @floatCast(thresh_f64);
    var head: [max_nuc_head]Cand32 = undefined;
    var head_len: usize = 0;
    var tail_sum_f64: f64 = 0.0;
    var n_tiny: usize = 0;
    const fast_dx = @abs(@as(f64, vmax)) <= 200.0 * t;
    const inv_t: f64 = 1.0 / t;
    const inv_t_f32: f32 = @floatCast(inv_t);
    const V8f = @Vector(8, f32);
    const V4d = @Vector(4, f64);
    const inv_t_v: V4d = @splat(inv_t);
    const x0_v: V4d = @splat(x0);
    const vmax_v: V8f = @splat(vmax);
    const inv_tf_v: V8f = @splat(inv_t_f32);
    const cut_v: V8f = @splat(-40.0);
    const zero_v: V8f = @splat(0.0);
    const th_v: V8f = @splat(thresh_f32);
    var acc_v: V8f = @splat(0.0);
    var acc_cnt: u32 = 0;
    var i: usize = 0;
    while (i + 8 <= row.len) : (i += 8) {
        const v: V8f = row[i..][0..8].*;
        if (@reduce(.Or, v >= th_v)) {
            for (0..8) |lane| {
                const val = row[i + lane];
                if (val >= thresh_f32) {
                    if (head_len >= max_nuc_head) return .overflow;
                    head[head_len] = .{ .val = val, .id = @intCast(i + lane) };
                    head_len += 1;
                } else {
                    const dx = @as(f64, val) / t - x0;
                    if (dx <= -40.0) n_tiny += 1 else tail_sum_f64 += exp(dx);
                }
            }
            continue;
        }
        const dxf: V8f = if (fast_dx) (v - vmax_v) * inv_tf_v else blk: {
            const lo4: V4d = .{ @as(f64, row[i]), @as(f64, row[i + 1]), @as(f64, row[i + 2]), @as(f64, row[i + 3]) };
            const hi4: V4d = .{ @as(f64, row[i + 4]), @as(f64, row[i + 5]), @as(f64, row[i + 6]), @as(f64, row[i + 7]) };
            const d0 = lo4 * inv_t_v - x0_v;
            const d1 = hi4 * inv_t_v - x0_v;
            break :blk .{
                @floatCast(d0[0]), @floatCast(d0[1]), @floatCast(d0[2]), @floatCast(d0[3]),
                @floatCast(d1[0]), @floatCast(d1[1]), @floatCast(d1[2]), @floatCast(d1[3]),
            };
        };
        const live = dxf > cut_v;
        if (!@reduce(.Or, live)) {
            n_tiny += 8;
            continue;
        }
        const clamped = @select(f32, live, @min(dxf, zero_v), zero_v);
        acc_v += @select(f32, live, fastExp8(clamped), zero_v);
        acc_cnt += 1;
        if (acc_cnt == 64) {
            tail_sum_f64 += @as(f64, @reduce(.Add, acc_v));
            acc_v = @splat(0.0);
            acc_cnt = 0;
        }
        if (!@reduce(.And, live)) n_tiny += 8 - @as(usize, @popCount(@as(u8, @bitCast(live))));
    }
    tail_sum_f64 += @as(f64, @reduce(.Add, acc_v));
    for (row[i..], i..) |val, idx| {
        if (val >= thresh_f32) {
            if (head_len >= max_nuc_head) return .overflow;
            head[head_len] = .{ .val = val, .id = @intCast(idx) };
            head_len += 1;
        } else {
            const dx = @as(f64, val) / t - x0;
            if (dx <= -40.0) n_tiny += 1 else tail_sum_f64 += exp(dx);
        }
    }
    if (head_len == 0) return .too_narrow;
    std.mem.sort(Cand32, head[0..head_len], {}, candDesc);
    var scaled: [max_nuc_head]f64 = undefined;
    var probs: [max_nuc_head]f64 = undefined;
    var z_head: f64 = 0.0;
    for (0..head_len) |j| {
        const xj = @as(f64, head[j].val) / t;
        scaled[j] = xj;
        const pj = exp(xj - scaled[0]);
        probs[j] = pj;
        z_head += pj;
    }
    var tail_eps: f64 = if (fast_dx) 4e-5 else 2e-5;
    var tail_sum = tail_sum_f64;
    var pass: u8 = 0;
    var keep: usize = 0;
    while (pass < 2) : (pass += 1) {
        const z_tail_lo = tail_sum * (1.0 - tail_eps);
        const z_tail_hi = tail_sum * (1.0 + tail_eps) + (if (pass == 0) @as(f64, @floatFromInt(n_tiny)) * 4.25e-18 else 0.0);
        const total_lo = (z_head + z_tail_lo) * (1.0 - 1e-9);
        const total_hi = (z_head + z_tail_hi) * (1.0 + 1e-9);
        if (!(total_lo > 0.0) or !std.math.isFinite(total_hi)) return .ambiguous;
        var cum_lo: f64 = 0.0;
        var cum_hi: f64 = 0.0;
        var found = false;
        var ambig = false;
        for (0..head_len) |j| {
            cum_lo += probs[j] / total_hi;
            cum_hi += probs[j] / total_lo;
            const hi_bound = cum_hi * (1.0 + 1e-10);
            const lo_bound = cum_lo * (1.0 - 1e-10);
            if (hi_bound < s.top_p) continue;
            if (lo_bound >= s.top_p) {
                keep = j + 1;
                found = true;
                break;
            }
            ambig = true;
            break;
        }
        if (found) break;
        if (!ambig) {
            if (head_len == row.len) {
                keep = head_len;
                break;
            }
            return .too_narrow;
        }
        if (pass == 1) return .ambiguous;
        tail_sum = exactTailSum(row, thresh_f32, x0, t);
        tail_eps = 1e-9;
    }
    if (s.min_p > 0.0) {
        const floor = scaled[0] + s.minLog();
        var n: usize = 0;
        for (scaled[0..keep]) |x| {
            if (x >= floor) n += 1;
        }
        keep = n;
    }
    return .{ .picked = gumbelOrdered(head[0..head_len], scaled[0..head_len], keep, draw, s) };
}

/// Exact pure-nucleus (top_k=0, 0<top_p<1) picker; adaptive delta_x keeps sharp and broad rows fast.
fn fastNucleus(row: []const f32, draw: u64, s: lanes.Sampling) ?u32 {
    if (row.len > 262144) return null;
    const ms = finiteMax(row) orelse return null;
    const t = @max(s.temperature, 1e-6);
    const x0 = @as(f64, ms.vmax) / t;
    if (!std.math.isFinite(x0) or @abs(x0) > 1e6) return null;
    return switch (tryNucleus(row, ms.vmax, x0, t, draw, s, 7.5)) {
        .picked => |id| id,
        .too_narrow => switch (tryNucleus(row, ms.vmax, x0, t, draw, s, 11.5)) {
            .picked => |id| id,
            else => null,
        },
        .overflow => switch (tryNucleus(row, ms.vmax, x0, t, draw, s, 3.5)) {
            .picked => |id| id,
            else => null,
        },
        .ambiguous => null,
    };
}

test "argmax: the first maximum, NaN rows as the scalar scan" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const row = try a.alloc(f32, 129280);
    defer a.free(row);
    for (0..200) |k| {
        for (row) |*x| x.* = rnd.floatNorm(f32);
        if (k % 5 == 1) row[rnd.uintLessThan(usize, row.len)] = 9.0;
        if (k % 5 == 2) row[rnd.uintLessThan(usize, row.len)] = std.math.nan(f32);
        if (k % 5 == 3) @memset(row, -std.math.inf(f32));
        if (k % 5 == 4) row[rnd.uintLessThan(usize, 7)] = std.math.nan(f32);
        try std.testing.expectEqual(scan(row), argmax(row));
    }
}

test "fastExp8 stays within 3e-6 relative error over [-40, 0]" {
    var i: i32 = -4000;
    while (i <= 0) : (i += 8) {
        var xs: @Vector(8, f32) = undefined;
        inline for (0..8) |lane| xs[lane] = @as(f32, @floatFromInt(@min(0, i + @as(i32, @intCast(lane))))) * 0.01;
        const got: [8]f32 = fastExp8(xs);
        inline for (0..8) |lane| {
            const want = exp(@as(f64, xs[lane]));
            const rel = @abs(@as(f64, got[lane]) - want) / want;
            try std.testing.expect(rel <= 3e-6);
        }
    }
}
