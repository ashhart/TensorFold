//! Pure scheduling policy and wave-utility functions for SiOQ-Switch.
const std = @import("std");
const types = @import("sioq_switch_types.zig");
const Policy = types.Policy;
const SlaClass = types.SlaClass;
const ModelSlot = types.ModelSlot;
const Waiter = types.Waiter;
const num_classes = types.num_classes;
const max_models = types.max_models;

pub const WaveScore = struct {
    u: f64,
    feasible_urgent: bool,
    oldest_urgent_wait: f64,
};

pub const View = struct {
    policy: Policy,
    current_idx: ?usize,
    model_count: usize,
    max_batch: usize,
    hysteresis: f64,
    aging_exp: f64,
    dwell_mult: f64,
    served_lane_s: f64,
    completed_in_visit: u64,
    last_switch_ns: i96,
    last_switch_cost_s: f64,
    urgent_cut_used: bool,
    models: *const [max_models]ModelSlot,
    q_head: *const [max_models][num_classes]?*Waiter,
    q_len: *const [max_models][num_classes]usize,
    round_visited: *const [max_models]bool,
    cost_ewma_s: *const [max_models][max_models]f64,
};

pub fn modelQLen(v: View, m: usize) usize {
    return v.q_len[m][0] + v.q_len[m][1] + v.q_len[m][2];
}

/// Estimates switch cost in seconds from observed EWMA or `.sioq` shard bytes.
pub fn estSwitchS(v: View, src: ?usize, dst: usize) f64 {
    if (src) |s| {
        if (s == dst) return 0.0;
        const observed = v.cost_ewma_s[s][dst];
        if (observed > 0.0) return observed;
    }
    const bytes = v.models[dst].weight_bytes;
    if (bytes == 0) return 5.0;
    const gib = @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
    return @max(1.5, gib / 5.5 + 2.5);
}

/// Updates the directional switch cost EWMA table.
pub fn recordSwitchS(cost_ewma_s: *[max_models][max_models]f64, src: usize, dst: usize, elapsed_s: f64) void {
    const prev = cost_ewma_s[src][dst];
    cost_ewma_s[src][dst] = if (prev <= 0.0) elapsed_s else (0.6 * elapsed_s + 0.4 * prev);
}

/// Computes wave utility and interactive deadline urgency for queued model `m`.
pub fn waveUtility(v: View, m: usize, now_ns: i96) WaveScore {
    if (modelQLen(v, m) == 0) return .{ .u = -1.0, .feasible_urgent = false, .oldest_urgent_wait = 0.0 };
    const c_sw = estSwitchS(v, v.current_idx, m);
    var num: f64 = 0.0;
    var est_work: f64 = 0.0;
    var feasible_urgent = false;
    var oldest_urg: f64 = 0.0;
    var cnt: usize = 0;
    for (0..num_classes) |c| {
        var cur = v.q_head[m][c];
        while (cur) |w| : (cur = w.next) {
            if (cnt >= v.max_batch) break;
            cnt += 1;
            const wait_s = @max(0.0, @as(f64, @floatFromInt(now_ns - w.arrive_ns)) / 1e9);
            const d_s = w.sla.deadlineS();
            const slack = d_s - c_sw;
            const feas_mult: f64 = if (c_sw <= 0.85 * d_s) 1.0 else 0.25;
            const ratio = wait_s / @max(2.0, slack);
            num += w.sla.value() + feas_mult * w.sla.alpha() * std.math.pow(f64, ratio, v.aging_exp);
            est_work = @max(est_work, w.est_service_s);
            if ((v.current_idx == null or m != v.current_idx.?) and w.sla == .interactive) {
                const reachable = (wait_s + c_sw + w.est_prefill_s <= d_s);
                const tight = (wait_s + c_sw + w.est_prefill_s >= 0.65 * d_s);
                if (reachable and tight) {
                    feasible_urgent = true;
                    oldest_urg = @max(oldest_urg, wait_s);
                }
            }
        }
        if (cnt >= v.max_batch) break;
    }
    const denom = c_sw + @max(0.25, est_work);
    return .{ .u = num / denom, .feasible_urgent = feasible_urgent, .oldest_urgent_wait = oldest_urg };
}

pub const Decision = struct {
    target: ?usize = null,
    urgent_cut: bool = false,
};

/// Selects the next model and flags whether an urgent interactive cut preempted queued work.
pub fn selectDecision(v: View, now_ns: i96) Decision {
    if (v.current_idx) |cur| {
        if (v.models[cur].pinned) return .{ .target = if (modelQLen(v, cur) > 0) cur else null };
    }
    switch (v.policy) {
        .fifo => {
            var best_m: ?usize = null;
            var best_seq: u64 = std.math.maxInt(u64);
            for (0..v.model_count) |m| {
                for (0..num_classes) |c| {
                    if (v.q_head[m][c]) |h| {
                        if (h.fifo_seq < best_seq) {
                            best_seq = h.fifo_seq;
                            best_m = m;
                        }
                    }
                }
            }
            return .{ .target = best_m };
        },
        .sticky => {
            if (v.current_idx) |cur| {
                if (modelQLen(v, cur) > 0) return .{ .target = cur };
            }
            var best_m: ?usize = null;
            var best_len: usize = 0;
            for (0..v.model_count) |m| {
                const ql = modelQLen(v, m);
                if (ql > best_len) {
                    best_len = ql;
                    best_m = m;
                }
            }
            return .{ .target = best_m };
        },
        .bw_umb => {
            var best_other: ?usize = null;
            var best_other_u: f64 = -1.0;
            var unvisited_other: ?usize = null;
            var unvisited_u: f64 = -1.0;
            var urgent_other: ?usize = null;
            var urgent_wait: f64 = -1.0;

            for (0..v.model_count) |m| {
                if ((v.current_idx != null and m == v.current_idx.?) or modelQLen(v, m) == 0) continue;
                const wu = waveUtility(v, m, now_ns);
                if (wu.feasible_urgent and wu.oldest_urgent_wait > urgent_wait) {
                    urgent_wait = wu.oldest_urgent_wait;
                    urgent_other = m;
                }
                if (!v.round_visited[m] and wu.u > unvisited_u) {
                    unvisited_u = wu.u;
                    unvisited_other = m;
                }
                if (wu.u > best_other_u) {
                    best_other_u = wu.u;
                    best_other = m;
                }
            }

            const cur = v.current_idx orelse return .{ .target = urgent_other orelse unvisited_other orelse best_other };
            const cur_q = modelQLen(v, cur);
            const cur_u = waveUtility(v, cur, now_ns).u;
            if (urgent_other) |u| {
                if (!v.urgent_cut_used or cur_q == 0) return .{ .target = u, .urgent_cut = cur_q > 0 };
            }
            const dwell_s = @as(f64, @floatFromInt(now_ns - v.last_switch_ns)) / 1e9;
            const g_min = v.dwell_mult * v.last_switch_cost_s;
            const progress_done = (v.served_lane_s >= g_min) or (dwell_s >= g_min and v.completed_in_visit > 0);
            if (cur_q > 0) {
                if (!progress_done) return .{ .target = cur };
                if (unvisited_other) |uo| return .{ .target = uo };
                if (best_other == null or best_other_u <= cur_u * (1.0 + v.hysteresis)) return .{ .target = cur };
                return .{ .target = best_other };
            }
            return .{ .target = unvisited_other orelse best_other };
        },
    }
}

/// Selects the next model under the configured policy while honoring pins, quantum, and round fairness.
pub fn selectNextModel(v: View, now_ns: i96) ?usize {
    return selectDecision(v, now_ns).target;
}

/// Estimates request service and prompt prefill durations from empirical class medians.
pub fn estimateService(slot: *const ModelSlot, sla: SlaClass, raw_body_bytes: usize, max_tok_opt: ?i64) struct { svc_s: f64, prefill_s: f64 } {
    const est_prompt_tok = @max(@as(f64, 32.0), @as(f64, @floatFromInt(raw_body_bytes)) / 3.8);
    const pf_s = @max(0.05, est_prompt_tok / @max(500.0, slot.emp_prefill_tps));
    const emp_s = slot.emp_service_s[@backingInt(sla)];
    var cap_tok: f64 = emp_s * slot.emp_decode_tps;
    if (max_tok_opt) |mt| {
        if (mt > 0) cap_tok = @min(cap_tok * 2.0, @as(f64, @floatFromInt(mt)));
    }
    const dec_s = @max(0.25, @max(emp_s * 0.5, cap_tok / @max(10.0, slot.emp_decode_tps)));
    return .{ .svc_s = pf_s + dec_s, .prefill_s = pf_s };
}
