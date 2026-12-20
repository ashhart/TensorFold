//! Single-graph GPU-chained P2P MTP draft + overlapped verify (1 CPU-GPU sync per speculative round).
const std = @import("std");
const hip_api = @import("hip_api.zig");
const mtp_mod = @import("mtp.zig");
const hip_graph = @import("hip_graph.zig");
const sampling = @import("hip_sampling.zig");
const pinned = @import("hip_pinned.zig");

pub const ChainedOutcome = struct {
    drafts: [mtp_mod.max_mtp_depth]u32 = @splat(0),
    actual_draft_len: usize = 0,
    mean_conf: ?f32 = null,
    outcome: mtp_mod.VerifyResult,
};

pub fn canRunChainedMtp(eng: anytype, slot: usize, pos: u32, mtp_pos: u32, depth: usize) bool {
    if (!eng.mtp_enabled or eng.world != 2 or !eng.p2p_enabled or !eng.policy.graphs or !eng.policy.shm_ar) return false;
    if (depth < 1 or depth > mtp_mod.max_mtp_depth) return false;
    const rk0 = &eng.ranks[0];
    if (rk0.p2p_draft_vals == 0 or rk0.d_draft_ids == 0) return false;
    if (rk0.tok_embed_i8w32 == 0 or rk0.tok_embed_i8w32_scales == 0) return false;
    const dh0 = rk0.draft_lm_head;
    const use_ranked = ((dh0.i8w32_w != 0 or dh0.q_codes != 0) and rk0.d_draft_lut != 0 and rk0.host_draft_lut.len > 0);
    const shortlist = eng.policy.mtp_shortlist;
    const use_raw = !use_ranked and shortlist > 0 and shortlist < rk0.dims.vocab_shard and (shortlist % 128) == 0;
    if (use_raw) return false;
    const is_tiered = (eng.policy.kv_mode != .device);
    const hot = rk0.slots[slot].slot_hot_tokens;
    if (is_tiered and (pos + @as(u32, @intCast(depth + 1)) > hot or mtp_pos + @as(u32, @intCast(depth)) > hot)) return false;
    return true;
}

pub fn effectiveMtpDepth(requested_depth: usize, stochastic: bool, stoch_max_depth: u32) usize {
    const clamped = @min(@max(requested_depth, 1), mtp_mod.max_mtp_depth);
    if (stochastic and stoch_max_depth > 0) return @min(clamped, @as(usize, stoch_max_depth));
    return clamped;
}

pub fn effectiveStochEarlyExitThresh(thresh: f32, step_idx: usize, temperature: f32) f32 {
    _ = step_idx;
    if (temperature <= 0.0 or thresh <= 0.0 or thresh > 1.0) return thresh;
    return thresh;
}

pub fn effectiveStage2Thresh(eff_depth: usize, base: f32, explicit_set: bool, stochastic: bool) f32 {
    if (!(base > 0.0)) return 0.0;
    if (explicit_set or eff_depth >= 6) return base;
    return if (stochastic) 0.68 else 0.65;
}

pub fn shouldUseDynamicVerify(adaptive: bool, eff_depth: usize, eff_thresh: f32) bool {
    return adaptive and eff_depth > hip_graph.max_single_fused_depth and eff_thresh > 0.0;
}

/// CPU mirror of Wave 43A GPU linear Simpson collision-entropy acceptance estimator (`C2>=0.88 -> alpha>=0.93`).
pub fn stochasticAcceptProb(probs: []const f32, temperature: f32) f32 {
    if (probs.len == 0 or !(temperature > 0.0)) return 1.0;
    var c2: f32 = 0.0;
    for (probs) |p| c2 += p * p;
    const kappa = std.math.clamp(0.42 / temperature, 0.30, 0.80);
    return std.math.clamp(1.0 - kappa * @max(0.0, 1.0 - c2), 0.35, 0.99);
}

/// CPU mirror of Wave 43A GPU `w16e_should_stop` strict net-gain Stage-2 entry + decaying Stage-2 continuation gate.
pub fn shouldEarlyExitStep(step_idx: usize, min_d: usize, thresh: f32, eff_thresh: f32, p_step: f32, cum_p: f32, s1_min: f32) bool {
    if (!(eff_thresh > 0.0) or (step_idx + 1) < min_d) return false;
    if (thresh > 1.0) return p_step < thresh;
    const step_floor = @exp2(0.40 * @log2(eff_thresh));
    if ((step_idx + 1) == min_d) return (cum_p < eff_thresh) or (s1_min < step_floor);
    var decay: f32 = 1.0;
    var i: usize = min_d;
    while (i < step_idx + 1) : (i += 1) decay *= 0.86;
    return (cum_p < eff_thresh * decay) or (p_step < 0.82 * step_floor);
}

pub fn canEmbedDraftCtrlPre(eng: anytype) bool {
    for (eng.ranks) |*rk| {
        if (rk.k.w17.w32_copy_sys_to_vram == null) return false;
        if (rk.batch_meta_host.dev == 0 or rk.batch_meta_host.host.len < hip_graph.off_single_fused_pre + 128) return false;
    }
    return true;
}

pub fn canEmbedDraftCtrlOut(eng: anytype, coalesced: bool) bool {
    if (!coalesced) return false;
    const rk0 = &eng.ranks[0];
    return rk0.k.w17.w32_copy_vram_to_sys != null and rk0.batch_meta_host.dev != 0 and
        rk0.batch_meta_host.host.len >= pinned.off_chain_out_192 + 192;
}

pub fn canUseSingleFusedGraph(eng: anytype, slot: usize, eff_depth: usize, use_dynamic: bool) bool {
    if (use_dynamic or slot >= hip_graph.max_single_graph_slots) return false;
    if (eff_depth < 1 or eff_depth > hip_graph.max_single_fused_depth) return false;
    for (eng.ranks) |*rk| {
        if (rk.k.w17.w32_copy_sys_to_vram == null) return false;
        if (rk.batch_meta_host.dev == 0 or rk.batch_meta_host.host.len < hip_graph.off_single_fused_pre + 128) return false;
    }
    return true;
}

fn writeSingleFusedPre(eng: anytype, draft_meta: *const [9]i32, verify_meta: *const [4]i32, actual_init: *const [6]i32, tok_init: []const i32) void {
    const b_dm = std.mem.sliceAsBytes(draft_meta); const b_vm = std.mem.sliceAsBytes(verify_meta);
    const b_ai = std.mem.sliceAsBytes(actual_init); const b_tk = std.mem.sliceAsBytes(tok_init);
    for (eng.ranks) |*rk| {
        const base = rk.batch_meta_host.host[hip_graph.off_single_fused_pre .. hip_graph.off_single_fused_pre + 128];
        @memcpy(base[0..b_dm.len], b_dm); @memcpy(base[48 .. 48 + b_vm.len], b_vm);
        @memcpy(base[64 .. 64 + b_ai.len], b_ai); @memcpy(base[96 .. 96 + b_tk.len], b_tk);
    }
    hip_graph.hostWriteFence();
}

fn writeTailVerifyPre(eng: anytype, verify_meta: *const [4]i32) void {
    const b_vm = std.mem.sliceAsBytes(verify_meta); const z4 = [4]i32{ 0, 0, 0, 0 }; const b_z = std.mem.sliceAsBytes(&z4);
    for (eng.ranks) |*rk| {
        const base = rk.batch_meta_host.host[hip_graph.off_single_fused_pre .. hip_graph.off_single_fused_pre + 128];
        @memcpy(base[48..64], b_vm); @memcpy(base[72..88], b_z);
    }
    hip_graph.hostWriteFence();
}

pub fn stage1Depth(eff_depth: usize) usize {
    return @min(@max(eff_depth, 1), 3);
}

pub fn tempScaledTopProb(logits: []const f32, picked: usize, temperature: f32) f32 {
    if (logits.len == 0) return 0.0;
    const inv_t: f32 = if (temperature > 0.0) 1.0 / temperature else 1.0;
    const max_v = logits[0];
    var z: f32 = 0.0;
    for (logits) |v| z += @exp((v - max_v) * inv_t);
    if (!(z > 0.0) or !std.math.isFinite(z)) return 1.0;
    const p_max = @min(1.0 / z, 1.0);
    if (picked >= logits.len or temperature <= 0.0) return p_max;
    const w_p = @exp((logits[picked] - max_v) * inv_t);
    return @min(w_p / z, p_max);
}

/// Captures (once) and runs `depth` GPU-chained P2P draft steps + verify with ONE single CPU sync.
pub fn runChainedMtpRound(
    eng: anytype, slot: usize, committed_token: u32, pos: u32, mtp_pos: u32, depth: usize,
    temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng, comptime draft_body_fn: anytype,
) !ChainedOutcome {
    const stochastic = (temperature > 0.0 and rng != null);
    const eff_depth: usize = effectiveMtpDepth(depth, stochastic, eng.policy.mtp_stoch_max_depth);
    const m: usize = eff_depth + 1;
    const thresh: f32 = if (eng.policy.mtp_adaptive) effectiveStage2Thresh(eff_depth, eng.policy.mtp_conf_thresh, eng.policy.mtp_conf_thresh_set, false) else 0.0;
    const stoch_thresh: f32 = if (eng.policy.mtp_adaptive) effectiveStage2Thresh(eff_depth, eng.policy.mtp_stoch_thresh, eng.policy.mtp_stoch_thresh_set, true) else 0.0;
    const eff_t: f32 = if (stochastic and stoch_thresh > 0.0 and thresh <= 1.0) stoch_thresh else thresh;
    const use_dynamic = shouldUseDynamicVerify(eng.policy.mtp_adaptive, eff_depth, eff_t);
    const d1: usize = if (use_dynamic) stage1Depth(eff_depth) else eff_depth;
    const short_seq_draft = (@as(usize, mtp_pos) + eff_depth <= eng.cfg.dsa.topk);
    const gidx: usize = hip_graph.graphModeIdx(stochastic, short_seq_draft);
    const d1_slot: usize = d1 - 1;
    const use_single_fused = canUseSingleFusedGraph(eng, slot, eff_depth, use_dynamic);

    const seed: u64 = if (stochastic) rng.?.random().int(u64) else 0;
    const draft_meta = [9]i32{
        @intCast(committed_token), @intCast(mtp_pos), @intCast(mtp_pos + 1), @bitCast(@as(u32, @truncate(seed))),
        @bitCast(@as(u32, @truncate(seed >> 32))), @bitCast(temperature), @intCast(top_k), @bitCast(top_p), @bitCast(min_p),
    };
    var tok_init: [mtp_mod.max_mtp_depth + 1]i32 = @splat(0);
    tok_init[0] = @intCast(committed_token);
    const min_d: i32 = if (use_dynamic) @intCast(d1) else 1;
    const gate_t: f32 = if (use_dynamic) thresh else 0.0;
    const gate_st: f32 = if (use_dynamic) stoch_thresh else 0.0;
    const actual_init = [6]i32{ 2, 0, 0, @bitCast(gate_t), min_d, @bitCast(gate_st) };

    const rk0 = &eng.ranks[0];
    const coalesced = (rk0.d_draft_conf == rk0.d_draft_ids + 64 and rk0.d_actual_rows == rk0.d_draft_ids + 128);
    const embed_pre = !use_single_fused and canEmbedDraftCtrlPre(eng);
    const embed_out = !use_single_fused and canEmbedDraftCtrlOut(eng, coalesced);
    const off_dids: usize = if (coalesced) pinned.off_chain_out_192 else pinned.off_draft_ids;
    const off_dconf: usize = if (coalesced) pinned.off_chain_out_192 + 64 else pinned.off_draft_conf;
    const off_dact: usize = if (coalesced) pinned.off_chain_out_192 + 128 else pinned.off_actual_rows_out;

    var verify_m: usize = m;
    var actual_d_known: usize = eff_depth;
    const FusedBody = struct { fn call(e: anytype, sl: usize, d: usize, st: bool) !void { try runSingleFusedBody(e, sl, d, st, draft_body_fn); } };
    if (use_single_fused) {
        const verify_meta = [4]i32{ 0, @intCast(pos), @intCast(pos + @as(u32, @intCast(m))), 0 };
        writeSingleFusedPre(eng, &draft_meta, &verify_meta, &actual_init, tok_init[0..m]);
        try hip_graph.runSingleFusedGraph(eng, slot, eff_depth, stochastic, @as(usize, pos) + m <= eng.cfg.dsa.topk, FusedBody.call);
    } else {
        const embed_vm = hip_graph.canEmbedVerifyMeta(eng);
        const can_fuse_s2 = (use_dynamic and eff_depth > d1 and eff_depth <= 5 and embed_pre and embed_out and embed_vm);
        if (eng.ranks[0].slots[slot].mtp_chain_graphs[d1_slot][gidx] == null) {
            try captureDraftSegmentGraph(eng, slot, 0, d1, stochastic, short_seq_draft, draft_body_fn);
        }
        if (use_dynamic and eff_depth > d1 and !can_fuse_s2 and eng.ranks[0].slots[slot].mtp_chain_tail_graphs[eff_depth - 4][gidx] == null) {
            try captureDraftSegmentGraph(eng, slot, d1, eff_depth, stochastic, short_seq_draft, draft_body_fn);
        }
        if (eng.shm_seq != 0) {
            for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try eng.hip.syncStream(rk.stream); }
            eng.shm_seq = 0;
        }
        const verify_meta_s1 = [4]i32{ 0, @intCast(pos), @intCast(pos + @as(u32, @intCast(d1 + 1))), 0 };
        if (embed_pre) {
            writeSingleFusedPre(eng, &draft_meta, &verify_meta_s1, &actual_init, tok_init[0..]);
        } else {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                if (rk.k.w17.w29_init_chain_ctrl != null) {
                    var psm = rk.d_step_meta; var par = rk.d_actual_rows; var ptk = rk.prefill_token_ids;
                    var pmode: i32 = 0; var pmt: i32 = @intCast(m); var dm = draft_meta; var ai = actual_init;
                    var args = [_]?*anyopaque{ &psm, &par, &ptk, &pmode, &pmt, &dm[0], &dm[1], &dm[2], &dm[3], &dm[4], &dm[5], &dm[6], &dm[7], &dm[8], &ai[0], &ai[1], &ai[2], &ai[3], &ai[4], &ai[5] };
                    try eng.hip.launchOn(rk.stream, rk.k.w17.w29_init_chain_ctrl, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                } else {
                    try pinned.stageStepMeta(eng, rk, &draft_meta);
                    if (rk.d_actual_rows != 0) try pinned.stageHtod(eng, rk, rk.d_actual_rows, pinned.off_actual_rows_in, std.mem.sliceAsBytes(&actual_init));
                    try pinned.stageHtod(eng, rk, rk.prefill_token_ids, pinned.off_verify_ids, std.mem.sliceAsBytes(tok_init[0..m]));
                }
            }
        }
        const ex1 = if (eng.ranks.len > 1) eng.ranks[1].slots[slot].mtp_chain_graphs[d1_slot][gidx] else null;
        try hip_graph.launchGraphPair(eng, .{ eng.ranks[0].slots[slot].mtp_chain_graphs[d1_slot][gidx], ex1 });

        var fused_s2_ran = false;
        if (use_dynamic) {
            try syncReadDraftCtrl(eng, rk0, eff_depth, coalesced, embed_out);
            actual_d_known = readActualDraftLen(rk0, eff_depth, off_dact);
            if (!isEarlyExitStopped(rk0, off_dact) and eff_depth > d1) {
                if (can_fuse_s2) {
                    actual_d_known = eff_depth;
                    verify_m = eff_depth + 1;
                    const all_short_s2 = (@as(usize, pos) + verify_m <= eng.cfg.dsa.topk);
                    const vgidx: usize = hip_graph.graphModeIdx(stochastic, all_short_s2);
                    if (eng.ranks[0].slots[slot].mtp_chain_tail_verify_graphs[eff_depth - 4][vgidx] == null) {
                        try captureTailVerifyGraph(eng, slot, d1, eff_depth, stochastic, all_short_s2, draft_body_fn);
                    }
                    const vm_s2 = [4]i32{ 0, @intCast(pos), @intCast(pos + @as(u32, @intCast(verify_m))), 0 };
                    writeTailVerifyPre(eng, &vm_s2);
                    const tv1 = if (eng.ranks.len > 1) eng.ranks[1].slots[slot].mtp_chain_tail_verify_graphs[eff_depth - 4][vgidx] else null;
                    try hip_graph.launchGraphPair(eng, .{ eng.ranks[0].slots[slot].mtp_chain_tail_verify_graphs[eff_depth - 4][vgidx], tv1 });
                    fused_s2_ran = true;
                } else {
                    const tx1 = if (eng.ranks.len > 1) eng.ranks[1].slots[slot].mtp_chain_tail_graphs[eff_depth - 4][gidx] else null;
                    try hip_graph.launchGraphPair(eng, .{ eng.ranks[0].slots[slot].mtp_chain_tail_graphs[eff_depth - 4][gidx], tx1 });
                    try syncReadDraftCtrl(eng, rk0, eff_depth, coalesced, embed_out);
                    actual_d_known = readActualDraftLen(rk0, eff_depth, off_dact);
                    verify_m = actual_d_known + 1;
                }
            } else {
                verify_m = actual_d_known + 1;
            }
        }
        if (!fused_s2_ran) {
            const verify_meta = [4]i32{ 0, @intCast(pos), @intCast(pos + @as(u32, @intCast(verify_m))), 0 };
            if (embed_vm) {
                if (!embed_pre or verify_m != d1 + 1) hip_graph.writeVerifyMeta(eng, &verify_meta);
            } else {
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    if (rk.k.w17.w29_init_chain_ctrl != null) {
                        var psm = rk.d_step_meta; var par: u64 = 0; var ptk: u64 = 0;
                        var pmode: i32 = 1; var pmt: i32 = 0; var vm = verify_meta; var z: i32 = 0;
                        var args = [_]?*anyopaque{ &psm, &par, &ptk, &pmode, &pmt, &vm[0], &vm[1], &vm[2], &vm[3], &z, &z, &z, &z, &z, &z, &z, &z, &z, &z, &z };
                        try eng.hip.launchOn(rk.stream, rk.k.w17.w29_init_chain_ctrl, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                    } else try pinned.stageHtod(eng, rk, rk.d_step_meta, pinned.off_verify_meta, std.mem.sliceAsBytes(&verify_meta));
                }
            }
            try hip_graph.runVerifyGraph(eng, slot, verify_m, stochastic, @as(usize, pos) + verify_m <= eng.cfg.dsa.topk);
        }
    }

    // 3) Overlapped pinned D2H + sync reading verify outputs (+ draft control/dists if not already read).
    return finishChainedVerifyReadout(
        eng, eff_depth, verify_m, actual_d_known, use_dynamic, embed_out, coalesced,
        off_dids, off_dconf, off_dact, stochastic, temperature, top_k, top_p, min_p, rng,
    );
}

/// True iff steady-state B=1 can fuse `Post(r-1) + Draft(r) + Verify(r)` into 1 `hipGraphLaunch/rd`.
pub fn canUseSinglePostFusedGraph(eng: anytype, slot: usize, prev_acc: usize, prev_max_d: usize, pos: u32, mtp_pos: u32, depth: usize, stochastic: bool) bool {
    if (!eng.policy.auto_continue) return false;
    const eff_depth = effectiveMtpDepth(depth, stochastic, eng.policy.mtp_stoch_max_depth);
    if (prev_max_d != eff_depth or prev_acc > eff_depth) return false;
    const thresh = if (eng.policy.mtp_adaptive) effectiveStage2Thresh(eff_depth, eng.policy.mtp_conf_thresh, eng.policy.mtp_conf_thresh_set, false) else 0.0;
    const st_t = if (eng.policy.mtp_adaptive) effectiveStage2Thresh(eff_depth, eng.policy.mtp_stoch_thresh, eng.policy.mtp_stoch_thresh_set, true) else 0.0;
    const eff_t = if (stochastic and st_t > 0.0 and thresh <= 1.0) st_t else thresh;
    if (!canUseSingleFusedGraph(eng, slot, eff_depth, shouldUseDynamicVerify(eng.policy.mtp_adaptive, eff_depth, eff_t))) return false;
    return canRunChainedMtp(eng, slot, pos, mtp_pos, eff_depth);
}

/// Runs 1-graph fused `Post(r-1) + Draft(r) + Verify(r)` for steady-state B=1 fixed-depth MTP (`d=1..3`).
pub fn runChainedMtpPostFusedRound(
    eng: anytype, slot: usize, prev_acc: usize, committed_token: u32, pos: u32, mtp_pos: u32, depth: usize,
    temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng,
    comptime post_body_fn: anytype, comptime draft_body_fn: anytype,
) !ChainedOutcome {
    const stochastic = (temperature > 0.0 and rng != null);
    const eff_depth = effectiveMtpDepth(depth, stochastic, eng.policy.mtp_stoch_max_depth);
    const m: usize = eff_depth + 1;
    const seed: u64 = if (stochastic) rng.?.random().int(u64) else 0;
    const draft_meta = [9]i32{
        @intCast(committed_token), @intCast(mtp_pos), @intCast(mtp_pos + 1), @bitCast(@as(u32, @truncate(seed))),
        @bitCast(@as(u32, @truncate(seed >> 32))), @bitCast(temperature), @intCast(top_k), @bitCast(top_p), @bitCast(min_p),
    };
    const verify_meta = [4]i32{ 0, @intCast(pos), @intCast(pos + @as(u32, @intCast(m))), 0 };
    const actual_init = [6]i32{ 2, 0, 0, 0, 1, 0 };
    var tok_init: [mtp_mod.max_mtp_depth + 1]i32 = @splat(0);
    tok_init[0] = @intCast(committed_token);
    writeSingleFusedPre(eng, &draft_meta, &verify_meta, &actual_init, tok_init[0..m]);
    const PostFusedBody = struct {
        fn call(e: anytype, sl: usize, d: usize, pa: usize, st: bool) !void {
            try post_body_fn(e, sl, pa, pa < d);
            try runSingleFusedBody(e, sl, d, st, draft_body_fn);
        }
    };
    try hip_graph.runSinglePostFusedGraph(eng, slot, eff_depth, prev_acc, stochastic, @as(usize, pos) + m <= eng.cfg.dsa.topk, PostFusedBody.call);
    const rk0 = &eng.ranks[0];
    const coalesced = (rk0.d_draft_conf == rk0.d_draft_ids + 64 and rk0.d_actual_rows == rk0.d_draft_ids + 128);
    const off_dids: usize = if (coalesced) pinned.off_chain_out_192 else pinned.off_draft_ids;
    const off_dconf: usize = if (coalesced) pinned.off_chain_out_192 + 64 else pinned.off_draft_conf;
    const off_dact: usize = if (coalesced) pinned.off_chain_out_192 + 128 else pinned.off_actual_rows_out;
    return finishChainedVerifyReadout(
        eng, eff_depth, m, eff_depth, false, false, coalesced,
        off_dids, off_dconf, off_dact, stochastic, temperature, top_k, top_p, min_p, rng,
    );
}

fn finishChainedVerifyReadout(
    eng: anytype, eff_depth: usize, verify_m: usize, actual_d_known: usize, use_dynamic: bool, embed_out: bool,
    coalesced: bool, off_dids: usize, off_dconf: usize, off_dact: usize, stochastic: bool,
    temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng,
) !ChainedOutcome {
    const rk0 = &eng.ranks[0];
    const k: usize = sampling.gpu_topk_k;
    const d_m_bytes = (if (use_dynamic) actual_d_known else eff_depth) * 128 * @sizeOf(f32);
    try eng.hip.setDevice(rk0.device_id);
    if (!use_dynamic and !embed_out) try queueDraftCtrlDtoh(eng, rk0, eff_depth, coalesced);
    if (stochastic) {
        try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_draft_mvals .. pinned.off_draft_mvals + d_m_bytes], rk0.d_draft_mvals, rk0.stream);
        try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_draft_mids .. pinned.off_draft_mids + d_m_bytes], rk0.d_draft_mids, rk0.stream);
    }
    var out: ChainedOutcome = .{ .actual_draft_len = actual_d_known, .outcome = undefined };
    if (stochastic) {
        var all_vals: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]f32 = undefined;
        var all_ids: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]i32 = undefined;
        try pinned.readTopkRows(eng, 0, verify_m, false, &all_vals, &all_ids);
        const actual_depth = if (use_dynamic) actual_d_known else readActualDraftLen(rk0, eff_depth, off_dact);
        const actual_m = actual_depth + 1;
        out.actual_draft_len = actual_depth;
        const h_dids: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + off_dids));
        const h_mvals: [*]const f32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + pinned.off_draft_mvals));
        const h_mids: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + pinned.off_draft_mids));
        var draft_dists: [mtp_mod.max_mtp_depth]sampling.TopKDist = undefined;
        for (0..actual_depth) |di| {
            out.drafts[di] = @intCast(@max(h_dids[di], 0));
            draft_dists[di] = sampling.buildTopKDist(h_mvals[di * 128 .. (di + 1) * 128], h_mids[di * 128 .. (di + 1) * 128], temperature, top_k, top_p, min_p);
        }
        var target_dists: [mtp_mod.max_mtp_depth + 1]sampling.TopKDist = undefined;
        var row_vals: [sampling.max_merged_cands]f32 = undefined;
        var row_ids: [sampling.max_merged_cands]i32 = undefined;
        for (0..actual_m) |r| {
            var count: usize = 0;
            for (0..eng.ranks.len) |ri| {
                @memcpy(row_vals[count .. count + k], all_vals[ri][r * k .. (r + 1) * k]);
                @memcpy(row_ids[count .. count + k], all_ids[ri][r * k .. (r + 1) * k]);
                count += k;
            }
            target_dists[r] = sampling.buildTopKDist(row_vals[0..count], row_ids[0..count], temperature, top_k, top_p, min_p);
        }
        out.outcome = try sampling.verifyStochasticDrafts(out.drafts[0..actual_depth], draft_dists[0..actual_depth], target_dists[0..actual_m], rng.?);
    } else {
        var verified: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0);
        try pinned.readArgmaxRows(eng, verify_m, false, verified[0..verify_m]);
        const actual_depth = if (use_dynamic) actual_d_known else readActualDraftLen(rk0, eff_depth, off_dact);
        const actual_m = actual_depth + 1;
        out.actual_draft_len = actual_depth;
        const h_dids: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + off_dids));
        for (0..actual_depth) |di| out.drafts[di] = @intCast(@max(h_dids[di], 0));
        out.outcome = try mtp_mod.verifyGreedyDrafts(out.drafts[0..actual_depth], verified[0..actual_m]);
    }
    if (rk0.d_draft_conf != 0 and out.actual_draft_len > 0) {
        const h_conf: [*]const f32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + off_dconf));
        var csum: f32 = 0.0;
        for (0..out.actual_draft_len) |di| csum += h_conf[di];
        out.mean_conf = csum / @as(f32, @floatFromInt(out.actual_draft_len));
    }
    return out;
}

fn queueDraftCtrlDtoh(eng: anytype, rk0: anytype, eff_depth: usize, coalesced: bool) !void {
    if (coalesced) {
        try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_chain_out_192 .. pinned.off_chain_out_192 + 192], rk0.d_draft_ids, rk0.stream);
        return;
    }
    const d_id_bytes = eff_depth * @sizeOf(i32);
    try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_draft_ids .. pinned.off_draft_ids + d_id_bytes], rk0.d_draft_ids, rk0.stream);
    if (rk0.d_draft_conf != 0) try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_draft_conf .. pinned.off_draft_conf + d_id_bytes], rk0.d_draft_conf, rk0.stream);
    if (rk0.d_actual_rows != 0) try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_actual_rows_out .. pinned.off_actual_rows_out + 16], rk0.d_actual_rows, rk0.stream);
}

fn syncReadDraftCtrl(eng: anytype, rk0: anytype, eff_depth: usize, coalesced: bool, embed_out: bool) !void {
    try eng.hip.setDevice(rk0.device_id);
    if (!embed_out) try queueDraftCtrlDtoh(eng, rk0, eff_depth, coalesced);
    try eng.hip.syncStream(rk0.stream);
}

fn isEarlyExitStopped(rk0: anytype, off_dact: usize) bool {
    if (rk0.d_actual_rows == 0) return false;
    const h_act: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + off_dact));
    return h_act[2] != 0;
}

fn readActualDraftLen(rk0: anytype, max_depth: usize, off_dact: usize) usize {
    if (rk0.d_actual_rows == 0) return max_depth;
    const h_act: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + off_dact));
    const raw: usize = @intCast(@max(h_act[1], 1));
    return @min(raw, max_depth);
}

/// Pre-captures single-slot chained MTP draft + verify (+ Post+Draft+Verify when auto_continue=on).
pub fn warmupSingleMtpGraphs(eng: anytype, comptime post_body_fn: anytype, comptime draft_body_fn: anytype) void {
    if (!eng.mtp_enabled or !eng.policy.graphs or !eng.policy.shm_ar or eng.num_slots == 0) return;
    const n_slots = hip_graph.warmupSlotCount(eng.num_slots);
    for (0..n_slots) |slot| {
        const sl = &eng.ranks[0].slots[slot];
        if (sl.mtp_last_norm == 0 or sl.mtp_max_depth == 0) continue;
        const req_d: usize = @min(@max(@as(usize, eng.policy.mtp_depth), 1), @as(usize, sl.mtp_max_depth));
        for ([_]bool{ false, true }) |stoch| {
            const eff_d = effectiveMtpDepth(req_d, stoch, eng.policy.mtp_stoch_max_depth);
            if (!canRunChainedMtp(eng, slot, 0, 0, eff_d)) continue;
            const gt = effectiveStage2Thresh(eff_d, eng.policy.mtp_conf_thresh, eng.policy.mtp_conf_thresh_set, false);
            const st_t = effectiveStage2Thresh(eff_d, eng.policy.mtp_stoch_thresh, eng.policy.mtp_stoch_thresh_set, true);
            const eff_t: f32 = if (stoch and st_t > 0.0 and gt <= 1.0) st_t else gt;
            const dyn = shouldUseDynamicVerify(eng.policy.mtp_adaptive, eff_d, eff_t);
            const d1 = if (dyn) stage1Depth(eff_d) else eff_d;
            if (canUseSingleFusedGraph(eng, slot, eff_d, dyn)) {
                const FusedBody = struct { fn call(e: anytype, sl_i: usize, d: usize, st: bool) !void { try runSingleFusedBody(e, sl_i, d, st, draft_body_fn); } };
                hip_graph.captureSingleFusedGraph(eng, slot, eff_d, stoch, true, FusedBody.call) catch return;
                if (eng.policy.auto_continue) {
                    const PFB = struct { fn call(e: anytype, sl_i: usize, d: usize, pa: usize, st: bool) !void { try post_body_fn(e, sl_i, pa, pa < d); try runSingleFusedBody(e, sl_i, d, st, draft_body_fn); } };
                    for (0..eff_d + 1) |pa| hip_graph.captureSinglePostFusedGraph(eng, slot, eff_d, pa, stoch, true, PFB.call) catch return;
                }
            } else {
                captureDraftSegmentGraph(eng, slot, 0, d1, stoch, true, draft_body_fn) catch return;
                const rk0 = &eng.ranks[0];
                const coal = (rk0.d_draft_conf == rk0.d_draft_ids + 64 and rk0.d_actual_rows == rk0.d_draft_ids + 128);
                const fuse_s2 = (dyn and eff_d > d1 and eff_d <= 5 and canEmbedDraftCtrlPre(eng) and canEmbedDraftCtrlOut(eng, coal) and hip_graph.canEmbedVerifyMeta(eng));
                if (fuse_s2) {
                    captureTailVerifyGraph(eng, slot, d1, eff_d, stoch, true, draft_body_fn) catch return;
                    hip_graph.captureVerifyGraph(eng, slot, d1 + 1, stoch, true) catch return;
                } else {
                    if (dyn and eff_d > d1) captureDraftSegmentGraph(eng, slot, d1, eff_d, stoch, true, draft_body_fn) catch return;
                    if (dyn) {
                        for (d1 + 1..eff_d + 2) |vm| hip_graph.captureVerifyGraph(eng, slot, vm, stoch, true) catch return;
                    } else hip_graph.captureVerifyGraph(eng, slot, eff_d + 1, stoch, true) catch return;
                }
            }
        }
    }
}

fn runSingleFusedBody(eng: anytype, slot: usize, depth: usize, stochastic: bool, comptime draft_body_fn: anytype) !void {
    const m: usize = depth + 1;
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const src = rk.batch_meta_host.dev + hip_graph.off_single_fused_pre;
        try hip_graph.launchCopySysToVram(eng, rk, rk.d_step_meta, src, 48, rk.d_actual_rows, src + 64, 24, rk.prefill_token_ids, src + 96, @intCast(m * @sizeOf(i32)), 0, 0, 0);
    }
    try runDraftStepsBody(eng, slot, 0, depth, stochastic, false, draft_body_fn);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try hip_graph.launchCopySysToVram(eng, rk, rk.d_step_meta, rk.batch_meta_host.dev + hip_graph.off_single_fused_pre + 48, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }
    try hip_graph.runVerifyBody(eng, slot, m, stochastic);
}

fn runDraftStepsBody(eng: anytype, slot: usize, start_step: usize, end_depth: usize, stochastic: bool, allow_skip: bool, comptime draft_body_fn: anytype) !void {
    const dh0 = eng.ranks[0].draft_lm_head;
    const use_ranked = ((dh0.i8w32_w != 0 or dh0.q_codes != 0) and eng.ranks[0].d_draft_lut != 0 and eng.ranks[0].host_draft_lut.len > 0);
    const prev_skip = eng.capture_skip_flag;
    defer eng.capture_skip_flag = prev_skip;
    for (start_step..end_depth) |di| {
        eng.capture_skip_flag = allow_skip and (di > start_step);
        try draft_body_fn(eng, slot, 0, stochastic);
        const si: usize = di & 7;
        var pstep: i32 = @intCast(di); var pmaxd: i32 = @intCast(end_depth);
        var pk: i32 = if (stochastic) @intCast(sampling.gpu_topk_k) else 2; var pstoch: i32 = if (stochastic) 1 else 0;
        for (eng.ranks, 0..) |*rk, ri| {
            const peer = &eng.ranks[1 - ri];
            try eng.hip.setDevice(rk.device_id);
            var plv = if (stochastic) rk.topk_vals_buf else rk.argmax_val_buf; var pli = if (stochastic) rk.topk_ids_buf else rk.argmax_buf;
            var plut: u64 = if (use_ranked) rk.d_draft_lut else 0; var plut_len: i32 = if (use_ranked) @intCast(rk.host_draft_lut.len) else 0;
            var ppv = peer.p2p_draft_vals + si * 64 * 4; var ppi = peer.p2p_draft_ids + si * 64 * 4;
            var pliv = rk.p2p_draft_vals + si * 64 * 4; var plii = rk.p2p_draft_ids + si * 64 * 4;
            var prflg = peer.p2p_draft_flag + si * 64; var plflg = rk.p2p_draft_flag + si * 64; var plseq = rk.p2p_draft_seq + si * 64;
            var pmeta = rk.d_step_meta; var pact = rk.d_actual_rows; var pdids = rk.d_draft_ids; var pvids = rk.prefill_token_ids;
            var pmv: u64 = if (stochastic) rk.d_draft_mvals else 0; var pmi: u64 = if (stochastic) rk.d_draft_mids else 0;
            var pconf = rk.d_draft_conf; var prid: i32 = @intCast(ri);
            var args = [_]?*anyopaque{ &plv, &pli, &plut, &ppv, &ppi, &pliv, &plii, &prflg, &plflg, &plseq, &pmeta, &pact, &pdids, &pvids, &pmv, &pmi, &pconf, &pstep, &pmaxd, &pk, &plut_len, &pstoch, &prid };
            try eng.hip.launchOn(rk.stream, rk.k.w16.p2p_draft_step_merge_v3, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        }
    }
}

fn captureDraftSegmentGraph(eng: anytype, slot: usize, start_step: usize, end_depth: usize, stochastic: bool, short_seq: bool, comptime draft_body_fn: anytype) !void {
    const gidx_chk: usize = hip_graph.graphModeIdx(stochastic, short_seq);
    const is_tail = (start_step > 0);
    const already = if (is_tail) eng.ranks[0].slots[slot].mtp_chain_tail_graphs[end_depth - 4][gidx_chk] else eng.ranks[0].slots[slot].mtp_chain_graphs[end_depth - 1][gidx_chk];
    if (already != null) return;
    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try eng.hip.syncStream(rk.stream); }
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    const prev_skip_dsa = eng.capture_skip_dsa_indexer;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq; eng.capturing_graph = true;
    defer { eng.capturing_graph = false; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try hip_api.check(eng.hip.hipStreamBeginCapture(rk.stream, hip_api.capture_mode_relaxed)); }
    errdefer abortChainCapture(eng);
    if (!is_tail and canEmbedDraftCtrlPre(eng)) {
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            const src = rk.batch_meta_host.dev + hip_graph.off_single_fused_pre;
            try hip_graph.launchCopySysToVram(eng, rk, rk.d_step_meta, src, 48, rk.d_actual_rows, src + 64, 24, rk.prefill_token_ids, src + 96, 32, 0, 0, 0);
        }
    }
    try runDraftStepsBody(eng, slot, start_step, end_depth, stochastic, is_tail, draft_body_fn);
    const rk0 = &eng.ranks[0];
    const coalesced = (rk0.d_draft_conf == rk0.d_draft_ids + 64 and rk0.d_actual_rows == rk0.d_draft_ids + 128);
    if (canEmbedDraftCtrlOut(eng, coalesced)) {
        try eng.hip.setDevice(rk0.device_id);
        var d0: u64 = rk0.batch_meta_host.dev + pinned.off_chain_out_192; var s0: u64 = rk0.d_draft_ids; var b0: i64 = 192;
        var z64: u64 = 0; var zb: i64 = 0;
        var cargs = [_]?*anyopaque{ &d0, &s0, &b0, &z64, &z64, &zb, &z64, &z64, &zb, &z64, &z64, &zb, &z64, &z64, &zb, &z64, &z64, &zb };
        try eng.hip.launchOn(rk0.stream, rk0.k.w17.w32_copy_vram_to_sys, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &cargs);
    }
    const gidx: usize = hip_graph.graphModeIdx(stochastic, short_seq);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        var g: hip_api.HipGraph = null;
        try hip_api.check(eng.hip.hipStreamEndCapture(rk.stream, &g));
        defer if (g != null) { _ = eng.hip.hipGraphDestroy(g); };
        var exec: hip_api.HipGraphExec = null;
        try hip_api.check(eng.hip.hipGraphInstantiate(&exec, g, null, null, 0));
        if (is_tail) rk.slots[slot].mtp_chain_tail_graphs[end_depth - 4][gidx] = exec else rk.slots[slot].mtp_chain_graphs[end_depth - 1][gidx] = exec;
    }
}

fn abortChainCapture(eng: anytype) void {
    eng.capturing_graph = false;
    for (eng.ranks) |*rk| {
        eng.hip.setDevice(rk.device_id) catch {};
        var g: hip_api.HipGraph = null;
        if (eng.hip.hipStreamEndCapture(rk.stream, &g) == 0 and g != null) _ = eng.hip.hipGraphDestroy(g);
        if (rk.aux_stream != null) {
            var g2: hip_api.HipGraph = null;
            if (eng.hip.hipStreamEndCapture(rk.aux_stream, &g2) == 0 and g2 != null) _ = eng.hip.hipGraphDestroy(g2);
        }
    }
}

/// Captures a fused Stage-2 Tail Draft + Ctrl Out + Bridge + Verify(M=end_depth+1) graph for d=4..5.
fn captureTailVerifyGraph(eng: anytype, slot: usize, start_step: usize, end_depth: usize, stochastic: bool, short_seq: bool, comptime draft_body_fn: anytype) !void {
    const gidx: usize = hip_graph.graphModeIdx(stochastic, short_seq);
    if (eng.ranks[0].slots[slot].mtp_chain_tail_verify_graphs[end_depth - 4][gidx] != null) return;
    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try eng.hip.syncStream(rk.stream); }
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    const prev_skip_dsa = eng.capture_skip_dsa_indexer; const prev_exact = eng.capture_exact_rows; const prev_skip = eng.capture_skip_flag;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq; eng.capture_exact_rows = false; eng.capture_skip_flag = false; eng.capturing_graph = true;
    defer { eng.capturing_graph = false; eng.capture_skip_flag = prev_skip; eng.capture_exact_rows = prev_exact; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try hip_api.check(eng.hip.hipStreamBeginCapture(rk.stream, hip_api.capture_mode_relaxed)); }
    errdefer abortChainCapture(eng);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try hip_graph.launchCopySysToVram(eng, rk, rk.d_actual_rows + 8, rk.batch_meta_host.dev + hip_graph.off_single_fused_pre + 72, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }
    try runDraftStepsBody(eng, slot, start_step, end_depth, stochastic, false, draft_body_fn);
    const rk0 = &eng.ranks[0];
    try eng.hip.setDevice(rk0.device_id);
    var d0: u64 = rk0.batch_meta_host.dev + pinned.off_chain_out_192; var s0: u64 = rk0.d_draft_ids; var b0: i64 = 192;
    var z64: u64 = 0; var zb: i64 = 0;
    var cargs = [_]?*anyopaque{ &d0, &s0, &b0, &z64, &z64, &zb, &z64, &z64, &zb, &z64, &z64, &zb, &z64, &z64, &zb, &z64, &z64, &zb };
    try eng.hip.launchOn(rk0.stream, rk0.k.w17.w32_copy_vram_to_sys, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &cargs);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try hip_graph.launchCopySysToVram(eng, rk, rk.d_step_meta, rk.batch_meta_host.dev + hip_graph.off_single_fused_pre + 48, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }
    try hip_graph.runVerifyBody(eng, slot, end_depth + 1, stochastic);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        var g: hip_api.HipGraph = null;
        try hip_api.check(eng.hip.hipStreamEndCapture(rk.stream, &g));
        defer if (g != null) { _ = eng.hip.hipGraphDestroy(g); };
        var exec: hip_api.HipGraphExec = null;
        try hip_api.check(eng.hip.hipGraphInstantiate(&exec, g, null, null, 0));
        rk.slots[slot].mtp_chain_tail_verify_graphs[end_depth - 4][gidx] = exec;
    }
}
