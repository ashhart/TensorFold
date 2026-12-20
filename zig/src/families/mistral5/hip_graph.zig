//! Static TP2 HIP Graph capture and replay for M=1 decode, M=depth+1 MTP verify, MTP draft, and batched B=2..16 decode.
const std = @import("std");
const hip_api = @import("hip_api.zig");
const mtp_mod = @import("mtp.zig");
const steps = @import("hip_steps.zig");
const hip_prefill = @import("hip_prefill.zig");
const hip_mtp = @import("hip_mtp.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w16 = @import("hip_ops_w16.zig");
const sampling = @import("hip_sampling.zig");
const pinned = @import("hip_pinned.zig");
const hip_dag = @import("hip_dag.zig");

pub const prefill_graph_buckets = [_]usize{ 16, 32, 48, 64, 96, 128, 192, 256 };
pub const max_single_graph_slots: usize = 16;
pub const max_single_fused_depth: usize = 3;
pub const max_post_batch_rows: usize = 64;

/// Dedicated coherent host staging tail inside `rk.batch_meta_host` (640 KiB; pinned.zig ends at 626688).
pub const off_single_fused_pre: usize = 626688; // 128 B (626688..626816)
pub const off_batch_fused_pre: usize = 627200; // 1152 B (627200..628352)
pub const off_batch_s3_pack: usize = 628736; // 4224 B (628736..632960 <= 655360)

pub fn prefillBucketIdx(len: usize) ?usize {
    if (len < 2 or len > 256) return null;
    for (prefill_graph_buckets, 0..) |b, i| if (len <= b) return i;
    return null;
}

pub fn prefillGraphBucket(len: usize) ?usize {
    return if (prefillBucketIdx(len)) |bi| prefill_graph_buckets[bi] else null;
}

pub fn isPrefillGraphBucket(len: usize) bool {
    return prefillBucketIdx(len) != null;
}

pub fn canUseSmallPrefillGraph(eng: anytype, slot: usize, start_pos: u32, len: usize) bool {
    if (!eng.policy.graphs or !eng.policy.shm_ar) return false;
    if (eng.world > 1 and !eng.p2p_enabled) return false;
    if (prefillBucketIdx(len) == null) return false;
    if (eng.cfg.gdp.qk_head_dim != 128 or eng.cfg.gdp.v_head_dim != 64 or eng.cfg.gdp.num_householder != 3) return false;
    if (eng.ranks[0].slots[slot].gdp_cur_slot != 0) return false;
    return eng.policy.kv_mode == .device or start_pos + @as(u32, @intCast(len)) <= eng.ranks[0].slots[slot].slot_hot_tokens;
}

pub const warmup_max_slots: usize = 8;

pub fn warmupSlotCount(num_slots: usize) usize {
    return @min(num_slots, warmup_max_slots);
}

/// Pre-captures mode-agnostic small-N prefill HIP graphs across all active MTP slots (0ms first-request capture).
pub fn warmupSmallPrefillGraphs(eng: anytype) void {
    if (!eng.policy.graphs or !eng.policy.shm_ar or eng.num_slots == 0) return;
    if (eng.world > 1 and !eng.p2p_enabled) return;
    if (eng.cfg.gdp.qk_head_dim != 128 or eng.cfg.gdp.v_head_dim != 64 or eng.cfg.gdp.num_householder != 3) return;
    const n_slots = warmupSlotCount(eng.num_slots);
    for (0..n_slots) |slot| {
        const hot = eng.ranks[0].slots[slot].slot_hot_tokens;
        for (0..prefill_graph_buckets.len) |bi| {
            if (eng.policy.kv_mode != .device and hot < prefill_graph_buckets[bi]) continue;
            captureSmallPrefillGraph(eng, slot, bi) catch return;
        }
    }
}

fn captureSmallPrefillGraph(eng: anytype, slot: usize, bi: usize) !void {
    if (eng.ranks[0].slots[slot].prefill_graphs[bi] != null) return;
    const bucket = prefill_graph_buckets[bi];
    const dim: i32 = @intCast(eng.cfg.dim);
    try syncAllRanks(eng);
    const saved_seq = eng.shm_seq;
    const saved_p2p = eng.p2p_ar_seq;
    eng.shm_seq = 0;
    eng.p2p_ar_seq = 0;
    eng.exact_rows_active = true;
    defer {
        eng.capturing_graph = false;
        eng.exact_rows_active = false;
        eng.shm_seq = saved_seq;
        eng.p2p_ar_seq = saved_p2p;
    }
    try beginCaptureAll(eng);
    errdefer abortCaptureAll(eng);
    var dummy: [256]u32 = @splat(0);
    try hip_prefill.runChunkLayers(eng, slot, dummy[0..bucket], 0, null, null, false, true);
    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        const qm = ops_w15.linearQuantMode(rk.lm_head, 1, dim);
        const use_q = (qm != 0 and dim <= 4096 and (dim & 31) == 0 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
        var pst = rk.streams; var prl = rk.readout_logit; var pnw = rk.final_norm;
        var pout = rk.norm_buf; var pmtp = rk.slots[slot].mtp_last_norm;
        var pq: u64 = if (use_q) rk.exl3_dense_xq else 0; var pqsc: u64 = if (use_q) rk.exl3_dense_xsc else 0;
        var pmeta = rk.d_step_meta; var pqm: i32 = if (use_q) qm else 0; var pmr: i32 = @intCast(bucket);
        var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals); var pdim = dim; var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pst, &prl, &pnw, &pout, &pmtp, &pq, &pqsc, &pmeta, &pqm, &pmr, &pnres, &pdim, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.w15.w18_wide_read_norm_last_ind, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (use_q) rk.setDenseQuant(rk.norm_buf, qm, 1, dim);
        const v_sh: i32 = @intCast(rk.dims.vocab_shard);
        try hip_ops.gemvLinear(eng, rk, rk.lm_head, rk.norm_buf, rk.logits_f32_buf, v_sh, dim, true);
    }
    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); rk.slots[slot].prefill_graphs[bi] = try endCaptureRank(eng, rk); }
}

/// Captures (once per slot/bucket, shared by greedy & stochastic) and replays small-N prefill + 1-row lm_head graph.
pub fn runSmallPrefillGraph(eng: anytype, slot: usize, token_ids: []const u32, start_pos: u32, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng) !u32 {
    const bi = prefillBucketIdx(token_ids.len) orelse return error.InvalidPrefillBucket;
    const bucket = prefill_graph_buckets[bi];
    const m = token_ids.len;
    const need_topk = temperature > 0.0 and rng != null;
    try captureSmallPrefillGraph(eng, slot, bi);
    var ids_i32: [256]i32 = @splat(0);
    for (token_ids, 0..) |t, i| ids_i32[i] = @intCast(t);
    const meta = [4]i32{ 0, @intCast(start_pos), @intCast(start_pos + @as(u32, @intCast(m))), @intCast(m) };
    if (eng.shm_seq != 0) { try syncAllRanks(eng); eng.shm_seq = 0; }
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try pinned.stageStepMeta(eng, rk, &meta);
        try pinned.stageHtod(eng, rk, rk.prefill_token_ids, pinned.off_prefill_ids_256, std.mem.sliceAsBytes(ids_i32[0..bucket]));
    }
    const ex1 = if (eng.ranks.len > 1) eng.ranks[1].slots[slot].prefill_graphs[bi] else null;
    try launchGraphPair(eng, .{ eng.ranks[0].slots[slot].prefill_graphs[bi], ex1 });
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const v_sh: i32 = @intCast(rk.dims.vocab_shard);
        if (need_topk) try hip_ops.launchTopkFast(eng, rk, 1, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k)) else try hip_ops.launchArgmaxFast(eng, rk, 1, v_sh, @intCast(rk.dims.vocab_start));
    }
    if (!need_topk) return eng.readDistributedArgmax();
    const dist = try eng.readDistributedTopKDist(0, temperature, top_k, top_p, min_p);
    return dist.sample(rng.?);
}

pub fn graphModeIdx(need_topk: bool, short_seq: bool) usize {
    return (if (need_topk) @as(usize, 1) else 0) | (if (short_seq) @as(usize, 2) else 0);
}

fn destroyExec(hip: *const hip_api.Hip, slot: *hip_api.HipGraphExec) void {
    if (slot.* != null) { _ = hip.hipGraphExecDestroy(slot.*); slot.* = null; }
}

pub const BatchGraphCache = struct {
    /// Indexed by `[rank][B - 2][mode]` where `mode = (any_stoch ? 1 : 0) | (short_seq ? 2 : 0)` for `B = 2..16`.
    execs: [2][15][4]hip_api.HipGraphExec = @splat(@splat(@splat(null))),
    mtp_draft_execs: [2][15][2]hip_api.HipGraphExec = @splat(@splat(@splat(null))),
    mtp_chain_execs: [2][15][mtp_mod.max_mtp_depth][4]hip_api.HipGraphExec = @splat(@splat(@splat(@splat(null)))),
    mtp_verify_execs: [2][15][mtp_mod.max_mtp_depth][4]hip_api.HipGraphExec = @splat(@splat(@splat(@splat(null)))),
    mtp_fused_execs: [2][15][mtp_mod.max_mtp_depth][4]hip_api.HipGraphExec = @splat(@splat(@splat(@splat(null)))),
    mtp_post_execs: [2][15][max_post_batch_rows + 1]hip_api.HipGraphExec = @splat(@splat(@splat(null))),
    single_fused_execs: [2][max_single_graph_slots][max_single_fused_depth][4]hip_api.HipGraphExec = @splat(@splat(@splat(@splat(null)))),
    single_post_execs: [2][max_single_graph_slots][mtp_mod.max_mtp_depth + 1][2]hip_api.HipGraphExec = @splat(@splat(@splat(@splat(null)))),
    single_post_fused_execs: [2][max_single_graph_slots][max_single_fused_depth][max_single_fused_depth + 1][4]hip_api.HipGraphExec = @splat(@splat(@splat(@splat(@splat(null))))),
    launcher: hip_dag.DualRankLauncher = .{},

    pub fn deinit(self: *BatchGraphCache, hip: *const hip_api.Hip, ranks: anytype) void {
        self.launcher.deinit();
        for (ranks, 0..) |*rk, ri| {
            hip.setDevice(rk.device_id) catch {};
            for (0..15) |bi| {
                for (0..4) |si| destroyExec(hip, &self.execs[ri][bi][si]);
                for (0..2) |si| destroyExec(hip, &self.mtp_draft_execs[ri][bi][si]);
                for (0..mtp_mod.max_mtp_depth) |di| for (0..4) |si| {
                    destroyExec(hip, &self.mtp_chain_execs[ri][bi][di][si]);
                    destroyExec(hip, &self.mtp_verify_execs[ri][bi][di][si]);
                    destroyExec(hip, &self.mtp_fused_execs[ri][bi][di][si]);
                };
                for (0..max_post_batch_rows + 1) |ti| destroyExec(hip, &self.mtp_post_execs[ri][bi][ti]);
            }
            for (0..max_single_graph_slots) |sl| {
                for (0..max_single_fused_depth) |di| {
                    for (0..4) |si| destroyExec(hip, &self.single_fused_execs[ri][sl][di][si]);
                    for (0..max_single_fused_depth + 1) |ai| for (0..4) |si| destroyExec(hip, &self.single_post_fused_execs[ri][sl][di][ai][si]);
                }
                for (0..mtp_mod.max_mtp_depth + 1) |ai| for (0..2) |rb| destroyExec(hip, &self.single_post_execs[ri][sl][ai][rb]);
            }
        }
    }
};

/// In-graph L2/MALL-coherent SCOPE_SYS copy (1..4 regions, 0B scratch, zero SDMA stale-L2 hazard on gfx1201).
pub fn launchCopySysToVram(eng: anytype, rk: anytype, d0: u64, s0: u64, b0: i64, d1: u64, s1: u64, b1: i64, d2: u64, s2: u64, b2: i64, d3: u64, s3: u64, b3: i64) !void {
    var ld0 = d0; var ls0 = s0; var lb0 = b0; var ld1 = d1; var ls1 = s1; var lb1 = b1;
    var ld2 = d2; var ls2 = s2; var lb2 = b2; var ld3 = d3; var ls3 = s3; var lb3 = b3;
    var args = [_]?*anyopaque{ &ld0, &ls0, &lb0, &ld1, &ls1, &lb1, &ld2, &ls2, &lb2, &ld3, &ls3, &lb3 };
    try eng.hip.launchOn(rk.stream, rk.k.w17.w32_copy_sys_to_vram, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

/// Serializes coherent host staging writes before PCIe doorbell (`hipGraphLaunch`).
pub inline fn hostWriteFence() void {
    var barrier: u32 = 0;
    _ = @atomicRmw(u32, &barrier, .Xchg, 1, .seq_cst);
}

/// Returns true when verify_meta can be embedded as Node 0 inside `captureVerifyGraph` (0 eager launches).
pub fn canEmbedVerifyMeta(eng: anytype) bool {
    for (eng.ranks) |*rk| {
        if (rk.k.w17.w32_copy_sys_to_vram == null) return false;
        if (rk.batch_meta_host.dev == 0 or rk.batch_meta_host.host.len < off_single_fused_pre + 128) return false;
    }
    return true;
}

/// Stages 16-byte `verify_meta` into coherent host staging tail (`off_single_fused_pre + 48`) + fence.
pub fn writeVerifyMeta(eng: anytype, meta: *const [4]i32) void {
    const bm = std.mem.sliceAsBytes(meta);
    for (eng.ranks) |*rk| @memcpy(rk.batch_meta_host.host[off_single_fused_pre + 48 .. off_single_fused_pre + 64], bm);
    hostWriteFence();
}

/// Launches rank-0 and rank-1 graphs concurrently via pinned DualRankLauncher (<1 us TP2 launch skew).
pub fn launchGraphPair(eng: anytype, execs: [2]hip_api.HipGraphExec) !void {
    if (eng.shm_seq != 0) { try syncAllRanks(eng); eng.shm_seq = 0; }
    try eng.batch_graphs.launcher.launchPair(&eng.hip, eng.ranks, execs);
}

/// Captures (once per slot/mode/short_seq) and launches the TP2 M=1 decode graph (skips DSA indexer when seq<=topk).
pub fn runDecodeGraph(eng: anytype, slot: usize, need_topk: bool, short_seq: bool) !void {
    const gidx: usize = graphModeIdx(need_topk, short_seq);
    if (eng.ranks[0].slots[slot].decode_graphs[gidx] == null) {
        try syncAllRanks(eng);
        const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
        const prev_skip_dsa = eng.capture_skip_dsa_indexer;
        eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq;
        defer { eng.capturing_graph = false; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
        try beginCaptureAll(eng);
        errdefer abortCaptureAll(eng);
        try steps.runStep(eng, slot, 0, true, need_topk);
        try endCaptureAll(eng, slot, 0, gidx, .decode);
    }
    const ex1 = if (eng.ranks.len > 1) eng.ranks[1].slots[slot].decode_graphs[gidx] else null;
    try launchGraphPair(eng, .{ eng.ranks[0].slots[slot].decode_graphs[gidx], ex1 });
}

/// Captures (once per slot/mode) and launches the TP2 MTP draft body graph (reads pos from `d_step_meta`).
pub fn runMtpDraftGraph(eng: anytype, slot: usize, need_topk: bool) !void {
    const gidx: usize = if (need_topk) 1 else 0;
    if (eng.ranks[0].slots[slot].mtp_draft_graphs[gidx] == null) {
        try syncAllRanks(eng);
        const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
        eng.shm_seq = 0; eng.p2p_ar_seq = 0;
        defer { eng.capturing_graph = false; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
        try beginCaptureAll(eng);
        errdefer abortCaptureAll(eng);
        try hip_mtp.runMtpDraftBody(eng, slot, 0, need_topk);
        try endCaptureAll(eng, slot, 0, gidx, .mtp_draft);
    }
    const ex1 = if (eng.ranks.len > 1) eng.ranks[1].slots[slot].mtp_draft_graphs[gidx] else null;
    try launchGraphPair(eng, .{ eng.ranks[0].slots[slot].mtp_draft_graphs[gidx], ex1 });
}

/// Capturable body of single-slot M=depth+1 MTP verification (shared by standalone verify & fused Draft+Verify).
pub fn runVerifyBody(eng: anytype, slot: usize, m: usize, stochastic: bool) !void {
    const rows: i32 = @intCast(m);
    const dim: i32 = @intCast(eng.cfg.dim);
    var dummy: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0);
    try hip_prefill.runChunkLayers(eng, slot, dummy[0..m], 0, null, null, true, true);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const qm = if (eng.policy.w15_i8) ops_w15.linearQuantMode(rk.lm_head, rows, dim) else 0;
        if (qm == 0 or !rk.hasDenseQuant(rk.mtp_norm_snaps, qm, rows, dim)) {
            try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, rk.readout_logit, rk.final_norm, rk.mtp_norm_snaps, rk.lm_head, true, rows);
        }
        const v_sh: i32 = @intCast(rk.dims.vocab_shard);
        try hip_ops.gemvLinearRows(eng, rk, rk.lm_head, rk.mtp_norm_snaps, rk.logits_f32_buf, rows, v_sh, dim, true);
        if (eng.capture_exact_rows) {
            if (stochastic) try ops_w16.launchTopkExactW16(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k)) else try ops_w16.launchArgmaxExactW16(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start));
        } else if (stochastic) {
            try hip_ops.launchTopkFast(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k));
        } else {
            try hip_ops.launchArgmaxFast(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start));
        }
    }
}

/// Captures (once per slot/depth/mode/short_seq) the TP2 M=depth+1 MTP verify graph without launching it.
pub fn captureVerifyGraph(eng: anytype, slot: usize, m: usize, stochastic: bool, short_seq: bool) !void {
    if (m < 2 or m > mtp_mod.max_mtp_depth + 1) return error.InvalidMtpDepth;
    const mi: usize = m - 2;
    const gidx: usize = graphModeIdx(stochastic, short_seq);
    if (eng.ranks[0].slots[slot].verify_graphs[mi][gidx] != null) return;
    try syncAllRanks(eng);
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    const prev_skip_dsa = eng.capture_skip_dsa_indexer; const prev_exact = eng.capture_exact_rows;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq; eng.capture_exact_rows = false;
    defer { eng.capturing_graph = false; eng.capture_exact_rows = prev_exact; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    try beginCaptureAll(eng);
    errdefer abortCaptureAll(eng);
    if (canEmbedVerifyMeta(eng)) {
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try launchCopySysToVram(eng, rk, rk.d_step_meta, rk.batch_meta_host.dev + off_single_fused_pre + 48, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        }
    }
    try runVerifyBody(eng, slot, m, stochastic);
    try endCaptureAll(eng, slot, mi, gidx, .verify);
}

/// Captures (once per slot/depth/mode/short_seq) and launches the TP2 M=depth+1 MTP verify graph.
pub fn runVerifyGraph(eng: anytype, slot: usize, m: usize, stochastic: bool, short_seq: bool) !void {
    try captureVerifyGraph(eng, slot, m, stochastic, short_seq);
    const mi: usize = m - 2;
    const gidx: usize = graphModeIdx(stochastic, short_seq);
    const ex1 = if (eng.ranks.len > 1) eng.ranks[1].slots[slot].verify_graphs[mi][gidx] else null;
    try launchGraphPair(eng, .{ eng.ranks[0].slots[slot].verify_graphs[mi][gidx], ex1 });
}

/// Captures (once per `(B, any_stoch, short_seq)`) and launches the TP2 B=2..16 batched decode graph.
pub fn runBatchDecodeGraph(eng: anytype, batch_size: usize, any_stoch: bool, short_seq: bool, comptime body_fn: anytype) !void {
    const bi: usize = batch_size - 2;
    const si: usize = graphModeIdx(any_stoch, short_seq);
    if (eng.batch_graphs.execs[0][bi][si] == null) {
        try syncAllRanks(eng);
        const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
        const prev_skip_dsa = eng.capture_skip_dsa_indexer;
        eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq;
        defer { eng.capturing_graph = false; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
        try beginCaptureAll(eng);
        errdefer abortCaptureAll(eng);
        try body_fn(eng, batch_size, any_stoch);
        for (eng.ranks, 0..) |*rk, ri| {
            try eng.hip.setDevice(rk.device_id);
            eng.batch_graphs.execs[ri][bi][si] = try endCaptureRank(eng, rk);
        }
    }
    try launchGraphPair(eng, .{ eng.batch_graphs.execs[0][bi][si], eng.batch_graphs.execs[1][bi][si] });
}

pub fn runBatchMtpDraftGraph(eng: anytype, batch_size: usize, any_stoch: bool, comptime body_fn: anytype) !void {
    const bi: usize = batch_size - 2;
    const si: usize = if (any_stoch) 1 else 0;
    const tbl = &eng.batch_graphs.mtp_draft_execs;
    if (tbl[0][bi][si] == null) {
        try syncAllRanks(eng);
        const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
        eng.shm_seq = 0; eng.p2p_ar_seq = 0;
        defer { eng.capturing_graph = false; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
        try beginCaptureAll(eng);
        errdefer abortCaptureAll(eng);
        try body_fn(eng, batch_size, any_stoch);
        for (eng.ranks, 0..) |*rk, ri| {
            try eng.hip.setDevice(rk.device_id);
            tbl[ri][bi][si] = try endCaptureRank(eng, rk);
        }
    }
    try launchGraphPair(eng, .{ tbl[0][bi][si], tbl[1][bi][si] });
}

/// Captures (once per `(B, depth, mode)`) a slot-independent batched MTP draft/verify graph without launching it.
pub fn captureBatchMtpDepthGraph(eng: anytype, batch_size: usize, depth: usize, any_stoch: bool, is_verify: bool, short_seq: bool, comptime body_fn: anytype) !void {
    if (depth < 1 or depth > mtp_mod.max_mtp_depth) return error.InvalidMtpDepth;
    const bi: usize = batch_size - 2; const di: usize = depth - 1;
    const si: usize = graphModeIdx(any_stoch, short_seq);
    const exec0 = if (is_verify) eng.batch_graphs.mtp_verify_execs[0][bi][di][si] else eng.batch_graphs.mtp_chain_execs[0][bi][di][si];
    if (exec0 != null) return;
    try syncAllRanks(eng);
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    const prev_skip_dsa = eng.capture_skip_dsa_indexer;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq;
    defer { eng.capturing_graph = false; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    try beginCaptureAll(eng);
    errdefer abortCaptureAll(eng);
    try body_fn(eng, batch_size, depth, any_stoch);
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        const exec = try endCaptureRank(eng, rk);
        if (is_verify) eng.batch_graphs.mtp_verify_execs[ri][bi][di][si] = exec else eng.batch_graphs.mtp_chain_execs[ri][bi][di][si] = exec;
    }
}

pub fn launchBatchMtpDepthGraphRank(eng: anytype, ri: usize, batch_size: usize, depth: usize, any_stoch: bool, is_verify: bool, short_seq: bool) !void {
    const bi: usize = batch_size - 2; const di: usize = depth - 1; const si: usize = graphModeIdx(any_stoch, short_seq);
    const ex = if (is_verify) eng.batch_graphs.mtp_verify_execs[ri][bi][di][si] else eng.batch_graphs.mtp_chain_execs[ri][bi][di][si];
    try hip_api.check(eng.hip.hipGraphLaunch(ex, eng.ranks[ri].stream));
}

pub fn flushShmSeqIfNeeded(eng: anytype) !void {
    if (eng.shm_seq != 0) { try syncAllRanks(eng); eng.shm_seq = 0; }
}

pub fn runBatchMtpDepthGraph(eng: anytype, batch_size: usize, depth: usize, any_stoch: bool, is_verify: bool, short_seq: bool, comptime body_fn: anytype) !void {
    if (depth < 1 or depth > mtp_mod.max_mtp_depth) return error.InvalidMtpDepth;
    try captureBatchMtpDepthGraph(eng, batch_size, depth, any_stoch, is_verify, short_seq, body_fn);
    const bi: usize = batch_size - 2; const di: usize = depth - 1; const si: usize = graphModeIdx(any_stoch, short_seq);
    const ex0 = if (is_verify) eng.batch_graphs.mtp_verify_execs[0][bi][di][si] else eng.batch_graphs.mtp_chain_execs[0][bi][di][si];
    const ex1 = if (is_verify) eng.batch_graphs.mtp_verify_execs[1][bi][di][si] else eng.batch_graphs.mtp_chain_execs[1][bi][di][si];
    try launchGraphPair(eng, .{ ex0, ex1 });
}

/// Captures (once) a single fused `stage_pre + draft + bridge + verify` graph for fixed-depth B=1 (`d=1..3`).
pub fn captureSingleFusedGraph(eng: anytype, slot: usize, depth: usize, stochastic: bool, short_seq: bool, comptime body_fn: anytype) !void {
    if (slot >= max_single_graph_slots or depth < 1 or depth > max_single_fused_depth) return error.InvalidMtpDepth;
    const di: usize = depth - 1; const si: usize = graphModeIdx(stochastic, short_seq);
    if (eng.batch_graphs.single_fused_execs[0][slot][di][si] != null) return;
    try syncAllRanks(eng);
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    const prev_skip_dsa = eng.capture_skip_dsa_indexer; const prev_exact = eng.capture_exact_rows; const prev_skip = eng.capture_skip_flag;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq; eng.capture_exact_rows = false; eng.capture_skip_flag = false;
    defer { eng.capturing_graph = false; eng.capture_skip_flag = prev_skip; eng.capture_exact_rows = prev_exact; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    try beginCaptureAll(eng);
    errdefer abortCaptureAll(eng);
    try body_fn(eng, slot, depth, stochastic);
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        eng.batch_graphs.single_fused_execs[ri][slot][di][si] = try endCaptureRank(eng, rk);
    }
}

pub fn runSingleFusedGraph(eng: anytype, slot: usize, depth: usize, stochastic: bool, short_seq: bool, comptime body_fn: anytype) !void {
    try captureSingleFusedGraph(eng, slot, depth, stochastic, short_seq, body_fn);
    const di: usize = depth - 1; const si: usize = graphModeIdx(stochastic, short_seq);
    try launchGraphPair(eng, .{ eng.batch_graphs.single_fused_execs[0][slot][di][si], eng.batch_graphs.single_fused_execs[1][slot][di][si] });
}

/// Captures (once) a single fused `Post(r-1) + Draft(r) + Verify(r)` graph for steady-state B=1 (`1 launch/rd`).
pub fn captureSinglePostFusedGraph(eng: anytype, slot: usize, depth: usize, prev_acc: usize, stochastic: bool, short_seq: bool, comptime body_fn: anytype) !void {
    if (slot >= max_single_graph_slots or depth < 1 or depth > max_single_fused_depth or prev_acc > depth) return error.InvalidMtpDepth;
    const di: usize = depth - 1; const si: usize = graphModeIdx(stochastic, short_seq);
    if (eng.batch_graphs.single_post_fused_execs[0][slot][di][prev_acc][si] != null) return;
    try syncAllRanks(eng);
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    const prev_skip_dsa = eng.capture_skip_dsa_indexer; const prev_exact = eng.capture_exact_rows; const prev_skip = eng.capture_skip_flag;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq; eng.capture_exact_rows = false; eng.capture_skip_flag = false;
    defer { eng.capturing_graph = false; eng.capture_skip_flag = prev_skip; eng.capture_exact_rows = prev_exact; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    try beginCaptureAll(eng);
    errdefer abortCaptureAll(eng);
    try body_fn(eng, slot, depth, prev_acc, stochastic);
    for (eng.ranks, 0..) |*rk, ri| { try eng.hip.setDevice(rk.device_id); eng.batch_graphs.single_post_fused_execs[ri][slot][di][prev_acc][si] = try endCaptureRank(eng, rk); }
}

pub fn runSinglePostFusedGraph(eng: anytype, slot: usize, depth: usize, prev_acc: usize, stochastic: bool, short_seq: bool, comptime body_fn: anytype) !void {
    try captureSinglePostFusedGraph(eng, slot, depth, prev_acc, stochastic, short_seq, body_fn);
    const di: usize = depth - 1; const si: usize = graphModeIdx(stochastic, short_seq);
    try launchGraphPair(eng, .{ eng.batch_graphs.single_post_fused_execs[0][slot][di][prev_acc][si], eng.batch_graphs.single_post_fused_execs[1][slot][di][prev_acc][si] });
}

/// Captures (once per `(slot, accepted, do_gdp_rb)`) B=1 Step-3 post-verify graph (MTP refresh + GDP rollback).
pub fn captureSinglePostGraph(eng: anytype, slot: usize, accepted: usize, do_gdp_rb: bool, comptime body_fn: anytype) !void {
    if (slot >= max_single_graph_slots or accepted > mtp_mod.max_mtp_depth) return error.InvalidMtpDepth;
    const rbi: usize = if (do_gdp_rb) 1 else 0;
    if (eng.batch_graphs.single_post_execs[0][slot][accepted][rbi] != null) return;
    try syncAllRanks(eng);
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    const prev_exact = eng.capture_exact_rows; const prev_skip = eng.capture_skip_flag;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_exact_rows = false; eng.capture_skip_flag = false;
    defer { eng.capturing_graph = false; eng.capture_skip_flag = prev_skip; eng.capture_exact_rows = prev_exact; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    try beginCaptureAll(eng);
    errdefer abortCaptureAll(eng);
    try body_fn(eng, slot, accepted, do_gdp_rb);
    for (eng.ranks, 0..) |*rk, ri| { try eng.hip.setDevice(rk.device_id); eng.batch_graphs.single_post_execs[ri][slot][accepted][rbi] = try endCaptureRank(eng, rk); }
}

pub fn runSinglePostGraph(eng: anytype, slot: usize, accepted: usize, do_gdp_rb: bool, comptime body_fn: anytype) !void {
    try captureSinglePostGraph(eng, slot, accepted, do_gdp_rb, body_fn);
    const rbi: usize = if (do_gdp_rb) 1 else 0;
    try launchGraphPair(eng, .{ eng.batch_graphs.single_post_execs[0][slot][accepted][rbi], eng.batch_graphs.single_post_execs[1][slot][accepted][rbi] });
}

/// Captures (once) a single fused `stage_pre + draft_chain + bridge + verify` graph for batched B=2..16 MTP.
pub fn captureBatchFusedGraph(eng: anytype, batch_size: usize, depth: usize, any_stoch: bool, short_seq: bool, comptime body_fn: anytype) !void {
    if (batch_size < 2 or batch_size > 16 or depth < 1 or depth > mtp_mod.max_mtp_depth) return error.InvalidMtpDepth;
    const bi: usize = batch_size - 2; const di: usize = depth - 1;
    const si: usize = graphModeIdx(any_stoch, short_seq);
    if (eng.batch_graphs.mtp_fused_execs[0][bi][di][si] != null) return;
    try syncAllRanks(eng);
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    const prev_skip_dsa = eng.capture_skip_dsa_indexer;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0; eng.capture_skip_dsa_indexer = short_seq;
    defer { eng.capturing_graph = false; eng.capture_skip_dsa_indexer = prev_skip_dsa; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    try beginCaptureAll(eng);
    errdefer abortCaptureAll(eng);
    try body_fn(eng, batch_size, depth, any_stoch);
    for (eng.ranks, 0..) |*rk, ri| { try eng.hip.setDevice(rk.device_id); eng.batch_graphs.mtp_fused_execs[ri][bi][di][si] = try endCaptureRank(eng, rk); }
}

pub fn runBatchFusedGraph(eng: anytype, batch_size: usize, depth: usize, any_stoch: bool, short_seq: bool, comptime body_fn: anytype) !void {
    try captureBatchFusedGraph(eng, batch_size, depth, any_stoch, short_seq, body_fn);
    const bi: usize = batch_size - 2; const di: usize = depth - 1; const si: usize = graphModeIdx(any_stoch, short_seq);
    try launchGraphPair(eng, .{ eng.batch_graphs.mtp_fused_execs[0][bi][di][si], eng.batch_graphs.mtp_fused_execs[1][bi][di][si] });
}

/// Captures (once per `(B, tot)`) batched B=2..16 Step-3 post-verify graph (rollback + scatter + MTP KV refresh).
pub fn captureBatchPostGraph(eng: anytype, batch_size: usize, tot: usize, comptime body_fn: anytype) !void {
    if (batch_size < 2 or batch_size > 16 or tot > max_post_batch_rows) return error.InvalidMtpDepth;
    const bi: usize = batch_size - 2;
    if (eng.batch_graphs.mtp_post_execs[0][bi][tot] != null) return;
    try syncAllRanks(eng);
    const saved_seq = eng.shm_seq; const saved_p2p = eng.p2p_ar_seq;
    eng.shm_seq = 0; eng.p2p_ar_seq = 0;
    defer { eng.capturing_graph = false; eng.shm_seq = saved_seq; eng.p2p_ar_seq = saved_p2p; }
    try beginCaptureAll(eng);
    errdefer abortCaptureAll(eng);
    try body_fn(eng, batch_size, tot);
    for (eng.ranks, 0..) |*rk, ri| { try eng.hip.setDevice(rk.device_id); eng.batch_graphs.mtp_post_execs[ri][bi][tot] = try endCaptureRank(eng, rk); }
}

pub fn runBatchPostGraph(eng: anytype, batch_size: usize, tot: usize, comptime body_fn: anytype) !void {
    try captureBatchPostGraph(eng, batch_size, tot, body_fn);
    const bi: usize = batch_size - 2;
    try launchGraphPair(eng, .{ eng.batch_graphs.mtp_post_execs[0][bi][tot], eng.batch_graphs.mtp_post_execs[1][bi][tot] });
}

fn endCaptureRank(eng: anytype, rk: anytype) !hip_api.HipGraphExec {
    var g: hip_api.HipGraph = null;
    try hip_api.check(eng.hip.hipStreamEndCapture(rk.stream, &g));
    defer if (g != null) { _ = eng.hip.hipGraphDestroy(g); };
    var exec: hip_api.HipGraphExec = null;
    try hip_api.check(eng.hip.hipGraphInstantiate(&exec, g, null, null, 0));
    return exec;
}

fn syncAllRanks(eng: anytype) !void {
    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try eng.hip.syncStream(rk.stream); }
}

fn beginCaptureAll(eng: anytype) !void {
    eng.capturing_graph = true;
    errdefer eng.capturing_graph = false;
    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        try hip_api.check(eng.hip.hipStreamBeginCapture(rk.stream, hip_api.capture_mode_relaxed));
    }
}

fn abortCaptureAll(eng: anytype) void {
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

const GraphKind = enum { decode, verify, mtp_draft };

fn endCaptureAll(eng: anytype, slot: usize, mi: usize, gidx: usize, kind: GraphKind) !void {
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const exec = try endCaptureRank(eng, rk);
        switch (kind) {
            .decode => rk.slots[slot].decode_graphs[gidx] = exec,
            .verify => rk.slots[slot].verify_graphs[mi][gidx] = exec,
            .mtp_draft => rk.slots[slot].mtp_draft_graphs[gidx] = exec,
        }
    }
}

test "hip_graph: exact-row small-N prefill buckets cover all M=2..256 cleanly" {
    try std.testing.expectEqual(@as(?usize, null), prefillGraphBucket(0));
    try std.testing.expectEqual(@as(?usize, null), prefillGraphBucket(1));
    try std.testing.expectEqual(@as(?usize, 16), prefillGraphBucket(2));
    try std.testing.expectEqual(@as(?usize, 16), prefillGraphBucket(16));
    try std.testing.expectEqual(@as(?usize, 32), prefillGraphBucket(17));
    try std.testing.expectEqual(@as(?usize, 48), prefillGraphBucket(47));
    try std.testing.expectEqual(@as(?usize, 64), prefillGraphBucket(64));
    try std.testing.expectEqual(@as(?usize, 96), prefillGraphBucket(93));
    try std.testing.expectEqual(@as(?usize, 128), prefillGraphBucket(128));
    try std.testing.expectEqual(@as(?usize, 192), prefillGraphBucket(185));
    try std.testing.expectEqual(@as(?usize, 256), prefillGraphBucket(256));
    try std.testing.expectEqual(@as(?usize, null), prefillGraphBucket(257));
    for (2..257) |m| { const b = prefillGraphBucket(m).?; try std.testing.expect(b >= m and b <= 256 and (b & 15) == 0 and b - m < 64); }
}

test "hip_graph: Wave 26B short-seq DSA indexer bypass mode indexing (seq_len <= top_k)" {
    try std.testing.expectEqual(@as(usize, 0), graphModeIdx(false, false));
    try std.testing.expectEqual(@as(usize, 1), graphModeIdx(true, false));
    try std.testing.expectEqual(@as(usize, 2), graphModeIdx(false, true));
    try std.testing.expectEqual(@as(usize, 3), graphModeIdx(true, true));
    const topk: usize = 2048;
    try std.testing.expect(2044 + 4 <= topk and !(2045 + 4 <= topk) and 2047 + 1 <= topk and !(2048 + 1 <= topk));
}

test "hip_graph: Wave 36A multi-slot warmup bounds & mode-agnostic small-N prefill graph table" {
    const types = @import("hip_types.zig");
    try std.testing.expectEqual(@as(usize, 0), warmupSlotCount(0));
    try std.testing.expectEqual(@as(usize, 1), warmupSlotCount(1));
    try std.testing.expectEqual(@as(usize, 4), warmupSlotCount(4));
    try std.testing.expectEqual(@as(usize, 8), warmupSlotCount(8));
    try std.testing.expectEqual(@as(usize, 8), warmupSlotCount(16));
    // Unified prefill_graphs has 8 buckets (1 per bucket, shared by greedy T=0 & stochastic T>0).
    try std.testing.expectEqual(prefill_graph_buckets.len, @typeInfo(@FieldType(types.RankSlot, "prefill_graphs")).array.len);
    // Verify pinned prefill token staging holds full 256-token bucket without overlapping topk buffers.
    try std.testing.expect(pinned.off_prefill_ids_256 + 256 * @sizeOf(i32) <= pinned.off_topk_vals);
    // Wave 39C: verify zero-SDMA staging tail offsets are 64B-aligned, disjoint, and fit in 640 KiB batch_meta_host.
    try std.testing.expect(pinned.off_draft_mids + 32768 <= off_single_fused_pre);
    try std.testing.expect((off_single_fused_pre & 63) == 0 and off_single_fused_pre + 128 <= off_batch_fused_pre);
    try std.testing.expect((off_batch_fused_pre & 63) == 0 and off_batch_fused_pre + 1152 <= off_batch_s3_pack);
    try std.testing.expect((off_batch_s3_pack & 63) == 0 and off_batch_s3_pack + 4224 <= 640 * 1024);
}
