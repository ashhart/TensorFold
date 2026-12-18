//! Block proposal encoding, coupled sampling, round dispatch, and warmup for Ling DFlash2.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("native_dflash2_config.zig");
const round = @import("native_round.zig");
const dtypes = @import("native_dflash2_types.zig");
const df = @import("native_dflash2.zig");
const absorb = @import("native_dflash2_absorb.zig");

const dr = lanes.drafter;
const Drafter = df.Drafter;
const cast = df.cast;
const dispatch = absorb.dispatch;
const dispatchOff = absorb.dispatchOff;
const absorb_rows = dtypes.absorb_rows;
const max_batch = dtypes.max_batch;
const default_snap_rows = dtypes.default_snap_rows;
const coupled_top_p_slack = dtypes.coupled_top_p_slack;
const default_gumbel_alpha = dtypes.default_gumbel_alpha;
const q8_head_chunks = dtypes.q8_head_chunks;
const nax_head_chunks = dtypes.nax_head_chunks;
const max_head_chunks = dtypes.max_head_chunks;
const df_names = dtypes.df_names;
const DfKernel = dtypes.DfKernel;
const q_names = dtypes.q_names;
const QKernel = dtypes.QKernel;
const scratch_fields = dtypes.scratch_fields;
const QuantArgs = dtypes.QuantArgs;
const QArgs = dtypes.QArgs;
const HeadTopkArgs = dtypes.HeadTopkArgs;
const NormArgs = dtypes.NormArgs;
const ConvNormArgs = dtypes.ConvNormArgs;
const PrepArgs = dtypes.PrepArgs;
const ConvArgs = dtypes.ConvArgs;
const AttnArgs = dtypes.AttnArgs;
const TopkP2Args = dtypes.TopkP2Args;
const WalkArgs = dtypes.WalkArgs;
const default_prior = dtypes.default_prior;
const QMat = dtypes.QMat;
const Conv = dtypes.Conv;
const LayerW = dtypes.LayerW;
const NaxPipes = dtypes.NaxPipes;
const ShardReader = dtypes.ShardReader;
const Lane = dtypes.Lane;
const BufRef = dtypes.BufRef;
const configuredSnapRows = dtypes.configuredSnapRows;
const configuredGumbelAlpha = dtypes.configuredGumbelAlpha;
const bf16ToF32 = dtypes.bf16ToF32;
const BatchJob = dtypes.BatchJob;

pub fn isSampled(d: *const Drafter, sampling: ?lanes.Sampling) bool {
    if (!(d.gumbel_alpha > 0.0)) return false;
    return if (sampling) |sm| (std.math.isFinite(sm.temperature) and sm.temperature > 0.0) else false;
}

pub fn prepareBlockInputs(d: *Drafter, bi: usize, pending: u32) !void {
    const c = &d.c;
    if (pending >= c.vocab) return error.LingTokenOutOfRange;
    const h: usize = c.hidden;
    const n: usize = c.block;
    const emb = d.m.graph.embed.slice(u16, @as(usize, c.vocab) * h);
    const row0 = emb[@as(usize, pending) * h ..][0..h];
    const resid_all = d.buf("resid").slice(f32, (bi + 1) * n * h);
    const resid = resid_all[bi * n * h ..];
    for (row0, resid[0..h]) |bf, *dst| dst.* = bf16ToF32(bf);
    for (1..n) |r| @memcpy(resid[r * h ..][0..h], d.mask_embed_f32);
    const seq = d.buf("seq").slice(u32, (bi + 1) * dc.max_block * 2);
    seq[bi * dc.max_block * 2] = pending;
}

pub fn encodeConvNorm(d: *const Drafter, enc: mtl.ComputeEncoder, cv: Conv, norm_w: mtl.Buffer, total_rows: u32) void {
    const c = &d.c;
    const a: ConvNormArgs = .{ .rows = total_rows, .width = c.hidden, .block = c.block, .groups = c.hidden / c.group, .taps = c.conv, .eps = c.eps };
    dispatch(enc, d.dfPipe(.conv_norm), &.{ d.buf("y"), d.buf("dyn"), cv.base, d.buf("resid"), norm_w, null, d.buf("x") }, 5, a, .{ total_rows, 1, 1 }, .{ 256, 1, 1 }, true);
}

pub fn encodeBlockBatch(d: *Drafter, enc: mtl.ComputeEncoder, jobs: []const BatchJob) void {
    const c = &d.c;
    const mb: usize = jobs.len;
    const n: usize = c.block;
    const tot_rows: usize = mb * n;
    const tot_rows_u32: u32 = @intCast(tot_rows);
    const h: u32 = c.hidden;
    const qw: u32 = c.qWidth();
    const kvw: u32 = c.kvWidth();
    const stride: u32 = qw + 2 * kvw;
    const use_2h2r = (c.block & 1) == 0 and (c.heads & 1) == 0 and c.heads >= 2 * c.kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dc.head_dim)));

    // Layer 0 input norm (add=0); subsequent sublayers fuse post-conv + residual add + norm.
    dispatch(enc, d.dfPipe(.norm), &.{ d.buf("resid"), d.buf("y"), d.layers[0].in_norm, null, d.buf("x") }, 3, NormArgs{ .rows = tot_rows_u32, .width = h, .eps = c.eps, .add = 0 }, .{ tot_rows, 1, 1 }, .{ 256, 1, 1 }, true);
    const ca: ConvArgs = .{ .rows = tot_rows_u32, .width = h, .block = c.block, .groups = h / c.group, .side = 0, .taps = c.conv };
    for (0..c.layers) |i| {
        const Lyr = &d.layers[i];
        d.projectQ8(enc, Lyr.attn_conv.proj, c.dynWidth(), h, d.buf("x"), 0, d.buf("dyn"), 0, tot_rows, c.dynWidth(), 0, true);
        dispatch(enc, d.dfPipe(.conv), &.{ d.buf("x"), d.buf("dyn"), Lyr.attn_conv.base, null, d.buf("xc") }, 3, ca, .{ (h + 255) / 256, tot_rows, 1 }, .{ 256, 1, 1 }, true);
        d.projectQ8(enc, Lyr.q, qw, h, d.buf("xc"), 0, d.buf("qkv"), 0, tot_rows, stride, 0, false);
        d.projectQ8(enc, Lyr.k, kvw, h, d.buf("xc"), 0, d.buf("qkv"), 0, tot_rows, stride, qw, false);
        d.projectQ8(enc, Lyr.v, kvw, h, d.buf("xc"), 0, d.buf("qkv"), 0, tot_rows, stride, qw + kvw, true);

        for (jobs, 0..) |job, bi| {
            const pa: PrepArgs = .{ .rows = c.block, .heads = c.heads, .kv_heads = c.kv_heads, .pos0 = @intCast(job.anchor), .stride = stride, .q_off = 0, .k_off = qw, .v_off = qw + kvw, .ring = c.ring(), .eps = c.eps };
            dispatchOff(enc, d.dfPipe(.prep), &.{
                .{ .buf = d.buf("qkv"), .off = bi * n * stride * 2 },
                .{ .buf = Lyr.q_norm },
                .{ .buf = Lyr.k_norm },
                .{ .buf = d.inv_freq },
                null,
                .{ .buf = d.buf("q"), .off = bi * n * qw * 2 },
                .{ .buf = job.lane.k[i] },
                .{ .buf = job.lane.v[i] },
            }, 4, pa, .{ c.heads + c.kv_heads, n, 1 }, .{ 32, 1, 1 }, false);
        }
        enc.barrier();

        for (jobs, 0..) |job, bi| {
            const aa: AttnArgs = .{
                .rows = c.block,
                .pos0 = @intCast(job.anchor),
                .heads = c.heads,
                .kv_heads = c.kv_heads,
                .hi = @intCast(job.anchor + n),
                .window = c.window,
                .ring = c.ring(),
                .floor = @intCast(job.lane.from),
                .causal = 0,
                .scale = scale,
            };
            if (use_2h2r) {
                dispatchOff(enc, d.dfPipe(.attn_2h2r), &.{
                    .{ .buf = d.buf("q"), .off = bi * n * qw * 2 },
                    .{ .buf = job.lane.k[i] },
                    .{ .buf = job.lane.v[i] },
                    null,
                    .{ .buf = d.buf("attn"), .off = bi * n * qw * 2 },
                }, 3, aa, .{ c.heads / 2, n / 2, 1 }, .{ 32, 8, 1 }, false);
            } else {
                dispatchOff(enc, d.dfPipe(.attn), &.{
                    .{ .buf = d.buf("q"), .off = bi * n * qw * 2 },
                    .{ .buf = job.lane.k[i] },
                    .{ .buf = job.lane.v[i] },
                    null,
                    .{ .buf = d.buf("attn"), .off = bi * n * qw * 2 },
                }, 3, aa, .{ c.heads, n, 1 }, .{ 32, 4, 1 }, false);
            }
        }
        enc.barrier();

        d.projectQ8(enc, Lyr.o, h, qw, d.buf("attn"), 0, d.buf("y"), 0, tot_rows, h, 0, true);
        d.encodeConvNorm(enc, Lyr.attn_conv, Lyr.post_norm, tot_rows_u32);
        d.projectQ8(enc, Lyr.mlp_conv.proj, c.dynWidth(), h, d.buf("x"), 0, d.buf("dyn"), 0, tot_rows, c.dynWidth(), 0, true);
        dispatch(enc, d.dfPipe(.conv), &.{ d.buf("x"), d.buf("dyn"), Lyr.mlp_conv.base, null, d.buf("xc") }, 3, ca, .{ (h + 255) / 256, tot_rows, 1 }, .{ 256, 1, 1 }, true);
        d.guSiluQ8(enc, Lyr.gate, Lyr.up, c.intermediate, h, d.buf("xc"), d.buf("act"), tot_rows, true);
        d.projectQ8(enc, Lyr.down, h, c.intermediate, d.buf("act"), 0, d.buf("y"), 0, tot_rows, h, 0, true);
        const next_norm = if (i + 1 < c.layers) d.layers[i + 1].in_norm else d.norm;
        d.encodeConvNorm(enc, Lyr.mlp_conv, next_norm, tot_rows_u32);
    }

    // Rows 1..block-1 per stream: fused Q6 NAX (or Q8) draft lm_head + per-TG top-k || selector hidden_projection.
    const slots: u32 = c.depth();
    const slots_u: usize = slots;
    const chunks: u32 = if (d.usesNax()) nax_head_chunks else q8_head_chunks;
    const tv_stride: usize = slots_u * max_head_chunks * c.topk * 4;
    const uv_stride: usize = slots_u * c.topk * 4;
    const hid_stride: usize = slots_u * c.rank * 2;
    if (d.usesNax()) {
        for (0..mb) |bi| {
            d.bf16ToF16(enc, d.buf("x"), (bi * n + 1) * h * 2, d.buf("xh"), bi * slots_u * h * 2, slots_u * h, false);
        }
        enc.barrier();
    }
    for (0..mb) |bi| {
        const x_off: usize = (bi * n + 1) * h * 2;
        d.headTopkQ(enc, c.vocab, h, d.buf("x"), x_off, d.buf("xh"), bi * slots_u * h * 2, d.buf("tv"), bi * tv_stride, d.buf("ti"), bi * tv_stride, slots, chunks, c.topk, false);
        d.m.k.bf16RowProj(
            enc,
            .{ .buf = d.buf("x"), .off = x_off },
            .{ .buf = d.hproj },
            .{ .buf = d.buf("hid"), .off = bi * hid_stride },
            false,
            .{ .rows = slots, .n = c.rank, .k = h, .ldx = h, .ldy = c.rank, .col_off = 0 },
        );
    }
    enc.barrier();

    const p2: TopkP2Args = .{ .rows = slots, .n = chunks * c.topk, .k = c.topk };
    for (0..mb) |bi| {
        dispatchOff(enc, d.dfPipe(.topk_p2), &.{
            .{ .buf = d.buf("tv"), .off = bi * tv_stride },
            .{ .buf = d.buf("ti"), .off = bi * tv_stride },
            null,
            .{ .buf = d.buf("uv"), .off = bi * uv_stride },
            .{ .buf = d.buf("ui"), .off = bi * uv_stride },
        }, 2, p2, .{ slots, 1, 1 }, .{ 256, 1, 1 }, false);
    }
    enc.barrier();

    var any_greedy = false;
    const wa: WalkArgs = .{ .slots = slots, .rank = c.rank, .top = c.topk, .stride = c.topk, .vocab = c.vocab };
    for (jobs, 0..) |job, bi| {
        if (job.sampled) continue;
        any_greedy = true;
        dispatchOff(enc, d.dfPipe(.walk), &.{
            .{ .buf = d.buf("uv"), .off = bi * uv_stride },
            .{ .buf = d.buf("ui"), .off = bi * uv_stride },
            .{ .buf = d.buf("hid"), .off = bi * hid_stride },
            .{ .buf = d.pred },
            .{ .buf = d.succ },
            null,
            .{ .buf = d.buf("seq"), .off = bi * dc.max_block * 8 },
        }, 5, wa, .{ 1, 1, 1 }, .{ c.rank, 1, 1 }, false);
    }
    if (any_greedy) enc.barrier();
}

pub fn readHeldGreedy(d: *const Drafter, bi: usize, lane: *Lane, depth: u32) !void {
    const seq = d.buf("seq").slice(u32, (bi + 1) * dc.max_block * 2)[bi * dc.max_block * 2 ..];
    for (seq[1..][0..depth], seq[dc.max_block..][0..depth], lane.held[0..depth], lane.probs[0..depth]) |tok, pb, *dst, *pdst| {
        if (tok >= d.c.vocab) return error.LingDraftNonfinite;
        dst.* = tok;
        pdst.* = @bitCast(pb);
    }
    lane.sampled = false;
    lane.held_len = depth;
}

/// Zero-allocation keyed-Gumbel coupled selector walk matching lanes.gpu_full, damped by gumbel_alpha.
pub fn readHeldSampled(d: *const Drafter, bi: usize, job: BatchJob) !void {
    const c = &d.c;
    const slots_u: usize = c.depth();
    const topk: usize = c.topk;
    const rank: usize = c.rank;
    const uv = d.buf("uv").slice(f32, (bi + 1) * slots_u * topk)[bi * slots_u * topk ..];
    const ui = d.buf("ui").slice(u32, (bi + 1) * slots_u * topk)[bi * slots_u * topk ..];
    const hid = d.buf("hid").slice(u16, (bi + 1) * slots_u * rank)[bi * slots_u * rank ..];
    const pred = d.pred.slice(u16, @as(usize, c.vocab) * rank);
    const succ = d.succ.slice(u16, @as(usize, c.vocab) * rank);

    const rule = lanes.gpu_rule.rule(job.sampling.?);
    const inv_t: f64 = @as(f64, rule.inv_t);
    const t_scale: f64 = 1.0 / @max(inv_t, 1e-6);
    const eff_top_p: f64 = if (rule.top_p > 0.0 and rule.top_p < 1.0)
        @min(1.0, @as(f64, rule.top_p) + coupled_top_p_slack)
    else
        @as(f64, rule.top_p);
    const min_log: f64 = @as(f64, rule.min_log);
    const alpha: f64 = d.gumbel_alpha;

    const Entry = struct { sc: f64, z: f64, tok: u32 };
    var ah: [256]f32 = undefined;
    var entries: [16]Entry = undefined;
    var prev: u32 = job.pending;
    for (0..job.depth) |e| {
        const prow = pred[@as(usize, prev) * rank ..][0..rank];
        const hrow = hid[e * rank ..][0..rank];
        for (0..rank) |r| ah[r] = bf16ToF32(prow[r]) * bf16ToF32(hrow[r]);
        var n: usize = 0;
        for (0..topk) |ci| {
            const cand = ui[e * topk + ci];
            if (cand >= c.vocab) continue;
            var dup = false;
            for (entries[0..n]) |ex| {
                if (ex.tok == cand) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const srow = succ[@as(usize, cand) * rank ..][0..rank];
            var dot: f32 = 0.0;
            for (0..rank) |r| dot = @mulAdd(f32, ah[r], bf16ToF32(srow[r]), dot);
            const sc: f64 = @as(f64, uv[e * topk + ci] + dot);
            const z: f64 = sc * inv_t;
            if (!std.math.isFinite(z)) continue;
            var ins: usize = n;
            while (ins > 0 and (z > entries[ins - 1].z or (z == entries[ins - 1].z and cand < entries[ins - 1].tok))) : (ins -= 1) {
                entries[ins] = entries[ins - 1];
            }
            entries[ins] = .{ .sc = sc, .z = z, .tok = cand };
            n += 1;
        }
        if (n == 0) return error.LingDraftNonfinite;

        // Raw top-1 probability over the full top-K set (used as floor/cap when keep == 1).
        var raw_sum: f64 = 0.0;
        for (entries[0..n]) |en| raw_sum += @exp(en.sc - entries[0].sc);
        const raw_q0: f64 = if (raw_sum > 0.0 and std.math.isFinite(raw_sum)) 1.0 / raw_sum else 0.0;

        var keep: usize = n;
        if (rule.top_k > 0 and rule.top_k < keep) keep = rule.top_k;
        if (eff_top_p > 0.0 and eff_top_p < 1.0) {
            var w: [16]f64 = undefined;
            var total: f64 = 0.0;
            for (entries[0..keep], 0..) |en, j| {
                w[j] = @exp(en.z - entries[0].z);
                total += w[j];
            }
            if (total > 0.0 and std.math.isFinite(total)) {
                var cum: f64 = 0.0;
                var below: usize = 0;
                for (0..keep) |j| {
                    cum += w[j] / total;
                    if (cum < eff_top_p) below += 1;
                }
                keep = @min(keep, below + 1);
            }
        }
        if (std.math.isFinite(min_log)) {
            const fl = entries[0].z + min_log;
            var m: usize = 0;
            for (entries[0..keep]) |en| {
                if (en.z >= fl) m += 1 else break;
            }
            keep = @max(@as(usize, 1), m);
        }

        if (keep == 1) {
            const pick = entries[0].tok;
            job.lane.held[e] = pick;
            job.lane.probs[e] = @floatCast(@min(raw_q0, 0.995));
            prev = pick;
            continue;
        }

        const pos_u32: u32 = @intCast(job.position + e);
        var gscores: [16]f64 = undefined;
        var best_s: f64 = -std.math.inf(f64);
        var best_j: usize = 0;
        for (entries[0..keep], 0..) |en, j| {
            const u: f64 = @as(f64, lanes.gpu_full.raceUniform(rule.seed, pos_u32, en.tok));
            const g: f64 = -@log(-@log(u));
            const gs: f64 = en.sc + alpha * t_scale * g;
            gscores[j] = gs;
            if (j == 0 or gs > best_s) {
                best_s = gs;
                best_j = j;
            }
        }
        var mass: f64 = 0.0;
        for (gscores[0..keep]) |gs| {
            if (std.math.isFinite(gs) and std.math.isFinite(best_s)) mass += @exp(gs - best_s);
        }
        const conf: f64 = if (mass > 0.0 and std.math.isFinite(mass)) @min(1.0 / mass, 0.995) else 0.0;
        const pick = entries[best_j].tok;
        job.lane.held[e] = pick;
        job.lane.probs[e] = @floatCast(conf);
        prev = pick;
    }
    job.lane.sampled = true;
    job.lane.held_len = job.depth;
}

pub fn commitAndWait(d: *Drafter, cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        d.m.healthy.store(false, .release);
        return error.LingGpuFailed;
    }
}

pub fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) !void {
    const d = cast(ptr);
    if (items.len == 0) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = d.m.queue.commandBuffer();
    var enc: ?mtl.ComputeEncoder = null;
    for (items) |it| try d.encodeAbsorbItem(cb, &enc, it);
    if (enc) |e| e.end();
    try d.commitAndWait(cb);
}

pub fn buildJobs(d: *Drafter, items: []const dr.Hold, out: *[max_batch]BatchJob, check_end: bool) ![]BatchJob {
    if (items.len > d.batch_cap) return error.LingDraftDepth;
    for (items, 0..) |it, bi| {
        const x = try d.laneOf(it.stream);
        if (it.depth == 0 or it.depth > d.c.depth() or it.position == 0) return error.LingDraftDepth;
        const anchor = it.position - 1;
        if (check_end and x.lane.end != anchor) return error.LingDraftRowGap;
        try d.prepareBlockInputs(bi, it.pending);
        out[bi] = .{
            .lane = x.lane,
            .pending = it.pending,
            .position = it.position,
            .anchor = anchor,
            .depth = it.depth,
            .sampling = it.sampling,
            .sampled = d.isSampled(it.sampling),
        };
    }
    return out[0..items.len];
}

pub fn finishJobs(d: *const Drafter, jobs: []const BatchJob) !void {
    for (jobs, 0..) |job, bi| {
        if (job.sampled) {
            try d.readHeldSampled(bi, job);
        } else {
            try d.readHeldGreedy(bi, job.lane, job.depth);
        }
    }
}

pub fn holdFn(ptr: *anyopaque, items: []const dr.Hold) !void {
    const d = cast(ptr);
    if (items.len == 0) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var off: usize = 0;
    while (off < items.len) {
        const take = @min(d.batch_cap, items.len - off);
        var job_buf: [max_batch]BatchJob = undefined;
        const jobs = try d.buildJobs(items[off..][0..take], &job_buf, true);
        const cb = d.m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        d.encodeBlockBatch(enc, jobs);
        enc.end();
        try d.commitAndWait(cb);
        try d.finishJobs(jobs);
        off += take;
    }
}

/// Fuses all absorbs and batched holds (up to batch_cap) into one Metal command buffer to save GPU syncs.
pub fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) !void {
    const d = cast(ptr);
    if (holds.len == 0) {
        if (absorbs.len > 0) try absorbFn(ptr, absorbs);
        return;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const first_take = @min(d.batch_cap, holds.len);
    var job_buf: [max_batch]BatchJob = undefined;
    const jobs = try d.buildJobs(holds[0..first_take], &job_buf, false);
    const cb = d.m.queue.commandBuffer();
    var enc: ?mtl.ComputeEncoder = null;
    errdefer if (enc) |e| e.end();
    for (absorbs) |ab| try d.encodeAbsorbItem(cb, &enc, ab);
    for (jobs) |job| {
        if (job.lane.end != job.anchor) return error.LingDraftRowGap;
    }
    if (enc == null) enc = cb.compute(.concurrent);
    d.encodeBlockBatch(enc.?, jobs);
    enc.?.end();
    enc = null;
    try d.commitAndWait(cb);
    try d.finishJobs(jobs);
    if (first_take < holds.len) try holdFn(ptr, holds[first_take..]);
}

pub fn warm(d: *Drafter) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var lane = &d.lanes[0];
    lane.from = 0;
    lane.end = 0;
    var ms: f64 = std.math.inf(f64);
    for (0..12) |run| {
        const t0 = msNow();
        try d.prepareBlockInputs(0, 0);
        const warm_job: [1]BatchJob = .{.{ .lane = lane, .pending = 0, .position = 1, .anchor = 0, .depth = d.c.depth(), .sampling = null, .sampled = false }};
        const cb = d.m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        d.encodeBlockBatch(enc, &warm_job);
        enc.end();
        try d.commitAndWait(cb);
        const dt = msNow() - t0;
        if (run >= 6 and dt < ms) ms = dt;
    }
    lane.from = 0;
    lane.end = 0;
    lane.held_len = 0;
    lane.sampled = false;
    lane.owner = null;
    lane.restored_for = null;
    d.step_ms = ms / @as(f64, @floatFromInt(d.c.depth()));

    // Generate a short on-policy sequence so target(1..block) reflects realistic MoE expert sharing.
    var toks: [dc.max_block]u32 = undefined;
    const limit: usize = d.c.block;
    defer {
        d.m.state.reset(0);
        d.m.slots[0].taps_start = 0;
        d.m.slots[0].taps_end = 0;
    }
    d.m.state.reset(0);
    var cur_tok: u32 = @min(@as(u32, 785), d.c.vocab - 1);
    for (0..8 + limit) |step_i| {
        try d.m.runMode(&.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{cur_tok}, .all);
        d.m.state.advance(0, 1, true, 1);
        cur_tok = d.m.scratch.tokens.slice(u32, 1)[0];
        if (step_i >= 8) toks[step_i - 8] = cur_tok;
    }
    for ([_]usize{ limit, 1, 4, limit }) |wrows| {
        d.m.state.reset(0);
        try d.m.runMode(&.{.{ .slot = 0, .rows = @intCast(wrows), .commit = false }}, toks[0..wrows], .all);
    }
    for (1..limit + 1) |rows| {
        var best: f64 = std.math.inf(f64);
        for (0..5) |_| {
            d.m.state.reset(0);
            const t0 = msNow();
            try d.m.runMode(&.{.{ .slot = 0, .rows = @intCast(rows), .commit = false }}, toks[0..rows], .all);
            const dt = msNow() - t0;
            if (dt < best) best = dt;
        }
        d.window_costs[rows - 1] = .{ .width = @intCast(rows), .ms = best };
    }
    d.window_costs_len = limit;
    std.log.info("ling-dflash2: calibrated block={d:.2}ms target(1={d:.2}ms, 4={d:.2}ms, {d}={d:.2}ms)", .{
        ms, d.window_costs[0].ms, d.window_costs[@min(3, limit - 1)].ms, limit, d.window_costs[limit - 1].ms,
    });
    if ((@import("sys").environment.read(bool, "TF_LING_PROFILE", false) catch false)) {
        try round.profileBreakdown(d.m.queue, d.m.k, d.m.graph, &d.m.scratch, &d.m.state, toks[0..limit]);
    }
}

fn msNow() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) / 1e6;
}
