//! GPU absorb, block forward pass, Markov decode, confidence scoring, and calibration for Ling DSpark.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("native_dspark_config.zig");
const io_mod = @import("native_dspark_io.zig");
const kernels = @import("native_kernels.zig");
const round = @import("native_round.zig");
const dspark = @import("native_dspark.zig");
const draw = @import("native_dspark_draw.zig");

const Drafter = dspark.Drafter;
const Ref = kernels.Ref;
const dr = lanes.drafter;

pub fn projBf16(d: *const Drafter, enc: mtl.ComputeEncoder, in: Ref, w: mtl.Buffer, out: Ref, rows: u32, K: u32, N: u32, f32_out: bool) void {
    if (d.m.k.bf16_nax != null) {
        d.m.k.bf16NaxGemm(enc, in, .{ .buf = w }, out, f32_out, .{
            .rows = rows,
            .n = N,
            .k = K,
            .ldy = N,
        });
    } else {
        d.m.k.bf16RowProj(enc, in, .{ .buf = w }, out, f32_out, .{
            .rows = rows,
            .n = N,
            .k = K,
            .ldx = K,
            .ldy = N,
            .col_off = 0,
        });
    }
}

pub fn commitAndWait(d: *Drafter, cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        d.m.healthy.store(false, .release);
        return error.LingGpuFailed;
    }
}

pub fn validateTapRange(tap_count: usize, want_taps: usize, tap_ring: usize, taps_start: u64, taps_end: u64, keep_from: u64, end_pos: u64) !void {
    if (tap_count == 0 or tap_count != want_taps or tap_ring == 0) return error.LingFeatureRows;
    if (keep_from >= end_pos or keep_from < taps_start or end_pos > taps_end) return error.LingFeatureRows;
    if (taps_end - keep_from > tap_ring) return error.LingFeatureRows;
}

/// Absorb target hidden taps [from_pos, end_pos) into the 3-layer MLA KV ring.
pub fn runAbsorbRange(d: *Drafter, slot: u32, lane: *io_mod.Lane, from_pos: u64, end_pos: u64) !void {
    if (from_pos >= end_pos) return;
    const c = &d.c;
    if (slot >= d.m.slots.len) return error.LingFeatureRows;
    const sl = &d.m.slots[slot];
    const taps_buf = sl.taps orelse return error.LingFeatureRows;
    const row_bytes: usize = c.tapWidth() * 2;
    const tap_ring: usize = d.m.tap_ring_rows;

    // Keep at most c.ring() newest rows (older rows are outside the SWA window).
    const keep_from = @max(from_pos, end_pos -| c.ring());
    try validateTapRange(d.m.tap_count, c.tap_count, tap_ring, sl.taps_start, sl.taps_end, keep_from, end_pos);
    _ = try d.m.tapRow(slot, keep_from);
    _ = try d.m.tapRow(slot, end_pos - 1);
    const taps_src = taps_buf.slice(u8, tap_ring * row_bytes);
    const total_n: usize = @intCast(end_pos - keep_from);
    const ang_all = d.buf("angles_abs").slice(f32, @as(usize, c.ring()) * c.qk_rope);
    for (0..total_n) |i| {
        const p: u32 = @intCast(keep_from + i);
        const p3 = round.slotPos3(sl.vision, 0, p);
        round.writeRowAngles(ang_all, @intCast(i), c.qk_rope, c.mrope_section, &d.inv_freqs, p3);
    }

    // Absorb chunks sequentially: copy taps, run target_proj -> target_norm -> kv_a -> kv_write, wait.
    var off: usize = 0;
    while (off < total_n) {
        const n: usize = @min(@as(usize, d.absorb_chunk), total_n - off);
        const n_u32: u32 = @intCast(n);
        const at_pos: u64 = keep_from + off;
        const tap_dst = d.buf("tap_in").slice(u8, n * row_bytes);
        const r0 = try d.m.tapRow(slot, at_pos);
        const first: usize = @min(n, tap_ring - r0);
        @memcpy(tap_dst[0 .. first * row_bytes], taps_src[r0 * row_bytes ..][0 .. first * row_bytes]);
        if (n > first) {
            @memcpy(tap_dst[first * row_bytes ..][0 .. (n - first) * row_bytes], taps_src[0 .. (n - first) * row_bytes]);
        }

        const cb = d.m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        projBf16(d, enc, d.ref("tap_in"), d.target_proj, d.ref("fcx"), n_u32, c.tapWidth(), c.hidden, false);
        enc.barrier();
        d.m.k.rmsNorm(enc, d.ref("fcx"), .{ .buf = d.target_norm }, d.ref("hctx"), n_u32, .{
            .D = c.hidden,
            .x_stride = c.hidden,
            .y_stride = c.hidden,
            .eps = c.eps,
        });
        enc.barrier();

        const ang_ref = d.ref("angles_abs").at(off * c.qk_rope * 4);
        const kv_args: io_mod.KvArgs = .{
            .rows = n_u32,
            .pos0 = @intCast(at_pos),
            .ring_cap = c.ring(),
            .eps = c.eps,
        };
        for (0..c.layers) |li| {
            const lw = &d.layers[li];
            projBf16(d, enc, d.ref("hctx"), lw.kv_a, d.ref("kv_abs"), n_u32, c.hidden, c.kvWidth(), false);
            enc.barrier();
            enc.setPipeline(d.pipe(.kv_write));
            enc.setBuffer(d.buf("kv_abs"), 0, 0);
            enc.setBuffer(lw.kva_norm, 0, 1);
            enc.setBuffer(ang_ref.buf, ang_ref.off, 2);
            enc.setBuffer(lane.ring[li], 0, 3);
            enc.setBytes(std.mem.asBytes(&kv_args), 4);
            enc.dispatchGroups(mtl.Size.of(n_u32, 1, 1), mtl.Size.of(256, 1, 1));
            enc.barrier();
        }
        enc.end();
        try commitAndWait(d, cb);
        off += n;
    }
}

pub fn prepareJob(d: *Drafter, bi: usize, job: io_mod.Job) !void {
    const c = &d.c;
    if (job.pending >= c.vocab) return error.LingTokenOutOfRange;
    const b: usize = c.block;
    const ids_all = d.buf("ids").slice(u32, (bi + 1) * b);
    const ids = ids_all[bi * b ..][0..b];
    ids[0] = job.pending;
    for (1..b) |r| ids[r] = c.mask;

    const ang_all = d.buf("angles").slice(f32, (bi + 1) * b * c.qk_rope);
    const ang = ang_all[bi * b * c.qk_rope ..][0 .. b * c.qk_rope];
    const vis = d.m.slots[job.slot].vision;
    for (0..b) |r| {
        const p: u32 = @intCast(job.anchor + r);
        const p3 = round.slotPos3(vis, 0, p);
        round.writeRowAngles(ang, @intCast(r), c.qk_rope, c.mrope_section, &d.inv_freqs, p3);
    }

    const seq_stride: usize = dc.max_block + 1;
    const seq_all = d.buf("seq").slice(u32, (bi + 1) * seq_stride);
    seq_all[bi * seq_stride] = job.pending;
}

pub fn encodeBlock(d: *const Drafter, enc: mtl.ComputeEncoder, bi: usize, job: io_mod.Job) void {
    const c = &d.c;
    const k = d.m.k;
    const g = d.m.graph;
    const H = c.hidden;
    const rows_n = c.block;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const ow = c.outWidth();
    const ids_ref = d.ref("ids").at(bi * @as(usize, rows_n) * 4);
    const ang_ref = d.ref("angles").at(bi * @as(usize, rows_n) * c.qk_rope * 4);
    const xin_final_ref = d.ref("xin_final").at(bi * @as(usize, rows_n) * H * 2);
    const seq_ref = d.ref("seq").at(bi * (dc.max_block + 1) * 4);

    const ma = kernels.MlaArgs{
        .cache = 0,
        .slot_keys = c.ring(),
        .heads = c.heads,
        .head0 = 0,
        .rows = rows_n,
        .q_stride = qw,
        .kv_stride = kvw,
        .gate_stride = ow,
        .out_stride = ow,
        .eps = c.eps,
        .scale = c.smScale(),
    };
    const kv_args: io_mod.KvArgs = .{
        .rows = rows_n,
        .pos0 = @intCast(job.anchor),
        .ring_cap = c.ring(),
        .eps = c.eps,
    };
    const attn_args: io_mod.AttnArgs = .{
        .rows = rows_n,
        .pos0 = @intCast(job.anchor),
        .heads = c.heads,
        .hi = @intCast(job.anchor + rows_n),
        .window = c.window,
        .ring_cap = c.ring(),
        .floor = @intCast(job.lane.from),
        .q_stride = qw,
        .scale = c.smScale(),
    };

    // Embed [pending, mask, ..., mask] through target's shared embedding table.
    k.embedRows(enc, ids_ref, .{ .buf = g.embed }, d.ref("x"), rows_n, H);
    enc.barrier();
    k.rmsNorm(enc, d.ref("x"), .{ .buf = d.layers[0].in_norm }, d.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    enc.barrier();

    for (0..c.layers) |li| {
        const lw = &d.layers[li];

        // 1. MLA Q/KV/Gate projections.
        projBf16(d, enc, d.ref("xin"), lw.q_a, d.ref("qa"), rows_n, H, c.q_lora, false);
        projBf16(d, enc, d.ref("xin"), lw.kv_a, d.ref("kv"), rows_n, H, kvw, false);
        projBf16(d, enc, d.ref("xin"), lw.g, d.ref("mgate"), rows_n, H, c.heads, false);
        enc.barrier();

        k.rmsNorm(enc, d.ref("qa"), .{ .buf = lw.qa_norm }, d.ref("qan"), rows_n, .{ .D = c.q_lora, .x_stride = c.q_lora, .y_stride = c.q_lora, .eps = c.eps });
        enc.setPipeline(d.pipe(.kv_write));
        enc.setBuffer(d.buf("kv"), 0, 0);
        enc.setBuffer(lw.kva_norm, 0, 1);
        enc.setBuffer(ang_ref.buf, ang_ref.off, 2);
        enc.setBuffer(job.lane.ring[li], 0, 3);
        enc.setBytes(std.mem.asBytes(&kv_args), 4);
        enc.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(256, 1, 1));
        k.mlaGateExpand(enc, d.ref("mgate"), d.ref("g2"), ma);
        enc.barrier();

        projBf16(d, enc, d.ref("qan"), lw.q_b, d.ref("q"), rows_n, c.q_lora, qw, false);
        enc.barrier();

        if (k.mla_qlat_nax != null) {
            k.mlaQlatNax(enc, d.ref("q"), .{ .buf = lw.kv_b }, d.ref("qlat"), ma);
        } else {
            k.mlaQlat(enc, d.ref("q"), .{ .buf = lw.kv_b }, d.ref("qlat"), ma);
        }
        k.mlaRopeQ(enc, d.ref("q"), ang_ref, ma);
        enc.barrier();

        // 2. Bidirectional SWA-2048 absorbed MLA attention + split-K merge.
        enc.setPipeline(d.pipe(.mla_attend));
        enc.setBuffer(d.buf("q"), 0, 0);
        enc.setBuffer(d.buf("qlat"), 0, 1);
        enc.setBuffer(job.lane.ring[li], 0, 2);
        enc.setBuffer(d.buf("pm"), 0, 3);
        enc.setBuffer(d.buf("pl"), 0, 4);
        enc.setBuffer(d.buf("po"), 0, 5);
        enc.setBytes(std.mem.asBytes(&attn_args), 6);
        enc.dispatchGroups(mtl.Size.of((c.heads + 7) / 8, io_mod.ds_splits, rows_n), mtl.Size.of(256, 1, 1));
        enc.barrier();

        enc.setPipeline(d.pipe(.mla_merge));
        enc.setBuffer(d.buf("pm"), 0, 0);
        enc.setBuffer(d.buf("pl"), 0, 1);
        enc.setBuffer(d.buf("po"), 0, 2);
        enc.setBuffer(d.buf("olat"), 0, 3);
        enc.setBytes(std.mem.asBytes(&attn_args), 4);
        enc.dispatchGroups(mtl.Size.of(c.heads, rows_n, 1), mtl.Size.of(256, 1, 1));
        enc.barrier();

        k.mlaUv(enc, d.ref("olat"), .{ .buf = lw.kv_b }, d.ref("g2"), d.ref("y"), ma);
        enc.barrier();

        projBf16(d, enc, d.ref("y"), lw.o, d.ref("delta"), rows_n, ow, H, false);
        enc.barrier();

        // 3. Residual add + post-attention RMSNorm.
        k.addRmsNorm(enc, d.ref("x"), d.ref("delta"), .{ .buf = lw.post_norm }, d.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
        enc.barrier();

        // 4. 128E top-4 BF16 MoE + shared expert.
        projBf16(d, enc, d.ref("xin"), lw.router, d.ref("rlog"), rows_n, H, c.experts, true);
        projBf16(d, enc, d.ref("xin"), lw.sh_gate, d.ref("sg"), rows_n, H, c.shared_inter, false);
        projBf16(d, enc, d.ref("xin"), lw.sh_up, d.ref("su"), rows_n, H, c.shared_inter, false);
        enc.barrier();

        k.routeLing(enc, d.ref("rlog"), .{ .buf = lw.expert_bias }, d.ref("tids"), d.ref("tw"), .{
            .rows = @intCast(rows_n),
            .ne = @intCast(c.experts),
            .topk = @intCast(c.topk),
            .ng = @intCast(c.n_group),
            .keep = @intCast(c.topk_group),
            .scale = c.routed_scale,
        });
        k.swigluOp(enc, d.ref("sg"), d.ref("su"), d.ref("sact"), rows_n * c.shared_inter, 0.0);
        enc.barrier();

        projBf16(d, enc, d.ref("sact"), lw.sh_down, d.ref("sh"), rows_n, c.shared_inter, H, false);
        enc.barrier();

        enc.useResource(lw.experts_slab, mtl.ResourceUsage.read);
        k.bf16Moe(enc, d.ref("xin"), .{ .buf = lw.experts_desc }, d.ref("tids"), d.ref("tw"), d.ref("mact"), d.ref("sh"), d.ref("delta"), null, .{
            .rows = rows_n,
            .hidden = H,
            .inter = c.moe_inter,
            .num_experts = c.experts,
            .top_k = c.topk,
            .has_shared = 1,
            .limit = 0.0,
        });
        enc.barrier();

        // 5. Residual add + next layer input_layernorm (or final_layernorm into xin_final[bi]).
        const next_w = if (li + 1 < c.layers) d.layers[li + 1].in_norm else d.final_norm;
        const norm_dst = if (li + 1 < c.layers) d.ref("xin") else xin_final_ref;
        k.addRmsNorm(enc, d.ref("x"), d.ref("delta"), .{ .buf = next_w }, norm_dst, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
        enc.barrier();
    }

    // 6. Base logits through target's shared lossless lm_head.
    round.linearProjRows(k, g, &d.m.scratch, enc, xin_final_ref, g.lm_head, d.ref("logits"), rows_n, H, c.vocab, H, c.vocab, false);
    enc.barrier();

    // 7. A sampled stream's chain takes the target's keyed draw at each position; a greedy one the largest logit.
    if (draw.sampled(job.sampling)) |s| {
        const chain: draw.Chain = .{
            .row_pipe = d.pipe(.markov_row),
            .sampler = d.sampler.?,
            .logits = d.ref("logits"),
            .w1 = .{ .buf = d.markov_w1 },
            .w2 = .{ .buf = d.markov_w2 },
            .seq = seq_ref,
            .row = d.ref("row"),
            .top_keys = d.ref("top_keys"),
            .top_ids = d.ref("top_ids"),
            .vocab = c.vocab,
            .rank = c.markov_rank,
        };
        return chain.encode(enc, s, job.anchor + 1, job.depth);
    }

    // Sequential vanilla Markov chain: seq[s+1] = argmax_v(logits[s, v] + W2[v] . W1[seq[s]]).
    const n_groups: u32 = (c.vocab + 7) / 8;
    for (0..job.depth) |step_i| {
        const ma_args: io_mod.MarkovArgs = .{ .vocab = c.vocab, .rank = c.markov_rank, .step = @intCast(step_i) };
        enc.setPipeline(d.pipe(.markov_step));
        enc.setBuffer(d.buf("logits"), 0, 0);
        enc.setBuffer(d.markov_w1, 0, 1);
        enc.setBuffer(d.markov_w2, 0, 2);
        enc.setBuffer(seq_ref.buf, seq_ref.off, 3);
        enc.setBuffer(d.buf("best"), 0, 4);
        enc.setBuffer(d.buf("best_id"), 0, 5);
        enc.setBytes(std.mem.asBytes(&ma_args), 6);
        enc.dispatchGroups(mtl.Size.of(n_groups, 1, 1), mtl.Size.of(256, 1, 1));
        enc.barrier();

        const pick_args = [2]u32{ n_groups, @intCast(step_i) };
        enc.setPipeline(d.pipe(.markov_pick));
        enc.setBuffer(d.buf("best"), 0, 0);
        enc.setBuffer(d.buf("best_id"), 0, 1);
        enc.setBuffer(seq_ref.buf, seq_ref.off, 2);
        enc.setBytes(std.mem.asBytes(&pick_args), 3);
        enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
        enc.barrier();
    }
}

pub fn finishJob(d: *const Drafter, bi: usize, job: io_mod.Job) !void {
    const c = &d.c;
    const seq_stride: usize = dc.max_block + 1;
    const seq = d.buf("seq").slice(u32, (bi + 1) * seq_stride)[bi * seq_stride ..];
    for (0..job.depth) |s| {
        const tok = seq[s + 1];
        if (tok >= c.vocab) return error.LingDraftNonfinite;
        job.lane.held[s] = tok;
    }
    if (d.has_conf) {
        const H: usize = c.hidden;
        const R: usize = c.markov_rank;
        const b: usize = c.block;
        const xin_all = d.buf("xin_final").slice(u16, (bi + 1) * b * H)[bi * b * H ..];
        const w1_all = d.markov_w1.slice(u16, @as(usize, c.vocab) * R);
        for (0..job.depth) |s| {
            var acc: f32 = d.conf_b;
            const hrow = xin_all[s * H ..][0..H];
            for (0..H) |j| acc = @mulAdd(f32, io_mod.bf16ToF32(hrow[j]), d.conf_w[j], acc);
            if (c.conf_with_markov) {
                const prev = seq[s];
                const erow = w1_all[@as(usize, prev) * R ..][0..R];
                for (0..R) |j| acc = @mulAdd(f32, io_mod.bf16ToF32(erow[j]), d.conf_w[H + j], acc);
            }
            const prob: f32 = if (std.math.isFinite(acc))
                std.math.clamp(1.0 / (1.0 + @exp(-acc)), 0.001, 0.999)
            else
                0.5;
            job.lane.probs[s] = prob;
        }
    }
    job.lane.held_len = job.depth;
}

pub fn runHoldBatch(d: *Drafter, items: []const dr.Hold) !void {
    var off: usize = 0;
    while (off < items.len) {
        const take = @min(io_mod.max_batch, items.len - off);
        var jobs: [io_mod.max_batch]io_mod.Job = undefined;
        for (items[off..][0..take], 0..) |it, bi| {
            const x = try d.laneOf(it.stream);
            if (it.depth == 0 or it.depth > d.c.depth() or it.position == 0) return error.LingDraftDepth;
            const anchor = it.position - 1;
            if (x.lane.end != anchor) return error.LingDraftRowGap;
            jobs[bi] = .{
                .lane = x.lane,
                .slot = x.slot,
                .pending = it.pending,
                .anchor = anchor,
                .depth = it.depth,
                .sampling = it.sampling,
            };
            try prepareJob(d, bi, jobs[bi]);
        }
        const cb = d.m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        for (jobs[0..take], 0..) |job, bi| encodeBlock(d, enc, bi, job);
        enc.end();
        try commitAndWait(d, cb);
        for (jobs[0..take], 0..) |job, bi| try finishJob(d, bi, job);
        off += take;
    }
}

pub fn warm(d: *Drafter) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var lane = &d.lanes[0];
    lane.from = 0;
    lane.end = 0;
    var ms: f64 = std.math.inf(f64);
    for (0..10) |run_i| {
        const t0 = io_mod.msNow();
        const wjob: io_mod.Job = .{ .lane = lane, .slot = 0, .pending = 0, .anchor = 0, .depth = d.c.depth() };
        try prepareJob(d, 0, wjob);
        const cb = d.m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        encodeBlock(d, enc, 0, wjob);
        enc.end();
        try commitAndWait(d, cb);
        const dt = io_mod.msNow() - t0;
        if (run_i >= 4 and dt < ms) ms = dt;
    }
    lane.from = 0;
    lane.end = 0;
    lane.held_len = 0;
    lane.owner = null;
    lane.restored_for = null;
    d.step_ms = ms / @as(f64, @floatFromInt(d.c.depth()));

    // Calibrate target verify-window costs for 1..(block + 1) rows on coherent tokens.
    var toks: [dc.max_block + 1]u32 = undefined;
    const limit: usize = @as(usize, d.c.block) + 1;
    defer {
        d.m.state.reset(0);
        d.m.slots[0].taps_start = 0;
        d.m.slots[0].taps_end = 0;
    }
    d.m.state.reset(0);
    var cur_tok: u32 = @min(@as(u32, 785), d.c.vocab - 1);
    for (0..4 + limit) |step_i| {
        try d.m.runMode(&.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{cur_tok}, .all);
        d.m.state.advance(0, 1, true, 1);
        cur_tok = d.m.scratch.tokens.slice(u32, 1)[0];
        if (step_i >= 4) toks[step_i - 4] = cur_tok;
    }
    for ([_]usize{ limit, 1 }) |wrows| {
        d.m.state.reset(0);
        try d.m.runMode(&.{.{ .slot = 0, .rows = @intCast(wrows), .commit = false }}, toks[0..wrows], .all);
    }
    for (1..limit + 1) |rows| {
        var best: f64 = std.math.inf(f64);
        for (0..3) |_| {
            d.m.state.reset(0);
            const t0 = io_mod.msNow();
            try d.m.runMode(&.{.{ .slot = 0, .rows = @intCast(rows), .commit = false }}, toks[0..rows], .all);
            const dt = io_mod.msNow() - t0;
            if (dt < best) best = dt;
        }
        d.window_costs[rows - 1] = .{ .width = @intCast(rows), .ms = best };
    }
    d.window_costs_len = limit;
    std.log.info("ling-dspark: calibrated block={d:.2}ms target(1={d:.2}ms, {d}={d:.2}ms)", .{
        ms, d.window_costs[0].ms, limit, d.window_costs[limit - 1].ms,
    });
}

test "DSpark validateTapRange enforces [taps_start, taps_end) and ring retention bounds" {
    const t = std.testing;
    try validateTapRange(3, 3, 2048, 100, 200, 100, 200);
    try validateTapRange(3, 3, 2048, 0, 3000, 952, 3000);
    try t.expectError(error.LingFeatureRows, validateTapRange(0, 3, 2048, 100, 200, 100, 200));
    try t.expectError(error.LingFeatureRows, validateTapRange(2, 3, 2048, 100, 200, 100, 200));
    try t.expectError(error.LingFeatureRows, validateTapRange(3, 3, 0, 100, 200, 100, 200));
    try t.expectError(error.LingFeatureRows, validateTapRange(3, 3, 2048, 100, 200, 99, 200));
    try t.expectError(error.LingFeatureRows, validateTapRange(3, 3, 2048, 100, 200, 100, 201));
    try t.expectError(error.LingFeatureRows, validateTapRange(3, 3, 2048, 0, 3000, 951, 3000));
}
