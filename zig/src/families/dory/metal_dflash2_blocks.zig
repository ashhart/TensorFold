//! Batched draft block forward encoder, round dispatch, and warmup for Dory 2DSD-DFlash.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("metal_dflash2_config.zig");
const st = @import("metal_state.zig");
const fwd = @import("metal_run.zig");
const dp = @import("metal_dflash2_pipes.zig");
const ds = @import("metal_dflash2_state.zig");
const ops = @import("metal_dflash2_ops.zig");
const abs = @import("metal_dflash2_absorb.zig");
const inter = @import("metal_dflash2_interleave.zig");
const cas = @import("metal_dflash2_cascade.zig");
const parent = @import("metal_dflash2.zig");

const dr = lanes.drafter;
const Drafter = parent.Drafter;
const Config = dp.Config;
const Lane = ds.Lane;
const HoldBlock = ds.HoldBlock;
const blockWidth = ds.blockWidth;
const B = fwd.B;
const b = fwd.b;
const bo = fwd.bo;
const NormArgs = dp.NormArgs;
const QkArgs = dp.QkArgs;
const VecArgs = dp.VecArgs;
const MergeArgs = dp.MergeArgs;
const BlkDesc = dp.BlkDesc;
const QkBatchArgs = dp.QkBatchArgs;
const VecBatchArgs = dp.VecBatchArgs;
const key_block = dp.key_block;
const canBatchedFp8Head = dp.canBatchedFp8Head;
const canBatchedK5Head = dp.canBatchedK5Head;
const msNow = dp.msNow;
const sync = dp.sync;
const failed = dp.failed;

pub fn encodeBlocks(d: *const Drafter, e: mtl.ComputeEncoder, conc: bool, blocks: []const HoldBlock) !void {
    const c = &d.config;
    const nb = blocks.len;
    if (nb == 0 or nb > d.hold_batch) return error.DraftDepth;
    const blk: usize = blockWidth(c, blocks);
    const rows: usize = nb * blk;
    const h: usize = c.hidden;
    const qd = c.qDim();
    const kvd = c.kvDim();
    const ring = d.ring;

    const id_slice = d.s.ids.slice(u32, nb);
    for (blocks, 0..) |hb, bi| id_slice[bi] = hb.pending;
    fwd.encodeEmbed(e, d.target, b(d.s.ids), b(d.s.y), nb);
    sync(e, conc);

    e.setPipeline(d.pipe(.init_blocks));
    e.setBuffer(d.s.y, 0, 0);
    e.setBuffer(d.w.mask_embedding.buffer, d.w.mask_embedding.offset, 1);
    e.setValue(NormArgs{ .rows = @intCast(rows), .width = c.hidden, .add = @intCast(blk), .eps = c.eps }, 2);
    e.setBuffer(d.s.resid, 0, 3);
    e.dispatchThreads(mtl.Size.of(h / 4, rows, 1), mtl.Size.of(@min(h / 4, 256), 1, 1));
    sync(e, conc);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    var descs: [dc.max_streams]BlkDesc = undefined;
    var kv_ids: [dc.max_streams * 2]mtl.objc.Id = undefined;
    var max_blocks: u32 = 1;
    for (blocks, 0..) |hb, bi| {
        const hi = hb.anchor + blk;
        const lo = @max((hb.anchor + 1) -| dc.global_window, hb.lane.from);
        const first: u32 = @intCast(lo / key_block);
        const n_blks: u32 = @intCast((hi - 1) / key_block - first + 1);
        if (n_blks > max_blocks) max_blocks = n_blks;
        descs[bi] = .{
            .k_ptr = 0,
            .v_ptr = 0,
            .anchor = @intCast(hb.anchor),
            .hi = @intCast(hi),
            .floor_k = @intCast(lo),
            .first = first,
            .blocks = n_blks,
            .row_base = @intCast(bi * blk),
        };
    }

    const PendingSk = struct { global: f32, sk: u32 };
    var pending_sk: ?PendingSk = null;
    for (0..c.layers) |i| {
        const L = &d.w.layers[i];
        if (pending_sk) |p| {
            ops.rmsnormSk(d, e, b(d.s.resid), L.in_norm, b(d.s.x), rows, p.global, p.sk, 2);
            pending_sk = null;
        } else {
            ops.rmsnorm(d, e, b(d.s.resid), b(d.s.y), L.in_norm, b(d.s.x), rows, i > 0);
        }
        sync(e, conc);
        ops.fp4Qkv(d, e, L.q, L.k, L.v, b(d.s.x), b(d.s.q), b(d.s.k), b(d.s.v), rows, qd, kvd, kvd);
        sync(e, conc);

        for (blocks, 0..) |hb, bi| {
            descs[bi].k_ptr = hb.lane.k[i].gpuAddress();
            descs[bi].v_ptr = hb.lane.v[i].gpuAddress();
            kv_ids[bi * 2] = hb.lane.k[i].id;
            kv_ids[bi * 2 + 1] = hb.lane.v[i].id;
        }
        const desc_bytes = std.mem.sliceAsBytes(descs[0..nb]);
        e.useResources(kv_ids[0 .. nb * 2], mtl.ResourceUsage.read | mtl.ResourceUsage.write);

        e.setPipeline(d.pipe(.qk_norm_rope_batch));
        e.setBuffer(d.s.q, 0, 0);
        e.setBuffer(d.s.k, 0, 1);
        e.setBuffer(d.s.v, 0, 2);
        e.setBuffer(L.q_norm.buffer, L.q_norm.offset, 3);
        e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 4);
        e.setBuffer(d.s.inv, 0, 5);
        e.setValue(QkBatchArgs{
            .rows = @intCast(blk),
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .ring = ring,
            .q_stride = @intCast(qd),
            .kv_stride = @intCast(kvd),
            .n_blocks = @intCast(nb),
            .eps = c.eps,
        }, 6);
        e.setBytes(desc_bytes, 7);
        e.setBuffer(d.s.qn, 0, 8);
        e.dispatchGroups(mtl.Size.of(c.heads + 2 * c.kv_heads, blk, nb), mtl.Size.of(32, 1, 1));
        sync(e, conc);

        const g_ratio: usize = c.heads / c.kv_heads;
        const use_nax_attn = d.nvfp4_nax != null and c.head_dim == 256 and c.heads == 16 and c.kv_heads == 4 and max_blocks > 1;
        const use_gqa_r2 = !use_nax_attn and c.head_dim == 256 and c.heads % c.kv_heads == 0 and g_ratio >= 1 and g_ratio <= 8 and blk >= 2;
        const min_r4_tgs: usize = if (d.high_core) 128 else 32;
        const part_blocks_cap: usize = if (d.nvfp4_nax != null) d.hold_batch * d.key_blocks else d.po_blocks;
        const sub_cap: usize = if (max_blocks <= 1) nb else @max(@as(usize, 1), @min(nb, part_blocks_cap / @as(usize, max_blocks)));
        var s_base: usize = 0;
        while (s_base < nb) {
            if (s_base > 0) sync(e, conc);
            const sub_n = @min(sub_cap, nb - s_base);
            var sub_descs: [dc.max_streams]BlkDesc = undefined;
            var sub_max_blks: u32 = 1;
            for (0..sub_n) |k| {
                sub_descs[k] = descs[s_base + k];
                sub_descs[k].row_base = @intCast(k * blk);
                if (sub_descs[k].blocks > sub_max_blks) sub_max_blks = sub_descs[k].blocks;
            }
            const q_off = s_base * blk * qd * 2;
            const sub_rows = sub_n * blk;
            const sub_desc_bytes = std.mem.sliceAsBytes(sub_descs[0..sub_n]);
            const vba: VecBatchArgs = .{
                .rows = @intCast(blk),
                .heads = c.heads,
                .groups = c.kv_heads,
                .ring = ring,
                .chunk = key_block,
                .max_blocks = sub_max_blks,
                .n_blocks = @intCast(sub_n),
                .row_stride = @intCast(sub_rows),
                .scale = scale,
            };
            if (use_nax_attn) {
                e.setPipeline(d.nvfp4_nax.?.attn_nax_split);
                e.setBuffer(d.s.qn, q_off, 0);
                e.setValue(vba, 1);
                e.setBytes(sub_desc_bytes, 2);
                e.setBuffer(d.s.pm, 0, 3);
                e.setBuffer(d.s.pl, 0, 4);
                e.setBuffer(d.s.po, 0, 5);
                e.setBuffer(d.s.attn, q_off, 6);
                e.dispatchGroups(mtl.Size.of((blk + 7) / 8, c.kv_heads, sub_n * sub_max_blks), mtl.Size.of(128, 1, 1));
            } else if (use_gqa_r2) {
                const use_gqa_r4 = blk >= 4 and sub_max_blks >= 4 and
                    @as(usize, c.kv_heads) * sub_n * ((blk + 3) / 4) * @as(usize, sub_max_blks) >= min_r4_tgs;
                e.setPipeline(d.pipe(if (use_gqa_r4) .attn_vec_batch_gqa_r4 else .attn_vec_batch_gqa_r2));
                e.setBuffer(d.s.qn, q_off, 0);
                e.setValue(vba, 1);
                e.setBytes(sub_desc_bytes, 2);
                e.setBuffer(d.s.pm, 0, 3);
                e.setBuffer(d.s.pl, 0, 4);
                e.setBuffer(d.s.po, 0, 5);
                e.setBuffer(d.s.attn, q_off, 6);
                const gy = if (use_gqa_r4) (blk + 3) / 4 else (blk + 1) / 2;
                e.dispatchGroups(mtl.Size.of(c.kv_heads, gy, sub_n * sub_max_blks), mtl.Size.of(32 * g_ratio, 1, 1));
            } else {
                e.setPipeline(d.pipe(.attn_vec_batch));
                e.setBuffer(d.s.qn, q_off, 0);
                e.setValue(vba, 1);
                e.setBytes(sub_desc_bytes, 2);
                e.setBuffer(d.s.pm, 0, 3);
                e.setBuffer(d.s.pl, 0, 4);
                e.setBuffer(d.s.po, 0, 5);
                e.setBuffer(d.s.attn, q_off, 6);
                e.dispatchGroups(mtl.Size.of(c.kv_heads, blk, sub_n * sub_max_blks), mtl.Size.of(32, g_ratio, 1));
            }
            sync(e, conc);

            if (sub_max_blks > 1) {
                e.setPipeline(d.pipe(.merge_vec_batch));
                e.setBuffer(d.s.pm, 0, 0);
                e.setBuffer(d.s.pl, 0, 1);
                e.setBuffer(d.s.po, 0, 2);
                e.setValue(vba, 3);
                e.setBytes(sub_desc_bytes, 4);
                e.setBuffer(d.s.attn, q_off, 5);
                e.dispatchGroups(mtl.Size.of(c.heads, blk, sub_n), mtl.Size.of(32, 1, 1));
                sync(e, conc);
            }
            s_base += sub_n;
        }

        if (ops.canSk4Fp4(d, L.o, rows)) {
            const sk_o = ops.fp4Sk4(d, e, L.o, b(d.s.attn), rows, h);
            sync(e, conc);
            ops.rmsnormSk(d, e, b(d.s.resid), L.post_norm, b(d.s.x), rows, L.o.global, sk_o, 2);
        } else if (ops.canSkPf32(d, L.o, rows)) {
            const sk_o = ops.fp4SkPf32(d, e, L.o, b(d.s.attn), rows, h);
            sync(e, conc);
            ops.rmsnormSk(d, e, b(d.s.resid), L.post_norm, b(d.s.x), rows, L.o.global, sk_o, 2);
        } else {
            ops.fp4Project(d, e, L.o, b(d.s.attn), b(d.s.y), rows, h);
            sync(e, conc);
            ops.rmsnorm(d, e, b(d.s.resid), b(d.s.y), L.post_norm, b(d.s.x), rows, true);
        }
        sync(e, conc);
        ops.fp4Pair(d, e, L.gate, L.up, b(d.s.x), b(d.s.mg), b(d.s.mu), rows, c.ffn, c.ffn);
        sync(e, conc);

        e.setPipeline(d.pipe(.swiglu));
        e.setBuffer(d.s.mg, 0, 0);
        e.setBuffer(d.s.mu, 0, 1);
        e.setValue(NormArgs{ .rows = @intCast(rows), .width = c.ffn, .add = 0, .eps = c.eps }, 2);
        e.setBuffer(d.s.act, 0, 3);
        const ffn_thr: usize = if (c.ffn % 4 == 0) c.ffn / 4 else c.ffn;
        e.dispatchThreads(mtl.Size.of(ffn_thr, rows, 1), mtl.Size.of(@min(ffn_thr, 256), 1, 1));
        sync(e, conc);

        if (ops.canSk4Fp4(d, L.down, rows)) {
            const sk_d = ops.fp4Sk4(d, e, L.down, b(d.s.act), rows, h);
            pending_sk = .{ .global = L.down.global, .sk = sk_d };
        } else if (ops.canSkPf32(d, L.down, rows)) {
            const sk_d = ops.fp4SkPf32(d, e, L.down, b(d.s.act), rows, h);
            pending_sk = .{ .global = L.down.global, .sk = sk_d };
        } else {
            ops.fp4Project(d, e, L.down, b(d.s.act), b(d.s.y), rows, h);
        }
        sync(e, conc);
    }

    if (pending_sk) |p_last| {
        ops.rmsnormSkCompact(d, e, b(d.s.resid), d.w.norm, b(d.s.x), rows, p_last.global, p_last.sk, 2, @intCast(blk));
    } else {
        ops.rmsnormCompact(d, e, b(d.s.resid), b(d.s.y), d.w.norm, b(d.s.x), rows, true, @intCast(blk));
    }
    sync(e, conc);

    const slots = blk - 1;
    const total_slots = nb * slots;
    if (d.nvfp4_nax != null) {
        const exl3_rot: ?B = if (d.s.exl3_head) |eh| b(eh) else b(d.s.y);
        try fwd.encodeHeadLogits(e, d.target, b(d.s.x), b(d.s.raw_logits), null, b(d.s.seq), total_slots, conc, exl3_rot, b(d.s.raw_logits));
    } else if (nb == 1 or canBatchedFp8Head(d.target) or canBatchedK5Head(d.target)) {
        const exl3_rot: ?B = if (d.s.exl3_head) |eh| b(eh) else null;
        try fwd.encodeHeadLogits(e, d.target, b(d.s.x), b(d.s.raw_logits), null, b(d.s.seq), total_slots, conc, exl3_rot, null);
    } else {
        const exl3_rot: ?B = if (d.s.exl3_head) |eh| b(eh) else null;
        for (0..nb) |bi| {
            if (bi > 0) sync(e, conc);
            try fwd.encodeHeadLogits(
                e,
                d.target,
                bo(d.s.x, bi * slots * h * 2),
                b(d.s.raw_logits),
                null,
                bo(d.s.seq, bi * slots * 4),
                slots,
                conc,
                exl3_rot,
                null,
            );
        }
    }
}

pub fn readHeldBatch(d: *const Drafter, blocks: []const HoldBlock) !void {
    const c = &d.config;
    const slots_per_blk: usize = blockWidth(c, blocks) - 1;
    const seq = d.s.seq.slice(u32, blocks.len * slots_per_blk);
    for (blocks, 0..) |hb, bi| {
        const src = seq[bi * slots_per_blk ..][0..hb.depth];
        for (src, hb.lane.held[0..hb.depth]) |tok, *dst| {
            if (tok >= c.vocab) return error.DraftNonfinite;
            dst.* = tok;
        }
        hb.lane.held_len = hb.depth;
    }
}

pub fn prepareBlocks(d: *Drafter, items: []const dr.Hold, out: []HoldBlock) !void {
    const c = &d.config;
    for (items, out) |it, *dst| {
        const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
        try d.makeRing(l);
        if (it.depth == 0 or it.depth > c.block - 1 or it.position == 0) return error.DraftDepth;
        const anchor = it.position - 1;
        if (l.end != anchor) return error.DraftContextGap;
        dst.* = .{ .stream = it.stream, .lane = l, .pending = it.pending, .anchor = anchor, .depth = it.depth };
    }
}

pub fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
    const d = Drafter.cast(ptr);
    try d.settleAbsorb();
    const conc = !d.allFastFp4();
    var at: usize = 0;
    while (at < items.len) {
        const n = @min(d.hold_batch, items.len - at);
        const slice = items[at..][0..n];
        var blocks: [dc.max_streams]HoldBlock = undefined;
        var orig_depths: [dc.max_streams]u32 = undefined;
        try prepareBlocks(d, slice, blocks[0..n]);
        const do_cascade = cas.canCascade(d, blocks[0..n]);
        for (0..n) |bi| {
            orig_depths[bi] = blocks[bi].depth;
            if (do_cascade) blocks[bi].depth = @min(blocks[bi].depth, d.cascade_k);
        }
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            var rname: [28]u8 = undefined;
            d.target.queue.roundBegin(std.fmt.bufPrint(&rname, "dory_draft_hold_{d}", .{n}) catch "dory_draft_hold");
            defer d.target.queue.roundEnd();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(if (conc) .concurrent else .serial);
            var ended = false;
            defer if (!ended) e.end();
            try encodeBlocks(d, e, conc, blocks[0..n]);
            e.end();
            ended = true;
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| return failed(msg);
        }
        try readHeldBatch(d, blocks[0..n]);
        if (do_cascade) try cas.runCascade(d, blocks[0..n], orig_depths[0..n], conc);
        at += n;
    }
}

pub fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!void {
    const d = Drafter.cast(ptr);
    try d.settleAbsorb();
    const conc = !d.allFastFp4();
    const first_n = @min(d.hold_batch, holds.len);
    var blocks: [dc.max_streams]HoldBlock = undefined;
    var orig_depths: [dc.max_streams]u32 = undefined;
    var do_cascade = false;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var rname: [28]u8 = undefined;
        d.target.queue.roundBegin(std.fmt.bufPrint(&rname, "dory_draft_round_{d}", .{first_n}) catch "dory_draft_round");
        defer d.target.queue.roundEnd();
        const cb = d.target.queue.commandBuffer();
        const opt_ab = if (first_n > 0) try inter.prepareAbsorbBatch(d, absorbs) else null;
        if (opt_ab) |ab| {
            try prepareBlocks(d, holds[0..first_n], blocks[0..first_n]);
            do_cascade = cas.canCascade(d, blocks[0..first_n]);
            for (0..first_n) |bi| {
                orig_depths[bi] = blocks[bi].depth;
                if (do_cascade) blocks[bi].depth = @min(blocks[bi].depth, d.cascade_k);
            }
            if (ab.n_segs > 0) {
                const e = cb.compute(.concurrent);
                var ended = false;
                defer if (!ended) e.end();
                try inter.encodeInterleavedAbsorbBlocks(d, e, &ab, blocks[0..first_n]);
                e.end();
                ended = true;
            } else {
                const e = cb.compute(if (conc) .concurrent else .serial);
                var ended = false;
                defer if (!ended) e.end();
                try encodeBlocks(d, e, conc, blocks[0..first_n]);
                e.end();
                ended = true;
            }
        } else {
            const e = cb.compute(if (conc) .concurrent else .serial);
            var ended = false;
            defer if (!ended) e.end();
            const did_absorb = try abs.encodeAbsorbs(d, e, conc, absorbs);
            if (first_n > 0) {
                try prepareBlocks(d, holds[0..first_n], blocks[0..first_n]);
                do_cascade = cas.canCascade(d, blocks[0..first_n]);
                for (0..first_n) |bi| {
                    orig_depths[bi] = blocks[bi].depth;
                    if (do_cascade) blocks[bi].depth = @min(blocks[bi].depth, d.cascade_k);
                }
                if (did_absorb) sync(e, conc);
                try encodeBlocks(d, e, conc, blocks[0..first_n]);
            }
            e.end();
            ended = true;
        }
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| return failed(msg);
    }
    if (first_n > 0) {
        try readHeldBatch(d, blocks[0..first_n]);
        if (do_cascade) try cas.runCascade(d, blocks[0..first_n], orig_depths[0..first_n], conc);
    }
    if (holds.len > first_n) try holdFn(ptr, holds[first_n..]);
}

pub fn warm(d: *Drafter) !void {
    const l = try d.gpa.create(Lane);
    errdefer d.gpa.destroy(l);
    l.* = .{ .k = undefined, .v = undefined };
    try d.makeRing(l);
    defer d.dropLane(l);
    const conc = !d.allFastFp4();
    const one = [_]HoldBlock{.{ .lane = l, .pending = 0, .anchor = 0, .depth = d.config.block - 1 }};
    var samples: [5]f64 = undefined;
    for (0..16) |run| {
        const t0 = msNow();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(if (conc) .concurrent else .serial);
        var ended = false;
        defer if (!ended) e.end();
        try encodeBlocks(d, e, conc, &one);
        e.end();
        ended = true;
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| return failed(msg);
        if (run >= 11) samples[run - 11] = msNow() - t0;
    }
    std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
    const ms = samples[2];
    d.step_ms = ms / @as(f64, @floatFromInt(d.config.block - 1));
    if (d.cascade_enabled) {
        const depth_f: f64 = @floatFromInt(if (d.cascade_depth > 0) @min(d.cascade_depth, d.config.block - 1) else d.config.block - 1);
        const c = d.target.config;
        const r1_steps: f64 = @floatFromInt(c.input + c.recurrent + c.output);
        const r2_steps: f64 = @floatFromInt(d.target.sched.len);
        const target_ms: f64 = if (d.target_be) |tbe| (if (tbe.timed) tbe.costs[st.window_rows - 1].ms else 0.0) else 0.0;
        const r1_ms: f64 = if (target_ms > 0.0) target_ms * (r1_steps / r2_steps) else 5.0;
        const inner_f: f64 = @floatFromInt(d.cascade_max_inner);
        const cascade_ms = (inner_f + 1.0) * ms + inner_f * r1_ms;
        d.cascade_step_ms = cascade_ms / depth_f;
        std.log.info("dory 2DSD-DFlash: block={d:.2}ms step={d:.3}ms cascade_est={d:.2}ms cascade_step={d:.3}ms nax={} m3={} serial={}", .{ ms, d.step_ms, cascade_ms, d.cascade_step_ms, d.nvfp4_nax != null, d.nvfp4_m3 != null, !conc });
    } else {
        std.log.info("dory 2DSD-DFlash: block={d:.2}ms step={d:.3}ms nax={} m3={} serial={}", .{ ms, d.step_ms, d.nvfp4_nax != null, d.nvfp4_m3 != null, !conc });
    }
}
