//! Concurrent absorb+draft interleaved encoder for Dory 2DSD-DFlash rounds.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("metal_dflash2_config.zig");
const fwd = @import("metal_run.zig");
const dp = @import("metal_dflash2_pipes.zig");
const ds = @import("metal_dflash2_state.zig");
const ops = @import("metal_dflash2_ops.zig");
const abs = @import("metal_dflash2_absorb.zig");
const parent = @import("metal_dflash2.zig");

const dr = lanes.drafter;
const Drafter = parent.Drafter;
const Config = dp.Config;
const HoldBlock = ds.HoldBlock;
const AbsorbBatch = ds.AbsorbBatch;
const blockWidth = ds.blockWidth;
const B = fwd.B;
const b = fwd.b;
const bo = fwd.bo;
const NormArgs = dp.NormArgs;
const TapSegDesc = dp.TapSegDesc;
const GatherArgs = dp.GatherArgs;
const KvSegDesc = dp.KvSegDesc;
const BlkDesc = dp.BlkDesc;
const QkBatchArgs = dp.QkBatchArgs;
const VecBatchArgs = dp.VecBatchArgs;
const key_block = dp.key_block;

pub fn prepareAbsorbBatch(d: *Drafter, items: []const dr.Absorb) !?AbsorbBatch {
    if (d.nvfp4_nax == null) return null;
    const c = &d.config;
    const max_batch: usize = d.hold_batch * @as(usize, c.block);
    if (items.len == 0 or items.len > d.hold_batch) return null;
    if (d.ring < max_batch + c.block) return null;
    const width: usize = @as(usize, c.tap_count) * @as(usize, c.hidden) * 2;

    var ab: AbsorbBatch = .{
        .tap_segs = undefined,
        .lanes = undefined,
        .p0s = undefined,
        .src_ids = undefined,
        .single_src = undefined,
        .n_segs = 0,
        .total_rows = 0,
        .max_seg_rows = 0,
    };
    for (items) |it| {
        if (it.rows != null) return error.UnsupportedDoryTree;
        const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
        try d.makeRing(l);
        const f = it.features;
        if (f.space != .device or f.dtype != .bf16 or f.row_bytes != width) return error.DraftFeaturesUnsupported;
        const end = it.start + f.rows;
        const keep_from = abs.absorbKeepFrom(it, c.block);
        if (keep_from >= end) continue;
        const nrows: usize = @intCast(end - keep_from);
        if (ab.total_rows + nrows > max_batch) return null;
        const src = mtl.Buffer{ .id = @ptrFromInt(f.buffer) };
        const src_off = f.offset + @as(usize, @intCast(keep_from - it.start)) * width;
        ab.tap_segs[ab.n_segs] = .{
            .src_ptr = src.gpuAddress() + src_off,
            .rows = @intCast(nrows),
            .row_off = @intCast(ab.total_rows),
        };
        ab.lanes[ab.n_segs] = l;
        ab.p0s[ab.n_segs] = keep_from;
        ab.src_ids[ab.n_segs] = src.id;
        if (ab.n_segs == 0) ab.single_src = bo(src, src_off);
        ab.max_seg_rows = @max(ab.max_seg_rows, nrows);
        ab.total_rows += nrows;
        ab.n_segs += 1;
    }
    if ((max_batch + ab.total_rows) * c.kvDim() * 2 > d.s.k.length()) return null;
    for (items) |it| {
        const l = d.lanes.get(it.stream).?;
        if (it.start > l.end or l.end == 0) l.from = it.start;
        const keep_from = abs.absorbKeepFrom(it, c.block);
        if (keep_from > it.start) l.from = @max(l.from, keep_from);
        l.end = it.start + it.features.rows;
        l.held_len = 0;
    }
    return ab;
}

pub fn emitAbsorbRope(
    d: *const Drafter,
    e: mtl.ComputeEncoder,
    ab: *const AbsorbBatch,
    layer: usize,
    k_abs: B,
    v_abs: B,
) void {
    const c = &d.config;
    const kvd = c.kvDim();
    const ring = d.ring;
    const L = &d.w.layers[layer];
    var kv_ids: [dc.max_streams * 2]mtl.objc.Id = undefined;
    var kv_segs: [dc.max_streams]KvSegDesc = undefined;
    for (0..ab.n_segs) |si| {
        const l = ab.lanes[si];
        kv_ids[si * 2] = l.k[layer].id;
        kv_ids[si * 2 + 1] = l.v[layer].id;
        kv_segs[si] = .{
            .k_ptr = l.k[layer].gpuAddress(),
            .v_ptr = l.v[layer].gpuAddress(),
            .p0 = @intCast(ab.p0s[si]),
            .rows = ab.tap_segs[si].rows,
            .row_off = ab.tap_segs[si].row_off,
        };
    }
    e.useResources(kv_ids[0 .. ab.n_segs * 2], mtl.ResourceUsage.write);
    e.setPipeline(d.pipe(.qk_norm_rope_absorb_batch));
    e.setBuffer(k_abs.buf, k_abs.off, 0);
    e.setBuffer(v_abs.buf, v_abs.off, 1);
    e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 2);
    e.setBuffer(d.s.inv, 0, 3);
    e.setValue(QkBatchArgs{
        .rows = @intCast(ab.max_seg_rows),
        .heads = 0,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .ring = ring,
        .q_stride = @intCast(c.qDim()),
        .kv_stride = @intCast(kvd),
        .n_blocks = @intCast(ab.n_segs),
        .eps = c.eps,
    }, 4);
    e.setBytes(std.mem.sliceAsBytes(kv_segs[0..ab.n_segs]), 5);
    e.dispatchGroups(mtl.Size.of(2 * c.kv_heads, ab.max_seg_rows, ab.n_segs), mtl.Size.of(32, 1, 1));
}

/// Encode absorb + draft block generation interleaved inside one `.concurrent` encoder so absorb stages overlap.
pub fn encodeInterleavedAbsorbBlocks(
    d: *const Drafter,
    e: mtl.ComputeEncoder,
    ab: *const AbsorbBatch,
    blocks: []const HoldBlock,
) !void {
    const c = &d.config;
    const nb = blocks.len;
    if (nb == 0 or nb > d.hold_batch) return error.DraftDepth;
    const blk: usize = blockWidth(c, blocks);
    const rows: usize = nb * blk;
    const h: usize = c.hidden;
    const qd = c.qDim();
    const kvd = c.kvDim();
    const ring = d.ring;
    const max_batch: usize = d.hold_batch * @as(usize, c.block);
    const k_abs = bo(d.s.k, max_batch * kvd * 2);
    const v_abs = bo(d.s.v, max_batch * kvd * 2);

    const id_slice = d.s.ids.slice(u32, nb);
    for (blocks, 0..) |hb, bi| id_slice[bi] = hb.pending;

    const fc_sk4 = ops.canSk4Fp4(d, d.w.fc, ab.total_rows);
    const single_abs = ab.n_segs == 1;

    if (!single_abs) {
        e.useResources(ab.src_ids[0..ab.n_segs], mtl.ResourceUsage.read);
        const width4: usize = (@as(usize, c.tap_count) * @as(usize, c.hidden)) / 4;
        e.setPipeline(d.pipe(.gather_taps));
        e.setValue(GatherArgs{ .width4 = @intCast(width4), .n_segs = @intCast(ab.n_segs) }, 0);
        e.setBytes(std.mem.sliceAsBytes(ab.tap_segs[0..ab.n_segs]), 1);
        e.setBuffer(d.s.absorb_in, 0, 2);
        e.dispatchGroups(mtl.Size.of((width4 + 255) / 256, ab.max_seg_rows, ab.n_segs), mtl.Size.of(256, 1, 1));
        fwd.encodeEmbed(e, d.target, b(d.s.ids), b(d.s.y), nb);
        e.barrier();

        var sk_fc: u32 = 4;
        if (fc_sk4) {
            sk_fc = ops.fp4Sk4(d, e, d.w.fc, b(d.s.absorb_in), ab.total_rows, c.hidden);
        } else {
            ops.fp4Project(d, e, d.w.fc, b(d.s.absorb_in), b(d.s.fcx), ab.total_rows, c.hidden);
        }
        e.setPipeline(d.pipe(.init_blocks));
        e.setBuffer(d.s.y, 0, 0);
        e.setBuffer(d.w.mask_embedding.buffer, d.w.mask_embedding.offset, 1);
        e.setValue(NormArgs{ .rows = @intCast(rows), .width = c.hidden, .add = @intCast(blk), .eps = c.eps }, 2);
        e.setBuffer(d.s.resid, 0, 3);
        e.dispatchThreads(mtl.Size.of(h / 4, rows, 1), mtl.Size.of(@min(h / 4, 256), 1, 1));
        e.barrier();

        if (fc_sk4) {
            ops.rmsnormSk(d, e, b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), ab.total_rows, d.w.fc.global, sk_fc, 3);
        } else {
            ops.rmsnorm(d, e, b(d.s.fcx), b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), ab.total_rows, false);
        }
        ops.rmsnorm(d, e, b(d.s.resid), b(d.s.y), d.w.layers[0].in_norm, b(d.s.x), rows, false);
        e.barrier();
    } else {
        var sk_fc: u32 = 4;
        if (fc_sk4) {
            sk_fc = ops.fp4Sk4(d, e, d.w.fc, ab.single_src, ab.total_rows, c.hidden);
        } else {
            ops.fp4Project(d, e, d.w.fc, ab.single_src, b(d.s.fcx), ab.total_rows, c.hidden);
        }
        fwd.encodeEmbed(e, d.target, b(d.s.ids), b(d.s.y), nb);
        e.barrier();

        if (fc_sk4) {
            ops.rmsnormSk(d, e, b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), ab.total_rows, d.w.fc.global, sk_fc, 3);
        } else {
            ops.rmsnorm(d, e, b(d.s.fcx), b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), ab.total_rows, false);
        }
        e.setPipeline(d.pipe(.init_blocks));
        e.setBuffer(d.s.y, 0, 0);
        e.setBuffer(d.w.mask_embedding.buffer, d.w.mask_embedding.offset, 1);
        e.setValue(NormArgs{ .rows = @intCast(rows), .width = c.hidden, .add = @intCast(blk), .eps = c.eps }, 2);
        e.setBuffer(d.s.resid, 0, 3);
        e.dispatchThreads(mtl.Size.of(h / 4, rows, 1), mtl.Size.of(@min(h / 4, 256), 1, 1));
        e.barrier();

        ops.rmsnorm(d, e, b(d.s.resid), b(d.s.y), d.w.layers[0].in_norm, b(d.s.x), rows, false);
        ops.fp4Pair(d, e, d.w.layers[0].k, d.w.layers[0].v, b(d.s.hctx), k_abs, v_abs, ab.total_rows, kvd, kvd);
        e.barrier();
    }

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
        if (i > 0) {
            if (pending_sk) |p| {
                ops.rmsnormSk(d, e, b(d.s.resid), L.in_norm, b(d.s.x), rows, p.global, p.sk, 2);
                pending_sk = null;
            } else {
                ops.rmsnorm(d, e, b(d.s.resid), b(d.s.y), L.in_norm, b(d.s.x), rows, true);
            }
            e.barrier();
        }

        ops.fp4Qkv(d, e, L.q, L.k, L.v, b(d.s.x), b(d.s.q), b(d.s.k), b(d.s.v), rows, qd, kvd, kvd);
        if (i == 0) {
            if (!single_abs) {
                ops.fp4Pair(d, e, L.k, L.v, b(d.s.hctx), k_abs, v_abs, ab.total_rows, kvd, kvd);
            } else {
                emitAbsorbRope(d, e, ab, 0, k_abs, v_abs);
            }
        }
        e.barrier();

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
        if (i == 0 and !single_abs) {
            emitAbsorbRope(d, e, ab, 0, k_abs, v_abs);
        }
        e.barrier();

        const vba: VecBatchArgs = .{
            .rows = @intCast(blk),
            .heads = c.heads,
            .groups = c.kv_heads,
            .ring = ring,
            .chunk = key_block,
            .max_blocks = max_blocks,
            .n_blocks = @intCast(nb),
            .row_stride = @intCast(rows),
            .scale = scale,
        };
        const use_nax_attn = d.nvfp4_nax != null and c.head_dim == 256 and c.heads == 16 and c.kv_heads == 4 and max_blocks > 1;
        if (use_nax_attn) {
            e.setPipeline(d.nvfp4_nax.?.attn_nax_split);
        } else {
            e.setPipeline(d.pipe(.attn_vec_batch));
        }
        e.setBuffer(d.s.qn, 0, 0);
        e.setValue(vba, 1);
        e.setBytes(desc_bytes, 2);
        e.setBuffer(d.s.pm, 0, 3);
        e.setBuffer(d.s.pl, 0, 4);
        e.setBuffer(d.s.po, 0, 5);
        e.setBuffer(d.s.attn, 0, 6);
        if (use_nax_attn) {
            e.dispatchGroups(mtl.Size.of((blk + 7) / 8, c.kv_heads, nb * max_blocks), mtl.Size.of(128, 1, 1));
        } else {
            e.dispatchGroups(mtl.Size.of(c.kv_heads, blk, nb * max_blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
        }
        if (i + 1 < c.layers) {
            const Ln = &d.w.layers[i + 1];
            ops.fp4Pair(d, e, Ln.k, Ln.v, b(d.s.hctx), k_abs, v_abs, ab.total_rows, kvd, kvd);
        }
        e.barrier();

        if (max_blocks > 1) {
            e.setPipeline(d.pipe(.merge_vec_batch));
            e.setBuffer(d.s.pm, 0, 0);
            e.setBuffer(d.s.pl, 0, 1);
            e.setBuffer(d.s.po, 0, 2);
            e.setValue(vba, 3);
            e.setBytes(desc_bytes, 4);
            e.setBuffer(d.s.attn, 0, 5);
            e.dispatchGroups(mtl.Size.of(c.heads, blk, nb), mtl.Size.of(32, 1, 1));
            if (i + 1 < c.layers) emitAbsorbRope(d, e, ab, i + 1, k_abs, v_abs);
            e.barrier();

            if (ops.canSk4Fp4(d, L.o, rows)) {
                const sk_o = ops.fp4Sk4(d, e, L.o, b(d.s.attn), rows, h);
                e.barrier();
                ops.rmsnormSk(d, e, b(d.s.resid), L.post_norm, b(d.s.x), rows, L.o.global, sk_o, 2);
            } else {
                ops.fp4Project(d, e, L.o, b(d.s.attn), b(d.s.y), rows, h);
                e.barrier();
                ops.rmsnorm(d, e, b(d.s.resid), b(d.s.y), L.post_norm, b(d.s.x), rows, true);
            }
        } else {
            if (ops.canSk4Fp4(d, L.o, rows)) {
                const sk_o = ops.fp4Sk4(d, e, L.o, b(d.s.attn), rows, h);
                if (i + 1 < c.layers) emitAbsorbRope(d, e, ab, i + 1, k_abs, v_abs);
                e.barrier();
                ops.rmsnormSk(d, e, b(d.s.resid), L.post_norm, b(d.s.x), rows, L.o.global, sk_o, 2);
            } else {
                ops.fp4Project(d, e, L.o, b(d.s.attn), b(d.s.y), rows, h);
                if (i + 1 < c.layers) emitAbsorbRope(d, e, ab, i + 1, k_abs, v_abs);
                e.barrier();
                ops.rmsnorm(d, e, b(d.s.resid), b(d.s.y), L.post_norm, b(d.s.x), rows, true);
            }
        }
        e.barrier();
        ops.fp4Pair(d, e, L.gate, L.up, b(d.s.x), b(d.s.mg), b(d.s.mu), rows, c.ffn, c.ffn);
        e.barrier();

        e.setPipeline(d.pipe(.swiglu));
        e.setBuffer(d.s.mg, 0, 0);
        e.setBuffer(d.s.mu, 0, 1);
        e.setValue(NormArgs{ .rows = @intCast(rows), .width = c.ffn, .add = 0, .eps = c.eps }, 2);
        e.setBuffer(d.s.act, 0, 3);
        const ffn_thr: usize = if (c.ffn % 4 == 0) c.ffn / 4 else c.ffn;
        e.dispatchThreads(mtl.Size.of(ffn_thr, rows, 1), mtl.Size.of(@min(ffn_thr, 256), 1, 1));
        e.barrier();

        if (ops.canSk4Fp4(d, L.down, rows)) {
            const sk_d = ops.fp4Sk4(d, e, L.down, b(d.s.act), rows, h);
            pending_sk = .{ .global = L.down.global, .sk = sk_d };
        } else {
            ops.fp4Project(d, e, L.down, b(d.s.act), b(d.s.y), rows, h);
        }
        e.barrier();
    }

    if (pending_sk) |p_last| {
        ops.rmsnormSkCompact(d, e, b(d.s.resid), d.w.norm, b(d.s.x), rows, p_last.global, p_last.sk, 2, @intCast(blk));
    } else {
        ops.rmsnormCompact(d, e, b(d.s.resid), b(d.s.y), d.w.norm, b(d.s.x), rows, true, @intCast(blk));
    }
    e.barrier();
    const total_slots = nb * (blk - 1);
    const exl3_rot: ?B = if (d.s.exl3_head) |eh| b(eh) else b(d.s.y);
    try fwd.encodeHeadLogits(e, d.target, b(d.s.x), b(d.s.raw_logits), null, b(d.s.seq), total_slots, true, exl3_rot, b(d.s.raw_logits));
}
