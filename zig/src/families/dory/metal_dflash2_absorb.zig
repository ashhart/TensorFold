//! Target feature absorption (FC projection, RMSNorm, K/V ring writes) for Dory 2DSD-DFlash.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("metal_dflash2_config.zig");
const fwd = @import("metal_run.zig");
const dp = @import("metal_dflash2_pipes.zig");
const ds = @import("metal_dflash2_state.zig");
const ops = @import("metal_dflash2_ops.zig");
const parent = @import("metal_dflash2.zig");

const dr = lanes.drafter;
const Drafter = parent.Drafter;
const Lane = ds.Lane;
const max_hold_batch = ds.max_hold_batch;
const canM3Fp4 = dp.canM3Fp4;
const B = fwd.B;
const b = fwd.b;
const bo = fwd.bo;
const NormArgs = dp.NormArgs;
const NaxFp4Args = dp.NaxFp4Args;
const QkArgs = dp.QkArgs;
const TapSegDesc = dp.TapSegDesc;
const GatherArgs = dp.GatherArgs;
const KvSegDesc = dp.KvSegDesc;
const QkBatchArgs = dp.QkBatchArgs;
const sync = dp.sync;
const failed = dp.failed;

pub fn absorbFcAndNorm(d: *const Drafter, e: mtl.ComputeEncoder, conc: bool, src: B, rows: usize) void {
    const c = &d.config;
    if (d.nvfp4_nax != null and ops.canSk4Fp4(d, d.w.fc, rows)) {
        const sk = ops.fp4Sk4(d, e, d.w.fc, src, rows, c.hidden);
        sync(e, conc);
        ops.rmsnormSk(d, e, b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), rows, d.w.fc.global, sk, 3);
        return;
    }
    var fc_fused = false;
    const sk_row_cap = @max(@min(d.absorb_rows, @as(usize, 64)), d.hold_batch * @as(usize, c.block));
    if (d.nvfp4_m3) |*m3| if (canM3Fp4(d.w.fc) and c.hidden % 128 == 0 and c.hidden <= 4096 and rows <= sk_row_cap) {
        if (rows <= 4 and d.high_core and d.w.fc.k % 256 == 0) {
            const sk: u32 = 8;
            e.setPipeline(m3.sk_m4);
            e.setBuffer(src.buf, src.off, 0);
            e.setBuffer(d.w.fc.w.buffer, d.w.fc.w.offset, 1);
            e.setBuffer(d.w.fc.scale.buffer, d.w.fc.scale.offset, 2);
            e.setValue(NaxFp4Args{
                .rows = @intCast(rows),
                .n = @intCast(d.w.fc.n),
                .k = @intCast(d.w.fc.k),
                .ldy = @intCast(c.hidden),
                .global = d.w.fc.global,
                .sk = sk,
            }, 3);
            e.setBuffer(d.s.y_sk4, 0, 4);
            e.dispatchGroups(mtl.Size.of(d.w.fc.n / 16, 1, sk), mtl.Size.of(128, 1, 1));
            sync(e, conc);
            ops.rmsnormSk(d, e, b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), rows, d.w.fc.global, sk, 3);
            fc_fused = true;
        } else if (rows > 4 and rows <= 16 and d.w.fc.k % 256 == 0) {
            const sk: u32 = if (d.high_core and d.w.fc.k % 512 == 0) 8 else 4;
            e.setPipeline(m3.sk4[if (rows <= 8) 0 else 1]);
            e.setBuffer(src.buf, src.off, 0);
            e.setBuffer(d.w.fc.w.buffer, d.w.fc.w.offset, 1);
            e.setBuffer(d.w.fc.scale.buffer, d.w.fc.scale.offset, 2);
            e.setValue(NaxFp4Args{
                .rows = @intCast(rows),
                .n = @intCast(d.w.fc.n),
                .k = @intCast(d.w.fc.k),
                .ldy = @intCast(c.hidden),
                .global = d.w.fc.global,
                .sk = sk,
            }, 3);
            e.setBuffer(d.s.y_sk4, 0, 4);
            const fc_gx: usize = if (rows <= 8) d.w.fc.n / 16 else (d.w.fc.n + 63) / 64;
            e.dispatchGroups(mtl.Size.of(fc_gx, 1, sk), mtl.Size.of(128, 1, 1));
            sync(e, conc);
            ops.rmsnormSk(d, e, b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), rows, d.w.fc.global, sk, 3);
            fc_fused = true;
        } else if (rows > 16 and d.w.fc.k % 256 == 0) {
            const sk: u32 = 4;
            const use_pf64 = rows > 32 and d.w.fc.n % 64 == 0;
            e.setPipeline(if (use_pf64) m3.sk_pf64 else m3.sk_pf32);
            e.setBuffer(src.buf, src.off, 0);
            e.setBuffer(d.w.fc.w.buffer, d.w.fc.w.offset, 1);
            e.setBuffer(d.w.fc.scale.buffer, d.w.fc.scale.offset, 2);
            e.setValue(NaxFp4Args{
                .rows = @intCast(rows),
                .n = @intCast(d.w.fc.n),
                .k = @intCast(d.w.fc.k),
                .ldy = @intCast(c.hidden),
                .global = d.w.fc.global,
                .sk = sk,
            }, 3);
            e.setBuffer(d.s.y_sk4, 0, 4);
            const gy: usize = if (use_pf64) (rows + 63) / 64 else (rows + 31) / 32;
            const thr: usize = if (use_pf64) 256 else 128;
            e.dispatchGroups(mtl.Size.of((d.w.fc.n + 63) / 64, gy, sk), mtl.Size.of(thr, 1, 1));
            sync(e, conc);
            ops.rmsnormSk(d, e, b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), rows, d.w.fc.global, sk, 3);
            fc_fused = true;
        }
    };
    if (!fc_fused) {
        ops.fp4Project(d, e, d.w.fc, src, b(d.s.fcx), rows, c.hidden);
        sync(e, conc);
        ops.rmsnorm(d, e, b(d.s.fcx), b(d.s.fcx), d.w.hidden_norm, b(d.s.hctx), rows, false);
    }
}

pub fn absorbRows(d: *const Drafter, e: mtl.ComputeEncoder, conc: bool, l: *const Lane, src: B, p0: u64, rows: usize) void {
    const c = &d.config;
    const kvd = c.kvDim();
    absorbFcAndNorm(d, e, conc, src, rows);
    sync(e, conc);
    for (0..c.layers) |i| {
        if (i > 0) sync(e, conc);
        const L = &d.w.layers[i];
        ops.fp4Pair(d, e, L.k, L.v, b(d.s.hctx), b(d.s.k), b(d.s.v), rows, kvd, kvd);
        sync(e, conc);
        e.setPipeline(d.pipe(.qk_norm_rope));
        e.setBuffer(d.s.q, 0, 0);
        e.setBuffer(d.s.k, 0, 1);
        e.setBuffer(d.s.v, 0, 2);
        e.setBuffer(L.q_norm.buffer, L.q_norm.offset, 3);
        e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 4);
        e.setBuffer(d.s.inv, 0, 5);
        e.setValue(QkArgs{
            .rows = @intCast(rows),
            .heads = 0,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .pos = @intCast(p0),
            .ring = d.ring,
            .q_stride = @intCast(c.qDim()),
            .kv_stride = @intCast(kvd),
            .eps = c.eps,
        }, 6);
        e.setBuffer(d.s.qn, 0, 7);
        e.setBuffer(l.k[i], 0, 8);
        e.setBuffer(l.v[i], 0, 9);
        e.dispatchGroups(mtl.Size.of(2 * c.kv_heads, rows, 1), mtl.Size.of(32, 1, 1));
    }
}

/// Batched multi-stream absorb.
pub fn absorbBatch(
    d: *const Drafter,
    e: mtl.ComputeEncoder,
    conc: bool,
    ls: []const *const Lane,
    srcs: []const B,
    p0s: []const u64,
    counts: []const usize,
) void {
    const c = &d.config;
    const kvd = c.kvDim();
    const w_el: usize = @as(usize, c.tap_count) * @as(usize, c.hidden);
    var total_rows: usize = 0;
    var max_rows: usize = 0;
    if (w_el % 4 == 0 and srcs.len <= max_hold_batch) {
        var tap_segs: [max_hold_batch]TapSegDesc = undefined;
        var src_ids: [max_hold_batch]mtl.objc.Id = undefined;
        for (srcs, counts, 0..) |src, n, si| {
            tap_segs[si] = .{
                .src_ptr = src.buf.gpuAddress() + src.off,
                .rows = @intCast(n),
                .row_off = @intCast(total_rows),
            };
            src_ids[si] = src.buf.id;
            total_rows += n;
            if (n > max_rows) max_rows = n;
        }
        const w4 = w_el / 4;
        e.useResources(src_ids[0..srcs.len], mtl.ResourceUsage.read);
        e.setPipeline(d.pipe(.gather_taps));
        e.setValue(GatherArgs{ .width4 = @intCast(w4), .n_segs = @intCast(srcs.len) }, 0);
        e.setBytes(std.mem.sliceAsBytes(tap_segs[0..srcs.len]), 1);
        e.setBuffer(d.s.absorb_in, 0, 2);
        e.dispatchGroups(mtl.Size.of((w4 + 255) / 256, max_rows, srcs.len), mtl.Size.of(256, 1, 1));
    } else {
        const w_thr: usize = if (w_el % 4 == 0) w_el / 4 else w_el;
        for (srcs, counts) |src, n| {
            e.setPipeline(d.pipe(.copy_taps));
            e.setBuffer(src.buf, src.off, 0);
            e.setValue(NormArgs{
                .rows = @intCast(n),
                .width = @intCast(w_el),
                .add = @intCast(total_rows),
                .eps = c.eps,
            }, 1);
            e.setBuffer(d.s.absorb_in, 0, 2);
            e.dispatchThreads(mtl.Size.of(w_thr, n, 1), mtl.Size.of(@min(w_thr, 256), 1, 1));
            total_rows += n;
            if (n > max_rows) max_rows = n;
        }
    }
    sync(e, conc);
    absorbFcAndNorm(d, e, conc, b(d.s.absorb_in), total_rows);
    sync(e, conc);
    var kv_segs: [max_hold_batch]KvSegDesc = undefined;
    var kv_ids: [max_hold_batch * 2]mtl.objc.Id = undefined;
    for (0..c.layers) |i| {
        if (i > 0) sync(e, conc);
        const L = &d.w.layers[i];
        ops.fp4Pair(d, e, L.k, L.v, b(d.s.hctx), b(d.s.k), b(d.s.v), total_rows, kvd, kvd);
        sync(e, conc);
        if (ls.len <= max_hold_batch) {
            var row_off: usize = 0;
            for (ls, p0s, counts, 0..) |l, p0, n, si| {
                kv_segs[si] = .{
                    .k_ptr = l.k[i].gpuAddress(),
                    .v_ptr = l.v[i].gpuAddress(),
                    .p0 = @intCast(p0),
                    .rows = @intCast(n),
                    .row_off = @intCast(row_off),
                };
                kv_ids[si * 2] = l.k[i].id;
                kv_ids[si * 2 + 1] = l.v[i].id;
                row_off += n;
            }
            e.useResources(kv_ids[0 .. ls.len * 2], mtl.ResourceUsage.write);
            e.setPipeline(d.pipe(.qk_norm_rope_absorb_batch));
            e.setBuffer(d.s.k, 0, 0);
            e.setBuffer(d.s.v, 0, 1);
            e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 2);
            e.setBuffer(d.s.inv, 0, 3);
            e.setValue(QkBatchArgs{
                .rows = @intCast(max_rows),
                .heads = 0,
                .kv_heads = c.kv_heads,
                .head_dim = c.head_dim,
                .ring = d.ring,
                .q_stride = @intCast(c.qDim()),
                .kv_stride = @intCast(kvd),
                .n_blocks = @intCast(ls.len),
                .eps = c.eps,
            }, 4);
            e.setBytes(std.mem.sliceAsBytes(kv_segs[0..ls.len]), 5);
            e.dispatchGroups(mtl.Size.of(2 * c.kv_heads, max_rows, ls.len), mtl.Size.of(32, 1, 1));
        } else {
            var row_off: usize = 0;
            for (ls, p0s, counts) |l, p0, n| {
                const kv_off = row_off * kvd * 2;
                e.setPipeline(d.pipe(.qk_norm_rope));
                e.setBuffer(d.s.q, 0, 0);
                e.setBuffer(d.s.k, kv_off, 1);
                e.setBuffer(d.s.v, kv_off, 2);
                e.setBuffer(L.q_norm.buffer, L.q_norm.offset, 3);
                e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 4);
                e.setBuffer(d.s.inv, 0, 5);
                e.setValue(QkArgs{
                    .rows = @intCast(n),
                    .heads = 0,
                    .kv_heads = c.kv_heads,
                    .head_dim = c.head_dim,
                    .pos = @intCast(p0),
                    .ring = d.ring,
                    .q_stride = @intCast(c.qDim()),
                    .kv_stride = @intCast(kvd),
                    .eps = c.eps,
                }, 6);
                e.setBuffer(d.s.qn, 0, 7);
                e.setBuffer(l.k[i], 0, 8);
                e.setBuffer(l.v[i], 0, 9);
                e.dispatchGroups(mtl.Size.of(2 * c.kv_heads, n, 1), mtl.Size.of(32, 1, 1));
                row_off += n;
            }
        }
    }
}

pub fn absorbKeepFrom(it: dr.Absorb, block: u32) u64 {
    if (!it.prompt) return it.start;
    const end = it.start + it.features.rows;
    var target_end: u64 = it.stream.prompt_len;
    for (it.stream.reuse.marks) |mk| {
        if (mk >= end and mk < target_end) target_end = mk;
    }
    return @max(it.start, target_end -| (dc.global_window + block));
}

pub fn encodeAbsorbs(d: *Drafter, e: mtl.ComputeEncoder, conc: bool, items: []const dr.Absorb) !bool {
    const c = &d.config;
    const width: usize = @as(usize, c.tap_count) * @as(usize, c.hidden) * 2;
    const max_batch: usize = d.hold_batch * @as(usize, c.block);

    var encoded = false;
    var idx: usize = 0;
    while (idx < items.len) {
        var tap_segs: [dc.max_streams]TapSegDesc = undefined;
        var lane_ptrs: [dc.max_streams]*Lane = undefined;
        var p0s: [dc.max_streams]u64 = undefined;
        var src_ids: [dc.max_streams]mtl.objc.Id = undefined;
        var chunk_n: usize = 0;
        var n_segs: usize = 0;
        var total_rows: usize = 0;
        var max_seg_rows: usize = 0;
        var fits_batch = true;

        while (idx + chunk_n < items.len and chunk_n < d.hold_batch) {
            const it = items[idx + chunk_n];
            if (it.rows != null) return error.UnsupportedDoryTree;
            const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.makeRing(l);
            const f = it.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != width) return error.DraftFeaturesUnsupported;
            const end = it.start + f.rows;
            if (it.prompt and l.end >= end) {
                chunk_n += 1;
                continue;
            }
            const keep_from = absorbKeepFrom(it, c.block);
            const nrows: usize = if (keep_from < end) @intCast(end - keep_from) else 0;
            if (nrows > 0 and n_segs > 0 and total_rows + nrows > max_batch) break;
            if (nrows > max_batch) {
                fits_batch = false;
                chunk_n += 1;
                break;
            }
            if (nrows > 0) {
                const src = mtl.Buffer{ .id = @ptrFromInt(f.buffer) };
                tap_segs[n_segs] = .{
                    .src_ptr = src.gpuAddress() + f.offset + @as(usize, @intCast(keep_from - it.start)) * width,
                    .rows = @intCast(nrows),
                    .row_off = @intCast(total_rows),
                };
                lane_ptrs[n_segs] = l;
                p0s[n_segs] = keep_from;
                src_ids[n_segs] = src.id;
                max_seg_rows = @max(max_seg_rows, nrows);
                total_rows += nrows;
                n_segs += 1;
            }
            chunk_n += 1;
        }

        if (fits_batch and n_segs > 1 and total_rows <= max_batch) {
            if (encoded) sync(e, conc);
            for (items[idx .. idx + chunk_n]) |it| {
                const l = d.lanes.get(it.stream).?;
                const end = it.start + it.features.rows;
                if (it.prompt and l.end >= end) continue;
                if (it.start > l.end or l.end == 0) l.from = it.start;
                const keep_from = absorbKeepFrom(it, c.block);
                if (keep_from > it.start) l.from = @max(l.from, keep_from);
                l.end = end;
                l.held_len = 0;
            }
            e.useResources(src_ids[0..n_segs], mtl.ResourceUsage.read);
            const width4: usize = (@as(usize, c.tap_count) * @as(usize, c.hidden)) / 4;
            e.setPipeline(d.pipe(.gather_taps));
            e.setValue(GatherArgs{ .width4 = @intCast(width4), .n_segs = @intCast(n_segs) }, 0);
            e.setBytes(std.mem.sliceAsBytes(tap_segs[0..n_segs]), 1);
            e.setBuffer(d.s.absorb_in, 0, 2);
            e.dispatchGroups(mtl.Size.of((width4 + 255) / 256, max_seg_rows, n_segs), mtl.Size.of(256, 1, 1));
            sync(e, conc);

            absorbFcAndNorm(d, e, conc, b(d.s.absorb_in), total_rows);
            sync(e, conc);

            const kvd = c.kvDim();
            const ring = d.ring;
            var kv_ids: [dc.max_streams * 2]mtl.objc.Id = undefined;
            var kv_segs: [dc.max_streams]KvSegDesc = undefined;
            for (0..c.layers) |i| {
                if (i > 0) sync(e, conc);
                const L = &d.w.layers[i];
                ops.fp4Pair(d, e, L.k, L.v, b(d.s.hctx), b(d.s.k), b(d.s.v), total_rows, kvd, kvd);
                sync(e, conc);
                for (0..n_segs) |si| {
                    const l = lane_ptrs[si];
                    kv_ids[si * 2] = l.k[i].id;
                    kv_ids[si * 2 + 1] = l.v[i].id;
                    kv_segs[si] = .{
                        .k_ptr = l.k[i].gpuAddress(),
                        .v_ptr = l.v[i].gpuAddress(),
                        .p0 = @intCast(p0s[si]),
                        .rows = tap_segs[si].rows,
                        .row_off = tap_segs[si].row_off,
                    };
                }
                e.useResources(kv_ids[0 .. n_segs * 2], mtl.ResourceUsage.write);
                e.setPipeline(d.pipe(.qk_norm_rope_absorb_batch));
                e.setBuffer(d.s.k, 0, 0);
                e.setBuffer(d.s.v, 0, 1);
                e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 2);
                e.setBuffer(d.s.inv, 0, 3);
                e.setValue(QkBatchArgs{
                    .rows = @intCast(max_seg_rows),
                    .heads = 0,
                    .kv_heads = c.kv_heads,
                    .head_dim = c.head_dim,
                    .ring = ring,
                    .q_stride = @intCast(c.qDim()),
                    .kv_stride = @intCast(kvd),
                    .n_blocks = @intCast(n_segs),
                    .eps = c.eps,
                }, 4);
                e.setBytes(std.mem.sliceAsBytes(kv_segs[0..n_segs]), 5);
                e.dispatchGroups(mtl.Size.of(2 * c.kv_heads, max_seg_rows, n_segs), mtl.Size.of(32, 1, 1));
            }
            encoded = true;
        } else {
            for (items[idx .. idx + chunk_n]) |it| {
                const l = d.lanes.get(it.stream).?;
                const end = it.start + it.features.rows;
                if (it.prompt and l.end >= end) continue;
                if (it.start > l.end or l.end == 0) l.from = it.start;
                const src = mtl.Buffer{ .id = @ptrFromInt(it.features.buffer) };
                const keep_from = absorbKeepFrom(it, c.block);
                if (keep_from > it.start) l.from = @max(l.from, keep_from);
                var at: u64 = keep_from;
                while (at < end) {
                    if (encoded) sync(e, conc);
                    const n: usize = @intCast(@min(d.absorb_rows, end - at));
                    absorbRows(d, e, conc, l, bo(src, it.features.offset + @as(usize, @intCast(at - it.start)) * width), at, n);
                    encoded = true;
                    at += n;
                }
                l.end = end;
                l.held_len = 0;
            }
        }
        idx += chunk_n;
    }
    return encoded;
}

pub fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
    const d = Drafter.cast(ptr);
    try d.settleAbsorb();
    if (items.len == 0) return;
    const conc = !d.allFastFp4();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = d.target.queue.commandBuffer();
    const e = cb.compute(if (conc) .concurrent else .serial);
    var ended = false;
    defer if (!ended) e.end();
    const did = try encodeAbsorbs(d, e, conc, items);
    e.end();
    ended = true;
    if (!did) return;
    const retained = cb.retain();
    cb.commit();
    d.pending_absorb = retained;
}
