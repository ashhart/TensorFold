//! NVFP4 / BF16 linear projections and RMSNorm encoders for Dory 2DSD-DFlash.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../core/checkpoint_metal.zig");
const dc = @import("metal_dflash2_config.zig");
const fwd = @import("metal_run.zig");
const dp = @import("metal_dflash2_pipes.zig");
const parent = @import("metal_dflash2.zig");

const Drafter = parent.Drafter;
const B = fwd.B;
const b = fwd.b;
const bo = fwd.bo;
const NormArgs = dp.NormArgs;
const Fp4Args = dp.Fp4Args;
const NaxFp4Args = dp.NaxFp4Args;
const NaxFp4PairArgs = dp.NaxFp4PairArgs;
const NaxFp4QkvArgs = dp.NaxFp4QkvArgs;
const Nvfp4NaxPipes = dp.Nvfp4NaxPipes;
const Nvfp4M3Pipes = dp.Nvfp4M3Pipes;
const canNaxFp4 = dp.canNaxFp4;
const canM3Fp4 = dp.canM3Fp4;

pub fn fp4Project(d: *const Drafter, e: mtl.ComputeEncoder, w: dc.Fp4Linear, in: B, out: B, rows: usize, ldy: usize) void {
    if (d.nvfp4_nax) |*nax| if (canNaxFp4(w)) {
        const bnd = Nvfp4NaxPipes.band(rows);
        e.setPipeline(nax.single[bnd]);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(w.w.buffer, w.w.offset, 1);
        e.setBuffer(w.scale.buffer, w.scale.offset, 2);
        e.setValue(NaxFp4Args{
            .rows = @intCast(rows),
            .n = @intCast(w.n),
            .k = @intCast(w.k),
            .ldy = @intCast(ldy),
            .global = w.global,
        }, 3);
        e.setBuffer(out.buf, out.off, 4);
        const gy: usize = if (bnd == 5) (rows + 63) / 64 else 1;
        const thr: usize = if (bnd == 5) 128 else 256;
        e.dispatchGroups(mtl.Size.of(w.n / 32, gy, 1), mtl.Size.of(thr, 1, 1));
        return;
    };
    if (d.nvfp4_m3) |*m3| if (canM3Fp4(w)) {
        const bnd = Nvfp4M3Pipes.band(rows);
        const use_pf64 = bnd == 4 and w.n % 64 == 0;
        const pipe_idx: usize = if (use_pf64) 4 else @min(bnd, 3);
        e.setPipeline(m3.single[pipe_idx]);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(w.w.buffer, w.w.offset, 1);
        e.setBuffer(w.scale.buffer, w.scale.offset, 2);
        e.setValue(NaxFp4Args{
            .rows = @intCast(rows),
            .n = @intCast(w.n),
            .k = @intCast(w.k),
            .ldy = @intCast(ldy),
            .global = w.global,
            .sk = 1,
        }, 3);
        e.setBuffer(out.buf, out.off, 4);
        const gx: usize = if (pipe_idx >= 2) (w.n + 63) / 64 else w.n / 16;
        const gy: usize = if (pipe_idx == 4) (rows + 63) / 64 else if (pipe_idx == 3) (rows + 31) / 32 else 1;
        const thr: usize = if (pipe_idx == 4) 256 else 128;
        e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(thr, 1, 1));
        return;
    };
    var base: usize = 0;
    while (base < rows) {
        const rem = rows - base;
        const idx: usize = if (rem >= 32) 5 else if (rem >= 16) 4 else if (rem >= 8) 3 else if (rem >= 4) 2 else if (rem >= 2) 1 else 0;
        const nr: usize = @as(usize, 1) << @intCast(idx);
        e.setPipeline(d.fp4[idx]);
        e.setBuffer(in.buf, in.off + base * w.k * 2, 0);
        e.setBuffer(w.w.buffer, w.w.offset, 1);
        e.setBuffer(w.scale.buffer, w.scale.offset, 2);
        e.setValue(Fp4Args{
            .rows = @intCast(nr),
            .n = @intCast(w.n),
            .k = @intCast(w.k),
            .ldy = @intCast(ldy),
            .global = w.global,
        }, 3);
        e.setBuffer(out.buf, out.off + base * ldy * 2, 4);
        e.dispatchGroups(mtl.Size.of((w.n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
        base += nr;
    }
}

pub fn fp4Pair(
    d: *const Drafter,
    e: mtl.ComputeEncoder,
    w0: dc.Fp4Linear,
    w1: dc.Fp4Linear,
    in: B,
    out0: B,
    out1: B,
    rows: usize,
    ldy0: usize,
    ldy1: usize,
) void {
    if (d.nvfp4_nax) |*nax| if (canNaxFp4(w0) and canNaxFp4(w1) and w0.k == w1.k) {
        const bnd = Nvfp4NaxPipes.band(rows);
        e.setPipeline(nax.pair[bnd]);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(w0.w.buffer, w0.w.offset, 1);
        e.setBuffer(w0.scale.buffer, w0.scale.offset, 2);
        e.setBuffer(w1.w.buffer, w1.w.offset, 3);
        e.setBuffer(w1.scale.buffer, w1.scale.offset, 4);
        e.setBuffer(out0.buf, out0.off, 5);
        e.setBuffer(out1.buf, out1.off, 6);
        e.setValue(NaxFp4PairArgs{
            .rows = @intCast(rows),
            .k = @intCast(w0.k),
            .n0 = @intCast(w0.n),
            .n1 = @intCast(w1.n),
            .ldy0 = @intCast(ldy0),
            .ldy1 = @intCast(ldy1),
            .g0 = w0.global,
            .g1 = w1.global,
        }, 7);
        const gy: usize = if (bnd == 5) (rows + 63) / 64 else 1;
        const thr: usize = if (bnd == 5) 128 else 256;
        e.dispatchGroups(mtl.Size.of((w0.n + w1.n) / 32, gy, 1), mtl.Size.of(thr, 1, 1));
        return;
    };
    if (d.nvfp4_m3) |*m3| if (canM3Fp4(w0) and canM3Fp4(w1) and w0.k == w1.k) {
        const bnd = Nvfp4M3Pipes.band(rows);
        const use_pf64 = bnd == 4 and w0.n % 64 == 0 and w1.n % 64 == 0;
        const pipe_idx: usize = if (use_pf64) 4 else @min(bnd, 3);
        if (pipe_idx < 2 or (w0.n % 64 == 0 and w1.n % 64 == 0)) {
            e.setPipeline(m3.pair[pipe_idx]);
            e.setBuffer(in.buf, in.off, 0);
            e.setBuffer(w0.w.buffer, w0.w.offset, 1);
            e.setBuffer(w0.scale.buffer, w0.scale.offset, 2);
            e.setBuffer(w1.w.buffer, w1.w.offset, 3);
            e.setBuffer(w1.scale.buffer, w1.scale.offset, 4);
            e.setBuffer(out0.buf, out0.off, 5);
            e.setBuffer(out1.buf, out1.off, 6);
            e.setValue(NaxFp4PairArgs{
                .rows = @intCast(rows),
                .k = @intCast(w0.k),
                .n0 = @intCast(w0.n),
                .n1 = @intCast(w1.n),
                .ldy0 = @intCast(ldy0),
                .ldy1 = @intCast(ldy1),
                .g0 = w0.global,
                .g1 = w1.global,
            }, 7);
            const gx: usize = if (pipe_idx >= 2) (w0.n + w1.n) / 64 else (w0.n + w1.n) / 16;
            const gy: usize = if (pipe_idx == 4) (rows + 63) / 64 else if (pipe_idx == 3) (rows + 31) / 32 else 1;
            const thr: usize = if (pipe_idx == 4) 256 else 128;
            e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(thr, 1, 1));
            return;
        }
    };
    fp4Project(d, e, w0, in, out0, rows, ldy0);
    fp4Project(d, e, w1, in, out1, rows, ldy1);
}

pub fn fp4Qkv(
    d: *const Drafter,
    e: mtl.ComputeEncoder,
    wq: dc.Fp4Linear,
    wk: dc.Fp4Linear,
    wv: dc.Fp4Linear,
    in: B,
    out_q: B,
    out_k: B,
    out_v: B,
    rows: usize,
    ldyq: usize,
    ldyk: usize,
    ldyv: usize,
) void {
    if (d.nvfp4_nax) |*nax| if (canNaxFp4(wq) and canNaxFp4(wk) and canNaxFp4(wv) and wq.k == wk.k and wq.k == wv.k) {
        const wide = rows > 16;
        e.setPipeline(if (wide) nax.qkv_pf else nax.qkv_m16);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(wq.w.buffer, wq.w.offset, 1);
        e.setBuffer(wq.scale.buffer, wq.scale.offset, 2);
        e.setBuffer(wk.w.buffer, wk.w.offset, 3);
        e.setBuffer(wk.scale.buffer, wk.scale.offset, 4);
        e.setBuffer(wv.w.buffer, wv.w.offset, 5);
        e.setBuffer(wv.scale.buffer, wv.scale.offset, 6);
        e.setBuffer(out_q.buf, out_q.off, 7);
        e.setBuffer(out_k.buf, out_k.off, 8);
        e.setBuffer(out_v.buf, out_v.off, 9);
        e.setValue(NaxFp4QkvArgs{
            .rows = @intCast(rows),
            .k = @intCast(wq.k),
            .nq = @intCast(wq.n),
            .nk = @intCast(wk.n),
            .nv = @intCast(wv.n),
            .ldyq = @intCast(ldyq),
            .ldyk = @intCast(ldyk),
            .ldyv = @intCast(ldyv),
            .gq = wq.global,
            .gk = wk.global,
            .gv = wv.global,
        }, 10);
        const gy: usize = if (wide) (rows + 63) / 64 else 1;
        const thr: usize = if (wide) 128 else 256;
        e.dispatchGroups(mtl.Size.of((wq.n + wk.n + wv.n) / 32, gy, 1), mtl.Size.of(thr, 1, 1));
        return;
    };
    if (d.nvfp4_m3) |*m3| if (canM3Fp4(wq) and canM3Fp4(wk) and canM3Fp4(wv) and wq.k == wk.k and wq.k == wv.k) {
        const bnd = Nvfp4M3Pipes.band(rows);
        const use_pf64 = bnd == 4 and wq.n % 64 == 0 and wk.n % 64 == 0 and wv.n % 64 == 0;
        const pipe_idx: usize = if (use_pf64) 4 else @min(bnd, 3);
        if (pipe_idx < 2 or (wq.n % 64 == 0 and wk.n % 64 == 0 and wv.n % 64 == 0)) {
            e.setPipeline(m3.qkv[pipe_idx]);
            e.setBuffer(in.buf, in.off, 0);
            e.setBuffer(wq.w.buffer, wq.w.offset, 1);
            e.setBuffer(wq.scale.buffer, wq.scale.offset, 2);
            e.setBuffer(wk.w.buffer, wk.w.offset, 3);
            e.setBuffer(wk.scale.buffer, wk.scale.offset, 4);
            e.setBuffer(wv.w.buffer, wv.w.offset, 5);
            e.setBuffer(wv.scale.buffer, wv.scale.offset, 6);
            e.setBuffer(out_q.buf, out_q.off, 7);
            e.setBuffer(out_k.buf, out_k.off, 8);
            e.setBuffer(out_v.buf, out_v.off, 9);
            e.setValue(NaxFp4QkvArgs{
                .rows = @intCast(rows),
                .k = @intCast(wq.k),
                .nq = @intCast(wq.n),
                .nk = @intCast(wk.n),
                .nv = @intCast(wv.n),
                .ldyq = @intCast(ldyq),
                .ldyk = @intCast(ldyk),
                .ldyv = @intCast(ldyv),
                .gq = wq.global,
                .gk = wk.global,
                .gv = wv.global,
            }, 10);
            const gx: usize = if (pipe_idx >= 2) (wq.n + wk.n + wv.n) / 64 else (wq.n + wk.n + wv.n) / 16;
            const gy: usize = if (pipe_idx == 4) (rows + 63) / 64 else if (pipe_idx == 3) (rows + 31) / 32 else 1;
            const thr: usize = if (pipe_idx == 4) 256 else 128;
            e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(thr, 1, 1));
            return;
        }
    };
    fp4Project(d, e, wq, in, out_q, rows, ldyq);
    fp4Project(d, e, wk, in, out_k, rows, ldyk);
    fp4Project(d, e, wv, in, out_v, rows, ldyv);
}

pub fn rmsnormCompact(d: *const Drafter, e: mtl.ComputeEncoder, resid: B, delta: B, weight: ck.Tensor, out: B, rows: usize, add: bool, compact_blk: u32) void {
    e.setPipeline(d.pipe(.rmsnorm));
    e.setBuffer(resid.buf, resid.off, 0);
    e.setBuffer(delta.buf, delta.off, 1);
    e.setBuffer(weight.buffer, weight.offset, 2);
    e.setValue(NormArgs{
        .rows = @intCast(rows),
        .width = d.config.hidden,
        .add = @intFromBool(add),
        .eps = d.config.eps,
        .compact_blk = compact_blk,
    }, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setBuffer(d.s.y_sk4, 0, 5);
    const h_dim: usize = d.config.hidden;
    const nthr: usize = if (h_dim % 128 == 0 and h_dim <= 4096) h_dim / 4 else 256;
    const out_rows: usize = if (compact_blk > 0) (rows / compact_blk) * (compact_blk - 1) else rows;
    e.dispatchGroups(mtl.Size.of(out_rows, 1, 1), mtl.Size.of(nthr, 1, 1));
}

pub fn rmsnorm(d: *const Drafter, e: mtl.ComputeEncoder, resid: B, delta: B, weight: ck.Tensor, out: B, rows: usize, add: bool) void {
    rmsnormCompact(d, e, resid, delta, weight, out, rows, add, 0);
}

pub fn rmsnormSkCompact(d: *const Drafter, e: mtl.ComputeEncoder, resid: B, weight: ck.Tensor, out: B, rows: usize, global: f32, sk: u32, add_mode: u32, compact_blk: u32) void {
    e.setPipeline(d.pipe(.rmsnorm));
    e.setBuffer(resid.buf, resid.off, 0);
    e.setBuffer(d.s.y, 0, 1);
    e.setBuffer(weight.buffer, weight.offset, 2);
    e.setValue(NormArgs{
        .rows = @intCast(rows),
        .width = d.config.hidden,
        .add = add_mode,
        .eps = d.config.eps,
        .global = global,
        .sk = sk,
        .compact_blk = compact_blk,
    }, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setBuffer(d.s.y_sk4, 0, 5);
    const h_dim: usize = d.config.hidden;
    const nthr: usize = if (h_dim % 128 == 0 and h_dim <= 4096) h_dim / 4 else 256;
    const out_rows: usize = if (compact_blk > 0) (rows / compact_blk) * (compact_blk - 1) else rows;
    e.dispatchGroups(mtl.Size.of(out_rows, 1, 1), mtl.Size.of(nthr, 1, 1));
}

pub fn rmsnormSk(d: *const Drafter, e: mtl.ComputeEncoder, resid: B, weight: ck.Tensor, out: B, rows: usize, global: f32, sk: u32, add_mode: u32) void {
    rmsnormSkCompact(d, e, resid, weight, out, rows, global, sk, add_mode, 0);
}

pub fn canSk4Fp4(d: *const Drafter, w: dc.Fp4Linear, rows: usize) bool {
    if (d.config.hidden % 128 != 0 or d.config.hidden > 4096) return false;
    if (d.nvfp4_nax != null) {
        const max_batch: usize = d.hold_batch * @as(usize, d.config.block);
        return rows <= max_batch and canNaxFp4(w) and w.k % 256 == 0;
    }
    if (d.nvfp4_m3 != null) {
        return rows <= 16 and canM3Fp4(w) and w.k % 128 == 0;
    }
    return false;
}

pub fn skCountFor(d: *const Drafter, w: dc.Fp4Linear) u32 {
    if (d.nvfp4_nax != null) return 4;
    if (d.high_core and w.k >= 2048 and w.k % 512 == 0) return 8;
    return 4;
}

pub fn fp4Sk4(d: *const Drafter, e: mtl.ComputeEncoder, w: dc.Fp4Linear, in: B, rows: usize, ldy: usize) u32 {
    const sk = skCountFor(d, w);
    if (d.nvfp4_nax) |*nax| {
        const wide = rows > 16;
        e.setPipeline(if (wide) nax.sk4_pf else nax.sk4_m16);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(w.w.buffer, w.w.offset, 1);
        e.setBuffer(w.scale.buffer, w.scale.offset, 2);
        e.setValue(NaxFp4Args{
            .rows = @intCast(rows),
            .n = @intCast(w.n),
            .k = @intCast(w.k),
            .ldy = @intCast(ldy),
            .global = w.global,
            .sk = sk,
        }, 3);
        e.setBuffer(d.s.y_sk4, 0, 4);
        const row_tiles: usize = if (wide) (rows + 63) / 64 else 1;
        e.dispatchGroups(mtl.Size.of(w.n / 32, row_tiles, sk), mtl.Size.of(128, 1, 1));
        return sk;
    }
    const m3 = &d.nvfp4_m3.?;
    e.setPipeline(m3.sk4[if (rows <= 8) 0 else 1]);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(w.w.buffer, w.w.offset, 1);
    e.setBuffer(w.scale.buffer, w.scale.offset, 2);
    e.setValue(NaxFp4Args{
        .rows = @intCast(rows),
        .n = @intCast(w.n),
        .k = @intCast(w.k),
        .ldy = @intCast(ldy),
        .global = w.global,
        .sk = sk,
    }, 3);
    e.setBuffer(d.s.y_sk4, 0, 4);
    const m3_gx: usize = if (rows <= 8) w.n / 16 else (w.n + 63) / 64;
    e.dispatchGroups(mtl.Size.of(m3_gx, 1, sk), mtl.Size.of(128, 1, 1));
    return sk;
}

pub fn canSkPf32(d: *const Drafter, w: dc.Fp4Linear, rows: usize) bool {
    const max_sk_rows = @min(@as(usize, 256), d.hold_batch * @as(usize, d.config.block));
    return d.high_core and d.nvfp4_m3 != null and rows > 16 and rows <= max_sk_rows and
        d.config.hidden % 128 == 0 and d.config.hidden <= 4096 and canM3Fp4(w) and w.k % 256 == 0;
}

pub fn fp4SkPf32(d: *const Drafter, e: mtl.ComputeEncoder, w: dc.Fp4Linear, in: B, rows: usize, ldy: usize) u32 {
    const sk: u32 = 4;
    const m3 = &d.nvfp4_m3.?;
    const use_pf64 = rows > 32 and w.n % 64 == 0;
    e.setPipeline(if (use_pf64) m3.sk_pf64 else m3.sk_pf32);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(w.w.buffer, w.w.offset, 1);
    e.setBuffer(w.scale.buffer, w.scale.offset, 2);
    e.setValue(NaxFp4Args{
        .rows = @intCast(rows),
        .n = @intCast(w.n),
        .k = @intCast(w.k),
        .ldy = @intCast(ldy),
        .global = w.global,
        .sk = sk,
    }, 3);
    e.setBuffer(d.s.y_sk4, 0, 4);
    const gx: usize = (w.n + 63) / 64;
    const gy: usize = if (use_pf64) (rows + 63) / 64 else (rows + 31) / 32;
    const thr: usize = if (use_pf64) 256 else 128;
    e.dispatchGroups(mtl.Size.of(gx, gy, sk), mtl.Size.of(thr, 1, 1));
    return sk;
}
