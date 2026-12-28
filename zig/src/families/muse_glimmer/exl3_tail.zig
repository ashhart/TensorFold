//! Final norm, EXL3 LM head and softcap/argmax of a fused Muse Glimmer pass; verify rows run in 64-row launches.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const proj = cb.exl3_projection;
const nax_mod = cb.exl3_nax;
const store = @import("store.zig");
const weights = @import("weights.zig");
const exl3 = @import("exl3.zig");
const kernels = @import("kernels.zig");
const round = @import("round.zig");
const dflash2 = @import("dflash2.zig");
const exl3_fuse = @import("exl3_fuse.zig");
const exl3_rows = @import("exl3_rows.zig");

const Ref = store.Ref;

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

inline fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// Rows of each fused LM-head launch, or null when the head runs unfused (BF16, biased, or too wide).
pub fn lmhPiece(m: *const weights.Model, scratch_len: usize, lrows: u32, exact_pass: bool) ?u32 {
    if (!exl3_fuse.isNaxNoBias(m.lm_head)) return null;
    return exl3_rows.lmhPiece(m.c.hidden, m.lmHeadStride(), scratch_len, lrows, exact_pass);
}

pub fn encodeTailLogits(m: *const weights.Model, k: *const kernels.Kernels, fp: *const exl3_fuse.Pipelines, ex: *const exl3.Gpu, sc: *const round.Scratch, e: mtl.ComputeEncoder, lrows: u32, fuse_last_to_lmh: bool) void {
    encodeTailLogitsWithDrafter(m, k, fp, ex, sc, e, lrows, null, fuse_last_to_lmh);
}

pub fn encodeTailLogitsWithDrafter(m: *const weights.Model, k: *const kernels.Kernels, fp: *const exl3_fuse.Pipelines, ex: *const exl3.Gpu, sc: *const round.Scratch, e: mtl.ComputeEncoder, lrows: u32, drafter: ?*const dflash2.Drafter, fuse_last_to_lmh: bool) void {
    const rows = sc.rows;
    const mrows_ref = if (sc.is_tree) sc.ref("tree_meta") else sc.ref("mrows");
    if (lrows == 0) {
        if (drafter) |dr| dr.encodeContextUpdate(k, e, mrows_ref, rows, sc.is_tree);
        return;
    }
    const c = m.c;
    const H = c.hidden;
    const np = &ex.nax.?;
    const scratch = ex.scratch;
    const rstd_ref = Ref{ .buf = scratch, .off = scratch.length() - align256(@as(usize, lrows) * 4) };
    const exact_pass = exl3_rows.exact(sc.single_slot, lrows);
    const lstride = sc.logits_stride;
    if (lmhPiece(m, scratch.length(), lrows, exact_pass)) |cap| {
        const lmh_em = m.lm_head.exl3;
        const lmh_rot = proj.View{ .buffer = scratch, .offset = 0 };
        const lmh_sums = proj.View{ .buffer = scratch, .offset = align256(@as(usize, lrows) * H * 2) };
        if (!fuse_last_to_lmh) {
            const first_row: usize = rows - lrows;
            const h_tail = sc.ref("h").at(first_row * H * 2);
            const lmh_m = [1]proj.Matrix{lmh_em.mat};
            const rots = [1]proj.View{lmh_rot};
            if (H <= 8192) {
                fp.rotOutPostNormRotIn(e, h_tail, lmh_sums, null, m.final_norm, m.final_norm, h_tail, &lmh_m, &rots, lrows, H, false, 0, 0xffffffff, c.post_norm_eps, c.rms_norm_eps);
            } else {
                fp.postNormRstd(e, h_tail, sc.ref("o"), m.final_norm, rstd_ref, lrows, H, false, true, c.post_norm_eps, c.rms_norm_eps);
                sync(e);
                fp.normRotInBlk(e, h_tail, m.final_norm, rstd_ref, &lmh_m, &rots, lrows, H, false);
            }
            sync(e);
        }
        // One launch's sums at a time: a verify pass launches only m8..m64, so each row keeps its solo bits.
        const nr = lmh_em.nax.?;
        var done: u32 = 0;
        while (done < lrows) {
            const n = exl3_rows.take(lrows, done, cap);
            const rv = proj.View{ .buffer = scratch, .offset = @as(usize, done) * H * 2 };
            np.encodeMatmulPrefill(e, lmh_em.mat, nr.kind, nr.buf, nr.offset, rv, lmh_sums, n, .seq_128x64) catch unreachable;
            if (done == 0) if (drafter) |dr| dr.encodeContextFc(k, e, rows);
            sync(e);
            const yv = proj.View{ .buffer = sc.ref("logits").buf, .offset = sc.ref("logits").off + @as(usize, done) * lstride * 4 };
            nax_mod.encodeRotateOut(&ex.pipes, e, lmh_em.mat, lmh_sums, yv, .{ .count = n, .x_stride = H, .y_stride = lstride, .output = .f32 }) catch unreachable;
            sync(e);
            done += n;
        }
    } else {
        const first_row: usize = rows - lrows;
        const h_tail = sc.ref("h").at(first_row * H * 2);
        k.rmsNormPlain(e, h_tail, m.final_norm, sc.ref("x"), .{ .D = H, .rows = lrows, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
        sync(e);
        const a = kernels.DenseArgs{ .K = H, .N = m.lmHeadStride(), .rows = lrows, .x_stride = H, .y_stride = lstride };
        ex.encodeLinearRows(k, e, sc.ref("x"), m.lm_head, sc.ref("logits"), true, a, exl3_rows.piece(lrows, exact_pass));
        if (drafter) |dr| dr.encodeContextFc(k, e, rows);
        sync(e);
    }

    if (lstride == c.vocab or lrows == 1) {
        k.softcapArgmax(e, sc.ref("logits"), sc.ref("tokens"), .{ .vocab = c.vocab, .rows = lrows, .out_mult = c.output_multiplier, .softcap = c.final_logit_softcapping });
    } else {
        for (0..lrows) |r| {
            k.softcapArgmax(e, sc.ref("logits").at(r * lstride * 4), sc.ref("tokens").at(r * 4), .{ .vocab = c.vocab, .rows = 1, .out_mult = c.output_multiplier, .softcap = c.final_logit_softcapping });
        }
    }
    if (drafter) |dr| dr.encodeContextKv(k, e, mrows_ref, rows, sc.is_tree);
}
