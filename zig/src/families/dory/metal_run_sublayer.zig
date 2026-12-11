//! Glue row ops, attention sublayer, and MLP sublayer encoders for Dory Metal forward.
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../core/exl3_projection.zig");
const model = @import("metal_model.zig");
const wts = @import("metal_weights.zig");
const st = @import("metal_state.zig");
const rt = @import("metal_run_types.zig");
const exl3_ops = @import("metal_run_exl3.zig");
const attn_batch = @import("metal_run_attn_batch.zig");
const attn_ops = @import("metal_run_attn.zig");

const B = rt.B;
const b = rt.b;
const bo = rt.bo;
const eps = rt.eps;
const Enc = rt.Enc;
const Segment = rt.Segment;
const InlineTap = rt.InlineTap;
const DoryArgs = rt.DoryArgs;
const Exl3QkvgArgs = rt.Exl3QkvgArgs;
const Exl3GuArgs = rt.Exl3GuArgs;
const Exl3M3GuArgs = rt.Exl3M3GuArgs;
const Exl3M3QkvgArgs = rt.Exl3M3QkvgArgs;
const attnFusedKind = rt.attnFusedKind;
const mlpFusedKind = rt.mlpFusedKind;
const exl3NaxEligible = rt.exl3NaxEligible;
const exl3M3Eligible = rt.exl3M3Eligible;
const chunkThreads = rt.chunkThreads;

pub fn copyBf16(x: Enc, src: B, dst: B, rows: usize, width: usize) void {
    const e = x.e;
    e.setPipeline(x.m.pipe(.copy_bf16));
    e.setBuffer(src.buf, src.off, 0);
    e.setValue(DoryArgs{ .rows = @intCast(rows), .width = @intCast(width) }, 1);
    e.setBuffer(dst.buf, dst.off, 2);
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(@min(width, 256), 1, 1));
}

pub fn spliceEmbedsBf16(x: Enc, src: B, mask: ?B, dst: B, rows: usize, width: usize) void {
    const e = x.e;
    const mk = mask orelse src;
    e.setPipeline(x.m.pipe(.splice_embeds_bf16));
    e.setBuffer(src.buf, src.off, 0);
    e.setBuffer(mk.buf, mk.off, 1);
    e.setValue(DoryArgs{
        .rows = @intCast(rows),
        .width = @intCast(width),
        .extra = @intFromBool(mask != null),
    }, 2);
    e.setBuffer(dst.buf, dst.off, 3);
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(@min(width, 256), 1, 1));
}

pub fn tapBf16(x: Enc, src: B, dst: B, rows: usize, width: usize, num_taps: usize, tap_idx: usize) void {
    const e = x.e;
    e.setPipeline(x.m.pipe(.tap_bf16));
    e.setBuffer(src.buf, src.off, 0);
    e.setValue(DoryArgs{
        .rows = @intCast(rows),
        .width = @intCast(width),
        .extra = @intCast(num_taps),
        .stride = @intCast(tap_idx),
    }, 1);
    e.setBuffer(dst.buf, dst.off, 2);
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(@min(width, 256), 1, 1));
}

pub fn l2Rows(x: Enc, src: B, add: ?B, dst: B, rows: usize, width: usize) void {
    const e = x.e;
    const r = add orelse src;
    e.setPipeline(x.m.pipe(.l2_rows));
    e.setBuffer(src.buf, src.off, 0);
    e.setBuffer(r.buf, r.off, 1);
    e.setValue(DoryArgs{
        .rows = @intCast(rows),
        .width = @intCast(width),
        .extra = @intFromBool(add != null),
        .eps = eps,
    }, 2);
    e.setBuffer(dst.buf, dst.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn slerpRows(x: Enc, res: B, out: B, alpha: B, dst: B, rows: usize, width: usize, scale: f32) void {
    const e = x.e;
    e.setPipeline(x.m.pipe(.slerp_rows));
    e.setBuffer(res.buf, res.off, 0);
    e.setBuffer(out.buf, out.off, 1);
    e.setBuffer(alpha.buf, alpha.off, 2);
    e.setValue(DoryArgs{
        .rows = @intCast(rows),
        .width = @intCast(width),
        .scale = scale,
        .eps = eps,
    }, 3);
    e.setBuffer(dst.buf, dst.off, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(chunkThreads(width, 4096), 1, 1));
}

pub fn attentionAndSlerp(
    x: Enc,
    segments: []const Segment,
    a: wts.Attn,
    cache_idx: usize,
    full: bool,
    h: B,
    h2: B,
    n_rows: usize,
    pre_rotated: bool,
    next_suh: ?exl3.View,
    alpha_scale: f32,
    inline_tap: ?InlineTap,
    tap_done: *bool,
) !bool {
    const c = x.m.config;
    const s = x.s;
    const e = x.e;
    const d = c.hidden;
    const qd = c.qDim();
    const inv_buf = x.m.inv[@intFromBool(full)];

    const fused_kind = attnFusedKind(x.m, a);

    if (fused_kind != .none) {
        const q = a.q.exl3;
        const k = a.k.exl3;
        const v = a.v.exl3;
        const g = a.g.exl3;
        const o = a.o.exl3;
        const buf = s.exl3 orelse return error.MissingExl3Scratch;
        const sk_qkvg: u32 = if (fused_kind == .m3) exl3_ops.exl3M3InSk(&x.m.exl3_m3.?, q.k, n_rows) else 1;
        // Place off_g FIRST so off_q/k/v become dead right after rot_qk_rope_l2, freeing >2x EXL3 scratch for.
        const off_g = try exl3.rotatedBytes(@max(q.k, q.n), n_rows);
        const off_q = off_g + @as(usize, sk_qkvg) * n_rows * g.n * 4;
        const off_k = off_q + @as(usize, sk_qkvg) * n_rows * q.n * 4;
        const off_v = off_k + @as(usize, sk_qkvg) * n_rows * k.n * 4;
        const total_n = q.n + k.n + v.n + g.n;

        if (fused_kind == .nax) {
            const en = &x.m.exl3_nax.?;
            if (!pre_rotated) exl3_ops.exl3NaxRotIn(x, en, q.suh, h, buf, q.k, n_rows);

            const bnd = model.Exl3NaxPipes.band(n_rows);
            const gy: usize = if (bnd == 6) (n_rows + 31) / 32 else 1;
            const uniform_qkvg = q.width.halves == k.width.halves and
                q.width.halves == v.width.halves and
                q.width.halves == g.width.halves and
                q.nStride() == k.nStride() and
                q.nStride() == v.nStride() and
                q.nStride() == g.nStride();
            if (exl3_ops.deqGemmEligible(q, x.s.rows, n_rows) and exl3_ops.deqGemmEligible(k, x.s.rows, n_rows) and
                exl3_ops.deqGemmEligible(v, x.s.rows, n_rows) and exl3_ops.deqGemmEligible(g, x.s.rows, n_rows))
            {
                const deq_off = off_v + n_rows * v.n * 4;
                try exl3_ops.exl3NaxDeqGemm(x, en, q, b(buf), bo(buf, off_q), bo(buf, deq_off), n_rows);
                try exl3_ops.exl3NaxDeqGemm(x, en, k, b(buf), bo(buf, off_k), bo(buf, deq_off), n_rows);
                try exl3_ops.exl3NaxDeqGemm(x, en, v, b(buf), bo(buf, off_v), bo(buf, deq_off), n_rows);
                try exl3_ops.exl3NaxDeqGemm(x, en, g, b(buf), bo(buf, off_g), bo(buf, deq_off), n_rows);
            } else if (uniform_qkvg) {
                const ki = model.Exl3NaxPipes.bitsIndex(q.width.halves).?;
                e.setPipeline(en.qkvg[ki][bnd]);
                e.setBuffer(buf, 0, 0);
                e.setBuffer(q.trellis.buffer, q.trellis.offset, 1);
                e.setBuffer(k.trellis.buffer, k.trellis.offset, 2);
                e.setBuffer(v.trellis.buffer, v.trellis.offset, 3);
                e.setBuffer(g.trellis.buffer, g.trellis.offset, 4);
                e.setBuffer(buf, off_q, 5);
                e.setBuffer(buf, off_k, 6);
                e.setBuffer(buf, off_v, 7);
                e.setBuffer(buf, off_g, 8);
                e.setValue(Exl3QkvgArgs{
                    .rows = @intCast(n_rows),
                    .k = @intCast(q.k),
                    .nq = @intCast(q.n),
                    .nk = @intCast(k.n),
                    .nv = @intCast(v.n),
                    .ng = @intCast(g.n),
                    .ksq = @intCast(try q.kStride()),
                    .ksk = @intCast(try k.kStride()),
                    .ksv = @intCast(try v.kStride()),
                    .ksg = @intCast(try g.kStride()),
                    .ns = @intCast(q.nStride()),
                }, 9);
                e.dispatchGroups(mtl.Size.of(total_n / 32, gy, 1), mtl.Size.of(256, 1, 1));
                x.barrier();
            } else {
                try exl3_ops.exl3NaxSingleSums(x, en, q, b(buf), bo(buf, off_q), n_rows);
                try exl3_ops.exl3NaxSingleSums(x, en, k, b(buf), bo(buf, off_k), n_rows);
                try exl3_ops.exl3NaxSingleSums(x, en, v, b(buf), bo(buf, off_v), n_rows);
                try exl3_ops.exl3NaxSingleSums(x, en, g, b(buf), bo(buf, off_g), n_rows);
                x.barrier();
            }
        } else {
            const em = &x.m.exl3_m3.?;
            if (!pre_rotated) exl3_ops.exl3M3RotIn(x, em, q.suh, h, buf, q.k, n_rows);
            const same = q.width.halves == k.width.halves and q.width.halves == v.width.halves and q.width.halves == g.width.halves and
                q.codebook == k.codebook and q.codebook == v.codebook and q.codebook == g.codebook;
            const fam = if (same) em.familyFor(q.width.halves, q.codebook) else &em.gen;
            const bnd = em.band(n_rows);
            const mv_pipe = exl3_ops.exl3M3MvPipe(fam, n_rows, q.k, q.width.halves, if (sk_qkvg > 1) 5 else 3);
            const grid = exl3_ops.exl3M3Grid(em, bnd, mv_pipe != null, total_n, n_rows);
            const sk_bits: u32 = sk_qkvg << 16;
            const pipe_qkvg = mv_pipe orelse (if (sk_qkvg > 1) fam.sk_qkvg[bnd] else fam.qkvg[bnd]);
            e.setPipeline(pipe_qkvg);
            e.setBuffer(buf, 0, 0);
            e.setBuffer(q.trellis.buffer, q.trellis.offset, 1);
            e.setBuffer(k.trellis.buffer, k.trellis.offset, 2);
            e.setBuffer(v.trellis.buffer, v.trellis.offset, 3);
            e.setBuffer(g.trellis.buffer, g.trellis.offset, 4);
            e.setBuffer(buf, off_q, 5);
            e.setBuffer(buf, off_k, 6);
            e.setBuffer(buf, off_v, 7);
            e.setBuffer(buf, off_g, 8);
            e.setValue(Exl3M3QkvgArgs{
                .rows = @intCast(n_rows),
                .k = @intCast(q.k),
                .nq = @intCast(q.n),
                .nk = @intCast(k.n),
                .nv = @intCast(v.n),
                .ng = @intCast(g.n),
                .meta_q = exl3_ops.exl3M3Meta(q) | sk_bits,
                .meta_k = exl3_ops.exl3M3Meta(k) | sk_bits,
                .meta_v = exl3_ops.exl3M3Meta(v) | sk_bits,
                .meta_g = exl3_ops.exl3M3Meta(g) | sk_bits,
                .ksq = @intCast(try q.kStride()),
                .ksk = @intCast(try k.kStride()),
                .ksv = @intCast(try v.kStride()),
                .ksg = @intCast(try g.kStride()),
                .nsq = @intCast(q.nStride()),
                .nsk = @intCast(k.nStride()),
                .nsv = @intCast(v.nStride()),
                .nsg = @intCast(g.nStride()),
            }, 9);
            e.setBuffer(em.lut, 0, 10);
            e.dispatchGroups(mtl.Size.of(grid.gx, grid.gy, sk_qkvg), mtl.Size.of(grid.thr, 1, 1));
            x.barrier();
        }

        const live_end = off_q;
        if (fused_kind == .m3 and try attn_batch.tryFusedExl3AttnGate(x, segments, cache_idx, full, a, buf, off_q, off_k, off_v, off_g, sk_qkvg, n_rows)) {
            // Multi-row single-block rot_qk + fused attn+rot_gate.
        } else {
            const attn_out = try attn_ops.attendSegments(x, segments, cache_idx, full, inv_buf, a, .{ .buf = buf, .off_q = off_q, .off_k = off_k, .off_v = off_v, .off_g = off_g, .sk = sk_qkvg, .plane_rows = n_rows, .live_end = live_end });

            const g_chunks = qd / 128;
            if (attn_out == .rot_done) {
                // Fused merge_gate_l2_rot already wrote rotated o_proj input into buf[0..].
            } else if (attn_out == .gated_done) {
                e.setPipeline(x.m.pipe(.exl3_rot_gate_l2_rot));
                e.setBuffer(buf, off_q, 0);
                e.setBuffer(s.att, 0, 1);
                e.setBuffer(o.suh.buffer, o.suh.offset, 2);
                e.setValue(DoryArgs{ .rows = @intCast(n_rows), .width = @intCast(qd), .extra = @intCast(c.heads), .eps = eps }, 3);
                e.setBuffer(buf, 0, 4);
                e.dispatchGroups(mtl.Size.of(g_chunks, n_rows, 1), mtl.Size.of(32, 1, 1));
                x.barrier();
            } else if (fused_kind == .nax and sk_qkvg == 1 and n_rows <= 8 and (qd % 128 == 0) and g_chunks <= 32 and n_rows * g_chunks <= s.part_slots * c.heads) {
                const ga = DoryArgs{ .rows = @intCast(n_rows), .width = @intCast(qd), .eps = eps };
                e.setPipeline(x.m.pipe(.exl3_rot_gate_p1));
                e.setBuffer(s.att, 0, 0);
                e.setBuffer(buf, off_g, 1);
                e.setBuffer(g.svh.buffer, g.svh.offset, 2);
                e.setBuffer(a.sg, 0, 3);
                e.setValue(ga, 4);
                e.setBuffer(buf, 0, 5);
                e.setBuffer(s.pm, 0, 6);
                e.dispatchGroups(mtl.Size.of(g_chunks, n_rows, 1), mtl.Size.of(32, 1, 1));
                x.barrier();
                e.setPipeline(x.m.pipe(.exl3_rot_gate_p2));
                e.setBuffer(s.pm, 0, 0);
                e.setBuffer(o.suh.buffer, o.suh.offset, 1);
                e.setValue(ga, 2);
                e.setBuffer(buf, 0, 3);
                e.dispatchGroups(mtl.Size.of(g_chunks, n_rows, 1), mtl.Size.of(32, 1, 1));
                x.barrier();
            } else {
                exl3_ops.encodeExl3RotGate(e, x.m, s, buf, off_g, g.svh, a.sg, o.suh, n_rows, qd, sk_qkvg);
                x.barrier();
            }
        }

        if (x.m.exl3_nax) |*en| if (exl3NaxEligible(o)) {
            return exl3_ops.exl3NaxOutAndSlerp(x, en, o, h, bo(a.alpha, a.alpha_off), h2, next_suh, n_rows, alpha_scale, inline_tap, tap_done);
        };
        return exl3_ops.exl3M3OutAndSlerp(x, &x.m.exl3_m3.?, o, h, bo(a.alpha, a.alpha_off), h2, next_suh, n_rows, alpha_scale, inline_tap, tap_done);
    }

    if (a.q == .bf16 and a.k == .bf16 and a.v == .bf16 and a.g == .bf16) {
        exl3_ops.dense(x, a.q.bf16, h, b(s.q), n_rows, a.q.bf16.n);
        exl3_ops.dense(x, a.k.bf16, h, b(s.k), n_rows, a.k.bf16.n);
        exl3_ops.dense(x, a.v.bf16, h, b(s.v), n_rows, a.v.bf16.n);
        exl3_ops.dense(x, a.g.bf16, h, b(s.g), n_rows, a.g.bf16.n);
        x.barrier();
    } else if (a.shared_qkvg_suh and a.q == .exl3 and a.k == .exl3 and a.v == .exl3 and a.g == .exl3) {
        try exl3_ops.exl3RotateGroup(x, a.q.exl3, h, n_rows);
        try exl3_ops.exl3Linear(x, a.q.exl3, h, b(s.q), n_rows, true);
        try exl3_ops.exl3Linear(x, a.k.exl3, h, b(s.k), n_rows, true);
        try exl3_ops.exl3Linear(x, a.v.exl3, h, b(s.v), n_rows, true);
        try exl3_ops.exl3Linear(x, a.g.exl3, h, b(s.g), n_rows, true);
    } else {
        try exl3_ops.linear(x, a.q, h, b(s.q), n_rows);
        try exl3_ops.linear(x, a.k, h, b(s.k), n_rows);
        try exl3_ops.linear(x, a.v, h, b(s.v), n_rows);
        try exl3_ops.linear(x, a.g, h, b(s.g), n_rows);
    }

    _ = try attn_ops.attendSegments(x, segments, cache_idx, full, inv_buf, a, null);

    e.setPipeline(x.m.pipe(.gate_l2));
    e.setBuffer(s.att, 0, 0);
    e.setBuffer(s.g, 0, 1);
    e.setBuffer(a.sg, 0, 2);
    e.setValue(DoryArgs{ .rows = @intCast(n_rows), .width = @intCast(qd), .stride = @intCast(qd), .eps = eps }, 3);
    e.setBuffer(s.gated, 0, 4);
    e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(chunkThreads(qd, 4096), 1, 1));
    x.barrier();

    if (a.o == .exl3 and d <= 4096) {
        if (x.m.exl3_nax) |*en| if (exl3NaxEligible(a.o.exl3)) {
            const buf = s.exl3 orelse return error.MissingExl3Scratch;
            exl3_ops.exl3NaxRotIn(x, en, a.o.exl3.suh, b(s.gated), buf, a.o.exl3.k, n_rows);
            return exl3_ops.exl3NaxOutAndSlerp(x, en, a.o.exl3, h, bo(a.alpha, a.alpha_off), h2, next_suh, n_rows, alpha_scale, inline_tap, tap_done);
        };
        if (x.m.exl3_m3) |*em| if (exl3M3Eligible(a.o.exl3)) {
            const buf = s.exl3 orelse return error.MissingExl3Scratch;
            exl3_ops.exl3M3RotIn(x, em, a.o.exl3.suh, b(s.gated), buf, a.o.exl3.k, n_rows);
            return exl3_ops.exl3M3OutAndSlerp(x, em, a.o.exl3, h, bo(a.alpha, a.alpha_off), h2, next_suh, n_rows, alpha_scale, inline_tap, tap_done);
        };
    }

    try exl3_ops.linear(x, a.o, b(s.gated), b(s.out), n_rows);
    slerpRows(x, h, b(s.out), bo(a.alpha, a.alpha_off), h2, n_rows, d, alpha_scale);
    x.barrier();
    return false;
}

pub fn mlpAndSlerp(
    x: Enc,
    p: wts.Mlp,
    h: B,
    h2: B,
    n_rows: usize,
    pre_rotated: bool,
    next_suh: ?exl3.View,
    alpha_scale: f32,
    inline_tap: ?InlineTap,
    tap_done: *bool,
) !bool {
    const c = x.m.config;
    const s = x.s;
    const e = x.e;
    const d = c.hidden;
    const inter = c.intermediate;

    const fused_kind = mlpFusedKind(x.m, p);

    if (fused_kind != .none) {
        const g = p.gate.exl3;
        const u = p.up.exl3;
        const dn = p.down.exl3;
        const buf = s.exl3 orelse return error.MissingExl3Scratch;
        const sk_gu: u32 = if (fused_kind == .m3) exl3_ops.exl3M3InSk(&x.m.exl3_m3.?, g.k, n_rows) else 1;
        const off_g = try exl3.rotatedBytes(@max(g.k, g.n), n_rows);
        const off_u = off_g + @as(usize, sk_gu) * n_rows * g.n * 4;
        const total_n = g.n + u.n;

        if (fused_kind == .nax) {
            const en = &x.m.exl3_nax.?;
            if (!pre_rotated) exl3_ops.exl3NaxRotIn(x, en, g.suh, h, buf, g.k, n_rows);

            const bnd = model.Exl3NaxPipes.band(n_rows);
            const gy: usize = if (bnd == 6) (n_rows + 31) / 32 else 1;
            if (exl3_ops.deqGemmEligible(g, x.s.rows, n_rows) and exl3_ops.deqGemmEligible(u, x.s.rows, n_rows)) {
                const deq_off = off_u + n_rows * u.n * 4;
                try exl3_ops.exl3NaxDeqGemm(x, en, g, b(buf), bo(buf, off_g), bo(buf, deq_off), n_rows);
                try exl3_ops.exl3NaxDeqGemm(x, en, u, b(buf), bo(buf, off_u), bo(buf, deq_off), n_rows);
            } else if (g.width.halves == u.width.halves and g.nStride() == u.nStride()) {
                const ki = model.Exl3NaxPipes.bitsIndex(g.width.halves).?;
                e.setPipeline(en.gu[ki][bnd]);
                e.setBuffer(buf, 0, 0);
                e.setBuffer(g.trellis.buffer, g.trellis.offset, 1);
                e.setBuffer(u.trellis.buffer, u.trellis.offset, 2);
                e.setBuffer(buf, off_g, 3);
                e.setBuffer(buf, off_u, 4);
                e.setValue(Exl3GuArgs{
                    .rows = @intCast(n_rows),
                    .k = @intCast(g.k),
                    .ng = @intCast(g.n),
                    .nu = @intCast(u.n),
                    .ksg = @intCast(try g.kStride()),
                    .ksu = @intCast(try u.kStride()),
                    .ns = @intCast(g.nStride()),
                }, 5);
                e.dispatchGroups(mtl.Size.of(total_n / 32, gy, 1), mtl.Size.of(256, 1, 1));
                x.barrier();
            } else {
                try exl3_ops.exl3NaxSingleSums(x, en, g, b(buf), bo(buf, off_g), n_rows);
                try exl3_ops.exl3NaxSingleSums(x, en, u, b(buf), bo(buf, off_u), n_rows);
                x.barrier();
            }
        } else {
            const em = &x.m.exl3_m3.?;
            if (!pre_rotated) exl3_ops.exl3M3RotIn(x, em, g.suh, h, buf, g.k, n_rows);
            const same = g.width.halves == u.width.halves and g.codebook == u.codebook;
            const fam = if (same) em.familyFor(g.width.halves, g.codebook) else &em.gen;
            const bnd = em.band(n_rows);
            const mv_pipe = exl3_ops.exl3M3MvPipe(fam, n_rows, g.k, g.width.halves, if (sk_gu > 1) 4 else 2);
            const grid = exl3_ops.exl3M3Grid(em, bnd, mv_pipe != null, total_n, n_rows);
            const sk_bits: u32 = sk_gu << 16;
            const pipe_gu = mv_pipe orelse (if (sk_gu > 1) fam.sk_gu[bnd] else fam.gu[bnd]);
            e.setPipeline(pipe_gu);
            e.setBuffer(buf, 0, 0);
            e.setBuffer(g.trellis.buffer, g.trellis.offset, 1);
            e.setBuffer(u.trellis.buffer, u.trellis.offset, 2);
            e.setBuffer(buf, off_g, 3);
            e.setBuffer(buf, off_u, 4);
            e.setValue(Exl3M3GuArgs{
                .rows = @intCast(n_rows),
                .k = @intCast(g.k),
                .ng = @intCast(g.n),
                .nu = @intCast(u.n),
                .meta_g = exl3_ops.exl3M3Meta(g) | sk_bits,
                .meta_u = exl3_ops.exl3M3Meta(u) | sk_bits,
                .ksg = @intCast(try g.kStride()),
                .ksu = @intCast(try u.kStride()),
                .nsg = @intCast(g.nStride()),
                .nsu = @intCast(u.nStride()),
            }, 5);
            e.setBuffer(em.lut, 0, 6);
            e.dispatchGroups(mtl.Size.of(grid.gx, grid.gy, sk_gu), mtl.Size.of(grid.thr, 1, 1));
            x.barrier();
        }

        const s_chunks = inter / 128;
        const wide_sw = if (fused_kind == .nax)
            (n_rows <= 2 and (inter % 128 == 0) and n_rows * s_chunks <= s.part_slots * c.heads)
        else
            exl3_ops.useWideSwiglu(x.m.exl3_m3.?.high_core, n_rows);
        const sw_part = if (fused_kind == .nax) s.pm else s.qn;
        exl3_ops.encodeExl3RotSwiglu(e, x.m, sw_part, buf, off_g, off_u, g.svh, u.svh, p.su_g, p.su_u, dn.suh, n_rows, inter, sk_gu, wide_sw, x.concurrent);
        x.barrier();

        if (x.m.exl3_nax) |*en| if (exl3NaxEligible(dn)) {
            return exl3_ops.exl3NaxOutAndSlerp(x, en, dn, h, bo(p.alpha, p.alpha_off), h2, next_suh, n_rows, alpha_scale, inline_tap, tap_done);
        };
        return exl3_ops.exl3M3OutAndSlerp(x, &x.m.exl3_m3.?, dn, h, bo(p.alpha, p.alpha_off), h2, next_suh, n_rows, alpha_scale, inline_tap, tap_done);
    }

    if (p.gate == .bf16 and p.up == .bf16) {
        exl3_ops.dense(x, p.gate.bf16, h, b(s.mg), n_rows, p.gate.bf16.n);
        exl3_ops.dense(x, p.up.bf16, h, b(s.mu), n_rows, p.up.bf16.n);
        x.barrier();
    } else if (p.shared_gu_suh and p.gate == .exl3 and p.up == .exl3) {
        try exl3_ops.exl3RotateGroup(x, p.gate.exl3, h, n_rows);
        try exl3_ops.exl3Linear(x, p.gate.exl3, h, b(s.mg), n_rows, true);
        try exl3_ops.exl3Linear(x, p.up.exl3, h, b(s.mu), n_rows, true);
    } else {
        try exl3_ops.linear(x, p.gate, h, b(s.mg), n_rows);
        try exl3_ops.linear(x, p.up, h, b(s.mu), n_rows);
    }

    e.setPipeline(x.m.pipe(.swiglu_l2));
    e.setBuffer(s.mg, 0, 0);
    e.setBuffer(s.mu, 0, 1);
    e.setBuffer(p.su_g, 0, 2);
    e.setBuffer(p.su_u, 0, 3);
    e.setValue(DoryArgs{
        .rows = @intCast(n_rows),
        .width = @intCast(inter),
        .extra = @intCast(inter),
        .stride = @intCast(inter),
        .eps = eps,
    }, 4);
    e.setBuffer(s.m, 0, 5);
    e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(chunkThreads(inter, 8192), 1, 1));
    x.barrier();

    if (p.down == .exl3 and d <= 4096) {
        if (x.m.exl3_nax) |*en| if (exl3NaxEligible(p.down.exl3)) {
            const buf = s.exl3 orelse return error.MissingExl3Scratch;
            exl3_ops.exl3NaxRotIn(x, en, p.down.exl3.suh, b(s.m), buf, p.down.exl3.k, n_rows);
            return exl3_ops.exl3NaxOutAndSlerp(x, en, p.down.exl3, h, bo(p.alpha, p.alpha_off), h2, next_suh, n_rows, alpha_scale, inline_tap, tap_done);
        };
        if (x.m.exl3_m3) |*em| if (exl3M3Eligible(p.down.exl3)) {
            const buf = s.exl3 orelse return error.MissingExl3Scratch;
            exl3_ops.exl3M3RotIn(x, em, p.down.exl3.suh, b(s.m), buf, p.down.exl3.k, n_rows);
            return exl3_ops.exl3M3OutAndSlerp(x, em, p.down.exl3, h, bo(p.alpha, p.alpha_off), h2, next_suh, n_rows, alpha_scale, inline_tap, tap_done);
        };
    }

    try exl3_ops.linear(x, p.down, b(s.m), b(s.out), n_rows);
    slerpRows(x, h, b(s.out), bo(p.alpha, p.alpha_off), h2, n_rows, d, alpha_scale);
    x.barrier();
    return false;
}
