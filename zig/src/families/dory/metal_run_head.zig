//! Embedding lookup, LM head projections, and GPU sampling encoders for Dory Metal forward.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const exl3 = @import("../../core/exl3_projection.zig");
const model = @import("metal_model.zig");
const st = @import("metal_state.zig");
const rt = @import("metal_run_types.zig");
const exl3_ops = @import("metal_run_exl3.zig");

const Model = rt.Model;
const B = rt.B;
const b = rt.b;
const bo = rt.bo;
const Enc = rt.Enc;
const DoryArgs = rt.DoryArgs;
const EmbedExl3Args = rt.EmbedExl3Args;
const Fp8MatmulArgs = rt.Fp8MatmulArgs;
const Fp8HeadArgs = rt.Fp8HeadArgs;
const Exl3RotInArgs = rt.Exl3RotInArgs;
const SampleSpec = rt.SampleSpec;
const DrawSpec = rt.DrawSpec;
const drawMode = rt.drawMode;
const exl3NaxEligible = rt.exl3NaxEligible;
const exl3M3Eligible = rt.exl3M3Eligible;

pub fn encodeSampleDraws(
    sp: *const model.SamplePipes,
    m: *const Model,
    e: mtl.ComputeEncoder,
    s: *const st.Scratch,
    logits: B,
    out_ids: B,
    draws: []const DrawSpec,
    vocab: u32,
) void {
    const row_bytes = @as(usize, vocab) * 4;
    var row_at: usize = 0;
    var topk_scratch_busy = false;
    while (row_at < draws.len) {
        const mode = drawMode(draws[row_at], vocab);
        var n: usize = 1;
        while (row_at + n < draws.len and n < st.max_batch_rows) {
            if (drawMode(draws[row_at + n], vocab) != mode) break;
            n += 1;
        }
        const row_logits = bo(logits.buf, logits.off + row_at * row_bytes);
        const row_out = bo(out_ids.buf, out_ids.off + row_at * 4);
        if (mode == .greedy) {
            e.setPipeline(m.pipe(.argmax_f32));
            e.setBuffer(row_logits.buf, row_logits.off, 0);
            e.setValue(DoryArgs{ .rows = @intCast(n), .width = vocab }, 1);
            e.setBuffer(row_out.buf, row_out.off, 2);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
        } else {
            var launch: lanes.gpu_rule.Launch(st.max_batch_rows) = .{};
            for (draws[row_at .. row_at + n]) |d| {
                launch.put(d.sampling.?, d.position);
            }
            const padded = launch.padded();
            if (mode == .topk) {
                if (topk_scratch_busy) e.barrier();
                e.setPipeline(sp.slices);
                e.setBuffer(row_logits.buf, row_logits.off, 0);
                e.setBytes(std.mem.sliceAsBytes(launch.cfgs[0 .. 4 * padded]), 3);
                e.setBytes(std.mem.sliceAsBytes(launch.caps[0..padded]), 4);
                e.setValue(vocab, 7);
                e.setBuffer(s.sample_ck.?, 0, 8);
                e.setBuffer(s.sample_ci.?, 0, 9);
                e.dispatchGroups(mtl.Size.of(st.sample_slices, n, 1), mtl.Size.of(512, 1, 1));
                e.barrier();
            } else {
                e.setBuffer(row_logits.buf, row_logits.off, 0);
                e.setBytes(std.mem.sliceAsBytes(launch.cfgs[0 .. 4 * padded]), 3);
                e.setBytes(std.mem.sliceAsBytes(launch.caps[0..padded]), 4);
                e.setValue(vocab, 7);
            }
            e.setPipeline(switch (mode) {
                .topk => sp.topk_rule,
                .rule_1024 => sp.rule_1024,
                .full => sp.full,
                .greedy => unreachable,
            });
            e.setBytes(std.mem.sliceAsBytes(launch.seeds[0 .. 2 * padded]), 1);
            e.setBytes(std.mem.sliceAsBytes(launch.positions[0..padded]), 2);
            e.setBuffer(row_out.buf, row_out.off, 5);
            e.setBuffer(row_out.buf, row_out.off, 6);
            if (mode == .topk) {
                e.setBuffer(s.sample_ck.?, 0, 8);
                e.setBuffer(s.sample_ci.?, 0, 9);
                topk_scratch_busy = true;
            }
            const tg: usize = if (mode == .topk) 64 else 1024;
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(tg, 1, 1));
        }
        row_at += n;
    }
}

/// Options controlling LM head projection, GPU-sourced ids, embeds splice, 2DSD cascade, and GPU argmax / sampled.
pub fn embed(x: Enc, ids: B, dst: B, rows: usize) void {
    const e = x.e;
    const d = x.m.config.hidden;
    switch (x.m.weights.embed) {
        .bf16 => |emb| {
            e.setPipeline(x.m.pipe(.embed_bf16));
            e.setBuffer(ids.buf, ids.off, 0);
            e.setBuffer(emb.buf, emb.off, 1);
            e.setValue(DoryArgs{ .rows = @intCast(rows), .width = @intCast(d) }, 2);
            e.setBuffer(dst.buf, dst.off, 3);
            e.dispatchThreads(mtl.Size.of(d, rows, 1), mtl.Size.of(@min(d, 256), 1, 1));
        },
        .exl3 => |emb| {
            e.setPipeline(x.m.pipe(.embed_exl3));
            e.setBuffer(ids.buf, ids.off, 0);
            e.setBuffer(emb.trellis, emb.trellis_off, 1);
            e.setBuffer(emb.suh, emb.suh_off, 2);
            e.setBuffer(emb.svh, emb.svh_off, 3);
            e.setValue(EmbedExl3Args{
                .rows = @intCast(rows),
                .width = @intCast(d),
                .halves = emb.halves,
                .codebook = emb.codebook,
            }, 4);
            e.setBuffer(dst.buf, dst.off, 5);
            e.dispatchGroups(mtl.Size.of(d / 128, rows, 1), mtl.Size.of(32, 1, 1));
        },
    }
}

pub fn headProj(x: Enc, in: B, out: B, n_rows: usize, exl3_scratch: ?mtl.Buffer) !void {
    switch (x.m.weights.head) {
        .bf16 => |d| exl3_ops.dense(x, d, in, out, n_rows, d.n),
        .exl3 => |eh| {
            const buf = exl3_scratch orelse return error.MissingExl3Scratch;
            const hm = eh.matrix;
            if (n_rows == 1 and hm.width.halves == 10 and hm.codebook == .mcg and
                hm.suh_format == .f16 and hm.svh_format == .f16 and hm.n % 128 == 0 and hm.k % 128 == 0)
            {
                if (x.m.exl3_m3) |*em| if (buf.length() >= hm.k * 2) {
                    const HeadRawArgs = extern struct { n: u32, k: u32, ks: u64, ns: u64 };
                    exl3_ops.exl3M3RotIn(x, em, hm.suh, in, buf, hm.k, 1);
                    const e = x.e;
                    e.setPipeline(em.k5_head_m1_raw);
                    e.setBuffer(buf, 0, 0);
                    e.setBuffer(hm.trellis.buffer, hm.trellis.offset, 1);
                    e.setBuffer(hm.svh.buffer, hm.svh.offset, 2);
                    e.setBuffer(out.buf, out.off, 3);
                    e.setValue(HeadRawArgs{
                        .n = @intCast(hm.n),
                        .k = @intCast(hm.k),
                        .ks = @intCast(try hm.kStride()),
                        .ns = @intCast(hm.nStride()),
                    }, 4);
                    e.setBuffer(em.lut, 0, 5);
                    e.dispatchGroups(mtl.Size.of(hm.n / 128, 1, 1), mtl.Size.of(512, 1, 1));
                    return;
                };
            }
            try exl3_ops.exl3LinearWithBuf(x, buf, hm, in, out, n_rows, false);
        },
        .fp8 => |fh| {
            const fp = x.m.fp8_head orelse return error.UnsupportedDoryMetalQuantization;
            const e = x.e;
            const r: u32 = @intCast(n_rows);
            const n: u32 = @intCast(fh.n);
            const k: u32 = @intCast(fh.k);
            const args: Fp8MatmulArgs = .{
                .rows = r,
                .n = n,
                .k = k,
                .kb = k / 128,
                .row_block = 128,
                .scale_dtype = fh.scale_dtype,
                .x_stride = k,
                .y_stride = n,
            };
            switch (fp) {
                .nax => |nax_pipes| {
                    const band: usize = if (r <= 8) 0 else if (r <= 16) 1 else if (r <= 64) 3 else 4;
                    const row_tile: u32 = ([_]u32{ 8, 16, 16, 64, 64 })[band];
                    const col_tile: u32 = if (band == 4) 64 else 32;
                    const use41 = nax_pipes.gemm_nax41 != null;
                    const thr: usize = if (use41) ([_]usize{ 32, 32, 32, 64, 128 })[band] else ([_]usize{ 96, 96, 96, 128, 128 })[band];
                    e.setPipeline(if (use41) nax_pipes.gemm_nax41.?[band] else nax_pipes.gemm[band]);
                    e.setBuffer(in.buf, in.off, 0);
                    e.setBuffer(fh.w.buffer, fh.w.offset, 1);
                    e.setBuffer(fh.scale.buffer, fh.scale.offset, 2);
                    e.setBuffer(out.buf, out.off, 3);
                    e.setValue(args, 4);
                    e.dispatchGroups(mtl.Size.of((n + col_tile - 1) / col_tile, (r + row_tile - 1) / row_tile, 1), mtl.Size.of(thr, 1, 1));
                },
                .m3 => |pipes| {
                    const idx: usize = if (r <= 8 or fh.w.offset % 4 != 0) 0 else if (r <= 16) 1 else 2;
                    const row_tile: u32 = ([_]u32{ 8, 16, 32 })[idx];
                    const col_tile: u32 = if (idx == 0) 32 else 64;
                    const thr: usize = if (idx == 2) 256 else 128;
                    e.setPipeline(pipes[idx]);
                    e.setBuffer(in.buf, in.off, 0);
                    e.setBuffer(fh.w.buffer, fh.w.offset, 1);
                    e.setBuffer(fh.scale.buffer, fh.scale.offset, 2);
                    e.setBuffer(out.buf, out.off, 3);
                    e.setValue(args, 4);
                    e.dispatchGroups(mtl.Size.of((n + col_tile - 1) / col_tile, (r + row_tile - 1) / row_tile, 1), mtl.Size.of(thr, 1, 1));
                },
            }
        },
    }
}

/// Dispatch `tf_dory_sample_full` directly over private `bf16 raw_logits * f32 logit_eff`.
pub fn encodeSampleFull(
    e: mtl.ComputeEncoder,
    m: *const Model,
    raw_logits: B,
    tok_dst: B,
    rows: usize,
    spec: *const SampleSpec,
) void {
    const SampleArgs = extern struct { vocab: u32, mask_words: u32, pad0: u32 = 0, pad1: u32 = 0 };
    std.debug.assert(spec.seeds.len >= 2 * rows);
    std.debug.assert(spec.positions.len >= rows);
    std.debug.assert(spec.cfgs.len >= 4 * rows);
    std.debug.assert(spec.kcap.len >= rows);
    e.setPipeline(m.pipe(.sample_full));
    e.setBuffer(raw_logits.buf, raw_logits.off, 0);
    e.setBuffer(m.weights.logit_eff, 0, 1);
    e.setBytes(std.mem.sliceAsBytes(spec.seeds[0 .. 2 * rows]), 2);
    e.setBytes(std.mem.sliceAsBytes(spec.positions[0..rows]), 3);
    e.setBytes(std.mem.sliceAsBytes(spec.cfgs[0 .. 4 * rows]), 4);
    e.setBytes(std.mem.sliceAsBytes(spec.kcap[0..rows]), 5);
    e.setBuffer(spec.mask orelse m.weights.logit_eff, 0, 6);
    e.setBuffer(spec.scratch, 0, 7);
    e.setBuffer(tok_dst.buf, tok_dst.off, 8);
    e.setValue(SampleArgs{ .vocab = @intCast(m.config.vocab), .mask_words = spec.mask_words }, 9);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

/// Reuse target Dory embedding lookup (BF16 or EXL3-K4) inside an open compute encoder (for DFlash2 drafter).
pub fn encodeEmbed(e: mtl.ComputeEncoder, m: *const Model, ids: B, dst: B, rows: usize) void {
    const x: Enc = .{ .e = e, .m = m, .s = undefined, .force_decode_attn = false };
    embed(x, ids, dst, rows);
}

/// Reuse target Dory LM head (BF16, 128x128 Block-FP8, or EXL3 K3/K4/K5 with folded svh_eff) + optional argmax.
pub fn encodeHeadLogits(
    e: mtl.ComputeEncoder,
    m: *const Model,
    in: B,
    raw_logits: B,
    logits_dst: ?B,
    argmax_dst: ?B,
    rows: usize,
    concurrent: bool,
    exl3_rot: ?B,
    exl3_sums: ?B,
) !void {
    const c = m.config;
    const x: Enc = .{ .e = e, .m = m, .s = undefined, .force_decode_attn = false, .concurrent = concurrent };

    // Fused pre-M5 skip_logits + argmax paths eliminate full [rows, vocab] BF16 DRAM write+read round-trips.
    if (logits_dst == null) {
        if (argmax_dst) |dst| {
            const ReduceArgs = extern struct { rows: u32, count: u32 };
            switch (m.weights.head) {
                .fp8 => |fh| if (m.fp8_head) |fp| switch (fp) {
                    .m3 => |pipes| if (fh.k % 128 == 0 and fh.n >= 64 and fh.w.offset % 4 == 0) {
                        const r: u32 = @intCast(rows);
                        const n: u32 = @intCast(fh.n);
                        const k: u32 = @intCast(fh.k);
                        const args: Fp8MatmulArgs = .{
                            .rows = r,
                            .n = n,
                            .k = k,
                            .kb = k / 128,
                            .row_block = 128,
                            .scale_dtype = fh.scale_dtype,
                            .x_stride = k,
                            .y_stride = n,
                        };
                        const n_tgs: u32 = if (r == 1) (n + 31) / 32 else (n + 63) / 64;
                        const gy: u32 = if (r <= 16) 1 else if (r <= 32) (r + 31) / 32 else (r + 63) / 64;
                        const thr: usize = if (r > 16) 256 else 128;
                        e.setPipeline(pipes[if (r == 1) 3 else if (r <= 16) 4 else if (r <= 32) 5 else 6]);
                        e.setBuffer(in.buf, in.off, 0);
                        e.setBuffer(fh.w.buffer, fh.w.offset, 1);
                        e.setBuffer(fh.scale.buffer, fh.scale.offset, 2);
                        e.setBuffer(m.weights.logit_eff, 0, 3);
                        e.setBuffer(raw_logits.buf, raw_logits.off, 4);
                        e.setValue(args, 5);
                        e.dispatchGroups(mtl.Size.of(n_tgs, gy, 1), mtl.Size.of(thr, 1, 1));
                        x.barrier();
                        e.setPipeline(pipes[7]);
                        e.setBuffer(raw_logits.buf, raw_logits.off, 0);
                        e.setBuffer(dst.buf, dst.off, 1);
                        e.setValue(ReduceArgs{ .rows = r, .count = n_tgs }, 2);
                        e.dispatchGroups(mtl.Size.of(r, 1, 1), mtl.Size.of(256, 1, 1));
                        return;
                    },
                    .nax => {},
                },
                .exl3 => |eh| {
                    const hm = eh.matrix;
                    if ((m.exl3_nax == null or !exl3NaxEligible(hm)) and hm.width.halves == 10 and hm.codebook == .mcg and hm.suh_format == .f16 and hm.svh_format == .f16 and hm.n % 128 == 0 and hm.k % 128 == 0) {
                        if (m.exl3_m3) |*em| if (exl3_rot) |rot| if (rot.off == 0 and rot.buf.length() >= rows * hm.k * 2) {
                            const buf = rot.buf;
                            const r: u32 = @intCast(rows);
                            const n_tgs: u32 = @intCast(hm.n / 128);
                            exl3_ops.exl3M3RotIn(x, em, hm.suh, in, buf, hm.k, rows);
                            if (rows == 1) {
                                const HeadArgmaxArgs = extern struct { n: u32, k: u32, ks: u64, ns: u64 };
                                e.setPipeline(em.k5_head_m1_argmax);
                                e.setBuffer(buf, 0, 0);
                                e.setBuffer(hm.trellis.buffer, hm.trellis.offset, 1);
                                e.setBuffer(hm.svh.buffer, hm.svh.offset, 2);
                                e.setBuffer(m.weights.logit_eff, 0, 3);
                                e.setBuffer(raw_logits.buf, raw_logits.off, 4);
                                e.setValue(HeadArgmaxArgs{
                                    .n = @intCast(hm.n),
                                    .k = @intCast(hm.k),
                                    .ks = @intCast(try hm.kStride()),
                                    .ns = @intCast(hm.nStride()),
                                }, 5);
                                e.setBuffer(em.lut, 0, 6);
                                e.dispatchGroups(mtl.Size.of(n_tgs, 1, 1), mtl.Size.of(512, 1, 1));
                            } else {
                                const HeadM16Args = extern struct { rows: u32, n: u32, k: u32, pad: u32 = 0, ks: u64, ns: u64 };
                                e.setPipeline(em.k5_head_m16_argmax);
                                e.setBuffer(buf, 0, 0);
                                e.setBuffer(hm.trellis.buffer, hm.trellis.offset, 1);
                                e.setBuffer(hm.svh.buffer, hm.svh.offset, 2);
                                e.setBuffer(m.weights.logit_eff, 0, 3);
                                e.setBuffer(raw_logits.buf, raw_logits.off, 4);
                                e.setValue(HeadM16Args{
                                    .rows = r,
                                    .n = @intCast(hm.n),
                                    .k = @intCast(hm.k),
                                    .ks = @intCast(try hm.kStride()),
                                    .ns = @intCast(hm.nStride()),
                                }, 5);
                                e.setBuffer(em.lut, 0, 6);
                                e.dispatchGroups(mtl.Size.of(n_tgs, (rows + 15) / 16, 1), mtl.Size.of(256, 1, 1));
                            }
                            x.barrier();
                            e.setPipeline(em.argmax_reduce);
                            e.setBuffer(raw_logits.buf, raw_logits.off, 0);
                            e.setBuffer(dst.buf, dst.off, 1);
                            e.setValue(ReduceArgs{ .rows = r, .count = n_tgs }, 2);
                            e.dispatchGroups(mtl.Size.of(r, 1, 1), mtl.Size.of(256, 1, 1));
                            return;
                        };
                    }
                },
                .bf16 => {},
            }
        }
    }

    if (m.weights.head == .exl3) {
        const eh = m.weights.head.exl3;
        if (m.exl3_nax != null and exl3NaxEligible(eh.matrix)) {
            const en = &m.exl3_nax.?;
            const rot = exl3_rot orelse return error.MissingExl3Scratch;
            const sums_base = logits_dst orelse (exl3_sums orelse raw_logits);
            const rot_cap = (rot.buf.length() - rot.off) / (eh.matrix.k * 2);
            const sums_cap = (sums_base.buf.length() - sums_base.off) / (c.vocab * 4);
            const chunk_max = @min(rows, @min(rot_cap, sums_cap));
            if (chunk_max == 0) return error.MissingExl3Scratch;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += chunk_max) {
                const nr = @min(chunk_max, rows - r0);
                const in_c = bo(in.buf, in.off + r0 * c.hidden * 2);
                const sums_c = if (logits_dst != null) bo(sums_base.buf, sums_base.off + r0 * c.vocab * 4) else sums_base;

                e.setPipeline(en.rot_in);
                e.setBuffer(in_c.buf, in_c.off, 0);
                e.setBuffer(eh.matrix.suh.buffer, eh.matrix.suh.offset, 1);
                e.setBuffer(rot.buf, rot.off, 2);
                e.setValue(Exl3RotInArgs{ .rows = @intCast(nr), .k = @intCast(eh.matrix.k) }, 3);
                e.dispatchGroups(mtl.Size.of(eh.matrix.k / 128, nr, 1), mtl.Size.of(32, 1, 1));
                x.barrier();

                try exl3_ops.exl3NaxSingleSums(x, en, eh.matrix, rot, sums_c, nr);
                x.barrier();

                if (logits_dst == null) {
                    if (argmax_dst) |dst| {
                        e.setPipeline(m.pipe(.exl3_head_rot_argmax));
                        e.setBuffer(sums_c.buf, sums_c.off, 0);
                        e.setBuffer(eh.svh_eff, 0, 1);
                        e.setValue(DoryArgs{ .rows = @intCast(nr), .width = @intCast(c.vocab) }, 2);
                        e.setBuffer(dst.buf, dst.off + r0 * 4, 3);
                        e.dispatchGroups(mtl.Size.of(nr, 1, 1), mtl.Size.of(1024, 1, 1));
                    }
                } else {
                    e.setPipeline(m.pipe(.exl3_head_rot_f32));
                    e.setBuffer(sums_c.buf, sums_c.off, 0);
                    e.setBuffer(eh.svh_eff, 0, 1);
                    e.setValue(DoryArgs{ .rows = @intCast(nr), .width = @intCast(c.vocab) }, 2);
                    e.setBuffer(sums_c.buf, sums_c.off, 3);
                    e.dispatchGroups(mtl.Size.of(c.vocab / 128, nr, 1), mtl.Size.of(32, 1, 1));
                    if (argmax_dst) |dst| {
                        x.barrier();
                        e.setPipeline(m.pipe(.argmax_f32));
                        e.setBuffer(sums_c.buf, sums_c.off, 0);
                        e.setValue(DoryArgs{ .rows = @intCast(nr), .width = @intCast(c.vocab) }, 1);
                        e.setBuffer(dst.buf, dst.off + r0 * 4, 2);
                        e.dispatchGroups(mtl.Size.of(nr, 1, 1), mtl.Size.of(1024, 1, 1));
                    }
                }
                if (r0 + nr < rows) x.barrier();
            }
            return;
        }
        const rot = exl3_rot orelse return error.MissingExl3Scratch;
        if (rows == 1 and eh.matrix.width.halves == 10 and eh.matrix.codebook == .mcg and
            eh.matrix.suh_format == .f16 and eh.matrix.svh_format == .f16 and eh.matrix.n % 128 == 0 and eh.matrix.k % 128 == 0 and rot.off == 0)
        {
            if (m.exl3_m3) |*em| if (rot.buf.length() >= eh.matrix.k * 2) {
                const HeadRawArgs = extern struct { n: u32, k: u32, ks: u64, ns: u64 };
                exl3_ops.exl3M3RotIn(x, em, eh.matrix.suh, in, rot.buf, eh.matrix.k, 1);
                e.setPipeline(em.k5_head_m1_raw);
                e.setBuffer(rot.buf, 0, 0);
                e.setBuffer(eh.matrix.trellis.buffer, eh.matrix.trellis.offset, 1);
                e.setBuffer(eh.matrix.svh.buffer, eh.matrix.svh.offset, 2);
                e.setBuffer(raw_logits.buf, raw_logits.off, 3);
                e.setValue(HeadRawArgs{
                    .n = @intCast(eh.matrix.n),
                    .k = @intCast(eh.matrix.k),
                    .ks = @intCast(try eh.matrix.kStride()),
                    .ns = @intCast(eh.matrix.nStride()),
                }, 4);
                e.setBuffer(em.lut, 0, 5);
                e.dispatchGroups(mtl.Size.of(eh.matrix.n / 128, 1, 1), mtl.Size.of(512, 1, 1));
                x.barrier();
                // Fall through to optional scale_logits / argmax below.
            };
        }
        const used_m1_raw = rows == 1 and eh.matrix.width.halves == 10 and eh.matrix.codebook == .mcg and
            eh.matrix.suh_format == .f16 and eh.matrix.svh_format == .f16 and eh.matrix.n % 128 == 0 and eh.matrix.k % 128 == 0 and
            rot.off == 0 and m.exl3_m3 != null and rot.buf.length() >= eh.matrix.k * 2;
        if (!used_m1_raw) {
            const chunk_max: usize = @min(rows, st.window_rows);
            var r0: usize = 0;
            while (r0 < rows) : (r0 += chunk_max) {
                const nr = @min(chunk_max, rows - r0);
                if (m.exl3_m3) |*em| if (exl3M3Eligible(eh.matrix) and rot.off == 0) {
                    try exl3_ops.exl3M3SingleWithBuf(x, em, rot.buf, eh.matrix, bo(in.buf, in.off + r0 * c.hidden * 2), bo(raw_logits.buf, raw_logits.off + r0 * c.vocab * 2), nr, false);
                    continue;
                };
                const ep = &(m.exl3_pipes orelse return error.UnsupportedDoryMetalQuantization);
                const scratch: exl3.View = .{ .buffer = rot.buf, .offset = rot.off };
                const xv: exl3.View = .{ .buffer = in.buf, .offset = in.off + r0 * c.hidden * 2 };
                const yv: exl3.View = .{ .buffer = raw_logits.buf, .offset = raw_logits.off + r0 * c.vocab * 2 };
                const rows_cfg: exl3.Rows = .{ .count = nr, .x_stride = eh.matrix.k, .y_stride = eh.matrix.n, .output = .bf16 };
                try exl3.encode(ep, e, eh.matrix, xv, yv, scratch, rows_cfg);
                x.barrier();
            }
        }
    } else if (m.weights.head == .fp8 and m.fp8_head != null and m.fp8_head.? == .nax and rows <= 512 and (logits_dst != null or argmax_dst != null)) {
        const fh = m.weights.head.fp8;
        const nax_pipes = m.fp8_head.?.nax;
        const part_stride: usize = (fh.n + 31) / 32;
        const part_bytes: usize = rows * part_stride * 4;
        const part_ids_off: usize = std.mem.alignForward(usize, part_bytes, 16);
        const raw_avail = raw_logits.buf.length() - raw_logits.off;
        if (argmax_dst == null or raw_avail >= part_ids_off + part_bytes) {
            const flags: u32 = (@as(u32, @intFromBool(logits_dst != null)) << 0) | (@as(u32, @intFromBool(argmax_dst != null)) << 1);
            const r: u32 = @intCast(rows);
            const band: usize = if (r <= 16) 1 else 3;
            const row_tile: u32 = ([_]u32{ 8, 16, 32, 64 })[band];
            const use41 = nax_pipes.head_nax41 != null;
            const thr: usize = if (use41) ([_]usize{ 32, 32, 32, 64 })[band] else ([_]usize{ 192, 128, 192, 128 })[band];
            const args: Fp8HeadArgs = .{
                .rows = r,
                .vocab = @intCast(fh.n),
                .k = @intCast(fh.k),
                .kb = @intCast(fh.k / 128),
                .row_block = 128,
                .scale_dtype = fh.scale_dtype,
                .part_stride = @intCast(part_stride),
                .flags = flags,
            };
            const ld = logits_dst orelse raw_logits;
            e.setPipeline(if (use41) nax_pipes.head_nax41.?[band] else nax_pipes.head[band]);
            e.setBuffer(in.buf, in.off, 0);
            e.setBuffer(fh.w.buffer, fh.w.offset, 1);
            e.setBuffer(fh.scale.buffer, fh.scale.offset, 2);
            e.setBuffer(m.weights.logit_eff, 0, 3);
            e.setBuffer(ld.buf, ld.off, 4);
            e.setBuffer(raw_logits.buf, raw_logits.off, 5);
            e.setBuffer(raw_logits.buf, raw_logits.off + if (argmax_dst != null) part_ids_off else 0, 6);
            e.setValue(args, 7);
            e.dispatchGroups(mtl.Size.of(part_stride, (r + row_tile - 1) / row_tile, 1), mtl.Size.of(thr, 1, 1));
            if (argmax_dst) |dst| {
                x.barrier();
                e.setPipeline(nax_pipes.reduce_argmax);
                e.setBuffer(raw_logits.buf, raw_logits.off, 0);
                e.setBuffer(raw_logits.buf, raw_logits.off + part_ids_off, 1);
                e.setValue(args, 2);
                e.setBuffer(dst.buf, dst.off, 3);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
            }
            return;
        }
        try headProj(x, in, raw_logits, rows, if (exl3_rot) |er| er.buf else null);
        x.barrier();
    } else {
        try headProj(x, in, raw_logits, rows, if (exl3_rot) |er| er.buf else null);
        x.barrier();
    }
    if (logits_dst == null) {
        if (argmax_dst) |dst| {
            e.setPipeline(m.pipe(.scale_argmax));
            e.setBuffer(raw_logits.buf, raw_logits.off, 0);
            e.setBuffer(m.weights.logit_eff, 0, 1);
            e.setValue(DoryArgs{ .rows = @intCast(rows), .width = @intCast(c.vocab) }, 2);
            e.setBuffer(dst.buf, dst.off, 3);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
        }
        return;
    }
    const ld = logits_dst.?;
    e.setPipeline(m.pipe(.scale_logits));
    e.setBuffer(raw_logits.buf, raw_logits.off, 0);
    e.setBuffer(m.weights.logit_eff, 0, 1);
    e.setValue(DoryArgs{ .rows = @intCast(rows), .width = @intCast(c.vocab) }, 2);
    e.setBuffer(ld.buf, ld.off, 3);
    e.dispatchThreads(mtl.Size.of(c.vocab, rows, 1), mtl.Size.of(@min(c.vocab, 256), 1, 1));
    if (argmax_dst) |dst| {
        x.barrier();
        e.setPipeline(m.pipe(.argmax_f32));
        e.setBuffer(ld.buf, ld.off, 0);
        e.setValue(DoryArgs{ .rows = @intCast(rows), .width = @intCast(c.vocab) }, 1);
        e.setBuffer(dst.buf, dst.off, 2);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }
}
