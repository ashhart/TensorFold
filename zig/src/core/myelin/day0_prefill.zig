//! Batched M>1 Metal 4 prefill executor for Day-0 Universal (BF16 & MLX 4/8-bit, QK-Norm, dense & Top-K MoE).
const std = @import("std");
const mtl = @import("metal");
const dm = @import("day0_model.zig");
const dk = @import("day0_kernels.zig");
const dpk = @import("day0_prefill_kernels.zig");
const ops = @import("day0_ops.zig");
const rt = @import("runtime.zig");

pub const PrefillScratch = struct {
    ids: mtl.Buffer,
    hidden: mtl.Buffer,
    residual: mtl.Buffer,
    norm_out: mtl.Buffer,
    q_buf: mtl.Buffer,
    k_buf: mtl.Buffer,
    v_buf: mtl.Buffer,
    attn_out: mtl.Buffer,
    mlp_gate: mtl.Buffer,
    mlp_up: mtl.Buffer,
    mlp_act: mtl.Buffer,
    moe_logits: mtl.Buffer,
    moe_ids: mtl.Buffer,
    moe_weights: mtl.Buffer,
    moe_exp_out: mtl.Buffer,
    max_rows: u32,

    pub fn init(device: mtl.Device, c: dm.Day0Config, max_rows: u32) !PrefillScratch {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const m: usize = max_rows;
        const q_dim: usize = @as(usize, c.heads) * c.head_dim;
        const kv_dim: usize = @as(usize, c.kv_heads) * c.head_dim;
        const m_dim: usize = @max(c.intermediate, c.moe_intermediate);
        return .{
            .ids = try device.buffer(m * 4, opts),
            .hidden = try device.buffer(m * c.hidden * 2, opts),
            .residual = try device.buffer(m * c.hidden * 2, opts),
            .norm_out = try device.buffer(m * c.hidden * 2, opts),
            .q_buf = try device.buffer(m * q_dim * 2, opts),
            .k_buf = try device.buffer(m * kv_dim * 2, opts),
            .v_buf = try device.buffer(m * kv_dim * 2, opts),
            .attn_out = try device.buffer(m * q_dim * 2, opts),
            .mlp_gate = try device.buffer(m * m_dim * 2, opts),
            .mlp_up = try device.buffer(m * m_dim * 2, opts),
            .mlp_act = try device.buffer(m * m_dim * 2, opts),
            .moe_logits = try device.buffer(@as(usize, @max(c.experts, 16)) * 2, opts),
            .moe_ids = try device.buffer(64, opts),
            .moe_weights = try device.buffer(64, opts),
            .moe_exp_out = try device.buffer(@as(usize, c.hidden) * 2, opts),
            .max_rows = max_rows,
        };
    }

    pub fn deinit(s: *PrefillScratch) void {
        inline for (.{ s.moe_exp_out, s.moe_weights, s.moe_ids, s.moe_logits, s.mlp_act, s.mlp_up, s.mlp_gate, s.attn_out, s.v_buf, s.k_buf, s.q_buf, s.norm_out, s.residual, s.hidden, s.ids }) |buf| buf.deinit();
    }
};

/// Executes a chunk of `ids.len <= max_rows` prompt tokens in a single Metal 4 command buffer.
pub fn forwardChunk(
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    pk: *const dpk.PrefillKernels,
    sc: *PrefillScratch,
    k_cache: mtl.Buffer,
    v_cache: mtl.Buffer,
    logits: mtl.Buffer,
    layer_stride_bytes: usize,
    capacity: u32,
    ids: []const u32,
    start_pos: u32,
    compute_logits: bool,
) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const m: u32 = @intCast(ids.len);
    const c = model.cfg;
    const k = &model.kernels;
    const fused = myelin.state.currentMode() == .myelin;
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;

    _ = myelin.beginRound();
    @memcpy(sc.ids.slice(u32, m), ids);

    const cb = model.queue.commandBuffer();
    const e = cb.compute(.serial);

    // 1. Batched token embedding [M, hidden] (BF16 or MLX 4/8-bit)
    ops.encodeEmbedRows(e, model, pk, sc.ids, sc.hidden, m);
    e.barrier();

    const norm_args: dk.NormArgs = .{ .hidden = c.hidden, .rows = m, .eps = c.eps };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

    for (model.layers, 0..) |lw, li| {
        // 2. Input RMSNorm
        if (li == 0) {
            encodeNormRows(e, k.rms_norm, sc.hidden, lw.in_norm, sc.norm_out, norm_args, m);
        } else if (fused) {
            encodeFusedAddNormRows(e, myelin, k.fused_add_norm, sc.hidden, sc.residual, lw.in_norm, sc.hidden, sc.norm_out, norm_args, m);
        } else {
            encodeAddRows(e, pk.add_rows, sc.hidden, sc.residual, sc.hidden, m * c.hidden);
            encodeNormRows(e, k.rms_norm, sc.hidden, lw.in_norm, sc.norm_out, norm_args, m);
        }
        e.barrier();

        // 3. Q / K / V projections (BF16 Tensor-Core GEMM or MLX 4/8-bit QMM)
        ops.encodeLinearRows(e, model, myelin, pk, sc.norm_out, lw.q_w, lw.q_b, sc.q_buf, m, q_dim, c.hidden, fused);
        ops.encodeLinearRows(e, model, myelin, pk, sc.norm_out, lw.k_w, lw.k_b, sc.k_buf, m, kv_dim, c.hidden, fused);
        ops.encodeLinearRows(e, model, myelin, pk, sc.norm_out, lw.v_w, lw.v_b, sc.v_buf, m, kv_dim, c.hidden, fused);
        e.barrier();

        // 4. Optional QK-Norm + Batched RoPE + KV write + Causal GQA Prefill Attention
        if (lw.q_norm) |qn| ops.encodeQkNorm(e, &model.quant_kernels, sc.q_buf, qn, c.heads, c.head_dim, m, c.eps);
        if (lw.k_norm) |kn| ops.encodeQkNorm(e, &model.quant_kernels, sc.k_buf, kn, c.kv_heads, c.head_dim, m, c.eps);
        if (lw.q_norm != null or lw.k_norm != null) e.barrier();

        const kv_off = li * layer_stride_bytes;
        const rargs: dpk.RopePrefillArgs = .{
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .start_pos = start_pos,
            .m = m,
            .max_seq = capacity,
            .theta = c.rope_theta,
            .rope_factor = c.rope_factor,
            .low_freq = c.rope_low_freq,
            .high_freq = c.rope_high_freq,
            .orig_max_pos = c.rope_orig_max_pos,
        };
        e.setPipeline(pk.rope_kv_rows);
        e.setBuffer(sc.q_buf, 0, 0);
        e.setBuffer(sc.k_buf, 0, 1);
        e.setBuffer(sc.v_buf, 0, 2);
        e.setBuffer(k_cache, kv_off, 3);
        e.setBuffer(v_cache, kv_off, 4);
        e.setValue(rargs, 5);
        e.dispatchThreads(mtl.Size.of(c.head_dim / 2, c.heads + c.kv_heads, m), mtl.Size.of(@min(c.head_dim / 2, 64), 1, 1));
        e.barrier();

        const aargs: dpk.AttnPrefillArgs = .{
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .start_pos = start_pos,
            .m = m,
            .max_seq = capacity,
            .scale = scale,
        };
        e.setPipeline(pk.gqa_prefill);
        e.setBuffer(sc.q_buf, 0, 0);
        e.setBuffer(k_cache, kv_off, 1);
        e.setBuffer(v_cache, kv_off, 2);
        e.setBuffer(sc.attn_out, 0, 3);
        e.setValue(aargs, 4);
        e.dispatchGroups(mtl.Size.of(c.heads, m, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        // 5. Output projection
        ops.encodeLinearRows(e, model, myelin, pk, sc.attn_out, lw.o_w, null, sc.residual, m, c.hidden, q_dim, fused);
        e.barrier();

        // 6. Post-attention residual add + RMSNorm
        if (fused) {
            encodeFusedAddNormRows(e, myelin, k.fused_add_norm, sc.hidden, sc.residual, lw.post_norm, sc.hidden, sc.norm_out, norm_args, m);
        } else {
            encodeAddRows(e, pk.add_rows, sc.hidden, sc.residual, sc.hidden, m * c.hidden);
            encodeNormRows(e, k.rms_norm, sc.hidden, lw.post_norm, sc.norm_out, norm_args, m);
        }
        e.barrier();

        // 7 & 8. FFN: Top-K MoE OR Dense SwiGLU
        if (lw.moe != null) {
            for (0..m) |r| {
                const row_off = r * c.hidden * 2;
                ops.encodeMoeRow(e, model, myelin, lw, sc.norm_out, row_off, sc.moe_logits, sc.moe_ids, sc.moe_weights, sc.mlp_gate, sc.mlp_up, sc.mlp_act, sc.moe_exp_out, sc.residual, row_off);
            }
        } else {
            const gw = lw.gate_w.?;
            const uw = lw.up_w.?;
            const dw = lw.down_w.?;
            if (fused and gw == .bf16 and uw == .bf16) {
                const gargs: dpk.GemmArgs = .{ .m = m, .n = c.intermediate, .k = c.hidden, .has_bias = 0 };
                e.setPipeline(pk.gemm_gate_up_silu);
                e.setBuffer(sc.norm_out, 0, 0);
                e.setBuffer(gw.bf16.buf, gw.bf16.off, 1);
                e.setBuffer(uw.bf16.buf, uw.bf16.off, 2);
                e.setBuffer(sc.mlp_act, 0, 3);
                e.setValue(gargs, 4);
                e.dispatchGroups(mtl.Size.of((c.intermediate + 63) / 64, (m + 31) / 32, 1), mtl.Size.of(128, 1, 1));
                e.barrier();
            } else {
                ops.encodeLinearRows(e, model, myelin, pk, sc.norm_out, gw, null, sc.mlp_gate, m, c.intermediate, c.hidden, fused);
                ops.encodeLinearRows(e, model, myelin, pk, sc.norm_out, uw, null, sc.mlp_up, m, c.intermediate, c.hidden, fused);
                e.barrier();
                const d = myelin.observeAndDispatchOpen(.day0_silu_mul, c.intermediate, 1, false, dk.silu_mul_source, k.silu_mul, m);
                e.setPipeline(d.pipe);
                if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
                e.setBuffer(sc.mlp_gate, 0, 0);
                e.setBuffer(sc.mlp_up, 0, 1);
                e.setBuffer(sc.mlp_act, 0, 2);
                const tot: u32 = m * c.intermediate;
                e.setValue(tot, 3);
                e.dispatchThreads(mtl.Size.of(tot, 1, 1), d.launch.resolveTg(256, 1, 1));
                e.barrier();
            }
            ops.encodeLinearRows(e, model, myelin, pk, sc.mlp_act, dw, null, sc.residual, m, c.hidden, c.intermediate, fused);
            e.barrier();
        }
    }

    // 9. Final norm + LM head only on the last token row (m - 1)
    if (compute_logits) {
        const last_off = @as(usize, m - 1) * c.hidden * 2;
        const last_norm_args: dk.NormArgs = .{ .hidden = c.hidden, .rows = 1, .eps = c.eps };
        if (fused) {
            const d = myelin.observeAndDispatchOpen(.day0_add_norm, c.hidden, 1, false, dk.add_norm_source, k.fused_add_norm, 1);
            e.setPipeline(d.pipe);
            if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
            e.setBuffer(sc.hidden, last_off, 0);
            e.setBuffer(sc.residual, last_off, 1);
            e.setBuffer(model.final_norm.buf, model.final_norm.off, 2);
            e.setBuffer(sc.hidden, last_off, 3);
            e.setBuffer(sc.norm_out, 0, 4);
            e.setValue(last_norm_args, 5);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), d.launch.resolveTg(256, 1, 1));
        } else {
            e.setPipeline(k.add);
            e.setBuffer(sc.hidden, last_off, 0);
            e.setBuffer(sc.residual, last_off, 1);
            e.setBuffer(sc.hidden, last_off, 2);
            e.setValue(c.hidden, 3);
            e.dispatchThreads(mtl.Size.of(c.hidden, 1, 1), mtl.Size.of(@min(c.hidden, 256), 1, 1));
            e.barrier();
            e.setPipeline(k.rms_norm);
            e.setBuffer(sc.hidden, last_off, 0);
            e.setBuffer(model.final_norm.buf, model.final_norm.off, 1);
            e.setBuffer(sc.norm_out, 0, 2);
            e.setValue(last_norm_args, 3);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        }
        e.barrier();
        ops.encodeLinearM1(e, model, myelin, sc.norm_out, 0, model.lm_head, null, logits, 0, c.vocab, c.hidden);
    }

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    myelin.endRound(m, true, cb.gpuSeconds());
}

fn encodeAddRows(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, h: mtl.Buffer, r: mtl.Buffer, ho: mtl.Buffer, total: u32) void {
    e.setPipeline(pipe);
    e.setBuffer(h, 0, 0);
    e.setBuffer(r, 0, 1);
    e.setBuffer(ho, 0, 2);
    e.setValue(total, 3);
    e.dispatchThreads(mtl.Size.of(total, 1, 1), mtl.Size.of(@min(total, 256), 1, 1));
    e.barrier();
}

fn encodeNormRows(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, x: mtl.Buffer, w: dm.Ref, xo: mtl.Buffer, args: dk.NormArgs, m: u32) void {
    e.setPipeline(pipe);
    e.setBuffer(x, 0, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(xo, 0, 2);
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(1, m, 1), mtl.Size.of(256, 1, 1));
}

fn encodeFusedAddNormRows(e: mtl.ComputeEncoder, myelin: *rt.Myelin, pipe: mtl.Pipeline, h: mtl.Buffer, r: mtl.Buffer, w: dm.Ref, ho: mtl.Buffer, xo: mtl.Buffer, args: dk.NormArgs, m: u32) void {
    const d = myelin.observeAndDispatchOpen(.day0_add_norm, args.hidden, 1, false, dk.add_norm_source, pipe, m);
    e.setPipeline(d.pipe);
    if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
    e.setBuffer(h, 0, 0);
    e.setBuffer(r, 0, 1);
    e.setBuffer(w.buf, w.off, 2);
    e.setBuffer(ho, 0, 3);
    e.setBuffer(xo, 0, 4);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(1, m, 1), d.launch.resolveTg(256, 1, 1));
}
