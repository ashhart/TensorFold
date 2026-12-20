//! Batched M>1 prefill executor for Day-0 Universal (BF16/MLX quant, GQA, DeltaNet, MoE+Shared, Sandwich/Post).
const std = @import("std");
const mtl = @import("metal");
const dm = @import("day0_model.zig");
const dk = @import("day0_kernels.zig");
const dpk = @import("day0_prefill_kernels.zig");
const ops = @import("day0_ops.zig");
const rt = @import("runtime.zig");

pub const GdnScratch = struct {
    qkv: mtl.Buffer,
    qkv_act: mtl.Buffer,
    z: mtl.Buffer,
    a: mtl.Buffer,
    b: mtl.Buffer,
    y: mtl.Buffer,
    out: mtl.Buffer,

    pub fn init(device: mtl.Device, c: dm.Day0Config, max_rows: u32) !GdnScratch {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const la = c.linear_attn.?;
        const m: usize = max_rows;
        const dk_tot: usize = @as(usize, la.key_heads) * la.key_dim;
        const dv_tot: usize = @as(usize, la.val_heads) * la.val_dim;
        const conv_dim: usize = 2 * dk_tot + dv_tot;
        return .{
            .qkv = try device.buffer(m * conv_dim * 2, opts),
            .qkv_act = try device.buffer(m * conv_dim * 2, opts),
            .z = try device.buffer(m * dv_tot * 2, opts),
            .a = try device.buffer(@max(64, m * la.val_heads * 2), opts),
            .b = try device.buffer(@max(64, m * la.val_heads * 2), opts),
            .y = try device.buffer(m * dv_tot * 2, opts),
            .out = try device.buffer(m * dv_tot * 2, opts),
        };
    }

    pub fn deinit(s: *GdnScratch) void {
        inline for (.{ s.out, s.y, s.b, s.a, s.z, s.qkv_act, s.qkv }) |buf| buf.deinit();
    }
};

pub const PrefillScratch = struct {
    ids: mtl.Buffer,
    hidden: mtl.Buffer,
    residual: mtl.Buffer,
    norm_out: mtl.Buffer,
    q_buf: mtl.Buffer,
    q_gate_buf: ?mtl.Buffer = null,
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
    argmax_vals: mtl.Buffer,
    argmax_ids: mtl.Buffer,
    gdn: ?GdnScratch = null,
    max_rows: u32,

    pub fn init(device: mtl.Device, c: dm.Day0Config, max_rows: u32) !PrefillScratch {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const m: usize = max_rows;
        const q_dim: usize = @as(usize, c.heads) * c.head_dim;
        const kv_dim: usize = @as(usize, c.kv_heads) * c.head_dim;
        const m_dim: usize = @max(@max(c.intermediate, c.moe_intermediate), c.shared_intermediate);
        return .{
            .ids = try device.buffer(m * 4, opts),
            .hidden = try device.buffer(m * c.hidden * 2, opts),
            .residual = try device.buffer(m * c.hidden * 2, opts),
            .norm_out = try device.buffer(m * c.hidden * 2, opts),
            .q_buf = try device.buffer(m * q_dim * 2, opts),
            .q_gate_buf = if (c.attn_output_gate) try device.buffer(m * 2 * q_dim * 2, opts) else null,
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
            .argmax_vals = try device.buffer(ops.argmax_blocks * 4, opts),
            .argmax_ids = try device.buffer(ops.argmax_blocks * 4, opts),
            .gdn = if (c.linear_layers > 0) try GdnScratch.init(device, c, max_rows) else null,
            .max_rows = max_rows,
        };
    }

    pub fn deinit(s: *PrefillScratch) void {
        if (s.gdn) |*g| g.deinit();
        if (s.q_gate_buf) |qb| qb.deinit();
        inline for (.{ s.argmax_ids, s.argmax_vals, s.moe_exp_out, s.moe_weights, s.moe_ids, s.moe_logits, s.mlp_act, s.mlp_up, s.mlp_gate, s.attn_out, s.v_buf, s.k_buf, s.q_buf, s.norm_out, s.residual, s.hidden, s.ids }) |buf| buf.deinit();
    }
};

pub const CacheState = struct {
    k_buf: mtl.Buffer,
    v_buf: mtl.Buffer,
    conv_states: ?mtl.Buffer = null,
    delta_states: ?mtl.Buffer = null,
    logits: mtl.Buffer,
    argmax_out: mtl.Buffer,
    layer_stride_bytes: usize,
    conv_stride_bytes: usize = 0,
    delta_stride_bytes: usize = 0,
    capacity: u32,
};

/// Executes a chunk of `ids.len <= max_rows` prompt tokens in a single Metal command buffer.
pub fn forwardChunk(
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    pk: *const dpk.PrefillKernels,
    sc: *PrefillScratch,
    st: CacheState,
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
    const attn_scale = c.effectiveAttnScale();

    _ = myelin.beginRound();
    @memcpy(sc.ids.slice(u32, m), ids);

    const cb = model.queue.commandBuffer();
    const e = cb.compute(.serial);

    // 1. Batched token embedding [M, hidden] (BF16 or MLX quant, optional embedding scale)
    ops.encodeEmbedRows(e, model, pk, sc.ids, sc.hidden, m);
    e.barrier();

    for (model.layers, 0..) |lw, li| {
        // 2. Input norm (pre_norm & sandwich) or direct hidden (post_only)
        const mixer_in = if (c.norm_layout == .post_only) sc.hidden else blk: {
            if (li == 0) {
                ops.encodeNorm(e, model, sc.hidden, 0, lw.in_norm.?, lw.in_norm_b, sc.norm_out, 0, c.hidden, m);
            } else if (fused) {
                ops.encodeFusedAddNorm(e, model, myelin, sc.hidden, 0, sc.residual, 0, lw.in_norm.?, lw.in_norm_b, sc.hidden, 0, sc.norm_out, 0, m);
            } else {
                ops.encodeAdd(e, model, sc.hidden, 0, sc.residual, 0, sc.hidden, 0, m * c.hidden);
                e.barrier();
                ops.encodeNorm(e, model, sc.hidden, 0, lw.in_norm.?, lw.in_norm_b, sc.norm_out, 0, c.hidden, m);
            }
            e.barrier();
            break :blk sc.norm_out;
        };

        // 3 & 4 & 5. Mixer: GatedDeltaNet linear_attention OR GQA self_attn
        if (lw.kind == .linear_attention) {
            const gdn = sc.gdn.?;
            ops.encodeDeltaNet(
                e,
                model,
                myelin,
                pk,
                lw,
                mixer_in,
                m,
                st.conv_states.?,
                @as(usize, lw.linear_slot) * st.conv_stride_bytes,
                st.delta_states.?,
                @as(usize, lw.linear_slot) * st.delta_stride_bytes,
                gdn.qkv,
                gdn.qkv_act,
                gdn.z,
                gdn.a,
                gdn.b,
                gdn.y,
                gdn.out,
                sc.residual,
                fused,
            );
        } else {
            if (c.attn_output_gate) {
                ops.encodeLinearRows(e, model, myelin, pk, mixer_in, lw.q_w.?, lw.q_b, sc.q_gate_buf.?, m, 2 * q_dim, c.hidden, fused);
                ops.encodeLinearRows(e, model, myelin, pk, mixer_in, lw.k_w.?, lw.k_b, sc.k_buf, m, kv_dim, c.hidden, fused);
                ops.encodeLinearRows(e, model, myelin, pk, mixer_in, lw.v_w.?, lw.v_b, sc.v_buf, m, kv_dim, c.hidden, fused);
                e.barrier();
                e.setPipeline(k.split_q_gate);
                e.setBuffer(sc.q_gate_buf.?, 0, 0);
                e.setBuffer(sc.q_buf, 0, 1);
                e.setValue(dk.SplitGateArgs{ .heads = c.heads, .head_dim = c.head_dim, .rows = m }, 2);
                e.dispatchThreads(mtl.Size.of(c.head_dim, c.heads, m), mtl.Size.of(@min(c.head_dim, 64), 1, 1));
                e.barrier();
            } else {
                ops.encodeLinearRows(e, model, myelin, pk, mixer_in, lw.q_w.?, lw.q_b, sc.q_buf, m, q_dim, c.hidden, fused);
                ops.encodeLinearRows(e, model, myelin, pk, mixer_in, lw.k_w.?, lw.k_b, sc.k_buf, m, kv_dim, c.hidden, fused);
                ops.encodeLinearRows(e, model, myelin, pk, mixer_in, lw.v_w.?, lw.v_b, sc.v_buf, m, kv_dim, c.hidden, fused);
                e.barrier();
            }

            if (lw.q_norm) |qn| ops.encodeQkNorm(e, model, sc.q_buf, qn, c.heads, c.head_dim, m);
            if (lw.k_norm) |kn| ops.encodeQkNorm(e, model, sc.k_buf, kn, c.kv_heads, c.head_dim, m);
            if (lw.q_norm != null or lw.k_norm != null) e.barrier();

            const kv_off = @as(usize, lw.kv_slot) * st.layer_stride_bytes;
            const use_local = (lw.kind == .sliding_attention) and (model.rope_local_inv_freq != null);
            const inv_buf = if (use_local) model.rope_local_inv_freq.? else model.rope_inv_freq;
            const rargs: dpk.RopePrefillTblArgs = .{
                .heads = c.heads,
                .kv_heads = c.kv_heads,
                .head_dim = c.head_dim,
                .rot_dim = c.rot_dim,
                .start_pos = start_pos,
                .m = m,
                .max_seq = st.capacity,
                .mscale = if (use_local) 1.0 else c.rope_mscale,
                .no_rope = @intFromBool(lw.no_rope),
            };
            e.setPipeline(pk.rope_kv_rows_tbl);
            e.setBuffer(sc.q_buf, 0, 0);
            e.setBuffer(sc.k_buf, 0, 1);
            e.setBuffer(sc.v_buf, 0, 2);
            e.setBuffer(st.k_buf, kv_off, 3);
            e.setBuffer(st.v_buf, kv_off, 4);
            e.setBuffer(inv_buf, 0, 5);
            e.setValue(rargs, 6);
            e.dispatchThreads(mtl.Size.of(c.head_dim / 2, c.heads + c.kv_heads, m), mtl.Size.of(@min(c.head_dim / 2, 64), 1, 1));
            e.barrier();

            const aargs: dpk.AttnPrefillArgs = .{
                .heads = c.heads,
                .kv_heads = c.kv_heads,
                .head_dim = c.head_dim,
                .start_pos = start_pos,
                .m = m,
                .max_seq = st.capacity,
                .scale = attn_scale,
                .window = if (lw.kind == .sliding_attention) c.sliding_window else 0,
                .softcap = c.attn_logit_softcapping,
            };
            const ad = myelin.observeAndDispatchDay0(.day0_gqa_prefill, c.head_dim, c.heads, 16, 0, pk.activeGqaPrefillSource(), pk.gqa_prefill, m);
            e.setPipeline(ad.pipe);
            if (ad.launch.tgem_bytes > 0) e.setThreadgroupMemory(ad.launch.tgem_bytes, 0);
            e.setBuffer(sc.q_buf, 0, 0);
            e.setBuffer(st.k_buf, kv_off, 1);
            e.setBuffer(st.v_buf, kv_off, 2);
            e.setBuffer(sc.attn_out, 0, 3);
            e.setValue(aargs, 4);
            e.dispatchGroups(mtl.Size.of(c.heads, m, 1), ad.launch.resolveTg(128, 1, 1));
            e.barrier();

            if (c.attn_output_gate) {
                e.setPipeline(k.apply_attn_gate);
                e.setBuffer(sc.attn_out, 0, 0);
                e.setBuffer(sc.q_gate_buf.?, 0, 1);
                e.setValue(dk.SplitGateArgs{ .heads = c.heads, .head_dim = c.head_dim, .rows = m }, 2);
                e.dispatchThreads(mtl.Size.of(c.head_dim, c.heads, m), mtl.Size.of(@min(c.head_dim, 64), 1, 1));
                e.barrier();
            }

            ops.encodeLinearRows(e, model, myelin, pk, sc.attn_out, lw.o_w.?, lw.o_b, sc.residual, m, c.hidden, q_dim, fused);
            e.barrier();
        }

        // 6. Post-attention norm & residual handling (pre_norm, sandwich, or post_only)
        const ffn_in = switch (c.norm_layout) {
            .pre_norm => blk: {
                if (fused) {
                    ops.encodeFusedAddNorm(e, model, myelin, sc.hidden, 0, sc.residual, 0, lw.post_norm, lw.post_norm_b, sc.hidden, 0, sc.norm_out, 0, m);
                } else {
                    ops.encodeAdd(e, model, sc.hidden, 0, sc.residual, 0, sc.hidden, 0, m * c.hidden);
                    e.barrier();
                    ops.encodeNorm(e, model, sc.hidden, 0, lw.post_norm, lw.post_norm_b, sc.norm_out, 0, c.hidden, m);
                }
                e.barrier();
                break :blk sc.norm_out;
            },
            .sandwich => blk: {
                ops.encodeNorm(e, model, sc.residual, 0, lw.post_norm, lw.post_norm_b, sc.residual, 0, c.hidden, m);
                e.barrier();
                if (fused) {
                    ops.encodeFusedAddNorm(e, model, myelin, sc.hidden, 0, sc.residual, 0, lw.pre_ffn_norm.?, lw.pre_ffn_norm_b, sc.hidden, 0, sc.norm_out, 0, m);
                } else {
                    ops.encodeAdd(e, model, sc.hidden, 0, sc.residual, 0, sc.hidden, 0, m * c.hidden);
                    e.barrier();
                    ops.encodeNorm(e, model, sc.hidden, 0, lw.pre_ffn_norm.?, lw.pre_ffn_norm_b, sc.norm_out, 0, c.hidden, m);
                }
                e.barrier();
                break :blk sc.norm_out;
            },
            .post_only => blk: {
                ops.encodeNorm(e, model, sc.residual, 0, lw.post_norm, lw.post_norm_b, sc.residual, 0, c.hidden, m);
                e.barrier();
                ops.encodeAdd(e, model, sc.hidden, 0, sc.residual, 0, sc.hidden, 0, m * c.hidden);
                e.barrier();
                break :blk sc.hidden;
            },
        };

        // 7 & 8. FFN: Top-K MoE (+ optional shared expert) OR Dense MLP
        if (lw.moe != null) {
            for (0..m) |r| {
                const row_off = r * c.hidden * 2;
                ops.encodeMoeRow(e, model, myelin, lw, ffn_in, row_off, sc.moe_logits, sc.moe_ids, sc.moe_weights, sc.mlp_gate, sc.mlp_up, sc.mlp_act, sc.moe_exp_out, sc.residual, row_off);
            }
        } else {
            const gw = lw.gate_w.?;
            const uw = lw.up_w.?;
            const dw = lw.down_w.?;
            if (fused and c.act == .silu and lw.gate_b == null and lw.up_b == null and gw == .bf16 and uw == .bf16) {
                const gargs: dpk.GemmArgs = .{ .m = m, .n = c.intermediate, .k = c.hidden, .has_bias = 0 };
                const gd = myelin.observeAndDispatchDay0(.day0_gemm_gate_up, c.hidden, c.intermediate, 16, 0, pk.activeGemmGateUpSource(), pk.gemm_gate_up_silu, m);
                e.setPipeline(gd.pipe);
                if (gd.launch.tgem_bytes > 0) e.setThreadgroupMemory(gd.launch.tgem_bytes, 0);
                const tile_n = gd.launch.resolveTileN(64);
                const tile_m = gd.launch.resolveTileM(32);
                e.setBuffer(ffn_in, 0, 0);
                e.setBuffer(gw.bf16.buf, gw.bf16.off, 1);
                e.setBuffer(uw.bf16.buf, uw.bf16.off, 2);
                e.setBuffer(sc.mlp_act, 0, 3);
                e.setValue(gargs, 4);
                e.dispatchGroups(mtl.Size.of((c.intermediate + tile_n - 1) / tile_n, (m + tile_m - 1) / tile_m, 1), gd.launch.resolveTg(128, 1, 1));
                e.barrier();
            } else {
                ops.encodeLinearRows(e, model, myelin, pk, ffn_in, gw, lw.gate_b, sc.mlp_gate, m, c.intermediate, c.hidden, fused);
                ops.encodeLinearRows(e, model, myelin, pk, ffn_in, uw, lw.up_b, sc.mlp_up, m, c.intermediate, c.hidden, fused);
                e.barrier();
                ops.encodeActMul(e, model, myelin, sc.mlp_gate, sc.mlp_up, sc.mlp_act, c.intermediate, m);
                e.barrier();
            }
            ops.encodeLinearRows(e, model, myelin, pk, sc.mlp_act, dw, lw.down_b, sc.residual, m, c.hidden, c.intermediate, fused);
            e.barrier();
        }

        // Post-FFN norm for sandwich & post_only layouts.
        if (c.norm_layout == .sandwich) {
            ops.encodeNorm(e, model, sc.residual, 0, lw.post_ffn_norm.?, lw.post_ffn_norm_b, sc.residual, 0, c.hidden, m);
            e.barrier();
        } else if (c.norm_layout == .post_only) {
            ops.encodeNorm(e, model, sc.residual, 0, lw.post_ffn_norm.?, lw.post_ffn_norm_b, sc.residual, 0, c.hidden, m);
            e.barrier();
            ops.encodeAdd(e, model, sc.hidden, 0, sc.residual, 0, sc.hidden, 0, m * c.hidden);
            e.barrier();
        }
    }

    // 9. Final norm + LM head + logit post-processing + GPU argmax on the last token row (m - 1)
    if (compute_logits) {
        const last_off = @as(usize, m - 1) * c.hidden * 2;
        if (c.norm_layout == .post_only) {
            ops.encodeNorm(e, model, sc.hidden, last_off, model.final_norm, model.final_norm_b, sc.norm_out, 0, c.hidden, 1);
        } else if (fused) {
            ops.encodeFusedAddNorm(e, model, myelin, sc.hidden, last_off, sc.residual, last_off, model.final_norm, model.final_norm_b, sc.hidden, last_off, sc.norm_out, 0, 1);
        } else {
            ops.encodeAdd(e, model, sc.hidden, last_off, sc.residual, last_off, sc.hidden, last_off, c.hidden);
            e.barrier();
            ops.encodeNorm(e, model, sc.hidden, last_off, model.final_norm, model.final_norm_b, sc.norm_out, 0, c.hidden, 1);
        }
        e.barrier();
        ops.encodeLinearM1(e, model, myelin, sc.norm_out, 0, model.lm_head, null, st.logits, 0, c.vocab, c.hidden);
        ops.encodeLogitPost(e, model, st.logits);
        ops.encodeArgmax(e, model, st.logits, sc.argmax_vals, sc.argmax_ids, st.argmax_out);
    }

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    myelin.endRound(m, true, cb.gpuSeconds());
}
