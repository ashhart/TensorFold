//! Single-token Day-0 forward step (GQA, GatedDeltaNet, BF16/MLX 2-8b, MoE+Shared, Sandwich/Post Norms).
const std = @import("std");
const mtl = @import("metal");
const profile = @import("../gpu_profile.zig");
const dk = @import("day0_kernels.zig");
const dqk = @import("day0_quant_kernels.zig");
const ops = @import("day0_ops.zig");
const replay_mod = @import("day0_metal_replay.zig");
const st = @import("state.zig");

/// Runs one token at `pos` through Day-0 (GQA, DeltaNet, BF16/MLX 2-8b, MoE+Shared, Sandwich/Post).
pub fn forwardToken(b: anytype, cache: anytype, token_id: u32, pos: u32, compute_logits: bool, is_decode: bool) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const c = b.model.cfg;
    const k = &b.model.kernels;
    const fused = b.myelin.state.currentMode() == .myelin;
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const attn_scale = c.effectiveAttnScale();

    var profiling = false;
    if (is_decode) {
        _ = b.myelin.beginRound();
        b.decode_steps += 1;
        const want = b.myelin.state.profile_requested.swap(false, .acq_rel);
        if (want) {
            b.auto_profiled = true;
            b.profile_trace = .{ .queue = b.model.queue, .enabled = true, .report_every = 0 };
            profiling = true;
        }
    }
    const prof: ?*profile.Trace = if (profiling) &b.profile_trace else null;
    const replay_key: replay_mod.StepKey = .{
        .cache_id = @intFromPtr(cache),
        .capacity = cache.capacity,
        .compute_logits = compute_logits,
        .fused = fused,
        .myelin_epoch = b.myelin.tx.currentOpenEpoch(),
        .has_linear_attn = c.linear_layers > 0,
    };
    const replay_dec = b.decode_replay.decide(replay_key, pos, is_decode, profiling);
    _ = replay_dec;

    const cb = b.model.queue.commandBuffer();
    const e0 = cb.compute(.serial);

    // 1. Token embedding (BF16 or MLX quant + optional embedding scaling)
    {
        var sp = profile.begin(prof, e0, .embedding);
        switch (b.model.embed) {
            .bf16 => |ref| {
                sp.encoder.setPipeline(k.embed);
                sp.encoder.setBuffer(ref.buf, ref.off, 0);
                sp.encoder.setBuffer(b.hidden, 0, 1);
                sp.encoder.setValue(token_id, 2);
                sp.encoder.setValue(c.hidden, 3);
                sp.encoder.dispatchThreads(mtl.Size.of(c.hidden, 1, 1), mtl.Size.of(@min(c.hidden, 256), 1, 1));
                if (c.scale_embeddings != 1.0) {
                    sp.encoder.barrier();
                    sp.encoder.setPipeline(k.scale_bf16);
                    sp.encoder.setBuffer(b.hidden, 0, 0);
                    sp.encoder.setValue(dk.ScaleArgs{ .total = c.hidden, .scale = c.scale_embeddings }, 1);
                    sp.encoder.dispatchThreads(mtl.Size.of(c.hidden, 1, 1), mtl.Size.of(@min(c.hidden, 256), 1, 1));
                }
            },
            .quant => {
                b.tok_id_buf.slice(u32, 1)[0] = token_id;
                ops.encodeEmbedRows(sp.encoder, b.model, null, b.tok_id_buf, b.hidden, 1);
            },
        }
        sp.encoder.barrier();
        try sp.end();
    }

    for (b.model.layers, 0..) |lw, li| {
        // 2. Input norm (pre_norm & sandwich) or direct hidden (post_only)
        const mixer_in = if (c.norm_layout == .post_only) b.hidden else blk: {
            var sp = profile.begin(prof, e0, .norm);
            if (li == 0) {
                ops.encodeNorm(sp.encoder, b.model, b.hidden, 0, lw.in_norm.?, lw.in_norm_b, b.norm_out, 0, c.hidden, 1);
            } else if (fused) {
                ops.encodeFusedAddNorm(sp.encoder, b.model, b.myelin, b.hidden, 0, b.residual, 0, lw.in_norm.?, lw.in_norm_b, b.hidden, 0, b.norm_out, 0, 1);
            } else {
                ops.encodeAdd(sp.encoder, b.model, b.hidden, 0, b.residual, 0, b.hidden, 0, c.hidden);
                sp.encoder.barrier();
                ops.encodeNorm(sp.encoder, b.model, b.hidden, 0, lw.in_norm.?, lw.in_norm_b, b.norm_out, 0, c.hidden, 1);
            }
            sp.encoder.barrier();
            try sp.end();
            break :blk b.norm_out;
        };

        // 3, 4 & 5. Mixer: GatedDeltaNet linear_attention OR GQA self_attn
        if (lw.kind == .linear_attention) {
            var sp = profile.begin(prof, e0, .gdn_scan);
            ops.encodeDeltaNet(
                sp.encoder,
                b.model,
                b.myelin,
                null,
                lw,
                mixer_in,
                1,
                cache.conv_states.?,
                @as(usize, lw.linear_slot) * cache.conv_stride_bytes,
                cache.delta_states.?,
                @as(usize, lw.linear_slot) * cache.delta_stride_bytes,
                b.gdn_qkv.?,
                b.gdn_qkv_act.?,
                b.gdn_z.?,
                b.gdn_a.?,
                b.gdn_b.?,
                b.gdn_y.?,
                b.gdn_out.?,
                b.residual,
                fused,
            );
            try sp.end();
        } else {
            // Q / K / V projections
            {
                var sp = profile.begin(prof, e0, .dense);
                if (c.attn_output_gate) {
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, mixer_in, 0, lw.q_w.?, lw.q_b, b.q_gate_buf.?, 0, 2 * q_dim, c.hidden);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, mixer_in, 0, lw.k_w.?, lw.k_b, b.k_buf, 0, kv_dim, c.hidden);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, mixer_in, 0, lw.v_w.?, lw.v_b, b.v_buf, 0, kv_dim, c.hidden);
                    sp.encoder.barrier();
                    sp.encoder.setPipeline(k.split_q_gate);
                    sp.encoder.setBuffer(b.q_gate_buf.?, 0, 0);
                    sp.encoder.setBuffer(b.q_buf, 0, 1);
                    sp.encoder.setValue(dk.SplitGateArgs{ .heads = c.heads, .head_dim = c.head_dim, .rows = 1 }, 2);
                    sp.encoder.dispatchThreads(mtl.Size.of(c.head_dim, c.heads, 1), mtl.Size.of(@min(c.head_dim, 64), 1, 1));
                } else if (fused and lw.q_w.? == .bf16 and lw.k_w.? == .bf16 and lw.v_w.? == .bf16) {
                    const qa: dk.FusedQkvArgs = .{
                        .q_dim = q_dim,
                        .kv_dim = kv_dim,
                        .k = c.hidden,
                        .has_q_bias = @intFromBool(lw.q_b != null),
                        .has_k_bias = @intFromBool(lw.k_b != null),
                        .has_v_bias = @intFromBool(lw.v_b != null),
                    };
                    sp.encoder.setPipeline(k.fused_qkv);
                    sp.encoder.setBuffer(mixer_in, 0, 0);
                    sp.encoder.setBuffer(lw.q_w.?.bf16.buf, lw.q_w.?.bf16.off, 1);
                    sp.encoder.setBuffer(lw.k_w.?.bf16.buf, lw.k_w.?.bf16.off, 2);
                    sp.encoder.setBuffer(lw.v_w.?.bf16.buf, lw.v_w.?.bf16.off, 3);
                    if (lw.q_b) |bs| sp.encoder.setBuffer(bs.buf, bs.off, 4) else sp.encoder.setBuffer(b.model.zero_bias, 0, 4);
                    if (lw.k_b) |bs| sp.encoder.setBuffer(bs.buf, bs.off, 5) else sp.encoder.setBuffer(b.model.zero_bias, 0, 5);
                    if (lw.v_b) |bs| sp.encoder.setBuffer(bs.buf, bs.off, 6) else sp.encoder.setBuffer(b.model.zero_bias, 0, 6);
                    sp.encoder.setBuffer(b.q_buf, 0, 7);
                    sp.encoder.setBuffer(b.k_buf, 0, 8);
                    sp.encoder.setBuffer(b.v_buf, 0, 9);
                    sp.encoder.setValue(qa, 10);
                    sp.encoder.dispatchGroups(mtl.Size.of((q_dim + 2 * kv_dim + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
                } else {
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, mixer_in, 0, lw.q_w.?, lw.q_b, b.q_buf, 0, q_dim, c.hidden);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, mixer_in, 0, lw.k_w.?, lw.k_b, b.k_buf, 0, kv_dim, c.hidden);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, mixer_in, 0, lw.v_w.?, lw.v_b, b.v_buf, 0, kv_dim, c.hidden);
                }
                sp.encoder.barrier();
                try sp.end();
            }

            // Optional QK-Norm + Table RoPE + KV write + Coalesced Online-Softmax GQA Attention
            const kv_off = @as(usize, lw.kv_slot) * cache.layer_stride_bytes;
            {
                var sp = profile.begin(prof, e0, .attention_prepare);
                if (lw.q_norm) |qn| ops.encodeQkNorm(sp.encoder, b.model, b.q_buf, qn, c.heads, c.head_dim, 1);
                if (lw.k_norm) |kn| ops.encodeQkNorm(sp.encoder, b.model, b.k_buf, kn, c.kv_heads, c.head_dim, 1);
                if (lw.q_norm != null or lw.k_norm != null) sp.encoder.barrier();

                const use_local = (lw.kind == .sliding_attention) and (b.model.rope_local_inv_freq != null);
                const inv_buf = if (use_local) b.model.rope_local_inv_freq.? else b.model.rope_inv_freq;
                const rargs: dk.RopeTblArgs = .{
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .head_dim = c.head_dim,
                    .rot_dim = c.rot_dim,
                    .pos = pos,
                    .max_seq = cache.capacity,
                    .mscale = if (use_local) 1.0 else c.rope_mscale,
                    .no_rope = @intFromBool(lw.no_rope),
                };
                sp.encoder.setPipeline(k.rope_kv_tbl);
                sp.encoder.setBuffer(b.q_buf, 0, 0);
                sp.encoder.setBuffer(b.k_buf, 0, 1);
                sp.encoder.setBuffer(b.v_buf, 0, 2);
                sp.encoder.setBuffer(cache.k_buf, kv_off, 3);
                sp.encoder.setBuffer(cache.v_buf, kv_off, 4);
                sp.encoder.setBuffer(inv_buf, 0, 5);
                sp.encoder.setValue(rargs, 6);
                sp.encoder.dispatchThreads(mtl.Size.of(c.head_dim / 2, c.heads + c.kv_heads, 1), mtl.Size.of(@min(c.head_dim / 2, 64), 1, 1));
                sp.encoder.barrier();
                try sp.end();
            }
            {
                var sp = profile.begin(prof, e0, .attention);
                const aargs: dk.AttnArgs = .{
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .head_dim = c.head_dim,
                    .seq_len = pos + 1,
                    .max_seq = cache.capacity,
                    .scale = attn_scale,
                    .window = if (lw.kind == .sliding_attention) c.sliding_window else 0,
                    .softcap = c.attn_logit_softcapping,
                };
                sp.encoder.setPipeline(k.gqa_attn);
                sp.encoder.setBuffer(b.q_buf, 0, 0);
                sp.encoder.setBuffer(cache.k_buf, kv_off, 1);
                sp.encoder.setBuffer(cache.v_buf, kv_off, 2);
                sp.encoder.setBuffer(b.attn_out, 0, 3);
                sp.encoder.setValue(aargs, 4);
                sp.encoder.dispatchGroups(mtl.Size.of(c.heads, 1, 1), mtl.Size.of(@import("day0_admit.zig").attention_threads, 1, 1));
                sp.encoder.barrier();
                if (c.attn_output_gate) {
                    sp.encoder.setPipeline(k.apply_attn_gate);
                    sp.encoder.setBuffer(b.attn_out, 0, 0);
                    sp.encoder.setBuffer(b.q_gate_buf.?, 0, 1);
                    sp.encoder.setValue(dk.SplitGateArgs{ .heads = c.heads, .head_dim = c.head_dim, .rows = 1 }, 2);
                    sp.encoder.dispatchThreads(mtl.Size.of(c.head_dim, c.heads, 1), mtl.Size.of(@min(c.head_dim, 64), 1, 1));
                    sp.encoder.barrier();
                }
                try sp.end();
            }
            // Output projection
            {
                var sp = profile.begin(prof, e0, .dense);
                ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.attn_out, 0, lw.o_w.?, lw.o_b, b.residual, 0, c.hidden, q_dim);
                sp.encoder.barrier();
                try sp.end();
            }
        }

        // 6. Post-attention norm & residual handling
        const ffn_in = switch (c.norm_layout) {
            .pre_norm => blk: {
                var sp = profile.begin(prof, e0, .norm);
                if (fused) {
                    ops.encodeFusedAddNorm(sp.encoder, b.model, b.myelin, b.hidden, 0, b.residual, 0, lw.post_norm, lw.post_norm_b, b.hidden, 0, b.norm_out, 0, 1);
                } else {
                    ops.encodeAdd(sp.encoder, b.model, b.hidden, 0, b.residual, 0, b.hidden, 0, c.hidden);
                    sp.encoder.barrier();
                    ops.encodeNorm(sp.encoder, b.model, b.hidden, 0, lw.post_norm, lw.post_norm_b, b.norm_out, 0, c.hidden, 1);
                }
                sp.encoder.barrier();
                try sp.end();
                break :blk b.norm_out;
            },
            .sandwich => blk: {
                var sp = profile.begin(prof, e0, .norm);
                ops.encodeNorm(sp.encoder, b.model, b.residual, 0, lw.post_norm, lw.post_norm_b, b.residual, 0, c.hidden, 1);
                sp.encoder.barrier();
                if (fused) {
                    ops.encodeFusedAddNorm(sp.encoder, b.model, b.myelin, b.hidden, 0, b.residual, 0, lw.pre_ffn_norm.?, lw.pre_ffn_norm_b, b.hidden, 0, b.norm_out, 0, 1);
                } else {
                    ops.encodeAdd(sp.encoder, b.model, b.hidden, 0, b.residual, 0, b.hidden, 0, c.hidden);
                    sp.encoder.barrier();
                    ops.encodeNorm(sp.encoder, b.model, b.hidden, 0, lw.pre_ffn_norm.?, lw.pre_ffn_norm_b, b.norm_out, 0, c.hidden, 1);
                }
                sp.encoder.barrier();
                try sp.end();
                break :blk b.norm_out;
            },
            .post_only => blk: {
                var sp = profile.begin(prof, e0, .norm);
                ops.encodeNorm(sp.encoder, b.model, b.residual, 0, lw.post_norm, lw.post_norm_b, b.residual, 0, c.hidden, 1);
                sp.encoder.barrier();
                ops.encodeAdd(sp.encoder, b.model, b.hidden, 0, b.residual, 0, b.hidden, 0, c.hidden);
                sp.encoder.barrier();
                try sp.end();
                break :blk b.hidden;
            },
        };

        // 7 & 8. FFN: Top-K MoE (+ optional shared expert) OR Dense MLP
        if (lw.moe != null) {
            var sp = profile.begin(prof, e0, .experts);
            ops.encodeMoeRow(sp.encoder, b.model, b.myelin, lw, ffn_in, 0, b.moe_logits, b.moe_ids, b.moe_weights, b.mlp_gate, b.mlp_up, b.mlp_act, b.moe_exp_out, b.residual, 0);
            try sp.end();
        } else {
            const gw = lw.gate_w.?;
            const uw = lw.up_w.?;
            const dw = lw.down_w.?;
            const can_fuse_silu = fused and c.act == .silu and lw.gate_b == null and lw.up_b == null;
            if (can_fuse_silu and gw == .bf16 and uw == .bf16) {
                var sp = profile.begin(prof, e0, .dense);
                const d = b.myelin.observeAndDispatchDay0(.day0_gate_up, c.hidden, c.intermediate, 16, 0, dk.gate_up_source, k.fused_gate_up_silu, 1);
                const tg = d.launch.resolveTg(64, 1, 1);
                const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
                const cols_per_tg = sgs * @max(1, d.launch.cols_per_sg);
                sp.encoder.setPipeline(d.pipe);
                if (d.launch.tgem_bytes > 0) sp.encoder.setThreadgroupMemory(d.launch.tgem_bytes, 0);
                sp.encoder.setBuffer(ffn_in, 0, 0);
                sp.encoder.setBuffer(gw.bf16.buf, gw.bf16.off, 1);
                sp.encoder.setBuffer(uw.bf16.buf, uw.bf16.off, 2);
                sp.encoder.setBuffer(b.mlp_act, 0, 3);
                sp.encoder.setValue(dk.GemvArgs{ .n = c.intermediate, .k = c.hidden, .has_bias = 0 }, 4);
                sp.encoder.dispatchGroups(mtl.Size.of((c.intermediate + cols_per_tg - 1) / cols_per_tg, 1, 1), tg);
                sp.encoder.barrier();
                try sp.end();
            } else if (can_fuse_silu and gw == .quant and uw == .quant and gw.quant.bits == uw.quant.bits and gw.quant.group == uw.quant.group) {
                var sp = profile.begin(prof, e0, .dense);
                const gq = gw.quant;
                const uq = uw.quant;
                const d = b.myelin.observeAndDispatchDay0(.day0_qmv_gate_up, c.hidden, c.intermediate, gq.bits, gq.group, dqk.qmv_gate_up_source, b.model.quant_kernels.qmv_gate_up, 1);
                const tg = d.launch.resolveTg(64, 1, 1);
                const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
                const cols_per_tg = sgs * @max(1, d.launch.cols_per_sg);
                sp.encoder.setPipeline(d.pipe);
                if (d.launch.tgem_bytes > 0) sp.encoder.setThreadgroupMemory(d.launch.tgem_bytes, 0);
                sp.encoder.setBuffer(ffn_in, 0, 0);
                sp.encoder.setBuffer(gq.w.buf, gq.w.off, 1);
                sp.encoder.setBuffer(gq.scales.buf, gq.scales.off, 2);
                sp.encoder.setBuffer(gq.biases.buf, gq.biases.off, 3);
                sp.encoder.setBuffer(uq.w.buf, uq.w.off, 4);
                sp.encoder.setBuffer(uq.scales.buf, uq.scales.off, 5);
                sp.encoder.setBuffer(uq.biases.buf, uq.biases.off, 6);
                sp.encoder.setBuffer(b.mlp_act, 0, 7);
                sp.encoder.setValue(dqk.QmvArgs{ .n = c.intermediate, .k = c.hidden, .bits = gq.bits, .group = gq.group, .has_bias = 0 }, 8);
                sp.encoder.dispatchGroups(mtl.Size.of((c.intermediate + cols_per_tg - 1) / cols_per_tg, 1, 1), tg);
                sp.encoder.barrier();
                try sp.end();
            } else {
                {
                    var sp = profile.begin(prof, e0, .dense);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, ffn_in, 0, gw, lw.gate_b, b.mlp_gate, 0, c.intermediate, c.hidden);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, ffn_in, 0, uw, lw.up_b, b.mlp_up, 0, c.intermediate, c.hidden);
                    sp.encoder.barrier();
                    try sp.end();
                }
                {
                    var sp = profile.begin(prof, e0, .activation);
                    ops.encodeActMul(sp.encoder, b.model, b.myelin, b.mlp_gate, b.mlp_up, b.mlp_act, c.intermediate, 1);
                    sp.encoder.barrier();
                    try sp.end();
                }
            }
            {
                var sp = profile.begin(prof, e0, .dense);
                ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.mlp_act, 0, dw, lw.down_b, b.residual, 0, c.hidden, c.intermediate);
                sp.encoder.barrier();
                try sp.end();
            }
        }

        // Post-FFN norm for sandwich & post_only layouts.
        if (c.norm_layout == .sandwich) {
            var sp = profile.begin(prof, e0, .norm);
            ops.encodeNorm(sp.encoder, b.model, b.residual, 0, lw.post_ffn_norm.?, lw.post_ffn_norm_b, b.residual, 0, c.hidden, 1);
            sp.encoder.barrier();
            try sp.end();
        } else if (c.norm_layout == .post_only) {
            var sp = profile.begin(prof, e0, .norm);
            ops.encodeNorm(sp.encoder, b.model, b.residual, 0, lw.post_ffn_norm.?, lw.post_ffn_norm_b, b.residual, 0, c.hidden, 1);
            sp.encoder.barrier();
            ops.encodeAdd(sp.encoder, b.model, b.hidden, 0, b.residual, 0, b.hidden, 0, c.hidden);
            sp.encoder.barrier();
            try sp.end();
        }
    }

    // 9. Final residual + norm + LM head + logit post-processing + GPU argmax
    if (compute_logits) {
        {
            var sp = profile.begin(prof, e0, .norm);
            if (c.norm_layout == .post_only) {
                ops.encodeNorm(sp.encoder, b.model, b.hidden, 0, b.model.final_norm, b.model.final_norm_b, b.norm_out, 0, c.hidden, 1);
            } else if (fused) {
                ops.encodeFusedAddNorm(sp.encoder, b.model, b.myelin, b.hidden, 0, b.residual, 0, b.model.final_norm, b.model.final_norm_b, b.hidden, 0, b.norm_out, 0, 1);
            } else {
                ops.encodeAdd(sp.encoder, b.model, b.hidden, 0, b.residual, 0, b.hidden, 0, c.hidden);
                sp.encoder.barrier();
                ops.encodeNorm(sp.encoder, b.model, b.hidden, 0, b.model.final_norm, b.model.final_norm_b, b.norm_out, 0, c.hidden, 1);
            }
            sp.encoder.barrier();
            try sp.end();
        }
        {
            var sp = profile.begin(prof, e0, .dense);
            ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.norm_out, 0, b.model.lm_head, null, cache.logits, 0, c.vocab, c.hidden);
            ops.encodeLogitPost(sp.encoder, b.model, cache.logits);
            ops.encodeArgmax(sp.encoder, b.model, cache.logits, b.argmax_vals, b.argmax_ids, cache.argmax_out);
            try sp.end();
        }
    }

    e0.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        b.decode_replay.markBroken();
        return error.GpuFailed;
    }

    if (profiling) {
        b.profile_trace.enabled = false;
        b.profile_trace.rounds = 1;
        b.myelin.state.mutex.lockUncancelable(b.myelin.io);
        b.myelin.state.model_profile.captureFromTrace(&b.profile_trace, st.nowMs(b.myelin.io));
        b.myelin.state.mutex.unlock(b.myelin.io);
    } else if (is_decode) {
        b.myelin.endRound(1, false, cb.gpuSeconds());
    }
}
