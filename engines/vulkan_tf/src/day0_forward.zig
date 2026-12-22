//! Exact BF16/FP16 Day-0 Vulkan forward pass, prefill, generation, and live tuner hot-swap dispatch.
const std = @import("std");
const cg = @import("day0_codegen.zig");
const dm = @import("day0_model.zig");
const dpc = @import("day0_prefix_cache.zig");
const gpu = @import("gpu.zig");
const model_mod = @import("model.zig");
const os = @import("os.zig");
const samp_mod = @import("sampler.zig");

/// Runs one token at `pos` through Day-0 Vulkan (BF16/FP16 KV, GQA, QK-norm, output gate, pre/sandwich/post).
pub fn forwardToken(m: *dm.Day0Model, token_id: u32, pos: u32, compute_logits: bool) !void {
    const c = m.cfg;
    const s = &m.scratch;
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const attn_scale = c.effectiveAttnScale();
    const zero_addr = s.zero_buf.gpu_addr;

    const cb = m.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    switch (m.embed) {
        .dense => |ref| {
            enc.setPipeline(m.pipes.embed);
            enc.setAddr(ref.gpu_addr, 0);
            enc.setAddr(s.hidden.gpu_addr, 1);
            enc.setU32Pair(token_id, c.hidden, 2);
            enc.setF32Pair(c.scale_embeddings, c.eps, 3);
            enc.dispatchGroups(if (c.embed_rms_norm) 1 else (c.hidden + 255) / 256, 1, 1);
            enc.barrier();
        },
        .quant => return error.UnsupportedDay0Model,
    }

    for (m.layers) |lw| {
        if (lw.in_norm) |in_n| {
            encodeAddNorm(&enc, m, s.hidden.gpu_addr, zero_addr, in_n.gpu_addr, optAddr(lw.in_norm_b, zero_addr), s.hidden.gpu_addr, s.norm_out.gpu_addr, c.hidden, 1, c.eps, 1.0, false, lw.in_norm_b != null);
        }

        const attn_in = if (lw.in_norm != null) s.norm_out.gpu_addr else s.hidden.gpu_addr;
        if (lw.kind != .linear_attention) {
            if (lw.q_w) |qw| try encodeLinear(&enc, m, attn_in, qw, optAddr(lw.q_b, zero_addr), s.q_buf.gpu_addr, q_dim, c.hidden, lw.q_b != null);
            if (lw.k_w) |kw| try encodeLinear(&enc, m, attn_in, kw, optAddr(lw.k_b, zero_addr), s.k_buf.gpu_addr, kv_dim, c.hidden, lw.k_b != null);
            if (lw.v_w) |vw| try encodeLinear(&enc, m, attn_in, vw, optAddr(lw.v_b, zero_addr), s.v_buf.gpu_addr, kv_dim, c.hidden, lw.v_b != null);

            var gate_mode: u32 = 0;
            if (lw.attn_gate_w) |gw| {
                const gate_n: u32 = if (lw.attn_gate_per_head) c.heads else q_dim;
                try encodeLinear(&enc, m, attn_in, gw, optAddr(lw.attn_gate_b, zero_addr), s.attn_gate.gpu_addr, gate_n, c.hidden, lw.attn_gate_b != null);
                gate_mode = if (lw.attn_gate_per_head) 2 else 1;
            }
            enc.barrier();

            if (lw.q_norm) |qn| {
                const q_dim_n = if (c.q_norm_full) q_dim else c.head_dim;
                const q_rows = if (c.q_norm_full) @as(u32, 1) else c.heads;
                encodeAddNorm(&enc, m, s.q_buf.gpu_addr, zero_addr, qn.gpu_addr, zero_addr, s.q_buf.gpu_addr, s.q_buf.gpu_addr, q_dim_n, q_rows, c.eps, 1.0, false, false);
            }
            if (lw.k_norm) |kn| {
                const k_dim_n = if (c.q_norm_full) kv_dim else c.head_dim;
                const k_rows = if (c.q_norm_full) @as(u32, 1) else c.kv_heads;
                encodeAddNorm(&enc, m, s.k_buf.gpu_addr, zero_addr, kn.gpu_addr, zero_addr, s.k_buf.gpu_addr, s.k_buf.gpu_addr, k_dim_n, k_rows, c.eps, 1.0, false, false);
            }

            const kv_off = @as(u64, lw.kv_slot) * m.kv.layer_stride_bytes;
            const k_layer = m.kv.k_buf.gpu_addr + kv_off;
            const v_layer = m.kv.v_buf.gpu_addr + kv_off;
            const rope_buf = if (lw.kind == .sliding_attention) (m.rope_local_inv_freq orelse m.rope_inv_freq) else m.rope_inv_freq;
            const rope_addr = rope_buf.gpu_addr;

            enc.setPipeline(m.pipes.rope_kv);
            enc.setAddr(s.q_buf.gpu_addr, 0);
            enc.setAddr(s.k_buf.gpu_addr, 1);
            enc.setAddr(s.v_buf.gpu_addr, 2);
            enc.setAddr(k_layer, 3);
            enc.setAddr(v_layer, 4);
            enc.setAddr(rope_addr, 5);
            enc.setU32Pair(c.heads, c.kv_heads, 6);
            enc.setU32Pair(c.head_dim, c.rot_dim, 7);
            enc.setU32Pair(pos, m.kv.capacity, 8);
            enc.setF32U32(c.rope_mscale, @intFromBool(lw.no_rope), 9);
            enc.setF32Pair(c.eps, c.qk_scale_factor, 10);
            enc.dispatchGroups(if (c.weightless_qk_norm) 1 else (c.head_dim / 2 + 63) / 64, c.heads + c.kv_heads, 1);
            enc.barrier();

            const win: u32 = if (lw.kind == .sliding_attention) c.sliding_window else 0;
            if (m.pipes.t_attn) |ti| {
                if (m.tuner.activePipeline(ti)) |pipe| {
                    m.tuner.recordCall(ti);
                    enc.setPipeline(pipe);
                    enc.setAddr(s.q_buf.gpu_addr, 0);
                    enc.setAddr(k_layer, 1);
                    enc.setAddr(v_layer, 2);
                    enc.setAddr(s.attn_out.gpu_addr, 3);
                    enc.setAddr(if (gate_mode != 0) s.attn_gate.gpu_addr else zero_addr, 4);
                    enc.setU32Pair(c.heads, c.kv_heads, 5);
                    enc.setU32Pair(c.head_dim, pos + 1, 6);
                    enc.setU32Pair(m.kv.capacity, win, 7);
                    enc.setF32Pair(attn_scale, c.attn_logit_softcapping, 8);
                    enc.setU32Pair(gate_mode, 0, 9);
                    enc.dispatchGroups(c.heads, 1, 1);
                    enc.barrier();
                }
            }

            if (lw.o_w) |ow| {
                try encodeLinear(&enc, m, s.attn_out.gpu_addr, ow, optAddr(lw.o_b, zero_addr), s.residual.gpu_addr, c.hidden, q_dim, lw.o_b != null);
                enc.barrier();
            }
        } else if (lw.linear_attn) |la_w| {
            const la = c.linear_attn orelse return error.UnsupportedDay0Model;
            if (lw.linear_slot >= c.linear_layers) return error.UnsupportedDay0Model;
            const conv_states = m.kv.conv_states orelse return error.UnsupportedDay0Model;
            const delta_states = m.kv.delta_states orelse return error.UnsupportedDay0Model;
            const gdn_conv = m.pipes.gdn_conv orelse return error.UnsupportedDay0Model;
            const gdn_step = m.pipes.gdn_step orelse return error.UnsupportedDay0Model;
            const gdn_norm_gate = m.pipes.gdn_norm_gate orelse return error.UnsupportedDay0Model;
            const qkv_d = 2 * la.key_heads * la.key_dim + la.val_heads * la.val_dim;
            const dv_d = la.val_heads * la.val_dim;
            try encodeLinear(&enc, m, attn_in, la_w.in_proj_qkv, zero_addr, s.gdn_qkv.gpu_addr, qkv_d, c.hidden, false);
            try encodeLinear(&enc, m, attn_in, la_w.in_proj_z, zero_addr, s.gdn_z.gpu_addr, dv_d, c.hidden, false);
            try encodeLinear(&enc, m, attn_in, la_w.in_proj_a, zero_addr, s.gdn_a.gpu_addr, la.val_heads, c.hidden, false);
            try encodeLinear(&enc, m, attn_in, la_w.in_proj_b, zero_addr, s.gdn_b.gpu_addr, la.val_heads, c.hidden, false);
            enc.barrier();

            const cs_addr = conv_states.gpu_addr + @as(u64, lw.linear_slot) * m.kv.conv_stride_bytes;
            const ds_addr = delta_states.gpu_addr + @as(u64, lw.linear_slot) * m.kv.delta_stride_bytes;
            enc.setPipeline(gdn_conv);
            enc.setAddr(s.gdn_qkv.gpu_addr, 0);
            enc.setAddr(la_w.conv_w.gpu_addr, 1);
            enc.setAddr(optAddr(la_w.conv_b, zero_addr), 2);
            enc.setAddr(cs_addr, 3);
            enc.setAddr(s.gdn_qkv_act.gpu_addr, 4);
            enc.setU32Pair(1, qkv_d, 5);
            enc.setU32Pair(la.conv_kernel, @intFromBool(la_w.conv_b != null), 6);
            enc.dispatchGroups((qkv_d + 127) / 128, 1, 1);
            enc.barrier();

            enc.setPipeline(gdn_step);
            enc.setAddr(s.gdn_qkv_act.gpu_addr, 0);
            enc.setAddr(s.gdn_a.gpu_addr, 1);
            enc.setAddr(s.gdn_b.gpu_addr, 2);
            enc.setAddr(la_w.a_log.gpu_addr, 3);
            enc.setAddr(la_w.dt_bias.gpu_addr, 4);
            enc.setAddr(ds_addr, 5);
            enc.setAddr(s.gdn_rec.gpu_addr, 6);
            enc.setU32Pair(1, la.key_heads, 7);
            enc.setU32Pair(la.val_heads, la.key_dim, 8);
            enc.setU32Pair(la.val_dim, 0, 9);
            enc.dispatchGroups(la.val_heads, la.val_dim, 1);
            enc.barrier();

            enc.setPipeline(gdn_norm_gate);
            enc.setAddr(s.gdn_rec.gpu_addr, 0);
            enc.setAddr(s.gdn_z.gpu_addr, 1);
            enc.setAddr(la_w.norm_w.gpu_addr, 2);
            enc.setAddr(s.gdn_out.gpu_addr, 3);
            enc.setU32Pair(1, la.val_heads, 4);
            enc.setU32Pair(la.val_dim, 0, 5);
            enc.setF32Pair(c.eps, 0.0, 6);
            enc.dispatchGroups(la.val_heads, 1, 1);
            enc.barrier();

            try encodeLinear(&enc, m, s.gdn_out.gpu_addr, la_w.out_proj, zero_addr, s.residual.gpu_addr, c.hidden, dv_d, false);
            enc.barrier();
        } else return error.UnsupportedDay0Model;

        const post_eps = if (c.post_norm_eps > 0.0) c.post_norm_eps else c.eps;
        switch (c.norm_layout) {
            .pre_norm => {
                encodeAddNorm(&enc, m, s.hidden.gpu_addr, s.residual.gpu_addr, lw.post_norm.gpu_addr, optAddr(lw.post_norm_b, zero_addr), s.hidden.gpu_addr, s.norm_out.gpu_addr, c.hidden, 1, post_eps, c.residual_scale, true, lw.post_norm_b != null);
            },
            .sandwich => {
                encodeAddNorm(&enc, m, s.residual.gpu_addr, zero_addr, lw.post_norm.gpu_addr, optAddr(lw.post_norm_b, zero_addr), s.residual.gpu_addr, s.residual.gpu_addr, c.hidden, 1, post_eps, 1.0, false, lw.post_norm_b != null);
                if (lw.pre_ffn_norm) |pfn| {
                    encodeAddNorm(&enc, m, s.hidden.gpu_addr, s.residual.gpu_addr, pfn.gpu_addr, optAddr(lw.pre_ffn_norm_b, zero_addr), s.hidden.gpu_addr, s.norm_out.gpu_addr, c.hidden, 1, c.eps, c.residual_scale, true, lw.pre_ffn_norm_b != null);
                }
            },
            .post_only => {
                encodeAddNorm(&enc, m, s.residual.gpu_addr, zero_addr, lw.post_norm.gpu_addr, optAddr(lw.post_norm_b, zero_addr), s.residual.gpu_addr, s.residual.gpu_addr, c.hidden, 1, post_eps, 1.0, false, lw.post_norm_b != null);
                encodeAddNorm(&enc, m, s.hidden.gpu_addr, s.residual.gpu_addr, lw.post_norm.gpu_addr, zero_addr, s.hidden.gpu_addr, s.norm_out.gpu_addr, c.hidden, 1, c.eps, c.residual_scale, true, false);
            },
        }

        const mlp_in = if (c.norm_layout == .post_only) s.hidden.gpu_addr else s.norm_out.gpu_addr;
        if (lw.gate_w) |gw| {
            try encodeLinear(&enc, m, mlp_in, gw, optAddr(lw.gate_b, zero_addr), s.mlp_gate.gpu_addr, c.intermediate, c.hidden, lw.gate_b != null);
            if (lw.up_w) |uw| {
                try encodeLinear(&enc, m, mlp_in, uw, optAddr(lw.up_b, zero_addr), s.mlp_up.gpu_addr, c.intermediate, c.hidden, lw.up_b != null);
            }
            enc.barrier();

            enc.setPipeline(m.pipes.act_mul);
            enc.setAddr(s.mlp_gate.gpu_addr, 0);
            enc.setAddr(s.mlp_up.gpu_addr, 1);
            enc.setAddr(s.mlp_act.gpu_addr, 2);
            enc.setU32Pair(c.intermediate, 0, 3);
            enc.dispatchGroups((c.intermediate + 255) / 256, 1, 1);
            enc.barrier();

            if (lw.down_w) |dw| {
                try encodeLinear(&enc, m, s.mlp_act.gpu_addr, dw, optAddr(lw.down_b, zero_addr), s.residual.gpu_addr, c.hidden, c.intermediate, lw.down_b != null);
                enc.barrier();
            }

            if (lw.post_ffn_norm) |pff| {
                encodeAddNorm(&enc, m, s.residual.gpu_addr, zero_addr, pff.gpu_addr, optAddr(lw.post_ffn_norm_b, zero_addr), s.residual.gpu_addr, s.residual.gpu_addr, c.hidden, 1, post_eps, 1.0, false, lw.post_ffn_norm_b != null);
            }
            encodeAddNorm(&enc, m, s.hidden.gpu_addr, s.residual.gpu_addr, m.final_norm.gpu_addr, optAddr(m.final_norm_b, zero_addr), s.hidden.gpu_addr, s.norm_out.gpu_addr, c.hidden, 1, c.eps, c.residual_scale, true, m.final_norm_b != null);
        } else return error.UnsupportedDay0Model;
    }

    if (compute_logits) {
        if (m.pipes.final_norm_plain) |fp| {
            encodeNormPipe(&enc, fp, s.hidden.gpu_addr, zero_addr, m.final_norm.gpu_addr, optAddr(m.final_norm_b, zero_addr), s.hidden.gpu_addr, s.norm_out.gpu_addr, c.hidden, 1, c.eps, 1.0, false, m.final_norm_b != null);
        } else {
            encodeAddNorm(&enc, m, s.hidden.gpu_addr, zero_addr, m.final_norm.gpu_addr, optAddr(m.final_norm_b, zero_addr), s.hidden.gpu_addr, s.norm_out.gpu_addr, c.hidden, 1, c.eps, 1.0, false, m.final_norm_b != null);
        }
        try encodeLinear(&enc, m, s.norm_out.gpu_addr, m.lm_head, zero_addr, s.logits.gpu_addr, c.vocab, c.hidden, false);
        enc.barrier();

        const lscale = c.effectiveLogitScale();
        if (lscale != 1.0 or c.final_logit_softcapping > 0.0) {
            enc.setPipeline(m.pipes.logit_post);
            enc.setAddr(s.logits.gpu_addr, 0);
            enc.setU32Pair(c.vocab, 0, 1);
            enc.setF32Pair(lscale, c.final_logit_softcapping, 2);
            enc.dispatchGroups((c.vocab + 255) / 256, 1, 1);
            enc.barrier();
        }

        enc.setPipeline(m.pipes.argmax);
        enc.setAddr(s.logits.gpu_addr, 0);
        enc.setAddr(s.argmax_out.gpu_addr, 1);
        enc.setU32Pair(c.vocab, 0, 2);
        enc.dispatchGroups(1, 1, 1);
    }

    enc.end();
    try cb.commit();
    try m.ctx.waitIdle();
    m.kv.pos = pos + 1;
    m.last_infer_ns = os.nowNs();
}

/// Prefills `prompt_ids` into the exact BF16/FP16 KV cache and returns the first greedy token id.
pub fn prefill(m: *dm.Day0Model, prompt_ids: []const u32) !u32 {
    m.reset();
    return prefillFrom(m, prompt_ids, 0);
}

/// Prefills suffix `prompt_ids[start_pos..]` into `m.kv` starting at `start_pos`.
pub fn prefillFrom(m: *dm.Day0Model, prompt_ids: []const u32, start_pos: u32) !u32 {
    for (prompt_ids[start_pos..], start_pos..) |tid, i| {
        try forwardToken(m, tid, @intCast(i), i + 1 == prompt_ids.len);
    }
    return try readArgmax(m);
}

/// Decodes one token at current KV position and returns the next greedy token id.
pub fn step(m: *dm.Day0Model, tok: u32) !u32 {
    try forwardToken(m, tok, m.kv.pos, true);
    return try readArgmax(m);
}

/// Full Day-0 generation loop with greedy GPU argmax or CPU sampling + idle-time 0-ULP kernel evolution.
pub fn generate(
    m: *dm.Day0Model,
    prompt_ids: []const u32,
    opts: model_mod.GenOptions,
    cb: model_mod.TokenCallback,
    ud: ?*anyopaque,
) !model_mod.GenStats {
    return generateWithCache(m, prompt_ids, opts, null, cb, ud);
}

/// Day-0 generation with optional bit-exact multi-turn prefix cache reuse (enabled by default in server mode).
pub fn generateWithCache(
    m: *dm.Day0Model,
    prompt_ids: []const u32,
    opts: model_mod.GenOptions,
    cache: ?*dpc.Day0PrefixCache,
    cb: model_mod.TokenCallback,
    ud: ?*anyopaque,
) !model_mod.GenStats {
    if (prompt_ids.len == 0) return .{};
    const is_greedy = opts.sampling.temperature <= 1e-6;
    const t0 = os.nowMs();
    var cached_tokens: u32 = 0;
    var next_tok: u32 = 0;
    if (cache) |pc| {
        const hit = try pc.preparePrefill(m, prompt_ids, !is_greedy);
        cached_tokens = hit.cached_tokens;
        if (hit.exact_next_tok) |tok| {
            next_tok = tok;
        } else {
            next_tok = prefillFrom(m, prompt_ids, hit.start_pos) catch |err| {
                pc.invalidateLive();
                return err;
            };
            pc.commitPrompt(m, prompt_ids, next_tok);
        }
    } else {
        next_tok = try prefill(m, prompt_ids);
    }
    const tp_end = os.nowMs();
    const prefill_ms = tp_end - t0;

    var rng = samp_mod.Rng.init(opts.sampling.seed);
    if (!is_greedy) next_tok = try sampleCurrentLogits(m, opts.sampling, &rng);

    var fed_tokens: std.ArrayList(u32) = .empty;
    defer fed_tokens.deinit(m.a);
    var generated: u32 = 0;
    const td0 = os.nowMs();
    while (generated < opts.max_tokens) {
        if (opts.stop_on_eos and m.cfg.isEos(next_tok)) break;
        generated += 1;
        if (cb) |f| {
            if (!f(ud, next_tok)) break;
        }
        if (generated >= opts.max_tokens or m.kv.pos >= m.max_context) break;
        forwardToken(m, next_tok, m.kv.pos, true) catch |err| {
            if (cache) |pc| pc.invalidateLive();
            return err;
        };
        if (cache != null) fed_tokens.append(m.a, next_tok) catch {};
        next_tok = if (is_greedy) try readArgmax(m) else try sampleCurrentLogits(m, opts.sampling, &rng);
    }
    const decode_ms = os.nowMs() - td0;
    if (cache) |pc| {
        if (fed_tokens.items.len > 0) pc.commitGenerated(m, fed_tokens.items);
    }
    const dec_tps = if (generated > 1 and decode_ms > 0.0)
        @as(f64, @floatFromInt(generated - 1)) / (decode_ms / 1000.0)
    else
        0.0;

    _ = m.tuner.stepGpu(m.a, m.ctx, os.nowNs(), m.last_infer_ns, false) catch false;

    return .{
        .prompt_tokens = @intCast(prompt_ids.len),
        .completion_tokens = generated,
        .cached_tokens = cached_tokens,
        .prefill_ms = prefill_ms,
        .decode_ms = decode_ms,
        .total_ms = prefill_ms + decode_ms,
        .tok_per_sec = dec_tps,
    };
}

pub fn readArgmax(m: *dm.Day0Model) !u32 {
    m.ctx.invalidateMapped(m.scratch.argmax_out, 0, 4);
    const ptr = m.scratch.argmax_out.ptr orelse return error.UnsupportedDay0Model;
    return std.mem.readInt(u32, ptr[0..4], .little);
}

fn sampleCurrentLogits(m: *dm.Day0Model, sp: samp_mod.SamplingParams, rng: *samp_mod.Rng) !u32 {
    const n = m.cfg.vocab;
    m.ctx.invalidateMapped(m.scratch.logits, 0, @as(usize, n) * 2);
    const raw = m.scratch.logits.slice(u16, n);
    if (m.cfg.dtype == .f16) {
        const tmp = try m.a.alloc(f32, n);
        defer m.a.free(tmp);
        for (raw, 0..) |bits, i| tmp[i] = @floatCast(@as(f16, @bitCast(bits)));
        const top = samp_mod.argmaxF32(tmp);
        return samp_mod.sampleLogits(m.a, tmp, top.id, top.max_val, sp, rng);
    }
    const top = samp_mod.argmaxBf16(raw);
    return samp_mod.sampleLogitsBf16(m.a, raw, top.id, top.max_val, sp, rng);
}

fn optAddr(ref_opt: ?gpu.BufferRef, fallback: u64) u64 {
    return if (ref_opt) |r| r.gpu_addr else fallback;
}

fn encodeNormPipe(
    enc: *gpu.Encoder,
    pipe: gpu.Pipeline,
    h: u64,
    r: u64,
    w: u64,
    bias: u64,
    ho: u64,
    xo: u64,
    hidden: u32,
    rows: u32,
    eps: f32,
    res_scale: f32,
    has_r: bool,
    has_bias: bool,
) void {
    enc.setPipeline(pipe);
    enc.setAddr(h, 0);
    enc.setAddr(r, 1);
    enc.setAddr(w, 2);
    enc.setAddr(bias, 3);
    enc.setAddr(ho, 4);
    enc.setAddr(xo, 5);
    enc.setU32Pair(hidden, rows, 6);
    enc.setF32Pair(eps, res_scale, 7);
    enc.setU32Pair(@intFromBool(has_r), @intFromBool(has_bias), 8);
    enc.dispatchGroups(1, rows, 1);
    enc.barrier();
}

fn encodeAddNorm(
    enc: *gpu.Encoder,
    m: *dm.Day0Model,
    h: u64,
    r: u64,
    w: u64,
    bias: u64,
    ho: u64,
    xo: u64,
    hidden: u32,
    rows: u32,
    eps: f32,
    res_scale: f32,
    has_r: bool,
    has_bias: bool,
) void {
    const ti = m.pipes.t_add_norm orelse return;
    const pipe = m.tuner.activePipeline(ti) orelse return;
    m.tuner.recordCall(ti);
    encodeNormPipe(enc, pipe, h, r, w, bias, ho, xo, hidden, rows, eps, res_scale, has_r, has_bias);
}

fn encodeLinear(
    enc: *gpu.Encoder,
    m: *dm.Day0Model,
    x_addr: u64,
    lw: dm.LinearWeight,
    bias_addr: u64,
    y_addr: u64,
    n_dim: u32,
    k_dim: u32,
    has_bias: bool,
) !void {
    switch (lw) {
        .dense => |ref| {
            var pipe = m.pipes.gemv_scalar_fallback;
            var g = cg.baselineGenome(.{ .kind = .day0_gemv, .k = k_dim, .n = n_dim, .dtype = m.cfg.dtype }, m.tuner.caps);
            g.vec4_loads = false;
            if (m.pipes.findDenseTarget(k_dim, n_dim)) |ti| {
                const cand_g = m.tuner.activeGenome(ti);
                if (!cand_g.vec4_loads or (k_dim % 4) == 0) {
                    if (m.tuner.activePipeline(ti)) |tp| {
                        pipe = tp;
                        g = cand_g;
                        m.tuner.recordCall(ti);
                    }
                }
            }
            enc.setPipeline(pipe);
            enc.setAddr(x_addr, 0);
            enc.setAddr(ref.gpu_addr, 1);
            enc.setAddr(bias_addr, 2);
            enc.setAddr(y_addr, 3);
            enc.setU32Pair(n_dim, k_dim, 4);
            enc.setU32Pair(@intFromBool(has_bias), 0, 5);
            const d = cg.dispatchGeometry(.{ .kind = .day0_gemv, .k = k_dim, .n = n_dim, .dtype = m.cfg.dtype }, g, 1);
            enc.dispatchGroups(d[0], d[1], d[2]);
        },
        .quant => |q| {
            const ti = m.pipes.findQuantTarget(q.format, q.bits, q.group, k_dim, n_dim) orelse return error.UnsupportedDay0Model;
            const pipe = m.tuner.activePipeline(ti) orelse return error.UnsupportedDay0Model;
            const g = m.tuner.activeGenome(ti);
            m.tuner.recordCall(ti);
            enc.setPipeline(pipe);
            enc.setAddr(x_addr, 0);
            enc.setAddr(q.w.gpu_addr, 1);
            enc.setAddr(q.scales.gpu_addr, 2);
            enc.setAddr(q.biases.gpu_addr, 3);
            enc.setAddr(bias_addr, 4);
            enc.setAddr(y_addr, 5);
            enc.setU32Pair(n_dim, k_dim, 6);
            enc.setU32Pair(@intFromBool(has_bias), 0, 7);
            const d = cg.dispatchGeometry(.{ .kind = .day0_qmv, .k = k_dim, .n = n_dim, .dtype = m.cfg.dtype, .quant_fmt = q.format, .bits = q.bits, .group = q.group }, g, 1);
            enc.dispatchGroups(d[0], d[1], d[2]);
        },
    }
}
