//! Day-0 Universal Block Graph lanes.Backend: BF16 & MLX 4/8-bit, QK-Norm, Top-K MoE, Unfused Oracle vs 0-ULP Turbo.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const profile = @import("../gpu_profile.zig");
const dm = @import("day0_model.zig");
const dk = @import("day0_kernels.zig");
const dpk = @import("day0_prefill_kernels.zig");
const dqk = @import("day0_quant_kernels.zig");
const dp = @import("day0_prefill.zig");
const ops = @import("day0_ops.zig");
const rt = @import("runtime.zig");
const st = @import("state.zig");
const be = lanes.backend;
const Allocator = std.mem.Allocator;

pub const Cache = struct {
    k_buf: mtl.Buffer,
    v_buf: mtl.Buffer,
    logits: mtl.Buffer,
    capacity: u32,
    len: u32 = 0,
    layer_stride_bytes: usize,

    pub fn init(device: mtl.Device, cfg: dm.Day0Config, capacity: u32) !Cache {
        const layer_bytes = @as(usize, cfg.kv_heads) * capacity * cfg.head_dim * 2;
        const total = layer_bytes * cfg.layers;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const kb = try device.buffer(total, opts);
        errdefer kb.deinit();
        const vb = try device.buffer(total, opts);
        errdefer vb.deinit();
        const lb = try device.buffer(@as(usize, cfg.vocab) * 2, opts);
        return .{ .k_buf = kb, .v_buf = vb, .logits = lb, .capacity = capacity, .layer_stride_bytes = layer_bytes };
    }

    pub fn deinit(c: *Cache) void {
        c.logits.deinit();
        c.v_buf.deinit();
        c.k_buf.deinit();
    }
};

pub const Day0Backend = struct {
    gpa: Allocator,
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    capacity: u32,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *Cache) = .empty,
    tok_id_buf: mtl.Buffer,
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
    values: []f32,
    tokens: [256]u32 = @splat(0),
    next_tok: u64 = 0,
    decode_steps: u64 = 0,
    auto_profiled: bool = false,
    profile_trace: profile.Trace,
    prefill_scratch: ?dp.PrefillScratch = null,

    pub fn init(gpa: Allocator, model: *dm.Day0Model, myelin: *rt.Myelin, capacity: u32) !*Day0Backend {
        const c = model.cfg;
        const dev = model.device;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const h_bytes = @as(usize, c.hidden) * 2;
        const q_bytes = @as(usize, c.heads) * c.head_dim * 2;
        const kv_bytes = @as(usize, c.kv_heads) * c.head_dim * 2;
        const m_dim = @max(c.intermediate, c.moe_intermediate);
        const m_bytes = @as(usize, m_dim) * 2;
        const e_bytes = @as(usize, @max(c.experts, 16)) * 2;

        const b = try gpa.create(Day0Backend);
        errdefer gpa.destroy(b);
        b.* = .{
            .gpa = gpa,
            .model = model,
            .myelin = myelin,
            .capacity = capacity,
            .tok_id_buf = try dev.buffer(16, opts),
            .hidden = try dev.buffer(h_bytes, opts),
            .residual = try dev.buffer(h_bytes, opts),
            .norm_out = try dev.buffer(h_bytes, opts),
            .q_buf = try dev.buffer(q_bytes, opts),
            .k_buf = try dev.buffer(kv_bytes, opts),
            .v_buf = try dev.buffer(kv_bytes, opts),
            .attn_out = try dev.buffer(q_bytes, opts),
            .mlp_gate = try dev.buffer(m_bytes, opts),
            .mlp_up = try dev.buffer(m_bytes, opts),
            .mlp_act = try dev.buffer(m_bytes, opts),
            .moe_logits = try dev.buffer(e_bytes, opts),
            .moe_ids = try dev.buffer(64, opts),
            .moe_weights = try dev.buffer(64, opts),
            .moe_exp_out = try dev.buffer(h_bytes, opts),
            .values = try gpa.alloc(f32, c.vocab),
            .profile_trace = .{ .queue = model.queue, .enabled = false, .report_every = 0 },
        };
        return b;
    }

    pub fn deinit(b: *Day0Backend) void {
        var it = b.caches.valueIterator();
        while (it.next()) |c| {
            c.*.deinit();
            b.gpa.destroy(c.*);
        }
        b.caches.deinit(b.gpa);
        b.gpa.free(b.values);
        if (b.prefill_scratch) |*ps| ps.deinit();
        inline for (.{ b.moe_exp_out, b.moe_weights, b.moe_ids, b.moe_logits, b.mlp_act, b.mlp_up, b.mlp_gate, b.attn_out, b.v_buf, b.k_buf, b.q_buf, b.norm_out, b.residual, b.hidden, b.tok_id_buf }) |buf| buf.deinit();
        b.gpa.destroy(b);
    }

    pub fn facts(_: *const Day0Backend) lanes.Model {
        return .{
            .exact_width = 1,
            .gpu_tokens = false,
            .hidden_rows = false,
            .batch_rows = 1,
            .mtp = false,
            .speculate = false,
            .speculate_early = false,
            .drafts = 1,
            .max_streams = 1,
            .streams_exact = true,
        };
    }

    pub fn backend(b: *Day0Backend) be.Backend {
        return .{
            .ptr = b,
            .vtable = &.{
                .prefill = prefillFn,
                .first = firstFn,
                .first_masked = firstMaskedFn,
                .queue = queueFn,
                .read = readFn,
                .verify = verifyFn,
                .keep = keepFn,
                .draft = draftFn,
                .release = releaseFn,
                .first_row = firstRowFn,
                .held = heldFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Day0Backend {
        return @ptrCast(@alignCast(ptr));
    }

    /// Runs one token at `pos` through Day-0 Universal (BF16 or MLX 4/8-bit, QK-Norm, dense or Top-K MoE).
    pub fn forwardToken(b: *Day0Backend, cache: *Cache, token_id: u32, pos: u32, compute_logits: bool, is_decode: bool) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const c = b.model.cfg;
        const k = &b.model.kernels;
        const fused = b.myelin.state.currentMode() == .myelin;
        const q_dim = c.heads * c.head_dim;
        const kv_dim = c.kv_heads * c.head_dim;

        var profiling = false;
        if (is_decode) {
            _ = b.myelin.beginRound();
            b.decode_steps += 1;
            const want = b.myelin.state.profile_requested.swap(false, .acq_rel) or (!b.auto_profiled and b.decode_steps >= 2);
            if (want) {
                b.auto_profiled = true;
                b.profile_trace = .{ .queue = b.model.queue, .enabled = true, .report_every = 0 };
                profiling = true;
            }
        }
        const prof: ?*profile.Trace = if (profiling) &b.profile_trace else null;

        const cb = b.model.queue.commandBuffer();
        const e0 = cb.compute(.serial);

        // 1. Token embedding (BF16 or MLX 4/8-bit affine)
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
                },
                .quant => {
                    b.tok_id_buf.slice(u32, 1)[0] = token_id;
                    ops.encodeEmbedRows(sp.encoder, b.model, null, b.tok_id_buf, b.hidden, 1);
                },
            }
            sp.encoder.barrier();
            try sp.end();
        }

        const norm_args: dk.NormArgs = .{ .hidden = c.hidden, .rows = 1, .eps = c.eps };
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        for (b.model.layers, 0..) |lw, li| {
            // 2. Input RMSNorm
            {
                var sp = profile.begin(prof, e0, .norm);
                if (li == 0) {
                    encodeNorm(sp.encoder, k.rms_norm, b.hidden, lw.in_norm, b.norm_out, norm_args);
                } else if (fused) {
                    b.encodeFusedAddNorm(sp.encoder, b.hidden, b.residual, lw.in_norm, b.hidden, b.norm_out, norm_args);
                } else {
                    encodeAdd(sp.encoder, k.add, b.hidden, b.residual, b.hidden, c.hidden);
                    encodeNorm(sp.encoder, k.rms_norm, b.hidden, lw.in_norm, b.norm_out, norm_args);
                }
                sp.encoder.barrier();
                try sp.end();
            }

            // 3. Q / K / V projections (fused QKV on BF16 Turbo; generic LinearWeight for quant/unfused)
            {
                var sp = profile.begin(prof, e0, .dense);
                if (fused and lw.q_w == .bf16 and lw.k_w == .bf16 and lw.v_w == .bf16) {
                    const qa: dk.FusedQkvArgs = .{
                        .q_dim = q_dim,
                        .kv_dim = kv_dim,
                        .k = c.hidden,
                        .has_q_bias = @intFromBool(lw.q_b != null),
                        .has_k_bias = @intFromBool(lw.k_b != null),
                        .has_v_bias = @intFromBool(lw.v_b != null),
                    };
                    sp.encoder.setPipeline(k.fused_qkv);
                    sp.encoder.setBuffer(b.norm_out, 0, 0);
                    sp.encoder.setBuffer(lw.q_w.bf16.buf, lw.q_w.bf16.off, 1);
                    sp.encoder.setBuffer(lw.k_w.bf16.buf, lw.k_w.bf16.off, 2);
                    sp.encoder.setBuffer(lw.v_w.bf16.buf, lw.v_w.bf16.off, 3);
                    if (lw.q_b) |bs| sp.encoder.setBuffer(bs.buf, bs.off, 4) else sp.encoder.setBuffer(b.model.zero_bias, 0, 4);
                    if (lw.k_b) |bs| sp.encoder.setBuffer(bs.buf, bs.off, 5) else sp.encoder.setBuffer(b.model.zero_bias, 0, 5);
                    if (lw.v_b) |bs| sp.encoder.setBuffer(bs.buf, bs.off, 6) else sp.encoder.setBuffer(b.model.zero_bias, 0, 6);
                    sp.encoder.setBuffer(b.q_buf, 0, 7);
                    sp.encoder.setBuffer(b.k_buf, 0, 8);
                    sp.encoder.setBuffer(b.v_buf, 0, 9);
                    sp.encoder.setValue(qa, 10);
                    sp.encoder.dispatchGroups(mtl.Size.of((q_dim + 2 * kv_dim + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
                } else {
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.norm_out, 0, lw.q_w, lw.q_b, b.q_buf, 0, q_dim, c.hidden);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.norm_out, 0, lw.k_w, lw.k_b, b.k_buf, 0, kv_dim, c.hidden);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.norm_out, 0, lw.v_w, lw.v_b, b.v_buf, 0, kv_dim, c.hidden);
                }
                sp.encoder.barrier();
                try sp.end();
            }

            // 4. Optional QK-Norm + RoPE + KV write + GQA Attention
            const kv_off = li * cache.layer_stride_bytes;
            {
                var sp = profile.begin(prof, e0, .attention_prepare);
                if (lw.q_norm) |qn| ops.encodeQkNorm(sp.encoder, &b.model.quant_kernels, b.q_buf, qn, c.heads, c.head_dim, 1, c.eps);
                if (lw.k_norm) |kn| ops.encodeQkNorm(sp.encoder, &b.model.quant_kernels, b.k_buf, kn, c.kv_heads, c.head_dim, 1, c.eps);
                if (lw.q_norm != null or lw.k_norm != null) sp.encoder.barrier();
                const rargs: dk.RopeKvArgs = .{
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .head_dim = c.head_dim,
                    .pos = pos,
                    .max_seq = cache.capacity,
                    .theta = c.rope_theta,
                    .rope_factor = c.rope_factor,
                    .low_freq = c.rope_low_freq,
                    .high_freq = c.rope_high_freq,
                    .orig_max_pos = c.rope_orig_max_pos,
                };
                sp.encoder.setPipeline(k.rope_kv);
                sp.encoder.setBuffer(b.q_buf, 0, 0);
                sp.encoder.setBuffer(b.k_buf, 0, 1);
                sp.encoder.setBuffer(b.v_buf, 0, 2);
                sp.encoder.setBuffer(cache.k_buf, kv_off, 3);
                sp.encoder.setBuffer(cache.v_buf, kv_off, 4);
                sp.encoder.setValue(rargs, 5);
                sp.encoder.dispatchThreads(mtl.Size.of(c.head_dim / 2, c.heads + c.kv_heads, 1), mtl.Size.of(@min(c.head_dim / 2, 64), 1, 1));
                sp.encoder.barrier();
                try sp.end();
            }
            {
                var sp = profile.begin(prof, e0, .attention);
                const aargs: dk.AttnArgs = .{ .heads = c.heads, .kv_heads = c.kv_heads, .head_dim = c.head_dim, .seq_len = pos + 1, .max_seq = cache.capacity, .scale = scale };
                sp.encoder.setPipeline(k.gqa_attn);
                sp.encoder.setBuffer(b.q_buf, 0, 0);
                sp.encoder.setBuffer(cache.k_buf, kv_off, 1);
                sp.encoder.setBuffer(cache.v_buf, kv_off, 2);
                sp.encoder.setBuffer(b.attn_out, 0, 3);
                sp.encoder.setValue(aargs, 4);
                sp.encoder.dispatchGroups(mtl.Size.of(c.heads, 1, 1), mtl.Size.of(@import("day0_admit.zig").attention_threads, 1, 1));
                sp.encoder.barrier();
                try sp.end();
            }

            // 5. Output projection
            {
                var sp = profile.begin(prof, e0, .dense);
                ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.attn_out, 0, lw.o_w, null, b.residual, 0, c.hidden, q_dim);
                sp.encoder.barrier();
                try sp.end();
            }

            // 6. Post-attention residual add + RMSNorm
            {
                var sp = profile.begin(prof, e0, .norm);
                if (fused) {
                    b.encodeFusedAddNorm(sp.encoder, b.hidden, b.residual, lw.post_norm, b.hidden, b.norm_out, norm_args);
                } else {
                    encodeAdd(sp.encoder, k.add, b.hidden, b.residual, b.hidden, c.hidden);
                    encodeNorm(sp.encoder, k.rms_norm, b.hidden, lw.post_norm, b.norm_out, norm_args);
                }
                sp.encoder.barrier();
                try sp.end();
            }

            // 7 & 8. FFN: Top-K MoE OR Dense SwiGLU (fused 0-ULP in Turbo mode for both BF16 & MLX 4/8-bit!)
            if (lw.moe != null) {
                var sp = profile.begin(prof, e0, .experts);
                ops.encodeMoeRow(sp.encoder, b.model, b.myelin, lw, b.norm_out, 0, b.moe_logits, b.moe_ids, b.moe_weights, b.mlp_gate, b.mlp_up, b.mlp_act, b.moe_exp_out, b.residual, 0);
                try sp.end();
            } else {
                const gw = lw.gate_w.?;
                const uw = lw.up_w.?;
                const dw = lw.down_w.?;
                if (fused and gw == .bf16 and uw == .bf16) {
                    var sp = profile.begin(prof, e0, .dense);
                    const d = b.myelin.observeAndDispatchOpen(.day0_gate_up, c.hidden, c.intermediate, false, dk.gate_up_source, k.fused_gate_up_silu, 1);
                    const tg = d.launch.resolveTg(64, 1, 1);
                    const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
                    sp.encoder.setPipeline(d.pipe);
                    if (d.launch.tgem_bytes > 0) sp.encoder.setThreadgroupMemory(d.launch.tgem_bytes, 0);
                    sp.encoder.setBuffer(b.norm_out, 0, 0);
                    sp.encoder.setBuffer(gw.bf16.buf, gw.bf16.off, 1);
                    sp.encoder.setBuffer(uw.bf16.buf, uw.bf16.off, 2);
                    sp.encoder.setBuffer(b.mlp_act, 0, 3);
                    sp.encoder.setValue(dk.GemvArgs{ .n = c.intermediate, .k = c.hidden, .has_bias = 0 }, 4);
                    sp.encoder.dispatchGroups(mtl.Size.of((c.intermediate + sgs - 1) / sgs, 1, 1), tg);
                    sp.encoder.barrier();
                    try sp.end();
                } else if (fused and gw == .quant and uw == .quant and gw.quant.bits == uw.quant.bits and gw.quant.group == uw.quant.group) {
                    var sp = profile.begin(prof, e0, .dense);
                    const gq = gw.quant;
                    const uq = uw.quant;
                    sp.encoder.setPipeline(b.model.quant_kernels.qmv_gate_up);
                    sp.encoder.setBuffer(b.norm_out, 0, 0);
                    sp.encoder.setBuffer(gq.w.buf, gq.w.off, 1);
                    sp.encoder.setBuffer(gq.scales.buf, gq.scales.off, 2);
                    sp.encoder.setBuffer(gq.biases.buf, gq.biases.off, 3);
                    sp.encoder.setBuffer(uq.w.buf, uq.w.off, 4);
                    sp.encoder.setBuffer(uq.scales.buf, uq.scales.off, 5);
                    sp.encoder.setBuffer(uq.biases.buf, uq.biases.off, 6);
                    sp.encoder.setBuffer(b.mlp_act, 0, 7);
                    sp.encoder.setValue(dqk.QmvArgs{ .n = c.intermediate, .k = c.hidden, .bits = gq.bits, .group = gq.group, .has_bias = 0 }, 8);
                    sp.encoder.dispatchGroups(mtl.Size.of((c.intermediate + 1) / 2, 1, 1), mtl.Size.of(64, 1, 1));
                    sp.encoder.barrier();
                    try sp.end();
                } else {
                    {
                        var sp = profile.begin(prof, e0, .dense);
                        ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.norm_out, 0, gw, null, b.mlp_gate, 0, c.intermediate, c.hidden);
                        ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.norm_out, 0, uw, null, b.mlp_up, 0, c.intermediate, c.hidden);
                        sp.encoder.barrier();
                        try sp.end();
                    }
                    {
                        var sp = profile.begin(prof, e0, .activation);
                        const d = b.myelin.observeAndDispatchOpen(.day0_silu_mul, c.intermediate, 1, false, dk.silu_mul_source, k.silu_mul, 1);
                        sp.encoder.setPipeline(d.pipe);
                        if (d.launch.tgem_bytes > 0) sp.encoder.setThreadgroupMemory(d.launch.tgem_bytes, 0);
                        sp.encoder.setBuffer(b.mlp_gate, 0, 0);
                        sp.encoder.setBuffer(b.mlp_up, 0, 1);
                        sp.encoder.setBuffer(b.mlp_act, 0, 2);
                        sp.encoder.setValue(c.intermediate, 3);
                        sp.encoder.dispatchThreads(mtl.Size.of(c.intermediate, 1, 1), d.launch.resolveTg(256, 1, 1));
                        sp.encoder.barrier();
                        try sp.end();
                    }
                }
                {
                    var sp = profile.begin(prof, e0, .dense);
                    ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.mlp_act, 0, dw, null, b.residual, 0, c.hidden, c.intermediate);
                    sp.encoder.barrier();
                    try sp.end();
                }
            }
        }

        // 9. Final residual + norm + LM head
        if (compute_logits) {
            {
                var sp = profile.begin(prof, e0, .norm);
                if (fused) {
                    b.encodeFusedAddNorm(sp.encoder, b.hidden, b.residual, b.model.final_norm, b.hidden, b.norm_out, norm_args);
                } else {
                    encodeAdd(sp.encoder, k.add, b.hidden, b.residual, b.hidden, c.hidden);
                    encodeNorm(sp.encoder, k.rms_norm, b.hidden, b.model.final_norm, b.norm_out, norm_args);
                }
                sp.encoder.barrier();
                try sp.end();
            }
            {
                var sp = profile.begin(prof, e0, .dense);
                ops.encodeLinearM1(sp.encoder, b.model, b.myelin, b.norm_out, 0, b.model.lm_head, null, cache.logits, 0, c.vocab, c.hidden);
                try sp.end();
            }
        }

        e0.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;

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

    fn encodeFusedAddNorm(b: *Day0Backend, e: mtl.ComputeEncoder, h: mtl.Buffer, r: mtl.Buffer, w: dm.Ref, ho: mtl.Buffer, xo: mtl.Buffer, args: dk.NormArgs) void {
        const d = b.myelin.observeAndDispatchOpen(.day0_add_norm, args.hidden, 1, false, dk.add_norm_source, b.model.kernels.fused_add_norm, 1);
        e.setPipeline(d.pipe);
        if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
        e.setBuffer(h, 0, 0);
        e.setBuffer(r, 0, 1);
        e.setBuffer(w.buf, w.off, 2);
        e.setBuffer(ho, 0, 3);
        e.setBuffer(xo, 0, 4);
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), d.launch.resolveTg(256, 1, 1));
    }

    fn encodeAdd(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, h: mtl.Buffer, r: mtl.Buffer, ho: mtl.Buffer, hidden: u32) void {
        e.setPipeline(pipe);
        e.setBuffer(h, 0, 0);
        e.setBuffer(r, 0, 1);
        e.setBuffer(ho, 0, 2);
        e.setValue(hidden, 3);
        e.dispatchThreads(mtl.Size.of(hidden, 1, 1), mtl.Size.of(@min(hidden, 256), 1, 1));
        e.barrier();
    }

    fn encodeNorm(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, x: mtl.Buffer, w: dm.Ref, xo: mtl.Buffer, args: dk.NormArgs) void {
        e.setPipeline(pipe);
        e.setBuffer(x, 0, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(xo, 0, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    fn draw(b: *Day0Backend, logits_u16: []const u16, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const s_opt = if (sampling) |t| (if (t.temperature > 0) t else null) else null;
        if (s_opt == null) {
            var best: usize = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (logits_u16, 0..) |w, id| {
                if (mask.len > 0 and !lanes.grammar.allows(mask, id)) continue;
                const v: f32 = @bitCast(@as(u32, w) << 16);
                if (v > best_v) {
                    best_v = v;
                    best = id;
                }
            }
            return @intCast(best);
        }
        for (logits_u16, b.values, 0..) |w, *v, id| {
            v.* = @bitCast(@as(u32, w) << 16);
            if (mask.len > 0 and !lanes.grammar.allows(mask, id)) v.* = -std.math.inf(f32);
        }
        return lanes.gpu_full.sample(b.gpa, b.values, s_opt.?, @intCast(position), null);
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const b = cast(ptr);
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > b.capacity) return error.InvalidDay0Prompt;
        const cap: u32 = @intCast(@min(b.capacity, ids.len + stream.max_new + 2));
        const cache = try b.gpa.create(Cache);
        errdefer b.gpa.destroy(cache);
        cache.* = try Cache.init(b.model.device, b.model.cfg, cap);
        errdefer cache.deinit();
        try b.caches.put(b.gpa, stream, cache);
        if (ids.len > 1) if (b.model.prefill_kernels) |*pk| {
            if (b.prefill_scratch == null) b.prefill_scratch = try dp.PrefillScratch.init(b.model.device, b.model.cfg, dpk.max_prefill_chunk);
            var off: usize = 0;
            while (off < ids.len) {
                if (stream.isCancelled()) return error.Cancelled;
                const take: usize = @min(ids.len - off, dpk.max_prefill_chunk);
                const is_last = off + take == ids.len;
                try dp.forwardChunk(b.model, b.myelin, pk, &b.prefill_scratch.?, cache.k_buf, cache.v_buf, cache.logits, cache.layer_stride_bytes, cache.capacity, ids[off .. off + take], @intCast(off), is_last);
                off += take;
                cache.len = @intCast(off);
                lanes.prefill_widths.completed(b.gpa, stream, take);
            }
            return;
        };
        for (ids, 0..) |tok, i| {
            if (stream.isCancelled()) return error.Cancelled;
            try b.forwardToken(cache, tok, @intCast(i), i + 1 == ids.len, false);
            cache.len = @intCast(i + 1);
            lanes.prefill_widths.completed(b.gpa, stream, 1);
        }
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        return firstMaskedFn(ptr, stream, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const b = cast(ptr);
        const cache = b.caches.get(stream) orelse return error.UnknownDay0Stream;
        const l = cache.logits.slice(u16, b.model.cfg.vocab);
        const h = b.next_tok;
        b.next_tok += 1;
        b.tokens[h % b.tokens.len] = try b.draw(l, stream.sampling, position, mask);
        return h;
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, f: be.Feed, position: u64) !u64 {
        const b = cast(ptr);
        const cache = b.caches.get(stream) orelse return error.UnknownDay0Stream;
        const tok = switch (f) {
            .handle => |h| b.tokens[h % b.tokens.len],
            .value => |v| v,
        };
        try b.forwardToken(cache, tok, cache.len, true, true);
        cache.len += 1;
        const l = cache.logits.slice(u16, b.model.cfg.vocab);
        const out = b.next_tok;
        b.next_tok += 1;
        b.tokens[out % b.tokens.len] = try b.draw(l, stream.sampling, position, &.{});
        return out;
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        return cast(ptr).tokens[handle % 256];
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const b = cast(ptr);
        const vocab = b.model.cfg.vocab;
        const words = (vocab + 31) / 32;
        for (windows, out) |w, o| {
            const cache = b.caches.get(w.stream) orelse return error.UnknownDay0Stream;
            try b.forwardToken(cache, w.pending, cache.len, true, true);
            cache.len += 1;
            const l = cache.logits.slice(u16, vocab);
            const mask = if (w.masks.len >= words) w.masks[0..words] else &.{};
            o.sampled[0] = try b.draw(l, w.stream.sampling, w.positions[0], mask);
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const b = cast(ptr);
        for (windows, paths) |w, path| {
            const cache = b.caches.get(w.stream) orelse return error.UnknownDay0Stream;
            if (path.len < w.rows() and cache.len >= w.rows() - path.len) cache.len -= @intCast(w.rows() - path.len);
        }
    }

    fn draftFn(_: *anyopaque, requests: []const be.DraftRequest) !void {
        for (requests) |r| if (r.depth != 0) return error.Day0NoDrafter;
    }
    fn heldFn(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
        if (out.len > 0) return error.Day0NoHeld;
    }

    fn firstRowFn(ptr: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
        const b = cast(ptr);
        const cache = b.caches.get(stream) orelse return error.UnknownDay0Stream;
        const l = cache.logits.slice(u16, b.model.cfg.vocab);
        var best: u32 = 0;
        var bv: f32 = -std.math.inf(f32);
        for (l, 0..) |w, i| {
            const v: f32 = @bitCast(@as(u32, w) << 16);
            if (v > bv) {
                bv = v;
                best = @intCast(i);
            }
        }
        return .{ .token = best, .logprob = 0 };
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const b = cast(ptr);
        if (b.caches.fetchRemove(stream)) |e| {
            e.value.deinit();
            b.gpa.destroy(e.value);
        }
    }
};
