//! Shared Day-0 Metal dispatch helpers: Open-Kernel LaunchSpec, Norms, QK-Norm, GatedDeltaNet, MoE, Argmax.
const std = @import("std");
const mtl = @import("metal");
const dm = @import("day0_model.zig");
const dk = @import("day0_kernels.zig");
const dpk = @import("day0_prefill_kernels.zig");
const dqk = @import("day0_quant_kernels.zig");
const ddk = @import("day0_deltanet_kernels.zig");
const rt = @import("runtime.zig");

pub const argmax_blocks: u32 = 64;

pub fn encodeLinearM1(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    x: mtl.Buffer,
    x_off: usize,
    w: dm.LinearWeight,
    bias: ?dm.Ref,
    y: mtl.Buffer,
    y_off: usize,
    n: u32,
    k: u32,
) void {
    switch (w) {
        .bf16 => |ref| {
            const d = myelin.observeAndDispatchDay0(.day0_gemv, k, n, 16, 0, dk.gemv_source, model.kernels.gemv_bf16, 1);
            e.setPipeline(d.pipe);
            if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
            const tg = d.launch.resolveTg(128, 1, 1);
            const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
            const cols_per_tg = sgs * @max(1, d.launch.cols_per_sg);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(ref.buf, ref.off, 1);
            if (bias) |bs| e.setBuffer(bs.buf, bs.off, 2) else e.setBuffer(model.zero_bias, 0, 2);
            e.setBuffer(y, y_off, 3);
            e.setValue(dk.GemvArgs{ .n = n, .k = k, .has_bias = @intFromBool(bias != null) }, 4);
            e.dispatchGroups(mtl.Size.of((n + cols_per_tg - 1) / cols_per_tg, 1, 1), tg);
        },
        .quant => |q| {
            const d = myelin.observeAndDispatchDay0(.day0_qmv, k, n, q.bits, q.group, dqk.qmv_source, model.quant_kernels.qmv_affine, 1);
            e.setPipeline(d.pipe);
            if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
            const tg = d.launch.resolveTg(128, 1, 1);
            const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
            const cols_per_tg = sgs * @max(1, d.launch.cols_per_sg);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(q.w.buf, q.w.off, 1);
            e.setBuffer(q.scales.buf, q.scales.off, 2);
            e.setBuffer(q.biases.buf, q.biases.off, 3);
            if (bias) |bs| e.setBuffer(bs.buf, bs.off, 4) else e.setBuffer(model.zero_bias, 0, 4);
            e.setBuffer(y, y_off, 5);
            e.setValue(dqk.QmvArgs{ .n = n, .k = k, .bits = q.bits, .group = q.group, .has_bias = @intFromBool(bias != null) }, 6);
            e.dispatchGroups(mtl.Size.of((n + cols_per_tg - 1) / cols_per_tg, 1, 1), tg);
        },
    }
}

pub fn encodeLinearRows(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    pk: *const dpk.PrefillKernels,
    x: mtl.Buffer,
    w: dm.LinearWeight,
    bias: ?dm.Ref,
    y: mtl.Buffer,
    m: u32,
    n: u32,
    k: u32,
    fused: bool,
) void {
    switch (w) {
        .bf16 => |ref| {
            const args: dpk.GemmArgs = .{ .m = m, .n = n, .k = k, .has_bias = @intFromBool(bias != null) };
            if (fused) {
                const d = myelin.observeAndDispatchDay0(.day0_gemm, k, n, 16, 0, pk.activeGemmSource(), pk.gemm_turbo, m);
                e.setPipeline(d.pipe);
                if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
                const tile_n = d.launch.resolveTileN(64);
                const tile_m = d.launch.resolveTileM(32);
                e.setBuffer(x, 0, 0);
                e.setBuffer(ref.buf, ref.off, 1);
                if (bias) |bs| e.setBuffer(bs.buf, bs.off, 2) else e.setBuffer(model.zero_bias, 0, 2);
                e.setBuffer(y, 0, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of((n + tile_n - 1) / tile_n, (m + tile_m - 1) / tile_m, 1), d.launch.resolveTg(128, 1, 1));
            } else {
                e.setPipeline(pk.gemm_base);
                e.setBuffer(x, 0, 0);
                e.setBuffer(ref.buf, ref.off, 1);
                if (bias) |bs| e.setBuffer(bs.buf, bs.off, 2) else e.setBuffer(model.zero_bias, 0, 2);
                e.setBuffer(y, 0, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of((n + 31) / 32, (m + 15) / 16, 1), mtl.Size.of(32, 1, 1));
            }
        },
        .quant => |q| {
            const d = myelin.observeAndDispatchDay0(.day0_qmm, k, n, q.bits, q.group, dqk.qmm_source, model.quant_kernels.qmm_affine, m);
            e.setPipeline(d.pipe);
            if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
            const tg = d.launch.resolveTg(128, 1, 1);
            const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
            const cols_per_tg = sgs * @max(1, d.launch.cols_per_sg);
            const rows_per_tg: u32 = if (d.launch.has_tile and d.launch.tile_m > 0) d.launch.tile_m else if (d.launch.tile_m >= 1 and d.launch.tile_m <= 16) d.launch.tile_m else 4;
            e.setBuffer(x, 0, 0);
            e.setBuffer(q.w.buf, q.w.off, 1);
            e.setBuffer(q.scales.buf, q.scales.off, 2);
            e.setBuffer(q.biases.buf, q.biases.off, 3);
            if (bias) |bs| e.setBuffer(bs.buf, bs.off, 4) else e.setBuffer(model.zero_bias, 0, 4);
            e.setBuffer(y, 0, 5);
            e.setValue(dqk.QmmArgs{ .m = m, .n = n, .k = k, .bits = q.bits, .group = q.group, .has_bias = @intFromBool(bias != null) }, 6);
            e.dispatchGroups(mtl.Size.of((n + cols_per_tg - 1) / cols_per_tg, (m + rows_per_tg - 1) / rows_per_tg, 1), tg);
        },
    }
}

pub fn encodeNorm(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    x: mtl.Buffer,
    x_off: usize,
    w: dm.Ref,
    b: ?dm.Ref,
    xo: mtl.Buffer,
    xo_off: usize,
    width: u32,
    rows: u32,
) void {
    if (model.cfg.usePlainNorm() and b == null) {
        e.setPipeline(model.kernels.rms_norm);
        e.setBuffer(x, x_off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(xo, xo_off, 2);
        e.setValue(dk.NormArgs{ .hidden = width, .rows = rows, .eps = model.cfg.eps }, 3);
        e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(256, 1, 1));
    } else {
        const flags = (@as(u32, @intFromBool(model.cfg.norm_add_one))) | (@as(u32, @intFromBool(b != null or model.cfg.is_layernorm)) << 1);
        e.setPipeline(model.kernels.rms_norm_ext);
        e.setBuffer(x, x_off, 0);
        e.setBuffer(w.buf, w.off, 1);
        if (b) |bs| e.setBuffer(bs.buf, bs.off, 2) else e.setBuffer(model.zero_bias, 0, 2);
        e.setBuffer(xo, xo_off, 3);
        e.setValue(dk.NormExtArgs{ .hidden = width, .rows = rows, .eps = model.cfg.eps, .flags = flags, .res_scale = 1.0 }, 4);
        e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(256, 1, 1));
    }
}

pub fn encodeAdd(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    h: mtl.Buffer,
    h_off: usize,
    r: mtl.Buffer,
    r_off: usize,
    ho: mtl.Buffer,
    ho_off: usize,
    total: u32,
) void {
    if (model.cfg.residual_scale == 1.0) {
        e.setPipeline(model.kernels.add);
        e.setBuffer(h, h_off, 0);
        e.setBuffer(r, r_off, 1);
        e.setBuffer(ho, ho_off, 2);
        e.setValue(total, 3);
        e.dispatchThreads(mtl.Size.of(total, 1, 1), mtl.Size.of(@min(total, 256), 1, 1));
    } else {
        e.setPipeline(model.kernels.add_scaled);
        e.setBuffer(h, h_off, 0);
        e.setBuffer(r, r_off, 1);
        e.setBuffer(ho, ho_off, 2);
        e.setValue(dk.AddScaledArgs{ .total = total, .res_scale = model.cfg.residual_scale }, 3);
        e.dispatchThreads(mtl.Size.of(total, 1, 1), mtl.Size.of(@min(total, 256), 1, 1));
    }
}

/// Residual add + norm in one kernel; routes standard RMSNorm through OpenKind.day0_add_norm.
pub fn encodeFusedAddNorm(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    h: mtl.Buffer,
    h_off: usize,
    r: mtl.Buffer,
    r_off: usize,
    w: dm.Ref,
    b: ?dm.Ref,
    ho: mtl.Buffer,
    ho_off: usize,
    xo: mtl.Buffer,
    xo_off: usize,
    rows: u32,
) void {
    const hidden = model.cfg.hidden;
    if (model.cfg.usePlainNorm() and b == null) {
        const d = myelin.observeAndDispatchDay0(.day0_add_norm, hidden, 1, 16, 0, dk.add_norm_source, model.kernels.fused_add_norm, rows);
        e.setPipeline(d.pipe);
        if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
        e.setBuffer(h, h_off, 0);
        e.setBuffer(r, r_off, 1);
        e.setBuffer(w.buf, w.off, 2);
        e.setBuffer(ho, ho_off, 3);
        e.setBuffer(xo, xo_off, 4);
        e.setValue(dk.NormArgs{ .hidden = hidden, .rows = rows, .eps = model.cfg.eps }, 5);
        e.dispatchGroups(mtl.Size.of(1, rows, 1), d.launch.resolveTg(256, 1, 1));
    } else {
        const flags = (@as(u32, @intFromBool(model.cfg.norm_add_one))) | (@as(u32, @intFromBool(b != null or model.cfg.is_layernorm)) << 1);
        e.setPipeline(model.kernels.fused_add_norm_ext);
        e.setBuffer(h, h_off, 0);
        e.setBuffer(r, r_off, 1);
        e.setBuffer(w.buf, w.off, 2);
        if (b) |bs| e.setBuffer(bs.buf, bs.off, 3) else e.setBuffer(model.zero_bias, 0, 3);
        e.setBuffer(ho, ho_off, 4);
        e.setBuffer(xo, xo_off, 5);
        e.setValue(dk.NormExtArgs{ .hidden = hidden, .rows = rows, .eps = model.cfg.eps, .flags = flags, .res_scale = model.cfg.residual_scale }, 6);
        e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(256, 1, 1));
    }
}

pub fn encodeActMul(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    g: mtl.Buffer,
    u: mtl.Buffer,
    out: mtl.Buffer,
    width: u32,
    rows: u32,
) void {
    const total = width * rows;
    if (model.cfg.act == .silu) {
        const d = myelin.observeAndDispatchDay0(.day0_silu_mul, width, 1, 16, 0, dk.silu_mul_source, model.kernels.silu_mul, rows);
        e.setPipeline(d.pipe);
        if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
        e.setBuffer(g, 0, 0);
        e.setBuffer(u, 0, 1);
        e.setBuffer(out, 0, 2);
        e.setValue(total, 3);
        e.dispatchThreads(mtl.Size.of(total, 1, 1), d.launch.resolveTg(256, 1, 1));
    } else {
        e.setPipeline(model.kernels.act_mul);
        e.setBuffer(g, 0, 0);
        e.setBuffer(u, 0, 1);
        e.setBuffer(out, 0, 2);
        e.setValue(dk.ActMulArgs{ .n = total, .act = @backingInt(model.cfg.act) }, 3);
        e.dispatchThreads(mtl.Size.of(total, 1, 1), mtl.Size.of(256, 1, 1));
    }
}

pub fn encodeQkNorm(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    buf: mtl.Buffer,
    w: dm.Ref,
    heads: u32,
    head_dim: u32,
    rows: u32,
) void {
    if (model.cfg.q_norm_full) {
        encodeNorm(e, model, buf, 0, w, null, buf, 0, heads * head_dim, rows);
        return;
    }
    e.setPipeline(model.quant_kernels.qk_norm);
    e.setBuffer(buf, 0, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setValue(dqk.QkNormArgs{
        .heads = heads,
        .head_dim = head_dim,
        .rows = rows,
        .eps = model.cfg.eps,
        .flags = @intFromBool(model.cfg.norm_add_one),
    }, 2);
    e.dispatchGroups(mtl.Size.of(heads, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn encodeEmbedRows(e: mtl.ComputeEncoder, model: *dm.Day0Model, pk: ?*const dpk.PrefillKernels, ids_buf: mtl.Buffer, out: mtl.Buffer, m: u32) void {
    const h = model.cfg.hidden;
    switch (model.embed) {
        .bf16 => |ref| {
            e.setPipeline(pk.?.embed_rows);
            e.setBuffer(ref.buf, ref.off, 0);
            e.setBuffer(ids_buf, 0, 1);
            e.setBuffer(out, 0, 2);
            e.setValue(dpk.EmbedRowsArgs{ .m = m, .hidden = h }, 3);
            e.dispatchThreads(mtl.Size.of(h, m, 1), mtl.Size.of(@min(h, 256), 1, 1));
        },
        .quant => |q| {
            e.setPipeline(model.quant_kernels.embed_quant);
            e.setBuffer(q.w.buf, q.w.off, 0);
            e.setBuffer(q.scales.buf, q.scales.off, 1);
            e.setBuffer(q.biases.buf, q.biases.off, 2);
            e.setBuffer(ids_buf, 0, 3);
            e.setBuffer(out, 0, 4);
            e.setValue(dqk.QEmbedArgs{ .m = m, .hidden = h, .bits = q.bits, .group = q.group }, 5);
            e.dispatchThreads(mtl.Size.of(h, m, 1), mtl.Size.of(@min(h, 256), 1, 1));
        },
    }
    if (model.cfg.scale_embeddings != 1.0) {
        e.barrier();
        const total = m * h;
        e.setPipeline(model.kernels.scale_bf16);
        e.setBuffer(out, 0, 0);
        e.setValue(dk.ScaleArgs{ .total = total, .scale = model.cfg.scale_embeddings }, 1);
        e.dispatchThreads(mtl.Size.of(total, 1, 1), mtl.Size.of(@min(total, 256), 1, 1));
    }
}

pub fn encodeLogitPost(e: mtl.ComputeEncoder, model: *dm.Day0Model, logits: mtl.Buffer) void {
    const c = model.cfg;
    if (c.final_logit_softcapping <= 0.0 and c.logits_scaling == 1.0) return;
    e.barrier();
    e.setPipeline(model.kernels.logit_post);
    e.setBuffer(logits, 0, 0);
    e.setValue(dk.LogitPostArgs{
        .vocab = c.vocab,
        .softcap = c.final_logit_softcapping,
        .inv_scaling = 1.0 / c.logits_scaling,
    }, 1);
    e.dispatchThreads(mtl.Size.of(c.vocab, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeArgmax(e: mtl.ComputeEncoder, model: *dm.Day0Model, logits: mtl.Buffer, block_vals: mtl.Buffer, block_ids: mtl.Buffer, out_id: mtl.Buffer) void {
    const args: dk.ArgmaxArgs = .{ .vocab = model.cfg.vocab, .blocks = argmax_blocks };
    e.barrier();
    e.setPipeline(model.kernels.argmax_stage1);
    e.setBuffer(logits, 0, 0);
    e.setBuffer(block_vals, 0, 1);
    e.setBuffer(block_ids, 0, 2);
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(argmax_blocks, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    e.setPipeline(model.kernels.argmax_stage2);
    e.setBuffer(block_vals, 0, 0);
    e.setBuffer(block_ids, 0, 1);
    e.setBuffer(out_id, 0, 2);
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

/// Runs GatedDeltaNet linear_attention layer for m >= 1 tokens (decode M=1 or chunked prefill M>1).
pub fn encodeDeltaNet(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    pk_opt: ?*const dpk.PrefillKernels,
    lw: dm.LayerWeights,
    x: mtl.Buffer,
    m: u32,
    conv_state: mtl.Buffer,
    conv_off: usize,
    delta_state: mtl.Buffer,
    delta_off: usize,
    gdn_qkv: mtl.Buffer,
    gdn_qkv_act: mtl.Buffer,
    gdn_z: mtl.Buffer,
    gdn_a: mtl.Buffer,
    gdn_b: mtl.Buffer,
    gdn_y: mtl.Buffer,
    gdn_out: mtl.Buffer,
    res_out: mtl.Buffer,
    fused: bool,
) void {
    const la_cfg = model.cfg.linear_attn.?;
    const law = lw.linear_attn.?;
    const dnk = &model.deltanet_kernels.?;
    const dk_tot = la_cfg.key_heads * la_cfg.key_dim;
    const dv_tot = la_cfg.val_heads * la_cfg.val_dim;
    const conv_dim = 2 * dk_tot + dv_tot;
    const h = model.cfg.hidden;

    // 1. Linear projections
    if (m == 1) {
        encodeLinearM1(e, model, myelin, x, 0, law.in_proj_qkv, null, gdn_qkv, 0, conv_dim, h);
        encodeLinearM1(e, model, myelin, x, 0, law.in_proj_z, null, gdn_z, 0, dv_tot, h);
        encodeLinearM1(e, model, myelin, x, 0, law.in_proj_a, null, gdn_a, 0, la_cfg.val_heads, h);
        encodeLinearM1(e, model, myelin, x, 0, law.in_proj_b, null, gdn_b, 0, la_cfg.val_heads, h);
    } else {
        const pk = pk_opt.?;
        encodeLinearRows(e, model, myelin, pk, x, law.in_proj_qkv, null, gdn_qkv, m, conv_dim, h, fused);
        encodeLinearRows(e, model, myelin, pk, x, law.in_proj_z, null, gdn_z, m, dv_tot, h, fused);
        encodeLinearRows(e, model, myelin, pk, x, law.in_proj_a, null, gdn_a, m, la_cfg.val_heads, h, fused);
        encodeLinearRows(e, model, myelin, pk, x, law.in_proj_b, null, gdn_b, m, la_cfg.val_heads, h, fused);
    }
    e.barrier();

    // 2. Causal depthwise conv1d + SiLU (updates per-stream conv_state in place)
    e.setPipeline(dnk.conv_silu);
    e.setBuffer(gdn_qkv, 0, 0);
    e.setBuffer(law.conv_w.buf, law.conv_w.off, 1);
    if (law.conv_b) |cb| e.setBuffer(cb.buf, cb.off, 2) else e.setBuffer(model.zero_bias, 0, 2);
    e.setBuffer(conv_state, conv_off, 3);
    e.setBuffer(gdn_qkv_act, 0, 4);
    e.setValue(ddk.ConvSiluArgs{ .m = m, .conv_dim = conv_dim, .taps = la_cfg.conv_kernel, .has_bias = @intFromBool(law.conv_b != null) }, 5);
    e.dispatchThreads(mtl.Size.of(conv_dim, 1, 1), mtl.Size.of(@min(conv_dim, 256), 1, 1));
    e.barrier();

    // 3. Q/K RMS-L2 norm + decay/beta + FP32 delta state update
    e.setPipeline(dnk.gdn_step);
    e.setBuffer(gdn_qkv_act, 0, 0);
    e.setBuffer(gdn_a, 0, 1);
    e.setBuffer(gdn_b, 0, 2);
    e.setBuffer(law.a_log.buf, law.a_log.off, 3);
    e.setBuffer(law.dt_bias.buf, law.dt_bias.off, 4);
    e.setBuffer(delta_state, delta_off, 5);
    e.setBuffer(gdn_y, 0, 6);
    e.setValue(ddk.GdnStepArgs{ .m = m, .nk = la_cfg.key_heads, .nv = la_cfg.val_heads, .dk = la_cfg.key_dim, .dv = la_cfg.val_dim }, 7);
    e.dispatchGroups(mtl.Size.of(la_cfg.val_heads, la_cfg.val_dim, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    // 4. Per-head gated RMSNorm * SiLU(z)
    e.setPipeline(dnk.norm_gate);
    e.setBuffer(gdn_y, 0, 0);
    e.setBuffer(gdn_z, 0, 1);
    e.setBuffer(law.norm_w.buf, law.norm_w.off, 2);
    e.setBuffer(gdn_out, 0, 3);
    e.setValue(ddk.GdnNormGateArgs{ .m = m, .nv = la_cfg.val_heads, .dv = la_cfg.val_dim, .eps = model.cfg.eps }, 4);
    e.dispatchGroups(mtl.Size.of(la_cfg.val_heads, m, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    // 5. Output projection
    if (m == 1) {
        encodeLinearM1(e, model, myelin, gdn_out, 0, law.out_proj, null, res_out, 0, h, dv_tot);
    } else {
        encodeLinearRows(e, model, myelin, pk_opt.?, gdn_out, law.out_proj, null, res_out, m, h, dv_tot, fused);
    }
    e.barrier();
}

/// Executes GPU-routed Top-K MoE FFN (plus optional shared expert) for one token row with zero CPU sync.
pub fn encodeMoeRow(
    e: mtl.ComputeEncoder,
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    lw: dm.LayerWeights,
    x: mtl.Buffer,
    x_off: usize,
    moe_logits: mtl.Buffer,
    moe_ids: mtl.Buffer,
    moe_weights: mtl.Buffer,
    mlp_gate: mtl.Buffer,
    mlp_up: mtl.Buffer,
    mlp_act: mtl.Buffer,
    exp_out: mtl.Buffer,
    res_out: mtl.Buffer,
    res_off: usize,
) void {
    const c = model.cfg;
    const bank = lw.moe.?;
    const inter = if (c.moe_intermediate > 0) c.moe_intermediate else c.intermediate;
    // 1. Router logits -> parallel 32-lane GPU Top-K (softmax or sigmoid + optional renorm & scaling)
    encodeLinearM1(e, model, myelin, x, x_off, lw.moe_router.?, lw.moe_router_b, moe_logits, 0, c.experts, c.hidden);
    e.barrier();
    const route_flags: u32 = (@as(u32, @intFromBool(c.norm_topk_prob))) | (@as(u32, @intFromBool(c.sigmoid_router)) << 1);
    e.setPipeline(model.quant_kernels.moe_route);
    e.setBuffer(moe_logits, 0, 0);
    e.setBuffer(moe_ids, 0, 1);
    e.setBuffer(moe_weights, 0, 2);
    e.setValue(dqk.MoeRouteArgs{ .experts = c.experts, .top_k = c.active_experts, .norm_topk = route_flags, .scaling = c.routed_scaling_factor }, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    // 2. Run each selected Top-K expert on GPU and accumulate weighted outputs
    for (0..c.active_experts) |slot_idx| {
        const slot: u32 = @intCast(slot_idx);
        encodeMoeLinear(e, myelin, &model.quant_kernels, x, x_off, bank.gate, moe_ids, mlp_gate, inter, c.hidden, slot, bank.gate_w_stride, bank.gate_sb_stride);
        encodeMoeLinear(e, myelin, &model.quant_kernels, x, x_off, bank.up, moe_ids, mlp_up, inter, c.hidden, slot, bank.gate_w_stride, bank.gate_sb_stride);
        e.barrier();
        encodeActMul(e, model, myelin, mlp_gate, mlp_up, mlp_act, inter, 1);
        e.barrier();
        encodeMoeLinear(e, myelin, &model.quant_kernels, mlp_act, 0, bank.down, moe_ids, exp_out, c.hidden, inter, slot, bank.down_w_stride, bank.down_sb_stride);
        e.barrier();
        e.setPipeline(model.quant_kernels.moe_accum);
        e.setBuffer(res_out, res_off, 0);
        e.setBuffer(exp_out, 0, 1);
        e.setBuffer(moe_weights, 0, 2);
        e.setValue(dqk.MoeAccumArgs{ .hidden = c.hidden, .slot = slot, .first = @intFromBool(slot == 0) }, 3);
        e.dispatchThreads(mtl.Size.of(c.hidden, 1, 1), mtl.Size.of(@min(c.hidden, 256), 1, 1));
        e.barrier();
    }

    // 3. Optional Shared Expert (with optional sigmoid shared_expert_gate)
    if (lw.shared_gate_w) |sgw| {
        const sw = c.shared_intermediate;
        encodeLinearM1(e, model, myelin, x, x_off, sgw, null, mlp_gate, 0, sw, c.hidden);
        encodeLinearM1(e, model, myelin, x, x_off, lw.shared_up_w.?, null, mlp_up, 0, sw, c.hidden);
        e.barrier();
        encodeActMul(e, model, myelin, mlp_gate, mlp_up, mlp_act, sw, 1);
        e.barrier();
        encodeLinearM1(e, model, myelin, mlp_act, 0, lw.shared_down_w.?, null, exp_out, 0, c.hidden, sw);
        e.barrier();
        if (lw.shared_expert_gate) |gw| {
            e.setPipeline(model.kernels.shared_gate_accum);
            e.setBuffer(res_out, res_off, 0);
            e.setBuffer(exp_out, 0, 1);
            e.setBuffer(x, x_off, 2);
            e.setBuffer(gw.buf, gw.off, 3);
            e.setValue(dk.SharedGateAccumArgs{ .hidden = c.hidden, .rows = 1 }, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(model.kernels.add);
            e.setBuffer(res_out, res_off, 0);
            e.setBuffer(exp_out, 0, 1);
            e.setBuffer(res_out, res_off, 2);
            e.setValue(c.hidden, 3);
            e.dispatchThreads(mtl.Size.of(c.hidden, 1, 1), mtl.Size.of(@min(c.hidden, 256), 1, 1));
        }
        e.barrier();
    }
}

fn encodeMoeLinear(
    e: mtl.ComputeEncoder,
    myelin: *rt.Myelin,
    qk: *const dqk.QuantKernels,
    x: mtl.Buffer,
    x_off: usize,
    w: dm.LinearWeight,
    moe_ids: mtl.Buffer,
    y: mtl.Buffer,
    n: u32,
    k: u32,
    slot: u32,
    w_stride: u64,
    sb_stride: u64,
) void {
    switch (w) {
        .bf16 => |ref| {
            const d = myelin.observeAndDispatchDay0(.day0_moe_bf16, k, n, 16, 0, dqk.all_quant_source, qk.moe_bf16, 1);
            e.setPipeline(d.pipe);
            if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
            const tg = d.launch.resolveTg(128, 1, 1);
            const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
            const cols_per_tg = sgs * @max(1, d.launch.cols_per_sg);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(ref.buf, ref.off, 1);
            e.setBuffer(moe_ids, 0, 2);
            e.setBuffer(y, 0, 3);
            e.setValue(dqk.MoeLinearArgs{ .n = n, .k = k, .bits = 16, .group = 64, .slot = slot, .w_stride_elems = w_stride, .sb_stride_elems = 0 }, 4);
            e.dispatchGroups(mtl.Size.of((n + cols_per_tg - 1) / cols_per_tg, 1, 1), tg);
        },
        .quant => |q| {
            e.setPipeline(qk.moe_quant);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(q.w.buf, q.w.off, 1);
            e.setBuffer(q.scales.buf, q.scales.off, 2);
            e.setBuffer(q.biases.buf, q.biases.off, 3);
            e.setBuffer(moe_ids, 0, 4);
            e.setBuffer(y, 0, 5);
            e.setValue(dqk.MoeLinearArgs{ .n = n, .k = k, .bits = q.bits, .group = q.group, .slot = slot, .w_stride_elems = w_stride, .sb_stride_elems = sb_stride }, 6);
            e.dispatchGroups(mtl.Size.of((n + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        },
    }
}
