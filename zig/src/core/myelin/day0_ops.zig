//! Shared Day-0 Metal 4 dispatch helpers for BF16/MLX-affine linear projections, QK-Norm, and GPU-routed MoE.
const std = @import("std");
const mtl = @import("metal");
const dm = @import("day0_model.zig");
const dk = @import("day0_kernels.zig");
const dpk = @import("day0_prefill_kernels.zig");
const dqk = @import("day0_quant_kernels.zig");
const rt = @import("runtime.zig");
const open = @import("open_kernels.zig");

/// The group size open_verify_day0 checks day0_qmv and day0_qmm at; other groups run the built-in kernels.
pub const open_group = 64;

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
            const d = myelin.observeAndDispatchOpen(.day0_gemv, k, n, false, dk.gemv_source, model.kernels.gemv_bf16, 1);
            e.setPipeline(d.pipe);
            if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
            const tg = d.launch.resolveTg(128, 1, 1);
            const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
            e.setBuffer(x, x_off, 0);
            e.setBuffer(ref.buf, ref.off, 1);
            if (bias) |bs| e.setBuffer(bs.buf, bs.off, 2) else e.setBuffer(model.zero_bias, 0, 2);
            e.setBuffer(y, y_off, 3);
            e.setValue(dk.GemvArgs{ .n = n, .k = k, .has_bias = @intFromBool(bias != null) }, 4);
            e.dispatchGroups(mtl.Size.of((n + sgs - 1) / sgs, 1, 1), tg);
        },
        .quant => |q| {
            const base = model.quant_kernels.qmv_affine;
            const d: open.OpenDispatch = if (q.group == open_group) myelin.observeAndDispatchOpen(.day0_qmv, k, n, q.bits == 4, dqk.qmv_source, base, 1) else .{ .pipe = base };
            e.setPipeline(d.pipe);
            if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
            const tg = d.launch.resolveTg(128, 1, 1);
            const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
            e.setBuffer(x, x_off, 0);
            e.setBuffer(q.w.buf, q.w.off, 1);
            e.setBuffer(q.scales.buf, q.scales.off, 2);
            e.setBuffer(q.biases.buf, q.biases.off, 3);
            if (bias) |bs| e.setBuffer(bs.buf, bs.off, 4) else e.setBuffer(model.zero_bias, 0, 4);
            e.setBuffer(y, y_off, 5);
            e.setValue(dqk.QmvArgs{ .n = n, .k = k, .bits = q.bits, .group = q.group, .has_bias = @intFromBool(bias != null) }, 6);
            e.dispatchGroups(mtl.Size.of((n + sgs - 1) / sgs, 1, 1), tg);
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
                const d = myelin.observeAndDispatchOpen(.day0_gemm, k, n, false, dpk.gemm_source, pk.gemm_turbo, m);
                e.setPipeline(d.pipe);
                if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
                e.setBuffer(x, 0, 0);
                e.setBuffer(ref.buf, ref.off, 1);
                if (bias) |bs| e.setBuffer(bs.buf, bs.off, 2) else e.setBuffer(model.zero_bias, 0, 2);
                e.setBuffer(y, 0, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of((n + 63) / 64, (m + 31) / 32, 1), d.launch.resolveTg(128, 1, 1));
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
            const base = model.quant_kernels.qmm_affine;
            const d: open.OpenDispatch = if (q.group == open_group) myelin.observeAndDispatchOpen(.day0_qmm, k, n, q.bits == 4, dqk.qmm_source, base, m) else .{ .pipe = base };
            e.setPipeline(d.pipe);
            if (d.launch.tgem_bytes > 0) e.setThreadgroupMemory(d.launch.tgem_bytes, 0);
            const tg = d.launch.resolveTg(128, 1, 1);
            const sgs: u32 = @max(1, @as(u32, @intCast(tg.width / 32)));
            e.setBuffer(x, 0, 0);
            e.setBuffer(q.w.buf, q.w.off, 1);
            e.setBuffer(q.scales.buf, q.scales.off, 2);
            e.setBuffer(q.biases.buf, q.biases.off, 3);
            if (bias) |bs| e.setBuffer(bs.buf, bs.off, 4) else e.setBuffer(model.zero_bias, 0, 4);
            e.setBuffer(y, 0, 5);
            e.setValue(dqk.QmmArgs{ .m = m, .n = n, .k = k, .bits = q.bits, .group = q.group, .has_bias = @intFromBool(bias != null) }, 6);
            e.dispatchGroups(mtl.Size.of((n + sgs - 1) / sgs, (m + 3) / 4, 1), tg);
        },
    }
}

/// A decode row's residual add and RMS norm in one kernel (the add_norm open kernel at one row).
pub fn encodeFusedAddNorm(e: mtl.ComputeEncoder, model: *dm.Day0Model, myelin: *rt.Myelin, h: mtl.Buffer, r: mtl.Buffer, w: dm.Ref, ho: mtl.Buffer, xo: mtl.Buffer, args: dk.NormArgs) void {
    const d = myelin.observeAndDispatchOpen(.day0_add_norm, args.hidden, 1, false, dk.add_norm_source, model.kernels.fused_add_norm, 1);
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

pub fn encodeQkNorm(e: mtl.ComputeEncoder, qk: *const dqk.QuantKernels, buf: mtl.Buffer, w: dm.Ref, heads: u32, head_dim: u32, rows: u32, eps: f32) void {
    e.setPipeline(qk.qk_norm);
    e.setBuffer(buf, 0, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setValue(dqk.QkNormArgs{ .heads = heads, .head_dim = head_dim, .rows = rows, .eps = eps }, 2);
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
}

/// Executes GPU-routed Top-K MoE FFN for one token row with zero CPU synchronization mid-layer.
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
    // 1. Router logits -> GPU Top-K softmax
    encodeLinearM1(e, model, myelin, x, x_off, lw.moe_router.?, null, moe_logits, 0, c.experts, c.hidden);
    e.barrier();
    e.setPipeline(model.quant_kernels.moe_route);
    e.setBuffer(moe_logits, 0, 0);
    e.setBuffer(moe_ids, 0, 1);
    e.setBuffer(moe_weights, 0, 2);
    e.setValue(dqk.MoeRouteArgs{ .experts = c.experts, .top_k = c.active_experts, .norm_topk = @intFromBool(c.norm_topk_prob) }, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    // 2. Run each selected Top-K expert on GPU and accumulate weighted outputs
    for (0..c.active_experts) |slot_idx| {
        const slot: u32 = @intCast(slot_idx);
        encodeMoeLinear(e, &model.quant_kernels, x, x_off, bank.gate, moe_ids, mlp_gate, inter, c.hidden, slot, bank.gate_w_stride, bank.gate_sb_stride);
        encodeMoeLinear(e, &model.quant_kernels, x, x_off, bank.up, moe_ids, mlp_up, inter, c.hidden, slot, bank.gate_w_stride, bank.gate_sb_stride);
        e.barrier();
        e.setPipeline(model.kernels.silu_mul);
        e.setBuffer(mlp_gate, 0, 0);
        e.setBuffer(mlp_up, 0, 1);
        e.setBuffer(mlp_act, 0, 2);
        e.setValue(inter, 3);
        e.dispatchThreads(mtl.Size.of(inter, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        encodeMoeLinear(e, &model.quant_kernels, mlp_act, 0, bank.down, moe_ids, exp_out, c.hidden, inter, slot, bank.down_w_stride, bank.down_sb_stride);
        e.barrier();
        e.setPipeline(model.quant_kernels.moe_accum);
        e.setBuffer(res_out, res_off, 0);
        e.setBuffer(exp_out, 0, 1);
        e.setBuffer(moe_weights, 0, 2);
        e.setValue(dqk.MoeAccumArgs{ .hidden = c.hidden, .slot = slot, .first = @intFromBool(slot == 0) }, 3);
        e.dispatchThreads(mtl.Size.of(c.hidden, 1, 1), mtl.Size.of(@min(c.hidden, 256), 1, 1));
        e.barrier();
    }
}

fn encodeMoeLinear(
    e: mtl.ComputeEncoder,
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
            e.setPipeline(qk.moe_bf16);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(ref.buf, ref.off, 1);
            e.setBuffer(moe_ids, 0, 2);
            e.setBuffer(y, 0, 3);
            e.setValue(dqk.MoeLinearArgs{ .n = n, .k = k, .bits = 16, .group = 64, .slot = slot, .w_stride_elems = w_stride, .sb_stride_elems = 0 }, 4);
            e.dispatchGroups(mtl.Size.of((n + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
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
