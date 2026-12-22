//! Latent Shortcut MoE Metal encoders (routed MXFP4 slabs, 7-bucket NAX prefill, and shared expert).
const mtl = @import("metal");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");

const Config = config.Config;
const Ctx = layer.Ctx;
const sync = layer.sync;

pub fn encodeMoeGateDownFrom(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, x_in: kernels.Ref, rows: u32) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const L = c.latent;
    if (rows <= 16) {
        const x_aux: ?kernels.Ref = if (x_in.buf.id == sc.ref("x_shortcut").buf.id and x_in.off == sc.ref("x_shortcut").off) sc.ref("x_shortcut_aux") else null;
        k.gateDownEx(e, x_in, x_aux, x.auxMode(rows), m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), .{
            .K = H,
            .N_gate = c.experts,
            .N_down = L,
            .rows = rows,
        });
        return;
    }
    if (k.bf16_nax_gate_down != null and (H % 64 == 0)) {
        k.gateDown(e, x_in, m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), .{
            .K = H,
            .N_gate = c.experts,
            .N_down = L,
            .rows = rows,
        });
        return;
    }
    k.denseWv(e, x_in, m.gate, sc.ref("rlogits"), true, .{ .K = H, .N = c.experts, .rows = rows, .x_stride = H, .y_stride = c.experts }, null);
    k.denseWv(e, x_in, m.down_proj, sc.ref("lat_in"), false, .{ .K = H, .N = L, .rows = rows, .x_stride = H, .y_stride = L }, null);
}

pub fn encodeMoeGateDown(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    encodeMoeGateDownFrom(x, e, m, x.sc.ref("x_shortcut"), rows);
}

pub fn encodeMoeTopk(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    if (m.exl3) |*xm| {
        x.k.routeTopk(e, x.sc.ref("rlogits"), m.router_biases, x.sc.ref("tids"), x.sc.ref("tw"), rows, .{
            .experts = x.c.experts,
            .topk = x.c.topk,
            .routed_scale = x.c.routed_scale,
            .bias_on_logits = @intFromBool(x.c.router_bias_on_logits),
        });
        x.k.exl3.routedRotIn(e, x.sc.ref("lat_in"), xm, rows, x.c.latent, x.sc.exl3Refs());
        return;
    }
    if (rows >= 2 and rows <= 16) {
        x.k.routeTopkPlan(e, x.sc.ref("rlogits"), m.router_biases, x.sc.ref("tids"), x.sc.ref("tw"), x.sc.ref("slots"), x.sc.ref("nslots"), x.sc.ref("pairs"), x.sc.ref("where"), x.sc.ref("xp_tiles"), x.sc.ref("xp_ind"), x.sc.ref("xp_tiles_b"), x.sc.ref("xp_ind_p4"), .{
            .rows = rows,
            .experts = x.c.experts,
            .topk = x.c.topk,
            .I = x.c.moe_inter,
            .L = x.c.latent,
            .routed_scale = x.c.routed_scale,
            .bias_on_logits = @intFromBool(x.c.router_bias_on_logits),
            .bucket_stride = x.sc.bucket_stride,
        });
        return;
    }
    x.k.routeTopk(e, x.sc.ref("rlogits"), m.router_biases, x.sc.ref("tids"), x.sc.ref("tw"), rows, .{
        .experts = x.c.experts,
        .topk = x.c.topk,
        .routed_scale = x.c.routed_scale,
        .bias_on_logits = @intFromBool(x.c.router_bias_on_logits),
    });
}

fn xpSlabArgs(c: *const Config, K: u32, N: u32, rows: u32, clamp_scale: f32) kernels.XpSlabArgs {
    return .{
        .K = K,
        .N = N,
        .topk = c.topk,
        .rows = rows,
        .clamp_scale = clamp_scale,
        .w1p_stride = @as(u64, c.moe_inter) * (c.latent / 2),
        .w1s_stride = @as(u64, c.moe_inter) * (c.latent / 32),
        .w2p_stride = @as(u64, c.latent) * (c.moe_inter / 2),
        .w2s_stride = @as(u64, c.latent) * (c.moe_inter / 32),
    };
}

pub fn useP4SlabPrefill(x: Ctx, m: *const weights.Moe, rows: u32) bool {
    return rows > 16 and !x.sc.force_rp4_moe and (m.slab != null or (m.comp != null and x.k.comp.hasPrefill())) and x.k.xp_w1_nax_slab[0] != null and x.k.xp_w2_nax_slab[0] != null;
}

pub fn encodeMoePlan(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    const c = x.c;
    const sc = x.sc;
    if (useP4SlabPrefill(x, m, rows)) {
        e.setPipeline(x.k.route_plan_p4);
        e.setBuffer(sc.tids, 0, 0);
        e.setBuffer(sc.pairs, 0, 1);
        e.setBuffer(sc.where, 0, 2);
        e.setBuffer(sc.xp_tiles_b, 0, 3);
        e.setBuffer(sc.xp_ind_p4, 0, 4);
        e.setValue(kernels.PlanP4Args{
            .pairs = rows * c.topk,
            .experts = c.experts,
            .I = c.moe_inter,
            .L = c.latent,
            .bucket_stride = sc.bucket_stride,
        }, 5);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
        return;
    }
    e.setPipeline(x.k.route_plan);
    e.setBuffer(sc.tids, 0, 0);
    e.setBuffer(sc.slots, 0, 1);
    e.setBuffer(sc.nslots, 0, 2);
    e.setBuffer(sc.pairs, 0, 3);
    e.setBuffer(sc.where, 0, 4);
    e.setBuffer(sc.xp_tiles, 0, 5);
    e.setBuffer(sc.xp_ind, 0, 6);
    e.setValue(kernels.PlanArgs{ .pairs = rows * c.topk, .experts = c.experts, .I = c.moe_inter, .L = c.latent }, 7);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
}

pub fn encodeMoeGatherX(x: Ctx, e: mtl.ComputeEncoder, rows: u32) void {
    const c = x.c;
    const sc = x.sc;
    const sa = xpSlabArgs(c, c.latent, c.moe_inter, rows, c.clamp_scale);
    e.setPipeline(x.k.xp_gather_x);
    e.setBuffer(sc.lat_in, 0, 0);
    e.setBuffer(sc.pairs, 0, 1);
    e.setBuffer(sc.xp_x_sorted, 0, 2);
    e.setValue(sa, 3);
    e.dispatchGroups(mtl.Size.of((rows * c.topk + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeMoeXpW1(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const up_args = kernels.XpArgs{ .K = c.latent, .N = c.moe_inter, .topk = c.topk, .rows = rows, .clamp_scale = c.clamp_scale };
    if (rows == 1) {
        if (m.comp) |cp| {
            e.setPipeline(k.comp.w1_r1);
            layer.bindRefs(e, .{ sc.ref("lat_in"), kernels.Ref{ .buf = cp.slab }, kernels.Ref{ .buf = cp.metas }, sc.ref("tids"), sc.ref("xp_act") });
            e.setValue(up_args, 5);
            e.dispatchGroups(mtl.Size.of((c.moe_inter + 15) / 16, c.topk, 1), mtl.Size.of(64, 1, 1));
            return;
        }
        if (m.slab) |sb| {
            e.setPipeline(k.xp_w1_r1_slab);
            layer.bindRefs(e, .{ sc.ref("lat_in"), kernels.Ref{ .buf = sb }, kernels.Ref{ .buf = sb, .off = m.slab_w1s_off }, sc.ref("tids"), sc.ref("xp_act") });
            e.setValue(xpSlabArgs(c, c.latent, c.moe_inter, 1, c.clamp_scale), 5);
            e.dispatchGroups(mtl.Size.of((c.moe_inter + 15) / 16, c.topk, 1), mtl.Size.of(64, 1, 1));
            return;
        }
        e.setPipeline(k.xp_w1_r1);
        e.setBuffer(sc.lat_in, 0, 0);
        e.setBuffer(m.table.?, 0, 1);
        e.setBuffer(sc.tids, 0, 2);
        e.setBuffer(sc.xp_act, 0, 3);
        e.setValue(up_args, 4);
        e.dispatchGroups(mtl.Size.of((c.moe_inter + 15) / 16, c.topk, 1), mtl.Size.of(128, 1, 1));
    } else if (useP4SlabPrefill(x, m, rows)) {
        const b_bytes = @as(usize, sc.bucket_stride) * 16;
        const nb: usize = if (rows <= 16) 4 else 9;
        if (m.comp) |cp| {
            for (0..nb) |bi| {
                const p = if (bi <= 1) k.comp.w1_gemv4 else k.comp.w1_nax[bi - 2].?;
                e.setPipeline(p);
                e.setBuffer(sc.xp_x_sorted, 0, 0);
                e.setBuffer(cp.slab, 0, 1);
                e.setBuffer(cp.metas, 0, 2);
                e.setBuffer(sc.xp_tiles_b, bi * b_bytes, 3);
                e.setBuffer(sc.xp_act, 0, 4);
                e.setValue(up_args, 5);
                e.dispatchIndirect(sc.xp_ind_p4, bi * 16, mtl.Size.of(128, 1, 1));
            }
            return;
        }
        const sb = m.slab.?;
        const sa = xpSlabArgs(c, c.latent, c.moe_inter, rows, c.clamp_scale);
        for (0..nb) |bi| {
            const p = if (bi <= 1) k.xp_w1_gemv4_slab else k.xp_w1_nax_slab[bi - 2].?;
            const tg_th: u32 = 128;
            e.setPipeline(p);
            e.setBuffer(sc.xp_x_sorted, 0, 0);
            e.setBuffer(sb, 0, 1);
            e.setBuffer(sb, m.slab_w1s_off, 2);
            e.setBuffer(sc.xp_tiles_b, bi * b_bytes, 3);
            e.setBuffer(sc.xp_act, 0, 4);
            e.setValue(sa, 5);
            e.dispatchIndirect(sc.xp_ind_p4, bi * 16, mtl.Size.of(tg_th, 1, 1));
        }
    } else if (rows > 16 and !sc.force_rp4_moe and m.comp == null and k.xp_w1_nax != null and k.xp_w2_nax != null) {
        e.setPipeline(k.xp_w1_nax.?);
        e.setBuffer(sc.lat_in, 0, 0);
        e.setBuffer(m.table.?, 0, 1);
        e.setBuffer(sc.xp_tiles, 0, 2);
        e.setBuffer(sc.pairs, 0, 3);
        e.setBuffer(sc.xp_act, 0, 4);
        e.setValue(up_args, 5);
        e.dispatchIndirect(sc.xp_ind, 32, mtl.Size.of(128, 1, 1));
    } else if (m.comp) |cp| {
        e.setPipeline(k.comp.w1_rp5);
        e.setBuffer(sc.lat_in, 0, 0);
        e.setBuffer(cp.slab, 0, 1);
        e.setBuffer(cp.metas, 0, 2);
        e.setBuffer(sc.slots, 0, 3);
        e.setBuffer(sc.nslots, 0, 4);
        e.setBuffer(sc.pairs, 0, 5);
        e.setBuffer(sc.xp_act, 0, 6);
        e.setValue(up_args, 7);
        e.dispatchIndirect(sc.xp_ind, 0, mtl.Size.of(128, 1, 1));
    } else if (m.slab) |sb| {
        e.setPipeline(k.xp_w1_rp5_slab);
        e.setBuffer(sc.lat_in, 0, 0);
        e.setBuffer(sb, 0, 1);
        e.setBuffer(sb, m.slab_w1s_off, 2);
        e.setBuffer(sc.slots, 0, 3);
        e.setBuffer(sc.nslots, 0, 4);
        e.setBuffer(sc.pairs, 0, 5);
        e.setBuffer(sc.xp_act, 0, 6);
        e.setValue(xpSlabArgs(c, c.latent, c.moe_inter, rows, c.clamp_scale), 7);
        e.dispatchIndirect(sc.xp_ind, 0, mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(k.xp_w1_rp4);
        e.setBuffer(sc.lat_in, 0, 0);
        e.setBuffer(m.table.?, 0, 1);
        e.setBuffer(sc.slots, 0, 2);
        e.setBuffer(sc.nslots, 0, 3);
        e.setBuffer(sc.pairs, 0, 4);
        e.setBuffer(sc.xp_act, 0, 5);
        e.setValue(up_args, 6);
        e.dispatchIndirect(sc.xp_ind, 0, mtl.Size.of(128, 1, 1));
    }
}

pub fn encodeMoeXpW2(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const dn_args = kernels.XpArgs{ .K = c.moe_inter, .N = c.latent, .topk = c.topk, .rows = rows, .clamp_scale = 0.0 };
    if (rows == 1) {
        if (m.comp) |cp| {
            e.setPipeline(k.comp.w2_r1);
            e.setBuffer(sc.xp_act, 0, 0);
            e.setBuffer(cp.slab, 0, 1);
            e.setBuffer(cp.metas, 0, 2);
            e.setBuffer(cp.g_lut, 0, 3);
            e.setBuffer(sc.tids, 0, 4);
            e.setBuffer(sc.xp_out, 0, 5);
            e.setValue(dn_args, 6);
            e.dispatchGroups(mtl.Size.of((c.latent + 1) / 2, c.topk, 1), mtl.Size.of(64, 1, 1));
            return;
        }
        if (m.slab) |sb| {
            e.setPipeline(k.xp_w2_r1_slab);
            e.setBuffer(sc.xp_act, 0, 0);
            e.setBuffer(sb, m.slab_w2_off, 1);
            e.setBuffer(sb, m.slab_w2s_off, 2);
            e.setBuffer(sc.tids, 0, 3);
            e.setBuffer(sc.xp_out, 0, 4);
            e.setValue(xpSlabArgs(c, c.moe_inter, c.latent, 1, 0.0), 5);
            e.dispatchGroups(mtl.Size.of((c.latent + 1) / 2, c.topk, 1), mtl.Size.of(64, 1, 1));
            return;
        }
        e.setPipeline(k.xp_w2_r1);
        e.setBuffer(sc.xp_act, 0, 0);
        e.setBuffer(m.table.?, 0, 1);
        e.setBuffer(sc.tids, 0, 2);
        e.setBuffer(sc.xp_out, 0, 3);
        e.setValue(dn_args, 4);
        e.dispatchGroups(mtl.Size.of((c.latent + 7) / 8, c.topk, 1), mtl.Size.of(128, 1, 1));
    } else if (useP4SlabPrefill(x, m, rows)) {
        const b_bytes = @as(usize, sc.bucket_stride) * 16;
        const nb: usize = if (rows <= 16) 4 else 9;
        if (m.comp) |cp| {
            for (0..nb) |bi| {
                const p = if (bi == 0) k.comp.w2_gemv2 else if (bi <= 2) k.comp.w2_nax[0].? else k.comp.w2_nax[bi - 2].?;
                e.setPipeline(p);
                e.setBuffer(sc.xp_act, 0, 0);
                e.setBuffer(cp.slab, 0, 1);
                e.setBuffer(cp.metas, 0, 2);
                e.setBuffer(cp.g_lut, 0, 3);
                e.setBuffer(sc.xp_tiles_b, bi * b_bytes, 4);
                e.setBuffer(sc.xp_out, 0, 5);
                e.setValue(dn_args, 6);
                e.dispatchIndirect(sc.xp_ind_p4, (9 + bi) * 16, mtl.Size.of(128, 1, 1));
            }
            return;
        }
        const sb = m.slab.?;
        const sa = xpSlabArgs(c, c.moe_inter, c.latent, rows, 0.0);
        for (0..nb) |bi| {
            const p = if (bi == 0) k.xp_w2_gemv2_slab else if (bi <= 2) k.xp_w2_nax_slab[0].? else k.xp_w2_nax_slab[bi - 2].?;
            const tg_th: u32 = 128;
            e.setPipeline(p);
            e.setBuffer(sc.xp_act, 0, 0);
            e.setBuffer(sb, m.slab_w2_off, 1);
            e.setBuffer(sb, m.slab_w2s_off, 2);
            e.setBuffer(sc.xp_tiles_b, bi * b_bytes, 3);
            e.setBuffer(sc.xp_out, 0, 4);
            e.setValue(sa, 5);
            e.dispatchIndirect(sc.xp_ind_p4, (9 + bi) * 16, mtl.Size.of(tg_th, 1, 1));
        }
    } else if (rows > 16 and !sc.force_rp4_moe and m.comp == null and k.xp_w1_nax != null and k.xp_w2_nax != null) {
        e.setPipeline(k.xp_w2_nax.?);
        e.setBuffer(sc.xp_act, 0, 0);
        e.setBuffer(m.table.?, 0, 1);
        e.setBuffer(sc.xp_tiles, 0, 2);
        e.setBuffer(sc.xp_out, 0, 3);
        e.setValue(dn_args, 4);
        e.dispatchIndirect(sc.xp_ind, 48, mtl.Size.of(128, 1, 1));
    } else if (m.comp) |cp| {
        e.setPipeline(k.comp.w2_rp5);
        e.setBuffer(sc.xp_act, 0, 0);
        e.setBuffer(cp.slab, 0, 1);
        e.setBuffer(cp.metas, 0, 2);
        e.setBuffer(cp.g_lut, 0, 3);
        e.setBuffer(sc.slots, 0, 4);
        e.setBuffer(sc.nslots, 0, 5);
        e.setBuffer(sc.xp_out, 0, 6);
        e.setValue(dn_args, 7);
        e.dispatchIndirect(sc.xp_ind, 16, mtl.Size.of(64, 1, 1));
    } else if (m.slab) |sb| {
        e.setPipeline(k.xp_w2_rp5_slab);
        e.setBuffer(sc.xp_act, 0, 0);
        e.setBuffer(sb, m.slab_w2_off, 1);
        e.setBuffer(sb, m.slab_w2s_off, 2);
        e.setBuffer(sc.slots, 0, 3);
        e.setBuffer(sc.nslots, 0, 4);
        e.setBuffer(sc.pairs, 0, 5);
        e.setBuffer(sc.xp_out, 0, 6);
        e.setValue(xpSlabArgs(c, c.moe_inter, c.latent, rows, 0.0), 7);
        e.dispatchIndirect(sc.xp_ind, 16, mtl.Size.of(64, 1, 1));
    } else {
        e.setPipeline(k.xp_w2_rp4);
        e.setBuffer(sc.xp_act, 0, 0);
        e.setBuffer(m.table.?, 0, 1);
        e.setBuffer(sc.slots, 0, 2);
        e.setBuffer(sc.nslots, 0, 3);
        e.setBuffer(sc.pairs, 0, 4);
        e.setBuffer(sc.xp_out, 0, 5);
        e.setValue(dn_args, 6);
        e.dispatchIndirect(sc.xp_ind, 16, mtl.Size.of(128, 1, 1));
    }
}

pub fn encodeMoeCombineNorm(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const dn_args = kernels.XpArgs{ .K = c.moe_inter, .N = c.latent, .topk = c.topk, .rows = rows, .clamp_scale = 0.0 };
    if (rows == 1) {
        e.setPipeline(k.xp_combine_norm_r1);
        e.setBuffer(sc.xp_out, 0, 0);
        e.setBuffer(sc.tw, 0, 1);
        e.setBuffer(m.expert_norm.buf, m.expert_norm.off, 2);
        e.setBuffer(sc.lat_norm, 0, 3);
        e.setValue(dn_args, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    } else {
        e.setPipeline(k.xp_combine_norm);
        e.setBuffer(sc.xp_out, 0, 0);
        e.setBuffer(sc.where, 0, 1);
        e.setBuffer(sc.tw, 0, 2);
        e.setBuffer(m.expert_norm.buf, m.expert_norm.off, 3);
        e.setBuffer(sc.lat_norm, 0, 4);
        e.setValue(dn_args, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }
}

pub fn encodeMoeUp(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    x.k.denseWv(e, x.sc.ref("lat_norm"), m.up_proj, x.sc.ref("f_out"), false, .{
        .K = x.c.latent,
        .N = x.c.hidden,
        .rows = rows,
        .x_stride = x.c.latent,
        .y_stride = x.c.hidden,
    }, null);
}

pub fn encodeMoeSharedW1(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    if (m.shared_w1_exl3) |ew1| if (m.shared_w2_exl3) |ew2| {
        x.k.exl3.denseFfnW1(e, x.sc.ref("x_ffn"), ew1, ew2, rows, x.c.clamp_scale, x.sc.exl3Refs());
        return;
    };
    const wv_act = (rows >= 6 and rows <= 16 and m.shared_w1.lbf11 != null and m.shared_w2.lbf11 != null and
        x.k.lbf11ChainWv(x.c.hidden, x.c.moe_inter, x.c.hidden, rows));
    x.k.denseEx(e, x.sc.ref("x_ffn"), x.sc.ref("x_ffn_aux"), x.auxMode(rows), m.shared_w1, x.sc.ref("sh_act"), false, wv_act, .{
        .K = x.c.hidden,
        .N = x.c.moe_inter,
        .rows = rows,
        .x_stride = x.c.hidden,
        .y_stride = x.c.moe_inter,
        .clamp_scale = x.c.clamp_scale,
    }, x.sc.ref("lbf11_xp"));
}

pub fn encodeMoeSharedW1WithRouted(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32, stage: *u8) void {
    if (m.shared_w1_exl3) |ew1| if (m.shared_w2_exl3) |ew2| {
        const sr = x.sc.exl3Refs();
        x.k.exl3.encodePrep(e, x.sc.ref("x_ffn"), ew1, rows, ew1.K, sr);
        sync(e);
        stepRoutedStage(x, e, m, rows, stage);
        const s1 = x.k.exl3.denseFfnW1Body(e, ew1, ew2, rows, x.c.clamp_scale, sr);
        if (s1 != 0) {
            sync(e);
            stepRoutedStage(x, e, m, rows, stage);
            x.k.exl3.denseFfnW1Tail(e, ew1, ew2, rows, s1, x.c.clamp_scale, sr);
        }
        return;
    };
    encodeMoeSharedW1(x, e, m, rows);
    stepRoutedStage(x, e, m, rows, stage);
}

pub fn encodeMoeSharedW2(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    if (m.shared_w1_exl3 != null) if (m.shared_w2_exl3) |ew2| {
        x.k.exl3.denseFfnW2(e, ew2, x.sc.ref("s_out"), rows, x.sc.exl3Refs());
        return;
    };
    const wv_act = (rows >= 6 and rows <= 16 and m.shared_w1.lbf11 != null and m.shared_w2.lbf11 != null and
        x.k.lbf11ChainWv(x.c.hidden, x.c.moe_inter, x.c.hidden, rows));
    x.k.denseEx(e, x.sc.ref("sh_act"), x.sc.ref("sh_act"), if (wv_act) .wv else .bf16, m.shared_w2, x.sc.ref("s_out"), false, false, .{
        .K = x.c.moe_inter,
        .N = x.c.hidden,
        .rows = rows,
        .x_stride = x.c.moe_inter,
        .y_stride = x.c.hidden,
    }, x.sc.ref("lbf11_xp"));
}

pub fn encodeMoeSharedW2WithRouted(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32, stage: *u8) void {
    if (m.shared_w1_exl3 != null) if (m.shared_w2_exl3) |ew2| {
        const sr = x.sc.exl3Refs();
        if (rows > 32) {
            x.k.exl3.encodeDeqF16(e, ew2, sr.deq_w);
            sync(e);
        }
        stepRoutedStage(x, e, m, rows, stage);
        const s2 = x.k.exl3.denseFfnW2Body(e, ew2, x.sc.ref("s_out"), rows, sr);
        if (s2 != 0) {
            sync(e);
            stepRoutedStage(x, e, m, rows, stage);
            x.k.exl3.encodeRotOut(e, sr.sums, ew2.svh, x.sc.ref("s_out"), rows, ew2.N, ew2.N, s2);
        }
        return;
    };
    encodeMoeSharedW2(x, e, m, rows);
    stepRoutedStage(x, e, m, rows, stage);
}

/// Advance one stage of routed MoE (MXFP4 or EXL3; done at stage == 8).
pub fn stepRoutedStage(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32, stage: *u8) void {
    if (m.exl3) |*xm| {
        const sr = x.sc.exl3Refs();
        switch (stage.*) {
            0 => {
                if (rows == 1) {
                    x.k.exl3.routedW1(e, xm, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, x.c.clamp_scale, sr);
                    stage.* = 3;
                } else {
                    x.k.exl3.routedBucket(e, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
                    stage.* = 1;
                }
            },
            1 => {
                x.k.exl3.routedGather(e, rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
                stage.* = 2;
            },
            2 => {
                x.k.exl3.routedW1(e, xm, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, x.c.clamp_scale, sr);
                stage.* = if (rows > 16) 4 else 3;
            },
            3 => {
                x.k.exl3.routedAct(e, xm, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, x.c.clamp_scale, sr);
                stage.* = 4;
            },
            4 => {
                x.k.exl3.routedW2(e, xm, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
                stage.* = if (rows > 32) 6 else 5;
            },
            5 => {
                x.k.exl3.routedW2Out(e, xm, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
                stage.* = 6;
            },
            6 => {
                x.k.exl3.routedCombineBf16(e, x.sc.ref("tids"), x.sc.ref("tw"), m.expert_norm, x.sc.ref("lat_norm"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
                stage.* = 7;
            },
            7 => {
                encodeMoeUp(x, e, m, rows);
                stage.* = 8;
            },
            else => {},
        }
        return;
    }
    switch (stage.*) {
        0 => {
            if (useP4SlabPrefill(x, m, rows)) {
                encodeMoePlan(x, e, m, rows);
                stage.* = 1;
            } else if (rows > 16) {
                encodeMoePlan(x, e, m, rows);
                stage.* = 2;
            } else {
                encodeMoeXpW1(x, e, m, rows);
                stage.* = 3;
            }
        },
        1 => {
            encodeMoeGatherX(x, e, rows);
            stage.* = 2;
        },
        2 => {
            encodeMoeXpW1(x, e, m, rows);
            stage.* = 3;
        },
        3 => {
            encodeMoeXpW2(x, e, m, rows);
            stage.* = 4;
        },
        4 => {
            encodeMoeCombineNorm(x, e, m, rows);
            stage.* = 5;
        },
        5 => {
            encodeMoeUp(x, e, m, rows);
            stage.* = 8;
        },
        else => {},
    }
}

/// Standalone Latent Shortcut MoE: overlaps shared_w1 with gate_down and shared_w2 with routed experts.
pub fn runMoe(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, rows: u32) void {
    runMoeFrom(x, e, m, x.sc.ref("x_shortcut"), rows);
}

pub fn runMoeFrom(x: Ctx, e: mtl.ComputeEncoder, m: *const weights.Moe, routed_in: kernels.Ref, rows: u32) void {
    // Wave 1: gate_down(routed_in) || shared_w1(x_ffn)
    encodeMoeGateDownFrom(x, e, m, routed_in, rows);
    encodeMoeSharedW1(x, e, m, rows);
    sync(e);

    // Wave 2: route_topk(rlogits) (+ EXL3 rot_in) [1 TG - FREE!], then overlap shared_w2 with routed experts!
    encodeMoeTopk(x, e, m, rows);
    sync(e);

    if (m.exl3) |*xm| {
        const sr = x.sc.exl3Refs();
        encodeMoeSharedW2(x, e, m, rows);
        if (rows >= 2) {
            x.k.exl3.routedBucket(e, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
            sync(e);
            x.k.exl3.routedGather(e, rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
            sync(e);
        }
        x.k.exl3.routedW1(e, xm, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, x.c.clamp_scale, sr);
        sync(e);
        if (rows <= 16) {
            x.k.exl3.routedAct(e, xm, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, x.c.clamp_scale, sr);
            sync(e);
        }
        x.k.exl3.routedW2(e, xm, x.sc.ref("tids"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
        sync(e);
        x.k.exl3.routedOutCombine(e, xm, x.sc.ref("tids"), x.sc.ref("tw"), m.expert_norm, x.sc.ref("lat_norm"), rows, x.c.latent, x.c.moe_inter, x.c.experts, x.c.topk, sr);
        sync(e);
        encodeMoeUp(x, e, m, rows);
        return;
    }
    if (useP4SlabPrefill(x, m, rows) or rows > 16) {
        encodeMoePlan(x, e, m, rows);
        sync(e);
        if (useP4SlabPrefill(x, m, rows)) {
            encodeMoeGatherX(x, e, rows);
            sync(e);
        }
    }
    encodeMoeSharedW2(x, e, m, rows);
    encodeMoeXpW1(x, e, m, rows);
    sync(e);
    encodeMoeXpW2(x, e, m, rows);
    sync(e);
    encodeMoeCombineNorm(x, e, m, rows);
    sync(e);
    encodeMoeUp(x, e, m, rows);
}
