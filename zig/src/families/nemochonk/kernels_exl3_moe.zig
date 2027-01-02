//! Metal 4 EXL3 routed MoE dispatch helpers for NemoChonk.
const mtl = @import("metal");
const exl3 = @import("kernels_exl3.zig");

const Pipelines = exl3.Pipelines;
const MoeWeight = exl3.MoeWeight;
const MoeArgs = exl3.MoeArgs;
const ScratchRefs = exl3.ScratchRefs;
const Ref = exl3.Ref;
const sync = exl3.sync;

fn moeArgs(rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, clamp_scale: f32) MoeArgs {
    return .{
        .rows = rows,
        .latent = latent,
        .max_inter = max_inter,
        .experts = experts,
        .topk = topk,
        .bucketed = if (rows > 1) 1 else 0,
        .clamp_scale = clamp_scale,
    };
}

/// Routed MoE Stage A: rotate lat_in once per token alongside routeTopk.
pub fn routedRotIn(p: *const Pipelines, e: mtl.ComputeEncoder, lat_in: Ref, xm: *const MoeWeight, rows: u32, latent: u32, sr: ScratchRefs) void {
    p.encodeRotIn(e, lat_in, xm.w1_suh, sr.xp_x_rot, rows, latent, latent);
}

/// Routed MoE Stage B (rows >= 2): bucket active (row, slot) pairs by expert id + build indirect args.
pub fn routedBucket(p: *const Pipelines, e: mtl.ComputeEncoder, tids: Ref, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, sr: ScratchRefs) void {
    const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
    e.setPipeline(p.xp_bucket);
    e.setBuffer(tids.buf, tids.off, 0);
    e.setBuffer(sr.buckets.buf, sr.buckets.off, 1);
    e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 2);
    e.setBuffer(sr.where.buf, sr.where.off, 3);
    e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
    e.setBuffer(sr.ind.buf, sr.ind.off, 5);
    e.setValue(ma, 6);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Routed MoE Stage C (rows >= 2): gather rotated lat_in into bucket order.
pub fn routedGather(p: *const Pipelines, e: mtl.ComputeEncoder, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, sr: ScratchRefs) void {
    const pairs = rows * topk;
    const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
    e.setPipeline(p.xp_gather_x);
    e.setBuffer(sr.xp_x_rot.buf, sr.xp_x_rot.off, 0);
    e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 1);
    e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 2);
    e.setValue(ma, 3);
    e.dispatchGroups(mtl.Size.of((pairs + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
}

fn moeW1Pipe(p: *const Pipelines, bits: u8, rows: u32) mtl.Pipeline {
    if (rows == 1) {
        return switch (bits) {
            25 => p.xp_k2p5_w1_act_m1.?,
            3 => p.xp_k3_w1_act_m1.?,
            35 => p.xp_k3p5_w1_act_m1.?,
            4 => p.xp_w1_act_m1.?,
            else => unreachable,
        };
    }
    if (rows <= 32) {
        return switch (bits) {
            25 => if (rows <= 8) p.xp_k2p5_w1_act_m8.? else if (rows <= 16) p.xp_k2p5_w1_act_m16.? else p.xp_k2p5_w1_act_m32.?,
            3 => if (rows <= 8) p.xp_k3_w1_act_m8.? else if (rows <= 16) p.xp_k3_w1_act_m16.? else p.xp_k3_w1_act_m32.?,
            35 => if (rows <= 8) p.xp_k3p5_w1_act_m8.? else if (rows <= 16) p.xp_k3p5_w1_act_m16.? else p.xp_k3p5_w1_act_m32.?,
            4 => if (rows <= 8) p.xp_w1_act_m8.? else if (rows <= 16) p.xp_w1_act_m16.? else p.xp_w1_act_m32.?,
            else => unreachable,
        };
    }
    return switch (bits) {
        25 => p.xp_k2p5_w1_p128_act.?,
        3 => p.xp_k3_w1_p128_act.?,
        35 => p.xp_k3p5_w1_p128_act.?,
        4 => p.xp_w1_p128_act.?,
        else => unreachable,
    };
}

fn moeW2Pipe(p: *const Pipelines, bits: u8, rows: u32) mtl.Pipeline {
    if (rows == 1) {
        return switch (bits) {
            25 => p.xp_k2p5_w2_m1.?,
            3 => p.xp_k3_w2_m1.?,
            35 => p.xp_k3p5_w2_m1.?,
            4 => p.xp_w2_m1.?,
            else => unreachable,
        };
    }
    if (rows <= 32) {
        return switch (bits) {
            25 => if (rows <= 8) p.xp_k2p5_w2_m8.? else if (rows <= 16) p.xp_k2p5_w2_m16.? else p.xp_k2p5_w2_m32.?,
            3 => if (rows <= 8) p.xp_k3_w2_m8.? else if (rows <= 16) p.xp_k3_w2_m16.? else p.xp_k3_w2_m32.?,
            35 => if (rows <= 8) p.xp_k3p5_w2_m8.? else if (rows <= 16) p.xp_k3p5_w2_m16.? else p.xp_k3p5_w2_m32.?,
            4 => if (rows <= 8) p.xp_w2_m8.? else if (rows <= 16) p.xp_w2_m16.? else p.xp_w2_m32.?,
            else => unreachable,
        };
    }
    return switch (bits) {
        25 => p.xp_k2p5_w2_p128_out.?,
        3 => p.xp_k3_w2_p128_out.?,
        35 => p.xp_k3p5_w2_p128_out.?,
        4 => p.xp_w2_p128_out.?,
        else => unreachable,
    };
}

/// Routed MoE Stage D: fused W1 matmul + act_rot_in with identical 2-way K-split across m1..p128.
pub fn routedW1(p: *const Pipelines, e: mtl.ComputeEncoder, xm: *const MoeWeight, tids: Ref, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, clamp_scale: f32, sr: ScratchRefs) void {
    const ma = moeArgs(rows, latent, max_inter, experts, topk, clamp_scale);
    e.setPipeline(moeW1Pipe(p, xm.bits, rows));
    if (rows == 1) {
        e.setBuffer(sr.xp_x_rot.buf, sr.xp_x_rot.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(tids.buf, tids.off, 2);
        e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
        e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
        e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 5);
        e.setValue(ma, 6);
        e.dispatchGroups(mtl.Size.of((xm.max_padded_i + 127) / 128, topk, 1), mtl.Size.of(256, 1, 1));
    } else if (rows <= 32) {
        e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(tids.buf, tids.off, 2);
        e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
        e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
        e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 5);
        e.setValue(ma, 6);
        e.dispatchIndirect(sr.ind.buf, sr.ind.off + 32, mtl.Size.of(256, 1, 1));
    } else {
        e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(sr.buckets.buf, sr.buckets.off, 2);
        e.setBuffer(sr.bcount.buf, sr.bcount.off, 3);
        e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 4);
        e.setValue(ma, 5);
        e.dispatchIndirect(sr.ind.buf, sr.ind.off + 32, mtl.Size.of(256, 1, 1));
    }
}

/// Routed MoE Stage F: W2 matmul (m1 / m8 / m16 / m32 / 8-SG p128).
pub fn routedW2(p: *const Pipelines, e: mtl.ComputeEncoder, xm: *const MoeWeight, tids: Ref, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, sr: ScratchRefs) void {
    const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
    e.setPipeline(moeW2Pipe(p, xm.bits, rows));
    if (rows == 1) {
        e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(tids.buf, tids.off, 2);
        e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
        e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
        e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
        e.setValue(ma, 6);
        e.dispatchGroups(mtl.Size.of(latent / 32, topk, 1), mtl.Size.of(256, 1, 1));
    } else if (rows <= 32) {
        e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(tids.buf, tids.off, 2);
        e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
        e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
        e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
        e.setValue(ma, 6);
        e.dispatchIndirect(sr.ind.buf, sr.ind.off + 16, mtl.Size.of(256, 1, 1));
    } else {
        e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(sr.buckets.buf, sr.buckets.off, 2);
        e.setBuffer(sr.bcount.buf, sr.bcount.off, 3);
        e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 4);
        e.setValue(ma, 5);
        e.dispatchIndirect(sr.ind.buf, sr.ind.off + 48, mtl.Size.of(256, 1, 1));
    }
}

/// Routed MoE Stage G1 (decode/verify): parallel multi-TG FWHT128 * w2_svh -> BF16 xp_out.
pub fn routedW2Out(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    xm: *const MoeWeight,
    tids: Ref,
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    sr: ScratchRefs,
) void {
    const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
    const pairs = rows * topk;
    e.setPipeline(p.xp_w2_out);
    e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 0);
    e.setBuffer(xm.table, 0, 1);
    e.setBuffer(tids.buf, tids.off, 2);
    e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 3);
    e.setBuffer(sr.xp_out.buf, sr.xp_out.off, 4);
    e.setValue(ma, 5);
    e.dispatchGroups(mtl.Size.of(latent / 128, pairs, 1), mtl.Size.of(32, 1, 1));
}

/// Routed MoE Stage G2: fast BF16 combine + RMSNorm -> lat_norm.
pub fn routedCombineBf16(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    tids: Ref,
    tw: Ref,
    norm_w: Ref,
    lat_norm: Ref,
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    sr: ScratchRefs,
) void {
    const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
    const src = if (rows > 32) sr.xp_sums else sr.xp_out;
    e.setPipeline(p.xp_combine_norm_bf16);
    e.setBuffer(src.buf, src.off, 0);
    e.setBuffer(tids.buf, tids.off, 1);
    e.setBuffer(sr.where.buf, sr.where.off, 2);
    e.setBuffer(tw.buf, tw.off, 3);
    e.setBuffer(norm_w.buf, norm_w.off, 4);
    e.setBuffer(lat_norm.buf, lat_norm.off, 5);
    e.setValue(ma, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
}

/// Standalone routedOutCombine helper.
pub fn routedOutCombine(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    xm: *const MoeWeight,
    tids: Ref,
    tw: Ref,
    norm_w: Ref,
    lat_norm: Ref,
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    sr: ScratchRefs,
) void {
    if (rows <= 32) {
        p.routedW2Out(e, xm, tids, rows, latent, max_inter, experts, topk, sr);
        sync(e);
    }
    p.routedCombineBf16(e, tids, tw, norm_w, lat_norm, rows, latent, max_inter, experts, topk, sr);
}
