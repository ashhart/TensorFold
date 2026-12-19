//! NemoChonk MoE layer dispatchers (fused gate+down, 4-bucket GPU route plan,
//! pre-gather X_sorted, concurrent batched<=4 || 16x64 || 32x128 || 64x128 WMMA, and combine RMSNorm).
const std = @import("std");
const gpu = @import("gpu.zig");
const weights = @import("nemochonk_weights.zig");
const kmxfp4 = @import("nemochonk_kernels_mxfp4.zig");
const nc_common = @import("nemochonk_kernels_common.zig");
const nc_layers = @import("nemochonk_layers.zig");
const nc_model = @import("nemochonk_model.zig");

const Encoder = gpu.Encoder;
const NemochonkModel = nc_model.NemochonkModel;

pub fn dispatchGateDown(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    const H = c.hidden;
    if (rows > 64) {
        enc.setPipeline(self.pipes.gemm_gate_down128);
        enc.setBuffer(self.sc.x_shortcut, 0, 0);
        enc.setRef(moe.gate_down_fused.ref, 1);
        enc.setBuffer(self.sc.rlogits, 0, 2);
        enc.setU32Pair(H, c.experts + c.latent, 3);
        enc.setU32Pair(H, c.experts, 4);
        enc.setU32Pair(c.latent, rows, 5);
        enc.setBuffer(self.sc.lat_in, 0, 6);
        enc.dispatchGroups(nc_common.ceilDiv(rows, 128), nc_common.ceilDiv(c.experts + c.latent, 128), 1);
    } else {
        nc_layers.encodeDense(self, enc, self.sc.x_shortcut.view(0), moe.gate, self.sc.rlogits.view(0), true, rows, H, c.experts, 0.0);
        nc_layers.encodeDense(self, enc, self.sc.x_shortcut.view(0), moe.down_proj, self.sc.lat_in.view(0), false, rows, H, c.latent, 0.0);
    }
}

pub fn dispatchRouterTopk(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    enc.setPipeline(self.pipes.router_topk);
    enc.setBuffer(self.sc.rlogits, 0, 0);
    enc.setRef(moe.router_biases, 1);
    enc.setBuffer(self.sc.tids, 0, 2);
    enc.setBuffer(self.sc.tw, 0, 3);
    enc.setU32Pair(c.experts, c.topk, 4);
    enc.setF32U32(c.routed_scale, rows, 5);
    enc.setU32Pair(@intFromBool(c.router_bias_on_logits), 0, 6);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn dispatchXpRoutePlan(self: *const NemochonkModel, enc: *Encoder, rows: u32) void {
    const c = &self.w.c;
    enc.setPipeline(self.pipes.xp_route_plan);
    enc.setBuffer(self.sc.tids, 0, 0);
    enc.setBuffer(self.sc.slots, 0, 1);
    enc.setBuffer(self.sc.nslots, 0, 2);
    enc.setBuffer(self.sc.pairs, 0, 3);
    enc.setBuffer(self.sc.where, 0, 4);
    enc.setBuffer(self.sc.xp_tiles, 0, 5);
    enc.setBuffer(self.sc.xp_ind, 0, 6);
    enc.setU32Pair(rows * c.topk, c.topk, 7);
    enc.setU32Pair(c.experts, c.moe_inter, 8);
    enc.setU32Pair(c.latent, if (rows <= 16) 16 else 4, 9);
    enc.dispatchGroups(1, 1, 1);
}

pub fn dispatchXpGatherX(self: *const NemochonkModel, enc: *Encoder, rows: u32) void {
    const c = &self.w.c;
    const total_pairs = rows * c.topk;
    enc.setPipeline(self.pipes.xp_gather_x);
    enc.setBuffer(self.sc.lat_in, 0, 0);
    enc.setBuffer(self.sc.pairs, 0, 1);
    enc.setBuffer(self.sc.xp_x_sorted, 0, 2);
    enc.setU32Pair(total_pairs, c.latent, 3);
    enc.dispatchGroups(nc_common.ceilDiv(total_pairs, 4), 1, 1);
}

/// Dispatch all active W1 buckets CONCURRENTLY (disjoint output rows in xp_act)!
pub fn dispatchXpW1(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    if (rows == 1) {
        enc.setPipeline(self.pipes.xp_w1_r1);
        enc.setBuffer(self.sc.lat_in, 0, 0);
        enc.setBuffer(moe.w1p, 0, 1);
        enc.setBuffer(moe.w1s, 0, 2);
        enc.setBuffer(self.sc.tids, 0, 3);
        enc.setBuffer(self.sc.xp_act, 0, 4);
        enc.setU32Pair(c.latent, c.moe_inter, 5);
        enc.setU32Pair(c.topk, @bitCast(c.clamp_scale), 6);
        enc.dispatchGroups(nc_common.ceilDiv(c.moe_inter, 32), c.topk, 1);
        return;
    }

    // Bucket 0 (rn <= 4): batched GEMV reading lat_in via pairs
    enc.setPipeline(self.pipes.xp_w1_batched);
    enc.setBuffer(self.sc.lat_in, 0, 0);
    enc.setBuffer(moe.w1p, 0, 1);
    enc.setBuffer(moe.w1s, 0, 2);
    enc.setBuffer(self.sc.slots, 0, 3);
    enc.setBuffer(self.sc.pairs, 0, 4);
    enc.setBuffer(self.sc.xp_act, 0, 5);
    enc.setU32Pair(c.latent, c.moe_inter, 6);
    enc.setF32U32(c.clamp_scale, 0, 7);
    enc.dispatchIndirect(self.sc.xp_ind, 0);

    if (rows > 16) {
        // Bucket 1 (5 <= rn <= 16): 16x64 WMMA reading contiguous xp_x_sorted
        enc.setPipeline(self.pipes.xp_w1_wmma16);
        enc.setBuffer(self.sc.xp_x_sorted, 0, 0);
        enc.setBuffer(moe.w1p, 0, 1);
        enc.setBuffer(moe.w1s, 0, 2);
        enc.setBuffer(self.sc.xp_tiles, 0, 3);
        enc.setBuffer(self.sc.xp_act, 0, 4);
        enc.setU32Pair(c.latent, c.moe_inter, 5);
        enc.setF32U32(c.clamp_scale, 0, 6);
        enc.dispatchIndirect(self.sc.xp_ind, 32);
        // Bucket 2 (17 <= rn <= 32): 32x128 WMMA
        enc.setPipeline(self.pipes.xp_w1_wmma32);
        enc.setBuffer(self.sc.xp_x_sorted, 0, 0);
        enc.setBuffer(moe.w1p, 0, 1);
        enc.setBuffer(moe.w1s, 0, 2);
        enc.setBuffer(self.sc.xp_tiles, 0, 3);
        enc.setBuffer(self.sc.xp_act, 0, 4);
        enc.setU32Pair(c.latent, c.moe_inter, 5);
        enc.setF32U32(c.clamp_scale, kmxfp4.XP_BUCKET_STRIDE, 6);
        enc.dispatchIndirect(self.sc.xp_ind, 64);

        // Bucket 3 (33 <= rn <= 64): 64x128 WMMA
        enc.setPipeline(self.pipes.xp_w1_wmma64);
        enc.setBuffer(self.sc.xp_x_sorted, 0, 0);
        enc.setBuffer(moe.w1p, 0, 1);
        enc.setBuffer(moe.w1s, 0, 2);
        enc.setBuffer(self.sc.xp_tiles, 0, 3);
        enc.setBuffer(self.sc.xp_act, 0, 4);
        enc.setU32Pair(c.latent, c.moe_inter, 5);
        enc.setF32U32(c.clamp_scale, 2 * kmxfp4.XP_BUCKET_STRIDE, 6);
        enc.dispatchIndirect(self.sc.xp_ind, 96);
    }
}

/// Dispatch all active W2 buckets CONCURRENTLY (disjoint output rows in xp_out)!
pub fn dispatchXpW2(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    if (rows == 1) {
        enc.setPipeline(self.pipes.xp_w2_r1);
        enc.setBuffer(self.sc.xp_act, 0, 0);
        enc.setBuffer(moe.w2p, 0, 1);
        enc.setBuffer(moe.w2s, 0, 2);
        enc.setBuffer(self.sc.tids, 0, 3);
        enc.setBuffer(self.sc.xp_out, 0, 4);
        enc.setU32Pair(c.moe_inter, c.latent, 5);
        enc.setU32Pair(c.topk, 0, 6);
        enc.dispatchGroups(nc_common.ceilDiv(c.latent, 8), c.topk, 1);
        return;
    }

    enc.setPipeline(self.pipes.xp_w2_batched);
    enc.setBuffer(self.sc.xp_act, 0, 0);
    enc.setBuffer(moe.w2p, 0, 1);
    enc.setBuffer(moe.w2s, 0, 2);
    enc.setBuffer(self.sc.slots, 0, 3);
    enc.setBuffer(self.sc.xp_out, 0, 4);
    enc.setU32Pair(c.moe_inter, c.latent, 5);
    enc.dispatchIndirect(self.sc.xp_ind, 16);

    if (rows > 16) {
        enc.setPipeline(self.pipes.xp_w2_wmma16);
        enc.setBuffer(self.sc.xp_act, 0, 0);
        enc.setBuffer(moe.w2p, 0, 1);
        enc.setBuffer(moe.w2s, 0, 2);
        enc.setBuffer(self.sc.xp_tiles, 0, 3);
        enc.setBuffer(self.sc.xp_out, 0, 4);
        enc.setU32Pair(c.moe_inter, c.latent, 5);
        enc.setF32U32(0.0, 0, 6);
        enc.dispatchIndirect(self.sc.xp_ind, 48);
        enc.setPipeline(self.pipes.xp_w2_wmma32);
        enc.setBuffer(self.sc.xp_act, 0, 0);
        enc.setBuffer(moe.w2p, 0, 1);
        enc.setBuffer(moe.w2s, 0, 2);
        enc.setBuffer(self.sc.xp_tiles, 0, 3);
        enc.setBuffer(self.sc.xp_out, 0, 4);
        enc.setU32Pair(c.moe_inter, c.latent, 5);
        enc.setF32U32(0.0, kmxfp4.XP_BUCKET_STRIDE, 6);
        enc.dispatchIndirect(self.sc.xp_ind, 80);

        enc.setPipeline(self.pipes.xp_w2_wmma64);
        enc.setBuffer(self.sc.xp_act, 0, 0);
        enc.setBuffer(moe.w2p, 0, 1);
        enc.setBuffer(moe.w2s, 0, 2);
        enc.setBuffer(self.sc.xp_tiles, 0, 3);
        enc.setBuffer(self.sc.xp_out, 0, 4);
        enc.setU32Pair(c.moe_inter, c.latent, 5);
        enc.setF32U32(0.0, 2 * kmxfp4.XP_BUCKET_STRIDE, 6);
        enc.dispatchIndirect(self.sc.xp_ind, 112);
    }
}

pub fn dispatchXpCombine(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    if (rows == 1) {
        enc.setPipeline(self.pipes.xp_combine_r1);
        enc.setBuffer(self.sc.xp_out, 0, 0);
        enc.setBuffer(self.sc.tw, 0, 1);
        enc.setRef(moe.expert_norm, 2);
        enc.setBuffer(self.sc.lat_norm, 0, 3);
        enc.setU32Pair(c.latent, c.topk, 4);
        enc.setF32U32(c.norm_eps, 0, 5);
        enc.dispatchGroups(1, 1, 1);
    } else {
        enc.setPipeline(self.pipes.xp_combine);
        enc.setBuffer(self.sc.xp_out, 0, 0);
        enc.setBuffer(self.sc.where, 0, 1);
        enc.setBuffer(self.sc.tw, 0, 2);
        enc.setRef(moe.expert_norm, 3);
        enc.setBuffer(self.sc.lat_norm, 0, 4);
        enc.setU32Pair(c.latent, c.topk, 5);
        enc.setU32Pair(rows, @bitCast(c.norm_eps), 6);
        enc.dispatchGroups(rows, 1, 1);
    }
}

pub fn encodeMoeFrom(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, routed_in: gpu.BufferRef, rows: u32) void {
    const c = &self.w.c;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;

    if (routed_in.gpu_addr == self.sc.x_shortcut.gpu_addr) {
        dispatchGateDown(self, enc, moe, rows);
    } else {
        nc_layers.encodeDense(self, enc, routed_in, moe.gate, self.sc.rlogits.view(0), true, rows, H, c.experts, 0.0);
        nc_layers.encodeDense(self, enc, routed_in, moe.down_proj, self.sc.lat_in.view(0), false, rows, H, L, 0.0);
    }
    if (moe.shared_w1) |sw1| nc_layers.encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
    enc.barrier();

    dispatchRouterTopk(self, enc, moe, rows);
    if (moe.shared_w2) |sw2| nc_layers.encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
    enc.barrier();

    if (rows > 1) {
        dispatchXpRoutePlan(self, enc, rows);
        enc.indirectBarrier();
        if (rows > 16) {
            dispatchXpGatherX(self, enc, rows);
            enc.barrier();
        }
    }
    dispatchXpW1(self, enc, moe, rows);
    enc.barrier();
    dispatchXpW2(self, enc, moe, rows);
    enc.barrier();
    dispatchXpCombine(self, enc, moe, rows);
    enc.barrier();
    nc_layers.encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
    enc.barrier();
}

pub fn encodeMoe(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    encodeMoeFrom(self, enc, moe, self.sc.x_shortcut.view(0), rows);
}
