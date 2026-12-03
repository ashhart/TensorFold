//! MoE blocks: the router, each expert's projections and the weighted combine.
const std = @import("std");
const model = @import("model.zig");
const gpu = @import("gpu.zig");
const kmoe = @import("kernels_moe.zig");
const kops = @import("kernels_ops.zig");
const BufferRef = model.BufferRef;
const Model = model.Model;
const MoeWeights = model.MoeWeights;
const StackedExpertWeight = model.StackedExpertWeight;
const ceilDiv = model.ceilDiv;
const gsIndex = model.gsIndex;

pub fn dispatchMoeExpert(
    self: *const Model,
    enc: *gpu.Encoder,
    x_ref: BufferRef,
    ew: StackedExpertWeight,
    ids_ref: BufferRef,
    y_ref: BufferRef,
    rows: u32,
    top_k: u32,
    flags: u32,
) void {
    const gx = ceilDiv(ew.n, kmoe.MOE_GEMV_ROWS_PER_WG);
    switch (ew.storage) {
        .qk4 => {
            enc.setPipeline(self.p.moe_gemv_qk4.?);
            enc.setRef(x_ref, 0);
            enc.setRef(ew.w, 1);
            enc.setRef(ids_ref, 2);
            enc.setRef(y_ref, 3);
            enc.setU32Pair(ew.k, ew.n, 4);
            enc.setU32Pair(top_k, flags, 5);
            enc.dispatchGroups(gx, top_k, rows);
        },
        .q4 => {
            const gi = gsIndex(ew.group_size).?;
            const bi: usize = if (ew.scale_is_bf16) 1 else 0;
            enc.setPipeline(self.p.moe_gemv_q4[gi][bi].?);
            enc.setRef(x_ref, 0);
            enc.setRef(ew.w, 1);
            enc.setRef(ew.scales, 2);
            enc.setRef(ew.biases, 3);
            enc.setRef(ids_ref, 4);
            enc.setRef(y_ref, 5);
            enc.setU32Pair(ew.k, ew.n, 6);
            enc.setU32Pair(top_k, flags, 7);
            enc.dispatchGroups(gx, top_k, rows);
        },
        .bf16 => {
            enc.setPipeline(self.p.moe_gemv_bf16.?);
            enc.setRef(x_ref, 0);
            enc.setRef(ew.w, 1);
            enc.setRef(ids_ref, 2);
            enc.setRef(y_ref, 3);
            enc.setU32Pair(ew.k, ew.n, 4);
            enc.setU32Pair(top_k, flags, 5);
            enc.dispatchGroups(gx, top_k, rows);
        },
        .tfq5 => unreachable,
    }
}

pub fn dispatchMoeBlock(self: *const Model, enc: *gpu.Encoder, mw: MoeWeights, rows: u32) void {
    const c = self.c;
    const h: u32 = @intCast(c.hidden_size);
    const top_k: u32 = @intCast(c.num_experts_per_tok);
    const moe_inter: u32 = @intCast(c.moe_intermediate_size);

    _ = self.dispatchLinear(enc, self.normed_buf.view(0), mw.gate_proj, self.moe_logits_buf.view(0), rows, false);
    enc.barrier();

    var r_flags: u32 = 0;
    if (c.moe_use_sigmoid or mw.is_relu2) r_flags |= kmoe.MOE_ROUTE_FLAG_SIGMOID;
    if (c.norm_topk_prob) r_flags |= kmoe.MOE_ROUTE_FLAG_NORM_TOPK;
    const rp = kmoe.MoeRouteParams{
        .m = rows,
        .n_experts = @intCast(c.n_routed_experts),
        .top_k = top_k,
        .flags = r_flags,
        .n_group = @intCast(c.n_group),
        .topk_group = @intCast(c.topk_group),
        .routed_scaling_factor = c.routed_scaling_factor,
        .bias_dtype = if (mw.gate_bias) |gb| @backingInt(gb.dtype) else 0,
    };
    enc.setPipeline(self.p.moe_router_topk.?);
    enc.setBuffer(self.moe_logits_buf, 0, 0);
    enc.setAddr(if (mw.gate_bias) |gb| gb.ref.gpu_addr else 0, 1);
    enc.setBuffer(self.moe_ids_buf, 0, 2);
    enc.setBuffer(self.moe_weights_buf, 0, 3);
    enc.setValue(rp, 4);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();

    self.dispatchMoeExpert(enc, self.normed_buf.view(0), mw.fc1_or_gate, self.moe_ids_buf.view(0), self.moe_gate_buf.view(0), rows, top_k, 0);
    if (mw.up) |up_e| {
        self.dispatchMoeExpert(enc, self.normed_buf.view(0), up_e, self.moe_ids_buf.view(0), self.moe_up_buf.view(0), rows, top_k, 0);
    }
    enc.barrier();

    const act_elems = rows * top_k * moe_inter;
    const act_mode: u32 = if (mw.is_relu2) kmoe.MOE_ACT_RELU2 else if (c.use_geglu) kmoe.MOE_ACT_GEGLU else kmoe.MOE_ACT_SWIGLU;
    enc.setPipeline(self.p.moe_act_mul.?);
    enc.setBuffer(self.moe_gate_buf, 0, 0);
    enc.setAddr(if (mw.up != null) self.moe_up_buf.gpu_addr else 0, 1);
    enc.setBuffer(self.moe_act_buf, 0, 2);
    enc.setU32Pair(act_elems, act_mode, 3);
    enc.dispatchGroups(ceilDiv(act_elems, kmoe.VEC_WG_SIZE), 1, 1);
    enc.barrier();

    self.dispatchMoeExpert(enc, self.moe_act_buf.view(0), mw.down, self.moe_ids_buf.view(0), self.moe_out_buf.view(0), rows, top_k, kmoe.MOE_GEMV_FLAG_PER_SLOT_X);
    enc.barrier();

    if (mw.has_shared) {
        var sd_used_f16 = false;
        if (mw.shared_gate) |sg| {
            const su = mw.shared_up.?;
            const sd = mw.shared_down.?;
            const sh_i = sg.n;
            self.dispatchLinearGroup(enc, self.normed_buf.view(0), &.{
                .{ .lw = sg, .y_ref = self.mlp_gate_buf.view(0) },
                .{ .lw = su, .y_ref = self.mlp_up_buf.view(0) },
            }, rows);
            enc.barrier();
            const sh_elems = rows * sh_i;
            enc.setPipeline(self.p.mlp_act);
            enc.setBuffer(self.mlp_gate_buf, 0, 0);
            enc.setBuffer(self.mlp_up_buf, 0, 1);
            enc.setBuffer(self.act_buf, 0, 2);
            enc.setU32Pair(sh_elems, 0, 3);
            enc.dispatchGroups(ceilDiv(sh_elems, kops.vec_wg_size), 1, 1);
            enc.barrier();
            sd_used_f16 = self.dispatchLinear(enc, self.act_buf.view(0), sd, self.moe_shared_out_buf.view(0), rows, false);
        } else if (mw.shared_up) |su| {
            const sd = mw.shared_down.?;
            _ = self.dispatchLinear(enc, self.normed_buf.view(0), su, self.mlp_gate_buf.view(0), rows, false);
            enc.barrier();
            const sh_elems = rows * su.n;
            enc.setPipeline(self.p.moe_act_mul.?);
            enc.setBuffer(self.mlp_gate_buf, 0, 0);
            enc.setAddr(0, 1);
            enc.setBuffer(self.act_buf, 0, 2);
            enc.setU32Pair(sh_elems, kmoe.MOE_ACT_RELU2, 3);
            enc.dispatchGroups(ceilDiv(sh_elems, kmoe.VEC_WG_SIZE), 1, 1);
            enc.barrier();
            sd_used_f16 = self.dispatchLinear(enc, self.act_buf.view(0), sd, self.moe_shared_out_buf.view(0), rows, false);
        }
        if (mw.shared_gate_vec) |sgv| {
            if (sd_used_f16) enc.barrier();
            _ = self.dispatchLinear(enc, self.normed_buf.view(0), sgv, self.moe_shared_gate_buf.view(0), rows, false);
        }
        enc.barrier();
    }

    enc.setPipeline(self.p.moe_weighted_combine.?);
    enc.setBuffer(self.moe_out_buf, 0, 0);
    enc.setBuffer(self.moe_weights_buf, 0, 1);
    enc.setAddr(if (mw.has_shared) self.moe_shared_out_buf.gpu_addr else 0, 2);
    enc.setAddr(if (mw.shared_gate_vec != null) self.moe_shared_gate_buf.gpu_addr else 0, 3);
    enc.setBuffer(self.delta_buf, 0, 4);
    enc.setU32Pair(h, top_k, 5);
    enc.setU32Pair(rows, 0, 6);
    enc.dispatchGroups(ceilDiv(h, kmoe.VEC_WG_SIZE), rows, 1);
    enc.barrier();
}
