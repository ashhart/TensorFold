//! Host causal-parity tests for exact vulkan_tf MoE, Ergo, and MLA dispatch overlap.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const model_mod = @import("model.zig");
const weights = @import("weights.zig");
const ergo = @import("ergo.zig");

const Context = gpu.Context;
const Encoder = gpu.Encoder;
const PushSlots = gpu.PushSlots;
const Model = model_mod.Model;

const Rec = struct {
    pipe: vk.VkPipeline,
    epoch: usize,
    gx: u32,
    gy: u32,
    gz: u32,
    slots: PushSlots,
};

const DispatchRecorder = struct {
    cur_pipe: vk.VkPipeline = 0,
    cur_slots: PushSlots = .{},
    epoch: usize = 0,
    count: usize = 0,
    recs: [128]Rec = undefined,

    fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
        return @ptrCast(@alignCast(cmd));
    }
    fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
        fromCmd(cmd).cur_pipe = pipe;
    }
    fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
        const src: *const PushSlots = @ptrCast(@alignCast(p_vals));
        fromCmd(cmd).cur_slots = src.*;
    }
    fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
        const self = fromCmd(cmd);
        if (self.count < self.recs.len) {
            self.recs[self.count] = .{
                .pipe = self.cur_pipe,
                .epoch = self.epoch,
                .gx = gx,
                .gy = gy,
                .gz = gz,
                .slots = self.cur_slots,
            };
        }
        self.count += 1;
    }
    fn barrier1(cmd: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
        fromCmd(cmd).epoch += 1;
    }

    fn findPipe(self: *const @This(), pipe: vk.VkPipeline, out_slot: ?usize, out_addr: ?u64) ?Rec {
        for (self.recs[0..@min(self.count, self.recs.len)]) |r| {
            if (r.pipe != pipe) continue;
            if (out_slot) |si| {
                if (out_addr) |addr| {
                    if (r.slots.addrs[si] != addr) continue;
                }
            }
            return r;
        }
        return null;
    }

    fn countPipe(self: *const @This(), pipe: vk.VkPipeline) usize {
        var n: usize = 0;
        for (self.recs[0..@min(self.count, self.recs.len)]) |r| {
            if (r.pipe == pipe) n += 1;
        }
        return n;
    }
};

fn initRecorderCtx(ctx: *Context, cbuf_mem: []u8) void {
    ctx.* = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.constants_bump = 0;
    ctx.constants_buf = .{
        .gpu_addr = 0x9000_0000,
        .ptr = cbuf_mem.ptr,
        .len = cbuf_mem.len,
        .host_visible = true,
        .coherent = true,
    };
    ctx.dev.cmdBindPipeline = &DispatchRecorder.bindPipeline;
    ctx.dev.cmdPushConstants = &DispatchRecorder.pushConstants;
    ctx.dev.cmdDispatch = &DispatchRecorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &DispatchRecorder.barrier1;
}

test "dispatchMoeBlock overlaps shared expert with routed MoE and stays dependency-exact" {
    var cbuf_mem: [4096]u8 align(64) = @splat(0);
    var ctx: Context = undefined;
    initRecorderCtx(&ctx, &cbuf_mem);

    const P_GEMV_QK4: vk.VkPipeline = 101;
    const P_F32_F16: vk.VkPipeline = 102;
    const P_WMMA_128: vk.VkPipeline = 103;
    const P_ROUTER: vk.VkPipeline = 104;
    const P_MOE_QK4: vk.VkPipeline = 105;
    const P_MOE_ACT: vk.VkPipeline = 106;
    const P_MLP_ACT: vk.VkPipeline = 107;
    const P_COMBINE: vk.VkPipeline = 108;
    const P_F32_BF16: vk.VkPipeline = 109;
    const P_WMMA_BF16: vk.VkPipeline = 110;

    var m: Model = undefined;
    m.ctx = &ctx;
    m.c = .{
        .hidden_size = 2048,
        .intermediate_size = 4096,
        .num_layers = 1,
        .vocab_size = 32000,
        .num_heads = 16,
        .num_kv_heads = 8,
        .head_dim = 128,
        .rms_eps = 1e-6,
        .rope_dims = 128,
        .rope_theta = 1000000.0,
        .n_routed_experts = 64,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 1024,
        .moe_shared_intermediate_size = 2048,
    };
    m.p = .{
        .ctx = &ctx,
        .embed = .{ .handle = 1 },
        .mlp_act = .{ .handle = P_MLP_ACT },
        .argmax_f32 = .{ .handle = 2 },
        .gemv_qk4 = .{ .handle = P_GEMV_QK4 },
        .f32_to_f16 = .{ .handle = P_F32_F16 },
        .f32_to_bf16 = .{ .handle = P_F32_BF16 },
        .gemm_wmma_128x64_qk4_256_k64_v4 = .{ .handle = P_WMMA_128 },
        .gemm_wmma_bf16 = .{ .handle = P_WMMA_BF16 },
        .gemm_wmma_bf16_native = true,
        .moe_router_topk = .{ .handle = P_ROUTER },
        .moe_gemv_qk4 = .{ .handle = P_MOE_QK4 },
        .moe_act_mul = .{ .handle = P_MOE_ACT },
        .moe_weighted_combine = .{ .handle = P_COMBINE },
    };
    m.use_dense128_v4 = true;
    m.use_m16_v4 = false;
    m.normed_buf = .{ .gpu_addr = 0x1000_0000 };
    m.x_f16_buf = .{ .gpu_addr = 0x1100_0000, .len = 64 * 1024 * 1024 };
    m.splitk_buf = null;
    m.moe_logits_buf = .{ .gpu_addr = 0x1200_0000 };
    m.moe_ids_buf = .{ .gpu_addr = 0x1300_0000 };
    m.moe_weights_buf = .{ .gpu_addr = 0x1400_0000 };
    m.moe_gate_buf = .{ .gpu_addr = 0x1500_0000 };
    m.moe_up_buf = .{ .gpu_addr = 0x1600_0000 };
    m.moe_act_buf = .{ .gpu_addr = 0x1700_0000 };
    m.moe_out_buf = .{ .gpu_addr = 0x1800_0000 };
    m.mlp_gate_buf = .{ .gpu_addr = 0x1900_0000 };
    m.mlp_up_buf = .{ .gpu_addr = 0x1A00_0000 };
    m.act_buf = .{ .gpu_addr = 0x1B00_0000 };
    m.moe_shared_out_buf = .{ .gpu_addr = 0x1C00_0000 };
    m.moe_shared_gate_buf = .{ .gpu_addr = 0x1D00_0000 };
    m.delta_buf = .{ .gpu_addr = 0x1E00_0000 };

    const mw = model_mod.MoeWeights{
        .gate_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x2000_0000 }, .n = 64, .k = 2048 },
        .fc1_or_gate = .{ .storage = .qk4, .w = .{ .gpu_addr = 0x2100_0000 }, .n = 1024, .k = 2048 },
        .up = .{ .storage = .qk4, .w = .{ .gpu_addr = 0x2200_0000 }, .n = 1024, .k = 2048 },
        .down = .{ .storage = .qk4, .w = .{ .gpu_addr = 0x2300_0000 }, .n = 2048, .k = 1024 },
        .has_shared = true,
        .shared_gate = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x2400_0000 }, .n = 2048, .k = 2048 },
        .shared_up = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x2500_0000 }, .n = 2048, .k = 2048 },
        .shared_down = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x2600_0000 }, .n = 2048, .k = 2048 },
        .shared_gate_vec = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x2700_0000 }, .n = 1, .k = 2048 },
    };

    var rec_dec = DispatchRecorder{};
    var enc_dec = Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_dec) };
    m.dispatchMoeBlock(&enc_dec, mw, 1);

    const dec_gate = rec_dec.findPipe(P_GEMV_QK4, 2, m.moe_logits_buf.gpu_addr).?;
    const dec_sg = rec_dec.findPipe(P_GEMV_QK4, 2, m.mlp_gate_buf.gpu_addr).?;
    const dec_su = rec_dec.findPipe(P_GEMV_QK4, 2, m.mlp_up_buf.gpu_addr).?;
    const dec_sgv = rec_dec.findPipe(P_GEMV_QK4, 2, m.moe_shared_gate_buf.gpu_addr).?;
    const dec_router = rec_dec.findPipe(P_ROUTER, null, null).?;
    const dec_sh_act = rec_dec.findPipe(P_MLP_ACT, null, null).?;
    const dec_r_gate = rec_dec.findPipe(P_MOE_QK4, 3, m.moe_gate_buf.gpu_addr).?;
    const dec_sh_dn = rec_dec.findPipe(P_GEMV_QK4, 2, m.moe_shared_out_buf.gpu_addr).?;
    const dec_r_act = rec_dec.findPipe(P_MOE_ACT, null, null).?;
    const dec_r_dn = rec_dec.findPipe(P_MOE_QK4, 3, m.moe_out_buf.gpu_addr).?;
    const dec_comb = rec_dec.findPipe(P_COMBINE, null, null).?;

    try std.testing.expectEqual(dec_gate.epoch, dec_sg.epoch);
    try std.testing.expectEqual(dec_gate.epoch, dec_su.epoch);
    try std.testing.expectEqual(dec_gate.epoch, dec_sgv.epoch);
    try std.testing.expect(dec_gate.epoch < dec_router.epoch);
    try std.testing.expectEqual(dec_router.epoch, dec_sh_act.epoch);
    try std.testing.expect(dec_router.epoch < dec_r_gate.epoch);
    try std.testing.expectEqual(dec_r_gate.epoch, dec_sh_dn.epoch);
    try std.testing.expect(dec_r_gate.epoch < dec_r_act.epoch);
    try std.testing.expect(dec_r_act.epoch < dec_r_dn.epoch);
    try std.testing.expect(dec_r_dn.epoch < dec_comb.epoch);
    try std.testing.expect(dec_sh_dn.epoch < dec_comb.epoch);
    try std.testing.expectEqual(@as(usize, 6), rec_dec.epoch);

    var rec_pre = DispatchRecorder{};
    var enc_pre = Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_pre) };
    m.dispatchMoeBlock(&enc_pre, mw, 128);

    try std.testing.expectEqual(@as(usize, 2), rec_pre.countPipe(P_F32_F16));
    const pre_r_gate = rec_pre.findPipe(P_MOE_QK4, 3, m.moe_gate_buf.gpu_addr).?;
    const pre_sh_dn = rec_pre.findPipe(P_WMMA_128, 2, m.moe_shared_out_buf.gpu_addr).?;
    const pre_r_act = rec_pre.findPipe(P_MOE_ACT, null, null).?;
    const pre_comb = rec_pre.findPipe(P_COMBINE, null, null).?;
    try std.testing.expect(pre_r_gate.epoch < pre_r_act.epoch);
    try std.testing.expectEqual(pre_sh_dn.epoch, pre_r_act.epoch);
    try std.testing.expect(pre_sh_dn.epoch < pre_comb.epoch);
    try std.testing.expectEqual(@as(usize, 7), rec_pre.epoch);

    // Mixed native-BF16 + QK4 linear group inserts protective barrier before overwriting x_f16_buf.
    var rec_mix = DispatchRecorder{};
    var enc_mix = Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_mix) };
    m.dispatchLinearGroup(&enc_mix, m.normed_buf.view(0), &.{
        .{ .lw = .{ .kind = .bf16, .w = .{ .gpu_addr = 0x3000_0000 }, .n = 64, .k = 2048 }, .y_ref = m.moe_logits_buf.view(0) },
        .{ .lw = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x3100_0000 }, .n = 2048, .k = 2048 }, .y_ref = m.mlp_gate_buf.view(0) },
    }, 128);
    const bf_gemm = rec_mix.findPipe(P_WMMA_BF16, null, null).?;
    const f16_cast = rec_mix.findPipe(P_F32_F16, null, null).?;
    try std.testing.expect(bf_gemm.epoch < f16_cast.epoch);
}

test "MLA has_q_lora and captureTapIfNeeded preserve causal epochs while eliminating barriers" {
    var cbuf_mem: [4096]u8 align(64) = @splat(0);
    var ctx: Context = undefined;
    initRecorderCtx(&ctx, &cbuf_mem);

    const P_RMS: vk.VkPipeline = 201;
    const P_ADD_RMS: vk.VkPipeline = 202;
    const P_GEMV_QK4: vk.VkPipeline = 203;
    const P_MLA_Q_ROPE: vk.VkPipeline = 204;
    const P_MLA_KV_PREP: vk.VkPipeline = 205;
    const P_MLA_KV_SCAT: vk.VkPipeline = 206;
    const P_MLA_ATTN: vk.VkPipeline = 207;
    const P_MLP_ACT: vk.VkPipeline = 208;
    const P_COPY_F32: vk.VkPipeline = 209;
    const P_F32_F16: vk.VkPipeline = 210;
    const P_WMMA_M64: vk.VkPipeline = 211;

    var layers = [_]weights.LayerWeights{.{
        .kind = .full,
        .is_moe = false,
        .input_norm = .{ .ref = .{ .gpu_addr = 0x5000_0000 }, .dtype = .f32 },
        .post_attn_norm = .{ .ref = .{ .gpu_addr = 0x5001_0000 }, .dtype = .f32 },
        .mla = .{
            .has_q_lora = true,
            .q_a_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x5100_0000 }, .n = 1536, .k = 2048 },
            .q_a_norm = .{ .ref = .{ .gpu_addr = 0x5101_0000 }, .dtype = .f32 },
            .q_b_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x5102_0000 }, .n = 3072, .k = 1536 },
            .kv_a_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x5103_0000 }, .n = 576, .k = 2048 },
            .kv_a_norm = .{ .ref = .{ .gpu_addr = 0x5104_0000 }, .dtype = .f32 },
            .kv_b_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x5105_0000 }, .n = 4096, .k = 512 },
            .o_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x5106_0000 }, .n = 2048, .k = 2048 },
        },
        .gate_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x5107_0000 }, .n = 4096, .k = 2048 },
        .up_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x5108_0000 }, .n = 4096, .k = 2048 },
        .down_proj = .{ .kind = .qk4, .w = .{ .gpu_addr = 0x5109_0000 }, .n = 2048, .k = 4096 },
    }};

    var m: Model = undefined;
    m.ctx = &ctx;
    m.pos = 12;
    m.c = .{
        .num_layers = 1,
        .vocab_size = 32000,
        .hidden_size = 2048,
        .intermediate_size = 4096,
        .num_heads = 16,
        .num_kv_heads = 16,
        .head_dim = 128,
        .rms_eps = 1e-6,
        .rope_dims = 64,
        .rope_theta = 10000.0,
        .use_mla = true,
        .q_lora_rank = 1536,
        .kv_lora_rank = 512,
        .qk_nope_head_dim = 128,
        .qk_rope_head_dim = 64,
        .v_head_dim = 128,
        .mla_attn_scale = 0.07216878,
    };
    m.w = undefined;
    m.w.layers = &layers;
    m.w.norm_plus_one = false;
    m.w.inv_freq = .{ .gpu_addr = 0x5200_0000 };
    m.w.final_norm = .{ .ref = .{ .gpu_addr = 0x5201_0000 }, .dtype = .f32 };
    m.p = .{
        .ctx = &ctx,
        .embed = .{ .handle = 1 },
        .mlp_act = .{ .handle = P_MLP_ACT },
        .argmax_f32 = .{ .handle = 2 },
        .rms_norm = .{ .{ .handle = P_RMS }, null, null },
        .add_rms_norm = .{ .{ .handle = P_ADD_RMS }, null, null },
        .gemv_qk4 = .{ .handle = P_GEMV_QK4 },
        .f32_to_f16 = .{ .handle = P_F32_F16 },
        .gemm_wmma_qk4 = .{ .handle = P_WMMA_M64 },
        .mla_q_rope = .{ .handle = P_MLA_Q_ROPE },
        .mla_kv_prep = .{ .handle = P_MLA_KV_PREP },
        .mla_kv_scatter = .{ .handle = P_MLA_KV_SCAT },
        .mla_decode_attn = .{ .handle = P_MLA_ATTN },
        .copy_f32 = .{ .handle = P_COPY_F32 },
    };
    m.use_dense128_v4 = false;
    m.use_m16_v4 = false;
    m.h_buf = .{ .gpu_addr = 0x6000_0000 };
    m.normed_buf = .{ .gpu_addr = 0x6100_0000 };
    m.delta_buf = .{ .gpu_addr = 0x6200_0000 };
    m.act_buf = .{ .gpu_addr = 0x6300_0000 };
    m.q_buf = .{ .gpu_addr = 0x6400_0000 };
    m.k_cache_buf = .{ .gpu_addr = 0x6500_0000 };
    m.v_cache_buf = .{ .gpu_addr = 0x6600_0000 };
    m.kv_layer_stride = 0x10000;
    m.mla_q_raw_buf = .{ .gpu_addr = 0x6700_0000 };
    m.mla_q_norm_buf = .{ .gpu_addr = 0x6800_0000 };
    m.mla_kv_a_buf = .{ .gpu_addr = 0x6900_0000 };
    m.mla_kv_lat_buf = .{ .gpu_addr = 0x6A00_0000 };
    m.mla_kpe_buf = .{ .gpu_addr = 0x6B00_0000 };
    m.mla_kv_b_buf = .{ .gpu_addr = 0x6C00_0000 };
    m.mlp_gate_buf = .{ .gpu_addr = 0x6D00_0000 };
    m.mlp_up_buf = .{ .gpu_addr = 0x6E00_0000 };
    m.x_f16_buf = .{ .gpu_addr = 0x6F00_0000, .len = 64 * 1024 * 1024 };
    m.splitk_buf = null;
    m.taps_buf = .{ .gpu_addr = 0x7000_0000 };
    m.taps_layer_stride = 0x10000;
    m.num_tap_layers = 1;
    m.tap_layers[0] = 0;

    var rec_dec = DispatchRecorder{};
    var enc_dec = Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_dec) };
    m.forwardStackLayers(&enc_dec, 1, true, true, true);

    const d_qa_norm = rec_dec.findPipe(P_RMS, 2, m.mla_q_norm_buf.gpu_addr).?;
    const d_kv_prep = rec_dec.findPipe(P_MLA_KV_PREP, null, null).?;
    const d_qb = rec_dec.findPipe(P_GEMV_QK4, 2, m.q_buf.gpu_addr).?;
    const d_kvb = rec_dec.findPipe(P_GEMV_QK4, 2, m.mla_kv_b_buf.gpu_addr).?;
    const d_qrope = rec_dec.findPipe(P_MLA_Q_ROPE, null, null).?;
    const d_kvscat = rec_dec.findPipe(P_MLA_KV_SCAT, null, null).?;
    const d_attn = rec_dec.findPipe(P_MLA_ATTN, null, null).?;
    const d_tap = rec_dec.findPipe(P_COPY_F32, null, null).?;

    try std.testing.expectEqual(d_qa_norm.epoch, d_kv_prep.epoch);
    try std.testing.expect(d_kv_prep.epoch < d_qb.epoch);
    try std.testing.expectEqual(d_qb.epoch, d_kvb.epoch);
    try std.testing.expect(d_qb.epoch < d_qrope.epoch);
    try std.testing.expectEqual(d_qrope.epoch, d_kvscat.epoch);
    try std.testing.expect(d_kvscat.epoch < d_attn.epoch);
    try std.testing.expectEqual(rec_dec.epoch, d_tap.epoch);

    var rec_pre = DispatchRecorder{};
    var enc_pre = Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_pre) };
    m.forwardStackLayers(&enc_pre, 64, false, false, true);

    const p_qa_norm = rec_pre.findPipe(P_RMS, 2, m.mla_q_norm_buf.gpu_addr).?;
    const p_kv_prep = rec_pre.findPipe(P_MLA_KV_PREP, null, null).?;
    const p_qb = rec_pre.findPipe(P_WMMA_M64, 2, m.q_buf.gpu_addr).?;
    const p_qrope = rec_pre.findPipe(P_MLA_Q_ROPE, null, null).?;
    const p_kvb = rec_pre.findPipe(P_WMMA_M64, 2, m.mla_kv_b_buf.gpu_addr).?;
    const p_kvscat = rec_pre.findPipe(P_MLA_KV_SCAT, null, null).?;
    const p_attn = rec_pre.findPipe(P_MLA_ATTN, null, null).?;

    try std.testing.expectEqual(p_qa_norm.epoch, p_kv_prep.epoch);
    try std.testing.expect(p_kv_prep.epoch < p_qb.epoch);
    try std.testing.expect(p_qb.epoch < p_qrope.epoch);
    try std.testing.expect(p_qrope.epoch <= p_kvb.epoch);
    try std.testing.expect(p_kvb.epoch < p_kvscat.epoch);
    try std.testing.expect(p_kvscat.epoch < p_attn.epoch);
}

test "forwardErgoLayers overlaps shared expert with routed MoE on decode and prefill" {
    var cbuf_mem: [4096]u8 align(64) = @splat(0);
    var ctx: Context = undefined;
    initRecorderCtx(&ctx, &cbuf_mem);

    const P_E_RMS: vk.VkPipeline = 301;
    const P_E_QK: vk.VkPipeline = 302;
    const P_E_RES: vk.VkPipeline = 303;
    const P_E_RELU2: vk.VkPipeline = 304;
    const P_E_RTR: vk.VkPipeline = 305;
    const P_E_SUM: vk.VkPipeline = 306;
    const P_GEMV_BF16: vk.VkPipeline = 307;
    const P_WMMA_BF16: vk.VkPipeline = 308;
    const P_F32_F16: vk.VkPipeline = 309;
    const P_MOE_BF16: vk.VkPipeline = 310;
    const P_GQA_DEC: vk.VkPipeline = 311;
    const P_GQA_PRE: vk.VkPipeline = 312;

    var layers = [_]weights.LayerWeights{.{
        .kind = .full,
        .is_moe = true,
        .input_norm = .{ .ref = .{ .gpu_addr = 0x8000_0000 }, .dtype = .bf16 },
        .post_attn_norm = .{ .ref = .{ .gpu_addr = 0x8001_0000 }, .dtype = .bf16 },
        .pre_ff_norm = .{ .ref = .{ .gpu_addr = 0x8002_0000 }, .dtype = .bf16 },
        .post_ff_norm = .{ .ref = .{ .gpu_addr = 0x8003_0000 }, .dtype = .bf16 },
        .moe = .{
            .gate_proj = .{ .kind = .bf16, .w = .{ .gpu_addr = 0x8100_0000 }, .n = 64, .k = 2048 },
            .fc1_or_gate = .{ .storage = .bf16, .w = .{ .gpu_addr = 0x8101_0000 }, .n = 1024, .k = 2048 },
            .down = .{ .storage = .bf16, .w = .{ .gpu_addr = 0x8102_0000 }, .n = 2048, .k = 1024 },
            .has_shared = true,
            .shared_up = .{ .kind = .bf16, .w = .{ .gpu_addr = 0x8103_0000 }, .n = 2048, .k = 2048 },
            .shared_down = .{ .kind = .bf16, .w = .{ .gpu_addr = 0x8104_0000 }, .n = 2048, .k = 2048 },
        },
    }};
    var ergo_layers = [_]weights.ErgoLayerWeights{.{
        .wqkv = .{ .kind = .bf16, .w = .{ .gpu_addr = 0x8200_0000 }, .n = 4096, .k = 2048 },
        .wo = .{ .kind = .bf16, .w = .{ .gpu_addr = 0x8201_0000 }, .n = 2048, .k = 2048 },
        .q_norm = .{ .ref = .{ .gpu_addr = 0x8202_0000 }, .dtype = .bf16 },
        .k_norm = .{ .ref = .{ .gpu_addr = 0x8203_0000 }, .dtype = .bf16 },
        .post_attn_res = .{ .alpha = .{ .gpu_addr = 0x8204_0000 }, .beta = .{ .gpu_addr = 0x8205_0000 } },
        .post_ffn_res = .{ .alpha = .{ .gpu_addr = 0x8206_0000 }, .beta = .{ .gpu_addr = 0x8207_0000 } },
        .expert_output_norm = .{ .ref = .{ .gpu_addr = 0x8208_0000 }, .dtype = .bf16 },
        .shared_output_norm = .{ .ref = .{ .gpu_addr = 0x8209_0000 }, .dtype = .bf16 },
    }};

    var m: Model = undefined;
    m.ctx = &ctx;
    m.pos = 0;
    m.max_context = 4096;
    m.c = .{
        .arch = .ergo,
        .num_layers = 1,
        .vocab_size = 32000,
        .hidden_size = 2048,
        .intermediate_size = 4096,
        .num_heads = 16,
        .num_kv_heads = 8,
        .head_dim = 128,
        .n_routed_experts = 64,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 1024,
        .rms_eps = 1e-12,
        .rope_dims = 128,
        .rope_theta = 1000000.0,
    };
    m.w = undefined;
    m.w.layers = &layers;
    m.w.ergo_layers = &ergo_layers;
    m.w.inv_freq = .{ .gpu_addr = 0x8300_0000 };
    m.w.final_norm = .{ .ref = .{ .gpu_addr = 0x8301_0000 }, .dtype = .bf16 };
    m.p = .{
        .ctx = &ctx,
        .embed = .{ .handle = 1 },
        .mlp_act = .{ .handle = 2 },
        .argmax_f32 = .{ .handle = 3 },
        .gemv_bf16 = .{ .handle = P_GEMV_BF16 },
        .gemm_wmma_bf16 = .{ .handle = P_WMMA_BF16 },
        .gemm_wmma_bf16_native = false,
        .f32_to_f16 = .{ .handle = P_F32_F16 },
        .moe_gemv_bf16 = .{ .handle = P_MOE_BF16 },
        .gqa_decode_attn = .{ .handle = P_GQA_DEC },
        .gqa_prefill_attn = .{ .handle = P_GQA_PRE },
        .ergo_pipes = ergo.ErgoPipelines{
            .ctx = &ctx,
            .rms_norm_bf16 = .{ .handle = P_E_RMS },
            .qk_norm_rope = .{ .handle = P_E_QK },
            .residual_norm = .{ .handle = P_E_RES },
            .relu2 = .{ .handle = P_E_RELU2 },
            .sigmoid_topk_router = .{ .handle = P_E_RTR },
            .expert_rmsnorm_sum = .{ .handle = P_E_SUM },
        },
    };
    m.h_buf = .{ .gpu_addr = 0x4000_0000 };
    m.normed_buf = .{ .gpu_addr = 0x4100_0000 };
    m.ergo_qkv_buf = .{ .gpu_addr = 0x4200_0000 };
    m.q_buf = .{ .gpu_addr = 0x4300_0000 };
    m.k_cache_buf = .{ .gpu_addr = 0x4400_0000 };
    m.v_cache_buf = .{ .gpu_addr = 0x4500_0000 };
    m.kv_layer_stride = 0x10000;
    m.act_buf = .{ .gpu_addr = 0x4600_0000 };
    m.delta_buf = .{ .gpu_addr = 0x4700_0000 };
    m.moe_logits_buf = .{ .gpu_addr = 0x4800_0000 };
    m.moe_ids_buf = .{ .gpu_addr = 0x4900_0000 };
    m.moe_weights_buf = .{ .gpu_addr = 0x4A00_0000 };
    m.moe_gate_buf = .{ .gpu_addr = 0x4B00_0000 };
    m.moe_act_buf = .{ .gpu_addr = 0x4C00_0000 };
    m.moe_out_buf = .{ .gpu_addr = 0x4D00_0000 };
    m.mlp_up_buf = .{ .gpu_addr = 0x4E00_0000 };
    m.moe_shared_out_buf = .{ .gpu_addr = 0x4F00_0000 };
    m.x_f16_buf = .{ .gpu_addr = 0x5000_0000, .len = 64 * 1024 * 1024 };
    m.taps_buf = null;

    var rec_dec = DispatchRecorder{};
    var enc_dec = Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_dec) };
    try m.forwardErgoLayers(&enc_dec, 1, true, false);

    const d_gate = rec_dec.findPipe(P_GEMV_BF16, 2, m.moe_logits_buf.gpu_addr).?;
    const d_su = rec_dec.findPipe(P_GEMV_BF16, 2, m.mlp_up_buf.gpu_addr).?;
    const d_rtr = rec_dec.findPipe(P_E_RTR, null, null).?;
    const d_sh_relu = rec_dec.findPipe(P_E_RELU2, 1, m.mlp_up_buf.gpu_addr).?;
    const d_exp_up = rec_dec.findPipe(P_MOE_BF16, 3, m.moe_gate_buf.gpu_addr).?;
    const d_sd = rec_dec.findPipe(P_GEMV_BF16, 2, m.moe_shared_out_buf.gpu_addr).?;
    const d_sum = rec_dec.findPipe(P_E_SUM, null, null).?;
    const d_res = rec_dec.findPipe(P_E_RES, 7, m.moe_shared_out_buf.gpu_addr).?;

    try std.testing.expectEqual(d_gate.epoch, d_su.epoch);
    try std.testing.expectEqual(d_rtr.epoch, d_sh_relu.epoch);
    try std.testing.expectEqual(d_exp_up.epoch, d_sd.epoch);
    try std.testing.expect(d_sd.epoch < d_res.epoch);
    try std.testing.expect(d_sum.epoch < d_res.epoch);

    var rec_pre = DispatchRecorder{};
    var enc_pre = Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_pre) };
    try m.forwardErgoLayers(&enc_pre, 32, true, false);

    const p_gate = rec_pre.findPipe(P_WMMA_BF16, 2, m.moe_logits_buf.gpu_addr).?;
    const p_su = rec_pre.findPipe(P_WMMA_BF16, 2, m.mlp_up_buf.gpu_addr).?;
    const p_sd = rec_pre.findPipe(P_WMMA_BF16, 2, m.moe_shared_out_buf.gpu_addr).?;
    const p_exp_relu = rec_pre.findPipe(P_E_RELU2, 1, m.moe_act_buf.gpu_addr).?;
    const last_row_off: usize = (32 - 1) * 2048 * 4;
    const p_res = rec_pre.findPipe(P_E_RES, 7, m.moe_shared_out_buf.view(last_row_off).gpu_addr).?;

    try std.testing.expectEqual(p_gate.epoch, p_su.epoch);
    try std.testing.expectEqual(p_sd.epoch, p_exp_relu.epoch);
    try std.testing.expect(p_sd.epoch < p_res.epoch);
    // 4 casts total: wqkv, wo, shared (gate_proj + su), and sd (saved 1 cast per MoE layer).
    try std.testing.expectEqual(@as(usize, 4), rec_pre.countPipe(P_F32_F16));
}
