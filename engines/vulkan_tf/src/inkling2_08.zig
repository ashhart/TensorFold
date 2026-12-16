//! Part 8 of 9 of inkling2.zig: tests.
const gpu = @import("gpu.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const kdsp = @import("kernels_dspark.zig");
const BufferRef = gpu.BufferRef;
const ceilDiv = kink2.ceilDiv;
const CONV_VISIT_STRIDE = @import("inkling2_01.zig").CONV_VISIT_STRIDE;
const ControllerWeights = @import("inkling2_03.zig").ControllerWeights;
const DispatchConfig = @import("inkling2_02.zig").DispatchConfig;
const DispatchEnv = @import("inkling2_01.zig").DispatchEnv;
const HIDDEN_SIZE = @import("inkling2_01.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2_05.zig").Inkling2Model;
const KV_DIM = @import("inkling2_01.zig").KV_DIM;
const LayerWeights = @import("inkling2_03.zig").LayerWeights;
const MAX_PREFILL_CHUNK = @import("inkling2_01.zig").MAX_PREFILL_CHUNK;
const NUM_VISITS = @import("inkling2_01.zig").NUM_VISITS;
const PipeFlags = @import("inkling2_01.zig").PipeFlags;
const Pipelines = @import("inkling2_04.zig").Pipelines;
const std = @import("inkling2_01.zig").std;
const useLoopYF16 = @import("inkling2_01.zig").useLoopYF16;

const vk = @import("vk.zig");
const Rec = struct {
    pipe: vk.VkPipeline,
    epoch: usize,
    gx: u32,
    gy: u32,
    gz: u32,
    slots: gpu.PushSlots,
};
const Recorder = struct {
    cur_pipe: vk.VkPipeline = 0,
    cur_slots: gpu.PushSlots = .{},
    epoch: usize = 0,
    count: usize = 0,
    recs: [64]Rec = undefined,

    pub fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
        return @ptrCast(@alignCast(cmd));
    }
    pub fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
        fromCmd(cmd).cur_pipe = pipe;
    }
    pub fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
        const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
        fromCmd(cmd).cur_slots = src.*;
    }
    pub fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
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
            self.count += 1;
        }
    }
    pub fn pipelineBarrier(cmd: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
        fromCmd(cmd).epoch += 1;
    }
};

test "inkling2 recorder keeps its dispatch trace bounded when full" {
    var rec: Recorder = .{};
    const cmd: vk.VkCommandBuffer = @ptrCast(&rec);
    for (0..rec.recs.len + 2) |i| Recorder.dispatch(cmd, @intCast(i + 1), 2, 3);
    const recorded = rec.recs[0..rec.count];
    try std.testing.expectEqual(rec.recs.len, recorded.len);
    for (recorded, 0..) |entry, i| {
        try std.testing.expectEqual(@as(u32, @intCast(i + 1)), entry.gx);
        try std.testing.expectEqual(@as(u32, 2), entry.gy);
        try std.testing.expectEqual(@as(u32, 3), entry.gz);
    }
}

test "inkling2 wave 21 fused qkv loop ctrl dispatch abi and conv rollback overlap" {
    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.pipelineBarrier;

    const P_NORM_QKV_F16: vk.VkPipeline = 501;
    const P_GEMM_F16: vk.VkPipeline = 502;
    const P_F32_F16: vk.VkPipeline = 503;
    const P_UP_WMMA: vk.VkPipeline = 504;
    const P_UP_K64_V4: vk.VkPipeline = 505;
    const P_UP_QKV_V4: vk.VkPipeline = 506;
    const P_RMS: vk.VkPipeline = 507;
    const P_BLEND_RMS: vk.VkPipeline = 508;
    const P_CONV_RB: vk.VkPipeline = 509;

    const pipes = Pipelines{
        .ctx = &ctx,
        .loop_norm_pair_f16 = .{ .handle = 500 },
        .loop_norm_pair_qkv_f16 = .{ .handle = P_NORM_QKV_F16 },
        .loop_blend_rms_norm = .{ .handle = P_BLEND_RMS },
        .loop_ctrl_up_blend_wmma = .{ .handle = P_UP_WMMA },
        .loop_ctrl_up_blend_wmma_k64_v4 = .{ .handle = P_UP_K64_V4 },
        .loop_ctrl_up_blend_qkv_k64_v4 = .{ .handle = P_UP_QKV_V4 },
        .gemm_wmma_f16_nt = .{ .handle = P_GEMM_F16 },
        .f32_to_f16 = .{ .handle = P_F32_F16 },
        .rms_norm_f32 = .{ .handle = P_RMS },
    };

    var model = Inkling2Model{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{ .a = std.testing.allocator, .ctx = &ctx },
        .p = pipes,
        .max_context = 4096,
        .local_ring = 512,
        .global_ring = 4096,
        .use_wmma = true,
        .use_tfq3 = false,
        .cur_cfg = DispatchConfig.resolve(.{}, pipes.flags(), 128, 0),
        .bank0_buf = .{ .gpu_addr = 0x1000_0000, .len = 64 * 1024 * 1024 },
        .bank1_buf = .{ .gpu_addr = 0x2000_0000, .len = 64 * 1024 * 1024 },
        .hm_norm_buf = .{ .gpu_addr = 0x3000_0000, .len = 64 * 1024 * 1024 },
        .zeta_buf = .{ .gpu_addr = 0x4000_0000, .len = 16 * 1024 * 1024 },
        .x_f16_buf = .{ .gpu_addr = 0x5000_0000, .len = 64 * 1024 * 1024 },
        .x_f16_stride = 16 * 1024 * 1024,
        .conv_hist_buf = .{ .gpu_addr = 0x6000_0000, .len = NUM_VISITS * CONV_VISIT_STRIDE },
        .conv_hist_backup = .{ .gpu_addr = 0x6100_0000, .len = NUM_VISITS * CONV_VISIT_STRIDE },
        .conv_trace_buf = .{ .gpu_addr = 0x6200_0000, .len = 16 * 1024 * 1024 },
        .conv_rollback_pipe = .{ .handle = P_CONV_RB },
    };

    const rows: u32 = 128;
    const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
    const ar_q = BufferRef{ .gpu_addr = 0x7000_0000 };
    const ar_k_glob = BufferRef{ .gpu_addr = ar_q.gpu_addr + row_h_bytes };
    const ar_v_glob = BufferRef{ .gpu_addr = ar_q.gpu_addr + 2 * row_h_bytes };
    const msg_w_q = BufferRef{ .gpu_addr = 0x7100_0000 };
    const msg_w_k = BufferRef{ .gpu_addr = msg_w_q.gpu_addr + @as(usize, rows) * 8 };
    const msg_w_v = BufferRef{ .gpu_addr = msg_w_q.gpu_addr + 2 * @as(usize, rows) * 8 };
    const ctrls = [4]ControllerWeights{
        .{ .down = .{ .gpu_addr = 0x8000_0000 }, .forget = .{ .gpu_addr = 0x8100_0000 }, .gain = .{ .gpu_addr = 0x8200_0000 } },
        .{ .down = .{ .gpu_addr = 0x8001_0000 }, .forget = .{ .gpu_addr = 0x8101_0000 }, .gain = .{ .gpu_addr = 0x8201_0000 } },
        .{ .down = .{ .gpu_addr = 0x8002_0000 }, .forget = .{ .gpu_addr = 0x8102_0000 }, .gain = .{ .gpu_addr = 0x8202_0000 } },
        .{ .down = .{ .gpu_addr = 0x8003_0000 }, .forget = .{ .gpu_addr = 0x8103_0000 }, .gain = .{ .gpu_addr = 0x8203_0000 } },
    };
    const lw = LayerWeights{
        .q_inp_norm = .{ .gpu_addr = 0x9000_0000 },
        .k_inp_norm = .{ .gpu_addr = 0x9001_0000 },
        .v_inp_norm = .{ .gpu_addr = 0x9002_0000 },
    };
    const q_norm = BufferRef{ .gpu_addr = 0x9100_0000 };
    const k_norm = BufferRef{ .gpu_addr = 0x9100_0000 + row_h_bytes };
    const v_norm = BufferRef{ .gpu_addr = 0x9100_0000 + 2 * row_h_bytes };

    for ([_]bool{ false, true }) |is_glob| {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ak = if (is_glob) ar_k_glob else ar_q;
        const av = if (is_glob) ar_v_glob else ar_q;
        const ret_f16 = model.dispatchLoopControlQkv(&enc, ar_q, ak, av, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret_f16);

        var qkv_count: usize = 0;
        var single_count: usize = 0;
        var qkv_rec: Rec = undefined;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) {
                qkv_count += 1;
                qkv_rec = r;
            } else if (r.pipe == P_UP_K64_V4 or r.pipe == P_UP_WMMA) {
                single_count += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), qkv_count);
        try std.testing.expectEqual(@as(usize, 0), single_count);
        try std.testing.expectEqual(@as(u32, 36), qkv_rec.gx);
        try std.testing.expectEqual(@as(u32, 2), qkv_rec.gy);
        try std.testing.expectEqual(@as(u32, 1), qkv_rec.gz);
        try std.testing.expectEqual(ar_q.gpu_addr, qkv_rec.slots.addrs[0]);
        try std.testing.expectEqual(model.bank0_buf.gpu_addr, qkv_rec.slots.addrs[1]);
        try std.testing.expectEqual(model.bank1_buf.gpu_addr, qkv_rec.slots.addrs[2]);
        try std.testing.expectEqual(msg_w_q.gpu_addr, qkv_rec.slots.addrs[3]);
        try std.testing.expectEqual(model.x_f16_buf.gpu_addr, qkv_rec.slots.addrs[4]);
        try std.testing.expectEqual(ctrls[0].forget.gpu_addr, qkv_rec.slots.addrs[5]);
        try std.testing.expectEqual(ctrls[1].forget.gpu_addr, qkv_rec.slots.addrs[6]);
        try std.testing.expectEqual(ctrls[2].forget.gpu_addr, qkv_rec.slots.addrs[7]);
        try std.testing.expectEqual(ctrls[0].gain.gpu_addr, qkv_rec.slots.addrs[8]);
        try std.testing.expectEqual(ctrls[1].gain.gpu_addr, qkv_rec.slots.addrs[9]);
        try std.testing.expectEqual(ctrls[2].gain.gpu_addr, qkv_rec.slots.addrs[10]);
        try std.testing.expectEqual(model.hm_norm_buf.gpu_addr, qkv_rec.slots.addrs[11]);
        try std.testing.expectEqual(@as(u64, rows) | (@as(u64, HIDDEN_SIZE) << 32), qkv_rec.slots.addrs[12]);
        try std.testing.expectEqual(@as(u64, if (is_glob) 1 else 0), qkv_rec.slots.addrs[13]);
    }

    model.cur_cfg = DispatchConfig.resolve(.{ .qkv_blend = "0" }, pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        _ = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, false);
        var qkv_count: usize = 0;
        var k64_v4_count: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) qkv_count += 1;
            if (r.pipe == P_UP_K64_V4) k64_v4_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), qkv_count);
        try std.testing.expectEqual(@as(usize, 3), k64_v4_count);
    }

    model.cur_cfg = DispatchConfig.resolve(.{ .lds_v4 = "0" }, pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        _ = model.dispatchLoopControlQkv(&enc, ar_q, ar_q, ar_q, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, false);
        var qkv_count: usize = 0;
        var base_count: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) qkv_count += 1;
            if (r.pipe == P_UP_WMMA) base_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), qkv_count);
        try std.testing.expectEqual(@as(usize, 3), base_count);
    }

    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        model.encodeConvRollback(&enc, .{ .pos0 = 32, .count = 3, .m = 6 });
        try std.testing.expectEqual(@as(usize, 1), rec.count);
        try std.testing.expectEqual(@as(usize, 0), rec.epoch);
        try std.testing.expectEqual(P_CONV_RB, rec.recs[0].pipe);
        try std.testing.expectEqual(model.conv_hist_backup.?.gpu_addr, rec.recs[0].slots.addrs[0]);
        try std.testing.expectEqual(model.conv_trace_buf.?.gpu_addr, rec.recs[0].slots.addrs[1]);
        try std.testing.expectEqual(model.conv_hist_buf.gpu_addr, rec.recs[0].slots.addrs[2]);
        try std.testing.expectEqual(@as(u64, 3) | (@as(u64, kdsp.BLOCK_ROWS) << 32), rec.recs[0].slots.addrs[3]);

        model.encodeConvRollback(&enc, .{ .pos0 = 32, .count = 6, .m = 6 });
        try std.testing.expectEqual(@as(usize, 1), rec.count);
        try std.testing.expectEqual(@as(usize, 0), rec.epoch);
    }
}

test "inkling2 wave 22 loop y f16 toggles, dispatch config, and tile invariants" {
    try std.testing.expect(useLoopYF16(null, true, true));
    try std.testing.expect(useLoopYF16("1", true, true));
    try std.testing.expect(useLoopYF16("", true, true));
    try std.testing.expect(useLoopYF16("invalid", true, true));
    try std.testing.expect(!useLoopYF16("0", true, true));
    try std.testing.expect(!useLoopYF16(" 0\r\n", true, true));
    try std.testing.expect(!useLoopYF16(null, false, true));
    try std.testing.expect(!useLoopYF16("1", false, true));
    try std.testing.expect(!useLoopYF16(null, true, false));
    try std.testing.expect(!useLoopYF16("1", true, false));

    try std.testing.expect(@hasField(Pipelines, "rms_norm_f16_inout"));
    try std.testing.expect(@hasField(PipeFlags, "has_rms_norm_f16_inout"));
    try std.testing.expect(@hasField(DispatchEnv, "loop_y_f16_env"));
    try std.testing.expect(@hasField(DispatchConfig, "use_loop_y_f16"));

    try std.testing.expectEqual(@as(u32, 0x8000_0000), kprefill.LOOP_CTRL_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 0), HIDDEN_SIZE & kprefill.LOOP_CTRL_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, HIDDEN_SIZE), (HIDDEN_SIZE | kprefill.LOOP_CTRL_OUT_F16_BIT) & 0x7FFF_FFFF);
    try std.testing.expectEqual(@as(u32, 128), kink2.SHORT_CONV_PREFILL_TILE_C);
    try std.testing.expectEqual(@as(u32, 32), kink2.SHORT_CONV_PREFILL_TILE_R);
    try std.testing.expectEqual(@as(u32, 18), ceilDiv(HIDDEN_SIZE, kink2.SHORT_CONV_PREFILL_TILE_C));
    try std.testing.expectEqual(@as(u32, 8), ceilDiv(KV_DIM, kink2.SHORT_CONV_PREFILL_TILE_C));

    const max_y_f16_qkv_bytes: usize = 3 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, HIDDEN_SIZE) * 2;
    const hm_norm_buf_bytes: usize = 3 * @as(usize, MAX_PREFILL_CHUNK) * (2 * @as(usize, HIDDEN_SIZE)) * 4;
    try std.testing.expect(max_y_f16_qkv_bytes <= hm_norm_buf_bytes);
    try std.testing.expectEqual(@as(usize, 0), (@as(usize, HIDDEN_SIZE) * 2) % 256);

    var dummy_ctx: gpu.Context = undefined;
    var pipes = Pipelines{
        .ctx = &dummy_ctx,
        .rms_norm_f16_inout = .{ .handle = 601 },
        .loop_ctrl_up_blend_qkv_k64_v4 = .{ .handle = 602 },
    };
    const pf = pipes.flags();
    try std.testing.expect(pf.has_rms_norm_f16_inout);
    try std.testing.expect(pf.has_loop_ctrl_qkv_k64_v4);

    const cfg_def = DispatchConfig.resolve(.{}, pf, 512, 0);
    try std.testing.expect(cfg_def.use_lds_v4);
    try std.testing.expect(cfg_def.use_loop_y_f16);

    const cfg_off = DispatchConfig.resolve(.{ .loop_y_f16_env = "0" }, pf, 512, 0);
    try std.testing.expect(cfg_off.use_lds_v4);
    try std.testing.expect(!cfg_off.use_loop_y_f16);

    const cfg_no_v4 = DispatchConfig.resolve(.{ .lds_v4 = "0" }, pf, 512, 0);
    try std.testing.expect(!cfg_no_v4.use_lds_v4);
    try std.testing.expect(!cfg_no_v4.use_loop_y_f16);

    pipes.rms_norm_f16_inout = null;
    const pf_missing = pipes.flags();
    try std.testing.expect(!pf_missing.has_rms_norm_f16_inout);
    try std.testing.expect(!DispatchConfig.resolve(.{}, pf_missing, 512, 0).use_loop_y_f16);
}
