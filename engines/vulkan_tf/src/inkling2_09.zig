//! Part 9 of 9 of inkling2.zig: tests.
const gpu = @import("gpu.zig");
const kops = @import("kernels_ops.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const BufferRef = gpu.BufferRef;
const ControllerWeights = @import("inkling2_03.zig").ControllerWeights;
const DispatchConfig = @import("inkling2_02.zig").DispatchConfig;
const HIDDEN_SIZE = @import("inkling2_01.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2_05.zig").Inkling2Model;
const LayerWeights = @import("inkling2_03.zig").LayerWeights;
const Pipelines = @import("inkling2_04.zig").Pipelines;
const RMS_EPS = @import("inkling2_01.zig").RMS_EPS;
const std = @import("inkling2_01.zig").std;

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

test "inkling2 wave 22 recorder retains only its capacity after excess dispatches" {
    var rec = Recorder{};
    const cmd: vk.VkCommandBuffer = @ptrCast(&rec);
    try std.testing.expectEqual(@as(usize, 0), rec.recs[0..rec.count].len);
    for (0..rec.recs.len + 65) |i| {
        rec.cur_pipe = @intCast(700 + i);
        rec.epoch = i;
        rec.cur_slots.addrs[0] = @intCast(1000 + i);
        Recorder.dispatch(cmd, @intCast(i + 1), @intCast(i + 2), @intCast(i + 3));
    }
    const recorded = rec.recs[0..rec.count];
    try std.testing.expectEqual(rec.recs.len, recorded.len);
    for (recorded, 0..) |r, i| {
        try std.testing.expectEqual(@as(vk.VkPipeline, @intCast(700 + i)), r.pipe);
        try std.testing.expectEqual(i, r.epoch);
        try std.testing.expectEqual(@as(u32, @intCast(i + 1)), r.gx);
        try std.testing.expectEqual(@as(u32, @intCast(i + 2)), r.gy);
        try std.testing.expectEqual(@as(u32, @intCast(i + 3)), r.gz);
        try std.testing.expectEqual(@as(u64, @intCast(1000 + i)), r.slots.addrs[0]);
    }
}

test "inkling2 wave 22 loop ctrl fp16 y intermediate and rms_norm_f16_inout dispatch abi" {
    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.pipelineBarrier;

    const P_NORM_F16: vk.VkPipeline = 700;
    const P_NORM_QKV_F16: vk.VkPipeline = 701;
    const P_GEMM_F16: vk.VkPipeline = 702;
    const P_F32_F16: vk.VkPipeline = 703;
    const P_UP_WMMA: vk.VkPipeline = 704;
    const P_UP_K64_V4: vk.VkPipeline = 705;
    const P_UP_QKV_V4: vk.VkPipeline = 706;
    const P_RMS_F32: vk.VkPipeline = 707;
    const P_RMS_F16_INOUT: vk.VkPipeline = 708;
    const P_BLEND_RMS: vk.VkPipeline = 709;

    const full_pipes = Pipelines{
        .ctx = &ctx,
        .loop_norm_pair_f16 = .{ .handle = P_NORM_F16 },
        .loop_norm_pair_qkv_f16 = .{ .handle = P_NORM_QKV_F16 },
        .loop_blend_rms_norm = .{ .handle = P_BLEND_RMS },
        .loop_ctrl_up_blend_wmma = .{ .handle = P_UP_WMMA },
        .loop_ctrl_up_blend_wmma_k64_v4 = .{ .handle = P_UP_K64_V4 },
        .loop_ctrl_up_blend_qkv_k64_v4 = .{ .handle = P_UP_QKV_V4 },
        .gemm_wmma_f16_nt = .{ .handle = P_GEMM_F16 },
        .f32_to_f16 = .{ .handle = P_F32_F16 },
        .rms_norm_f32 = .{ .handle = P_RMS_F32 },
        .rms_norm_f16_inout = .{ .handle = P_RMS_F16_INOUT },
    };

    var model = Inkling2Model{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{ .a = std.testing.allocator, .ctx = &ctx },
        .p = full_pipes,
        .max_context = 4096,
        .local_ring = 512,
        .global_ring = 4096,
        .use_wmma = true,
        .use_tfq3 = false,
        .cur_cfg = DispatchConfig.resolve(.{}, full_pipes.flags(), 128, 0),
        .bank0_buf = .{ .gpu_addr = 0x1000_0000, .len = 64 * 1024 * 1024 },
        .bank1_buf = .{ .gpu_addr = 0x2000_0000, .len = 64 * 1024 * 1024 },
        .hm_norm_buf = .{ .gpu_addr = 0x3000_0000, .len = 64 * 1024 * 1024 },
        .zeta_buf = .{ .gpu_addr = 0x4000_0000, .len = 16 * 1024 * 1024 },
        .x_f16_buf = .{ .gpu_addr = 0x5000_0000, .len = 64 * 1024 * 1024 },
        .x_f16_stride = 16 * 1024 * 1024,
    };

    const rows: u32 = 128;
    const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
    const row_h_f16_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 2;
    const h_f16_packed: u64 = @as(u64, rows) | (@as(u64, HIDDEN_SIZE | kprefill.LOOP_CTRL_OUT_F16_BIT) << 32);
    const h_f32_packed: u64 = @as(u64, rows) | (@as(u64, HIDDEN_SIZE) << 32);
    const rms_slot3: u64 = @as(u64, HIDDEN_SIZE) | (@as(u64, rows) << 32);
    const rms_slot4_zero: u64 = @as(u64, @as(u32, @bitCast(RMS_EPS)));
    const rms_slot4_f16: u64 = rms_slot4_zero | (@as(u64, kops.RMS_FLAG_OUT_F16) << 32);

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
        .ffn_norm = .{ .gpu_addr = 0x9003_0000 },
    };
    const q_norm = BufferRef{ .gpu_addr = 0x9100_0000 };
    const k_norm = BufferRef{ .gpu_addr = 0x9100_0000 + row_h_bytes };
    const v_norm = BufferRef{ .gpu_addr = 0x9100_0000 + 2 * row_h_bytes };

    for ([_]bool{ false, true }) |is_glob| {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ak = if (is_glob) ar_k_glob else ar_q;
        const av = if (is_glob) ar_v_glob else ar_q;
        const ret = model.dispatchLoopControlQkv(&enc, ar_q, ak, av, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret);

        var qkv_n: usize = 0;
        var qkv_rec: Rec = undefined;
        var rms_f16_n: usize = 0;
        var rms_f16_recs: [3]Rec = undefined;
        var rms_f32_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) {
                qkv_rec = r;
                qkv_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                if (rms_f16_n < 3) rms_f16_recs[rms_f16_n] = r;
                rms_f16_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                rms_f32_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), qkv_n);
        try std.testing.expectEqual(@as(usize, 3), rms_f16_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f32_n);
        try std.testing.expectEqual(model.hm_norm_buf.gpu_addr, qkv_rec.slots.addrs[11]);
        try std.testing.expectEqual(h_f16_packed, qkv_rec.slots.addrs[12]);
        try std.testing.expectEqual(@as(u64, if (is_glob) 1 else 0), qkv_rec.slots.addrs[13]);

        const exp_w = [_]u64{ lw.q_inp_norm.gpu_addr, lw.k_inp_norm.gpu_addr, lw.v_inp_norm.gpu_addr };
        for (0..3) |i| {
            try std.testing.expect(rms_f16_recs[i].epoch > qkv_rec.epoch);
            try std.testing.expectEqual(rows, rms_f16_recs[i].gx);
            try std.testing.expectEqual(@as(u32, 1), rms_f16_recs[i].gy);
            try std.testing.expectEqual(@as(u32, 1), rms_f16_recs[i].gz);
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_f16_bytes, rms_f16_recs[i].slots.addrs[0]);
            try std.testing.expectEqual(exp_w[i], rms_f16_recs[i].slots.addrs[1]);
            try std.testing.expectEqual(model.x_f16_buf.gpu_addr + i * model.x_f16_stride, rms_f16_recs[i].slots.addrs[2]);
            try std.testing.expectEqual(rms_slot3, rms_f16_recs[i].slots.addrs[3]);
            try std.testing.expectEqual(rms_slot4_zero, rms_f16_recs[i].slots.addrs[4]);
        }
    }

    model.cur_cfg = DispatchConfig.resolve(.{ .qkv_blend = "0" }, full_pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret);

        var up_n: usize = 0;
        var up_recs: [3]Rec = undefined;
        var rms_f16_n: usize = 0;
        var rms_f16_recs: [3]Rec = undefined;
        var rms_f32_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_K64_V4) {
                if (up_n < 3) up_recs[up_n] = r;
                up_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                if (rms_f16_n < 3) rms_f16_recs[rms_f16_n] = r;
                rms_f16_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                rms_f32_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 3), up_n);
        try std.testing.expectEqual(@as(usize, 3), rms_f16_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f32_n);
        for (0..3) |i| {
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_f16_bytes, up_recs[i].slots.addrs[7]);
            try std.testing.expectEqual(h_f16_packed, up_recs[i].slots.addrs[8]);
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_f16_bytes, rms_f16_recs[i].slots.addrs[0]);
            try std.testing.expect(rms_f16_recs[i].epoch > up_recs[i].epoch);
        }
    }

    model.cur_cfg = DispatchConfig.resolve(.{}, full_pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret = model.dispatchLoopControlSingle(&enc, ar_q, msg_w_q, ctrls[3], lw.ffn_norm, q_norm, rows, true);
        try std.testing.expect(ret);

        var up_n: usize = 0;
        var up_rec: Rec = undefined;
        var rms_f16_n: usize = 0;
        var rms_f16_rec: Rec = undefined;
        var rms_f32_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_K64_V4) {
                up_rec = r;
                up_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                rms_f16_rec = r;
                rms_f16_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                rms_f32_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), up_n);
        try std.testing.expectEqual(@as(usize, 1), rms_f16_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f32_n);
        try std.testing.expectEqual(model.hm_norm_buf.gpu_addr, up_rec.slots.addrs[7]);
        try std.testing.expectEqual(h_f16_packed, up_rec.slots.addrs[8]);
        try std.testing.expect(rms_f16_rec.epoch > up_rec.epoch);
        try std.testing.expectEqual(rows, rms_f16_rec.gx);
        try std.testing.expectEqual(model.hm_norm_buf.gpu_addr, rms_f16_rec.slots.addrs[0]);
        try std.testing.expectEqual(lw.ffn_norm.gpu_addr, rms_f16_rec.slots.addrs[1]);
        try std.testing.expectEqual(model.x_f16_buf.gpu_addr, rms_f16_rec.slots.addrs[2]);
        try std.testing.expectEqual(rms_slot3, rms_f16_rec.slots.addrs[3]);
        try std.testing.expectEqual(rms_slot4_zero, rms_f16_rec.slots.addrs[4]);
    }

    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret_qkv = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, false);
        try std.testing.expect(!ret_qkv);
        var qkv_rec: Rec = undefined;
        var rms_f32_n: usize = 0;
        var rms_f32_recs: [3]Rec = undefined;
        var rms_f16_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) qkv_rec = r;
            if (r.pipe == P_RMS_F32) {
                if (rms_f32_n < 3) rms_f32_recs[rms_f32_n] = r;
                rms_f32_n += 1;
            }
            if (r.pipe == P_RMS_F16_INOUT) rms_f16_n += 1;
        }
        try std.testing.expectEqual(h_f32_packed, qkv_rec.slots.addrs[12]);
        try std.testing.expectEqual(@as(usize, 3), rms_f32_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f16_n);
        const exp_out = [_]u64{ q_norm.gpu_addr, k_norm.gpu_addr, v_norm.gpu_addr };
        for (0..3) |i| {
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_bytes, rms_f32_recs[i].slots.addrs[0]);
            try std.testing.expectEqual(exp_out[i], rms_f32_recs[i].slots.addrs[2]);
            try std.testing.expectEqual(rms_slot4_zero, rms_f32_recs[i].slots.addrs[4]);
        }
    }

    model.cur_cfg = DispatchConfig.resolve(.{ .loop_y_f16_env = "0" }, full_pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret_qkv = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret_qkv);
        var qkv_rec: Rec = undefined;
        var rms_f32_n: usize = 0;
        var rms_f32_recs: [3]Rec = undefined;
        var rms_f16_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) qkv_rec = r;
            if (r.pipe == P_RMS_F32) {
                if (rms_f32_n < 3) rms_f32_recs[rms_f32_n] = r;
                rms_f32_n += 1;
            }
            if (r.pipe == P_RMS_F16_INOUT) rms_f16_n += 1;
        }
        try std.testing.expectEqual(h_f32_packed, qkv_rec.slots.addrs[12]);
        try std.testing.expectEqual(@as(usize, 3), rms_f32_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f16_n);
        for (0..3) |i| {
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_bytes, rms_f32_recs[i].slots.addrs[0]);
            try std.testing.expectEqual(rms_slot4_f16, rms_f32_recs[i].slots.addrs[4]);
        }

        var rec_s = Recorder{};
        var enc_s = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_s) };
        const ret_s = model.dispatchLoopControlSingle(&enc_s, ar_q, msg_w_q, ctrls[3], lw.ffn_norm, q_norm, rows, true);
        try std.testing.expect(ret_s);
        var up_s: Rec = undefined;
        var rms_s_f32_n: usize = 0;
        var rms_s_f16_n: usize = 0;
        for (rec_s.recs[0..rec_s.count]) |r| {
            if (r.pipe == P_UP_K64_V4) up_s = r;
            if (r.pipe == P_RMS_F32) rms_s_f32_n += 1;
            if (r.pipe == P_RMS_F16_INOUT) rms_s_f16_n += 1;
        }
        try std.testing.expectEqual(h_f32_packed, up_s.slots.addrs[8]);
        try std.testing.expectEqual(@as(usize, 1), rms_s_f32_n);
        try std.testing.expectEqual(@as(usize, 0), rms_s_f16_n);
    }

    model.p.loop_ctrl_up_blend_qkv_k64_v4 = null;
    model.p.loop_ctrl_up_blend_wmma_k64_v4 = null;
    model.cur_cfg = DispatchConfig.resolve(.{}, model.p.flags(), rows, 0);
    try std.testing.expect(model.cur_cfg.use_loop_y_f16);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret_qkv = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret_qkv);
        var k32_n: usize = 0;
        var rms_f32_n: usize = 0;
        var rms_f16_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_WMMA) {
                try std.testing.expectEqual(h_f32_packed, r.slots.addrs[8]);
                k32_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                rms_f32_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                rms_f16_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 3), k32_n);
        try std.testing.expectEqual(@as(usize, 3), rms_f32_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f16_n);

        var rec_s = Recorder{};
        var enc_s = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_s) };
        const ret_s = model.dispatchLoopControlSingle(&enc_s, ar_q, msg_w_q, ctrls[3], lw.ffn_norm, q_norm, rows, true);
        try std.testing.expect(ret_s);
        var s_k32_n: usize = 0;
        var s_rms_f32_n: usize = 0;
        var s_rms_f16_n: usize = 0;
        for (rec_s.recs[0..rec_s.count]) |r| {
            if (r.pipe == P_UP_WMMA) {
                try std.testing.expectEqual(h_f32_packed, r.slots.addrs[8]);
                s_k32_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                s_rms_f32_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                s_rms_f16_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), s_k32_n);
        try std.testing.expectEqual(@as(usize, 1), s_rms_f32_n);
        try std.testing.expectEqual(@as(usize, 0), s_rms_f16_n);

        var rec_d = Recorder{};
        var enc_d = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_d) };
        model.dispatchLoopCtrlUpBlendWmma(&enc_d, ar_q, msg_w_q, 0, ctrls[0], model.hm_norm_buf.view(0), rows, true);
        try std.testing.expectEqual(@as(usize, 1), rec_d.count);
        try std.testing.expectEqual(P_UP_WMMA, rec_d.recs[0].pipe);
        try std.testing.expectEqual(h_f32_packed, rec_d.recs[0].slots.addrs[8]);
    }
}
