//! Vulkan context and encoder host tests.
const gpu = @import("gpu.zig");
const gpu_pipeline = @import("gpu_pipeline.zig");
const std = @import("std");
const vk = @import("vk.zig");
const Buffer = gpu.Buffer;
const Context = gpu.Context;
const DeviceCaps = gpu.DeviceCaps;
const Encoder = gpu.Encoder;
const PushSlots = gpu.PushSlots;

test "device caps atomic float32 add defaults false" {
    const caps = DeviceCaps{};
    try std.testing.expect(!caps.has_atomic_float32_add);
}

test "indirect compute dispatch api and buffer usage flags" {
    try std.testing.expectEqual(@as(vk.VkBufferUsageFlags, 0x100), vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    try std.testing.expectEqual(@as(vk.VkPipelineStageFlags, 0x2), vk.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
    try std.testing.expectEqual(@as(vk.VkAccessFlags, 0x1), vk.VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
    try std.testing.expect(@hasField(vk.DeviceDispatch, "cmdDispatchIndirect"));
    try std.testing.expect(@hasDecl(Encoder, "indirectBarrier"));
    try std.testing.expect(@hasDecl(Encoder, "dispatchIndirect"));
    const expected_usage: vk.VkBufferUsageFlags =
        vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        vk.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    try std.testing.expectEqual(expected_usage, Context.default_buffer_usage);
}

test "encoder indirect barrier and dispatchIndirect behavior" {
    const Mock = struct {
        var push_count: u32 = 0;
        var last_push_layout: vk.VkPipelineLayout = 0;
        var last_push_stage: vk.VkShaderStageFlags = 0;
        var last_push_size: u32 = 0;
        var last_push_slot0: u64 = 0;
        var dispatch_count: u32 = 0;
        var last_buf: vk.VkBuffer = 0;
        var last_off: vk.VkDeviceSize = 0;
        var push_before_dispatch: bool = false;
        var b1_count: u32 = 0;
        var b1_src_stage: vk.VkPipelineStageFlags = 0;
        var b1_dst_stage: vk.VkPipelineStageFlags = 0;
        var b1_src_access: vk.VkAccessFlags = 0;
        var b1_dst_access: vk.VkAccessFlags = 0;
        var b2_count: u32 = 0;
        var b2_src_stage: vk.VkPipelineStageFlags2 = 0;
        var b2_dst_stage: vk.VkPipelineStageFlags2 = 0;
        var b2_src_access: vk.VkAccessFlags2 = 0;
        var b2_dst_access: vk.VkAccessFlags2 = 0;

        fn reset() void {
            push_count = 0;
            last_push_layout = 0;
            last_push_stage = 0;
            last_push_size = 0;
            last_push_slot0 = 0;
            dispatch_count = 0;
            last_buf = 0;
            last_off = 0;
            push_before_dispatch = false;
            b1_count = 0;
            b1_src_stage = 0;
            b1_dst_stage = 0;
            b1_src_access = 0;
            b1_dst_access = 0;
            b2_count = 0;
            b2_src_stage = 0;
            b2_dst_stage = 0;
            b2_src_access = 0;
            b2_dst_access = 0;
        }

        fn pushConstants(_: vk.VkCommandBuffer, layout: vk.VkPipelineLayout, stage: vk.VkShaderStageFlags, _: u32, size: u32, data: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            push_count += 1;
            last_push_layout = layout;
            last_push_stage = stage;
            last_push_size = size;
            const slots: *const PushSlots = @ptrCast(@alignCast(data));
            last_push_slot0 = slots.addrs[0];
        }

        fn dispatchIndirect(_: vk.VkCommandBuffer, buf: vk.VkBuffer, off: vk.VkDeviceSize) callconv(vk.VKAPI_CALL) void {
            if (dispatch_count == 0) push_before_dispatch = (push_count == 1);
            dispatch_count += 1;
            last_buf = buf;
            last_off = off;
        }

        fn barrier1(
            _: vk.VkCommandBuffer,
            src_stage: vk.VkPipelineStageFlags,
            dst_stage: vk.VkPipelineStageFlags,
            _: vk.VkDependencyFlags,
            mb_count: u32,
            mbs: ?[*]const vk.VkMemoryBarrier,
            _: u32,
            _: ?*const anyopaque,
            _: u32,
            _: ?*const anyopaque,
        ) callconv(vk.VKAPI_CALL) void {
            b1_count += 1;
            b1_src_stage = src_stage;
            b1_dst_stage = dst_stage;
            if (mb_count > 0 and mbs != null) {
                b1_src_access = mbs.?[0].srcAccessMask;
                b1_dst_access = mbs.?[0].dstAccessMask;
            }
        }

        fn barrier2(_: vk.VkCommandBuffer, dep: *const vk.VkDependencyInfo) callconv(vk.VKAPI_CALL) void {
            b2_count += 1;
            if (dep.memoryBarrierCount > 0 and dep.pMemoryBarriers != null) {
                const mb = dep.pMemoryBarriers.?[0];
                b2_src_stage = mb.srcStageMask;
                b2_dst_stage = mb.dstStageMask;
                b2_src_access = mb.srcAccessMask;
                b2_dst_access = mb.dstAccessMask;
            }
        }
    };

    Mock.reset();
    var ctx: Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0x77;
    ctx.stats = .{};
    ctx.dev.cmdPushConstants = &Mock.pushConstants;
    ctx.dev.cmdDispatchIndirect = &Mock.dispatchIndirect;
    ctx.dev.cmdPipelineBarrier = &Mock.barrier1;
    ctx.dev.cmdPipelineBarrier2 = &Mock.barrier2;

    var dummy_cmd: u8 = 0;
    var enc = Encoder{
        .ctx = &ctx,
        .cmd = @ptrCast(&dummy_cmd),
    };

    // Sync1 indirectBarrier runs even when dirty is false and clears dirty.
    enc.indirectBarrier();
    try std.testing.expectEqual(@as(u32, 1), Mock.b1_count);
    try std.testing.expectEqual(@as(u32, 0), Mock.b2_count);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, Mock.b1_src_stage);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, Mock.b1_dst_stage);
    try std.testing.expectEqual(vk.VK_ACCESS_SHADER_WRITE_BIT, Mock.b1_src_access);
    try std.testing.expectEqual(vk.VK_ACCESS_INDIRECT_COMMAND_READ_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT, Mock.b1_dst_access);
    try std.testing.expectEqual(@as(u32, 1), ctx.stats.barriers);
    try std.testing.expect(!enc.dirty);

    // dispatchIndirect flushes dirty push constants and marks encoder dirty.
    enc.setU64(0x12345678, 0);
    const ind_buf = Buffer{ .handle = 0xABCD, .len = 64 };
    enc.dispatchIndirect(ind_buf, 16);
    try std.testing.expect(Mock.push_before_dispatch);
    try std.testing.expectEqual(@as(u32, 1), Mock.push_count);
    try std.testing.expectEqual(@as(vk.VkPipelineLayout, 0x77), Mock.last_push_layout);
    try std.testing.expectEqual(vk.VK_SHADER_STAGE_COMPUTE_BIT, Mock.last_push_stage);
    try std.testing.expectEqual(@as(u32, @sizeOf(PushSlots)), Mock.last_push_size);
    try std.testing.expectEqual(@as(u64, 0x12345678), Mock.last_push_slot0);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);
    try std.testing.expectEqual(@as(vk.VkBuffer, 0xABCD), Mock.last_buf);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 16), Mock.last_off);
    try std.testing.expectEqual(@as(u32, 1), ctx.stats.dispatches);
    try std.testing.expect(!enc.slots_dirty);
    try std.testing.expect(enc.dirty);

    // Second dispatchIndirect with clean slots skips redundant push constants.
    enc.dispatchIndirect(ind_buf, 32);
    try std.testing.expectEqual(@as(u32, 1), Mock.push_count);
    try std.testing.expectEqual(@as(u32, 2), Mock.dispatch_count);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 32), Mock.last_off);
    try std.testing.expectEqual(@as(u32, 2), ctx.stats.dispatches);

    // Sync2 indirectBarrier emits matching VkMemoryBarrier2 flags and clears dirty.
    ctx.has_sync2 = true;
    enc.indirectBarrier();
    try std.testing.expectEqual(@as(u32, 1), Mock.b2_count);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, Mock.b2_src_stage);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, Mock.b2_dst_stage);
    try std.testing.expectEqual(vk.VK_ACCESS_2_SHADER_WRITE_BIT, Mock.b2_src_access);
    try std.testing.expectEqual(vk.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | vk.VK_ACCESS_2_SHADER_READ_BIT | vk.VK_ACCESS_2_SHADER_WRITE_BIT, Mock.b2_dst_access);
    try std.testing.expectEqual(@as(u32, 2), ctx.stats.barriers);
    try std.testing.expect(!enc.dirty);
}

test "compute pipeline stage subgroup flags" {
    const ctrl_caps = DeviceCaps{
        .vendor_id = 0x8086,
        .has_subgroup_size_ctrl = true,
        .min_subgroup_size = 8,
        .max_subgroup_size = 32,
    };

    const w32_full = gpu_pipeline.computeStageSubgroupConfig(ctrl_caps, true, true);
    try std.testing.expectEqual(vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, w32_full.flags);
    try std.testing.expectEqual(@as(vk.VkPipelineShaderStageCreateFlags, 0), w32_full.flags & vk.VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT);
    try std.testing.expect(w32_full.attach_required_wave32);

    const w32_nofull = gpu_pipeline.computeStageSubgroupConfig(ctrl_caps, false, true);
    try std.testing.expectEqual(@as(vk.VkPipelineShaderStageCreateFlags, 0), w32_nofull.flags);
    try std.testing.expect(w32_nofull.attach_required_wave32);

    const varying = gpu_pipeline.computeStageSubgroupConfig(ctrl_caps, true, false);
    try std.testing.expectEqual(vk.VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT, varying.flags);
    try std.testing.expect(!varying.attach_required_wave32);

    const no_ctrl = gpu_pipeline.computeStageSubgroupConfig(DeviceCaps{}, true, false);
    try std.testing.expectEqual(@as(vk.VkPipelineShaderStageCreateFlags, 0), no_ctrl.flags);
    try std.testing.expect(!no_ctrl.attach_required_wave32);

    const no_ctrl_w32 = gpu_pipeline.computeStageSubgroupConfig(DeviceCaps{}, true, true);
    try std.testing.expectEqual(@as(vk.VkPipelineShaderStageCreateFlags, 0), no_ctrl_w32.flags);
    try std.testing.expect(!no_ctrl_w32.attach_required_wave32);

    const wave64_only = DeviceCaps{
        .has_subgroup_size_ctrl = true,
        .min_subgroup_size = 64,
        .max_subgroup_size = 64,
    };
    const w32_unavail = gpu_pipeline.computeStageSubgroupConfig(wave64_only, true, true);
    try std.testing.expectEqual(@as(vk.VkPipelineShaderStageCreateFlags, 0), w32_unavail.flags);
    try std.testing.expect(!w32_unavail.attach_required_wave32);
}

const no_stage_flags: vk.VkPipelineShaderStageCreateFlags = 0;

// Non-Intel non-wave32 stages must match main: flags 0 and no required subgroup size; wave32 is unchanged.
fn expectMainSubgroupConfig(caps: DeviceCaps) !void {
    for ([_]bool{ true, false }) |full| {
        const cfg = gpu_pipeline.computeStageSubgroupConfig(caps, full, false);
        try std.testing.expectEqual(no_stage_flags, cfg.flags);
        try std.testing.expect(!cfg.attach_required_wave32);
    }
    const w32 = gpu_pipeline.computeStageSubgroupConfig(caps, true, true);
    try std.testing.expectEqual(vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, w32.flags);
    try std.testing.expect(w32.attach_required_wave32);
}

test "compute pipeline varying subgroup size on intel" {
    const intel = DeviceCaps{ .vendor_id = 0x8086, .has_subgroup_size_ctrl = true, .min_subgroup_size = 8, .max_subgroup_size = 32 };
    const cfg = gpu_pipeline.computeStageSubgroupConfig(intel, true, false);
    try std.testing.expectEqual(vk.VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT, cfg.flags);
    try std.testing.expect(!cfg.attach_required_wave32);
}

test "compute pipeline subgroup flags on amd match main" {
    try expectMainSubgroupConfig(.{ .vendor_id = 0x1002, .has_subgroup_size_ctrl = true, .min_subgroup_size = 32, .max_subgroup_size = 64 });
}

test "compute pipeline subgroup flags on nvidia match main" {
    try expectMainSubgroupConfig(.{ .vendor_id = 0x10DE, .has_subgroup_size_ctrl = true, .min_subgroup_size = 32, .max_subgroup_size = 32 });
}

test "compute pipeline subgroup flags without size control" {
    for ([_]u32{ 0x8086, 0x1002, 0x10DE }) |vendor_id| {
        for ([_]bool{ true, false }) |wave32| {
            const cfg = gpu_pipeline.computeStageSubgroupConfig(.{ .vendor_id = vendor_id }, true, wave32);
            try std.testing.expectEqual(no_stage_flags, cfg.flags);
            try std.testing.expect(!cfg.attach_required_wave32);
        }
    }
}
