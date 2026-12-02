//! Vulkan command buffers and encoders.
const gpu = @import("gpu.zig");
const std = @import("std");
const vk = @import("vk.zig");
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Context = gpu.Context;
const Error = gpu.Error;
const Pipeline = gpu.Pipeline;
const PushSlots = gpu.PushSlots;

pub const CommandBuffer = struct {
    ctx: *Context,
    handle: vk.VkCommandBuffer,
    failed: bool = false,

    pub fn beginCompute(self: CommandBuffer) Encoder {
        return .{ .ctx = self.ctx, .cmd = self.handle, .failed = self.failed };
    }

    pub fn copyBuffer(self: CommandBuffer, dst: Buffer, dst_offset: u64, src: Buffer, src_offset: u64, size: u64) void {
        if (self.failed or size == 0) return;
        const region = vk.VkBufferCopy{
            .srcOffset = src_offset,
            .dstOffset = dst_offset,
            .size = size,
        };
        self.ctx.dev.cmdCopyBuffer(self.handle, src.handle, dst.handle, 1, @ptrCast(&region));
    }

    pub fn memoryBarrier(self: CommandBuffer) void {
        if (self.failed) return;
        const barrier: vk.VkMemoryBarrier = .{
            .srcAccessMask = vk.VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = vk.VK_ACCESS_MEMORY_READ_BIT | vk.VK_ACCESS_MEMORY_WRITE_BIT,
        };
        self.ctx.dev.cmdPipelineBarrier(self.handle, vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, @ptrCast(&barrier), 0, null, 0, null);
    }

    pub fn writeTimestamp(self: CommandBuffer, query_index: u32) void {
        if (self.failed) return;
        self.ctx.recordTimestamp(self.handle, query_index);
    }

    pub fn commit(self: CommandBuffer) Error!void {
        if (self.failed) return error.SubmitFailed;
        // Timeline semaphore signals make writes available to the device domain only, not the
        // host domain (Vulkan spec §7.5/§7.6). Flush device writes to HOST_READ before ending the
        // command buffer so CPU reads after waitIdle() observe coherent GPU writes on UMA/ReBAR/staging.
        if (self.ctx.has_sync2) {
            const mb = vk.VkMemoryBarrier2{
                .srcStageMask = vk.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .srcAccessMask = vk.VK_ACCESS_2_MEMORY_WRITE_BIT,
                .dstStageMask = vk.VK_PIPELINE_STAGE_2_HOST_BIT,
                .dstAccessMask = vk.VK_ACCESS_2_HOST_READ_BIT,
            };
            const dep = vk.VkDependencyInfo{
                .memoryBarrierCount = 1,
                .pMemoryBarriers = @ptrCast(&mb),
            };
            self.ctx.dev.cmdPipelineBarrier2.?(self.handle, &dep);
        } else {
            const mb = vk.VkMemoryBarrier{
                .srcAccessMask = vk.VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = vk.VK_ACCESS_HOST_READ_BIT,
            };
            self.ctx.dev.cmdPipelineBarrier(
                self.handle,
                vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                vk.VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                @ptrCast(&mb),
                0,
                null,
                0,
                null,
            );
        }
        if (self.ctx.dev.endCommandBuffer(self.handle) != vk.VK_SUCCESS) {
            return error.SubmitFailed;
        }
        const next_tick = self.ctx.tick + 1;
        const wait_for_binding = self.ctx.sparse_tick != 0 and self.ctx.sparse_tick == self.ctx.tick;
        if (self.ctx.has_sync2) {
            const cb_info = vk.VkCommandBufferSubmitInfo{
                .commandBuffer = self.handle,
            };
            const sig_info = vk.VkSemaphoreSubmitInfo{
                .semaphore = self.ctx.timeline_sem,
                .value = next_tick,
                .stageMask = vk.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            };
            const wait_info = vk.VkSemaphoreSubmitInfo{
                .semaphore = self.ctx.timeline_sem,
                .value = self.ctx.tick,
                .stageMask = vk.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            };
            const submit = vk.VkSubmitInfo2{
                .waitSemaphoreInfoCount = @intFromBool(wait_for_binding),
                .pWaitSemaphoreInfos = if (wait_for_binding) @ptrCast(&wait_info) else null,
                .commandBufferInfoCount = 1,
                .pCommandBufferInfos = @ptrCast(&cb_info),
                .signalSemaphoreInfoCount = 1,
                .pSignalSemaphoreInfos = @ptrCast(&sig_info),
            };
            if (self.ctx.dev.queueSubmit2.?(self.ctx.compute_queue, 1, @ptrCast(&submit), vk.VK_NULL_HANDLE) != vk.VK_SUCCESS) {
                return error.SubmitFailed;
            }
        } else {
            const wait_val = [1]u64{self.ctx.tick};
            const sig_val = [1]u64{next_tick};
            const tl_info = vk.VkTimelineSemaphoreSubmitInfo{
                .waitSemaphoreValueCount = @intFromBool(wait_for_binding),
                .pWaitSemaphoreValues = if (wait_for_binding) &wait_val else null,
                .signalSemaphoreValueCount = 1,
                .pSignalSemaphoreValues = &sig_val,
            };
            const sig_sem = [1]vk.VkSemaphore{self.ctx.timeline_sem};
            const wait_stage = [_]vk.VkPipelineStageFlags{vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
            const cbs = [1]vk.VkCommandBuffer{self.handle};
            const submit = vk.VkSubmitInfo{
                .pNext = &tl_info,
                .waitSemaphoreCount = @intFromBool(wait_for_binding),
                .pWaitSemaphores = if (wait_for_binding) &sig_sem else null,
                .pWaitDstStageMask = if (wait_for_binding) &wait_stage else null,
                .commandBufferCount = 1,
                .pCommandBuffers = &cbs,
                .signalSemaphoreCount = 1,
                .pSignalSemaphores = &sig_sem,
            };
            if (self.ctx.dev.queueSubmit(self.ctx.compute_queue, 1, @ptrCast(&submit), vk.VK_NULL_HANDLE) != vk.VK_SUCCESS) {
                return error.SubmitFailed;
            }
        }
        self.ctx.tick = next_tick;
    }
};

pub const Encoder = struct {
    ctx: *Context,
    cmd: vk.VkCommandBuffer,
    slots: PushSlots = .{},
    slots_dirty: bool = false,
    dirty: bool = false,
    failed: bool = false,
    bound_pipeline: vk.VkPipeline = vk.VK_NULL_HANDLE,

    pub fn setPipeline(self: *Encoder, p: Pipeline) void {
        if (self.failed) return;
        if (p.handle == vk.VK_NULL_HANDLE) {
            self.failed = true;
            return;
        }
        if (p.handle != self.bound_pipeline) {
            self.ctx.dev.cmdBindPipeline(self.cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, p.handle);
            self.bound_pipeline = p.handle;
        }
    }

    pub fn setBuffer(self: *Encoder, buf: Buffer, offset: usize, index: usize) void {
        self.slots.addrs[index] = buf.gpu_addr + offset;
        self.slots_dirty = true;
    }

    pub fn setRef(self: *Encoder, ref: BufferRef, index: usize) void {
        self.slots.addrs[index] = ref.gpu_addr;
        self.slots_dirty = true;
    }

    pub fn setAddr(self: *Encoder, addr: u64, index: usize) void {
        self.slots.addrs[index] = addr;
        self.slots_dirty = true;
    }

    pub fn setU64(self: *Encoder, value: u64, index: usize) void {
        self.slots.addrs[index] = value;
        self.slots_dirty = true;
    }

    pub fn setU32Pair(self: *Encoder, lo: u32, hi: u32, index: usize) void {
        self.slots.addrs[index] = @as(u64, lo) | (@as(u64, hi) << 32);
        self.slots_dirty = true;
    }

    pub fn setF32Pair(self: *Encoder, lo: f32, hi: f32, index: usize) void {
        const lo_u: u32 = @bitCast(lo);
        const hi_u: u32 = @bitCast(hi);
        self.slots.addrs[index] = @as(u64, lo_u) | (@as(u64, hi_u) << 32);
        self.slots_dirty = true;
    }

    pub fn setF32U32(self: *Encoder, lo: f32, hi: u32, index: usize) void {
        const lo_u: u32 = @bitCast(lo);
        self.slots.addrs[index] = @as(u64, lo_u) | (@as(u64, hi) << 32);
        self.slots_dirty = true;
    }

    pub fn setValue(self: *Encoder, value: anytype, index: usize) void {
        const bytes = std.mem.asBytes(&value);
        const cbuf = self.ctx.constants_buf;
        const aligned = (bytes.len + 63) & ~@as(usize, 63);
        if (self.ctx.constants_bump + aligned > cbuf.len) {
            self.ctx.constants_bump = 0;
        }
        const off = self.ctx.constants_bump;
        @memcpy(cbuf.ptr.?[off..][0..bytes.len], bytes);
        self.ctx.flushMapped(cbuf, off, bytes.len);
        self.slots.addrs[index] = cbuf.gpu_addr + off;
        self.slots_dirty = true;
        self.ctx.constants_bump += aligned;
    }

    pub fn dispatchGroups(self: *Encoder, gx: u32, gy: u32, gz: u32) void {
        if (self.failed) return;
        if (self.slots_dirty) {
            self.ctx.dev.cmdPushConstants(
                self.cmd,
                self.ctx.pipeline_layout,
                vk.VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                @sizeOf(PushSlots),
                &self.slots,
            );
            self.slots_dirty = false;
        }
        self.ctx.dev.cmdDispatch(self.cmd, gx, gy, gz);
        self.ctx.stats.dispatches += 1;
        self.dirty = true;
    }

    pub fn dispatchIndirect(self: *Encoder, buf: Buffer, offset: u64) void {
        if (self.failed) return;
        if (self.slots_dirty) {
            self.ctx.dev.cmdPushConstants(
                self.cmd,
                self.ctx.pipeline_layout,
                vk.VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                @sizeOf(PushSlots),
                &self.slots,
            );
            self.slots_dirty = false;
        }
        self.ctx.dev.cmdDispatchIndirect(self.cmd, buf.handle, offset);
        self.ctx.stats.dispatches += 1;
        self.dirty = true;
    }

    pub fn barrier(self: *Encoder) void {
        if (self.failed or !self.dirty) return;
        self.dirty = false;
        self.ctx.stats.barriers += 1;
        if (self.ctx.has_sync2) {
            const mb = vk.VkMemoryBarrier2{
                .srcStageMask = vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = vk.VK_ACCESS_2_SHADER_WRITE_BIT,
                .dstStageMask = vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = vk.VK_ACCESS_2_SHADER_READ_BIT | vk.VK_ACCESS_2_SHADER_WRITE_BIT,
            };
            const dep = vk.VkDependencyInfo{
                .memoryBarrierCount = 1,
                .pMemoryBarriers = @ptrCast(&mb),
            };
            self.ctx.dev.cmdPipelineBarrier2.?(self.cmd, &dep);
        } else {
            const mb = vk.VkMemoryBarrier{
                .srcAccessMask = vk.VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
            };
            self.ctx.dev.cmdPipelineBarrier(
                self.cmd,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                @ptrCast(&mb),
                0,
                null,
                0,
                null,
            );
        }
    }

    pub fn indirectBarrier(self: *Encoder) void {
        if (self.failed) return;
        self.dirty = false;
        self.ctx.stats.barriers += 1;
        if (self.ctx.has_sync2) {
            const mb = vk.VkMemoryBarrier2{
                .srcStageMask = vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = vk.VK_ACCESS_2_SHADER_WRITE_BIT,
                .dstStageMask = vk.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = vk.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | vk.VK_ACCESS_2_SHADER_READ_BIT | vk.VK_ACCESS_2_SHADER_WRITE_BIT,
            };
            const dep = vk.VkDependencyInfo{
                .memoryBarrierCount = 1,
                .pMemoryBarriers = @ptrCast(&mb),
            };
            self.ctx.dev.cmdPipelineBarrier2.?(self.cmd, &dep);
        } else {
            const mb = vk.VkMemoryBarrier{
                .srcAccessMask = vk.VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = vk.VK_ACCESS_INDIRECT_COMMAND_READ_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
            };
            self.ctx.dev.cmdPipelineBarrier(
                self.cmd,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                @ptrCast(&mb),
                0,
                null,
                0,
                null,
            );
        }
    }

    pub fn writeTimestamp(self: *Encoder, query_index: u32) void {
        if (self.failed) return;
        self.ctx.recordTimestamp(self.cmd, query_index);
    }

    pub fn end(self: *Encoder) void {
        self.bound_pipeline = vk.VK_NULL_HANDLE;
    }
};
