//! gpu implementation.
const std = @import("std");
const vk = @import("vk.zig");
const module_owner = @import("gpu.zig");
const Buffer = module_owner.Buffer;
const BufferRef = module_owner.BufferRef;
const Encoder = module_owner.Encoder;
const Pipeline = module_owner.Pipeline;
const PushSlots = module_owner.PushSlots;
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
