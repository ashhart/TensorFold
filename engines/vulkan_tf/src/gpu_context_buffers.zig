//! gpu implementation.
const std = @import("std");
const vk = @import("vk.zig");
const module_owner = @import("gpu.zig");
const Buffer = module_owner.Buffer;
const Context = module_owner.Context;
const Error = module_owner.Error;
const SparseBuffer = module_owner.SparseBuffer;
const default_buffer_usage = module_owner.Context.default_buffer_usage;
pub fn allocBufferWithMem(self: *Context, byte_len: usize, required: u32, preferred: u32, forbidden: u32) Error!Buffer {
    return self.allocBufferWithMemMask(byte_len, required, preferred, forbidden, std.math.maxInt(u32));
}

pub fn allocBufferWithMemMask(self: *Context, byte_len: usize, required: u32, preferred: u32, forbidden: u32, memory_types: u32) Error!Buffer {
    const aligned_len = @max((byte_len + 15) & ~@as(usize, 15), 16);
    if (self.caps.max_alloc_bytes > 0 and aligned_len > self.caps.max_alloc_bytes) {
        return error.AllocFailed;
    }
    const buf_ci = vk.VkBufferCreateInfo{
        .size = aligned_len,
        .usage = default_buffer_usage,
        .sharingMode = vk.VK_SHARING_MODE_EXCLUSIVE,
    };
    var handle: vk.VkBuffer = vk.VK_NULL_HANDLE;
    if (self.dev.createBuffer(self.device, &buf_ci, null, &handle) != vk.VK_SUCCESS) {
        return error.AllocFailed;
    }
    errdefer self.dev.destroyBuffer(self.device, handle, null);
    var req = vk.VkMemoryRequirements{};
    self.dev.getBufferMemoryRequirements(self.device, handle, &req);
    const mem_idx = self.findMemoryType(req.memoryTypeBits & memory_types, required, preferred, forbidden) orelse return error.AllocFailed;
    const flags_info = vk.VkMemoryAllocateFlagsInfo{
        .flags = vk.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    const alloc_info = vk.VkMemoryAllocateInfo{
        .pNext = &flags_info,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    var memory: vk.VkDeviceMemory = vk.VK_NULL_HANDLE;
    if (self.dev.allocateMemory(self.device, &alloc_info, null, &memory) != vk.VK_SUCCESS) {
        return error.AllocFailed;
    }
    errdefer self.dev.freeMemory(self.device, memory, null);
    if (self.dev.bindBufferMemory(self.device, handle, memory, 0) != vk.VK_SUCCESS) {
        return error.AllocFailed;
    }
    const mt_flags = self.mem_props.memoryTypes[mem_idx].propertyFlags;
    const host_visible = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const device_local = (mt_flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    const coherent = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    const host_cached = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    var mapped_ptr: ?[*]u8 = null;
    if (host_visible) {
        var raw: ?*anyopaque = null;
        if (self.dev.mapMemory(self.device, memory, 0, vk.VK_WHOLE_SIZE, 0, &raw) != vk.VK_SUCCESS or raw == null) {
            return error.MapFailed;
        }
        mapped_ptr = @ptrCast(raw.?);
    }
    const addr_info = vk.VkBufferDeviceAddressInfo{ .buffer = handle };
    const gpu_addr = self.dev.getBufferDeviceAddress(self.device, &addr_info);
    if (gpu_addr == 0) {
        if (mapped_ptr != null) self.dev.unmapMemory(self.device, memory);
        return error.AllocFailed;
    }
    return .{
        .handle = handle,
        .memory = memory,
        .gpu_addr = gpu_addr,
        .ptr = mapped_ptr,
        .len = aligned_len,
        .host_visible = host_visible,
        .device_local = device_local,
        .coherent = coherent,
        .host_cached = host_cached,
        .external_host = false,
    };
}

pub fn allocHostBuffer(self: *Context, byte_len: usize) Error!Buffer {
    const req = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    return self.allocBufferWithMem(byte_len, req, vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0) catch
        self.allocBufferWithMem(byte_len, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
}

pub fn allocSparseBuffer(self: *Context, byte_len: usize) Error!SparseBuffer {
    if (!self.caps.has_sparse_buffers or self.dev.queueBindSparse == null) return error.Unsupported;
    const info: vk.VkBufferCreateInfo = .{
        .flags = vk.VK_BUFFER_CREATE_SPARSE_BINDING_BIT | vk.VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | vk.VK_BUFFER_CREATE_SPARSE_ALIASED_BIT,
        .size = byte_len,
        .usage = default_buffer_usage,
    };
    var handle: vk.VkBuffer = vk.VK_NULL_HANDLE;
    if (self.dev.createBuffer(self.device, &info, null, &handle) != vk.VK_SUCCESS) return error.AllocFailed;
    errdefer self.dev.destroyBuffer(self.device, handle, null);
    var req: vk.VkMemoryRequirements = .{};
    self.dev.getBufferMemoryRequirements(self.device, handle, &req);
    const addr = self.dev.getBufferDeviceAddress(self.device, &.{ .buffer = handle });
    if (addr == 0) return error.AllocFailed;
    return .{
        .buffer = .{ .handle = handle, .gpu_addr = addr, .len = byte_len, .device_local = true },
        .alignment = req.alignment,
        .memory_types = req.memoryTypeBits,
    };
}

pub fn allocSparseBacking(self: *Context, byte_len: usize, memory_types: u32) Error!Buffer {
    const local = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const preferred = if (self.caps.is_uma) vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT else 0;
    return self.allocBufferWithMemMask(byte_len, local, preferred, 0, memory_types);
}

pub fn bindSparseBuffers(self: *Context, bindings: []const vk.VkSparseBufferMemoryBindInfo) Error!void {
    if (bindings.len == 0) return;
    const bind = self.dev.queueBindSparse orelse return error.Unsupported;
    const next_tick = self.tick + 1;
    const sems = [_]vk.VkSemaphore{self.timeline_sem};
    const wait_vals = [_]u64{self.tick};
    const signal_vals = [_]u64{next_tick};
    const timeline: vk.VkTimelineSemaphoreSubmitInfo = .{
        .waitSemaphoreValueCount = 1,
        .pWaitSemaphoreValues = &wait_vals,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &signal_vals,
    };
    const infos = [_]vk.VkBindSparseInfo{.{
        .pNext = &timeline,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &sems,
        .bufferBindCount = @intCast(bindings.len),
        .pBufferBinds = bindings.ptr,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &sems,
    }};
    if (bind(self.compute_queue, 1, &infos, vk.VK_NULL_HANDLE) != vk.VK_SUCCESS) return error.SubmitFailed;
    self.tick = next_tick;
    self.sparse_tick = next_tick;
}

pub fn allocDeviceBuffer(self: *Context, byte_len: usize) Error!Buffer {
    if (self.caps.is_uma) {
        const req = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        return self.allocBufferWithMem(byte_len, req, vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0) catch
            self.allocBufferWithMem(byte_len, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0);
    }
    return self.allocBufferWithMem(
        byte_len,
        vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        0,
        vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    ) catch self.allocBufferWithMem(byte_len, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0);
}

pub fn allocBuffer(self: *Context, byte_len: usize) Error!Buffer {
    if (self.caps.is_uma or self.caps.has_rebar) {
        const req = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const pref = if (self.caps.is_uma) vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT else 0;
        if (self.allocBufferWithMem(byte_len, req, pref, 0)) |buf| {
            return buf;
        } else |_| {}
    }
    return self.allocDeviceBuffer(byte_len) catch self.allocHostBuffer(byte_len);
}
