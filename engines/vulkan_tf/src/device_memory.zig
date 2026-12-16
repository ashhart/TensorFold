//! Device buffer placement, budget checks and memory diagnostics.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const os = @import("os.zig");
const memory_status = @import("memory_status.zig");

pub fn allocBufferWithMemMask(self: *gpu.Context, byte_len: usize, required: u32, preferred: u32, forbidden: u32, memory_types: u32, usage: vk.VkBufferUsageFlags, comptime findMemoryType: anytype) gpu.Error!gpu.Buffer {
    const bumped = std.math.add(usize, byte_len, 15) catch return error.AllocFailed;
    const aligned_len = @max(bumped & ~@as(usize, 15), 16);
    if (self.caps.max_alloc_bytes > 0 and aligned_len > self.caps.max_alloc_bytes) {
        return error.AllocFailed;
    }

    const buf_ci = vk.VkBufferCreateInfo{
        .size = aligned_len,
        .usage = usage,
        .sharingMode = vk.VK_SHARING_MODE_EXCLUSIVE,
    };
    var handle: vk.VkBuffer = vk.VK_NULL_HANDLE;
    const created = self.dev.createBuffer(self.device, &buf_ci, null, &handle);
    if (created != vk.VK_SUCCESS) {
        if (created == vk.VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            self.last_memory_failure = .{ .operation = .buffer, .context = self.requested_context, .needed = aligned_len, .free = self.freeDeviceBytes() };
            return error.OutOfDeviceMemory;
        }
        return error.AllocFailed;
    }
    var memory: vk.VkDeviceMemory = vk.VK_NULL_HANDLE;
    var mapped_ptr: ?[*]u8 = null;
    errdefer {
        self.dev.destroyBuffer(self.device, handle, null);
        if (memory != vk.VK_NULL_HANDLE) {
            if (mapped_ptr != null) self.dev.unmapMemory(self.device, memory);
            self.dev.freeMemory(self.device, memory, null);
        }
    }

    var req = vk.VkMemoryRequirements{};
    self.dev.getBufferMemoryRequirements(self.device, handle, &req);
    const mem_idx = findMemoryType(self, req.memoryTypeBits & memory_types, required, preferred, forbidden) orelse return error.AllocFailed;
    if (mem_idx >= self.mem_props.memoryTypeCount or mem_idx >= self.mem_props.memoryTypes.len) {
        return error.AllocFailed;
    }

    const flags_info = vk.VkMemoryAllocateFlagsInfo{
        .flags = vk.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    const alloc_info = vk.VkMemoryAllocateInfo{
        .pNext = &flags_info,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    const allocated = self.dev.allocateMemory(self.device, &alloc_info, null, &memory);
    if (allocated != vk.VK_SUCCESS) {
        if (allocated == vk.VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            self.last_memory_failure = .{ .operation = .buffer, .context = self.requested_context, .needed = req.size, .free = self.freeDeviceBytes() };
            return error.OutOfDeviceMemory;
        }
        return error.AllocFailed;
    }

    if (self.dev.bindBufferMemory(self.device, handle, memory, 0) != vk.VK_SUCCESS) {
        return error.AllocFailed;
    }

    const mt_flags = self.mem_props.memoryTypes[mem_idx].propertyFlags;
    const host_visible = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const device_local = (mt_flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    const coherent = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    const host_cached = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;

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
        return error.AllocFailed;
    }

    self.device_bytes_allocated += req.size;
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
        .alloc_bytes = req.size,
    };
}

pub fn freeDeviceBytes(self: *const gpu.Context) ?u64 {
    if (!self.caps.has_memory_budget) return null;
    const query = self.inst.getPhysicalDeviceMemoryProperties2 orelse return null;
    var budget = vk.VkPhysicalDeviceMemoryBudgetPropertiesEXT{};
    var props = vk.VkPhysicalDeviceMemoryProperties2{ .pNext = &budget };
    query(self.phys, &props);
    return memory_status.freeDeviceBytes(&props.memoryProperties, &budget.heapBudget, &budget.heapUsage);
}

pub fn noteMemoryFailure(self: *gpu.Context, operation: memory_status.Operation, context: u32, needed: u64) void {
    const failure: memory_status.Failure = .{ .operation = operation, .context = context, .needed = needed, .free = self.freeDeviceBytes() };
    self.recordMemoryFailure(failure);
}

pub fn recordMemoryFailure(self: *gpu.Context, failure: memory_status.Failure) void {
    self.last_memory_failure = failure;
    var msg: [384]u8 = undefined;
    os.writeStderr(failure.message(&msg));
    os.writeStderr("\n");
}

pub fn requireDeviceMemory(self: *gpu.Context, operation: memory_status.Operation, context: u32, needed: u64) gpu.Error!void {
    self.requested_context = context;
    const failure: memory_status.Failure = .{ .operation = operation, .context = context, .needed = needed, .free = self.freeDeviceBytes() };
    if (operation == .load and failure.free == null) {
        memory_status.requireHeap(needed, self.caps.device_local_bytes, memory_status.reserveBytes()) catch {
            self.recordMemoryFailure(failure);
            return error.OutOfDeviceMemory;
        };
    }
    memory_status.require(failure) catch {
        self.recordMemoryFailure(failure);
        return error.OutOfDeviceMemory;
    };
}

pub fn allocDeviceBuffer(self: *gpu.Context, byte_len: usize, comptime allocate: anytype) gpu.Error!gpu.Buffer {
    return allocate(self, byte_len) catch |err| {
        if (err == error.OutOfDeviceMemory) {
            if (self.last_memory_failure) |failure| self.recordMemoryFailure(failure) else self.noteMemoryFailure(.buffer, self.requested_context, byte_len);
        }
        return err;
    };
}
