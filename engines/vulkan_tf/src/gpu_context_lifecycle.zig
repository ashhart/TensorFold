//! gpu implementation.
const builtin = @import("builtin");
const vk = @import("vk.zig");
const module_owner = @import("gpu.zig");
const CommandBuffer = module_owner.CommandBuffer;
const Context = module_owner.Context;
const Error = module_owner.Error;
pub fn primeCommandPool(self: *Context) Error!void {
    if (self.dev.resetCommandPool(self.device, self.cmd_pool, 0) != vk.VK_SUCCESS) {
        return error.InitFailed;
    }
    const cb = self.cmd_buffers[0];
    const begin_info = vk.VkCommandBufferBeginInfo{
        .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (self.dev.beginCommandBuffer(cb, &begin_info) != vk.VK_SUCCESS) {
        return error.InitFailed;
    }
    const cmd_buf = CommandBuffer{ .ctx = self, .handle = cb, .failed = false };
    cmd_buf.commit() catch return error.InitFailed;
    self.waitIdle() catch return error.InitFailed;
    if (self.dev.resetCommandPool(self.device, self.cmd_pool, 0) != vk.VK_SUCCESS) {
        return error.InitFailed;
    }
    self.cmd_used = 0;
    self.constants_bump = 0;
}

pub fn destroyOwnedResources(self: *Context) void {
    _ = self.dev.deviceWaitIdle(self.device);
    if (self.staging_buf) |sb| {
        self.freeBuffer(sb);
        self.staging_buf = null;
    }
    if (self.constants_buf.handle != vk.VK_NULL_HANDLE) {
        self.freeBuffer(self.constants_buf);
        self.constants_buf = .{};
    }
    if (self.transfer_query_pool != vk.VK_NULL_HANDLE) {
        self.dev.destroyQueryPool(self.device, self.transfer_query_pool, null);
        self.transfer_query_pool = vk.VK_NULL_HANDLE;
    }
    if (self.transfer_pool != vk.VK_NULL_HANDLE) {
        self.dev.destroyCommandPool(self.device, self.transfer_pool, null);
        self.transfer_pool = vk.VK_NULL_HANDLE;
    }
    if (self.cmd_pool != vk.VK_NULL_HANDLE) {
        self.dev.destroyCommandPool(self.device, self.cmd_pool, null);
        self.cmd_pool = vk.VK_NULL_HANDLE;
    }
    if (self.query_pool != vk.VK_NULL_HANDLE) {
        self.dev.destroyQueryPool(self.device, self.query_pool, null);
        self.query_pool = vk.VK_NULL_HANDLE;
    }
    if (self.timeline_sem != vk.VK_NULL_HANDLE) {
        self.dev.destroySemaphore(self.device, self.timeline_sem, null);
        self.timeline_sem = vk.VK_NULL_HANDLE;
    }
    if (self.pipeline_cache_path) |path| {
        self.savePipelineCacheFile(path);
        self.a.free(path);
        self.pipeline_cache_path = null;
    }
    if (self.pipeline_cache != vk.VK_NULL_HANDLE) {
        self.dev.destroyPipelineCache(self.device, self.pipeline_cache, null);
        self.pipeline_cache = vk.VK_NULL_HANDLE;
    }
    if (self.pipeline_layout != vk.VK_NULL_HANDLE) {
        self.dev.destroyPipelineLayout(self.device, self.pipeline_layout, null);
        self.pipeline_layout = vk.VK_NULL_HANDLE;
    }
}

pub fn deinit(self: *Context) void {
    self.destroyOwnedResources();
    self.dev.destroyDevice(self.device, null);
    self.inst.destroyInstance(self.instance, null);
    // Skip FreeLibrary(vulkan-1.dll) on Windows to avoid AMDVLK process-exit teardown race.
    if (comptime builtin.os.tag != .windows) {
        self.loader.close();
    }
}

pub fn deviceName(self: *const Context) []const u8 {
    return self.caps.name[0..self.caps.name_len];
}

pub fn findMemoryType(self: *const Context, type_bits: u32, required: u32, preferred: u32, forbidden: u32) ?u32 {
    for (0..self.mem_props.memoryTypeCount) |i| {
        const bit: u32 = @as(u32, 1) << @intCast(i);
        if ((type_bits & bit) == 0) continue;
        const flags = self.mem_props.memoryTypes[i].propertyFlags;
        if ((flags & required) == required and (flags & preferred) == preferred and (flags & forbidden) == 0) {
            return @intCast(i);
        }
    }
    for (0..self.mem_props.memoryTypeCount) |i| {
        const bit: u32 = @as(u32, 1) << @intCast(i);
        if ((type_bits & bit) == 0) continue;
        const flags = self.mem_props.memoryTypes[i].propertyFlags;
        if ((flags & required) == required and (flags & forbidden) == 0) {
            return @intCast(i);
        }
    }
    for (0..self.mem_props.memoryTypeCount) |i| {
        const bit: u32 = @as(u32, 1) << @intCast(i);
        if ((type_bits & bit) == 0) continue;
        const flags = self.mem_props.memoryTypes[i].propertyFlags;
        if ((flags & required) == required) {
            return @intCast(i);
        }
    }
    return null;
}
