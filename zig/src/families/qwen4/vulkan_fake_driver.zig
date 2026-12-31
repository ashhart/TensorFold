//! A Vulkan device without a GPU for host tests: work runs when its fence is waited on, over memory of its own.
const std = @import("std");
const vk = @import("vulkan");
const c = vk.c;
const a = std.testing.allocator;

/// A kernel's bound range, from the first byte of its descriptor to the last.
pub const View = struct {
    bytes: []align(4) u8,

    pub fn at(v: View, comptime T: type, element: u32) []T {
        return std.mem.bytesAsSlice(T, v.bytes)[element..];
    }
};
/// What a shader image does: the bindings it writes, and its work on the host. A failure is kept in `failure`.
pub const Kernel = struct {
    writes: u32,
    run: *const fn (views: []const View, push: *const [32]u32, groups: [3]u32) anyerror!void,
};

const Range = struct { memory: usize, start: u64, end: u64, writes: bool };
const Command = union(enum) {
    barrier,
    copy: struct { from: Range, to: Range },
    dispatch: struct { kernel: usize, set: usize, push: [32]u32, groups: [3]u32 },
};
/// `host` is what the mapping shows and `device` what kernels see; coherent memory has one copy.
const Memory = struct { host: []align(64) u8, device: []align(64) u8 };
const Set = struct { ranges: [vk.dispatch.max_bindings]Range = undefined, count: usize = 0 };

/// The entry points take no context, so one driver serves one test at a time.
var kernels: []const Kernel = &.{};
var memories: std.ArrayList(Memory) = .empty;
var buffers: std.ArrayList(struct { len: u64, memory: usize }) = .empty;
var sets: std.ArrayList(Set) = .empty;
var commands: std.ArrayList(Command) = .empty;
var bound: struct { kernel: usize, set: usize, push: [32]u32 } = undefined;
var pending = false;

/// Buffers, memories, pipelines and descriptor pools made and not yet destroyed.
pub var live: isize = 0;
/// The first kernel failure, freed or unsynchronized range, or resource changed under pending work.
pub var failure: ?anyerror = null;
/// Memory allocations still granted.
pub var room: usize = std.math.maxInt(usize);

fn fail(err: anyerror) void {
    failure = failure orelse err;
}
fn handle(comptime T: type, index: usize) T {
    return @ptrFromInt(index + 1);
}
fn indexOf(of: anytype) usize {
    return @intFromPtr(of.?) - 1;
}
fn changed(by: isize) void {
    if (pending) fail(error.ChangedUnderPendingWork);
    live += by;
}

pub fn reset(with: []const Kernel) void {
    kernels = with;
    failure = null;
    live = 0;
    room = std.math.maxInt(usize);
    pending = false;
}
pub fn deinit() void {
    memories.clearAndFree(a);
    buffers.clearAndFree(a);
    sets.clearAndFree(a);
    commands.clearAndFree(a);
}

/// A module `Pipeline.init` admits: a header whose generator word is `kernel`, "main" and its workgroup size.
pub fn image(comptime kernel: u32, comptime size: u32) []align(4) const u8 {
    const Words = struct {
        const all = [_]u32{ 0x07230203, 0x00010500, kernel, 30, 0, 5 << 16 | 15, 5, 7, 0x6e69616d, 0, 6 << 16 | 16, 7, 17, size, 1, 1 };
    };
    return std.mem.sliceAsBytes(&Words.all);
}

/// 32-lane, 16-bit storage and 1 GiB limits; without `coherent`, shared memory shows the device only flushed bytes.
pub fn device(alignment: u64, coherent: bool) vk.Device {
    var d: vk.Device = undefined;
    d.handle = handle(c.VkDevice, 0);
    d.queue = handle(c.VkQueue, 0);
    d.queue_family = 0;
    d.features = .{ .int16 = true, .storage16 = true };
    d.properties = std.mem.zeroes(c.VkPhysicalDeviceProperties);
    const limits = &d.properties.limits;
    limits.maxPerStageDescriptorStorageBuffers = 16;
    limits.maxDescriptorSetStorageBuffers = 16;
    limits.maxPerStageResources = 16;
    limits.maxPushConstantsSize = 128;
    limits.maxComputeWorkGroupSize = .{ 256, 1, 1 };
    limits.maxComputeWorkGroupInvocations = 256;
    limits.maxComputeWorkGroupCount = @splat(65535);
    limits.maxStorageBufferRange = 1 << 30;
    limits.minStorageBufferOffsetAlignment = alignment;
    d.v11 = std.mem.zeroes(c.VkPhysicalDeviceVulkan11Properties);
    d.v11.maxMemoryAllocationSize = 1 << 30;
    d.v11.subgroupSize = 32;
    d.v11.subgroupSupportedStages = c.VK_SHADER_STAGE_COMPUTE_BIT;
    d.v11.subgroupSupportedOperations = c.VK_SUBGROUP_FEATURE_BASIC_BIT | c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    d.v13 = std.mem.zeroes(c.VkPhysicalDeviceVulkan13Properties);
    d.v13.maxBufferSize = 1 << 30;
    d.memory = std.mem.zeroes(c.VkPhysicalDeviceMemoryProperties);
    d.memory.memoryTypeCount = 3;
    const mapped = c.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    const synced = c.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const local = c.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    d.memory.memoryTypes[0].propertyFlags = local;
    d.memory.memoryTypes[1].propertyFlags = mapped | synced;
    d.memory.memoryTypes[unsynced].propertyFlags = local | mapped;
    if (coherent) d.memory.memoryTypes[1].propertyFlags |= local;
    d.api = undefined;
    // An entry point a test newly needs and this list lacks stays undefined, and calling it crashes that test.
    inline for (@typeInfo(entry).@"struct".decl_names) |name| @field(d.api, name) = @field(entry, name);
    return d;
}
/// The memory type whose mapping and device bytes differ until a flush.
const unsynced = 2;

fn execute() !void {
    var since: std.ArrayList(Range) = .empty; // ranges used since the last barrier
    defer since.deinit(a);
    for (commands.items) |command| switch (command) {
        .barrier => since.clearRetainingCapacity(),
        .copy => |x| {
            for ([_]Range{ x.from, x.to }) |range| try use(&since, range);
            @memcpy(viewOf(x.to), viewOf(x.from));
        },
        .dispatch => |x| {
            const kernel = kernels[x.kernel];
            const set = &sets.items[x.set];
            var views: [vk.dispatch.max_bindings]View = undefined;
            for (set.ranges[0..set.count], views[0..set.count], 0..) |range, *view, i| {
                var used = range;
                used.writes = kernel.writes >> @intCast(i) & 1 != 0;
                try use(&since, used);
                view.* = .{ .bytes = @alignCast(viewOf(range)) };
            }
            try kernel.run(views[0..set.count], &x.push, x.groups);
        },
    };
}
fn viewOf(range: Range) []u8 {
    return memories.items[range.memory].device[@intCast(range.start)..@intCast(range.end)];
}
fn use(since: *std.ArrayList(Range), range: Range) !void {
    for (since.items) |r| if (r.memory == range.memory and r.start < range.end and range.start < r.end and (r.writes or range.writes))
        return error.BarrierMissing;
    try since.append(a, range);
}
fn record(command: Command) void {
    commands.append(a, command) catch |err| fail(err);
}

const Allocator = [*c]const c.VkAllocationCallbacks;
const ok = c.VK_SUCCESS;
/// Each declaration carries the name of the entry point it stands for.
const entry = struct {
    pub fn vkCreateBuffer(_: c.VkDevice, info: [*c]const c.VkBufferCreateInfo, _: Allocator, out: [*c]c.VkBuffer) callconv(.c) c.VkResult {
        out.* = handle(c.VkBuffer, buffers.items.len);
        buffers.append(a, .{ .len = info.*.size, .memory = undefined }) catch return c.VK_ERROR_OUT_OF_HOST_MEMORY;
        changed(1);
        return ok;
    }
    pub fn vkDestroyBuffer(_: c.VkDevice, _: c.VkBuffer, _: Allocator) callconv(.c) void {
        changed(-1);
    }
    pub fn vkGetBufferMemoryRequirements(_: c.VkDevice, buffer: c.VkBuffer, out: [*c]c.VkMemoryRequirements) callconv(.c) void {
        out.* = .{ .size = std.mem.alignForward(u64, buffers.items[indexOf(buffer)].len, 64), .alignment = 64, .memoryTypeBits = 0b111 };
    }
    pub fn vkAllocateMemory(_: c.VkDevice, info: [*c]const c.VkMemoryAllocateInfo, _: Allocator, out: [*c]c.VkDeviceMemory) callconv(.c) c.VkResult {
        if (room == 0) return c.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        room -= 1;
        const bytes = a.alignedAlloc(u8, .@"64", @intCast(info.*.allocationSize)) catch return c.VK_ERROR_OUT_OF_HOST_MEMORY;
        const host = if (info.*.memoryTypeIndex != unsynced) bytes else a.alignedAlloc(u8, .@"64", bytes.len) catch unreachable;
        @memset(bytes, 0xa5); // never zero, which could pass for a value
        out.* = handle(c.VkDeviceMemory, memories.items.len);
        memories.append(a, .{ .host = host, .device = bytes }) catch return c.VK_ERROR_OUT_OF_HOST_MEMORY;
        changed(1);
        return ok;
    }
    pub fn vkFreeMemory(_: c.VkDevice, memory: c.VkDeviceMemory, _: Allocator) callconv(.c) void {
        changed(-1);
        const m = &memories.items[indexOf(memory)];
        if (m.host.ptr != m.device.ptr) a.free(m.host);
        a.free(m.device);
        m.* = .{ .host = &.{}, .device = &.{} };
    }
    pub fn vkBindBufferMemory(_: c.VkDevice, buffer: c.VkBuffer, memory: c.VkDeviceMemory, _: c.VkDeviceSize) callconv(.c) c.VkResult {
        buffers.items[indexOf(buffer)].memory = indexOf(memory);
        return ok;
    }
    pub fn vkMapMemory(_: c.VkDevice, memory: c.VkDeviceMemory, _: c.VkDeviceSize, _: c.VkDeviceSize, _: c.VkMemoryMapFlags, out: [*c]?*anyopaque) callconv(.c) c.VkResult {
        out.* = memories.items[indexOf(memory)].host.ptr;
        return ok;
    }
    pub fn vkUnmapMemory(_: c.VkDevice, _: c.VkDeviceMemory) callconv(.c) void {}
    pub fn vkFlushMappedMemoryRanges(_: c.VkDevice, _: u32, range: [*c]const c.VkMappedMemoryRange) callconv(.c) c.VkResult {
        changed(0);
        const m = memories.items[indexOf(range.*.memory)];
        @memcpy(m.device, m.host);
        return ok;
    }
    pub fn vkCreateCommandPool(_: c.VkDevice, _: [*c]const c.VkCommandPoolCreateInfo, _: Allocator, out: [*c]c.VkCommandPool) callconv(.c) c.VkResult {
        out.* = handle(c.VkCommandPool, 0);
        return ok;
    }
    pub fn vkDestroyCommandPool(_: c.VkDevice, _: c.VkCommandPool, _: Allocator) callconv(.c) void {}
    pub fn vkAllocateCommandBuffers(_: c.VkDevice, _: [*c]const c.VkCommandBufferAllocateInfo, out: [*c]c.VkCommandBuffer) callconv(.c) c.VkResult {
        out.* = handle(c.VkCommandBuffer, 0);
        return ok;
    }
    pub fn vkResetCommandBuffer(_: c.VkCommandBuffer, _: c.VkCommandBufferResetFlags) callconv(.c) c.VkResult {
        changed(0);
        commands.clearRetainingCapacity();
        return ok;
    }
    pub fn vkBeginCommandBuffer(_: c.VkCommandBuffer, _: [*c]const c.VkCommandBufferBeginInfo) callconv(.c) c.VkResult {
        return ok;
    }
    pub fn vkEndCommandBuffer(_: c.VkCommandBuffer) callconv(.c) c.VkResult {
        return ok;
    }
    pub fn vkCreateFence(_: c.VkDevice, _: [*c]const c.VkFenceCreateInfo, _: Allocator, out: [*c]c.VkFence) callconv(.c) c.VkResult {
        out.* = handle(c.VkFence, 0);
        return ok;
    }
    pub fn vkDestroyFence(_: c.VkDevice, _: c.VkFence, _: Allocator) callconv(.c) void {}
    pub fn vkQueueSubmit(_: c.VkQueue, _: u32, _: [*c]const c.VkSubmitInfo, _: c.VkFence) callconv(.c) c.VkResult {
        pending = true;
        return ok;
    }
    pub fn vkWaitForFences(_: c.VkDevice, _: u32, _: [*c]const c.VkFence, _: c.VkBool32, _: u64) callconv(.c) c.VkResult {
        if (failure == null) execute() catch |err| fail(err); // work after a failure would run on wrong inputs
        pending = false;
        return ok;
    }
    pub fn vkResetFences(_: c.VkDevice, _: u32, _: [*c]const c.VkFence) callconv(.c) c.VkResult {
        return ok;
    }
    pub fn vkCmdPipelineBarrier(_: c.VkCommandBuffer, _: c.VkPipelineStageFlags, _: c.VkPipelineStageFlags, _: c.VkDependencyFlags, _: u32, _: [*c]const c.VkMemoryBarrier, _: u32, _: [*c]const c.VkBufferMemoryBarrier, _: u32, _: [*c]const c.VkImageMemoryBarrier) callconv(.c) void {
        record(.barrier);
    }
    pub fn vkCmdCopyBuffer(_: c.VkCommandBuffer, from: c.VkBuffer, to: c.VkBuffer, _: u32, r: [*c]const c.VkBufferCopy) callconv(.c) void {
        const src = buffers.items[indexOf(from)].memory;
        const dst = buffers.items[indexOf(to)].memory;
        record(.{ .copy = .{
            .from = .{ .memory = src, .start = r.*.srcOffset, .end = r.*.srcOffset + r.*.size, .writes = false },
            .to = .{ .memory = dst, .start = r.*.dstOffset, .end = r.*.dstOffset + r.*.size, .writes = true },
        } });
    }
    pub fn vkCmdBindPipeline(_: c.VkCommandBuffer, _: c.VkPipelineBindPoint, pipeline: c.VkPipeline) callconv(.c) void {
        bound.kernel = indexOf(pipeline);
    }
    pub fn vkCmdBindDescriptorSets(_: c.VkCommandBuffer, _: c.VkPipelineBindPoint, _: c.VkPipelineLayout, _: u32, _: u32, set: [*c]const c.VkDescriptorSet, _: u32, _: [*c]const u32) callconv(.c) void {
        bound.set = indexOf(set.*);
    }
    pub fn vkCmdPushConstants(_: c.VkCommandBuffer, _: c.VkPipelineLayout, _: c.VkShaderStageFlags, _: u32, n: u32, bytes: ?*const anyopaque) callconv(.c) void {
        @memcpy(std.mem.sliceAsBytes(&bound.push)[0..n], @as([*]const u8, @ptrCast(bytes.?))[0..n]);
    }
    pub fn vkCmdDispatch(_: c.VkCommandBuffer, x: u32, y: u32, z: u32) callconv(.c) void {
        record(.{ .dispatch = .{ .kernel = bound.kernel, .set = bound.set, .push = bound.push, .groups = .{ x, y, z } } });
    }
    pub fn vkCreateShaderModule(_: c.VkDevice, info: [*c]const c.VkShaderModuleCreateInfo, _: Allocator, out: [*c]c.VkShaderModule) callconv(.c) c.VkResult {
        out.* = handle(c.VkShaderModule, info.*.pCode[2]);
        return ok;
    }
    pub fn vkDestroyShaderModule(_: c.VkDevice, _: c.VkShaderModule, _: Allocator) callconv(.c) void {}
    pub fn vkCreateDescriptorSetLayout(_: c.VkDevice, _: [*c]const c.VkDescriptorSetLayoutCreateInfo, _: Allocator, out: [*c]c.VkDescriptorSetLayout) callconv(.c) c.VkResult {
        out.* = handle(c.VkDescriptorSetLayout, 0);
        return ok;
    }
    pub fn vkDestroyDescriptorSetLayout(_: c.VkDevice, _: c.VkDescriptorSetLayout, _: Allocator) callconv(.c) void {}
    pub fn vkCreatePipelineLayout(_: c.VkDevice, _: [*c]const c.VkPipelineLayoutCreateInfo, _: Allocator, out: [*c]c.VkPipelineLayout) callconv(.c) c.VkResult {
        out.* = handle(c.VkPipelineLayout, 0);
        return ok;
    }
    pub fn vkDestroyPipelineLayout(_: c.VkDevice, _: c.VkPipelineLayout, _: Allocator) callconv(.c) void {}
    pub fn vkCreateComputePipelines(_: c.VkDevice, _: c.VkPipelineCache, _: u32, info: [*c]const c.VkComputePipelineCreateInfo, _: Allocator, out: [*c]c.VkPipeline) callconv(.c) c.VkResult {
        out.* = handle(c.VkPipeline, indexOf(info.*.stage.module));
        changed(1);
        return ok;
    }
    pub fn vkDestroyPipeline(_: c.VkDevice, _: c.VkPipeline, _: Allocator) callconv(.c) void {
        changed(-1);
    }
    pub fn vkCreateDescriptorPool(_: c.VkDevice, _: [*c]const c.VkDescriptorPoolCreateInfo, _: Allocator, out: [*c]c.VkDescriptorPool) callconv(.c) c.VkResult {
        out.* = handle(c.VkDescriptorPool, 0);
        changed(1);
        return ok;
    }
    pub fn vkDestroyDescriptorPool(_: c.VkDevice, _: c.VkDescriptorPool, _: Allocator) callconv(.c) void {
        changed(-1);
    }
    pub fn vkAllocateDescriptorSets(_: c.VkDevice, info: [*c]const c.VkDescriptorSetAllocateInfo, out: [*c]c.VkDescriptorSet) callconv(.c) c.VkResult {
        for (0..info.*.descriptorSetCount) |i| {
            out[i] = handle(c.VkDescriptorSet, sets.items.len);
            sets.append(a, .{}) catch return c.VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        return ok;
    }
    pub fn vkUpdateDescriptorSets(_: c.VkDevice, n: u32, writes: [*c]const c.VkWriteDescriptorSet, _: u32, _: [*c]const c.VkCopyDescriptorSet) callconv(.c) void {
        changed(0);
        for (writes[0..n]) |w| for (0..w.descriptorCount) |i| {
            const info = w.pBufferInfo[i];
            const set = &sets.items[indexOf(w.dstSet)];
            set.ranges[w.dstBinding + i] = .{ .memory = buffers.items[indexOf(info.buffer)].memory, .start = info.offset, .end = info.offset + info.range, .writes = false };
            set.count = @max(set.count, w.dstBinding + i + 1);
        };
    }
};
