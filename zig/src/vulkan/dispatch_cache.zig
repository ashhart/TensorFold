//! The per-pipeline descriptor-set cache: keyed on buffer serial and range, never rewritten, ring fallback.
const std = @import("std");
const c = @import("vk");
const runtime = @import("runtime.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("memory.zig").Buffer;
const commands = @import("commands.zig");
const dispatch = @import("dispatch.zig");

const Pipeline = dispatch.Pipeline;
const Binding = dispatch.Binding;

/// Sets the cache can hold per pipeline before a miss falls back to the leased ring.
pub const max = 512;

/// What makes two binds the same descriptor set: the buffers' serials and handles and their byte ranges.
pub const Key = struct {
    n: u8,
    parts: [dispatch.max_bindings]Part,
    pub const Part = struct { serial: u64, handle: u64, offset: u64, len: u64 };
    pub fn slice(k: *const Key) []const Part {
        return k.parts[0..k.n];
    }
    pub fn hash(k: *const Key) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(k.slice()));
    }
    pub fn same(k: *const Key, e: *const Key) bool {
        if (k.n != e.n) return false;
        for (k.parts[0..k.n], e.parts[0..e.n]) |a, b|
            if (a.serial != b.serial or a.handle != b.handle or a.offset != b.offset or a.len != b.len) return false;
        return true;
    }
};

/// A cached set and the bind that produced it.
pub const Entry = struct { key: Key, set: c.VkDescriptorSet };

pub const Lease = struct { stream: u64 = 0, epoch: u64 = 0 };

/// Heap-allocated descriptor ring and cache for one pipeline so `Pipeline` stays small on limited stacks.
pub const Tables = struct {
    sets: [dispatch.batch_max]c.VkDescriptorSet,
    leases: [dispatch.batch_max]Lease,
    cache: [max]?Entry,

    var test_live: std.atomic.Value(usize) = .init(0);

    pub fn alloc() runtime.Error!*Tables {
        const t = std.heap.page_allocator.create(Tables) catch return error.OutOfMemory;
        @memset(&t.sets, null);
        @memset(&t.leases, .{});
        @memset(&t.cache, null);
        if (@import("builtin").is_test) _ = test_live.fetchAdd(1, .monotonic);
        return t;
    }

    pub fn free(t: *Tables) void {
        if (@import("builtin").is_test) _ = test_live.fetchSub(1, .monotonic);
        std.heap.page_allocator.destroy(t);
    }
};

/// The cache's own descriptor pool: one storage buffer per binding per cached set.
pub fn createPool(dev: *const Device, bindings: u32) runtime.Error!c.VkDescriptorPool {
    const api = &dev.api;
    const size: c.VkDescriptorPoolSize = .{ .type = c.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = bindings * max };
    const info: c.VkDescriptorPoolCreateInfo = .{
        .sType = c.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = max,
        .poolSizeCount = 1,
        .pPoolSizes = &size,
    };
    var pool: c.VkDescriptorPool = null;
    try runtime.check(api.vkCreateDescriptorPool(dev.handle, &info, null, &pool));
    return pool;
}

/// Writes one set's storage-buffer descriptors from the staged bindings.
pub fn writeSet(p: *Pipeline, set: c.VkDescriptorSet) void {
    var writes: [dispatch.max_bindings]c.VkWriteDescriptorSet = undefined;
    for (0..p.layout.bindings) |i| {
        writes[i] = .{
            .sType = c.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = @intCast(i),
            .descriptorCount = 1,
            .descriptorType = c.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &p.staged[i],
        };
    }
    p.dev.api.vkUpdateDescriptorSets(p.dev.handle, p.layout.bindings, &writes, 0, null);
}

/// The cached set for an earlier identical bind, or null; a hit needs no descriptor write or lease.
pub fn find(p: *const Pipeline, key: *const Key) ?c.VkDescriptorSet {
    const tables = p.tables orelse return null;
    var i = key.hash() % max;
    var probes: usize = 0;
    while (probes < max) : ({
        i = (i + 1) % max;
        probes += 1;
    }) {
        const e = tables.cache[i] orelse return null;
        if (key.same(&e.key)) return e.set;
    }
    return null;
}

/// The slot an entry for this key holds or should take, or null when the table is full.
fn slot(tables: *const Tables, key: *const Key) ?usize {
    var i = key.hash() % max;
    var probes: usize = 0;
    while (probes < max) : ({
        i = (i + 1) % max;
        probes += 1;
    }) {
        const e = &(tables.cache[i] orelse return i);
        if (key.same(&e.key)) return i;
    }
    return null;
}

/// A fresh never-rewritten set for the staged bindings from the cache pool, or null to lease from the ring.
pub fn write(p: *Pipeline) ?c.VkDescriptorSet {
    if (p.cache_pool == null) return null; // a pipeline built outside init has no cache
    const tables = p.tables orelse return null;
    const i = slot(tables, &p.key) orelse return null;
    var set: c.VkDescriptorSet = null;
    const layouts = [_]c.VkDescriptorSetLayout{p.set_layout};
    const alloc_info: c.VkDescriptorSetAllocateInfo = .{
        .sType = c.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = p.cache_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layouts,
    };
    if (p.dev.api.vkAllocateDescriptorSets(p.dev.handle, &alloc_info, &set) != c.VK_SUCCESS) return null;
    writeSet(p, set);
    tables.cache[i] = .{ .key = p.key, .set = set };
    return set;
}

test "a repeated bind checks out a cached set without a second descriptor write" {
    const Mock = struct {
        var updates: usize = 0;
        var next_set: usize = 0x800;
        fn okResetCmd(_: c.VkCommandBuffer, _: c.VkCommandBufferResetFlags) callconv(.c) c.VkResult {
            return c.VK_SUCCESS;
        }
        fn okBegin(_: c.VkCommandBuffer, _: [*c]const c.VkCommandBufferBeginInfo) callconv(.c) c.VkResult {
            return c.VK_SUCCESS;
        }
        fn okEnd(_: c.VkCommandBuffer) callconv(.c) c.VkResult {
            return c.VK_SUCCESS;
        }
        fn okSubmit(_: c.VkQueue, _: c_uint, _: [*c]const c.VkSubmitInfo, _: c.VkFence) callconv(.c) c.VkResult {
            return c.VK_SUCCESS;
        }
        fn okWait(_: c.VkDevice, _: c_uint, _: [*c]const c.VkFence, _: c.VkBool32, _: c_ulonglong) callconv(.c) c.VkResult {
            return c.VK_SUCCESS;
        }
        fn okResetFence(_: c.VkDevice, _: c_uint, _: [*c]const c.VkFence) callconv(.c) c.VkResult {
            return c.VK_SUCCESS;
        }
        fn okAlloc(_: c.VkDevice, _: [*c]const c.VkDescriptorSetAllocateInfo, sets: [*c]c.VkDescriptorSet) callconv(.c) c.VkResult {
            sets[0] = @ptrFromInt(next_set);
            next_set += 8;
            return c.VK_SUCCESS;
        }
        fn noopUpdate(_: c.VkDevice, _: c_uint, _: [*c]const c.VkWriteDescriptorSet, _: c_uint, _: [*c]const c.VkCopyDescriptorSet) callconv(.c) void {
            updates += 1;
        }
        fn noopBindPipe(_: c.VkCommandBuffer, _: c.VkPipelineBindPoint, _: c.VkPipeline) callconv(.c) void {}
        fn noopBindDesc(_: c.VkCommandBuffer, _: c.VkPipelineBindPoint, _: c.VkPipelineLayout, _: c_uint, _: c_uint, _: [*c]const c.VkDescriptorSet, _: c_uint, _: [*c]const c_uint) callconv(.c) void {}
        fn noopDispatch(_: c.VkCommandBuffer, _: c_uint, _: c_uint, _: c_uint) callconv(.c) void {}
        fn noopBarrier(_: c.VkCommandBuffer, _: c.VkPipelineStageFlags, _: c.VkPipelineStageFlags, _: c.VkDependencyFlags, _: c_uint, _: [*c]const c.VkMemoryBarrier, _: c_uint, _: [*c]const c.VkBufferMemoryBarrier, _: c_uint, _: [*c]const c.VkImageMemoryBarrier) callconv(.c) void {}
    };
    var dev: Device = undefined;
    dev.handle = @ptrFromInt(0x1000);
    dev.queue = @ptrFromInt(0x2000);
    dev.properties = std.mem.zeroes(c.VkPhysicalDeviceProperties);
    dev.properties.limits.maxComputeWorkGroupCount = .{ 65535, 65535, 65535 };
    dev.properties.limits.minStorageBufferOffsetAlignment = 16;
    dev.properties.limits.maxStorageBufferRange = 1 << 20;
    dev.api.vkResetCommandBuffer = Mock.okResetCmd;
    dev.api.vkBeginCommandBuffer = Mock.okBegin;
    dev.api.vkEndCommandBuffer = Mock.okEnd;
    dev.api.vkQueueSubmit = Mock.okSubmit;
    dev.api.vkWaitForFences = Mock.okWait;
    dev.api.vkResetFences = Mock.okResetFence;
    dev.api.vkUpdateDescriptorSets = Mock.noopUpdate;
    dev.api.vkAllocateDescriptorSets = Mock.okAlloc;
    dev.api.vkCmdBindPipeline = Mock.noopBindPipe;
    dev.api.vkCmdBindDescriptorSets = Mock.noopBindDesc;
    dev.api.vkCmdDispatch = Mock.noopDispatch;
    dev.api.vkCmdPipelineBarrier = Mock.noopBarrier;
    var p: Pipeline = .{ .dev = &dev, .layout = .{ .bindings = 2, .push_bytes = 0, .writes = 0b10 }, .local = .{ 64, 1, 1 } };
    const tables = try Tables.alloc();
    defer tables.free();
    p.tables = tables;
    for (&tables.sets, 0..) |*s, idx| s.* = @ptrFromInt(0x10000 + idx * 8);
    p.cache_pool = @ptrFromInt(0x5000);
    const in_buf: Buffer = .{ .dev = &dev, .handle = @ptrFromInt(0x10), .serial = 11, .memory = null, .len = 256, .kind = .device, .mapped = null, .coherent = false };
    const out_buf: Buffer = .{ .dev = &dev, .handle = @ptrFromInt(0x20), .serial = 12, .memory = null, .len = 256, .kind = .device, .mapped = null, .coherent = false };
    var ca: commands.Commands = .{ .dev = &dev, .pool = undefined, .cmd = @ptrFromInt(0x3000), .fence = @ptrFromInt(0x4000) };
    defer ca.discard();
    const both: [2]Binding = .{ .{ .buffer = &in_buf, .len = 64 }, .{ .buffer = &out_buf, .len = 64 } };
    try p.bind(&both);
    try p.run(&ca, &.{}, .{ 1, 1, 1 }, 1000);
    try std.testing.expectEqual(1, Mock.updates);
    // The identical rebind reuses the cached set: no second descriptor write.
    try p.bind(&both);
    try p.run(&ca, &.{}, .{ 1, 1, 1 }, 1000);
    try std.testing.expectEqual(1, Mock.updates);
    // A changed range misses and writes a second cached set.
    try p.bind(&.{ .{ .buffer = &in_buf, .len = 128 }, .{ .buffer = &out_buf, .len = 64 } });
    try p.run(&ca, &.{}, .{ 1, 1, 1 }, 1000);
    try std.testing.expectEqual(2, Mock.updates);
    // A recreated buffer at the same handle and range still misses: the serial differs.
    const recycled: Buffer = .{ .dev = &dev, .handle = @ptrFromInt(0x10), .serial = 99, .memory = null, .len = 256, .kind = .device, .mapped = null, .coherent = false };
    try p.bind(&.{ .{ .buffer = &recycled, .len = 64 }, .{ .buffer = &out_buf, .len = 64 } });
    try p.run(&ca, &.{}, .{ 1, 1, 1 }, 1000);
    try std.testing.expectEqual(3, Mock.updates);
    // Past the cache bound, misses lease from the submission ring as before.
    var miss_buf: Buffer = in_buf;
    for (0..max + 2) |i| {
        miss_buf.serial = 1000 + @as(u64, @intCast(i));
        try p.bind(&.{ .{ .buffer = &miss_buf, .len = 64 }, .{ .buffer = &out_buf, .len = 64 } });
        try p.run(&ca, &.{}, .{ 1, 1, 1 }, 1000);
    }
    try std.testing.expectEqual(3 + max + 2, Mock.updates);
    try ca.submit(1000);
}

test "Pipeline keeps descriptor ring and cache on the heap so structs stay small on limited stacks" {
    try std.testing.expect(@sizeOf(Pipeline) <= 2048);
    const tables = try Tables.alloc();
    defer tables.free();
    for (tables.sets) |s| try std.testing.expectEqual(@as(c.VkDescriptorSet, null), s);
    for (tables.leases) |l| {
        try std.testing.expectEqual(@as(u64, 0), l.stream);
        try std.testing.expectEqual(@as(u64, 0), l.epoch);
    }
    for (tables.cache) |e| try std.testing.expectEqual(@as(?Entry, null), e);
}

test "Pipeline.init populates tables and cleans up handles and tables on every failure and on deinit" {
    const Mock = struct {
        var step: usize = 0;
        var fail_at: usize = 99;
        var live_modules: isize = 0;
        var live_set_layouts: isize = 0;
        var live_pipe_layouts: isize = 0;
        var live_pipelines: isize = 0;
        var live_pools: isize = 0;

        fn reset(target: usize) void {
            step = 0;
            fail_at = target;
            live_modules = 0;
            live_set_layouts = 0;
            live_pipe_layouts = 0;
            live_pipelines = 0;
            live_pools = 0;
        }
        fn next() bool {
            const cur = step;
            step += 1;
            return cur == fail_at;
        }
        fn createModule(_: c.VkDevice, _: [*c]const c.VkShaderModuleCreateInfo, _: [*c]const c.VkAllocationCallbacks, out: [*c]c.VkShaderModule) callconv(.c) c.VkResult {
            if (next()) return c.VK_ERROR_OUT_OF_HOST_MEMORY;
            live_modules += 1;
            out.* = @ptrFromInt(0x100);
            return c.VK_SUCCESS;
        }
        fn destroyModule(_: c.VkDevice, h: c.VkShaderModule, _: [*c]const c.VkAllocationCallbacks) callconv(.c) void {
            if (h != null) live_modules -= 1;
        }
        fn createSetLayout(_: c.VkDevice, _: [*c]const c.VkDescriptorSetLayoutCreateInfo, _: [*c]const c.VkAllocationCallbacks, out: [*c]c.VkDescriptorSetLayout) callconv(.c) c.VkResult {
            if (next()) return c.VK_ERROR_OUT_OF_HOST_MEMORY;
            live_set_layouts += 1;
            out.* = @ptrFromInt(0x200);
            return c.VK_SUCCESS;
        }
        fn destroySetLayout(_: c.VkDevice, h: c.VkDescriptorSetLayout, _: [*c]const c.VkAllocationCallbacks) callconv(.c) void {
            if (h != null) live_set_layouts -= 1;
        }
        fn createPipeLayout(_: c.VkDevice, _: [*c]const c.VkPipelineLayoutCreateInfo, _: [*c]const c.VkAllocationCallbacks, out: [*c]c.VkPipelineLayout) callconv(.c) c.VkResult {
            if (next()) return c.VK_ERROR_OUT_OF_HOST_MEMORY;
            live_pipe_layouts += 1;
            out.* = @ptrFromInt(0x300);
            return c.VK_SUCCESS;
        }
        fn destroyPipeLayout(_: c.VkDevice, h: c.VkPipelineLayout, _: [*c]const c.VkAllocationCallbacks) callconv(.c) void {
            if (h != null) live_pipe_layouts -= 1;
        }
        fn createPipe(_: c.VkDevice, _: c.VkPipelineCache, _: u32, _: [*c]const c.VkComputePipelineCreateInfo, _: [*c]const c.VkAllocationCallbacks, out: [*c]c.VkPipeline) callconv(.c) c.VkResult {
            if (next()) return c.VK_ERROR_OUT_OF_HOST_MEMORY;
            live_pipelines += 1;
            out.* = @ptrFromInt(0x400);
            return c.VK_SUCCESS;
        }
        fn destroyPipe(_: c.VkDevice, h: c.VkPipeline, _: [*c]const c.VkAllocationCallbacks) callconv(.c) void {
            if (h != null) live_pipelines -= 1;
        }
        fn createPool(_: c.VkDevice, _: [*c]const c.VkDescriptorPoolCreateInfo, _: [*c]const c.VkAllocationCallbacks, out: [*c]c.VkDescriptorPool) callconv(.c) c.VkResult {
            if (next()) return c.VK_ERROR_OUT_OF_HOST_MEMORY;
            live_pools += 1;
            out.* = @ptrFromInt(0x500 + @as(usize, @intCast(live_pools)) * 0x10);
            return c.VK_SUCCESS;
        }
        fn destroyPool(_: c.VkDevice, h: c.VkDescriptorPool, _: [*c]const c.VkAllocationCallbacks) callconv(.c) void {
            if (h != null) live_pools -= 1;
        }
        fn allocSets(_: c.VkDevice, info: [*c]const c.VkDescriptorSetAllocateInfo, out: [*c]c.VkDescriptorSet) callconv(.c) c.VkResult {
            if (next()) return c.VK_ERROR_OUT_OF_HOST_MEMORY;
            for (0..info.*.descriptorSetCount) |i| out[i] = @ptrFromInt(0x20000 + i * 8);
            return c.VK_SUCCESS;
        }
    };
    const spirv align(4) = [_]u32{
        0x07230203,     0x00010500,     0, 5,          0,
        (6 << 16) | 15, 5,              4, 0x6e69616d, 0,
        0,              (6 << 16) | 16, 4, 17,         64,
        1,              1,
    };
    var dev: Device = undefined;
    dev.handle = @ptrFromInt(0x1000);
    dev.features = .{};
    dev.v13 = std.mem.zeroes(c.VkPhysicalDeviceVulkan13Properties);
    dev.properties = std.mem.zeroes(c.VkPhysicalDeviceProperties);
    dev.properties.limits.maxPerStageDescriptorStorageBuffers = 16;
    dev.properties.limits.maxDescriptorSetStorageBuffers = 16;
    dev.properties.limits.maxPerStageResources = 16;
    dev.properties.limits.maxPushConstantsSize = 128;
    dev.properties.limits.maxComputeWorkGroupSize = .{ 256, 1, 1 };
    dev.properties.limits.maxComputeWorkGroupInvocations = 256;
    dev.api.vkCreateShaderModule = Mock.createModule;
    dev.api.vkDestroyShaderModule = Mock.destroyModule;
    dev.api.vkCreateDescriptorSetLayout = Mock.createSetLayout;
    dev.api.vkDestroyDescriptorSetLayout = Mock.destroySetLayout;
    dev.api.vkCreatePipelineLayout = Mock.createPipeLayout;
    dev.api.vkDestroyPipelineLayout = Mock.destroyPipeLayout;
    dev.api.vkCreateComputePipelines = Mock.createPipe;
    dev.api.vkDestroyPipeline = Mock.destroyPipe;
    dev.api.vkCreateDescriptorPool = Mock.createPool;
    dev.api.vkDestroyDescriptorPool = Mock.destroyPool;
    dev.api.vkAllocateDescriptorSets = Mock.allocSets;
    const layout: dispatch.Layout = .{ .bindings = 2, .push_bytes = 16, .writes = 0b10 };
    const before_tables = Tables.test_live.load(.monotonic);

    // Every one of the 7 Vulkan creation calls failing leaves zero handles and zero live Tables.
    for (0..7) |fail_step| {
        Mock.reset(fail_step);
        try std.testing.expectError(error.OutOfMemory, Pipeline.init(&dev, std.mem.sliceAsBytes(&spirv), layout));
        try std.testing.expectEqual(@as(isize, 0), Mock.live_modules);
        try std.testing.expectEqual(@as(isize, 0), Mock.live_set_layouts);
        try std.testing.expectEqual(@as(isize, 0), Mock.live_pipe_layouts);
        try std.testing.expectEqual(@as(isize, 0), Mock.live_pipelines);
        try std.testing.expectEqual(@as(isize, 0), Mock.live_pools);
        try std.testing.expectEqual(before_tables, Tables.test_live.load(.monotonic));
    }

    // Success populates p.tables and sets; deinit destroys every handle, frees Tables, and nulls p.tables.
    Mock.reset(99);
    var pipe = try Pipeline.init(&dev, std.mem.sliceAsBytes(&spirv), layout);
    try std.testing.expectEqual(@as(usize, 7), Mock.step);
    try std.testing.expectEqual(@as(isize, 0), Mock.live_modules);
    try std.testing.expectEqual(@as(isize, 1), Mock.live_set_layouts);
    try std.testing.expectEqual(@as(isize, 1), Mock.live_pipe_layouts);
    try std.testing.expectEqual(@as(isize, 1), Mock.live_pipelines);
    try std.testing.expectEqual(@as(isize, 2), Mock.live_pools);
    try std.testing.expectEqual(before_tables + 1, Tables.test_live.load(.monotonic));
    try std.testing.expect(pipe.tables != null);
    try std.testing.expectEqual(@as(c.VkDescriptorSet, @ptrFromInt(0x20000)), pipe.tables.?.sets[0]);
    try std.testing.expectEqual(@as(c.VkDescriptorSet, @ptrFromInt(0x20000 + (dispatch.batch_max - 1) * 8)), pipe.tables.?.sets[dispatch.batch_max - 1]);
    pipe.deinit();
    try std.testing.expect(pipe.tables == null);
    try std.testing.expectEqual(@as(isize, 0), Mock.live_set_layouts);
    try std.testing.expectEqual(@as(isize, 0), Mock.live_pipe_layouts);
    try std.testing.expectEqual(@as(isize, 0), Mock.live_pipelines);
    try std.testing.expectEqual(@as(isize, 0), Mock.live_pools);
    try std.testing.expectEqual(before_tables, Tables.test_live.load(.monotonic));
}
