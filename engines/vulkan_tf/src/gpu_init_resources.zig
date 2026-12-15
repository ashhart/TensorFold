//! gpu: initResources in their own module.
const owner_mod = @import("gpu.zig");
const Context = owner_mod.Context;
const Error = owner_mod.Error;
const PushSlots = owner_mod.PushSlots;
const vk = owner_mod.vk;
const allocHostBuffer = owner_mod.Context.allocHostBuffer;
const constants_ring_bytes = owner_mod.Context.constants_ring_bytes;
const max_cmd_buffers = owner_mod.Context.max_cmd_buffers;
const max_timestamp_queries = owner_mod.Context.max_timestamp_queries;
const staging_bytes = owner_mod.Context.staging_bytes;
const std = owner_mod.std;

const InitTest = struct {
    const Mode = enum { pool_failure, allocation_failure, query_failure, success };
    var mode: Mode = .success;
    var invalid_destroys: usize = 0;
    var pool_destroys: usize = 0;
    var query_destroys: usize = 0;

    fn layout(_: vk.VkDevice, _: *const vk.VkPipelineLayoutCreateInfo, _: ?*const anyopaque, out: *vk.VkPipelineLayout) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = 11;
        return vk.VK_SUCCESS;
    }
    fn cache(_: vk.VkDevice, _: *const vk.VkPipelineCacheCreateInfo, _: ?*const anyopaque, out: *vk.VkPipelineCache) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = 12;
        return vk.VK_SUCCESS;
    }
    fn semaphore(_: vk.VkDevice, _: *const vk.VkSemaphoreCreateInfo, _: ?*const anyopaque, out: *vk.VkSemaphore) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = 13;
        return vk.VK_SUCCESS;
    }
    fn query(_: vk.VkDevice, info: *const vk.VkQueryPoolCreateInfo, _: ?*const anyopaque, out: *vk.VkQueryPool) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = if (info.queryCount == 2) 22 else 14;
        if (info.queryCount == 2 and mode == .query_failure) {
            out.* = 0xdead;
            return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        return vk.VK_SUCCESS;
    }
    fn pool(_: vk.VkDevice, info: *const vk.VkCommandPoolCreateInfo, _: ?*const anyopaque, out: *vk.VkCommandPool) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = if (info.queueFamilyIndex == 1) 21 else 15;
        if (info.queueFamilyIndex == 1 and mode == .pool_failure) {
            out.* = 0xdead;
            return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        return vk.VK_SUCCESS;
    }
    fn commands(_: vk.VkDevice, info: *const vk.VkCommandBufferAllocateInfo, out: [*]vk.VkCommandBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
        if (info.commandPool == 21 and mode == .allocation_failure) {
            out[0] = @ptrFromInt(0xdead0);
            return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        for (0..info.commandBufferCount) |i| out[i] = @ptrFromInt(0x1000 + i * 16);
        return vk.VK_SUCCESS;
    }
    fn destroy(_: vk.VkDevice, handle: u64, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
        if (handle == 0xdead) invalid_destroys += 1;
    }
    fn destroyPool(device: vk.VkDevice, handle: vk.VkCommandPool, allocator: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
        pool_destroys += 1;
        destroy(device, handle, allocator);
    }
    fn destroyQuery(device: vk.VkDevice, handle: vk.VkQueryPool, allocator: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
        query_destroys += 1;
        destroy(device, handle, allocator);
    }
    fn idle(_: vk.VkDevice) callconv(vk.VKAPI_CALL) vk.VkResult {
        return vk.VK_SUCCESS;
    }

    fn run(selected: Mode, transfer: ?u32, ts_bits: u32) !Context {
        mode = selected;
        invalid_destroys = 0;
        pool_destroys = 0;
        query_destroys = 0;
        var dev: vk.DeviceDispatch = undefined;
        dev.createPipelineLayout = layout;
        dev.createPipelineCache = cache;
        dev.createSemaphore = semaphore;
        dev.createQueryPool = query;
        dev.createCommandPool = pool;
        dev.allocateCommandBuffers = commands;
        dev.destroyCommandPool = destroyPool;
        dev.destroyQueryPool = destroyQuery;
        dev.destroySemaphore = destroy;
        dev.destroyPipelineCache = destroy;
        dev.destroyPipelineLayout = destroy;
        dev.deviceWaitIdle = idle;
        var ctx = Context{
            .a = std.testing.allocator,
            .loader = undefined,
            .instance = @ptrFromInt(1),
            .inst = undefined,
            .phys = @ptrFromInt(1),
            .device = @ptrFromInt(1),
            .dev = dev,
            .compute_queue = @ptrFromInt(1),
            .caps = .{ .max_alloc_bytes = 1 },
        };
        try std.testing.expectError(error.AllocFailed, Methods.initResources(&ctx, dev, ctx.device, 0, transfer, ts_bits));
        return ctx;
    }
};

test "FX120 failed optional Vulkan creation leaves no failed handles owned by cleanup" {
    for ([_]InitTest.Mode{ .pool_failure, .query_failure }) |mode| {
        var ctx = try InitTest.run(mode, 1, 32);
        const retained_pool = ctx.transfer_pool;
        const retained_query = ctx.transfer_query_pool;
        const retained_command = ctx.transfer_cmd;
        ctx.destroyOwnedResources();
        try std.testing.expectEqual(@as(usize, 0), InitTest.invalid_destroys);
        try std.testing.expectEqual(@as(u64, if (mode == .pool_failure) 0 else 21), retained_pool);
        try std.testing.expectEqual(@as(u64, if (mode == .query_failure) 0 else 22), retained_query);
        try std.testing.expectEqual(mode != .pool_failure, retained_command != null);
    }
}

test "FX120 failed transfer command allocation releases its new pool immediately" {
    var ctx = try InitTest.run(.allocation_failure, 1, 32);
    const immediate_destroys = InitTest.pool_destroys;
    const retained_pool = ctx.transfer_pool;
    const retained_command = ctx.transfer_cmd;
    ctx.destroyOwnedResources();
    try std.testing.expectEqual(@as(usize, 1), immediate_destroys);
    try std.testing.expectEqual(@as(u64, 0), retained_pool);
    try std.testing.expect(retained_command == null);
    try std.testing.expectEqual(@as(usize, 2), InitTest.pool_destroys);
    try std.testing.expectEqual(@as(usize, 0), InitTest.invalid_destroys);
}

test "FX120 successful optional resource initialization retains exact handles and cleanup counts" {
    for ([_]struct { transfer: ?u32, bits: u32 }{ .{ .transfer = null, .bits = 0 }, .{ .transfer = 1, .bits = 0 }, .{ .transfer = 1, .bits = 32 } }) |c| {
        var ctx = try InitTest.run(.success, c.transfer, c.bits);
        try std.testing.expectEqual(@as(u64, 11), ctx.pipeline_layout);
        try std.testing.expectEqual(@as(u64, 12), ctx.pipeline_cache);
        try std.testing.expectEqual(@as(u64, 13), ctx.timeline_sem);
        try std.testing.expectEqual(@as(u64, 14), ctx.query_pool);
        try std.testing.expectEqual(@as(u64, 15), ctx.cmd_pool);
        try std.testing.expectEqual(@as(u64, if (c.transfer != null) 21 else 0), ctx.transfer_pool);
        try std.testing.expectEqual(@as(u64, if (c.bits > 0) 22 else 0), ctx.transfer_query_pool);
        if (c.transfer != null) try std.testing.expectEqual(@as(usize, 0x1000), @intFromPtr(ctx.transfer_cmd.?));
        ctx.destroyOwnedResources();
        try std.testing.expectEqual(@as(usize, if (c.transfer != null) 2 else 1), InitTest.pool_destroys);
        try std.testing.expectEqual(@as(usize, if (c.bits > 0) 2 else 1), InitTest.query_destroys);
        try std.testing.expectEqual(@as(usize, 0), InitTest.invalid_destroys);
    }
}

pub const Methods = struct {
    pub fn initResources(
        ctx: *Context,
        dev: vk.DeviceDispatch,
        device: vk.VkDevice,
        compute_family: u32,
        dedicated_transfer: ?u32,
        transfer_ts_bits: u32,
    ) Error!void {
        // Single global 128-byte push-constant compute pipeline layout with zero descriptor sets.
        const pc_range = vk.VkPushConstantRange{
            .stageFlags = vk.VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = @sizeOf(PushSlots),
        };
        const layout_ci = vk.VkPipelineLayoutCreateInfo{
            .setLayoutCount = 0,
            .pSetLayouts = null,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = @ptrCast(&pc_range),
        };
        if (dev.createPipelineLayout(device, &layout_ci, null, &ctx.pipeline_layout) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }

        const cache_ci = vk.VkPipelineCacheCreateInfo{};
        if (dev.createPipelineCache(device, &cache_ci, null, &ctx.pipeline_cache) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }

        const sem_type = vk.VkSemaphoreTypeCreateInfo{
            .semaphoreType = vk.VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0,
        };
        const sem_ci = vk.VkSemaphoreCreateInfo{
            .pNext = &sem_type,
        };
        if (dev.createSemaphore(device, &sem_ci, null, &ctx.timeline_sem) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }

        const qp_ci = vk.VkQueryPoolCreateInfo{
            .queryType = vk.VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = max_timestamp_queries,
        };
        if (dev.createQueryPool(device, &qp_ci, null, &ctx.query_pool) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }
        if (ctx.has_host_query_reset) {
            dev.resetQueryPool.?(device, ctx.query_pool, 0, max_timestamp_queries);
        } else {
            ctx.queries_need_cmd_reset = true;
        }

        const pool_ci = vk.VkCommandPoolCreateInfo{
            .flags = vk.VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = compute_family,
        };
        if (dev.createCommandPool(device, &pool_ci, null, &ctx.cmd_pool) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }
        const alloc_ci = vk.VkCommandBufferAllocateInfo{
            .commandPool = ctx.cmd_pool,
            .level = vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = max_cmd_buffers,
        };
        if (dev.allocateCommandBuffers(device, &alloc_ci, &ctx.cmd_buffers) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }

        if (dedicated_transfer) |tf| {
            const tpool_ci = vk.VkCommandPoolCreateInfo{
                .flags = vk.VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                .queueFamilyIndex = tf,
            };
            var transfer_pool: vk.VkCommandPool = vk.VK_NULL_HANDLE;
            if (dev.createCommandPool(device, &tpool_ci, null, &transfer_pool) == vk.VK_SUCCESS) {
                var tcb: [1]vk.VkCommandBuffer = undefined;
                const talloc_ci = vk.VkCommandBufferAllocateInfo{
                    .commandPool = transfer_pool,
                    .level = vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    .commandBufferCount = 1,
                };
                if (dev.allocateCommandBuffers(device, &talloc_ci, &tcb) == vk.VK_SUCCESS) {
                    ctx.transfer_pool = transfer_pool;
                    ctx.transfer_cmd = tcb[0];
                } else {
                    dev.destroyCommandPool(device, transfer_pool, null);
                }
            }
            if (transfer_ts_bits > 0) {
                const tqp_ci = vk.VkQueryPoolCreateInfo{
                    .queryType = vk.VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = 2,
                };
                var transfer_query_pool: vk.VkQueryPool = vk.VK_NULL_HANDLE;
                if (dev.createQueryPool(device, &tqp_ci, null, &transfer_query_pool) == vk.VK_SUCCESS) {
                    ctx.transfer_query_pool = transfer_query_pool;
                }
            }
        }

        ctx.constants_buf = try ctx.allocHostBuffer(constants_ring_bytes);
        const stg_size: usize = if (ctx.caps.is_uma) 8 * 1024 * 1024 else staging_bytes;
        ctx.staging_buf = ctx.allocHostBuffer(stg_size) catch (ctx.allocHostBuffer(8 * 1024 * 1024) catch null);

        try ctx.primeCommandPool();
    }
};
