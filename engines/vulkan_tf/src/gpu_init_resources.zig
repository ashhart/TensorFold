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
            if (dev.createCommandPool(device, &tpool_ci, null, &ctx.transfer_pool) == vk.VK_SUCCESS) {
                var tcb: [1]vk.VkCommandBuffer = undefined;
                const talloc_ci = vk.VkCommandBufferAllocateInfo{
                    .commandPool = ctx.transfer_pool,
                    .level = vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    .commandBufferCount = 1,
                };
                if (dev.allocateCommandBuffers(device, &talloc_ci, &tcb) == vk.VK_SUCCESS) {
                    ctx.transfer_cmd = tcb[0];
                }
            }
            if (transfer_ts_bits > 0) {
                const tqp_ci = vk.VkQueryPoolCreateInfo{
                    .queryType = vk.VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = 2,
                };
                _ = dev.createQueryPool(device, &tqp_ci, null, &ctx.transfer_query_pool);
            }
        }

        ctx.constants_buf = try ctx.allocHostBuffer(constants_ring_bytes);
        const stg_size: usize = if (ctx.caps.is_uma) 8 * 1024 * 1024 else staging_bytes;
        ctx.staging_buf = ctx.allocHostBuffer(stg_size) catch (ctx.allocHostBuffer(8 * 1024 * 1024) catch null);

        try ctx.primeCommandPool();
    }
};
