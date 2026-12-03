//! gpu implementation.
const std = @import("std");
const vk = @import("vk.zig");
pub const Error = error{
    NoVulkanLoader,
    NoVulkanDevice,
    InitFailed,
    AllocFailed,
    MapFailed,
    ShaderFailed,
    PipelineFailed,
    SubmitFailed,
    GpuTimeout,
    Unsupported,
};

pub const Buffer = struct {
    handle: vk.VkBuffer = vk.VK_NULL_HANDLE,
    memory: vk.VkDeviceMemory = vk.VK_NULL_HANDLE,
    gpu_addr: u64 = 0,
    ptr: ?[*]u8 = null,
    len: usize = 0,
    host_visible: bool = false,
    device_local: bool = false,
    coherent: bool = false,
    host_cached: bool = false,
    external_host: bool = false,
    pub fn slice(self: Buffer, comptime T: type, count: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(self.ptr.?)))[0..count];
    }
    pub fn view(self: Buffer, offset: usize) BufferRef {
        return .{
            .gpu_addr = self.gpu_addr + offset,
            .ptr = if (self.ptr) |p| p + offset else null,
        };
    }
};

pub const BufferRef = struct {
    gpu_addr: u64 = 0,
    ptr: ?[*]u8 = null,
    pub fn at(self: BufferRef, byte_offset: usize) BufferRef {
        return .{
            .gpu_addr = self.gpu_addr + byte_offset,
            .ptr = if (self.ptr) |p| p + byte_offset else null,
        };
    }
};

pub const SparseBuffer = struct {
    buffer: Buffer,
    alignment: u64,
    memory_types: u32,
};

pub const Pipeline = struct {
    handle: vk.VkPipeline = vk.VK_NULL_HANDLE,
    name: [32]u8 = @splat(0),
    wave32: bool = false,
};

pub const PushSlots = extern struct {
    addrs: [16]u64 = @splat(0),
};

pub const Stats = struct {
    command_buffers: u32 = 0,
    dispatches: u32 = 0,
    barriers: u32 = 0,
};

pub const DeviceCaps = struct {
    name: [256]u8 = @splat(0),
    name_len: usize = 0,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    api_version: u32 = 0,
    driver_version: u32 = 0,
    is_uma: bool = false,
    has_rebar: bool = false,
    has_ext_host_mem: bool = false,
    has_ext_mem_win32: bool = false,
    has_wmma_fp16_f32: bool = false,
    has_wmma_fp16_f16: bool = false,
    has_wmma_bf16_f32: bool = false,
    has_wmma_i8_i32: bool = false,
    has_bf16: bool = false,
    has_sparse_buffers: bool = false,
    has_subgroup_size_ctrl: bool = false,
    has_exec_props: bool = false,
    has_ray_query: bool = false,
    has_atomic_float32_add: bool = false,
    has_video_decode_h264: bool = false,
    has_video_decode_h265: bool = false,
    has_video_decode_av1: bool = false,
    has_video_encode_h264: bool = false,
    has_video_encode_h265: bool = false,
    has_video_encode_av1: bool = false,
    subgroup_size: u32 = 32,
    min_subgroup_size: u32 = 32,
    max_subgroup_size: u32 = 64,
    device_local_bytes: u64 = 0,
    host_visible_local_bytes: u64 = 0,
    host_cached_bytes: u64 = 0,
    max_alloc_bytes: u64 = 0,
    timestamp_period_ns: f32 = 1.0,
    compute_family: u32 = 0,
    compute_queue_count: u32 = 1,
    transfer_family: ?u32 = null,
    video_decode_family: ?u32 = null,
    video_decode_queue_count: u32 = 0,
    video_encode_family: ?u32 = null,
    video_encode_queue_count: u32 = 0,
    min_host_ptr_align: u64 = 4096,
};

pub const amd_vendor_id: u32 = 0x1002;

pub fn cStrEql(buf: []const u8, target: []const u8) bool {
    const s = std.mem.sliceTo(buf, 0);
    return std.mem.eql(u8, s, target);
}

pub fn hasExtension(exts: []const vk.VkExtensionProperties, name: []const u8) bool {
    for (exts) |*e| {
        if (cStrEql(&e.extensionName, name)) return true;
    }
    return false;
}

pub fn chainPNext(head: *?*anyopaque, node: anytype) void {
    node.pNext = head.*;
    head.* = @ptrCast(node);
}

pub fn deviceLocalHeapBytes(mp: *const vk.VkPhysicalDeviceMemoryProperties) u64 {
    var total: u64 = 0;
    for (0..mp.memoryHeapCount) |i| {
        if ((mp.memoryHeaps[i].flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            total += mp.memoryHeaps[i].size;
        }
    }
    return total;
}

pub const Context = struct {
    pub const max_cmd_buffers = 32;
    pub const constants_ring_bytes = 2 * 1024 * 1024;
    pub const staging_bytes = 32 * 1024 * 1024;
    pub const max_timestamp_queries = 256;
    pub const default_buffer_usage: vk.VkBufferUsageFlags =
        vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        vk.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    a: std.mem.Allocator,
    loader: vk.Loader,
    instance: vk.VkInstance,
    inst: vk.InstanceDispatch,
    phys: vk.VkPhysicalDevice,
    device: vk.VkDevice,
    dev: vk.DeviceDispatch,
    compute_queue: vk.VkQueue,
    transfer_queue: ?vk.VkQueue = null,
    cmd_pool: vk.VkCommandPool = vk.VK_NULL_HANDLE,
    cmd_buffers: [max_cmd_buffers]vk.VkCommandBuffer = undefined,
    cmd_used: usize = 0,
    transfer_pool: vk.VkCommandPool = vk.VK_NULL_HANDLE,
    transfer_cmd: ?vk.VkCommandBuffer = null,
    pipeline_layout: vk.VkPipelineLayout = vk.VK_NULL_HANDLE,
    pipeline_cache: vk.VkPipelineCache = vk.VK_NULL_HANDLE,
    pipeline_cache_path: ?[]u8 = null,
    capture_isa: bool = true,
    timeline_sem: vk.VkSemaphore = vk.VK_NULL_HANDLE,
    tick: u64 = 0,
    waited_tick: u64 = 0,
    sparse_tick: u64 = 0,
    query_pool: vk.VkQueryPool = vk.VK_NULL_HANDLE,
    transfer_query_pool: vk.VkQueryPool = vk.VK_NULL_HANDLE,
    queries_dirty: bool = false,
    queries_need_cmd_reset: bool = false,
    constants_buf: Buffer = .{},
    constants_bump: usize = 0,
    staging_buf: ?Buffer = null,
    mem_props: vk.VkPhysicalDeviceMemoryProperties = .{},
    non_coherent_atom_size: u64 = 64,
    has_sync2: bool = false,
    has_host_query_reset: bool = false,
    has_full_subgroups: bool = false,
    caps: DeviceCaps = .{},
    stats: Stats = .{},
    pub const init = @import("gpu_context_init.zig").init;
    // Prime and reset the compute command pool during init so driver-internal pool/channel
    // state is initialized before Model.init and the first vkCmdDispatch.
    pub const primeCommandPool = @import("gpu_context_lifecycle.zig").primeCommandPool;
    pub const destroyOwnedResources = @import("gpu_context_lifecycle.zig").destroyOwnedResources;
    pub const deinit = @import("gpu_context_lifecycle.zig").deinit;
    pub const deviceName = @import("gpu_context_lifecycle.zig").deviceName;
    pub const findMemoryType = @import("gpu_context_lifecycle.zig").findMemoryType;
    pub const allocBufferWithMem = @import("gpu_context_buffers.zig").allocBufferWithMem;
    pub const allocBufferWithMemMask = @import("gpu_context_buffers.zig").allocBufferWithMemMask;
    pub const allocHostBuffer = @import("gpu_context_buffers.zig").allocHostBuffer;
    pub const allocSparseBuffer = @import("gpu_context_buffers.zig").allocSparseBuffer;
    pub const allocSparseBacking = @import("gpu_context_buffers.zig").allocSparseBacking;
    pub const bindSparseBuffers = @import("gpu_context_buffers.zig").bindSparseBuffers;
    pub const allocDeviceBuffer = @import("gpu_context_buffers.zig").allocDeviceBuffer;
    pub const allocBuffer = @import("gpu_context_buffers.zig").allocBuffer;
    pub const tryImportHostHandle = @import("gpu_context_external.zig").tryImportHostHandle;
    pub const tryAllocExternalHost = @import("gpu_context_external.zig").tryAllocExternalHost;
    // Zero-copy host pointer import without silent fallback copy.
    pub const tryAllocBufferNoCopy = @import("gpu_context_external.zig").tryAllocBufferNoCopy;
    // Zero-copy host pointer import restricted to DEVICE_LOCAL memory types.
    pub const tryAllocBufferNoCopyDeviceLocal = @import("gpu_context_external.zig").tryAllocBufferNoCopyDeviceLocal;
    pub const allocBufferNoCopy = @import("gpu_context_external.zig").allocBufferNoCopy;
    // Allocate device-local buffer exportable as an opaque Win32 NT HANDLE for GPU<->NPU/VCN zero-copy interop.
    pub const allocExportableWin32Buffer = @import("gpu_context_external.zig").allocExportableWin32Buffer;
    pub const exportWin32NtHandle = @import("gpu_context_external.zig").exportWin32NtHandle;
    pub const flushMapped = @import("gpu_context_external.zig").flushMapped;
    pub const invalidateMapped = @import("gpu_context_external.zig").invalidateMapped;
    pub const upload = @import("gpu_context_transfer.zig").upload;
    pub const copyFromHostStaging = @import("gpu_context_transfer.zig").copyFromHostStaging;
    pub const download = @import("gpu_context_transfer.zig").download;
    pub const freeBuffer = @import("gpu_context_transfer.zig").freeBuffer;
    pub const loadPipelineCacheFile = @import("gpu_context_pipeline.zig").loadPipelineCacheFile;
    pub const savePipelineCacheFile = @import("gpu_context_pipeline.zig").savePipelineCacheFile;
    pub const createPipeline = @import("gpu_context_pipeline.zig").createPipeline;
    pub const destroyPipeline = @import("gpu_context_pipeline.zig").destroyPipeline;
    pub const parseIsaWavefrontSize = @import("gpu_context_pipeline.zig").parseIsaWavefrontSize;
    pub const dumpPipelineIsa = @import("gpu_context_pipeline.zig").dumpPipelineIsa;
    pub const beginCommandBuffer = @import("gpu_context_transfer.zig").beginCommandBuffer;
    pub const waitIdle = @import("gpu_context_transfer.zig").waitIdle;
    pub const recordTimestamp = @import("gpu_context_transfer.zig").recordTimestamp;
    pub const convertTicksToNs = @import("gpu_context_transfer.zig").convertTicksToNs;
    pub const readTimestampNs = @import("gpu_context_transfer.zig").readTimestampNs;
    pub const dmaCopyBenchNs = @import("gpu_context_transfer.zig").dmaCopyBenchNs;
};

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
    pub const setPipeline = @import("gpu_encoder_commands.zig").setPipeline;
    pub const setBuffer = @import("gpu_encoder_commands.zig").setBuffer;
    pub const setRef = @import("gpu_encoder_commands.zig").setRef;
    pub const setAddr = @import("gpu_encoder_commands.zig").setAddr;
    pub const setU64 = @import("gpu_encoder_commands.zig").setU64;
    pub const setU32Pair = @import("gpu_encoder_commands.zig").setU32Pair;
    pub const setF32Pair = @import("gpu_encoder_commands.zig").setF32Pair;
    pub const setF32U32 = @import("gpu_encoder_commands.zig").setF32U32;
    pub const setValue = @import("gpu_encoder_commands.zig").setValue;
    pub const dispatchGroups = @import("gpu_encoder_commands.zig").dispatchGroups;
    pub const dispatchIndirect = @import("gpu_encoder_commands.zig").dispatchIndirect;
    pub const barrier = @import("gpu_encoder_commands.zig").barrier;
    pub const indirectBarrier = @import("gpu_encoder_commands.zig").indirectBarrier;
    pub const writeTimestamp = @import("gpu_encoder_commands.zig").writeTimestamp;
    pub const end = @import("gpu_encoder_commands.zig").end;
};
