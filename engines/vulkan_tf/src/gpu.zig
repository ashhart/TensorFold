pub const std = @import("std");
pub const builtin = @import("builtin");
pub const os = @import("os.zig");
pub const vk = @import("vk.zig");
const memory_status = @import("memory_status.zig");

pub const Error = error{
    NoVulkanLoader,
    NoVulkanDevice,
    InitFailed,
    AllocFailed,
    OutOfDeviceMemory,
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
    alloc_bytes: usize = 0,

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
    has_memory_budget: bool = false,
    has_ext_mem_win32: bool = false,
    has_wmma_fp16_f32: bool = false,
    has_wmma_fp16_f16: bool = false,
    has_wmma_bf16_f32: bool = false,
    has_wmma_i8_i32: bool = false,
    has_bf16: bool = false,
    has_sparse_buffers: bool = false,
    has_subgroup_size_ctrl: bool = false,
    has_compute_subgroup_arithmetic: bool = false,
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

pub fn supportsComputeSubgroupArithmetic(stages: vk.VkShaderStageFlags, ops: vk.VkSubgroupFeatureFlags) bool {
    const need_stage = vk.VK_SHADER_STAGE_COMPUTE_BIT;
    const need_ops = vk.VK_SUBGROUP_FEATURE_BASIC_BIT | vk.VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    return (stages & need_stage) == need_stage and (ops & need_ops) == need_ops;
}

fn cStrEql(buf: []const u8, target: []const u8) bool {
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
    for (mp.memoryHeaps[0..@min(mp.memoryHeapCount, mp.memoryHeaps.len)]) |heap| {
        if ((heap.flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) total +|= heap.size;
    }
    return total;
}

pub const HostHeapBytes = struct { visible_local: u64 = 0, cached: u64 = 0 };

/// Largest heaps behind host-visible device-local and host-cached types, read only within the filled arrays.
pub fn hostHeapBytes(mp: *const vk.VkPhysicalDeviceMemoryProperties) HostHeapBytes {
    var out: HostHeapBytes = .{};
    const heap_count = @min(mp.memoryHeapCount, mp.memoryHeaps.len);
    for (mp.memoryTypes[0..@min(mp.memoryTypeCount, mp.memoryTypes.len)]) |mt| {
        if (mt.heapIndex >= heap_count) continue;
        const h_size = mp.memoryHeaps[mt.heapIndex].size;
        const is_dl = (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        const is_hv = (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        const is_hc = (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        if (is_dl and is_hv and h_size > out.visible_local) out.visible_local = h_size;
        if (is_hv and is_hc and h_size > out.cached) out.cached = h_size;
    }
    return out;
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
    uncertain_submission: bool = false,
    sparse_tick: u64 = 0,
    query_pool: vk.VkQueryPool = vk.VK_NULL_HANDLE,
    transfer_query_pool: vk.VkQueryPool = vk.VK_NULL_HANDLE,
    queries_dirty: bool = false,
    queries_need_cmd_reset: bool = false,
    constants_buf: Buffer = .{},
    constants_bump: usize = 0,
    staging_buf: ?Buffer = null,
    dma_buffers: std.ArrayList(@import("gpu_dma_lifetime.zig").Retained) = .empty,
    mem_props: vk.VkPhysicalDeviceMemoryProperties = .{},
    device_bytes_allocated: u64 = 0,
    non_coherent_atom_size: u64 = 64,
    has_sync2: bool = false,
    has_host_query_reset: bool = false,
    has_full_subgroups: bool = false,
    caps: DeviceCaps = .{},
    stats: Stats = .{},
    last_memory_failure: ?memory_status.Failure = null,
    requested_context: u32 = 0,

    pub const freeDeviceBytes = @import("device_memory.zig").freeDeviceBytes;
    pub const noteMemoryFailure = @import("device_memory.zig").noteMemoryFailure;
    pub const recordMemoryFailure = @import("device_memory.zig").recordMemoryFailure;
    pub const requireDeviceMemory = @import("device_memory.zig").requireDeviceMemory;

    pub const init = @import("gpu_init.zig").Methods.init;

    pub const initResources = @import("gpu_init_resources.zig").Methods.initResources;

    pub fn destroyOwnedResources(self: *Context) void {
        _ = self.releaseOwnedResources();
    }

    fn releaseOwnedResources(self: *Context) bool {
        if (self.dev.deviceWaitIdle(self.device) != vk.VK_SUCCESS) return false;
        self.waited_tick = self.tick;
        self.uncertain_submission = false;
        @import("gpu_dma_lifetime.zig").collect(self);
        self.dma_buffers.deinit(self.a);
        self.dma_buffers = .empty;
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
        return true;
    }

    pub fn deinit(self: *Context) void {
        if (!self.releaseOwnedResources()) return;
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

    pub const findMemoryType = @import("gpu_memory.zig").Methods.findMemoryType;

    pub const allocBufferWithMem = @import("gpu_memory.zig").Methods.allocBufferWithMem;

    pub const allocBufferWithMemMask = @import("gpu_memory.zig").Methods.allocBufferWithMemMask;

    pub const allocHostBuffer = @import("gpu_memory.zig").Methods.allocHostBuffer;

    pub const allocSparseBuffer = @import("gpu_memory.zig").Methods.allocSparseBuffer;

    pub const allocSparseBacking = @import("gpu_memory.zig").Methods.allocSparseBacking;

    pub const bindSparseBuffers = @import("gpu_memory.zig").Methods.bindSparseBuffers;

    pub const allocDeviceBuffer = @import("gpu_memory.zig").Methods.allocDeviceBuffer;

    /// A copy's operands outlive a submit that may have run: reserve before queue work, record after it.
    pub const reserveTransfer = @import("gpu_dma_lifetime.zig").reserve;

    pub const transferSubmitted = @import("gpu_dma_lifetime.zig").submitted;

    pub const allocBuffer = @import("gpu_memory.zig").Methods.allocBuffer;

    pub const tryImportHostHandle = @import("gpu_host_memory.zig").Methods.tryImportHostHandle;

    pub const tryAllocExternalHost = @import("gpu_host_memory.zig").Methods.tryAllocExternalHost;

    // Zero-copy host pointer import without silent fallback copy.
    pub const tryAllocBufferNoCopy = @import("gpu_host_memory.zig").Methods.tryAllocBufferNoCopy;

    // Zero-copy host pointer import restricted to DEVICE_LOCAL memory types.
    pub const tryAllocBufferNoCopyDeviceLocal = @import("gpu_host_memory.zig").Methods.tryAllocBufferNoCopyDeviceLocal;

    pub const allocBufferNoCopy = @import("gpu_host_memory.zig").Methods.allocBufferNoCopy;

    // Allocate device-local buffer exportable as an opaque Win32 NT HANDLE for GPU<->NPU/VCN zero-copy interop.
    pub const allocExportableWin32Buffer = @import("gpu_host_memory.zig").Methods.allocExportableWin32Buffer;

    pub const exportWin32NtHandle = @import("gpu_host_memory.zig").Methods.exportWin32NtHandle;

    pub const flushMapped = @import("gpu_memory.zig").Methods.flushMapped;

    pub const invalidateMapped = @import("gpu_memory.zig").Methods.invalidateMapped;

    pub const upload = @import("gpu_memory.zig").Methods.upload;

    pub const copyFromHostStaging = @import("gpu_memory.zig").Methods.copyFromHostStaging;

    pub const copyFromHostStagingAsync = @import("gpu_memory.zig").Methods.copyFromHostStagingAsync;

    pub const download = @import("gpu_memory.zig").Methods.download;

    pub const freeBuffer = @import("gpu_memory.zig").Methods.freeBuffer;

    pub const loadPipelineCacheFile = @import("gpu_pipeline.zig").Methods.loadPipelineCacheFile;

    pub const savePipelineCacheFile = @import("gpu_pipeline.zig").Methods.savePipelineCacheFile;

    pub const createPipeline = @import("gpu_pipeline.zig").Methods.createPipeline;

    pub const destroyPipeline = @import("gpu_pipeline.zig").Methods.destroyPipeline;

    pub const parseIsaWavefrontSize = @import("gpu_pipeline.zig").Methods.parseIsaWavefrontSize;

    pub const dumpPipelineIsa = @import("gpu_pipeline.zig").Methods.dumpPipelineIsa;

    pub const beginCommandBuffer = @import("gpu_context_commands.zig").Methods.beginCommandBuffer;

    pub const primeCommandPool = @import("gpu_context_commands.zig").Methods.primeCommandPool;

    pub const waitIdle = @import("gpu_context_commands.zig").Methods.waitIdle;

    pub const waitTick = @import("gpu_context_commands.zig").Methods.waitTick;

    pub const recordTimestamp = @import("gpu_context_commands.zig").Methods.recordTimestamp;

    pub const convertTicksToNs = @import("gpu_context_commands.zig").Methods.convertTicksToNs;

    pub const readTimestampNs = @import("gpu_context_commands.zig").Methods.readTimestampNs;

    pub const dmaCopyBenchNs = @import("gpu_context_commands.zig").Methods.dmaCopyBenchNs;
};

pub const CommandBuffer = @import("gpu_commands.zig").CommandBuffer;

pub const Encoder = @import("gpu_commands.zig").Encoder;

test {
    _ = @import("gpu_test.zig");
    _ = @import("gpu_prime_test.zig");
}

test "memory heap and type scans stay inside the arrays whatever counts the driver reports" {
    var mp = vk.VkPhysicalDeviceMemoryProperties{};
    mp.memoryHeapCount = vk.VK_MAX_MEMORY_HEAPS + 1;
    mp.memoryTypeCount = vk.VK_MAX_MEMORY_TYPES + 1;
    mp.memoryHeaps[0] = .{ .size = std.math.maxInt(u64), .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    mp.memoryHeaps[1] = .{ .size = 1 << 30, .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u64)), deviceLocalHeapBytes(&mp));
    const hv = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    mp.memoryTypes[0] = .{ .propertyFlags = hv | vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, .heapIndex = vk.VK_MAX_MEMORY_HEAPS };
    mp.memoryTypes[1] = .{ .propertyFlags = hv | vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, .heapIndex = 1 };
    try std.testing.expectEqual(HostHeapBytes{ .visible_local = 1 << 30 }, hostHeapBytes(&mp));
    mp.memoryHeapCount = 2;
    mp.memoryTypeCount = 2;
    mp.memoryHeaps[0].size = 1 << 34;
    try std.testing.expectEqual(@as(u64, (1 << 34) + (1 << 30)), deviceLocalHeapBytes(&mp));
    mp.memoryTypes[0].heapIndex = 0;
    try std.testing.expectEqual(HostHeapBytes{ .visible_local = 1 << 30, .cached = 1 << 34 }, hostHeapBytes(&mp));
}
