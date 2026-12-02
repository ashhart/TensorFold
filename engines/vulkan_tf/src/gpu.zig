const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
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

const amd_vendor_id: u32 = 0x1002;

fn cStrEql(buf: []const u8, target: []const u8) bool {
    const s = std.mem.sliceTo(buf, 0);
    return std.mem.eql(u8, s, target);
}

fn hasExtension(exts: []const vk.VkExtensionProperties, name: []const u8) bool {
    for (exts) |*e| {
        if (cStrEql(&e.extensionName, name)) return true;
    }
    return false;
}

fn chainPNext(head: *?*anyopaque, node: anytype) void {
    node.pNext = head.*;
    head.* = @ptrCast(node);
}

fn deviceLocalHeapBytes(mp: *const vk.VkPhysicalDeviceMemoryProperties) u64 {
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

    pub fn init(a: std.mem.Allocator, device_index: ?u32) Error!Context {
        const loader = vk.Loader.open() orelse return error.NoVulkanLoader;
        errdefer if (comptime builtin.os.tag != .windows) loader.close();

        var loader_api: u32 = vk.VK_API_VERSION_1_2;
        if (loader.enumerateInstanceVersion) |enum_ver| {
            var v: u32 = 0;
            if (enum_ver(&v) == vk.VK_SUCCESS) {
                loader_api = v;
            }
        }
        if (loader_api < vk.VK_API_VERSION_1_2) return error.Unsupported;
        const req_api = @min(loader_api & ~@as(u32, 0xFFF), vk.VK_API_VERSION_1_4);

        const app_info = vk.VkApplicationInfo{
            .pApplicationName = "vulkan_tf",
            .applicationVersion = vk.makeApiVersion(0, 1, 0, 0),
            .pEngineName = "TensorFold",
            .engineVersion = vk.makeApiVersion(0, 1, 0, 0),
            .apiVersion = req_api,
        };
        const inst_ci = vk.VkInstanceCreateInfo{
            .pApplicationInfo = &app_info,
        };
        var instance: vk.VkInstance = undefined;
        if (loader.createInstance(&inst_ci, null, &instance) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }
        const inst = vk.InstanceDispatch.load(loader.getInstanceProcAddr, instance) orelse {
            return error.InitFailed;
        };
        errdefer inst.destroyInstance(instance, null);

        var phys_count: u32 = 0;
        if (inst.enumeratePhysicalDevices(instance, &phys_count, null) != vk.VK_SUCCESS or phys_count == 0) {
            return error.NoVulkanDevice;
        }
        const phys_list = a.alloc(vk.VkPhysicalDevice, phys_count) catch return error.InitFailed;
        defer a.free(phys_list);
        if (inst.enumeratePhysicalDevices(instance, &phys_count, phys_list.ptr) != vk.VK_SUCCESS or phys_count == 0) {
            return error.NoVulkanDevice;
        }

        // Select physical device: explicit index or prefer AMD GPU with largest device-local pool.
        var chosen_phys: ?vk.VkPhysicalDevice = null;
        if (device_index) |idx| {
            if (idx >= phys_count) return error.NoVulkanDevice;
            var props: vk.VkPhysicalDeviceProperties = .{};
            inst.getPhysicalDeviceProperties(phys_list[idx], &props);
            if (props.apiVersion < vk.VK_API_VERSION_1_2) return error.Unsupported;
            chosen_phys = phys_list[idx];
        } else {
            var best_score: i64 = -1;
            for (phys_list[0..phys_count]) |pd| {
                var props: vk.VkPhysicalDeviceProperties = .{};
                inst.getPhysicalDeviceProperties(pd, &props);
                if (props.apiVersion < vk.VK_API_VERSION_1_2) continue;

                var mp: vk.VkPhysicalDeviceMemoryProperties = .{};
                inst.getPhysicalDeviceMemoryProperties(pd, &mp);
                const vram_mb: i64 = @intCast(deviceLocalHeapBytes(&mp) >> 20);

                var score: i64 = vram_mb;
                if (props.vendorID == amd_vendor_id) score += 1_000_000_000;
                if (props.deviceType == vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU or
                    props.deviceType == vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
                {
                    score += 100_000_000;
                }
                if (score > best_score) {
                    best_score = score;
                    chosen_phys = pd;
                }
            }
        }
        const phys = chosen_phys orelse return error.NoVulkanDevice;

        var base_props: vk.VkPhysicalDeviceProperties = .{};
        inst.getPhysicalDeviceProperties(phys, &base_props);
        const dev_api = base_props.apiVersion;
        const is_vk13 = dev_api >= vk.VK_API_VERSION_1_3;

        var ext_count: u32 = 0;
        _ = inst.enumerateDeviceExtensionProperties(phys, null, &ext_count, null);
        const exts = a.alloc(vk.VkExtensionProperties, ext_count) catch return error.InitFailed;
        defer a.free(exts);
        if (ext_count > 0) {
            _ = inst.enumerateDeviceExtensionProperties(phys, null, &ext_count, exts.ptr);
        }

        const ext_sync2 = hasExtension(exts, "VK_KHR_synchronization2");
        const ext_subgrp_ctrl = hasExtension(exts, "VK_EXT_subgroup_size_control");
        const ext_coop_mat = hasExtension(exts, "VK_KHR_cooperative_matrix");
        const ext_bf16 = hasExtension(exts, "VK_KHR_shader_bfloat16");
        const ext_host_mem = hasExtension(exts, "VK_EXT_external_memory_host");
        const ext_mem_win32 = (comptime builtin.os.tag == .windows) and hasExtension(exts, "VK_KHR_external_memory_win32");
        const ext_exec_props = hasExtension(exts, "VK_KHR_pipeline_executable_properties");
        const ext_ray_query = hasExtension(exts, "VK_KHR_ray_query") and
            hasExtension(exts, "VK_KHR_acceleration_structure") and
            hasExtension(exts, "VK_KHR_deferred_host_operations");
        const ext_atomic_float = hasExtension(exts, "VK_EXT_shader_atomic_float");
        const ext_vdec_q = hasExtension(exts, "VK_KHR_video_decode_queue");
        const ext_venc_q = hasExtension(exts, "VK_KHR_video_encode_queue");

        // Query properties2 chain for subgroup, allocation limits, host memory alignment, and WMMA stages.
        var props2 = vk.VkPhysicalDeviceProperties2{};
        var vk11_props = vk.VkPhysicalDeviceVulkan11Properties{};
        var vk12_props = vk.VkPhysicalDeviceVulkan12Properties{};
        var vk13_props = vk.VkPhysicalDeviceVulkan13Properties{};
        var subgrp_props = vk.VkPhysicalDeviceSubgroupSizeControlProperties{};
        var ext_host_props = vk.VkPhysicalDeviceExternalMemoryHostPropertiesEXT{};
        var coop_props = vk.VkPhysicalDeviceCooperativeMatrixPropertiesKHR{};

        chainPNext(&props2.pNext, &vk11_props);
        chainPNext(&props2.pNext, &vk12_props);
        if (is_vk13) {
            chainPNext(&props2.pNext, &vk13_props);
        } else if (ext_subgrp_ctrl) {
            chainPNext(&props2.pNext, &subgrp_props);
        }
        if (ext_host_mem) chainPNext(&props2.pNext, &ext_host_props);
        if (ext_coop_mat) chainPNext(&props2.pNext, &coop_props);
        inst.getPhysicalDeviceProperties2(phys, &props2);

        // Query features2 chain for Vulkan 1.1/1.2/1.3 and extension capabilities.
        var feats2 = vk.VkPhysicalDeviceFeatures2{};
        var vk11_feats = vk.VkPhysicalDeviceVulkan11Features{};
        var vk12_feats = vk.VkPhysicalDeviceVulkan12Features{};
        var vk13_feats = vk.VkPhysicalDeviceVulkan13Features{};
        var sync2_feats = vk.VkPhysicalDeviceSynchronization2Features{};
        var subgrp_feats = vk.VkPhysicalDeviceSubgroupSizeControlFeatures{};
        var coop_feats = vk.VkPhysicalDeviceCooperativeMatrixFeaturesKHR{};
        var bf16_feats = vk.VkPhysicalDeviceShaderBfloat16FeaturesKHR{};
        var exec_feats = vk.VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR{};
        var accel_feats = vk.VkPhysicalDeviceAccelerationStructureFeaturesKHR{};
        var ray_feats = vk.VkPhysicalDeviceRayQueryFeaturesKHR{};
        var atomic_float_feats = vk.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT{};

        chainPNext(&feats2.pNext, &vk11_feats);
        chainPNext(&feats2.pNext, &vk12_feats);
        if (is_vk13) {
            chainPNext(&feats2.pNext, &vk13_feats);
        } else {
            if (ext_sync2) chainPNext(&feats2.pNext, &sync2_feats);
            if (ext_subgrp_ctrl) chainPNext(&feats2.pNext, &subgrp_feats);
        }
        if (ext_coop_mat) chainPNext(&feats2.pNext, &coop_feats);
        if (ext_bf16) chainPNext(&feats2.pNext, &bf16_feats);
        if (ext_exec_props) chainPNext(&feats2.pNext, &exec_feats);
        if (ext_ray_query) {
            chainPNext(&feats2.pNext, &accel_feats);
            chainPNext(&feats2.pNext, &ray_feats);
        }
        if (ext_atomic_float) chainPNext(&feats2.pNext, &atomic_float_feats);
        inst.getPhysicalDeviceFeatures2(phys, &feats2);

        if (vk12_feats.bufferDeviceAddress == vk.VK_FALSE or vk12_feats.timelineSemaphore == vk.VK_FALSE) {
            return error.Unsupported;
        }

        // Populate DeviceCaps from queried properties, memory heaps, and cooperative matrix modes.
        var caps = DeviceCaps{};
        const dev_name = std.mem.sliceTo(&props2.properties.deviceName, 0);
        const name_len = @min(dev_name.len, caps.name.len);
        @memcpy(caps.name[0..name_len], dev_name[0..name_len]);
        caps.name_len = name_len;
        caps.vendor_id = props2.properties.vendorID;
        caps.device_id = props2.properties.deviceID;
        caps.api_version = props2.properties.apiVersion;
        caps.driver_version = props2.properties.driverVersion;
        caps.timestamp_period_ns = if (props2.properties.limits.timestampPeriod > 0.0) props2.properties.limits.timestampPeriod else 1.0;
        caps.subgroup_size = if (vk11_props.subgroupSize > 0) vk11_props.subgroupSize else 32;
        caps.min_subgroup_size = caps.subgroup_size;
        caps.max_subgroup_size = caps.subgroup_size;

        if (is_vk13) {
            if (vk13_feats.subgroupSizeControl != 0 and
                (vk13_props.requiredSubgroupSizeStages & vk.VK_SHADER_STAGE_COMPUTE_BIT) != 0)
            {
                caps.has_subgroup_size_ctrl = true;
                caps.min_subgroup_size = vk13_props.minSubgroupSize;
                caps.max_subgroup_size = vk13_props.maxSubgroupSize;
            }
        } else if (ext_subgrp_ctrl and subgrp_feats.subgroupSizeControl != 0 and
            (subgrp_props.requiredSubgroupSizeStages & vk.VK_SHADER_STAGE_COMPUTE_BIT) != 0)
        {
            caps.has_subgroup_size_ctrl = true;
            caps.min_subgroup_size = subgrp_props.minSubgroupSize;
            caps.max_subgroup_size = subgrp_props.maxSubgroupSize;
        }

        if (ext_host_mem) {
            caps.has_ext_host_mem = true;
            caps.min_host_ptr_align = if (ext_host_props.minImportedHostPointerAlignment > 0)
                ext_host_props.minImportedHostPointerAlignment
            else
                4096;
        }

        if (ext_coop_mat and coop_feats.cooperativeMatrix != 0 and
            (coop_props.cooperativeMatrixSupportedStages & vk.VK_SHADER_STAGE_COMPUTE_BIT) != 0)
        {
            if (inst.getPhysicalDeviceCooperativeMatrixPropertiesKHR) |get_cm| {
                var cm_count: u32 = 0;
                if (get_cm(phys, &cm_count, null) == vk.VK_SUCCESS and cm_count > 0) {
                    if (a.alloc(vk.VkCooperativeMatrixPropertiesKHR, cm_count)) |cm_list| {
                        defer a.free(cm_list);
                        for (cm_list) |*item| item.* = .{};
                        if (get_cm(phys, &cm_count, cm_list.ptr) == vk.VK_SUCCESS) {
                            for (cm_list[0..cm_count]) |cm| {
                                if (cm.scope != vk.VK_SCOPE_SUBGROUP_KHR) continue;
                                if (cm.MSize != 16 or cm.NSize != 16 or cm.KSize != 16) continue;
                                if (cm.AType == vk.VK_COMPONENT_TYPE_FLOAT16_KHR and
                                    cm.BType == vk.VK_COMPONENT_TYPE_FLOAT16_KHR and
                                    cm.CType == vk.VK_COMPONENT_TYPE_FLOAT32_KHR and
                                    cm.ResultType == vk.VK_COMPONENT_TYPE_FLOAT32_KHR)
                                {
                                    caps.has_wmma_fp16_f32 = true;
                                } else if (cm.AType == vk.VK_COMPONENT_TYPE_FLOAT16_KHR and
                                    cm.BType == vk.VK_COMPONENT_TYPE_FLOAT16_KHR and
                                    cm.CType == vk.VK_COMPONENT_TYPE_FLOAT16_KHR and
                                    cm.ResultType == vk.VK_COMPONENT_TYPE_FLOAT16_KHR)
                                {
                                    caps.has_wmma_fp16_f16 = true;
                                } else if (cm.AType == vk.VK_COMPONENT_TYPE_BFLOAT16_KHR and
                                    cm.BType == vk.VK_COMPONENT_TYPE_BFLOAT16_KHR and
                                    cm.CType == vk.VK_COMPONENT_TYPE_FLOAT32_KHR and
                                    cm.ResultType == vk.VK_COMPONENT_TYPE_FLOAT32_KHR and
                                    ext_bf16 and bf16_feats.shaderBFloat16Type != 0 and
                                    bf16_feats.shaderBFloat16CooperativeMatrix != 0)
                                {
                                    caps.has_wmma_bf16_f32 = true;
                                } else if (cm.AType == vk.VK_COMPONENT_TYPE_SINT8_KHR and
                                    cm.BType == vk.VK_COMPONENT_TYPE_SINT8_KHR and
                                    cm.CType == vk.VK_COMPONENT_TYPE_SINT32_KHR and
                                    cm.ResultType == vk.VK_COMPONENT_TYPE_SINT32_KHR)
                                {
                                    caps.has_wmma_i8_i32 = true;
                                }
                            }
                        }
                    } else |_| {}
                }
            }
        }

        caps.has_bf16 = ext_bf16 and bf16_feats.shaderBFloat16Type != 0;
        caps.has_ext_mem_win32 = ext_mem_win32;
        caps.has_exec_props = ext_exec_props and exec_feats.pipelineExecutableInfo != 0;
        caps.has_ray_query = ext_ray_query and ray_feats.rayQuery != 0 and accel_feats.accelerationStructure != 0;
        caps.has_atomic_float32_add = ext_atomic_float and (atomic_float_feats.shaderBufferFloat32AtomicAdd != 0) and (vk12_feats.vulkanMemoryModelDeviceScope != 0);
        caps.has_video_decode_h264 = ext_vdec_q and hasExtension(exts, "VK_KHR_video_decode_h264");
        caps.has_video_decode_h265 = ext_vdec_q and hasExtension(exts, "VK_KHR_video_decode_h265");
        caps.has_video_decode_av1 = ext_vdec_q and hasExtension(exts, "VK_KHR_video_decode_av1");
        caps.has_video_encode_h264 = ext_venc_q and hasExtension(exts, "VK_KHR_video_encode_h264");
        caps.has_video_encode_h265 = ext_venc_q and hasExtension(exts, "VK_KHR_video_encode_h265");
        caps.has_video_encode_av1 = ext_venc_q and hasExtension(exts, "VK_KHR_video_encode_av1");

        var mem_props = vk.VkPhysicalDeviceMemoryProperties{};
        inst.getPhysicalDeviceMemoryProperties(phys, &mem_props);
        caps.device_local_bytes = deviceLocalHeapBytes(&mem_props);

        var max_hv_local: u64 = 0;
        var max_host_cached: u64 = 0;
        for (0..mem_props.memoryTypeCount) |i| {
            const mt = mem_props.memoryTypes[i];
            if (mt.heapIndex >= mem_props.memoryHeapCount) continue;
            const h_size = mem_props.memoryHeaps[mt.heapIndex].size;
            const is_dl = (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            const is_hv = (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
            const is_hc = (mt.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
            if (is_dl and is_hv and h_size > max_hv_local) max_hv_local = h_size;
            if (is_hv and is_hc and h_size > max_host_cached) max_host_cached = h_size;
        }
        caps.host_visible_local_bytes = max_hv_local;
        caps.host_cached_bytes = max_host_cached;
        caps.is_uma = (props2.properties.deviceType == vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) and (max_hv_local > 0);
        caps.has_rebar = (!caps.is_uma) and (max_hv_local > 512 * 1024 * 1024);
        caps.max_alloc_bytes = if (vk11_props.maxMemoryAllocationSize > 0) vk11_props.maxMemoryAllocationSize else caps.device_local_bytes;

        // Pick dedicated async compute queue family and optional dedicated SDMA transfer family.
        var qf_count: u32 = 0;
        inst.getPhysicalDeviceQueueFamilyProperties(phys, &qf_count, null);
        if (qf_count == 0) return error.NoVulkanDevice;
        const qf_list = a.alloc(vk.VkQueueFamilyProperties, qf_count) catch return error.InitFailed;
        defer a.free(qf_list);
        inst.getPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qf_list.ptr);

        var async_compute: ?u32 = null;
        var fallback_compute: ?u32 = null;
        var dedicated_transfer: ?u32 = null;
        var video_decode: ?u32 = null;
        var video_encode: ?u32 = null;
        for (qf_list[0..qf_count], 0..) |qf, idx| {
            if (qf.queueCount == 0) continue;
            const has_gfx = (qf.queueFlags & vk.VK_QUEUE_GRAPHICS_BIT) != 0;
            const has_comp = (qf.queueFlags & vk.VK_QUEUE_COMPUTE_BIT) != 0;
            const has_xfer = (qf.queueFlags & vk.VK_QUEUE_TRANSFER_BIT) != 0;
            const has_vdec = (qf.queueFlags & vk.VK_QUEUE_VIDEO_DECODE_BIT_KHR) != 0;
            const has_venc = (qf.queueFlags & vk.VK_QUEUE_VIDEO_ENCODE_BIT_KHR) != 0;
            const u_idx: u32 = @intCast(idx);
            if (has_comp and !has_gfx) {
                if (async_compute == null or qf.timestampValidBits > qf_list[async_compute.?].timestampValidBits) {
                    async_compute = u_idx;
                }
            } else if (has_comp and fallback_compute == null) {
                fallback_compute = u_idx;
            }
            if (has_xfer and !has_gfx and !has_comp and dedicated_transfer == null) {
                dedicated_transfer = u_idx;
            }
            if (has_vdec and video_decode == null) {
                video_decode = u_idx;
            }
            if (has_venc and video_encode == null) {
                video_encode = u_idx;
            }
        }
        const compute_family = async_compute orelse fallback_compute orelse return error.Unsupported;
        caps.compute_family = compute_family;
        caps.compute_queue_count = qf_list[compute_family].queueCount;
        caps.has_sparse_buffers = (qf_list[compute_family].queueFlags & vk.VK_QUEUE_SPARSE_BINDING_BIT) != 0 and
            feats2.features.sparseBinding != 0 and feats2.features.sparseResidencyBuffer != 0 and feats2.features.sparseResidencyAliased != 0;
        caps.transfer_family = dedicated_transfer;
        caps.video_decode_family = video_decode;
        if (video_decode) |vf| caps.video_decode_queue_count = qf_list[vf].queueCount;
        caps.video_encode_family = video_encode;
        if (video_encode) |vf| caps.video_encode_queue_count = qf_list[vf].queueCount;
        const transfer_ts_bits: u32 = if (dedicated_transfer) |tf| qf_list[tf].timestampValidBits else 0;

        // Build logical device feature and extension enable lists.
        var en_feats2 = vk.VkPhysicalDeviceFeatures2{
            .features = .{
                .shaderInt64 = feats2.features.shaderInt64,
                .shaderInt16 = feats2.features.shaderInt16,
                .textureCompressionBC = feats2.features.textureCompressionBC,
                .sparseBinding = @intFromBool(caps.has_sparse_buffers),
                .sparseResidencyBuffer = @intFromBool(caps.has_sparse_buffers),
                .sparseResidencyAliased = @intFromBool(caps.has_sparse_buffers),
            },
        };
        var en_vk11 = vk.VkPhysicalDeviceVulkan11Features{
            .storageBuffer16BitAccess = vk11_feats.storageBuffer16BitAccess,
            .uniformAndStorageBuffer16BitAccess = vk11_feats.uniformAndStorageBuffer16BitAccess,
        };
        var en_vk12 = vk.VkPhysicalDeviceVulkan12Features{
            .storageBuffer8BitAccess = vk12_feats.storageBuffer8BitAccess,
            .uniformAndStorageBuffer8BitAccess = vk12_feats.uniformAndStorageBuffer8BitAccess,
            .shaderFloat16 = vk12_feats.shaderFloat16,
            .shaderInt8 = vk12_feats.shaderInt8,
            .scalarBlockLayout = vk12_feats.scalarBlockLayout,
            .shaderSubgroupExtendedTypes = vk12_feats.shaderSubgroupExtendedTypes,
            .hostQueryReset = vk12_feats.hostQueryReset,
            .timelineSemaphore = vk.VK_TRUE,
            .bufferDeviceAddress = vk.VK_TRUE,
            .vulkanMemoryModel = vk12_feats.vulkanMemoryModel,
            .vulkanMemoryModelDeviceScope = vk12_feats.vulkanMemoryModelDeviceScope,
            .subgroupBroadcastDynamicId = vk12_feats.subgroupBroadcastDynamicId,
        };
        var en_vk13 = vk.VkPhysicalDeviceVulkan13Features{
            .subgroupSizeControl = if (caps.has_subgroup_size_ctrl) vk.VK_TRUE else vk.VK_FALSE,
            .computeFullSubgroups = vk13_feats.computeFullSubgroups,
            .synchronization2 = vk13_feats.synchronization2,
            .shaderIntegerDotProduct = vk13_feats.shaderIntegerDotProduct,
            .maintenance4 = vk13_feats.maintenance4,
        };
        var en_sync2 = vk.VkPhysicalDeviceSynchronization2Features{
            .synchronization2 = sync2_feats.synchronization2,
        };
        var en_subgrp = vk.VkPhysicalDeviceSubgroupSizeControlFeatures{
            .subgroupSizeControl = if (caps.has_subgroup_size_ctrl) vk.VK_TRUE else vk.VK_FALSE,
            .computeFullSubgroups = subgrp_feats.computeFullSubgroups,
        };
        var en_coop = vk.VkPhysicalDeviceCooperativeMatrixFeaturesKHR{
            .cooperativeMatrix = vk.VK_TRUE,
        };
        var en_bf16 = vk.VkPhysicalDeviceShaderBfloat16FeaturesKHR{
            .shaderBFloat16Type = bf16_feats.shaderBFloat16Type,
            .shaderBFloat16DotProduct = bf16_feats.shaderBFloat16DotProduct,
            .shaderBFloat16CooperativeMatrix = bf16_feats.shaderBFloat16CooperativeMatrix,
        };
        var en_exec = vk.VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR{
            .pipelineExecutableInfo = vk.VK_TRUE,
        };
        var en_accel = vk.VkPhysicalDeviceAccelerationStructureFeaturesKHR{
            .accelerationStructure = vk.VK_TRUE,
        };
        var en_ray = vk.VkPhysicalDeviceRayQueryFeaturesKHR{
            .rayQuery = vk.VK_TRUE,
        };
        var en_atomic_float = vk.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT{
            .shaderBufferFloat32AtomicAdd = vk.VK_TRUE,
        };

        var en_exts: [16][*:0]const u8 = undefined;
        var en_ext_count: u32 = 0;

        chainPNext(&en_feats2.pNext, &en_vk11);
        chainPNext(&en_feats2.pNext, &en_vk12);

        var has_sync2 = false;
        var has_full_subgroups = false;
        if (is_vk13) {
            chainPNext(&en_feats2.pNext, &en_vk13);
            has_sync2 = en_vk13.synchronization2 != 0;
            has_full_subgroups = en_vk13.computeFullSubgroups != 0;
        } else {
            if (ext_sync2 and sync2_feats.synchronization2 != 0) {
                chainPNext(&en_feats2.pNext, &en_sync2);
                en_exts[en_ext_count] = "VK_KHR_synchronization2";
                en_ext_count += 1;
                has_sync2 = true;
            }
            if (caps.has_subgroup_size_ctrl) {
                chainPNext(&en_feats2.pNext, &en_subgrp);
                en_exts[en_ext_count] = "VK_EXT_subgroup_size_control";
                en_ext_count += 1;
                has_full_subgroups = en_subgrp.computeFullSubgroups != 0;
            }
        }

        const enable_coop = caps.has_wmma_fp16_f32 or caps.has_wmma_fp16_f16 or caps.has_wmma_bf16_f32 or caps.has_wmma_i8_i32;
        if (enable_coop) {
            chainPNext(&en_feats2.pNext, &en_coop);
            en_exts[en_ext_count] = "VK_KHR_cooperative_matrix";
            en_ext_count += 1;
        }
        if (caps.has_bf16) {
            chainPNext(&en_feats2.pNext, &en_bf16);
            en_exts[en_ext_count] = "VK_KHR_shader_bfloat16";
            en_ext_count += 1;
        }
        if (caps.has_ext_host_mem) {
            en_exts[en_ext_count] = "VK_EXT_external_memory_host";
            en_ext_count += 1;
        }
        if (caps.has_ext_mem_win32) {
            en_exts[en_ext_count] = "VK_KHR_external_memory_win32";
            en_ext_count += 1;
        }
        if (caps.has_exec_props) {
            chainPNext(&en_feats2.pNext, &en_exec);
            en_exts[en_ext_count] = "VK_KHR_pipeline_executable_properties";
            en_ext_count += 1;
        }
        if (caps.has_ray_query) {
            chainPNext(&en_feats2.pNext, &en_accel);
            chainPNext(&en_feats2.pNext, &en_ray);
            en_exts[en_ext_count] = "VK_KHR_ray_query";
            en_ext_count += 1;
            en_exts[en_ext_count] = "VK_KHR_acceleration_structure";
            en_ext_count += 1;
            en_exts[en_ext_count] = "VK_KHR_deferred_host_operations";
            en_ext_count += 1;
        }
        if (caps.has_atomic_float32_add) {
            chainPNext(&en_feats2.pNext, &en_atomic_float);
            en_exts[en_ext_count] = "VK_EXT_shader_atomic_float";
            en_ext_count += 1;
        }

        const prio = [1]f32{1.0};
        var queue_cis: [2]vk.VkDeviceQueueCreateInfo = undefined;
        var queue_ci_count: u32 = 1;
        queue_cis[0] = .{
            .queueFamilyIndex = compute_family,
            .queueCount = 1,
            .pQueuePriorities = &prio,
        };
        if (dedicated_transfer) |tf| {
            queue_cis[1] = .{
                .queueFamilyIndex = tf,
                .queueCount = 1,
                .pQueuePriorities = &prio,
            };
            queue_ci_count = 2;
        }

        const dev_ci = vk.VkDeviceCreateInfo{
            .pNext = &en_feats2,
            .queueCreateInfoCount = queue_ci_count,
            .pQueueCreateInfos = &queue_cis,
            .enabledExtensionCount = en_ext_count,
            .ppEnabledExtensionNames = if (en_ext_count > 0) &en_exts else null,
            .pEnabledFeatures = null,
        };
        var device: vk.VkDevice = undefined;
        if (inst.createDevice(phys, &dev_ci, null, &device) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }
        const dev = vk.DeviceDispatch.load(inst.getDeviceProcAddr, device) orelse {
            return error.InitFailed;
        };
        errdefer dev.destroyDevice(device, null);

        var compute_queue: vk.VkQueue = undefined;
        dev.getDeviceQueue(device, compute_family, 0, &compute_queue);
        var transfer_queue: ?vk.VkQueue = null;
        if (dedicated_transfer) |tf| {
            var tq: vk.VkQueue = undefined;
            dev.getDeviceQueue(device, tf, 0, &tq);
            transfer_queue = tq;
        }

        const atom_size = props2.properties.limits.nonCoherentAtomSize;
        var ctx = Context{
            .a = a,
            .loader = loader,
            .instance = instance,
            .inst = inst,
            .phys = phys,
            .device = device,
            .dev = dev,
            .compute_queue = compute_queue,
            .transfer_queue = transfer_queue,
            .mem_props = mem_props,
            .non_coherent_atom_size = if (atom_size > 0) atom_size else 64,
            .has_sync2 = has_sync2 and dev.cmdPipelineBarrier2 != null and dev.queueSubmit2 != null,
            .has_host_query_reset = (en_vk12.hostQueryReset != 0) and (dev.resetQueryPool != null),
            .has_full_subgroups = has_full_subgroups,
            .caps = caps,
        };
        errdefer ctx.destroyOwnedResources();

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

        return ctx;
    }

    // Prime and reset the compute command pool during init so driver-internal pool/channel
    // state is initialized before Model.init and the first vkCmdDispatch.
    fn primeCommandPool(self: *Context) Error!void {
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

    fn destroyOwnedResources(self: *Context) void {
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

    fn findMemoryType(self: *const Context, type_bits: u32, required: u32, preferred: u32, forbidden: u32) ?u32 {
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

    fn allocBufferWithMem(self: *Context, byte_len: usize, required: u32, preferred: u32, forbidden: u32) Error!Buffer {
        return self.allocBufferWithMemMask(byte_len, required, preferred, forbidden, std.math.maxInt(u32));
    }

    fn allocBufferWithMemMask(self: *Context, byte_len: usize, required: u32, preferred: u32, forbidden: u32, memory_types: u32) Error!Buffer {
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

    fn tryImportHostHandle(self: *Context, host_ptr: [*]const u8, byte_len: usize, handle_type: vk.VkExternalMemoryHandleTypeFlags, require_device_local: bool) ?Buffer {
        const get_host_props = self.dev.getMemoryHostPointerPropertiesEXT orelse return null;
        var host_props = vk.VkMemoryHostPointerPropertiesEXT{};
        if (get_host_props(self.device, handle_type, @ptrCast(host_ptr), &host_props) != vk.VK_SUCCESS) {
            return null;
        }
        if (host_props.memoryTypeBits == 0) return null;
        if (require_device_local and self.findMemoryType(host_props.memoryTypeBits, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0) == null) {
            return null;
        }

        const ext_buf_ci = vk.VkExternalMemoryBufferCreateInfo{
            .handleTypes = handle_type,
        };
        const buf_ci = vk.VkBufferCreateInfo{
            .pNext = &ext_buf_ci,
            .size = byte_len,
            .usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                vk.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            .sharingMode = vk.VK_SHARING_MODE_EXCLUSIVE,
        };
        var handle: vk.VkBuffer = vk.VK_NULL_HANDLE;
        if (self.dev.createBuffer(self.device, &buf_ci, null, &handle) != vk.VK_SUCCESS) {
            return null;
        }

        var req = vk.VkMemoryRequirements{};
        self.dev.getBufferMemoryRequirements(self.device, handle, &req);
        if (req.size > byte_len) {
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }

        const valid_bits = req.memoryTypeBits & host_props.memoryTypeBits;
        if (valid_bits == 0) {
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }

        const mem_idx = if (require_device_local)
            self.findMemoryType(
                valid_bits,
                vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0,
            ) orelse {
                self.dev.destroyBuffer(self.device, handle, null);
                return null;
            }
        else
            self.findMemoryType(
                valid_bits,
                vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0,
            ) orelse self.findMemoryType(valid_bits, 0, 0, 0) orelse {
                self.dev.destroyBuffer(self.device, handle, null);
                return null;
            };

        const import_info = vk.VkImportMemoryHostPointerInfoEXT{
            .handleType = handle_type,
            .pHostPointer = @ptrCast(@constCast(host_ptr)),
        };
        const flags_info = vk.VkMemoryAllocateFlagsInfo{
            .pNext = &import_info,
            .flags = vk.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        const alloc_info = vk.VkMemoryAllocateInfo{
            .pNext = &flags_info,
            .allocationSize = byte_len,
            .memoryTypeIndex = mem_idx,
        };
        var memory: vk.VkDeviceMemory = vk.VK_NULL_HANDLE;
        if (self.dev.allocateMemory(self.device, &alloc_info, null, &memory) != vk.VK_SUCCESS) {
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }
        if (self.dev.bindBufferMemory(self.device, handle, memory, 0) != vk.VK_SUCCESS) {
            self.dev.freeMemory(self.device, memory, null);
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }

        const addr_info = vk.VkBufferDeviceAddressInfo{ .buffer = handle };
        const gpu_addr = self.dev.getBufferDeviceAddress(self.device, &addr_info);
        if (gpu_addr == 0) {
            self.dev.freeMemory(self.device, memory, null);
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }

        const mt_flags = self.mem_props.memoryTypes[mem_idx].propertyFlags;
        return .{
            .handle = handle,
            .memory = memory,
            .gpu_addr = gpu_addr,
            .ptr = @constCast(host_ptr),
            .len = byte_len,
            .host_visible = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
            .device_local = (mt_flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
            .coherent = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
            .external_host = true,
        };
    }

    fn tryAllocExternalHost(self: *Context, host_ptr: [*]const u8, byte_len: usize, require_device_local: bool) ?Buffer {
        if (!self.caps.has_ext_host_mem or byte_len == 0) return null;
        if (self.caps.max_alloc_bytes > 0 and byte_len > self.caps.max_alloc_bytes) return null;
        const align_req: usize = @intCast(@max(self.caps.min_host_ptr_align, 1));
        if ((@intFromPtr(host_ptr) % align_req) != 0) return null;
        if ((byte_len % align_req) != 0) return null;
        if (self.tryImportHostHandle(host_ptr, byte_len, vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, require_device_local)) |buf| {
            return buf;
        }
        return self.tryImportHostHandle(host_ptr, byte_len, vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT, require_device_local);
    }

    // Zero-copy host pointer import without silent fallback copy.
    pub fn tryAllocBufferNoCopy(self: *Context, host_ptr: [*]const u8, byte_len: usize) ?Buffer {
        return self.tryAllocExternalHost(host_ptr, byte_len, false);
    }

    // Zero-copy host pointer import restricted to DEVICE_LOCAL memory types.
    pub fn tryAllocBufferNoCopyDeviceLocal(self: *Context, host_ptr: [*]const u8, byte_len: usize) ?Buffer {
        return self.tryAllocExternalHost(host_ptr, byte_len, true);
    }

    pub fn allocBufferNoCopy(self: *Context, host_ptr: [*]const u8, byte_len: usize) Error!Buffer {
        if (self.tryAllocBufferNoCopy(host_ptr, byte_len)) |buf| {
            return buf;
        }
        const buf = try self.allocDeviceBuffer(byte_len);
        errdefer self.freeBuffer(buf);
        if (byte_len > 0) {
            try self.upload(buf, 0, host_ptr[0..byte_len]);
        }
        return buf;
    }

    // Allocate device-local buffer exportable as an opaque Win32 NT HANDLE for GPU<->NPU/VCN zero-copy interop.
    pub fn allocExportableWin32Buffer(self: *Context, byte_len: usize) Error!Buffer {
        if (!self.caps.has_ext_mem_win32 or self.dev.getMemoryWin32HandleKHR == null) {
            return error.Unsupported;
        }
        const aligned_len = @max((byte_len + 4095) & ~@as(usize, 4095), 4096);
        const ext_buf_ci = vk.VkExternalMemoryBufferCreateInfo{
            .handleTypes = vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        };
        const buf_ci = vk.VkBufferCreateInfo{
            .pNext = &ext_buf_ci,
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
        const mem_idx = self.findMemoryType(
            req.memoryTypeBits,
            vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0,
        ) orelse self.findMemoryType(req.memoryTypeBits, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0) orelse return error.AllocFailed;

        const export_info = vk.VkExportMemoryAllocateInfo{
            .handleTypes = vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        };
        const flags_info = vk.VkMemoryAllocateFlagsInfo{
            .pNext = &export_info,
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
        const addr_info = vk.VkBufferDeviceAddressInfo{ .buffer = handle };
        const gpu_addr = self.dev.getBufferDeviceAddress(self.device, &addr_info);
        if (gpu_addr == 0) return error.AllocFailed;

        const mt_flags = self.mem_props.memoryTypes[mem_idx].propertyFlags;
        return .{
            .handle = handle,
            .memory = memory,
            .gpu_addr = gpu_addr,
            .ptr = null,
            .len = aligned_len,
            .host_visible = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
            .device_local = (mt_flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
            .coherent = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
            .host_cached = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0,
            .external_host = false,
        };
    }

    pub fn exportWin32NtHandle(self: *const Context, buf: Buffer) Error!*anyopaque {
        const get_h = self.dev.getMemoryWin32HandleKHR orelse return error.Unsupported;
        const info = vk.VkMemoryGetWin32HandleInfoKHR{
            .memory = buf.memory,
            .handleType = vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        };
        var out: ?*anyopaque = null;
        if (get_h(self.device, &info, &out) != vk.VK_SUCCESS or out == null) {
            return error.AllocFailed;
        }
        return out.?;
    }

    fn flushMapped(self: *Context, buf: Buffer, offset: usize, len: usize) void {
        if (buf.coherent or len == 0) return;
        const atom: usize = @intCast(self.non_coherent_atom_size);
        const start = offset & ~(atom - 1);
        const end = @min((offset + len + atom - 1) & ~(atom - 1), buf.len);
        const range = vk.VkMappedMemoryRange{
            .memory = buf.memory,
            .offset = start,
            .size = if (end >= buf.len) vk.VK_WHOLE_SIZE else (end - start),
        };
        _ = self.dev.flushMappedMemoryRanges(self.device, 1, @ptrCast(&range));
    }

    fn invalidateMapped(self: *Context, buf: Buffer, offset: usize, len: usize) void {
        if (buf.coherent or len == 0) return;
        const atom: usize = @intCast(self.non_coherent_atom_size);
        const start = offset & ~(atom - 1);
        const end = @min((offset + len + atom - 1) & ~(atom - 1), buf.len);
        const range = vk.VkMappedMemoryRange{
            .memory = buf.memory,
            .offset = start,
            .size = if (end >= buf.len) vk.VK_WHOLE_SIZE else (end - start),
        };
        _ = self.dev.invalidateMappedMemoryRanges(self.device, 1, @ptrCast(&range));
    }

    pub fn upload(self: *Context, dst: Buffer, dst_offset: usize, data: []const u8) Error!void {
        if (data.len == 0) return;
        if (dst_offset + data.len > dst.len) return error.AllocFailed;

        if (dst.ptr) |p| {
            @memcpy(p[dst_offset..][0..data.len], data);
            self.flushMapped(dst, dst_offset, data.len);
            return;
        }

        var temp_staging: ?Buffer = null;
        defer if (temp_staging) |tb| self.freeBuffer(tb);
        const staging = self.staging_buf orelse blk: {
            const tb = try self.allocHostBuffer(@min(data.len, 8 * 1024 * 1024));
            temp_staging = tb;
            break :blk tb;
        };

        var off: usize = 0;
        while (off < data.len) {
            const chunk = @min(data.len - off, staging.len);
            @memcpy(staging.ptr.?[0..chunk], data[off..][0..chunk]);
            self.flushMapped(staging, 0, chunk);
            const cb = self.beginCommandBuffer();
            cb.copyBuffer(dst, dst_offset + off, staging, 0, chunk);
            try cb.commit();
            try self.waitIdle();
            off += chunk;
        }
    }

    pub fn copyFromHostStaging(self: *Context, dst: Buffer, dst_offset: usize, staging: Buffer, len: usize) Error!void {
        if (len == 0) return;
        if (dst_offset + len > dst.len or len > staging.len) return error.AllocFailed;
        self.flushMapped(staging, 0, len);
        const cb = self.beginCommandBuffer();
        cb.copyBuffer(dst, dst_offset, staging, 0, len);
        try cb.commit();
        try self.waitIdle();
    }

    pub fn download(self: *Context, src: Buffer, src_offset: usize, out: []u8) Error!void {
        if (out.len == 0) return;
        if (src_offset + out.len > src.len) return error.AllocFailed;

        if (src.ptr) |p| {
            if (src.host_cached or out.len <= 4096) {
                self.invalidateMapped(src, src_offset, out.len);
                @memcpy(out, p[src_offset..][0..out.len]);
                return;
            }
        }

        var temp_staging: ?Buffer = null;
        defer if (temp_staging) |tb| self.freeBuffer(tb);
        const staging = self.staging_buf orelse blk: {
            const tb = try self.allocHostBuffer(@min(out.len, 8 * 1024 * 1024));
            temp_staging = tb;
            break :blk tb;
        };

        var off: usize = 0;
        while (off < out.len) {
            const chunk = @min(out.len - off, staging.len);
            const cb = self.beginCommandBuffer();
            cb.copyBuffer(staging, 0, src, src_offset + off, chunk);
            try cb.commit();
            try self.waitIdle();
            self.invalidateMapped(staging, 0, chunk);
            @memcpy(out[off..][0..chunk], staging.ptr.?[0..chunk]);
            off += chunk;
        }
    }

    pub fn freeBuffer(self: *Context, buf: Buffer) void {
        if (buf.handle != vk.VK_NULL_HANDLE) {
            self.dev.destroyBuffer(self.device, buf.handle, null);
        }
        if (buf.memory != vk.VK_NULL_HANDLE) {
            if (buf.ptr != null and !buf.external_host) {
                self.dev.unmapMemory(self.device, buf.memory);
            }
            self.dev.freeMemory(self.device, buf.memory, null);
        }
    }

    pub fn loadPipelineCacheFile(self: *Context, path: []const u8) void {
        if (self.pipeline_cache_path) |old| self.a.free(old);
        self.pipeline_cache_path = self.a.dupe(u8, path) catch null;
        self.capture_isa = false;

        const data = os.readFileAlloc(self.a, path) catch return;
        defer self.a.free(data);
        if (data.len == 0) return;

        const cache_ci = vk.VkPipelineCacheCreateInfo{
            .initialDataSize = data.len,
            .pInitialData = data.ptr,
        };
        var new_cache: vk.VkPipelineCache = vk.VK_NULL_HANDLE;
        if (self.dev.createPipelineCache(self.device, &cache_ci, null, &new_cache) == vk.VK_SUCCESS) {
            if (self.pipeline_cache != vk.VK_NULL_HANDLE) {
                self.dev.destroyPipelineCache(self.device, self.pipeline_cache, null);
            }
            self.pipeline_cache = new_cache;
        }
    }

    pub fn savePipelineCacheFile(self: *Context, path: []const u8) void {
        if (self.pipeline_cache == vk.VK_NULL_HANDLE) return;
        var size: usize = 0;
        if (self.dev.getPipelineCacheData(self.device, self.pipeline_cache, &size, null) != vk.VK_SUCCESS or size == 0) {
            return;
        }
        const buf = self.a.alloc(u8, size) catch return;
        defer self.a.free(buf);
        if (self.dev.getPipelineCacheData(self.device, self.pipeline_cache, &size, buf.ptr) != vk.VK_SUCCESS or size == 0) {
            return;
        }
        if (std.mem.lastIndexOfAny(u8, path, "/\\")) |sep| {
            if (sep > 0) os.ensureDir(self.a, path[0..sep]);
        }
        os.writeFile(self.a, path, buf[0..size]) catch {};
    }

    pub fn createPipeline(self: *Context, spv_words: []const u32, name: []const u8, require_wave32: bool) Error!Pipeline {
        if (spv_words.len == 0) return error.ShaderFailed;

        const mod_ci = vk.VkShaderModuleCreateInfo{
            .codeSize = spv_words.len * @sizeOf(u32),
            .pCode = spv_words.ptr,
        };
        var shader_mod: vk.VkShaderModule = vk.VK_NULL_HANDLE;
        if (self.dev.createShaderModule(self.device, &mod_ci, null, &shader_mod) != vk.VK_SUCCESS) {
            return error.ShaderFailed;
        }
        defer self.dev.destroyShaderModule(self.device, shader_mod, null);

        var req_subgrp = vk.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{
            .requiredSubgroupSize = 32,
        };
        var stage = vk.VkPipelineShaderStageCreateInfo{
            .stage = vk.VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader_mod,
            .pName = "main",
        };
        var wave32_active = false;
        if (require_wave32 and self.caps.has_subgroup_size_ctrl and
            self.caps.min_subgroup_size <= 32 and self.caps.max_subgroup_size >= 32)
        {
            stage.pNext = &req_subgrp;
            if (self.has_full_subgroups) {
                stage.flags = vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            }
            wave32_active = true;
        }

        const pipe_flags: vk.VkPipelineCreateFlags = if (self.caps.has_exec_props and self.capture_isa)
            vk.VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | vk.VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR
        else
            0;

        const pipe_ci = vk.VkComputePipelineCreateInfo{
            .flags = pipe_flags,
            .stage = stage,
            .layout = self.pipeline_layout,
        };
        var handle: vk.VkPipeline = vk.VK_NULL_HANDLE;
        if (self.dev.createComputePipelines(self.device, self.pipeline_cache, 1, @ptrCast(&pipe_ci), null, @ptrCast(&handle)) != vk.VK_SUCCESS) {
            return error.PipelineFailed;
        }

        var out = Pipeline{
            .handle = handle,
            .wave32 = wave32_active,
        };
        const n = @min(name.len, out.name.len);
        @memcpy(out.name[0..n], name[0..n]);
        return out;
    }

    pub fn destroyPipeline(self: *Context, p: Pipeline) void {
        if (p.handle != vk.VK_NULL_HANDLE) {
            self.dev.destroyPipeline(self.device, p.handle, null);
        }
    }

    fn parseIsaWavefrontSize(text: []const u8) ?u32 {
        const needle = "wavefront_size:";
        const pos = std.mem.indexOf(u8, text, needle) orelse return null;
        var i = pos + needle.len;
        while (i < text.len and (text[i] == ' ' or text[i] == '\t')) : (i += 1) {}
        var val: u32 = 0;
        var digits: usize = 0;
        while (i < text.len and text[i] >= '0' and text[i] <= '9') : (i += 1) {
            val = val * 10 + (text[i] - '0');
            digits += 1;
        }
        if (digits > 0 and (val == 16 or val == 32 or val == 64)) return val;
        return null;
    }

    pub fn dumpPipelineIsa(self: *Context, p: Pipeline, a: std.mem.Allocator) ?[]u8 {
        if (!self.caps.has_exec_props or p.handle == vk.VK_NULL_HANDLE) return null;
        const get_props = self.dev.getPipelineExecutablePropertiesKHR orelse return null;
        const get_stats = self.dev.getPipelineExecutableStatisticsKHR orelse return null;
        const get_irs = self.dev.getPipelineExecutableInternalRepresentationsKHR orelse return null;

        const pipe_info = vk.VkPipelineInfoKHR{ .pipeline = p.handle };
        var exec_count: u32 = 0;
        if (get_props(self.device, &pipe_info, &exec_count, null) != vk.VK_SUCCESS or exec_count == 0) {
            return null;
        }
        const execs = a.alloc(vk.VkPipelineExecutablePropertiesKHR, exec_count) catch return null;
        defer a.free(execs);
        for (execs) |*e| e.* = .{};
        if (get_props(self.device, &pipe_info, &exec_count, execs.ptr) != vk.VK_SUCCESS) {
            return null;
        }

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        const pname = std.mem.sliceTo(&p.name, 0);

        for (execs[0..exec_count], 0..) |*ex, idx| {
            const ename = std.mem.sliceTo(&ex.name, 0);
            const exec_info = vk.VkPipelineExecutableInfoKHR{
                .pipeline = p.handle,
                .executableIndex = @intCast(idx),
            };

            var stats_alloc: []vk.VkPipelineExecutableStatisticKHR = &.{};
            defer if (stats_alloc.len > 0) a.free(stats_alloc);
            var stats_len: usize = 0;
            var stat_count: u32 = 0;
            if (get_stats(self.device, &exec_info, &stat_count, null) == vk.VK_SUCCESS and stat_count > 0) {
                if (a.alloc(vk.VkPipelineExecutableStatisticKHR, stat_count)) |sb| {
                    for (sb) |*s| s.* = .{};
                    if (get_stats(self.device, &exec_info, &stat_count, sb.ptr) == vk.VK_SUCCESS) {
                        stats_alloc = sb;
                        stats_len = @min(@as(usize, stat_count), sb.len);
                    } else {
                        a.free(sb);
                    }
                } else |_| {}
            }

            var irs: []vk.VkPipelineExecutableInternalRepresentationKHR = &.{};
            defer if (irs.len > 0) a.free(irs);
            var blobs: []?[]u8 = &.{};
            defer {
                for (blobs) |b_opt| {
                    if (b_opt) |b| a.free(b);
                }
                if (blobs.len > 0) a.free(blobs);
            }
            var ir_valid = false;
            var isa_wave_size: ?u32 = null;

            var ir_count: u32 = 0;
            if (get_irs(self.device, &exec_info, &ir_count, null) == vk.VK_SUCCESS and ir_count > 0) {
                if (a.alloc(vk.VkPipelineExecutableInternalRepresentationKHR, ir_count)) |ir_mem| {
                    for (ir_mem) |*ir| ir.* = .{};
                    if (get_irs(self.device, &exec_info, &ir_count, ir_mem.ptr) == vk.VK_SUCCESS) {
                        irs = ir_mem;
                        if (a.alloc(?[]u8, ir_count)) |blob_mem| {
                            blobs = blob_mem;
                            for (blobs) |*b| b.* = null;
                            var any_text = false;
                            for (irs[0..ir_count], 0..) |*ir, i| {
                                if (ir.isText != 0 and ir.dataSize > 0) {
                                    if (a.alloc(u8, ir.dataSize)) |buf| {
                                        blobs[i] = buf;
                                        ir.pData = buf.ptr;
                                        any_text = true;
                                    } else |_| {}
                                }
                            }
                            if (any_text and get_irs(self.device, &exec_info, &ir_count, irs.ptr) == vk.VK_SUCCESS) {
                                ir_valid = true;
                                for (blobs) |b_opt| {
                                    if (b_opt) |buf| {
                                        if (isa_wave_size == null) {
                                            isa_wave_size = parseIsaWavefrontSize(std.mem.sliceTo(buf, 0));
                                        }
                                    }
                                }
                            }
                        } else |_| {}
                    } else {
                        a.free(ir_mem);
                    }
                } else |_| {}
            }

            const raw_sg = ex.subgroupSize;
            const valid_sg = raw_sg >= self.caps.min_subgroup_size and raw_sg <= self.caps.max_subgroup_size;
            const eff_sg: u32 = if (valid_sg) raw_sg else (isa_wave_size orelse (if (p.wave32) @as(u32, 32) else raw_sg));

            if (eff_sg == raw_sg) {
                out.print(a, "=== Pipeline {s} | Executable {d}: {s} (subgroupSize={d}) ===\n", .{
                    pname, idx, ename, eff_sg,
                }) catch return null;
            } else {
                out.print(a, "=== Pipeline {s} | Executable {d}: {s} (subgroupSize={d}, driver_raw={d}) ===\n", .{
                    pname, idx, ename, eff_sg, raw_sg,
                }) catch return null;
            }

            for (stats_alloc[0..stats_len]) |*st| {
                const sname = std.mem.sliceTo(&st.name, 0);
                switch (st.format) {
                    vk.VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR => {
                        out.print(a, "  {s}: {s}\n", .{ sname, if (st.value.b32 != 0) "true" else "false" }) catch return null;
                    },
                    vk.VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR => {
                        out.print(a, "  {s}: {d}\n", .{ sname, st.value.s64 }) catch return null;
                    },
                    vk.VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR => {
                        out.print(a, "  {s}: {d}\n", .{ sname, st.value.u64_val }) catch return null;
                    },
                    vk.VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR => {
                        out.print(a, "  {s}: {d:.3}\n", .{ sname, st.value.f64_val }) catch return null;
                    },
                    else => {},
                }
            }

            if (ir_valid) {
                const n_ir = @min(@as(usize, ir_count), @min(irs.len, blobs.len));
                for (irs[0..n_ir], 0..) |*ir, i| {
                    if (blobs[i]) |buf| {
                        const ir_name = std.mem.sliceTo(&ir.name, 0);
                        const text = std.mem.sliceTo(buf, 0);
                        out.print(a, "--- {s} ({d} bytes) ---\n{s}\n", .{ ir_name, text.len, text }) catch return null;
                    }
                }
            }
        }

        return out.toOwnedSlice(a) catch null;
    }

    pub fn beginCommandBuffer(self: *Context) CommandBuffer {
        self.stats.command_buffers += 1;
        if (self.cmd_used >= max_cmd_buffers and self.waited_tick != self.tick) {
            self.waitIdle() catch {};
        }
        var need_cmd_qreset = self.queries_need_cmd_reset;
        var reset_ok = true;
        if (self.waited_tick == self.tick) {
            if (self.cmd_used > 0) {
                reset_ok = self.dev.resetCommandPool(self.device, self.cmd_pool, 0) == vk.VK_SUCCESS;
            }
            self.cmd_used = 0;
            self.constants_bump = 0;
            if (self.queries_dirty) {
                if (self.has_host_query_reset) {
                    self.dev.resetQueryPool.?(self.device, self.query_pool, 0, max_timestamp_queries);
                    self.queries_dirty = false;
                } else {
                    need_cmd_qreset = true;
                }
            }
        }
        if (!reset_ok or self.cmd_used >= max_cmd_buffers) {
            return .{ .ctx = self, .handle = self.cmd_buffers[0], .failed = true };
        }
        const cb = self.cmd_buffers[self.cmd_used];
        self.cmd_used += 1;

        const begin_info = vk.VkCommandBufferBeginInfo{
            .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        const ok = self.dev.beginCommandBuffer(cb, &begin_info) == vk.VK_SUCCESS;
        if (ok and need_cmd_qreset) {
            self.dev.cmdResetQueryPool(cb, self.query_pool, 0, max_timestamp_queries);
            self.queries_need_cmd_reset = false;
            self.queries_dirty = false;
        }
        return .{ .ctx = self, .handle = cb, .failed = !ok };
    }

    pub fn waitIdle(self: *Context) Error!void {
        if (self.waited_tick == self.tick) return;
        const sems = [1]vk.VkSemaphore{self.timeline_sem};
        const vals = [1]u64{self.tick};
        const wait_info = vk.VkSemaphoreWaitInfo{
            .semaphoreCount = 1,
            .pSemaphores = &sems,
            .pValues = &vals,
        };
        const res = self.dev.waitSemaphores(self.device, &wait_info, 30_000_000_000);
        if (res == vk.VK_TIMEOUT) return error.GpuTimeout;
        if (res != vk.VK_SUCCESS) return error.SubmitFailed;
        self.waited_tick = self.tick;
    }

    fn recordTimestamp(self: *Context, cmd: vk.VkCommandBuffer, query_index: u32) void {
        if (query_index >= max_timestamp_queries) return;
        self.queries_dirty = true;
        if (self.has_sync2) {
            if (self.dev.cmdWriteTimestamp2) |write_ts2| {
                write_ts2(cmd, vk.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, self.query_pool, query_index);
                return;
            }
        }
        self.dev.cmdWriteTimestamp(cmd, vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, self.query_pool, query_index);
    }

    fn convertTicksToNs(self: *const Context, raw: []const u64, out_ns: []u64) void {
        if (raw.len == 0) return;
        const period: f64 = @floatCast(self.caps.timestamp_period_ns);
        const period_floor = @floor(period);
        const is_exact_int = (period == period_floor) and (period >= 1.0) and (period <= 1_000_000.0);
        if (is_exact_int) {
            const mul: u64 = @intFromFloat(period_floor);
            for (raw, 0..) |t, i| out_ns[i] = t *% mul;
        } else {
            const base = raw[0];
            const base_ns: u64 = @intFromFloat(@as(f64, @floatFromInt(base)) * period);
            for (raw, 0..) |t, i| {
                const delta = t -% base;
                out_ns[i] = base_ns +% @as(u64, @intFromFloat(@as(f64, @floatFromInt(delta)) * period));
            }
        }
    }

    pub fn readTimestampNs(self: *Context, first: u32, count: u32, out_ns: []u64) Error!void {
        if (count == 0) return;
        if (count > out_ns.len or first + count > max_timestamp_queries) return error.Unsupported;

        var raw: [max_timestamp_queries]u64 = @splat(0);
        const res = self.dev.getQueryPoolResults(
            self.device,
            self.query_pool,
            first,
            count,
            count * @sizeOf(u64),
            @ptrCast(&raw),
            @sizeOf(u64),
            vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT,
        );
        if (res != vk.VK_SUCCESS) return error.SubmitFailed;
        self.convertTicksToNs(raw[0..count], out_ns[0..count]);
    }

    pub fn dmaCopyBenchNs(self: *Context, dst: Buffer, src: Buffer, size: u64, iters: u32) Error!f64 {
        if (iters == 0 or size == 0) return 0.0;
        if (size > dst.len or size > src.len) return error.Unsupported;

        try self.waitIdle();

        // Use dedicated SDMA transfer queue when available, else fall back to compute queue.
        if (self.transfer_queue != null and self.transfer_cmd != null) {
            const tq = self.transfer_queue.?;
            const tcb = self.transfer_cmd.?;
            const region = vk.VkBufferCopy{ .srcOffset = 0, .dstOffset = 0, .size = size };

            // Warmup copy before timing.
            _ = self.dev.resetCommandPool(self.device, self.transfer_pool, 0);
            const begin_ci = vk.VkCommandBufferBeginInfo{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            if (self.dev.beginCommandBuffer(tcb, &begin_ci) != vk.VK_SUCCESS) return error.SubmitFailed;
            self.dev.cmdCopyBuffer(tcb, src.handle, dst.handle, 1, @ptrCast(&region));
            if (self.dev.endCommandBuffer(tcb) != vk.VK_SUCCESS) return error.SubmitFailed;
            const warm_si = vk.VkSubmitInfo{
                .commandBufferCount = 1,
                .pCommandBuffers = @ptrCast(&tcb),
            };
            if (self.dev.queueSubmit(tq, 1, @ptrCast(&warm_si), vk.VK_NULL_HANDLE) != vk.VK_SUCCESS) return error.SubmitFailed;
            if (self.dev.queueWaitIdle(tq) != vk.VK_SUCCESS) return error.SubmitFailed;

            _ = self.dev.resetCommandPool(self.device, self.transfer_pool, 0);
            if (self.dev.beginCommandBuffer(tcb, &begin_ci) != vk.VK_SUCCESS) return error.SubmitFailed;

            const use_gpu_ts = self.transfer_query_pool != vk.VK_NULL_HANDLE;
            if (use_gpu_ts) {
                self.dev.cmdResetQueryPool(tcb, self.transfer_query_pool, 0, 2);
                self.dev.cmdWriteTimestamp(tcb, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.transfer_query_pool, 0);
            }
            for (0..iters) |_| {
                self.dev.cmdCopyBuffer(tcb, src.handle, dst.handle, 1, @ptrCast(&region));
            }
            if (use_gpu_ts) {
                self.dev.cmdWriteTimestamp(tcb, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.transfer_query_pool, 1);
            }
            if (self.dev.endCommandBuffer(tcb) != vk.VK_SUCCESS) return error.SubmitFailed;

            const t0_cpu = os.nowNs();
            const run_si = vk.VkSubmitInfo{
                .commandBufferCount = 1,
                .pCommandBuffers = @ptrCast(&tcb),
            };
            if (self.dev.queueSubmit(tq, 1, @ptrCast(&run_si), vk.VK_NULL_HANDLE) != vk.VK_SUCCESS) return error.SubmitFailed;
            if (self.dev.queueWaitIdle(tq) != vk.VK_SUCCESS) return error.SubmitFailed;
            const t1_cpu = os.nowNs();

            if (use_gpu_ts) {
                var raw: [2]u64 = .{ 0, 0 };
                if (self.dev.getQueryPoolResults(
                    self.device,
                    self.transfer_query_pool,
                    0,
                    2,
                    @sizeOf([2]u64),
                    @ptrCast(&raw),
                    @sizeOf(u64),
                    vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT,
                ) == vk.VK_SUCCESS and raw[1] > raw[0]) {
                    var ns: [2]u64 = .{ 0, 0 };
                    self.convertTicksToNs(&raw, &ns);
                    return @as(f64, @floatFromInt(ns[1] - ns[0])) / @as(f64, @floatFromInt(iters));
                }
            }
            return @as(f64, @floatFromInt(t1_cpu -| t0_cpu)) / @as(f64, @floatFromInt(iters));
        }

        const warm_cb = self.beginCommandBuffer();
        warm_cb.copyBuffer(dst, 0, src, 0, size);
        try warm_cb.commit();
        try self.waitIdle();

        const cb = self.beginCommandBuffer();
        cb.writeTimestamp(0);
        for (0..iters) |_| {
            cb.copyBuffer(dst, 0, src, 0, size);
        }
        cb.writeTimestamp(1);
        try cb.commit();
        try self.waitIdle();

        var ns: [2]u64 = .{ 0, 0 };
        try self.readTimestampNs(0, 2, &ns);
        return @as(f64, @floatFromInt(ns[1] -| ns[0])) / @as(f64, @floatFromInt(iters));
    }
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
};

test "device caps atomic float32 add defaults false" {
    const caps = DeviceCaps{};
    try std.testing.expect(!caps.has_atomic_float32_add);
}

test "indirect compute dispatch api and buffer usage flags" {
    try std.testing.expectEqual(@as(vk.VkBufferUsageFlags, 0x100), vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    try std.testing.expectEqual(@as(vk.VkPipelineStageFlags, 0x2), vk.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
    try std.testing.expectEqual(@as(vk.VkAccessFlags, 0x1), vk.VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
    try std.testing.expect(@hasField(vk.DeviceDispatch, "cmdDispatchIndirect"));
    try std.testing.expect(@hasDecl(Encoder, "indirectBarrier"));
    try std.testing.expect(@hasDecl(Encoder, "dispatchIndirect"));
    const expected_usage: vk.VkBufferUsageFlags =
        vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        vk.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    try std.testing.expectEqual(expected_usage, Context.default_buffer_usage);
}

test "encoder indirect barrier and dispatchIndirect behavior" {
    const Mock = struct {
        var push_count: u32 = 0;
        var last_push_layout: vk.VkPipelineLayout = 0;
        var last_push_stage: vk.VkShaderStageFlags = 0;
        var last_push_size: u32 = 0;
        var last_push_slot0: u64 = 0;
        var dispatch_count: u32 = 0;
        var last_buf: vk.VkBuffer = 0;
        var last_off: vk.VkDeviceSize = 0;
        var push_before_dispatch: bool = false;
        var b1_count: u32 = 0;
        var b1_src_stage: vk.VkPipelineStageFlags = 0;
        var b1_dst_stage: vk.VkPipelineStageFlags = 0;
        var b1_src_access: vk.VkAccessFlags = 0;
        var b1_dst_access: vk.VkAccessFlags = 0;
        var b2_count: u32 = 0;
        var b2_src_stage: vk.VkPipelineStageFlags2 = 0;
        var b2_dst_stage: vk.VkPipelineStageFlags2 = 0;
        var b2_src_access: vk.VkAccessFlags2 = 0;
        var b2_dst_access: vk.VkAccessFlags2 = 0;

        fn reset() void {
            push_count = 0;
            last_push_layout = 0;
            last_push_stage = 0;
            last_push_size = 0;
            last_push_slot0 = 0;
            dispatch_count = 0;
            last_buf = 0;
            last_off = 0;
            push_before_dispatch = false;
            b1_count = 0;
            b1_src_stage = 0;
            b1_dst_stage = 0;
            b1_src_access = 0;
            b1_dst_access = 0;
            b2_count = 0;
            b2_src_stage = 0;
            b2_dst_stage = 0;
            b2_src_access = 0;
            b2_dst_access = 0;
        }

        fn pushConstants(_: vk.VkCommandBuffer, layout: vk.VkPipelineLayout, stage: vk.VkShaderStageFlags, _: u32, size: u32, data: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            push_count += 1;
            last_push_layout = layout;
            last_push_stage = stage;
            last_push_size = size;
            const slots: *const PushSlots = @ptrCast(@alignCast(data));
            last_push_slot0 = slots.addrs[0];
        }

        fn dispatchIndirect(_: vk.VkCommandBuffer, buf: vk.VkBuffer, off: vk.VkDeviceSize) callconv(vk.VKAPI_CALL) void {
            if (dispatch_count == 0) push_before_dispatch = (push_count == 1);
            dispatch_count += 1;
            last_buf = buf;
            last_off = off;
        }

        fn barrier1(
            _: vk.VkCommandBuffer,
            src_stage: vk.VkPipelineStageFlags,
            dst_stage: vk.VkPipelineStageFlags,
            _: vk.VkDependencyFlags,
            mb_count: u32,
            mbs: ?[*]const vk.VkMemoryBarrier,
            _: u32,
            _: ?*const anyopaque,
            _: u32,
            _: ?*const anyopaque,
        ) callconv(vk.VKAPI_CALL) void {
            b1_count += 1;
            b1_src_stage = src_stage;
            b1_dst_stage = dst_stage;
            if (mb_count > 0 and mbs != null) {
                b1_src_access = mbs.?[0].srcAccessMask;
                b1_dst_access = mbs.?[0].dstAccessMask;
            }
        }

        fn barrier2(_: vk.VkCommandBuffer, dep: *const vk.VkDependencyInfo) callconv(vk.VKAPI_CALL) void {
            b2_count += 1;
            if (dep.memoryBarrierCount > 0 and dep.pMemoryBarriers != null) {
                const mb = dep.pMemoryBarriers.?[0];
                b2_src_stage = mb.srcStageMask;
                b2_dst_stage = mb.dstStageMask;
                b2_src_access = mb.srcAccessMask;
                b2_dst_access = mb.dstAccessMask;
            }
        }
    };

    Mock.reset();
    var ctx: Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0x77;
    ctx.stats = .{};
    ctx.dev.cmdPushConstants = &Mock.pushConstants;
    ctx.dev.cmdDispatchIndirect = &Mock.dispatchIndirect;
    ctx.dev.cmdPipelineBarrier = &Mock.barrier1;
    ctx.dev.cmdPipelineBarrier2 = &Mock.barrier2;

    var dummy_cmd: u8 = 0;
    var enc = Encoder{
        .ctx = &ctx,
        .cmd = @ptrCast(&dummy_cmd),
    };

    // Sync1 indirectBarrier runs even when dirty is false and clears dirty.
    enc.indirectBarrier();
    try std.testing.expectEqual(@as(u32, 1), Mock.b1_count);
    try std.testing.expectEqual(@as(u32, 0), Mock.b2_count);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, Mock.b1_src_stage);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, Mock.b1_dst_stage);
    try std.testing.expectEqual(vk.VK_ACCESS_SHADER_WRITE_BIT, Mock.b1_src_access);
    try std.testing.expectEqual(vk.VK_ACCESS_INDIRECT_COMMAND_READ_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT, Mock.b1_dst_access);
    try std.testing.expectEqual(@as(u32, 1), ctx.stats.barriers);
    try std.testing.expect(!enc.dirty);

    // dispatchIndirect flushes dirty push constants and marks encoder dirty.
    enc.setU64(0x12345678, 0);
    const ind_buf = Buffer{ .handle = 0xABCD, .len = 64 };
    enc.dispatchIndirect(ind_buf, 16);
    try std.testing.expect(Mock.push_before_dispatch);
    try std.testing.expectEqual(@as(u32, 1), Mock.push_count);
    try std.testing.expectEqual(@as(vk.VkPipelineLayout, 0x77), Mock.last_push_layout);
    try std.testing.expectEqual(vk.VK_SHADER_STAGE_COMPUTE_BIT, Mock.last_push_stage);
    try std.testing.expectEqual(@as(u32, @sizeOf(PushSlots)), Mock.last_push_size);
    try std.testing.expectEqual(@as(u64, 0x12345678), Mock.last_push_slot0);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);
    try std.testing.expectEqual(@as(vk.VkBuffer, 0xABCD), Mock.last_buf);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 16), Mock.last_off);
    try std.testing.expectEqual(@as(u32, 1), ctx.stats.dispatches);
    try std.testing.expect(!enc.slots_dirty);
    try std.testing.expect(enc.dirty);

    // Second dispatchIndirect with clean slots skips redundant push constants.
    enc.dispatchIndirect(ind_buf, 32);
    try std.testing.expectEqual(@as(u32, 1), Mock.push_count);
    try std.testing.expectEqual(@as(u32, 2), Mock.dispatch_count);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 32), Mock.last_off);
    try std.testing.expectEqual(@as(u32, 2), ctx.stats.dispatches);

    // Sync2 indirectBarrier emits matching VkMemoryBarrier2 flags and clears dirty.
    ctx.has_sync2 = true;
    enc.indirectBarrier();
    try std.testing.expectEqual(@as(u32, 1), Mock.b2_count);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, Mock.b2_src_stage);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, Mock.b2_dst_stage);
    try std.testing.expectEqual(vk.VK_ACCESS_2_SHADER_WRITE_BIT, Mock.b2_src_access);
    try std.testing.expectEqual(vk.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | vk.VK_ACCESS_2_SHADER_READ_BIT | vk.VK_ACCESS_2_SHADER_WRITE_BIT, Mock.b2_dst_access);
    try std.testing.expectEqual(@as(u32, 2), ctx.stats.barriers);
    try std.testing.expect(!enc.dirty);
}

test "primeCommandPool lifecycle and Encoder failed-state dispatch guard" {
    const Mock = struct {
        var reset_count: u32 = 0;
        var begin_count: u32 = 0;
        var end_count: u32 = 0;
        var submit2_count: u32 = 0;
        var wait_count: u32 = 0;
        var host_barrier_count: u32 = 0;
        var dispatch_count: u32 = 0;
        var push_count: u32 = 0;
        var bind_count: u32 = 0;
        var fail_begin: bool = false;

        fn initState() void {
            reset_count = 0;
            begin_count = 0;
            end_count = 0;
            submit2_count = 0;
            wait_count = 0;
            host_barrier_count = 0;
            dispatch_count = 0;
            push_count = 0;
            bind_count = 0;
            fail_begin = false;
        }

        fn resetPool(_: vk.VkDevice, _: vk.VkCommandPool, _: vk.VkFlags) callconv(vk.VKAPI_CALL) vk.VkResult {
            reset_count += 1;
            return vk.VK_SUCCESS;
        }
        fn beginCb(_: vk.VkCommandBuffer, _: *const vk.VkCommandBufferBeginInfo) callconv(vk.VKAPI_CALL) vk.VkResult {
            begin_count += 1;
            return if (fail_begin) vk.VK_ERROR_OUT_OF_HOST_MEMORY else vk.VK_SUCCESS;
        }
        fn endCb(_: vk.VkCommandBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
            end_count += 1;
            return vk.VK_SUCCESS;
        }
        fn submit2(_: vk.VkQueue, _: u32, _: [*]const vk.VkSubmitInfo2, _: vk.VkFence) callconv(vk.VKAPI_CALL) vk.VkResult {
            submit2_count += 1;
            return vk.VK_SUCCESS;
        }
        fn waitSem(_: vk.VkDevice, _: *const vk.VkSemaphoreWaitInfo, _: u64) callconv(vk.VKAPI_CALL) vk.VkResult {
            wait_count += 1;
            return vk.VK_SUCCESS;
        }
        fn barrier2(_: vk.VkCommandBuffer, dep: *const vk.VkDependencyInfo) callconv(vk.VKAPI_CALL) void {
            if (dep.memoryBarrierCount == 1) {
                const mb = dep.pMemoryBarriers.?[0];
                if ((mb.dstStageMask & vk.VK_PIPELINE_STAGE_2_HOST_BIT) != 0 and
                    (mb.dstAccessMask & vk.VK_ACCESS_2_HOST_READ_BIT) != 0)
                {
                    host_barrier_count += 1;
                }
            }
        }
        fn bindPipe(_: vk.VkCommandBuffer, _: i32, _: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            bind_count += 1;
        }
        fn pushConst(_: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, _: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            push_count += 1;
        }
        fn dispatch(_: vk.VkCommandBuffer, _: u32, _: u32, _: u32) callconv(vk.VKAPI_CALL) void {
            dispatch_count += 1;
        }
    };

    Mock.initState();
    var dummy_dev: u8 = 0;
    var dummy_q: u8 = 0;
    var dummy_cbs: [Context.max_cmd_buffers]u8 = @splat(0);

    var ctx: Context = undefined;
    ctx.device = @ptrCast(&dummy_dev);
    ctx.compute_queue = @ptrCast(&dummy_q);
    ctx.cmd_pool = 0x1111;
    for (0..Context.max_cmd_buffers) |i| ctx.cmd_buffers[i] = @ptrCast(&dummy_cbs[i]);
    ctx.cmd_used = 0;
    ctx.pipeline_layout = 0x2222;
    ctx.timeline_sem = 0x3333;
    ctx.tick = 0;
    ctx.waited_tick = 0;
    ctx.sparse_tick = 0;
    ctx.queries_dirty = false;
    ctx.queries_need_cmd_reset = false;
    ctx.has_sync2 = true;
    ctx.has_host_query_reset = true;
    ctx.constants_bump = 0;
    ctx.stats = .{};
    ctx.dev.resetCommandPool = &Mock.resetPool;
    ctx.dev.beginCommandBuffer = &Mock.beginCb;
    ctx.dev.endCommandBuffer = &Mock.endCb;
    ctx.dev.queueSubmit2 = &Mock.submit2;
    ctx.dev.cmdPipelineBarrier2 = &Mock.barrier2;
    ctx.dev.waitSemaphores = &Mock.waitSem;
    ctx.dev.cmdBindPipeline = &Mock.bindPipe;
    ctx.dev.cmdPushConstants = &Mock.pushConst;
    ctx.dev.cmdDispatch = &Mock.dispatch;

    try ctx.primeCommandPool();
    try std.testing.expectEqual(@as(u32, 2), Mock.reset_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.begin_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.end_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.submit2_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.wait_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.host_barrier_count);
    try std.testing.expectEqual(@as(u64, 1), ctx.tick);
    try std.testing.expectEqual(@as(u64, 1), ctx.waited_tick);
    try std.testing.expectEqual(@as(usize, 0), ctx.cmd_used);
    try std.testing.expectEqual(@as(u32, 0), ctx.stats.command_buffers);

    // First beginCommandBuffer after prime does not redundantly reset an already-fresh pool.
    const cb1 = ctx.beginCommandBuffer();
    try std.testing.expect(!cb1.failed);
    try std.testing.expectEqual(@as(u32, 2), Mock.reset_count);
    var enc1 = cb1.beginCompute();
    enc1.setPipeline(.{ .handle = 0x4444 });
    enc1.dispatchGroups(1, 1, 1);
    try std.testing.expectEqual(@as(u32, 1), Mock.bind_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);
    try cb1.commit();
    try ctx.waitIdle();

    // Next beginCommandBuffer after a completed submit resets the pool cleanly.
    const cb2 = ctx.beginCommandBuffer();
    try std.testing.expect(!cb2.failed);
    try std.testing.expectEqual(@as(u32, 3), Mock.reset_count);
    var enc2 = cb2.beginCompute();
    enc2.setPipeline(.{ .handle = vk.VK_NULL_HANDLE });
    enc2.dispatchGroups(1, 1, 1);
    try std.testing.expect(enc2.failed);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);

    // Failed beginCommandBuffer prevents Encoder from invoking vkCmdDispatch.
    Mock.fail_begin = true;
    const cb3 = ctx.beginCommandBuffer();
    try std.testing.expect(cb3.failed);
    var enc3 = cb3.beginCompute();
    enc3.setPipeline(.{ .handle = 0x5555 });
    enc3.dispatchGroups(1, 1, 1);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);
}
