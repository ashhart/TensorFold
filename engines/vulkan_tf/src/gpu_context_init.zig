//! gpu implementation.
const std = @import("std");
const builtin = @import("builtin");
const vk = @import("vk.zig");
const module_owner = @import("gpu.zig");
const Context = module_owner.Context;
const DeviceCaps = module_owner.DeviceCaps;
const Error = module_owner.Error;
const PushSlots = module_owner.PushSlots;
const amd_vendor_id = module_owner.amd_vendor_id;
const chainPNext = module_owner.chainPNext;
const deviceLocalHeapBytes = module_owner.deviceLocalHeapBytes;
const hasExtension = module_owner.hasExtension;
const constants_ring_bytes = module_owner.Context.constants_ring_bytes;
const max_cmd_buffers = module_owner.Context.max_cmd_buffers;
const max_timestamp_queries = module_owner.Context.max_timestamp_queries;
const staging_bytes = module_owner.Context.staging_bytes;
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
