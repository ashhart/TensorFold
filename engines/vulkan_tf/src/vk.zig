const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");

pub const VKAPI_CALL: std.builtin.CallingConvention = if (builtin.os.tag == .windows and builtin.cpu.arch == .x86) .winapi else .c;

pub const VkBool32 = u32;
pub const VkDeviceSize = u64;
pub const VkDeviceAddress = u64;
pub const VkFlags = u32;
pub const VkFlags64 = u64;
pub const VkResult = i32;
pub const VkStructureType = i32;
pub const VkShaderStageFlags = VkFlags;
pub const VkQueueFlags = VkFlags;
pub const VkMemoryPropertyFlags = VkFlags;
pub const VkMemoryHeapFlags = VkFlags;
pub const VkBufferCreateFlags = VkFlags;
pub const VkBufferUsageFlags = VkFlags;
pub const VkMemoryAllocateFlags = VkFlags;
pub const VkPipelineCreateFlags = VkFlags;
pub const VkPipelineShaderStageCreateFlags = VkFlags;
pub const VkCommandPoolCreateFlags = VkFlags;
pub const VkCommandBufferUsageFlags = VkFlags;
pub const VkDependencyFlags = VkFlags;
pub const VkPipelineStageFlags = VkFlags;
pub const VkAccessFlags = VkFlags;
pub const VkPipelineStageFlags2 = VkFlags64;
pub const VkAccessFlags2 = VkFlags64;
pub const VkSubmitFlags = VkFlags;
pub const VkSemaphoreWaitFlags = VkFlags;
pub const VkQueryResultFlags = VkFlags;
pub const VkQueryPipelineStatisticFlags = VkFlags;
pub const VkSampleCountFlags = VkFlags;
pub const VkSubgroupFeatureFlags = VkFlags;
pub const VkResolveModeFlags = VkFlags;
pub const VkExternalMemoryHandleTypeFlags = VkFlags;

pub const VK_FALSE: VkBool32 = 0;
pub const VK_TRUE: VkBool32 = 1;
pub const VK_NULL_HANDLE: u64 = 0;
pub const VK_WHOLE_SIZE: u64 = ~@as(u64, 0);
pub const VK_QUEUE_FAMILY_IGNORED: u32 = ~@as(u32, 0);
pub const VK_UUID_SIZE = 16;
pub const VK_LUID_SIZE = 8;
pub const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE = 256;
pub const VK_MAX_EXTENSION_NAME_SIZE = 256;
pub const VK_MAX_DESCRIPTION_SIZE = 256;
pub const VK_MAX_MEMORY_TYPES = 32;
pub const VK_MAX_MEMORY_HEAPS = 16;
pub const VK_MAX_DRIVER_NAME_SIZE = 256;
pub const VK_MAX_DRIVER_INFO_SIZE = 256;

// Dispatchable handles are opaque pointers on 64-bit platforms.
pub const VkInstance = *opaque {};
pub const VkPhysicalDevice = *opaque {};
pub const VkDevice = *opaque {};
pub const VkQueue = *opaque {};
pub const VkCommandBuffer = *opaque {};

// Non-dispatchable handles are always 64-bit unsigned integers.
pub const VkCommandPool = u64;
pub const VkBuffer = u64;
pub const VkDeviceMemory = u64;
pub const VkShaderModule = u64;
pub const VkPipelineLayout = u64;
pub const VkPipeline = u64;
pub const VkPipelineCache = u64;
pub const VkSemaphore = u64;
pub const VkQueryPool = u64;
pub const VkFence = u64;
pub const VkDescriptorSetLayout = u64;

pub fn makeApiVersion(variant: u32, major: u32, minor: u32, patch: u32) u32 {
    return (variant << 29) | (major << 22) | (minor << 12) | patch;
}

pub fn apiVersionMajor(v: u32) u32 {
    return (v >> 22) & 0x7F;
}

pub fn apiVersionMinor(v: u32) u32 {
    return (v >> 12) & 0x3FF;
}

pub fn apiVersionPatch(v: u32) u32 {
    return v & 0xFFF;
}

pub const VK_API_VERSION_1_2: u32 = makeApiVersion(0, 1, 2, 0);
pub const VK_API_VERSION_1_3: u32 = makeApiVersion(0, 1, 3, 0);
pub const VK_API_VERSION_1_4: u32 = makeApiVersion(0, 1, 4, 0);

pub const VK_SUCCESS: VkResult = 0;
pub const VK_NOT_READY: VkResult = 1;
pub const VK_TIMEOUT: VkResult = 2;
pub const VK_INCOMPLETE: VkResult = 5;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: VkResult = -1;
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: VkResult = -2;
pub const VK_ERROR_DEVICE_LOST: VkResult = -4;

pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: VkStructureType = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: VkStructureType = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: VkStructureType = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: VkStructureType = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: VkStructureType = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: VkStructureType = 5;
pub const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: VkStructureType = 6;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: VkStructureType = 8;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: VkStructureType = 9;
pub const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: VkStructureType = 11;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: VkStructureType = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: VkStructureType = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: VkStructureType = 17;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: VkStructureType = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: VkStructureType = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: VkStructureType = 30;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: VkStructureType = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: VkStructureType = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: VkStructureType = 42;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER: VkStructureType = 46;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: VkStructureType = 49;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: VkStructureType = 50;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: VkStructureType = 51;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: VkStructureType = 52;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: VkStructureType = 53;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES: VkStructureType = 54;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: VkStructureType = 1000059000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: VkStructureType = 1000059001;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: VkStructureType = 1000060000;
pub const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: VkStructureType = 1000072000;
pub const VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO: VkStructureType = 1000072002;
pub const VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR: VkStructureType = 1000073003;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR: VkStructureType = 1000141000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR: VkStructureType = 1000150013;
pub const VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: VkStructureType = 1000178000;
pub const VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT: VkStructureType = 1000178001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT: VkStructureType = 1000178002;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO: VkStructureType = 1000207002;
pub const VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: VkStructureType = 1000207003;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO: VkStructureType = 1000207004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO: VkStructureType = 1000207005;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: VkStructureType = 1000225000;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO: VkStructureType = 1000225001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: VkStructureType = 1000225002;
pub const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: VkStructureType = 1000244001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: VkStructureType = 1000260000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR: VkStructureType = 1000269000;
pub const VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR: VkStructureType = 1000269001;
pub const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR: VkStructureType = 1000269002;
pub const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR: VkStructureType = 1000269003;
pub const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR: VkStructureType = 1000269004;
pub const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR: VkStructureType = 1000269005;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER_2: VkStructureType = 1000314000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: VkStructureType = 1000314002;
pub const VK_STRUCTURE_TYPE_DEPENDENCY_INFO: VkStructureType = 1000314003;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO_2: VkStructureType = 1000314004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO: VkStructureType = 1000314005;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO: VkStructureType = 1000314006;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR: VkStructureType = 1000348013;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: VkStructureType = 1000506000;
pub const VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR: VkStructureType = 1000506001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR: VkStructureType = 1000506002;

pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: i32 = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: i32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: i32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: i32 = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: i32 = 4;

pub const VK_QUEUE_GRAPHICS_BIT: VkQueueFlags = 0x00000001;
pub const VK_QUEUE_COMPUTE_BIT: VkQueueFlags = 0x00000002;
pub const VK_QUEUE_TRANSFER_BIT: VkQueueFlags = 0x00000004;
pub const VK_QUEUE_SPARSE_BINDING_BIT: VkQueueFlags = 0x00000008;
pub const VK_QUEUE_VIDEO_DECODE_BIT_KHR: VkQueueFlags = 0x00000020;
pub const VK_QUEUE_VIDEO_ENCODE_BIT_KHR: VkQueueFlags = 0x00000040;
pub const VK_BUFFER_CREATE_SPARSE_BINDING_BIT: VkBufferCreateFlags = 0x00000001;
pub const VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT: VkBufferCreateFlags = 0x00000002;
pub const VK_BUFFER_CREATE_SPARSE_ALIASED_BIT: VkBufferCreateFlags = 0x00000004;

pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkMemoryPropertyFlags = 0x00000001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkMemoryPropertyFlags = 0x00000002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkMemoryPropertyFlags = 0x00000004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkMemoryPropertyFlags = 0x00000008;

pub const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: VkMemoryHeapFlags = 0x00000001;

pub const VK_SHARING_MODE_EXCLUSIVE: i32 = 0;
pub const VK_SHARING_MODE_CONCURRENT: i32 = 1;

pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkBufferUsageFlags = 0x00000001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkBufferUsageFlags = 0x00000002;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkBufferUsageFlags = 0x00000020;
pub const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: VkBufferUsageFlags = 0x00000100;
pub const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkBufferUsageFlags = 0x00020000;

pub const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkMemoryAllocateFlags = 0x00000002;

pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT: VkExternalMemoryHandleTypeFlags = 0x00000001;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT: VkExternalMemoryHandleTypeFlags = 0x00000002;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT: VkExternalMemoryHandleTypeFlags = 0x00000004;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: VkExternalMemoryHandleTypeFlags = 0x00000080;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT: VkExternalMemoryHandleTypeFlags = 0x00000100;

pub const VK_SHADER_STAGE_COMPUTE_BIT: VkShaderStageFlags = 0x00000020;

pub const VK_PIPELINE_BIND_POINT_COMPUTE: i32 = 1;

pub const VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR: VkPipelineCreateFlags = 0x00000040;
pub const VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR: VkPipelineCreateFlags = 0x00000080;

pub const VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT: VkPipelineShaderStageCreateFlags = 0x00000001;
pub const VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT: VkPipelineShaderStageCreateFlags = 0x00000002;

pub const VK_COMMAND_POOL_CREATE_TRANSIENT_BIT: VkCommandPoolCreateFlags = 0x00000001;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkCommandPoolCreateFlags = 0x00000002;

pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: i32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkCommandBufferUsageFlags = 0x00000001;

pub const VK_SEMAPHORE_TYPE_BINARY: i32 = 0;
pub const VK_SEMAPHORE_TYPE_TIMELINE: i32 = 1;
pub const VK_SEMAPHORE_WAIT_ANY_BIT: VkSemaphoreWaitFlags = 0x00000001;

pub const VK_QUERY_TYPE_TIMESTAMP: i32 = 2;
pub const VK_QUERY_RESULT_64_BIT: VkQueryResultFlags = 0x00000001;
pub const VK_QUERY_RESULT_WAIT_BIT: VkQueryResultFlags = 0x00000002;

pub const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkPipelineStageFlags = 0x00000001;
pub const VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT: VkPipelineStageFlags = 0x00000002;
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkPipelineStageFlags = 0x00000800;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: VkPipelineStageFlags = 0x00001000;
pub const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkPipelineStageFlags = 0x00002000;
pub const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkPipelineStageFlags = 0x00010000;

pub const VK_ACCESS_INDIRECT_COMMAND_READ_BIT: VkAccessFlags = 0x00000001;
pub const VK_ACCESS_SHADER_READ_BIT: VkAccessFlags = 0x00000020;
pub const VK_ACCESS_SHADER_WRITE_BIT: VkAccessFlags = 0x00000040;
pub const VK_ACCESS_TRANSFER_READ_BIT: VkAccessFlags = 0x00000800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: VkAccessFlags = 0x00001000;
pub const VK_ACCESS_MEMORY_READ_BIT: VkAccessFlags = 0x00008000;
pub const VK_ACCESS_MEMORY_WRITE_BIT: VkAccessFlags = 0x00010000;

pub const VK_PIPELINE_STAGE_2_NONE: VkPipelineStageFlags2 = 0;
pub const VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT: VkPipelineStageFlags2 = 0x00000001;
pub const VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT: VkPipelineStageFlags2 = 0x00000002;
pub const VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT: VkPipelineStageFlags2 = 0x00000800;
pub const VK_PIPELINE_STAGE_2_TRANSFER_BIT: VkPipelineStageFlags2 = 0x00001000;
pub const VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT: VkPipelineStageFlags2 = 0x00002000;
pub const VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT: VkPipelineStageFlags2 = 0x00010000;
pub const VK_PIPELINE_STAGE_2_COPY_BIT: VkPipelineStageFlags2 = 0x100000000;

pub const VK_ACCESS_2_NONE: VkAccessFlags2 = 0;
pub const VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT: VkAccessFlags2 = 0x00000001;
pub const VK_ACCESS_2_SHADER_READ_BIT: VkAccessFlags2 = 0x00000020;
pub const VK_ACCESS_2_SHADER_WRITE_BIT: VkAccessFlags2 = 0x00000040;
pub const VK_ACCESS_2_TRANSFER_READ_BIT: VkAccessFlags2 = 0x00000800;
pub const VK_ACCESS_2_TRANSFER_WRITE_BIT: VkAccessFlags2 = 0x00001000;
pub const VK_ACCESS_2_HOST_READ_BIT: VkAccessFlags2 = 0x00002000;
pub const VK_ACCESS_2_HOST_WRITE_BIT: VkAccessFlags2 = 0x00004000;
pub const VK_ACCESS_2_MEMORY_READ_BIT: VkAccessFlags2 = 0x00008000;
pub const VK_ACCESS_2_MEMORY_WRITE_BIT: VkAccessFlags2 = 0x00010000;
pub const VK_ACCESS_2_SHADER_STORAGE_READ_BIT: VkAccessFlags2 = 0x200000000;
pub const VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT: VkAccessFlags2 = 0x400000000;

pub const VK_COMPONENT_TYPE_FLOAT16_KHR: i32 = 0;
pub const VK_COMPONENT_TYPE_FLOAT32_KHR: i32 = 1;
pub const VK_COMPONENT_TYPE_FLOAT64_KHR: i32 = 2;
pub const VK_COMPONENT_TYPE_SINT8_KHR: i32 = 3;
pub const VK_COMPONENT_TYPE_SINT16_KHR: i32 = 4;
pub const VK_COMPONENT_TYPE_SINT32_KHR: i32 = 5;
pub const VK_COMPONENT_TYPE_SINT64_KHR: i32 = 6;
pub const VK_COMPONENT_TYPE_UINT8_KHR: i32 = 7;
pub const VK_COMPONENT_TYPE_UINT16_KHR: i32 = 8;
pub const VK_COMPONENT_TYPE_UINT32_KHR: i32 = 9;
pub const VK_COMPONENT_TYPE_UINT64_KHR: i32 = 10;
pub const VK_COMPONENT_TYPE_BFLOAT16_KHR: i32 = 1000141000;

pub const VK_SCOPE_DEVICE_KHR: i32 = 1;
pub const VK_SCOPE_WORKGROUP_KHR: i32 = 2;
pub const VK_SCOPE_SUBGROUP_KHR: i32 = 3;
pub const VK_SCOPE_QUEUE_FAMILY_KHR: i32 = 5;

pub const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: i32 = 0;
pub const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: i32 = 1;
pub const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: i32 = 2;
pub const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: i32 = 3;

pub const VkApplicationInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
    pNext: ?*const anyopaque = null,
    pApplicationName: ?[*:0]const u8 = null,
    applicationVersion: u32 = 0,
    pEngineName: ?[*:0]const u8 = null,
    engineVersion: u32 = 0,
    apiVersion: u32 = VK_API_VERSION_1_2,
};

pub const VkInstanceCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    pApplicationInfo: ?*const VkApplicationInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
};

pub const VkExtensionProperties = extern struct {
    extensionName: [VK_MAX_EXTENSION_NAME_SIZE]u8 = @splat(0),
    specVersion: u32 = 0,
};

pub const VkExtent3D = extern struct {
    width: u32 = 0,
    height: u32 = 0,
    depth: u32 = 0,
};

pub const VkQueueFamilyProperties = extern struct {
    queueFlags: VkQueueFlags = 0,
    queueCount: u32 = 0,
    timestampValidBits: u32 = 0,
    minImageTransferGranularity: VkExtent3D = .{},
};

pub const VkMemoryType = extern struct {
    propertyFlags: VkMemoryPropertyFlags = 0,
    heapIndex: u32 = 0,
};

pub const VkMemoryHeap = extern struct {
    size: VkDeviceSize = 0,
    flags: VkMemoryHeapFlags = 0,
};

pub const VkPhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32 = 0,
    memoryTypes: [VK_MAX_MEMORY_TYPES]VkMemoryType = @splat(.{}),
    memoryHeapCount: u32 = 0,
    memoryHeaps: [VK_MAX_MEMORY_HEAPS]VkMemoryHeap = @splat(.{}),
};

/// VK_EXT_memory_budget's per-heap budget and usage, chained under VkPhysicalDeviceMemoryProperties2.
pub const VkPhysicalDeviceMemoryBudgetPropertiesEXT = extern struct {
    sType: VkStructureType = 1000237000,
    pNext: ?*anyopaque = null,
    heapBudget: [VK_MAX_MEMORY_HEAPS]VkDeviceSize = @splat(0),
    heapUsage: [VK_MAX_MEMORY_HEAPS]VkDeviceSize = @splat(0),
};

pub const VkPhysicalDeviceMemoryProperties2 = extern struct {
    sType: VkStructureType = 1000059006,
    pNext: ?*anyopaque = null,
    memoryProperties: VkPhysicalDeviceMemoryProperties = .{},
};

pub const VkPhysicalDeviceLimits = extern struct {
    maxImageDimension1D: u32 = 0,
    maxImageDimension2D: u32 = 0,
    maxImageDimension3D: u32 = 0,
    maxImageDimensionCube: u32 = 0,
    maxImageArrayLayers: u32 = 0,
    maxTexelBufferElements: u32 = 0,
    maxUniformBufferRange: u32 = 0,
    maxStorageBufferRange: u32 = 0,
    maxPushConstantsSize: u32 = 0,
    maxMemoryAllocationCount: u32 = 0,
    maxSamplerAllocationCount: u32 = 0,
    bufferImageGranularity: VkDeviceSize = 0,
    sparseAddressSpaceSize: VkDeviceSize = 0,
    maxBoundDescriptorSets: u32 = 0,
    maxPerStageDescriptorSamplers: u32 = 0,
    maxPerStageDescriptorUniformBuffers: u32 = 0,
    maxPerStageDescriptorStorageBuffers: u32 = 0,
    maxPerStageDescriptorSampledImages: u32 = 0,
    maxPerStageDescriptorStorageImages: u32 = 0,
    maxPerStageDescriptorInputAttachments: u32 = 0,
    maxPerStageResources: u32 = 0,
    maxDescriptorSetSamplers: u32 = 0,
    maxDescriptorSetUniformBuffers: u32 = 0,
    maxDescriptorSetUniformBuffersDynamic: u32 = 0,
    maxDescriptorSetStorageBuffers: u32 = 0,
    maxDescriptorSetStorageBuffersDynamic: u32 = 0,
    maxDescriptorSetSampledImages: u32 = 0,
    maxDescriptorSetStorageImages: u32 = 0,
    maxDescriptorSetInputAttachments: u32 = 0,
    maxVertexInputAttributes: u32 = 0,
    maxVertexInputBindings: u32 = 0,
    maxVertexInputAttributeOffset: u32 = 0,
    maxVertexInputBindingStride: u32 = 0,
    maxVertexOutputComponents: u32 = 0,
    maxTessellationGenerationLevel: u32 = 0,
    maxTessellationPatchSize: u32 = 0,
    maxTessellationControlPerVertexInputComponents: u32 = 0,
    maxTessellationControlPerVertexOutputComponents: u32 = 0,
    maxTessellationControlPerPatchOutputComponents: u32 = 0,
    maxTessellationControlTotalOutputComponents: u32 = 0,
    maxTessellationEvaluationInputComponents: u32 = 0,
    maxTessellationEvaluationOutputComponents: u32 = 0,
    maxGeometryShaderInvocations: u32 = 0,
    maxGeometryInputComponents: u32 = 0,
    maxGeometryOutputComponents: u32 = 0,
    maxGeometryOutputVertices: u32 = 0,
    maxGeometryTotalOutputComponents: u32 = 0,
    maxFragmentInputComponents: u32 = 0,
    maxFragmentOutputAttachments: u32 = 0,
    maxFragmentDualSrcAttachments: u32 = 0,
    maxFragmentCombinedOutputResources: u32 = 0,
    maxComputeSharedMemorySize: u32 = 0,
    maxComputeWorkGroupCount: [3]u32 = @splat(0),
    maxComputeWorkGroupInvocations: u32 = 0,
    maxComputeWorkGroupSize: [3]u32 = @splat(0),
    subPixelPrecisionBits: u32 = 0,
    subTexelPrecisionBits: u32 = 0,
    mipmapPrecisionBits: u32 = 0,
    maxDrawIndexedIndexValue: u32 = 0,
    maxDrawIndirectCount: u32 = 0,
    maxSamplerLodBias: f32 = 0,
    maxSamplerAnisotropy: f32 = 0,
    maxViewports: u32 = 0,
    maxViewportDimensions: [2]u32 = @splat(0),
    viewportBoundsRange: [2]f32 = @splat(0),
    viewportSubPixelBits: u32 = 0,
    minMemoryMapAlignment: usize = 0,
    minTexelBufferOffsetAlignment: VkDeviceSize = 0,
    minUniformBufferOffsetAlignment: VkDeviceSize = 0,
    minStorageBufferOffsetAlignment: VkDeviceSize = 0,
    minTexelOffset: i32 = 0,
    maxTexelOffset: u32 = 0,
    minTexelGatherOffset: i32 = 0,
    maxTexelGatherOffset: u32 = 0,
    minInterpolationOffset: f32 = 0,
    maxInterpolationOffset: f32 = 0,
    subPixelInterpolationOffsetBits: u32 = 0,
    maxFramebufferWidth: u32 = 0,
    maxFramebufferHeight: u32 = 0,
    maxFramebufferLayers: u32 = 0,
    framebufferColorSampleCounts: VkSampleCountFlags = 0,
    framebufferDepthSampleCounts: VkSampleCountFlags = 0,
    framebufferStencilSampleCounts: VkSampleCountFlags = 0,
    framebufferNoAttachmentsSampleCounts: VkSampleCountFlags = 0,
    maxColorAttachments: u32 = 0,
    sampledImageColorSampleCounts: VkSampleCountFlags = 0,
    sampledImageIntegerSampleCounts: VkSampleCountFlags = 0,
    sampledImageDepthSampleCounts: VkSampleCountFlags = 0,
    sampledImageStencilSampleCounts: VkSampleCountFlags = 0,
    storageImageSampleCounts: VkSampleCountFlags = 0,
    maxSampleMaskWords: u32 = 0,
    timestampComputeAndGraphics: VkBool32 = 0,
    timestampPeriod: f32 = 1.0,
    maxClipDistances: u32 = 0,
    maxCullDistances: u32 = 0,
    maxCombinedClipAndCullDistances: u32 = 0,
    discreteQueuePriorities: u32 = 0,
    pointSizeRange: [2]f32 = @splat(0),
    lineWidthRange: [2]f32 = @splat(0),
    pointSizeGranularity: f32 = 0,
    lineWidthGranularity: f32 = 0,
    strictLines: VkBool32 = 0,
    standardSampleLocations: VkBool32 = 0,
    optimalBufferCopyOffsetAlignment: VkDeviceSize = 0,
    optimalBufferCopyRowPitchAlignment: VkDeviceSize = 0,
    nonCoherentAtomSize: VkDeviceSize = 0,
};

pub const VkPhysicalDeviceSparseProperties = extern struct {
    residencyStandard2DBlockShape: VkBool32 = 0,
    residencyStandard2DMultisampleBlockShape: VkBool32 = 0,
    residencyStandard3DBlockShape: VkBool32 = 0,
    residencyAlignedMipSize: VkBool32 = 0,
    residencyNonResidentStrict: VkBool32 = 0,
};

pub const VkPhysicalDeviceProperties = extern struct {
    apiVersion: u32 = 0,
    driverVersion: u32 = 0,
    vendorID: u32 = 0,
    deviceID: u32 = 0,
    deviceType: i32 = 0,
    deviceName: [VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]u8 = @splat(0),
    pipelineCacheUUID: [VK_UUID_SIZE]u8 = @splat(0),
    limits: VkPhysicalDeviceLimits = .{},
    sparseProperties: VkPhysicalDeviceSparseProperties = .{},
};

pub const VkPhysicalDeviceProperties2 = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    pNext: ?*anyopaque = null,
    properties: VkPhysicalDeviceProperties = .{},
};

pub const VkPhysicalDeviceFeatures = extern struct {
    robustBufferAccess: VkBool32 = 0,
    fullDrawIndexUint32: VkBool32 = 0,
    imageCubeArray: VkBool32 = 0,
    independentBlend: VkBool32 = 0,
    geometryShader: VkBool32 = 0,
    tessellationShader: VkBool32 = 0,
    sampleRateShading: VkBool32 = 0,
    dualSrcBlend: VkBool32 = 0,
    logicOp: VkBool32 = 0,
    multiDrawIndirect: VkBool32 = 0,
    drawIndirectFirstInstance: VkBool32 = 0,
    depthClamp: VkBool32 = 0,
    depthBiasClamp: VkBool32 = 0,
    fillModeNonSolid: VkBool32 = 0,
    depthBounds: VkBool32 = 0,
    wideLines: VkBool32 = 0,
    largePoints: VkBool32 = 0,
    alphaToOne: VkBool32 = 0,
    multiViewport: VkBool32 = 0,
    samplerAnisotropy: VkBool32 = 0,
    textureCompressionETC2: VkBool32 = 0,
    textureCompressionASTC_LDR: VkBool32 = 0,
    textureCompressionBC: VkBool32 = 0,
    occlusionQueryPrecise: VkBool32 = 0,
    pipelineStatisticsQuery: VkBool32 = 0,
    vertexPipelineStoresAndAtomics: VkBool32 = 0,
    fragmentStoresAndAtomics: VkBool32 = 0,
    shaderTessellationAndGeometryPointSize: VkBool32 = 0,
    shaderImageGatherExtended: VkBool32 = 0,
    shaderStorageImageExtendedFormats: VkBool32 = 0,
    shaderStorageImageMultisample: VkBool32 = 0,
    shaderStorageImageReadWithoutFormat: VkBool32 = 0,
    shaderStorageImageWriteWithoutFormat: VkBool32 = 0,
    shaderUniformBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderSampledImageArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageImageArrayDynamicIndexing: VkBool32 = 0,
    shaderClipDistance: VkBool32 = 0,
    shaderCullDistance: VkBool32 = 0,
    shaderFloat64: VkBool32 = 0,
    shaderInt64: VkBool32 = 0,
    shaderInt16: VkBool32 = 0,
    shaderResourceResidency: VkBool32 = 0,
    shaderResourceMinLod: VkBool32 = 0,
    sparseBinding: VkBool32 = 0,
    sparseResidencyBuffer: VkBool32 = 0,
    sparseResidencyImage2D: VkBool32 = 0,
    sparseResidencyImage3D: VkBool32 = 0,
    sparseResidency2Samples: VkBool32 = 0,
    sparseResidency4Samples: VkBool32 = 0,
    sparseResidency8Samples: VkBool32 = 0,
    sparseResidency16Samples: VkBool32 = 0,
    sparseResidencyAliased: VkBool32 = 0,
    variableMultisampleRate: VkBool32 = 0,
    inheritedQueries: VkBool32 = 0,
};

pub const VkPhysicalDeviceFeatures2 = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    pNext: ?*anyopaque = null,
    features: VkPhysicalDeviceFeatures = .{},
};

pub const VkPhysicalDeviceVulkan11Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
    pNext: ?*anyopaque = null,
    storageBuffer16BitAccess: VkBool32 = 0,
    uniformAndStorageBuffer16BitAccess: VkBool32 = 0,
    storagePushConstant16: VkBool32 = 0,
    storageInputOutput16: VkBool32 = 0,
    multiview: VkBool32 = 0,
    multiviewGeometryShader: VkBool32 = 0,
    multiviewTessellationShader: VkBool32 = 0,
    variablePointersStorageBuffer: VkBool32 = 0,
    variablePointers: VkBool32 = 0,
    protectedMemory: VkBool32 = 0,
    samplerYcbcrConversion: VkBool32 = 0,
    shaderDrawParameters: VkBool32 = 0,
};

pub const VkPhysicalDeviceVulkan12Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    pNext: ?*anyopaque = null,
    samplerMirrorClampToEdge: VkBool32 = 0,
    drawIndirectCount: VkBool32 = 0,
    storageBuffer8BitAccess: VkBool32 = 0,
    uniformAndStorageBuffer8BitAccess: VkBool32 = 0,
    storagePushConstant8: VkBool32 = 0,
    shaderBufferInt64Atomics: VkBool32 = 0,
    shaderSharedInt64Atomics: VkBool32 = 0,
    shaderFloat16: VkBool32 = 0,
    shaderInt8: VkBool32 = 0,
    descriptorIndexing: VkBool32 = 0,
    shaderInputAttachmentArrayDynamicIndexing: VkBool32 = 0,
    shaderUniformTexelBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageTexelBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderUniformBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderSampledImageArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageImageArrayNonUniformIndexing: VkBool32 = 0,
    shaderInputAttachmentArrayNonUniformIndexing: VkBool32 = 0,
    shaderUniformTexelBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageTexelBufferArrayNonUniformIndexing: VkBool32 = 0,
    descriptorBindingUniformBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingSampledImageUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageImageUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingUniformTexelBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageTexelBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingUpdateUnusedWhilePending: VkBool32 = 0,
    descriptorBindingPartiallyBound: VkBool32 = 0,
    descriptorBindingVariableDescriptorCount: VkBool32 = 0,
    runtimeDescriptorArray: VkBool32 = 0,
    samplerFilterMinmax: VkBool32 = 0,
    scalarBlockLayout: VkBool32 = 0,
    imagelessFramebuffer: VkBool32 = 0,
    uniformBufferStandardLayout: VkBool32 = 0,
    shaderSubgroupExtendedTypes: VkBool32 = 0,
    separateDepthStencilLayouts: VkBool32 = 0,
    hostQueryReset: VkBool32 = 0,
    timelineSemaphore: VkBool32 = 0,
    bufferDeviceAddress: VkBool32 = 0,
    bufferDeviceAddressCaptureReplay: VkBool32 = 0,
    bufferDeviceAddressMultiDevice: VkBool32 = 0,
    vulkanMemoryModel: VkBool32 = 0,
    vulkanMemoryModelDeviceScope: VkBool32 = 0,
    vulkanMemoryModelAvailabilityVisibilityChains: VkBool32 = 0,
    shaderOutputViewportIndex: VkBool32 = 0,
    shaderOutputLayer: VkBool32 = 0,
    subgroupBroadcastDynamicId: VkBool32 = 0,
};

pub const VkPhysicalDeviceVulkan13Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    pNext: ?*anyopaque = null,
    robustImageAccess: VkBool32 = 0,
    inlineUniformBlock: VkBool32 = 0,
    descriptorBindingInlineUniformBlockUpdateAfterBind: VkBool32 = 0,
    pipelineCreationCacheControl: VkBool32 = 0,
    privateData: VkBool32 = 0,
    shaderDemoteToHelperInvocation: VkBool32 = 0,
    shaderTerminateInvocation: VkBool32 = 0,
    subgroupSizeControl: VkBool32 = 0,
    computeFullSubgroups: VkBool32 = 0,
    synchronization2: VkBool32 = 0,
    textureCompressionASTC_HDR: VkBool32 = 0,
    shaderZeroInitializeWorkgroupMemory: VkBool32 = 0,
    dynamicRendering: VkBool32 = 0,
    shaderIntegerDotProduct: VkBool32 = 0,
    maintenance4: VkBool32 = 0,
};

pub const VkPhysicalDeviceSynchronization2Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
    pNext: ?*anyopaque = null,
    synchronization2: VkBool32 = 0,
};

pub const VkPhysicalDeviceVulkan11Properties = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
    pNext: ?*anyopaque = null,
    deviceUUID: [VK_UUID_SIZE]u8 = @splat(0),
    driverUUID: [VK_UUID_SIZE]u8 = @splat(0),
    deviceLUID: [VK_LUID_SIZE]u8 = @splat(0),
    deviceNodeMask: u32 = 0,
    deviceLUIDValid: VkBool32 = 0,
    subgroupSize: u32 = 0,
    subgroupSupportedStages: VkShaderStageFlags = 0,
    subgroupSupportedOperations: VkSubgroupFeatureFlags = 0,
    subgroupQuadOperationsInAllStages: VkBool32 = 0,
    pointClippingBehavior: i32 = 0,
    maxMultiviewViewCount: u32 = 0,
    maxMultiviewInstanceIndex: u32 = 0,
    protectedNoFault: VkBool32 = 0,
    maxPerSetDescriptors: u32 = 0,
    maxMemoryAllocationSize: VkDeviceSize = 0,
};

pub const VkConformanceVersion = extern struct {
    major: u8 = 0,
    minor: u8 = 0,
    subminor: u8 = 0,
    patch: u8 = 0,
};

pub const VkPhysicalDeviceVulkan12Properties = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
    pNext: ?*anyopaque = null,
    driverID: i32 = 0,
    driverName: [VK_MAX_DRIVER_NAME_SIZE]u8 = @splat(0),
    driverInfo: [VK_MAX_DRIVER_INFO_SIZE]u8 = @splat(0),
    conformanceVersion: VkConformanceVersion = .{},
    denormBehaviorIndependence: i32 = 0,
    roundingModeIndependence: i32 = 0,
    shaderSignedZeroInfNanPreserveFloat16: VkBool32 = 0,
    shaderSignedZeroInfNanPreserveFloat32: VkBool32 = 0,
    shaderSignedZeroInfNanPreserveFloat64: VkBool32 = 0,
    shaderDenormPreserveFloat16: VkBool32 = 0,
    shaderDenormPreserveFloat32: VkBool32 = 0,
    shaderDenormPreserveFloat64: VkBool32 = 0,
    shaderDenormFlushToZeroFloat16: VkBool32 = 0,
    shaderDenormFlushToZeroFloat32: VkBool32 = 0,
    shaderDenormFlushToZeroFloat64: VkBool32 = 0,
    shaderRoundingModeRTEFloat16: VkBool32 = 0,
    shaderRoundingModeRTEFloat32: VkBool32 = 0,
    shaderRoundingModeRTEFloat64: VkBool32 = 0,
    shaderRoundingModeRTZFloat16: VkBool32 = 0,
    shaderRoundingModeRTZFloat32: VkBool32 = 0,
    shaderRoundingModeRTZFloat64: VkBool32 = 0,
    maxUpdateAfterBindDescriptorsInAllPools: u32 = 0,
    shaderUniformBufferArrayNonUniformIndexingNative: VkBool32 = 0,
    shaderSampledImageArrayNonUniformIndexingNative: VkBool32 = 0,
    shaderStorageBufferArrayNonUniformIndexingNative: VkBool32 = 0,
    shaderStorageImageArrayNonUniformIndexingNative: VkBool32 = 0,
    shaderInputAttachmentArrayNonUniformIndexingNative: VkBool32 = 0,
    robustBufferAccessUpdateAfterBind: VkBool32 = 0,
    quadDivergentImplicitLod: VkBool32 = 0,
    maxPerStageDescriptorUpdateAfterBindSamplers: u32 = 0,
    maxPerStageDescriptorUpdateAfterBindUniformBuffers: u32 = 0,
    maxPerStageDescriptorUpdateAfterBindStorageBuffers: u32 = 0,
    maxPerStageDescriptorUpdateAfterBindSampledImages: u32 = 0,
    maxPerStageDescriptorUpdateAfterBindStorageImages: u32 = 0,
    maxPerStageDescriptorUpdateAfterBindInputAttachments: u32 = 0,
    maxPerStageUpdateAfterBindResources: u32 = 0,
    maxDescriptorSetUpdateAfterBindSamplers: u32 = 0,
    maxDescriptorSetUpdateAfterBindUniformBuffers: u32 = 0,
    maxDescriptorSetUpdateAfterBindUniformBuffersDynamic: u32 = 0,
    maxDescriptorSetUpdateAfterBindStorageBuffers: u32 = 0,
    maxDescriptorSetUpdateAfterBindStorageBuffersDynamic: u32 = 0,
    maxDescriptorSetUpdateAfterBindSampledImages: u32 = 0,
    maxDescriptorSetUpdateAfterBindStorageImages: u32 = 0,
    maxDescriptorSetUpdateAfterBindInputAttachments: u32 = 0,
    supportedDepthResolveModes: VkResolveModeFlags = 0,
    supportedStencilResolveModes: VkResolveModeFlags = 0,
    independentResolveNone: VkBool32 = 0,
    independentResolve: VkBool32 = 0,
    filterMinmaxSingleComponentFormats: VkBool32 = 0,
    filterMinmaxImageComponentMapping: VkBool32 = 0,
    maxTimelineSemaphoreValueDifference: u64 = 0,
    framebufferIntegerColorSampleCounts: VkSampleCountFlags = 0,
};

pub const VkPhysicalDeviceVulkan13Properties = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
    pNext: ?*anyopaque = null,
    minSubgroupSize: u32 = 0,
    maxSubgroupSize: u32 = 0,
    maxComputeWorkgroupSubgroups: u32 = 0,
    requiredSubgroupSizeStages: VkShaderStageFlags = 0,
    maxInlineUniformBlockSize: u32 = 0,
    maxPerStageDescriptorInlineUniformBlocks: u32 = 0,
    maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks: u32 = 0,
    maxDescriptorSetInlineUniformBlocks: u32 = 0,
    maxDescriptorSetUpdateAfterBindInlineUniformBlocks: u32 = 0,
    maxInlineUniformTotalSize: u32 = 0,
    integerDotProduct8BitUnsignedAccelerated: VkBool32 = 0,
    integerDotProduct8BitSignedAccelerated: VkBool32 = 0,
    integerDotProduct8BitMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProduct4x8BitPackedUnsignedAccelerated: VkBool32 = 0,
    integerDotProduct4x8BitPackedSignedAccelerated: VkBool32 = 0,
    integerDotProduct4x8BitPackedMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProduct16BitUnsignedAccelerated: VkBool32 = 0,
    integerDotProduct16BitSignedAccelerated: VkBool32 = 0,
    integerDotProduct16BitMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProduct32BitUnsignedAccelerated: VkBool32 = 0,
    integerDotProduct32BitSignedAccelerated: VkBool32 = 0,
    integerDotProduct32BitMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProduct64BitUnsignedAccelerated: VkBool32 = 0,
    integerDotProduct64BitSignedAccelerated: VkBool32 = 0,
    integerDotProduct64BitMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating8BitUnsignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating8BitSignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating16BitUnsignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating16BitSignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating32BitUnsignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating32BitSignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating64BitUnsignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating64BitSignedAccelerated: VkBool32 = 0,
    integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated: VkBool32 = 0,
    storageTexelBufferOffsetAlignmentBytes: VkDeviceSize = 0,
    storageTexelBufferOffsetSingleTexelAlignment: VkBool32 = 0,
    uniformTexelBufferOffsetAlignmentBytes: VkDeviceSize = 0,
    uniformTexelBufferOffsetSingleTexelAlignment: VkBool32 = 0,
    maxBufferSize: VkDeviceSize = 0,
};

pub const VkPhysicalDeviceSubgroupSizeControlProperties = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    pNext: ?*anyopaque = null,
    minSubgroupSize: u32 = 0,
    maxSubgroupSize: u32 = 0,
    maxComputeWorkgroupSubgroups: u32 = 0,
    requiredSubgroupSizeStages: VkShaderStageFlags = 0,
};

pub const VkPhysicalDeviceSubgroupSizeControlFeatures = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
    pNext: ?*anyopaque = null,
    subgroupSizeControl: VkBool32 = 0,
    computeFullSubgroups: VkBool32 = 0,
};

pub const VkPhysicalDeviceCooperativeMatrixFeaturesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    pNext: ?*anyopaque = null,
    cooperativeMatrix: VkBool32 = 0,
    cooperativeMatrixRobustBufferAccess: VkBool32 = 0,
};

pub const VkPhysicalDeviceCooperativeMatrixPropertiesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
    pNext: ?*anyopaque = null,
    cooperativeMatrixSupportedStages: VkShaderStageFlags = 0,
};

pub const VkCooperativeMatrixPropertiesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
    pNext: ?*anyopaque = null,
    MSize: u32 = 0,
    NSize: u32 = 0,
    KSize: u32 = 0,
    AType: i32 = 0,
    BType: i32 = 0,
    CType: i32 = 0,
    ResultType: i32 = 0,
    saturatingAccumulation: VkBool32 = 0,
    scope: i32 = 0,
};

pub const VkPhysicalDeviceShaderBfloat16FeaturesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
    pNext: ?*anyopaque = null,
    shaderBFloat16Type: VkBool32 = 0,
    shaderBFloat16DotProduct: VkBool32 = 0,
    shaderBFloat16CooperativeMatrix: VkBool32 = 0,
};

pub const VkPhysicalDeviceExternalMemoryHostPropertiesEXT = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
    pNext: ?*anyopaque = null,
    minImportedHostPointerAlignment: VkDeviceSize = 0,
};

pub const VkImportMemoryHostPointerInfoEXT = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
    pNext: ?*const anyopaque = null,
    handleType: VkExternalMemoryHandleTypeFlags = 0,
    pHostPointer: ?*anyopaque = null,
};

pub const VkMemoryHostPointerPropertiesEXT = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
    pNext: ?*anyopaque = null,
    memoryTypeBits: u32 = 0,
};

pub const VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
    pNext: ?*anyopaque = null,
    pipelineExecutableInfo: VkBool32 = 0,
};

pub const VkPipelineInfoKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
    pNext: ?*const anyopaque = null,
    pipeline: VkPipeline = VK_NULL_HANDLE,
};

pub const VkPipelineExecutableInfoKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
    pNext: ?*const anyopaque = null,
    pipeline: VkPipeline = VK_NULL_HANDLE,
    executableIndex: u32 = 0,
};

pub const VkPipelineExecutablePropertiesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR,
    pNext: ?*anyopaque = null,
    stages: VkShaderStageFlags = 0,
    name: [VK_MAX_DESCRIPTION_SIZE]u8 = @splat(0),
    description: [VK_MAX_DESCRIPTION_SIZE]u8 = @splat(0),
    subgroupSize: u32 = 0,
};

pub const VkPipelineExecutableStatisticValueKHR = extern union {
    b32: VkBool32,
    s64: i64,
    u64_val: u64,
    f64_val: f64,
};

pub const VkPipelineExecutableStatisticKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR,
    pNext: ?*anyopaque = null,
    name: [VK_MAX_DESCRIPTION_SIZE]u8 = @splat(0),
    description: [VK_MAX_DESCRIPTION_SIZE]u8 = @splat(0),
    format: i32 = 0,
    value: VkPipelineExecutableStatisticValueKHR = .{ .u64_val = 0 },
};

pub const VkPipelineExecutableInternalRepresentationKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR,
    pNext: ?*anyopaque = null,
    name: [VK_MAX_DESCRIPTION_SIZE]u8 = @splat(0),
    description: [VK_MAX_DESCRIPTION_SIZE]u8 = @splat(0),
    isText: VkBool32 = 0,
    dataSize: usize = 0,
    pData: ?*anyopaque = null,
};

pub const VkPhysicalDeviceAccelerationStructureFeaturesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
    pNext: ?*anyopaque = null,
    accelerationStructure: VkBool32 = 0,
    accelerationStructureCaptureReplay: VkBool32 = 0,
    accelerationStructureIndirectBuild: VkBool32 = 0,
    accelerationStructureHostCommands: VkBool32 = 0,
    descriptorBindingAccelerationStructureUpdateAfterBind: VkBool32 = 0,
};

pub const VkPhysicalDeviceRayQueryFeaturesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
    pNext: ?*anyopaque = null,
    rayQuery: VkBool32 = 0,
};

pub const VkPhysicalDeviceShaderAtomicFloatFeaturesEXT = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
    pNext: ?*anyopaque = null,
    shaderBufferFloat32Atomics: VkBool32 = 0,
    shaderBufferFloat32AtomicAdd: VkBool32 = 0,
    shaderBufferFloat64Atomics: VkBool32 = 0,
    shaderBufferFloat64AtomicAdd: VkBool32 = 0,
    shaderSharedFloat32Atomics: VkBool32 = 0,
    shaderSharedFloat32AtomicAdd: VkBool32 = 0,
    shaderSharedFloat64Atomics: VkBool32 = 0,
    shaderSharedFloat64AtomicAdd: VkBool32 = 0,
    shaderImageFloat32Atomics: VkBool32 = 0,
    shaderImageFloat32AtomicAdd: VkBool32 = 0,
    sparseImageFloat32Atomics: VkBool32 = 0,
    sparseImageFloat32AtomicAdd: VkBool32 = 0,
};

pub const VkDeviceQueueCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueFamilyIndex: u32 = 0,
    queueCount: u32 = 0,
    pQueuePriorities: [*]const f32,
};

pub const VkDeviceCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueCreateInfoCount: u32 = 0,
    pQueueCreateInfos: [*]const VkDeviceQueueCreateInfo,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
    pEnabledFeatures: ?*const VkPhysicalDeviceFeatures = null,
};

pub const VkExternalMemoryBufferCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    handleTypes: VkExternalMemoryHandleTypeFlags = 0,
};

pub const VkExportMemoryAllocateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    handleTypes: VkExternalMemoryHandleTypeFlags = 0,
};

pub const VkMemoryGetWin32HandleInfoKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR,
    pNext: ?*const anyopaque = null,
    memory: VkDeviceMemory = VK_NULL_HANDLE,
    handleType: VkExternalMemoryHandleTypeFlags = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
};

pub const VkBufferCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkBufferCreateFlags = 0,
    size: VkDeviceSize = 0,
    usage: VkBufferUsageFlags = 0,
    sharingMode: i32 = VK_SHARING_MODE_EXCLUSIVE,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?[*]const u32 = null,
};

pub const VkMemoryRequirements = extern struct {
    size: VkDeviceSize = 0,
    alignment: VkDeviceSize = 0,
    memoryTypeBits: u32 = 0,
};

pub const VkSparseMemoryBind = extern struct {
    resourceOffset: VkDeviceSize,
    size: VkDeviceSize,
    memory: VkDeviceMemory,
    memoryOffset: VkDeviceSize,
    flags: VkFlags = 0,
};

pub const VkSparseBufferMemoryBindInfo = extern struct {
    buffer: VkBuffer,
    bindCount: u32,
    pBinds: [*]const VkSparseMemoryBind,
};

pub const VkBindSparseInfo = extern struct {
    sType: VkStructureType = 7,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?[*]const VkSemaphore = null,
    bufferBindCount: u32 = 0,
    pBufferBinds: ?[*]const VkSparseBufferMemoryBindInfo = null,
    imageOpaqueBindCount: u32 = 0,
    pImageOpaqueBinds: ?*const anyopaque = null,
    imageBindCount: u32 = 0,
    pImageBinds: ?*const anyopaque = null,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?[*]const VkSemaphore = null,
};

pub const VkMemoryAllocateFlagsInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkMemoryAllocateFlags = 0,
    deviceMask: u32 = 0,
};

pub const VkMemoryAllocateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    allocationSize: VkDeviceSize = 0,
    memoryTypeIndex: u32 = 0,
};

pub const VkMappedMemoryRange = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
    pNext: ?*const anyopaque = null,
    memory: VkDeviceMemory = VK_NULL_HANDLE,
    offset: VkDeviceSize = 0,
    size: VkDeviceSize = VK_WHOLE_SIZE,
};

pub const VkBufferDeviceAddressInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
    pNext: ?*const anyopaque = null,
    buffer: VkBuffer = VK_NULL_HANDLE,
};

pub const VkBufferCopy = extern struct {
    srcOffset: VkDeviceSize = 0,
    dstOffset: VkDeviceSize = 0,
    size: VkDeviceSize = 0,
};

pub const VkShaderModuleCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    codeSize: usize = 0,
    pCode: [*]const u32,
};

pub const VkPushConstantRange = extern struct {
    stageFlags: VkShaderStageFlags = 0,
    offset: u32 = 0,
    size: u32 = 0,
};

pub const VkPipelineLayoutCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    setLayoutCount: u32 = 0,
    pSetLayouts: ?[*]const VkDescriptorSetLayout = null,
    pushConstantRangeCount: u32 = 0,
    pPushConstantRanges: ?[*]const VkPushConstantRange = null,
};

pub const VkPipelineCacheCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    initialDataSize: usize = 0,
    pInitialData: ?*const anyopaque = null,
};

pub const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
    pNext: ?*anyopaque = null,
    requiredSubgroupSize: u32 = 0,
};

pub const VkPipelineShaderStageCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkPipelineShaderStageCreateFlags = 0,
    stage: VkShaderStageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    module: VkShaderModule = VK_NULL_HANDLE,
    pName: [*:0]const u8 = "main",
    pSpecializationInfo: ?*const anyopaque = null,
};

pub const VkComputePipelineCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkPipelineCreateFlags = 0,
    stage: VkPipelineShaderStageCreateInfo = .{},
    layout: VkPipelineLayout = VK_NULL_HANDLE,
    basePipelineHandle: VkPipeline = VK_NULL_HANDLE,
    basePipelineIndex: i32 = -1,
};

pub const VkCommandPoolCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkCommandPoolCreateFlags = 0,
    queueFamilyIndex: u32 = 0,
};

pub const VkCommandBufferAllocateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    commandPool: VkCommandPool = VK_NULL_HANDLE,
    level: i32 = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    commandBufferCount: u32 = 0,
};

pub const VkCommandBufferBeginInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkCommandBufferUsageFlags = 0,
    pInheritanceInfo: ?*const anyopaque = null,
};

pub const VkQueryPoolCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queryType: i32 = VK_QUERY_TYPE_TIMESTAMP,
    queryCount: u32 = 0,
    pipelineStatistics: VkQueryPipelineStatisticFlags = 0,
};

pub const VkSemaphoreTypeCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    semaphoreType: i32 = VK_SEMAPHORE_TYPE_TIMELINE,
    initialValue: u64 = 0,
};

pub const VkSemaphoreCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
};

pub const VkTimelineSemaphoreSubmitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreValueCount: u32 = 0,
    pWaitSemaphoreValues: ?[*]const u64 = null,
    signalSemaphoreValueCount: u32 = 0,
    pSignalSemaphoreValues: ?[*]const u64 = null,
};

pub const VkSemaphoreWaitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkSemaphoreWaitFlags = 0,
    semaphoreCount: u32 = 0,
    pSemaphores: [*]const VkSemaphore,
    pValues: [*]const u64,
};

pub const VkMemoryBarrier = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    pNext: ?*const anyopaque = null,
    srcAccessMask: VkAccessFlags = 0,
    dstAccessMask: VkAccessFlags = 0,
};

pub const VkSubmitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?[*]const VkSemaphore = null,
    pWaitDstStageMask: ?[*]const VkPipelineStageFlags = null,
    commandBufferCount: u32 = 0,
    pCommandBuffers: ?[*]const VkCommandBuffer = null,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?[*]const VkSemaphore = null,
};

pub const VkMemoryBarrier2 = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
    pNext: ?*const anyopaque = null,
    srcStageMask: VkPipelineStageFlags2 = 0,
    srcAccessMask: VkAccessFlags2 = 0,
    dstStageMask: VkPipelineStageFlags2 = 0,
    dstAccessMask: VkAccessFlags2 = 0,
};

pub const VkDependencyInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
    pNext: ?*const anyopaque = null,
    dependencyFlags: VkDependencyFlags = 0,
    memoryBarrierCount: u32 = 0,
    pMemoryBarriers: ?[*]const VkMemoryBarrier2 = null,
    bufferMemoryBarrierCount: u32 = 0,
    pBufferMemoryBarriers: ?*const anyopaque = null,
    imageMemoryBarrierCount: u32 = 0,
    pImageMemoryBarriers: ?*const anyopaque = null,
};

pub const VkCommandBufferSubmitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    commandBuffer: VkCommandBuffer,
    deviceMask: u32 = 0,
};

pub const VkSemaphoreSubmitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    semaphore: VkSemaphore = VK_NULL_HANDLE,
    value: u64 = 0,
    stageMask: VkPipelineStageFlags2 = 0,
    deviceIndex: u32 = 0,
};

pub const VkSubmitInfo2 = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
    pNext: ?*const anyopaque = null,
    flags: VkSubmitFlags = 0,
    waitSemaphoreInfoCount: u32 = 0,
    pWaitSemaphoreInfos: ?[*]const VkSemaphoreSubmitInfo = null,
    commandBufferInfoCount: u32 = 0,
    pCommandBufferInfos: ?[*]const VkCommandBufferSubmitInfo = null,
    signalSemaphoreInfoCount: u32 = 0,
    pSignalSemaphoreInfos: ?[*]const VkSemaphoreSubmitInfo = null,
};

// Vulkan C ABI function pointer types.
pub const PFN_vkVoidFunction = *const fn () callconv(VKAPI_CALL) void;
pub const PFN_vkGetInstanceProcAddr = *const fn (?VkInstance, [*:0]const u8) callconv(VKAPI_CALL) ?PFN_vkVoidFunction;
pub const PFN_vkGetDeviceProcAddr = *const fn (VkDevice, [*:0]const u8) callconv(VKAPI_CALL) ?PFN_vkVoidFunction;
pub const PFN_vkEnumerateInstanceVersion = *const fn (*u32) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCreateInstance = *const fn (*const VkInstanceCreateInfo, ?*const anyopaque, *VkInstance) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyInstance = *const fn (VkInstance, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkEnumeratePhysicalDevices = *const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkGetPhysicalDeviceProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties) callconv(VKAPI_CALL) void;
pub const PFN_vkGetPhysicalDeviceProperties2 = *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties2) callconv(VKAPI_CALL) void;
pub const PFN_vkGetPhysicalDeviceFeatures2 = *const fn (VkPhysicalDevice, *VkPhysicalDeviceFeatures2) callconv(VKAPI_CALL) void;
pub const PFN_vkGetPhysicalDeviceMemoryProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceMemoryProperties) callconv(VKAPI_CALL) void;
pub const PFN_vkGetPhysicalDeviceMemoryProperties2 = *const fn (VkPhysicalDevice, *VkPhysicalDeviceMemoryProperties2) callconv(VKAPI_CALL) void;
pub const PFN_vkGetPhysicalDeviceQueueFamilyProperties = *const fn (VkPhysicalDevice, *u32, ?[*]VkQueueFamilyProperties) callconv(VKAPI_CALL) void;
pub const PFN_vkEnumerateDeviceExtensionProperties = *const fn (VkPhysicalDevice, ?[*:0]const u8, *u32, ?[*]VkExtensionProperties) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = *const fn (VkPhysicalDevice, *u32, ?[*]VkCooperativeMatrixPropertiesKHR) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCreateDevice = *const fn (VkPhysicalDevice, *const VkDeviceCreateInfo, ?*const anyopaque, *VkDevice) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyDevice = *const fn (VkDevice, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkGetDeviceQueue = *const fn (VkDevice, u32, u32, *VkQueue) callconv(VKAPI_CALL) void;
pub const PFN_vkDeviceWaitIdle = *const fn (VkDevice) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkQueueWaitIdle = *const fn (VkQueue) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkQueueBindSparse = *const fn (VkQueue, u32, [*]const VkBindSparseInfo, VkFence) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCreateBuffer = *const fn (VkDevice, *const VkBufferCreateInfo, ?*const anyopaque, *VkBuffer) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyBuffer = *const fn (VkDevice, VkBuffer, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkGetBufferMemoryRequirements = *const fn (VkDevice, VkBuffer, *VkMemoryRequirements) callconv(VKAPI_CALL) void;
pub const PFN_vkBindBufferMemory = *const fn (VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkGetBufferDeviceAddress = *const fn (VkDevice, *const VkBufferDeviceAddressInfo) callconv(VKAPI_CALL) VkDeviceAddress;
pub const PFN_vkAllocateMemory = *const fn (VkDevice, *const VkMemoryAllocateInfo, ?*const anyopaque, *VkDeviceMemory) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkFreeMemory = *const fn (VkDevice, VkDeviceMemory, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkMapMemory = *const fn (VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *?*anyopaque) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkUnmapMemory = *const fn (VkDevice, VkDeviceMemory) callconv(VKAPI_CALL) void;
pub const PFN_vkFlushMappedMemoryRanges = *const fn (VkDevice, u32, [*]const VkMappedMemoryRange) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkInvalidateMappedMemoryRanges = *const fn (VkDevice, u32, [*]const VkMappedMemoryRange) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkGetMemoryHostPointerPropertiesEXT = *const fn (VkDevice, VkExternalMemoryHandleTypeFlags, *const anyopaque, *VkMemoryHostPointerPropertiesEXT) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkGetMemoryWin32HandleKHR = *const fn (VkDevice, *const VkMemoryGetWin32HandleInfoKHR, *?*anyopaque) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCreateShaderModule = *const fn (VkDevice, *const VkShaderModuleCreateInfo, ?*const anyopaque, *VkShaderModule) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyShaderModule = *const fn (VkDevice, VkShaderModule, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkCreatePipelineLayout = *const fn (VkDevice, *const VkPipelineLayoutCreateInfo, ?*const anyopaque, *VkPipelineLayout) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyPipelineLayout = *const fn (VkDevice, VkPipelineLayout, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkCreatePipelineCache = *const fn (VkDevice, *const VkPipelineCacheCreateInfo, ?*const anyopaque, *VkPipelineCache) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyPipelineCache = *const fn (VkDevice, VkPipelineCache, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkGetPipelineCacheData = *const fn (VkDevice, VkPipelineCache, *usize, ?*anyopaque) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCreateComputePipelines = *const fn (VkDevice, VkPipelineCache, u32, [*]const VkComputePipelineCreateInfo, ?*const anyopaque, [*]VkPipeline) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyPipeline = *const fn (VkDevice, VkPipeline, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkGetPipelineExecutablePropertiesKHR = *const fn (VkDevice, *const VkPipelineInfoKHR, *u32, ?[*]VkPipelineExecutablePropertiesKHR) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkGetPipelineExecutableStatisticsKHR = *const fn (VkDevice, *const VkPipelineExecutableInfoKHR, *u32, ?[*]VkPipelineExecutableStatisticKHR) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkGetPipelineExecutableInternalRepresentationsKHR = *const fn (VkDevice, *const VkPipelineExecutableInfoKHR, *u32, ?[*]VkPipelineExecutableInternalRepresentationKHR) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCreateCommandPool = *const fn (VkDevice, *const VkCommandPoolCreateInfo, ?*const anyopaque, *VkCommandPool) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyCommandPool = *const fn (VkDevice, VkCommandPool, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkResetCommandPool = *const fn (VkDevice, VkCommandPool, VkFlags) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkAllocateCommandBuffers = *const fn (VkDevice, *const VkCommandBufferAllocateInfo, [*]VkCommandBuffer) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkBeginCommandBuffer = *const fn (VkCommandBuffer, *const VkCommandBufferBeginInfo) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkEndCommandBuffer = *const fn (VkCommandBuffer) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCmdBindPipeline = *const fn (VkCommandBuffer, i32, VkPipeline) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdPushConstants = *const fn (VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, u32, u32, *const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdDispatch = *const fn (VkCommandBuffer, u32, u32, u32) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdDispatchIndirect = *const fn (VkCommandBuffer, VkBuffer, VkDeviceSize) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdCopyBuffer = *const fn (VkCommandBuffer, VkBuffer, VkBuffer, u32, [*]const VkBufferCopy) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdPipelineBarrier = *const fn (VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, u32, ?[*]const VkMemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdPipelineBarrier2 = *const fn (VkCommandBuffer, *const VkDependencyInfo) callconv(VKAPI_CALL) void;
pub const PFN_vkQueueSubmit = *const fn (VkQueue, u32, [*]const VkSubmitInfo, VkFence) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkQueueSubmit2 = *const fn (VkQueue, u32, [*]const VkSubmitInfo2, VkFence) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCreateSemaphore = *const fn (VkDevice, *const VkSemaphoreCreateInfo, ?*const anyopaque, *VkSemaphore) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroySemaphore = *const fn (VkDevice, VkSemaphore, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkWaitSemaphores = *const fn (VkDevice, *const VkSemaphoreWaitInfo, u64) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkCreateQueryPool = *const fn (VkDevice, *const VkQueryPoolCreateInfo, ?*const anyopaque, *VkQueryPool) callconv(VKAPI_CALL) VkResult;
pub const PFN_vkDestroyQueryPool = *const fn (VkDevice, VkQueryPool, ?*const anyopaque) callconv(VKAPI_CALL) void;
pub const PFN_vkResetQueryPool = *const fn (VkDevice, VkQueryPool, u32, u32) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdResetQueryPool = *const fn (VkCommandBuffer, VkQueryPool, u32, u32) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdWriteTimestamp = *const fn (VkCommandBuffer, VkPipelineStageFlags, VkQueryPool, u32) callconv(VKAPI_CALL) void;
pub const PFN_vkCmdWriteTimestamp2 = *const fn (VkCommandBuffer, VkPipelineStageFlags2, VkQueryPool, u32) callconv(VKAPI_CALL) void;
pub const PFN_vkGetQueryPoolResults = *const fn (VkDevice, VkQueryPool, u32, u32, usize, *anyopaque, VkDeviceSize, VkQueryResultFlags) callconv(VKAPI_CALL) VkResult;

fn loadInstProc(get_proc: PFN_vkGetInstanceProcAddr, inst: ?VkInstance, comptime T: type, name: [*:0]const u8) ?T {
    const raw = get_proc(inst, name) orelse return null;
    return @ptrCast(raw);
}

fn loadDevProc(get_proc: PFN_vkGetDeviceProcAddr, dev: VkDevice, comptime T: type, name: [*:0]const u8) ?T {
    const raw = get_proc(dev, name) orelse return null;
    return @ptrCast(raw);
}

pub const Loader = struct {
    lib: os.Lib,
    getInstanceProcAddr: PFN_vkGetInstanceProcAddr,
    enumerateInstanceVersion: ?PFN_vkEnumerateInstanceVersion,
    createInstance: PFN_vkCreateInstance,

    pub fn open() ?Loader {
        const names: []const [*:0]const u8 = if (comptime builtin.os.tag == .windows)
            &.{"vulkan-1.dll"}
        else if (comptime builtin.os.tag == .macos)
            &.{ "libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib" }
        else
            &.{ "libvulkan.so.1", "libvulkan.so" };

        const lib = os.Lib.open(names) orelse return null;
        const gipa = lib.sym(PFN_vkGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse {
            lib.close();
            return null;
        };
        const ci = loadInstProc(gipa, null, PFN_vkCreateInstance, "vkCreateInstance") orelse {
            lib.close();
            return null;
        };
        return .{
            .lib = lib,
            .getInstanceProcAddr = gipa,
            .enumerateInstanceVersion = loadInstProc(gipa, null, PFN_vkEnumerateInstanceVersion, "vkEnumerateInstanceVersion"),
            .createInstance = ci,
        };
    }

    pub fn close(self: Loader) void {
        self.lib.close();
    }
};

pub const InstanceDispatch = struct {
    destroyInstance: PFN_vkDestroyInstance,
    enumeratePhysicalDevices: PFN_vkEnumeratePhysicalDevices,
    getPhysicalDeviceProperties: PFN_vkGetPhysicalDeviceProperties,
    getPhysicalDeviceProperties2: PFN_vkGetPhysicalDeviceProperties2,
    getPhysicalDeviceFeatures2: PFN_vkGetPhysicalDeviceFeatures2,
    getPhysicalDeviceMemoryProperties: PFN_vkGetPhysicalDeviceMemoryProperties,
    getPhysicalDeviceMemoryProperties2: ?PFN_vkGetPhysicalDeviceMemoryProperties2 = null,
    getPhysicalDeviceQueueFamilyProperties: PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    enumerateDeviceExtensionProperties: PFN_vkEnumerateDeviceExtensionProperties,
    createDevice: PFN_vkCreateDevice,
    getDeviceProcAddr: PFN_vkGetDeviceProcAddr,
    getPhysicalDeviceCooperativeMatrixPropertiesKHR: ?PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR,

    pub fn load(gipa: PFN_vkGetInstanceProcAddr, instance: VkInstance) ?InstanceDispatch {
        return .{
            .destroyInstance = loadInstProc(gipa, instance, PFN_vkDestroyInstance, "vkDestroyInstance") orelse return null,
            .enumeratePhysicalDevices = loadInstProc(gipa, instance, PFN_vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") orelse return null,
            .getPhysicalDeviceProperties = loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties") orelse return null,
            .getPhysicalDeviceProperties2 = loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2") orelse
                loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2KHR") orelse return null,
            .getPhysicalDeviceFeatures2 = loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceFeatures2, "vkGetPhysicalDeviceFeatures2") orelse
                loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceFeatures2, "vkGetPhysicalDeviceFeatures2KHR") orelse return null,
            .getPhysicalDeviceMemoryProperties = loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") orelse return null,
            .getPhysicalDeviceMemoryProperties2 = loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceMemoryProperties2, "vkGetPhysicalDeviceMemoryProperties2") orelse
                loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceMemoryProperties2, "vkGetPhysicalDeviceMemoryProperties2KHR"),
            .getPhysicalDeviceQueueFamilyProperties = loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties") orelse return null,
            .enumerateDeviceExtensionProperties = loadInstProc(gipa, instance, PFN_vkEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties") orelse return null,
            .createDevice = loadInstProc(gipa, instance, PFN_vkCreateDevice, "vkCreateDevice") orelse return null,
            .getDeviceProcAddr = loadInstProc(gipa, instance, PFN_vkGetDeviceProcAddr, "vkGetDeviceProcAddr") orelse return null,
            .getPhysicalDeviceCooperativeMatrixPropertiesKHR = loadInstProc(gipa, instance, PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"),
        };
    }
};

pub const DeviceDispatch = struct {
    destroyDevice: PFN_vkDestroyDevice,
    getDeviceQueue: PFN_vkGetDeviceQueue,
    deviceWaitIdle: PFN_vkDeviceWaitIdle,
    queueWaitIdle: PFN_vkQueueWaitIdle,
    queueBindSparse: ?PFN_vkQueueBindSparse,
    createBuffer: PFN_vkCreateBuffer,
    destroyBuffer: PFN_vkDestroyBuffer,
    getBufferMemoryRequirements: PFN_vkGetBufferMemoryRequirements,
    bindBufferMemory: PFN_vkBindBufferMemory,
    getBufferDeviceAddress: PFN_vkGetBufferDeviceAddress,
    allocateMemory: PFN_vkAllocateMemory,
    freeMemory: PFN_vkFreeMemory,
    mapMemory: PFN_vkMapMemory,
    unmapMemory: PFN_vkUnmapMemory,
    flushMappedMemoryRanges: PFN_vkFlushMappedMemoryRanges,
    invalidateMappedMemoryRanges: PFN_vkInvalidateMappedMemoryRanges,
    createShaderModule: PFN_vkCreateShaderModule,
    destroyShaderModule: PFN_vkDestroyShaderModule,
    createPipelineLayout: PFN_vkCreatePipelineLayout,
    destroyPipelineLayout: PFN_vkDestroyPipelineLayout,
    createPipelineCache: PFN_vkCreatePipelineCache,
    destroyPipelineCache: PFN_vkDestroyPipelineCache,
    getPipelineCacheData: PFN_vkGetPipelineCacheData,
    createComputePipelines: PFN_vkCreateComputePipelines,
    destroyPipeline: PFN_vkDestroyPipeline,
    createCommandPool: PFN_vkCreateCommandPool,
    destroyCommandPool: PFN_vkDestroyCommandPool,
    resetCommandPool: PFN_vkResetCommandPool,
    allocateCommandBuffers: PFN_vkAllocateCommandBuffers,
    beginCommandBuffer: PFN_vkBeginCommandBuffer,
    endCommandBuffer: PFN_vkEndCommandBuffer,
    cmdBindPipeline: PFN_vkCmdBindPipeline,
    cmdPushConstants: PFN_vkCmdPushConstants,
    cmdDispatch: PFN_vkCmdDispatch,
    cmdDispatchIndirect: PFN_vkCmdDispatchIndirect,
    cmdCopyBuffer: PFN_vkCmdCopyBuffer,
    cmdPipelineBarrier: PFN_vkCmdPipelineBarrier,
    cmdPipelineBarrier2: ?PFN_vkCmdPipelineBarrier2,
    queueSubmit: PFN_vkQueueSubmit,
    queueSubmit2: ?PFN_vkQueueSubmit2,
    createSemaphore: PFN_vkCreateSemaphore,
    destroySemaphore: PFN_vkDestroySemaphore,
    waitSemaphores: PFN_vkWaitSemaphores,
    createQueryPool: PFN_vkCreateQueryPool,
    destroyQueryPool: PFN_vkDestroyQueryPool,
    resetQueryPool: ?PFN_vkResetQueryPool,
    cmdResetQueryPool: PFN_vkCmdResetQueryPool,
    cmdWriteTimestamp: PFN_vkCmdWriteTimestamp,
    cmdWriteTimestamp2: ?PFN_vkCmdWriteTimestamp2,
    getQueryPoolResults: PFN_vkGetQueryPoolResults,
    getMemoryHostPointerPropertiesEXT: ?PFN_vkGetMemoryHostPointerPropertiesEXT,
    getMemoryWin32HandleKHR: ?PFN_vkGetMemoryWin32HandleKHR,
    getPipelineExecutablePropertiesKHR: ?PFN_vkGetPipelineExecutablePropertiesKHR,
    getPipelineExecutableStatisticsKHR: ?PFN_vkGetPipelineExecutableStatisticsKHR,
    getPipelineExecutableInternalRepresentationsKHR: ?PFN_vkGetPipelineExecutableInternalRepresentationsKHR,

    pub fn load(gdpa: PFN_vkGetDeviceProcAddr, device: VkDevice) ?DeviceDispatch {
        return .{
            .destroyDevice = loadDevProc(gdpa, device, PFN_vkDestroyDevice, "vkDestroyDevice") orelse return null,
            .getDeviceQueue = loadDevProc(gdpa, device, PFN_vkGetDeviceQueue, "vkGetDeviceQueue") orelse return null,
            .deviceWaitIdle = loadDevProc(gdpa, device, PFN_vkDeviceWaitIdle, "vkDeviceWaitIdle") orelse return null,
            .queueWaitIdle = loadDevProc(gdpa, device, PFN_vkQueueWaitIdle, "vkQueueWaitIdle") orelse return null,
            .queueBindSparse = loadDevProc(gdpa, device, PFN_vkQueueBindSparse, "vkQueueBindSparse"),
            .createBuffer = loadDevProc(gdpa, device, PFN_vkCreateBuffer, "vkCreateBuffer") orelse return null,
            .destroyBuffer = loadDevProc(gdpa, device, PFN_vkDestroyBuffer, "vkDestroyBuffer") orelse return null,
            .getBufferMemoryRequirements = loadDevProc(gdpa, device, PFN_vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements") orelse return null,
            .bindBufferMemory = loadDevProc(gdpa, device, PFN_vkBindBufferMemory, "vkBindBufferMemory") orelse return null,
            .getBufferDeviceAddress = loadDevProc(gdpa, device, PFN_vkGetBufferDeviceAddress, "vkGetBufferDeviceAddress") orelse
                loadDevProc(gdpa, device, PFN_vkGetBufferDeviceAddress, "vkGetBufferDeviceAddressKHR") orelse return null,
            .allocateMemory = loadDevProc(gdpa, device, PFN_vkAllocateMemory, "vkAllocateMemory") orelse return null,
            .freeMemory = loadDevProc(gdpa, device, PFN_vkFreeMemory, "vkFreeMemory") orelse return null,
            .mapMemory = loadDevProc(gdpa, device, PFN_vkMapMemory, "vkMapMemory") orelse return null,
            .unmapMemory = loadDevProc(gdpa, device, PFN_vkUnmapMemory, "vkUnmapMemory") orelse return null,
            .flushMappedMemoryRanges = loadDevProc(gdpa, device, PFN_vkFlushMappedMemoryRanges, "vkFlushMappedMemoryRanges") orelse return null,
            .invalidateMappedMemoryRanges = loadDevProc(gdpa, device, PFN_vkInvalidateMappedMemoryRanges, "vkInvalidateMappedMemoryRanges") orelse return null,
            .createShaderModule = loadDevProc(gdpa, device, PFN_vkCreateShaderModule, "vkCreateShaderModule") orelse return null,
            .destroyShaderModule = loadDevProc(gdpa, device, PFN_vkDestroyShaderModule, "vkDestroyShaderModule") orelse return null,
            .createPipelineLayout = loadDevProc(gdpa, device, PFN_vkCreatePipelineLayout, "vkCreatePipelineLayout") orelse return null,
            .destroyPipelineLayout = loadDevProc(gdpa, device, PFN_vkDestroyPipelineLayout, "vkDestroyPipelineLayout") orelse return null,
            .createPipelineCache = loadDevProc(gdpa, device, PFN_vkCreatePipelineCache, "vkCreatePipelineCache") orelse return null,
            .destroyPipelineCache = loadDevProc(gdpa, device, PFN_vkDestroyPipelineCache, "vkDestroyPipelineCache") orelse return null,
            .getPipelineCacheData = loadDevProc(gdpa, device, PFN_vkGetPipelineCacheData, "vkGetPipelineCacheData") orelse return null,
            .createComputePipelines = loadDevProc(gdpa, device, PFN_vkCreateComputePipelines, "vkCreateComputePipelines") orelse return null,
            .destroyPipeline = loadDevProc(gdpa, device, PFN_vkDestroyPipeline, "vkDestroyPipeline") orelse return null,
            .createCommandPool = loadDevProc(gdpa, device, PFN_vkCreateCommandPool, "vkCreateCommandPool") orelse return null,
            .destroyCommandPool = loadDevProc(gdpa, device, PFN_vkDestroyCommandPool, "vkDestroyCommandPool") orelse return null,
            .resetCommandPool = loadDevProc(gdpa, device, PFN_vkResetCommandPool, "vkResetCommandPool") orelse return null,
            .allocateCommandBuffers = loadDevProc(gdpa, device, PFN_vkAllocateCommandBuffers, "vkAllocateCommandBuffers") orelse return null,
            .beginCommandBuffer = loadDevProc(gdpa, device, PFN_vkBeginCommandBuffer, "vkBeginCommandBuffer") orelse return null,
            .endCommandBuffer = loadDevProc(gdpa, device, PFN_vkEndCommandBuffer, "vkEndCommandBuffer") orelse return null,
            .cmdBindPipeline = loadDevProc(gdpa, device, PFN_vkCmdBindPipeline, "vkCmdBindPipeline") orelse return null,
            .cmdPushConstants = loadDevProc(gdpa, device, PFN_vkCmdPushConstants, "vkCmdPushConstants") orelse return null,
            .cmdDispatch = loadDevProc(gdpa, device, PFN_vkCmdDispatch, "vkCmdDispatch") orelse return null,
            .cmdDispatchIndirect = loadDevProc(gdpa, device, PFN_vkCmdDispatchIndirect, "vkCmdDispatchIndirect") orelse return null,
            .cmdCopyBuffer = loadDevProc(gdpa, device, PFN_vkCmdCopyBuffer, "vkCmdCopyBuffer") orelse return null,
            .cmdPipelineBarrier = loadDevProc(gdpa, device, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier") orelse return null,
            .cmdPipelineBarrier2 = loadDevProc(gdpa, device, PFN_vkCmdPipelineBarrier2, "vkCmdPipelineBarrier2") orelse
                loadDevProc(gdpa, device, PFN_vkCmdPipelineBarrier2, "vkCmdPipelineBarrier2KHR"),
            .queueSubmit = loadDevProc(gdpa, device, PFN_vkQueueSubmit, "vkQueueSubmit") orelse return null,
            .queueSubmit2 = loadDevProc(gdpa, device, PFN_vkQueueSubmit2, "vkQueueSubmit2") orelse
                loadDevProc(gdpa, device, PFN_vkQueueSubmit2, "vkQueueSubmit2KHR"),
            .createSemaphore = loadDevProc(gdpa, device, PFN_vkCreateSemaphore, "vkCreateSemaphore") orelse return null,
            .destroySemaphore = loadDevProc(gdpa, device, PFN_vkDestroySemaphore, "vkDestroySemaphore") orelse return null,
            .waitSemaphores = loadDevProc(gdpa, device, PFN_vkWaitSemaphores, "vkWaitSemaphores") orelse
                loadDevProc(gdpa, device, PFN_vkWaitSemaphores, "vkWaitSemaphoresKHR") orelse return null,
            .createQueryPool = loadDevProc(gdpa, device, PFN_vkCreateQueryPool, "vkCreateQueryPool") orelse return null,
            .destroyQueryPool = loadDevProc(gdpa, device, PFN_vkDestroyQueryPool, "vkDestroyQueryPool") orelse return null,
            .resetQueryPool = loadDevProc(gdpa, device, PFN_vkResetQueryPool, "vkResetQueryPool") orelse
                loadDevProc(gdpa, device, PFN_vkResetQueryPool, "vkResetQueryPoolEXT"),
            .cmdResetQueryPool = loadDevProc(gdpa, device, PFN_vkCmdResetQueryPool, "vkCmdResetQueryPool") orelse return null,
            .cmdWriteTimestamp = loadDevProc(gdpa, device, PFN_vkCmdWriteTimestamp, "vkCmdWriteTimestamp") orelse return null,
            .cmdWriteTimestamp2 = loadDevProc(gdpa, device, PFN_vkCmdWriteTimestamp2, "vkCmdWriteTimestamp2") orelse
                loadDevProc(gdpa, device, PFN_vkCmdWriteTimestamp2, "vkCmdWriteTimestamp2KHR"),
            .getQueryPoolResults = loadDevProc(gdpa, device, PFN_vkGetQueryPoolResults, "vkGetQueryPoolResults") orelse return null,
            .getMemoryHostPointerPropertiesEXT = loadDevProc(gdpa, device, PFN_vkGetMemoryHostPointerPropertiesEXT, "vkGetMemoryHostPointerPropertiesEXT"),
            .getMemoryWin32HandleKHR = loadDevProc(gdpa, device, PFN_vkGetMemoryWin32HandleKHR, "vkGetMemoryWin32HandleKHR"),
            .getPipelineExecutablePropertiesKHR = loadDevProc(gdpa, device, PFN_vkGetPipelineExecutablePropertiesKHR, "vkGetPipelineExecutablePropertiesKHR"),
            .getPipelineExecutableStatisticsKHR = loadDevProc(gdpa, device, PFN_vkGetPipelineExecutableStatisticsKHR, "vkGetPipelineExecutableStatisticsKHR"),
            .getPipelineExecutableInternalRepresentationsKHR = loadDevProc(gdpa, device, PFN_vkGetPipelineExecutableInternalRepresentationsKHR, "vkGetPipelineExecutableInternalRepresentationsKHR"),
        };
    }
};

test "shader atomic float feature struct layout" {
    const f = VkPhysicalDeviceShaderAtomicFloatFeaturesEXT{};
    try std.testing.expectEqual(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT, f.sType);
    try std.testing.expectEqual(@as(?*anyopaque, null), f.pNext);
    try std.testing.expectEqual(@as(VkBool32, 0), f.shaderBufferFloat32AtomicAdd);
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT));
}

test "indirect dispatch constants and device dispatch layout" {
    try std.testing.expectEqual(@as(VkBufferUsageFlags, 0x100), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    try std.testing.expectEqual(@as(VkPipelineStageFlags, 0x2), VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
    try std.testing.expectEqual(@as(VkAccessFlags, 0x1), VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
    try std.testing.expectEqual(@as(VkPipelineStageFlags2, 0x2), VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);
    try std.testing.expectEqual(@as(VkAccessFlags2, 0x1), VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    try std.testing.expect(@hasField(DeviceDispatch, "cmdDispatchIndirect"));
    try std.testing.expectEqual(PFN_vkCmdDispatchIndirect, @FieldType(DeviceDispatch, "cmdDispatchIndirect"));
}

test "device dispatch load resolves vkCmdDispatchIndirect" {
    const Mock = struct {
        var saw_indirect: bool = false;
        fn dummy() callconv(VKAPI_CALL) void {}
        fn getProc(_: VkDevice, name: [*:0]const u8) callconv(VKAPI_CALL) ?PFN_vkVoidFunction {
            if (std.mem.eql(u8, std.mem.span(name), "vkCmdDispatchIndirect")) {
                saw_indirect = true;
            }
            return &dummy;
        }
    };
    Mock.saw_indirect = false;
    var dummy_dev: u8 = 0;
    const dev: VkDevice = @ptrCast(&dummy_dev);
    const dd = DeviceDispatch.load(&Mock.getProc, dev);
    try std.testing.expect(dd != null);
    try std.testing.expect(Mock.saw_indirect);
}
