//! vk implementation.
const std = @import("std");
const builtin = @import("builtin");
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

pub const VkInstance = *opaque {};

pub const VkPhysicalDevice = *opaque {};

pub const VkDevice = *opaque {};

pub const VkQueue = *opaque {};

pub const VkCommandBuffer = *opaque {};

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

pub const VK_PIPELINE_STAGE_HOST_BIT: VkPipelineStageFlags = 0x00004000;

pub const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkPipelineStageFlags = 0x00010000;

pub const VK_ACCESS_INDIRECT_COMMAND_READ_BIT: VkAccessFlags = 0x00000001;

pub const VK_ACCESS_SHADER_READ_BIT: VkAccessFlags = 0x00000020;

pub const VK_ACCESS_SHADER_WRITE_BIT: VkAccessFlags = 0x00000040;

pub const VK_ACCESS_TRANSFER_READ_BIT: VkAccessFlags = 0x00000800;

pub const VK_ACCESS_TRANSFER_WRITE_BIT: VkAccessFlags = 0x00001000;

pub const VK_ACCESS_HOST_READ_BIT: VkAccessFlags = 0x00002000;

pub const VK_ACCESS_HOST_WRITE_BIT: VkAccessFlags = 0x00004000;

pub const VK_ACCESS_MEMORY_READ_BIT: VkAccessFlags = 0x00008000;

pub const VK_ACCESS_MEMORY_WRITE_BIT: VkAccessFlags = 0x00010000;

pub const VK_PIPELINE_STAGE_2_NONE: VkPipelineStageFlags2 = 0;

pub const VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT: VkPipelineStageFlags2 = 0x00000001;

pub const VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT: VkPipelineStageFlags2 = 0x00000002;

pub const VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT: VkPipelineStageFlags2 = 0x00000800;

pub const VK_PIPELINE_STAGE_2_TRANSFER_BIT: VkPipelineStageFlags2 = 0x00001000;

pub const VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT: VkPipelineStageFlags2 = 0x00002000;

pub const VK_PIPELINE_STAGE_2_HOST_BIT: VkPipelineStageFlags2 = 0x00004000;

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
