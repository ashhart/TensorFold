//! vk implementation.
const module_owner = @import("vk.zig");
const VKAPI_CALL = module_owner.VKAPI_CALL;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY = module_owner.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT = module_owner.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
const VK_MAX_DESCRIPTION_SIZE = module_owner.VK_MAX_DESCRIPTION_SIZE;
const VK_NULL_HANDLE = module_owner.VK_NULL_HANDLE;
const VK_QUERY_TYPE_TIMESTAMP = module_owner.VK_QUERY_TYPE_TIMESTAMP;
const VK_SEMAPHORE_TYPE_TIMELINE = module_owner.VK_SEMAPHORE_TYPE_TIMELINE;
const VK_SHADER_STAGE_COMPUTE_BIT = module_owner.VK_SHADER_STAGE_COMPUTE_BIT;
const VK_SHARING_MODE_EXCLUSIVE = module_owner.VK_SHARING_MODE_EXCLUSIVE;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = module_owner.VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = module_owner.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = module_owner.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO = module_owner.VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
const VK_STRUCTURE_TYPE_DEPENDENCY_INFO = module_owner.VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
const VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO = module_owner.VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = module_owner.VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO = module_owner.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = module_owner.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER = module_owner.VK_STRUCTURE_TYPE_MEMORY_BARRIER;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 = module_owner.VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
const VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR = module_owner.VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR = module_owner.VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
const VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO = module_owner.VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
const VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
const VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO = module_owner.VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = module_owner.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
const VK_STRUCTURE_TYPE_SUBMIT_INFO = module_owner.VK_STRUCTURE_TYPE_SUBMIT_INFO;
const VK_STRUCTURE_TYPE_SUBMIT_INFO_2 = module_owner.VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
const VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO = module_owner.VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
const VK_WHOLE_SIZE = module_owner.VK_WHOLE_SIZE;
const VkAccessFlags = module_owner.VkAccessFlags;
const VkAccessFlags2 = module_owner.VkAccessFlags2;
const VkBool32 = module_owner.VkBool32;
const VkBuffer = module_owner.VkBuffer;
const VkBufferCreateFlags = module_owner.VkBufferCreateFlags;
const VkBufferUsageFlags = module_owner.VkBufferUsageFlags;
const VkCommandBuffer = module_owner.VkCommandBuffer;
const VkCommandBufferUsageFlags = module_owner.VkCommandBufferUsageFlags;
const VkCommandPool = module_owner.VkCommandPool;
const VkCommandPoolCreateFlags = module_owner.VkCommandPoolCreateFlags;
const VkCooperativeMatrixPropertiesKHR = module_owner.VkCooperativeMatrixPropertiesKHR;
const VkDependencyFlags = module_owner.VkDependencyFlags;
const VkDescriptorSetLayout = module_owner.VkDescriptorSetLayout;
const VkDevice = module_owner.VkDevice;
const VkDeviceAddress = module_owner.VkDeviceAddress;
const VkDeviceMemory = module_owner.VkDeviceMemory;
const VkDeviceSize = module_owner.VkDeviceSize;
const VkExtensionProperties = module_owner.VkExtensionProperties;
const VkExternalMemoryHandleTypeFlags = module_owner.VkExternalMemoryHandleTypeFlags;
const VkFence = module_owner.VkFence;
const VkFlags = module_owner.VkFlags;
const VkInstance = module_owner.VkInstance;
const VkInstanceCreateInfo = module_owner.VkInstanceCreateInfo;
const VkMemoryAllocateFlags = module_owner.VkMemoryAllocateFlags;
const VkMemoryHostPointerPropertiesEXT = module_owner.VkMemoryHostPointerPropertiesEXT;
const VkPhysicalDevice = module_owner.VkPhysicalDevice;
const VkPhysicalDeviceFeatures = module_owner.VkPhysicalDeviceFeatures;
const VkPhysicalDeviceFeatures2 = module_owner.VkPhysicalDeviceFeatures2;
const VkPhysicalDeviceMemoryProperties = module_owner.VkPhysicalDeviceMemoryProperties;
const VkPhysicalDeviceMemoryProperties2 = module_owner.VkPhysicalDeviceMemoryProperties2;
const VkPhysicalDeviceProperties = module_owner.VkPhysicalDeviceProperties;
const VkPhysicalDeviceProperties2 = module_owner.VkPhysicalDeviceProperties2;
const VkPipeline = module_owner.VkPipeline;
const VkPipelineCache = module_owner.VkPipelineCache;
const VkPipelineCreateFlags = module_owner.VkPipelineCreateFlags;
const VkPipelineExecutableInfoKHR = module_owner.VkPipelineExecutableInfoKHR;
const VkPipelineExecutablePropertiesKHR = module_owner.VkPipelineExecutablePropertiesKHR;
const VkPipelineExecutableStatisticKHR = module_owner.VkPipelineExecutableStatisticKHR;
const VkPipelineInfoKHR = module_owner.VkPipelineInfoKHR;
const VkPipelineLayout = module_owner.VkPipelineLayout;
const VkPipelineShaderStageCreateFlags = module_owner.VkPipelineShaderStageCreateFlags;
const VkPipelineStageFlags = module_owner.VkPipelineStageFlags;
const VkPipelineStageFlags2 = module_owner.VkPipelineStageFlags2;
const VkQueryPipelineStatisticFlags = module_owner.VkQueryPipelineStatisticFlags;
const VkQueryPool = module_owner.VkQueryPool;
const VkQueue = module_owner.VkQueue;
const VkQueueFamilyProperties = module_owner.VkQueueFamilyProperties;
const VkResult = module_owner.VkResult;
const VkSemaphore = module_owner.VkSemaphore;
const VkSemaphoreWaitFlags = module_owner.VkSemaphoreWaitFlags;
const VkShaderModule = module_owner.VkShaderModule;
const VkShaderStageFlags = module_owner.VkShaderStageFlags;
const VkStructureType = module_owner.VkStructureType;
const VkSubmitFlags = module_owner.VkSubmitFlags;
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
