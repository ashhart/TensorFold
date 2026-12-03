//! vk implementation.
const module_owner = @import("vk.zig");
const VK_LUID_SIZE = module_owner.VK_LUID_SIZE;
const VK_MAX_DESCRIPTION_SIZE = module_owner.VK_MAX_DESCRIPTION_SIZE;
const VK_MAX_DRIVER_INFO_SIZE = module_owner.VK_MAX_DRIVER_INFO_SIZE;
const VK_MAX_DRIVER_NAME_SIZE = module_owner.VK_MAX_DRIVER_NAME_SIZE;
const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE = module_owner.VK_MAX_PHYSICAL_DEVICE_NAME_SIZE;
const VK_NULL_HANDLE = module_owner.VK_NULL_HANDLE;
const VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR = module_owner.VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
const VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT = module_owner.VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
const VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT = module_owner.VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR = module_owner.VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR = module_owner.VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR = module_owner.VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
const VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR = module_owner.VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
const VK_UUID_SIZE = module_owner.VK_UUID_SIZE;
const VkBool32 = module_owner.VkBool32;
const VkDeviceSize = module_owner.VkDeviceSize;
const VkExternalMemoryHandleTypeFlags = module_owner.VkExternalMemoryHandleTypeFlags;
const VkPipeline = module_owner.VkPipeline;
const VkResolveModeFlags = module_owner.VkResolveModeFlags;
const VkSampleCountFlags = module_owner.VkSampleCountFlags;
const VkShaderStageFlags = module_owner.VkShaderStageFlags;
const VkStructureType = module_owner.VkStructureType;
const VkSubgroupFeatureFlags = module_owner.VkSubgroupFeatureFlags;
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
