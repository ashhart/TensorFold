//! vk implementation.
const builtin = @import("builtin");
const os = @import("os.zig");
const module_owner = @import("vk.zig");
const PFN_vkAllocateCommandBuffers = module_owner.PFN_vkAllocateCommandBuffers;
const PFN_vkAllocateMemory = module_owner.PFN_vkAllocateMemory;
const PFN_vkBeginCommandBuffer = module_owner.PFN_vkBeginCommandBuffer;
const PFN_vkBindBufferMemory = module_owner.PFN_vkBindBufferMemory;
const PFN_vkCmdBindPipeline = module_owner.PFN_vkCmdBindPipeline;
const PFN_vkCmdCopyBuffer = module_owner.PFN_vkCmdCopyBuffer;
const PFN_vkCmdDispatch = module_owner.PFN_vkCmdDispatch;
const PFN_vkCmdDispatchIndirect = module_owner.PFN_vkCmdDispatchIndirect;
const PFN_vkCmdPipelineBarrier = module_owner.PFN_vkCmdPipelineBarrier;
const PFN_vkCmdPipelineBarrier2 = module_owner.PFN_vkCmdPipelineBarrier2;
const PFN_vkCmdPushConstants = module_owner.PFN_vkCmdPushConstants;
const PFN_vkCmdResetQueryPool = module_owner.PFN_vkCmdResetQueryPool;
const PFN_vkCmdWriteTimestamp = module_owner.PFN_vkCmdWriteTimestamp;
const PFN_vkCmdWriteTimestamp2 = module_owner.PFN_vkCmdWriteTimestamp2;
const PFN_vkCreateBuffer = module_owner.PFN_vkCreateBuffer;
const PFN_vkCreateCommandPool = module_owner.PFN_vkCreateCommandPool;
const PFN_vkCreateComputePipelines = module_owner.PFN_vkCreateComputePipelines;
const PFN_vkCreateDevice = module_owner.PFN_vkCreateDevice;
const PFN_vkCreateInstance = module_owner.PFN_vkCreateInstance;
const PFN_vkCreatePipelineCache = module_owner.PFN_vkCreatePipelineCache;
const PFN_vkCreatePipelineLayout = module_owner.PFN_vkCreatePipelineLayout;
const PFN_vkCreateQueryPool = module_owner.PFN_vkCreateQueryPool;
const PFN_vkCreateSemaphore = module_owner.PFN_vkCreateSemaphore;
const PFN_vkCreateShaderModule = module_owner.PFN_vkCreateShaderModule;
const PFN_vkDestroyBuffer = module_owner.PFN_vkDestroyBuffer;
const PFN_vkDestroyCommandPool = module_owner.PFN_vkDestroyCommandPool;
const PFN_vkDestroyDevice = module_owner.PFN_vkDestroyDevice;
const PFN_vkDestroyInstance = module_owner.PFN_vkDestroyInstance;
const PFN_vkDestroyPipeline = module_owner.PFN_vkDestroyPipeline;
const PFN_vkDestroyPipelineCache = module_owner.PFN_vkDestroyPipelineCache;
const PFN_vkDestroyPipelineLayout = module_owner.PFN_vkDestroyPipelineLayout;
const PFN_vkDestroyQueryPool = module_owner.PFN_vkDestroyQueryPool;
const PFN_vkDestroySemaphore = module_owner.PFN_vkDestroySemaphore;
const PFN_vkDestroyShaderModule = module_owner.PFN_vkDestroyShaderModule;
const PFN_vkDeviceWaitIdle = module_owner.PFN_vkDeviceWaitIdle;
const PFN_vkEndCommandBuffer = module_owner.PFN_vkEndCommandBuffer;
const PFN_vkEnumerateDeviceExtensionProperties = module_owner.PFN_vkEnumerateDeviceExtensionProperties;
const PFN_vkEnumerateInstanceVersion = module_owner.PFN_vkEnumerateInstanceVersion;
const PFN_vkEnumeratePhysicalDevices = module_owner.PFN_vkEnumeratePhysicalDevices;
const PFN_vkFlushMappedMemoryRanges = module_owner.PFN_vkFlushMappedMemoryRanges;
const PFN_vkFreeMemory = module_owner.PFN_vkFreeMemory;
const PFN_vkGetBufferDeviceAddress = module_owner.PFN_vkGetBufferDeviceAddress;
const PFN_vkGetBufferMemoryRequirements = module_owner.PFN_vkGetBufferMemoryRequirements;
const PFN_vkGetDeviceProcAddr = module_owner.PFN_vkGetDeviceProcAddr;
const PFN_vkGetDeviceQueue = module_owner.PFN_vkGetDeviceQueue;
const PFN_vkGetInstanceProcAddr = module_owner.PFN_vkGetInstanceProcAddr;
const PFN_vkGetMemoryHostPointerPropertiesEXT = module_owner.PFN_vkGetMemoryHostPointerPropertiesEXT;
const PFN_vkGetMemoryWin32HandleKHR = module_owner.PFN_vkGetMemoryWin32HandleKHR;
const PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = module_owner.PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
const PFN_vkGetPhysicalDeviceFeatures2 = module_owner.PFN_vkGetPhysicalDeviceFeatures2;
const PFN_vkGetPhysicalDeviceMemoryProperties = module_owner.PFN_vkGetPhysicalDeviceMemoryProperties;
const PFN_vkGetPhysicalDeviceMemoryProperties2 = module_owner.PFN_vkGetPhysicalDeviceMemoryProperties2;
const PFN_vkGetPhysicalDeviceProperties = module_owner.PFN_vkGetPhysicalDeviceProperties;
const PFN_vkGetPhysicalDeviceProperties2 = module_owner.PFN_vkGetPhysicalDeviceProperties2;
const PFN_vkGetPhysicalDeviceQueueFamilyProperties = module_owner.PFN_vkGetPhysicalDeviceQueueFamilyProperties;
const PFN_vkGetPipelineCacheData = module_owner.PFN_vkGetPipelineCacheData;
const PFN_vkGetPipelineExecutableInternalRepresentationsKHR = module_owner.PFN_vkGetPipelineExecutableInternalRepresentationsKHR;
const PFN_vkGetPipelineExecutablePropertiesKHR = module_owner.PFN_vkGetPipelineExecutablePropertiesKHR;
const PFN_vkGetPipelineExecutableStatisticsKHR = module_owner.PFN_vkGetPipelineExecutableStatisticsKHR;
const PFN_vkInvalidateMappedMemoryRanges = module_owner.PFN_vkInvalidateMappedMemoryRanges;
const PFN_vkMapMemory = module_owner.PFN_vkMapMemory;
const PFN_vkQueueBindSparse = module_owner.PFN_vkQueueBindSparse;
const PFN_vkQueueSubmit = module_owner.PFN_vkQueueSubmit;
const PFN_vkQueueSubmit2 = module_owner.PFN_vkQueueSubmit2;
const PFN_vkQueueWaitIdle = module_owner.PFN_vkQueueWaitIdle;
const PFN_vkResetCommandPool = module_owner.PFN_vkResetCommandPool;
const PFN_vkResetQueryPool = module_owner.PFN_vkResetQueryPool;
const PFN_vkUnmapMemory = module_owner.PFN_vkUnmapMemory;
const PFN_vkWaitSemaphores = module_owner.PFN_vkWaitSemaphores;
const VKAPI_CALL = module_owner.VKAPI_CALL;
const VkBuffer = module_owner.VkBuffer;
const VkCommandBuffer = module_owner.VkCommandBuffer;
const VkDevice = module_owner.VkDevice;
const VkDeviceSize = module_owner.VkDeviceSize;
const VkInstance = module_owner.VkInstance;
const VkQueryPool = module_owner.VkQueryPool;
const VkQueryResultFlags = module_owner.VkQueryResultFlags;
const VkResult = module_owner.VkResult;
pub const PFN_vkCmdFillBuffer = *const fn (VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32) callconv(VKAPI_CALL) void;
pub const PFN_vkGetQueryPoolResults = *const fn (VkDevice, VkQueryPool, u32, u32, usize, *anyopaque, VkDeviceSize, VkQueryResultFlags) callconv(VKAPI_CALL) VkResult;

pub fn loadInstProc(get_proc: PFN_vkGetInstanceProcAddr, inst: ?VkInstance, comptime T: type, name: [*:0]const u8) ?T {
    const raw = get_proc(inst, name) orelse return null;
    return @ptrCast(raw);
}

pub fn loadDevProc(get_proc: PFN_vkGetDeviceProcAddr, dev: VkDevice, comptime T: type, name: [*:0]const u8) ?T {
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
    cmdFillBuffer: ?PFN_vkCmdFillBuffer = null,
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
            .cmdFillBuffer = loadDevProc(gdpa, device, PFN_vkCmdFillBuffer, "vkCmdFillBuffer"),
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
