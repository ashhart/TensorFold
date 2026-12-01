//! Vulkan memory property and budget ABI structures.
const vk = @import("vk.zig");

pub const VkMemoryType = extern struct {
    propertyFlags: vk.VkMemoryPropertyFlags = 0,
    heapIndex: u32 = 0,
};

pub const VkMemoryHeap = extern struct {
    size: vk.VkDeviceSize = 0,
    flags: vk.VkMemoryHeapFlags = 0,
};

pub const VkPhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32 = 0,
    memoryTypes: [vk.VK_MAX_MEMORY_TYPES]VkMemoryType = @splat(.{}),
    memoryHeapCount: u32 = 0,
    memoryHeaps: [vk.VK_MAX_MEMORY_HEAPS]VkMemoryHeap = @splat(.{}),
};

pub const VkPhysicalDeviceMemoryBudgetPropertiesEXT = extern struct {
    sType: vk.VkStructureType = 1000237000,
    pNext: ?*anyopaque = null,
    heapBudget: [vk.VK_MAX_MEMORY_HEAPS]vk.VkDeviceSize = @splat(0),
    heapUsage: [vk.VK_MAX_MEMORY_HEAPS]vk.VkDeviceSize = @splat(0),
};
pub const VkPhysicalDeviceMemoryProperties2 = extern struct {
    sType: vk.VkStructureType = 1000059006,
    pNext: ?*anyopaque = null,
    memoryProperties: VkPhysicalDeviceMemoryProperties = .{},
};
