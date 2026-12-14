//! vk implementation.
const std = @import("std");
const module_owner = @import("vk.zig");
const DeviceDispatch = module_owner.DeviceDispatch;
const PFN_vkCmdDispatchIndirect = module_owner.PFN_vkCmdDispatchIndirect;
const PFN_vkVoidFunction = module_owner.PFN_vkVoidFunction;
const VKAPI_CALL = module_owner.VKAPI_CALL;
const VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT = module_owner.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
const VK_ACCESS_INDIRECT_COMMAND_READ_BIT = module_owner.VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT = module_owner.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
const VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT = module_owner.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
const VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT = module_owner.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT = module_owner.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
const VkAccessFlags = module_owner.VkAccessFlags;
const VkAccessFlags2 = module_owner.VkAccessFlags2;
const VkBool32 = module_owner.VkBool32;
const VkBufferUsageFlags = module_owner.VkBufferUsageFlags;
const VkDevice = module_owner.VkDevice;
const VkPhysicalDeviceShaderAtomicFloatFeaturesEXT = module_owner.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT;
const VkPipelineStageFlags = module_owner.VkPipelineStageFlags;
const VkPipelineStageFlags2 = module_owner.VkPipelineStageFlags2;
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
