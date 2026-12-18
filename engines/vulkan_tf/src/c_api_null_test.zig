//! A C caller may pass NULL where the header takes a path or an output buffer; each refuses without a device.
const std = @import("std");
const c_api = @import("c_api.zig");

// The header declares plain pointers, so call the exports the way C can: with NULL.
const Load = *const fn (?[*:0]const u8, u32) callconv(.c) ?*c_api.VkTfEngine;
const LoadEx = *const fn (?[*:0]const u8, u32, i32, u8) callconv(.c) ?*c_api.VkTfEngine;
const LoadFull = *const fn (?[*:0]const u8, ?[*:0]const u8, u32, i32, u8, u8) callconv(.c) ?*c_api.VkTfEngine;
const DeviceInfo = *const fn (i32, ?[*]u8, usize) callconv(.c) i32;
const Convert = *const fn (?[*:0]const u8, ?[*:0]const u8, u32, u32) callconv(.c) i32;
const ConvertTfq3 = *const fn (?[*:0]const u8, ?[*:0]const u8, u32, ?[*:0]const u8, u32, u8) callconv(.c) i32;

test "c api: NULL model directory, output buffer and convert directories refuse" {
    const load: Load = @ptrCast(&c_api.vktf_load);
    const load_ex: LoadEx = @ptrCast(&c_api.vktf_load_ex);
    const load_full: LoadFull = @ptrCast(&c_api.vktf_load_full);
    try std.testing.expect(load(null, 0) == null);
    try std.testing.expect(load_ex(null, 0, -1, 0) == null);
    try std.testing.expect(load_full(null, null, 0, -1, 0, 0) == null);

    const device_info: DeviceInfo = @ptrCast(&c_api.vktf_device_info_json);
    try std.testing.expectEqual(@as(i32, -2), device_info(-1, null, 64));

    const convert: Convert = @ptrCast(&c_api.vktf_convert);
    try std.testing.expectEqual(@as(i32, -1), convert(null, "dst", 4, 64));
    try std.testing.expectEqual(@as(i32, -1), convert("src", null, 4, 64));
    const convert_tfq3: ConvertTfq3 = @ptrCast(&c_api.vktf_convert_tfq3);
    try std.testing.expectEqual(@as(i32, -1), convert_tfq3(null, "dst", 3, null, 0, 0));
    try std.testing.expectEqual(@as(i32, -1), convert_tfq3("src", null, 3, null, 0, 0));
}
