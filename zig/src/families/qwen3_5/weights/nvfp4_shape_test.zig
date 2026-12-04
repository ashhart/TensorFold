//! NVFP4 shapes from header-only safetensors files: an empty tensor's width can be anything, so no product overflows.
const std = @import("std");
const core = @import("core");
const nvfp4 = core.quant.nvfp4;

const io = std.testing.io;
const gpa = std.testing.allocator;

/// `<key>.weight` U8 and `<key>.weight_scale` E4M3 of these shapes, both empty, and a finite one-value F32 global.
fn reason(weight: [2]u64, scale: [2]u64) !?[]const u8 {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const header = try std.fmt.allocPrint(gpa, "{{\"p.weight\":{{\"dtype\":\"U8\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}," ++
        "\"p.weight_scale\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}," ++
        "\"p.weight_scale_2\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}}}", .{ weight[0], weight[1], scale[0], scale[1] });
    defer gpa.free(header);
    const bytes = try gpa.alloc(u8, 8 + header.len + 4);
    defer gpa.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    std.mem.writeInt(u32, bytes[8 + header.len ..][0..4], @bitCast(@as(f32, 1)), .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(io, "model.safetensors", gpa);
    defer gpa.free(path);
    var f = try core.safetensors.File.open(gpa, io, path);
    defer f.close(io);
    return nvfp4.unfit(f.get("p.weight").?, f.get("p.weight_scale").?, f.get("p.weight_scale_2").?);
}

// What nvfp4.read refuses by the weight's name; each case below wrapped a product or a u32 cast before the guard
test "NVFP4 shapes: an empty weight or scale too wide for its products is refused by name, not wrapped" {
    const too_wide = "an NVFP4 weight's K is past 2^64";
    const scales = "NVFP4 scales are [N, K/16]";
    const u32_bound = "an NVFP4 weight's N and K are each below 2^32";
    // K = 2 x 2^63 wraps to 0, a multiple of 32
    try std.testing.expectEqualStrings(too_wide, (try reason(.{ 0, 1 << 63 }, .{ 0, 0 })).?);
    // the scale's 2^60 groups of 16 wrap to K = 0
    try std.testing.expectEqualStrings(scales, (try reason(.{ 0, 0 }, .{ 0, 1 << 60 })).?);
    // N and K past what the kernels take as u32
    try std.testing.expectEqualStrings(u32_bound, (try reason(.{ 1 << 33, 0 }, .{ 1 << 33, 0 })).?);
    try std.testing.expectEqualStrings(u32_bound, (try reason(.{ 0, 1 << 32 }, .{ 0, 1 << 29 })).?);
}
