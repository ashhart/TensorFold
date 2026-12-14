const std = @import("std");
const phase = @import("rope_phase.zig");
const devices = phase.device;
const t = std.testing;
const C = struct {
    pub const DeviceBuffer = struct {
        ptr: u64,
        data: []u8,
        pub var live: usize = 0;
        pub var fail: bool = false;
        pub fn fromHost(_: void, bytes: []const u8) !@This() {
            if (fail) return error.OutOfMemory;
            const data = try t.allocator.dupe(u8, bytes);
            live += 1;
            return .{ .ptr = @intFromPtr(data.ptr), .data = data };
        }
        pub fn free(b: *@This()) void {
            live -= 1;
            t.allocator.free(b.data);
        }
    };
};
const M = struct {
    pub const ResourceOptions = struct {
        pub const shared = 0;
    };
    pub const Buffer = struct {
        data: []u8,
        pub fn contents(b: Buffer) [*]u8 {
            return b.data.ptr;
        }
        pub fn deinit(b: Buffer) void {
            t.allocator.free(b.data);
        }
    };
    pub const Device = struct {
        pub fn buffer(_: Device, len: usize, _: usize) !Buffer {
            return .{ .data = try t.allocator.alloc(u8, len) };
        }
    };
};
test "phase exact resources: off allocates nothing; CUDA and Metal upload identical owned words" {
    const CT = devices.CudaTable(C);
    var off = try CT.init(t.allocator, {}, 0, 0, 0, false);
    defer off.deinit();
    try t.expectEqual(@as(u64, 0), off.ptr());
    try t.expectEqual(@as(usize, 0), C.DeviceBuffer.live);
    var cuda = try CT.init(t.allocator, {}, 7, 8, 1e7, true);
    defer cuda.deinit();
    var metal = try devices.MetalTable(M).init(t.allocator, M.Device{}, 7, 8, 1e7, true);
    defer metal.deinit();
    try t.expectEqual(@as(usize, 7 * 8 * 4), cuda.bytes());
    try t.expectEqual(cuda.bytes(), metal.bytes());
    try t.expectEqualSlices(u8, cuda.buffer.?.data, metal.buffer.?.data);
    const want = try phase.table(t.allocator, 7, 8, 1e7);
    defer t.allocator.free(want);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), cuda.buffer.?.data);
    C.DeviceBuffer.fail = true;
    defer C.DeviceBuffer.fail = false;
    try t.expectError(error.OutOfMemory, CT.init(t.allocator, {}, 7, 8, 1e7, true));
    try t.expectEqual(@as(usize, 1), C.DeviceBuffer.live);
}

test "phase exact resources: tagged spectra keep integer addressing and legacy cache ABI" {
    const frequencies = [_]f32{ 1, 0.5, 0.125, 0 };
    var table = try devices.CudaTable(C).initTaggedFrequencies(t.allocator, {}, 221185, &frequencies, true);
    defer table.deinit();
    const bytes = table.buffer.?.data;
    try t.expectEqual(@as(u32, 0xffc0de01), std.mem.readInt(u32, bytes[0..4], .little));
    for ([_]usize{ 32768, 65535, 131071, 221184 }) |position| for (frequencies, 0..) |f, pair| {
        const want = try phase.at(position, f);
        const offset = (frequencies.len + position * 8 + 2 * pair) * 4;
        try t.expectEqual(@as(u32, @bitCast(want.cos)), std.mem.readInt(u32, bytes[offset..][0..4], .little));
        try t.expectEqual(@as(u32, @bitCast(want.sin)), std.mem.readInt(u32, bytes[offset + 4 ..][0..4], .little));
    };
    try t.expectEqual(@as(usize, (4 + 221185 * 8) * 4), table.bytes());
}
