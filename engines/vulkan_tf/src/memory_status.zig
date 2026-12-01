//! Device budget checks and allocation-free HTTP diagnostics.
const std = @import("std");
const vk = @import("vk.zig");

pub const Operation = enum { load, cache, growth, buffer };
pub const Failure = struct {
    operation: Operation,
    context: u32 = 0,
    needed: u64,
    free: ?u64,

    pub fn message(self: Failure, buf: []u8) []const u8 {
        const action: []const u8 = switch (self.operation) {
            .load => "loading model (buffer estimate)",
            .cache => "placing warm pack cache; repacking was not attempted",
            .growth => "growing KV",
            .buffer => "allocating device buffer",
        };
        if (self.free) |free| return std.fmt.bufPrint(buf, "Out of device memory while {s} for context {d} tokens: needs {d} bytes, {d} bytes free (driver budget).", .{ action, self.context, self.needed, free }) catch "Out of device memory.";
        return std.fmt.bufPrint(buf, "Out of device memory while {s} for context {d} tokens: needs {d} bytes; free VRAM is unavailable from the driver.", .{ action, self.context, self.needed }) catch "Out of device memory.";
    }
};

pub fn freeDeviceBytes(props: *const vk.VkPhysicalDeviceMemoryProperties, budget: []const u64, usage: []const u64) u64 {
    var free: u64 = 0;
    for (0..props.memoryHeapCount) |i| {
        if (props.memoryHeaps[i].flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT == 0) continue;
        free +|= @min(props.memoryHeaps[i].size, budget[i]) -| usage[i];
    }
    return free;
}

pub fn require(failure: Failure) error{OutOfDeviceMemory}!void {
    if (failure.free) |free| if (failure.needed > free) return error.OutOfDeviceMemory;
}

pub fn response(failure: Failure, streaming: bool, buf: []u8) []const u8 {
    var msg: [384]u8 = undefined;
    var body_buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&body_buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"out_of_memory\",\"code\":\"out_of_memory\"}}}}", .{failure.message(&msg)}) catch unreachable;
    if (streaming) return std.fmt.bufPrint(buf, "data: {s}\n\ndata: [DONE]\n\n", .{body}) catch unreachable;
    return std.fmt.bufPrint(buf, "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch unreachable;
}

test "Inkling memory: device budget counts local heaps once, excludes host heaps and saturates overuse" {
    var props = vk.VkPhysicalDeviceMemoryProperties{};
    props.memoryHeapCount = 3;
    props.memoryHeaps[0] = .{ .size = 1000, .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    props.memoryHeaps[1] = .{ .size = 9000, .flags = 0 };
    props.memoryHeaps[2] = .{ .size = 500, .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    try std.testing.expectEqual(@as(u64, 300), freeDeviceBytes(&props, &.{ 800, 9000, 900 }, &.{ 500, 0, 600 }));
    try require(.{ .operation = .load, .needed = 300, .free = 300 });
    try std.testing.expectError(error.OutOfDeviceMemory, require(.{ .operation = .load, .needed = 301, .free = 300 }));
    try require(.{ .operation = .load, .needed = 301, .free = null });
}

test "Inkling memory: OOM response names requested context and bytes before HTTP headers or inside SSE" {
    const failure: Failure = .{ .operation = .growth, .context = 37908, .needed = 1242169344, .free = 1000000000 };
    var buf: [1024]u8 = undefined;
    const http = response(failure, false, &buf);
    try std.testing.expect(std.mem.startsWith(u8, http, "HTTP/1.1 503 Service Unavailable\r\n"));
    const body = http[std.mem.indexOf(u8, http, "\r\n\r\n").? + 4 ..];
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{});
    defer parsed.deinit();
    const err = parsed.value.object.get("error").?.object;
    try std.testing.expectEqualStrings("out_of_memory", err.get("code").?.string);
    const message = err.get("message").?.string;
    for ([_][]const u8{ "37908", "1242169344", "1000000000" }) |part|
        try std.testing.expect(std.mem.indexOf(u8, message, part) != null);
    const sse = response(failure, true, &buf);
    try std.testing.expect(std.mem.startsWith(u8, sse, "data: {\"error\":"));
    try std.testing.expect(std.mem.indexOf(u8, sse, "HTTP/1.1") == null);
    try std.testing.expect(std.mem.endsWith(u8, sse, "data: [DONE]\n\n"));
    const unknown = response(.{ .operation = .cache, .context = 8192, .needed = 123, .free = null }, false, &buf);
    try std.testing.expect(std.mem.indexOf(u8, unknown, "unavailable from the driver") != null);
    try std.testing.expect(std.mem.indexOf(u8, unknown, "repacking was not attempted") != null);
}
