//! Device budget checks and allocation-free HTTP diagnostics.
const std = @import("std");
const vk = @import("vk.zig");
const os = @import("os.zig");
const origin = @import("server_origin.zig");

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
    const count = @min(@min(@as(usize, props.memoryHeapCount), props.memoryHeaps.len), @min(budget.len, usage.len));
    for (0..count) |i| {
        if (props.memoryHeaps[i].flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT == 0) continue;
        free +|= @min(props.memoryHeaps[i].size, budget[i]) -| usage[i];
    }
    return free;
}

/// Device-local headroom reserved for the driver and desktop (VULKAN_TF_VRAM_RESERVE_MIB, default 1024; 0: none).
pub fn reserveBytes() u64 {
    const raw = os.getEnv("VULKAN_TF_VRAM_RESERVE_MIB") orelse return 1024 << 20;
    const mib = std.fmt.parseInt(u64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch return 1024 << 20;
    return std.math.mul(u64, mib, 1 << 20) catch std.math.maxInt(u64);
}

/// Checks a load estimate against the device-local heap less reserve (no-op when heap is unknown).
pub fn requireHeap(needed: u64, heap: u64, reserve: u64) error{OutOfDeviceMemory}!void {
    if (heap > 0 and needed > heap -| reserve) return error.OutOfDeviceMemory;
}

pub fn require(failure: Failure) error{OutOfDeviceMemory}!void {
    if (failure.free) |free| if (failure.needed > free) return error.OutOfDeviceMemory;
}

const fallback_body = "{\"error\":{\"message\":\"Out of device memory.\",\"type\":\"out_of_memory\",\"code\":\"out_of_memory\"}}";
const fallback_sse = "data: " ++ fallback_body ++ "\n\ndata: [DONE]\n\n";
const fallback_http = std.fmt.comptimePrint(
    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
    .{ fallback_body.len, fallback_body },
);

pub fn response(failure: Failure, streaming: bool, buf: []u8) []const u8 {
    var msg: [384]u8 = undefined;
    var body_buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&body_buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"out_of_memory\",\"code\":\"out_of_memory\"}}}}", .{failure.message(&msg)}) catch fallback_body;
    if (streaming) return std.fmt.bufPrint(buf, "data: {s}\n\ndata: [DONE]\n\n", .{body}) catch fallback_sse;
    return std.fmt.bufPrint(buf, "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n{s}Connection: close\r\n\r\n{s}", .{ body.len, origin.corsLines(), body }) catch fallback_http;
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

test "Inkling memory: load pre-flight respects device-local heap minus reserve" {
    try std.testing.expectEqual(@as(u64, 1024 << 20), reserveBytes());
    try requireHeap(15 << 30, 16 << 30, 1 << 30);
    try std.testing.expectError(error.OutOfDeviceMemory, requireHeap((15 << 30) + 1, 16 << 30, 1 << 30));
    try requireHeap(16 << 30, 16 << 30, 0);
    try requireHeap(16 << 30, 0, 1 << 30);
}

const ReserveTestEnv = struct {
    const name = "VULKAN_TF_VRAM_RESERVE_MIB";
    extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
    extern "c" fn unsetenv([*:0]const u8) c_int;
    extern "c" fn _putenv_s([*:0]const u8, [*:0]const u8) c_int;

    saved: ?[:0]u8,

    fn init() !ReserveTestEnv {
        return .{ .saved = if (os.getEnv(name)) |value| try std.testing.allocator.dupeSentinel(u8, value, 0) else null };
    }

    fn set(value: ?[:0]const u8) !void {
        const result = if (comptime @import("builtin").os.tag == .windows)
            _putenv_s(name, if (value) |v| v.ptr else "")
        else if (value) |v|
            setenv(name, v.ptr, 1)
        else
            unsetenv(name);
        if (result != 0) return error.EnvironmentUpdateFailed;
    }

    fn deinit(self: *ReserveTestEnv) void {
        set(self.saved) catch @panic("could not restore reserve test environment");
        if (self.saved) |value| std.testing.allocator.free(value);
    }
};

test "FX118 overflowing memory reserves saturate before heap admission" {
    var env = try ReserveTestEnv.init();
    defer env.deinit();
    for ([_][:0]const u8{ "17592186044416", "18446744073709551615" }) |raw| {
        try ReserveTestEnv.set(raw);
        try std.testing.expectEqual(std.math.maxInt(u64), reserveBytes());
        try std.testing.expectError(error.OutOfDeviceMemory, requireHeap(1, 16 << 30, reserveBytes()));
        try requireHeap(0, 16 << 30, reserveBytes());
    }
}

test "FX118 representable memory reserves retain exact byte counts" {
    var env = try ReserveTestEnv.init();
    defer env.deinit();
    const cases = [_]struct { text: [:0]const u8, bytes: u64 }{
        .{ .text = "0", .bytes = 0 },
        .{ .text = "1", .bytes = 1048576 },
        .{ .text = "1024", .bytes = 1073741824 },
        .{ .text = " \t2\r\n", .bytes = 2097152 },
        .{ .text = "17592186044415", .bytes = 0xfffffffffff00000 },
    };
    for (cases) |c| {
        try ReserveTestEnv.set(c.text);
        try std.testing.expectEqual(c.bytes, reserveBytes());
    }
}

test "FX118 missing and malformed reserve options preserve the default" {
    var env = try ReserveTestEnv.init();
    defer env.deinit();
    try ReserveTestEnv.set(null);
    try std.testing.expectEqual(@as(u64, 1073741824), reserveBytes());
    for ([_][:0]const u8{ "", "bad", "-1", "1.5", "18446744073709551616" }) |raw| {
        try ReserveTestEnv.set(raw);
        try std.testing.expectEqual(@as(u64, 1073741824), reserveBytes());
    }
}

test "memory_status guards heap bounds and short response buffers" {
    var props = vk.VkPhysicalDeviceMemoryProperties{};
    props.memoryHeapCount = 32;
    props.memoryHeaps[0] = .{ .size = 1000, .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    props.memoryHeaps[1] = .{ .size = 500, .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    try std.testing.expectEqual(@as(u64, 400), freeDeviceBytes(&props, &.{ 800, 300 }, &.{ 500, 200 }));

    const failure: Failure = .{ .operation = .buffer, .context = 8192, .needed = 4096, .free = 1024 };
    var tiny: [16]u8 = undefined;
    const http = response(failure, false, &tiny);
    try std.testing.expect(std.mem.startsWith(u8, http, "HTTP/1.1 503 Service Unavailable\r\n"));
    const body_start = std.mem.indexOf(u8, http, "\r\n\r\n").? + 4;
    const body = http[body_start..];
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("out_of_memory", parsed.value.object.get("error").?.object.get("code").?.string);

    const sse = response(failure, true, &tiny);
    try std.testing.expect(std.mem.startsWith(u8, sse, "data: {\"error\":"));
    try std.testing.expect(std.mem.endsWith(u8, sse, "data: [DONE]\n\n"));
}
