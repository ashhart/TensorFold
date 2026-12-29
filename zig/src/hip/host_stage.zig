//! Reusable HIP host staging buffer: pinned via hipHostMalloc when available, else 64-byte aligned pageable heap.
const std = @import("std");
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");

/// Host staging buffer for weight/drafter uploads that degrades gracefully on memory-constrained hosts.
pub const HostStage = struct {
    bytes: []u8,
    pinned: ?memory.HostBuffer = null,
    heap: ?[]align(64) u8 = null,

    /// Allocates `n` bytes of pinned host memory, falling back to 64-byte aligned pageable memory on failure.
    pub fn alloc(gpa: std.mem.Allocator, r: *const runtime.Runtime, n: usize) !HostStage {
        if (n == 0) return .{ .bytes = &.{} };
        if (memory.HostBuffer.alloc(r, n)) |hb| {
            return .{ .bytes = hb.bytes, .pinned = hb };
        } else |_| {
            const mem = try gpa.alignedAlloc(u8, .@"64", n);
            return .{ .bytes = mem, .heap = mem };
        }
    }

    /// True when backed by hipHostMalloc pinned memory (false on pageable fallback or zero-length).
    pub fn isPinned(self: HostStage) bool {
        return self.pinned != null;
    }

    pub fn deinit(self: *HostStage, gpa: std.mem.Allocator) void {
        if (self.pinned) |*hb| hb.free();
        if (self.heap) |mem| gpa.free(mem);
        self.* = .{ .bytes = &.{} };
    }
};

test "HostStage uses pinned hipHostMalloc when available and frees it via hipHostFree" {
    const Mock = struct {
        var mem: [64]u8 align(64) = @splat(0);
        var allocs: u32 = 0;
        var frees: u32 = 0;
        fn hostAlloc(out: *abi.DevicePtr, _: usize, _: c_uint) callconv(.c) abi.Result {
            allocs += 1;
            out.* = &mem;
            return 0;
        }
        fn hostFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            frees += 1;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipHostMalloc = Mock.hostAlloc;
    r.api.hipHostFree = Mock.hostFree;
    Mock.allocs = 0;
    Mock.frees = 0;

    var st = try HostStage.alloc(std.testing.allocator, &r, 64);
    try std.testing.expect(st.isPinned());
    try std.testing.expectEqual(@as(usize, 64), st.bytes.len);
    try std.testing.expectEqual(@as(u32, 1), Mock.allocs);
    st.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 1), Mock.frees);
    try std.testing.expect(!st.isPinned());
}

test "HostStage falls back to a 64-byte aligned pageable buffer when hipHostMalloc fails" {
    const Mock = struct {
        var frees: u32 = 0;
        fn hostAllocFail(_: *abi.DevicePtr, _: usize, _: c_uint) callconv(.c) abi.Result {
            return 2; // hipErrorOutOfMemory
        }
        fn hostFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            frees += 1;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipHostMalloc = Mock.hostAllocFail;
    r.api.hipHostFree = Mock.hostFree;
    Mock.frees = 0;

    var st = try HostStage.alloc(std.testing.allocator, &r, 256);
    defer st.deinit(std.testing.allocator);
    try std.testing.expect(!st.isPinned());
    try std.testing.expectEqual(@as(usize, 256), st.bytes.len);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(st.bytes.ptr) % 64);
    @memset(st.bytes, 0x5A);
    try std.testing.expectEqual(@as(u8, 0x5A), st.bytes[255]);
    try std.testing.expectEqual(@as(u32, 0), Mock.frees);
}
