//! Test-only runtime. These callbacks use CPU pages, no HIP library or device discovery.
const std = @import("std");
const hip = @import("hip");
const Ptr = hip.abi.DevicePtr;
const pages = std.heap.page_allocator;
const prefix = 256;

fn alloc(out: *Ptr, len: usize) callconv(.c) c_int {
    if (len > 192 << 20) return 2;
    const buf = pages.alignedAlloc(u8, .fromByteUnits(prefix), prefix + len) catch return 2;
    std.mem.writeInt(usize, buf[0..@sizeOf(usize)], buf.len, .little);
    out.* = buf.ptr + prefix;
    return 0;
}

fn allocHost(out: *Ptr, len: usize, _: c_uint) callconv(.c) c_int {
    return alloc(out, len);
}

fn free(ptr: Ptr) callconv(.c) c_int {
    const p: [*]align(256) u8 = @ptrFromInt(@intFromPtr(ptr) - prefix);
    pages.free(p[0..std.mem.readInt(usize, p[0..@sizeOf(usize)], .little)]);
    return 0;
}

fn register(_: Ptr, _: usize, _: c_uint) callconv(.c) c_int {
    return 0;
}

fn unregister(_: Ptr) callconv(.c) c_int {
    return 0;
}

fn alias(out: *Ptr, ptr: Ptr, _: c_uint) callconv(.c) c_int {
    out.* = ptr;
    return 0;
}

fn put(to: Ptr, from: [*]const u8, n: usize) callconv(.c) c_int {
    const dst: [*]u8 = @ptrCast(to.?);
    @memcpy(dst[0..n], from[0..n]);
    return 0;
}

fn get(to: [*]u8, from: Ptr, n: usize) callconv(.c) c_int {
    const src: [*]const u8 = @ptrCast(from.?);
    @memcpy(to[0..n], src[0..n]);
    return 0;
}

fn copy(to: Ptr, from: Ptr, n: usize) callconv(.c) c_int {
    return put(to, @ptrCast(from.?), n);
}

fn fill(to: Ptr, value: c_int, n: usize) callconv(.c) c_int {
    const dst: [*]u8 = @ptrCast(to.?);
    @memset(dst[0..n], @intCast(value));
    return 0;
}

fn sync(_: hip.abi.Stream) callconv(.c) c_int {
    return 0;
}

pub fn runtime() hip.Runtime {
    var r: hip.Runtime = undefined;
    r.api.hipMalloc = alloc;
    r.api.hipFree = free;
    r.api.hipHostMalloc = allocHost;
    r.api.hipHostFree = free;
    r.api.hipHostGetDevicePointer = alias;
    r.api.hipHostRegister = register;
    r.api.hipHostUnregister = unregister;
    r.api.hipMemcpyHtoD = put;
    r.api.hipMemcpyDtoH = get;
    r.api.hipMemcpyDtoD = copy;
    r.api.hipMemset = fill;
    r.api.hipStreamSynchronize = sync;
    return r;
}

test "reset clears just the selected GDP recurrent and convolution planes on both storage paths" {
    const st = @import("state.zig");
    const r = runtime();
    const layout = try st.Layout.init(8, true, 2);
    const before = hip.usage(false);
    for ([_]st.Storage.Kind{ .device, .mapped }) |kind| {
        var s = try st.State.init(&r, layout, kind);
        defer s.deinit();
        const p: [*]u8 = @ptrFromInt(s.base);
        const g = layout.gdp[31];
        for ([_]st.Span{ g.S, g.conv, g.log_x, layout.dsa[0].ix }) |plane| {
            p[plane.off] = 37;
            p[plane.off + plane.len - 1] = 42;
        }
        s.streams[0].pos = 5;
        s.streams[1].pos = 6;
        try s.reset(1);
        try std.testing.expectEqual(5, s.streams[0].pos);
        try std.testing.expectEqual(0, s.streams[1].pos);
        for ([_]st.Span{ g.S, g.conv }) |plane| {
            try std.testing.expectEqual(37, p[plane.off]);
            try std.testing.expectEqual(0, p[plane.off + plane.len - 1]);
        }
        for ([_]st.Span{ g.log_x, layout.dsa[0].ix }) |plane|
            try std.testing.expectEqual(42, p[plane.off + plane.len - 1]);
        try std.testing.expectError(error.BadCacheRange, s.reset(2));
    }
    try std.testing.expectEqual(before.host, hip.usage(false).host);
    try std.testing.expectEqual(before.device, hip.usage(false).device);
}
