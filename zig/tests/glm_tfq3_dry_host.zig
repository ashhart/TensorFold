//! Run only GLM's file and dry-load tests with the real Metal types; any GPU or Objective-C call fails the test.
const objc = @import("metal").objc;
fn unavailable() noreturn {
    @panic("GLM dry-load host test called the Apple runtime");
}
export fn objc_getClass(_: [*:0]const u8) callconv(.c) ?objc.Class {
    unavailable();
}
export fn sel_registerName(_: [*:0]const u8) callconv(.c) ?objc.Sel {
    unavailable();
}
export fn objc_msgSend() callconv(.c) void {
    unavailable();
}
export fn objc_retain(_: objc.Id) callconv(.c) objc.Id {
    unavailable();
}
export fn objc_release(_: objc.Id) callconv(.c) void {
    unavailable();
}
export fn objc_autoreleasePoolPush() callconv(.c) ?*anyopaque {
    unavailable();
}
export fn objc_autoreleasePoolPop(_: ?*anyopaque) callconv(.c) void {
    unavailable();
}
export fn MTLCreateSystemDefaultDevice() callconv(.c) ?objc.Id {
    unavailable();
}
export fn dispatch_data_create(_: *const anyopaque, _: usize, _: ?*anyopaque, _: ?*anyopaque) callconv(.c) ?*anyopaque {
    unavailable();
}
export fn dispatch_release(_: *anyopaque) callconv(.c) void {
    unavailable();
}

test {
    _ = @import("glm_tfq3_test.zig");
}

// macOS memory counters are unavailable on this host; the reader's documented fallback is unpaced CPU I/O.
export fn sysctlbyname(_: [*:0]const u8, _: ?*anyopaque, _: ?*usize, _: ?*anyopaque, _: usize) callconv(.c) c_int {
    return -1;
}
