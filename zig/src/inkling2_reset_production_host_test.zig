//! Host-only reset production wrappers. Any Apple runtime call fails; recording must not call it.
const builtin = @import("builtin");
const objc = if (builtin.os.tag.isDarwin()) struct {} else struct {
    pub export fn objc_getClass(_: [*:0]const u8) callconv(.c) ?*anyopaque {
        @panic("initSyntheticModel test called the Apple runtime");
    }
    pub export fn objc_msgSend() callconv(.c) void {
        @panic("reset recorder called the Apple runtime");
    }
    pub export fn objc_retain(_: ?*anyopaque) callconv(.c) ?*anyopaque {
        @panic("reset recorder retained an Apple object");
    }
    pub export fn objc_release(_: ?*anyopaque) callconv(.c) void {
        @panic("reset recorder released an Apple object");
    }
    pub export fn _NSConcreteGlobalBlock() callconv(.c) void {
        @panic("reset recorder created an Apple block");
    }
    pub export fn _Block_object_assign() callconv(.c) void {
        @panic("reset recorder assigned an Apple block");
    }
    pub export fn _Block_object_dispose() callconv(.c) void {
        @panic("reset recorder disposed an Apple block");
    }
    pub export fn MTLCreateSystemDefaultDevice() callconv(.c) ?*anyopaque {
        @panic("reset recorder created a Metal device");
    }
    pub export fn MTLCopyAllDevices() callconv(.c) ?*anyopaque {
        @panic("reset recorder listed Metal devices");
    }
    pub export fn MTLOriginMake() callconv(.c) void {
        @panic("reset recorder constructed a Metal origin");
    }
    pub export fn MTLSizeMake() callconv(.c) void {
        @panic("reset recorder constructed a Metal size");
    }
    pub export fn MTLSizeAndAlignMake() callconv(.c) void {
        @panic("reset recorder constructed a Metal aligned size");
    }
};
comptime {
    _ = objc;
}
test {
    _ = @import("families/inkling2/metal/reset_production_test.zig");
}
