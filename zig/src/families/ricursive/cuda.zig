//! Ripple on CUDA: the family's kernels (glue, attention prep, attention), weights and forward, beside Metal's.

pub const kernels = @import("cuda_kernels.zig");
pub const prep = @import("cuda_prep.zig");
pub const attn = @import("cuda_attn.zig");
pub const dflash2_kernels = @import("cuda_dflash2_kernels.zig");
pub const dflash2_attn = @import("cuda_dflash2_attn.zig");
pub const bf13 = @import("cuda_bf13.zig");
pub const weights = @import("cuda_weights.zig");
pub const model = @import("cuda_model.zig");
pub const host = @import("cuda_host.zig");
pub const backend = @import("cuda_backend.zig");
pub const native = @import("cuda_native.zig");
pub const dflash2_weights = @import("cuda_dflash2_weights.zig");
pub const dflash2_select = @import("cuda_dflash2_select.zig");
pub const dflash2 = @import("cuda_dflash2.zig");
pub const dflash2_config = @import("cuda_dflash2_config.zig");
pub const dflash2_shared = @import("cuda_dflash2_shared.zig");
pub const tp2 = @import("tp2.zig");

test {
    _ = kernels;
    _ = prep;
    _ = attn;
    _ = dflash2_kernels;
    _ = dflash2_attn;
    _ = bf13;
    _ = weights;
    _ = model;
    _ = host;
    _ = backend;
    _ = native;
    _ = dflash2_shared;
    _ = dflash2;
    _ = dflash2_config;
    _ = dflash2_weights;
    _ = dflash2_select;
}

test "ricursive downloadWith uses host_wait and pinned bounce on integrated GPUs" {
    const std = @import("std");
    const cuda = @import("cuda");
    const Fake = struct {
        var sync_rc: cuda.abi.Result = 0;
        var allocs: usize = 0;
        var dst_ptr: usize = 0;
        var bounce: [64]u8 align(16) = undefined;
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return sync_rc;
        }
        fn ctxDev(dev: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
            dev.* = 0;
            return 0;
        }
        fn attr(out: *c_int, which: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = @intFromBool(which == .integrated);
            return 0;
        }
        fn hostAlloc(p: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            allocs += 1;
            p.* = @ptrCast(&bounce);
            return 0;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn dtoh(dst: ?*anyopaque, _: cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
            dst_ptr = @intFromPtr(dst.?);
            @memset(@as([*]u8, @ptrCast(dst.?))[0..n], 0x5a);
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuCtxGetDevice = Fake.ctxDev;
    d.api.cuDeviceGetAttribute = Fake.attr;
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuMemcpyDtoH_v2 = Fake.dtoh;
    var m: model.Model = undefined;
    m.d = &d;
    m.s = .{ .d = &d, .handle = null };
    var w: cuda.host_wait.Waiter = .{};
    defer w.deinit();
    var out = [_]u8{ 0, 0, 0, 0 };
    Fake.sync_rc = cuda.abi.error_not_ready;
    try std.testing.expectError(error.NotReady, m.downloadWith(&w, 0x1000, &out));
    Fake.sync_rc = 0;
    Fake.allocs = 0;
    cuda.download_stage.closeDriver(&d);
    defer cuda.download_stage.closeDriver(&d);
    try m.downloadWith(&w, 0x1000, &out);
    try std.testing.expectEqual(@as(usize, 1), Fake.allocs);
    try std.testing.expectEqual(@intFromPtr(&Fake.bounce), Fake.dst_ptr);
    try std.testing.expectEqualSlices(u8, &.{ 0x5a, 0x5a, 0x5a, 0x5a }, &out);
}
