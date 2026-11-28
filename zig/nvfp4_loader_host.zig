//! Shared prompt loading does not require GLM's optional dense-lean symbols.
const std = @import("std");
const cuda = @import("cuda");
const t = std.testing;

const Resolve = struct {
    var dense_requests: usize = 0;
    var shared_requests: usize = 0;

    fn moduleLoad(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn moduleUnload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn function(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
        const text = std.mem.span(name);
        for (cuda.nvfp4.Prompt.dense_lean_symbols) |symbol| {
            if (std.mem.eql(u8, text, symbol)) dense_requests += 1;
        }
        out.* = @ptrFromInt(dense_requests + 10);
        return 0;
    }
    fn shared(_: cuda.abi.Function, _: cuda.abi.FunctionAttribute, _: c_int) callconv(.c) cuda.abi.Result {
        shared_requests += 1;
        return 0;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 48;
        return 0;
    }
    fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuModuleLoadData = moduleLoad;
        d.api.cuModuleUnload = moduleUnload;
        d.api.cuModuleGetFunction = function;
        d.api.cuFuncSetAttribute = shared;
        d.api.cuCtxGetDevice = device;
        d.api.cuDeviceGetAttribute = attribute;
        return d;
    }
};

test "NVFP4 loader: shared default loading skips both optional GLM symbols" {
    var d = Resolve.driver();
    Resolve.dense_requests = 0;
    Resolve.shared_requests = 0;
    var p = try cuda.nvfp4.Prompt.load(&d);
    defer p.unload();
    try t.expectEqual(@as(usize, 0), Resolve.dense_requests);
    try t.expectEqual(@as(usize, 8), Resolve.shared_requests);
}

test "NVFP4 loader: explicit GLM opt-in resolves and configures both dense symbols" {
    var d = Resolve.driver();
    Resolve.dense_requests = 0;
    Resolve.shared_requests = 0;
    var p = try cuda.nvfp4.Prompt.load(&d);
    defer p.unload();
    try t.expectEqual(@as(usize, 0), Resolve.dense_requests);
    Resolve.shared_requests = 0;
    try p.loadDenseLean();
    try t.expectEqual(@as(usize, 2), Resolve.dense_requests);
    try t.expectEqual(@as(usize, 2), Resolve.shared_requests);
}
