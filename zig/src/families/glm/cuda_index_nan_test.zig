//! Actual module loaders retain legacy score symbols until NaN correction is explicitly enabled.
const std = @import("std");
const cuda = @import("cuda");
const glue = @import("cuda_glue.zig");
const index = @import("cuda_index.zig");
const environment = @import("sys").environment;
const t = std.testing;
// Windows has no POSIX environment symbols; use the same setters as the other host regressions.
const setenv = @import("sys").env.setenv;
const unsetenv = @import("sys").env.unsetenv;

const Recorded = struct {
    fn load(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn function(out: *cuda.abi.Function, _: cuda.abi.Module, raw: [*:0]const u8) callconv(.c) cuda.abi.Result {
        const name = std.mem.span(raw);
        const score = std.mem.eql(u8, name, "tf_glm_scores") or std.mem.eql(u8, name, "tf_glm_index_scores");
        const corrected = std.mem.eql(u8, name, "tf_glm_scores_nan") or std.mem.eql(u8, name, "tf_glm_index_scores_nan");
        out.* = @ptrFromInt(@as(usize, if (score) 20 else if (corrected) 21 else 10));
        return 0;
    }
    fn attribute(_: cuda.abi.Function, _: cuda.abi.FunctionAttribute, _: c_int) callconv(.c) cuda.abi.Result {
        return 0;
    }
};

test "GLM index: actual loaders keep original symbols when unset or zero and select NaN only at one" {
    const name = "TF_GLM_INDEX_NAN";
    const saved = if ((environment.Process{}).get(name)) |v| try t.allocator.dupeSentinel(u8, v, 0) else null;
    defer {
        if (saved) |v| {
            _ = setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = unsetenv(name);
    }
    var driver: cuda.Driver = undefined;
    driver.api.cuModuleLoadData = Recorded.load;
    driver.api.cuModuleGetFunction = Recorded.function;
    driver.api.cuFuncSetAttribute = Recorded.attribute;
    const module: cuda.Module = .{ .d = &driver, .handle = null };
    const image: [8]u8 align(8) = @splat(0);
    for ([_]?[:0]const u8{ null, "0", "1" }, [_]usize{ 20, 20, 21 }) |raw, expected| {
        if (raw) |v| try t.expectEqual(@as(c_int, 0), setenv(name, v, 1)) else try t.expectEqual(@as(c_int, 0), unsetenv(name));
        const baseline = try glue.Kernels.load(module);
        const tiled = try index.Kernels.load(&driver, &image, .scores);
        try t.expectEqual(expected, @intFromPtr(baseline.scores.handle));
        try t.expectEqual(expected, @intFromPtr(tiled.scores_fn.handle));
    }
}
