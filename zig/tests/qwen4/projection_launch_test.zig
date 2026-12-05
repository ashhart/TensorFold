//! Real backend wrappers, metadata ABI and constructor cleanup run through owned recording device tables.
const std = @import("std");
const cu = @import("cuda");
const metal = @import("metal");
const wo = @import("core").weight_only;
const C = @import("cuda_projection");
const M = @import("metal_projection");
extern fn tf_weight_only_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, wo.Params, c_int, c_int) void;
const T = std.testing;
const Trace = struct {
    var live: usize = 0;
    var fail_at: ?usize = null;
    var calls: usize = 0;
    var sync_fail = false;
    var last_function: usize = 0;
    var last_grid: [3]u32 = undefined;
    var last_params: wo.Params = undefined;
    fn load(out: *cu.abi.Module, _: ?*const anyopaque) callconv(.c) cu.abi.Result {
        live += 1;
        out.* = @ptrFromInt(100);
        return 0;
    }
    fn unload(_: cu.abi.Module) callconv(.c) cu.abi.Result {
        live -= 1;
        return 0;
    }
    fn function(out: *cu.abi.Function, _: cu.abi.Module, name: [*:0]const u8) callconv(.c) cu.abi.Result {
        for (C.names, 0..) |n, i| if (std.mem.eql(u8, n, std.mem.span(name))) {
            out.* = @ptrFromInt(i + 1);
            return 0;
        };
        for (C.fast_names, 0..) |n, i| if (std.mem.eql(u8, n, std.mem.span(name))) {
            out.* = @ptrFromInt(C.names.len + i + 1);
            return 0;
        };
        return cu.abi.error_not_found;
    }
    fn attribute(out: *c_int, _: cu.abi.FunctionAttribute, f: cu.abi.Function) callconv(.c) cu.abi.Result {
        out.* = if (fail_at == @intFromPtr(f) - 1) 64 else 128;
        return 0;
    }
    fn sync(_: cu.abi.Stream) callconv(.c) cu.abi.Result {
        return if (sync_fail) cu.abi.error_not_ready else 0;
    }
    fn read(comptime V: type, args: ?[*]?*anyopaque, i: usize) V {
        return @as(*const V, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(f: cu.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: cu.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cu.abi.Result {
        const p = read(wo.Params, args, 5);
        last_params = p;
        const fi = @intFromPtr(f) - 1;
        last_function = fi;
        last_grid = .{ gx, gy, bx };
        const fast = fi >= C.names.len;
        if (fast) {
            const x = read(u64, args, 0);
            const w = read(u64, args, 1);
            const plan = C.layout.fastPlan(p, .{ .address = @intCast(x), .len = 0 }, .{ .address = @intCast(w), .len = 0 });
            std.debug.assert(fi - C.names.len == @backingInt(plan.kind) + (fi - C.names.len) / C.fast_bases.len * C.fast_bases.len);
            std.debug.assert(gx == plan.grid_x and gy == plan.grid_y and bx == plan.threads);
        } else std.debug.assert(gx == (@as(u32, @intCast(p.n)) + 3) / 4 and gy == p.rows and gz == 1 and bx == 128 and by == 1 and bz == 1 and shared == 0);
        calls += 1;
        tf_weight_only_cpu(@ptrFromInt(read(u64, args, 0)), @ptrFromInt(read(u64, args, 1)), @ptrFromInt(read(u64, args, 2)), @ptrFromInt(read(u64, args, 3)), @ptrFromInt(read(u64, args, 4)), p, @intCast(if (fast) (fi - C.names.len) / C.fast_bases.len else fi), read(c_int, args, 6));
        return 0;
    }
};
fn driver() cu.Driver {
    var d: cu.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuModuleLoadData = Trace.load;
    d.api.cuModuleUnload = Trace.unload;
    d.api.cuModuleGetFunction = Trace.function;
    d.api.cuFuncGetAttribute = Trace.attribute;
    d.api.cuStreamSynchronize = Trace.sync;
    d.api.cuLaunchKernel = Trace.launch;
    return d;
}
fn buf(d: *const cu.Driver, bytes: []u8) cu.DeviceBuffer {
    return .{ .d = d, .ptr = @intFromPtr(bytes.ptr), .len = bytes.len };
}
fn view(b: *const cu.DeviceBuffer) C.View {
    return .{ .buffer = b, .len = b.len };
}
fn mv(bytes: []u8) M.View {
    return .{ .buffer = .{ .bytes = bytes }, .len = bytes.len };
}
test "weight-only launch: CUDA owner ABI A16 and rejection before any launch" {
    var d = driver();
    const stream = cu.Stream.borrowed(&d, null);
    const image: [8]u8 align(8) = @splat(1);
    var k = try C.Kernels.load(&d, &image, true);
    var x: [64]u16 = @splat(0);
    x[0] = 0x3f81;
    var w: [64]u8 = @splat(0);
    w[0] = 0x38;
    var dummy: [1]u8 = @splat(0);
    var out: [1]u16 = @splat(0);
    const xb = buf(&d, std.mem.sliceAsBytes(&x));
    const wb = buf(&d, &w);
    const sb = buf(&d, &dummy);
    const ob = buf(&d, std.mem.sliceAsBytes(&out));
    const p: wo.Params = .{ .rows = 1, .n = 1, .k = 64, .format = .fp8, .group = 64, .scale_kind = .bf16 };
    try k.encode(stream, p, view(&xb), view(&wb), view(&sb), view(&sb), view(&ob));
    try T.expectEqual(@as(u16, 0x3f81), out[0]);
    try T.expectEqualDeep(p, Trace.last_params);
    const count = Trace.calls;
    try T.expectError(error.WeightOnlyAlias, k.encode(stream, p, view(&xb), view(&wb), view(&sb), view(&sb), view(&xb)));
    var bad = p;
    bad.group = 0;
    try T.expectError(error.WeightOnlyGroup, k.encode(stream, bad, view(&xb), view(&wb), view(&sb), view(&sb), view(&ob)));
    try T.expectEqual(count, Trace.calls);
    Trace.sync_fail = true;
    try T.expectError(error.NotReady, k.close(stream));
    try T.expectEqual(@as(usize, 1), Trace.live);
    Trace.sync_fail = false;
    try k.close(stream);
    try T.expectEqual(@as(usize, 0), Trace.live);
    Trace.fail_at = 2;
    try T.expectError(error.WeightOnlyThreads, C.Kernels.load(&d, &image, true));
    Trace.fail_at = null;
    try T.expectEqual(@as(usize, 0), Trace.live);
}
test "weight-only launch: Metal real encoder path and constructor prefix cleanup" {
    const a = T.allocator;
    const text = try M.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), @embedFile("../../kernels/metal/core/weight_only.metal"), true);
    defer a.free(text);
    var k = try M.Kernels.load(.{}, text, true);
    var x: [64]u16 = @splat(0);
    x[0] = 0x3f81;
    var w: [64]u8 = @splat(0);
    w[0] = 0x38;
    var dummy: [1]u8 = @splat(0);
    var out: [1]u16 = @splat(0);
    const p: wo.Params = .{ .rows = 1, .n = 1, .k = 64, .format = .fp8, .group = 64, .scale_kind = .bf16 };
    const xv = mv(std.mem.sliceAsBytes(&x));
    const wv = mv(&w);
    const sv = mv(&dummy);
    const ov = mv(std.mem.sliceAsBytes(&out));
    try k.encode(.{}, p, xv, wv, sv, sv, ov);
    try T.expectEqual(@as(u16, 0x3f81), out[0]);
    try T.expectEqual(@as(usize, 128), metal.threads.width);
    const count = metal.calls;
    try T.expectError(error.WeightOnlyAlias, k.encode(.{}, p, xv, wv, sv, sv, xv));
    try T.expectError(error.WeightOnlyContext, k.encode(.{ .owner = 2 }, p, xv, wv, sv, sv, ov));
    try T.expectEqual(count, metal.calls);
    k.deinit();
    try T.expectEqual(@as(usize, 0), metal.live);
    metal.fail_pipe = 2;
    try T.expectError(error.PlantedPipelineFailure, M.Kernels.load(.{}, text, true));
    metal.fail_pipe = null;
    try T.expectEqual(@as(usize, 0), metal.live);
}

test "weight-only launch: CUDA wide default, scalar comparison, row tiles and constructor cleanup" {
    var d = driver();
    const stream = cu.Stream.borrowed(&d, null);
    const image: [8]u8 align(8) = @splat(1);
    var x: [3 * 512]u16 align(16) = @splat(0x3f80);
    var w: [521 * 512]u16 align(16) = @splat(0x3f80);
    var out: [3 * 521]u16 align(16) = @splat(0);
    var dummy: [1]u8 = @splat(0);
    const sb = buf(&d, &dummy);
    for ([_]bool{ false, true }) |scalar| {
        var k = if (scalar) try C.Kernels.loadWithScalar(&d, &image, true, true) else try C.Kernels.load(&d, &image, true);
        defer k.close(stream) catch unreachable;
        try T.expectEqual(scalar, k.scalar);
        try T.expectEqual(@as(usize, if (scalar) 0 else C.fast_names.len), k.fast_count);
        for ([_]c_int{ 1, 3 }) |rows| for ([_]c_int{ 9, 521 }) |n| for ([_]c_int{ 256, 512 }) |width| {
            const p: wo.Params = .{ .rows = rows, .n = n, .k = width, .format = .bf16, .group = 64, .scale_kind = .bf16 };
            const sizes = try wo.validate(p);
            const xb = buf(&d, std.mem.sliceAsBytes(&x)[0..sizes.x]);
            const wb = buf(&d, std.mem.sliceAsBytes(&w)[0..sizes.weight]);
            const ob = buf(&d, std.mem.sliceAsBytes(&out)[0..sizes.out]);
            for (std.enums.values(C.Control)) |control| {
                try k.testEncode(stream, p, view(&xb), view(&wb), view(&sb), view(&sb), view(&ob), control, 5);
                if (scalar) try T.expectEqual(@as(usize, @backingInt(control)), Trace.last_function) else {
                    const plan = C.layout.fastPlan(p, .{ .address = @intFromPtr(&x), .len = sizes.x }, .{ .address = @intFromPtr(&w), .len = sizes.weight });
                    try T.expectEqual(C.names.len + @backingInt(control) * C.fast_bases.len + @backingInt(plan.kind), Trace.last_function);
                    try T.expectEqualDeep([_]u32{ @intCast(plan.grid_x), @intCast(plan.grid_y), @intCast(plan.threads) }, Trace.last_grid);
                }
            }
        };
    }
    Trace.fail_at = C.names.len + C.fast_bases.len - 1;
    try T.expectError(error.WeightOnlyThreads, C.Kernels.load(&d, &image, false));
    Trace.fail_at = null;
    try T.expectEqual(@as(usize, 0), Trace.live);
}
