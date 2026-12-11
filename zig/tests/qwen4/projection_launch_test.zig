//! Real backend wrappers, metadata ABI and constructor cleanup run through owned recording device tables.
const std = @import("std");
const cu = @import("cuda");
const metal = @import("metal");
const wo = @import("core").weight_only;
const C = @import("cuda_projection");
const M = @import("metal_projection");
extern fn tf_weight_only_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, wo.Params, c_int, c_int) void;
extern fn tf_weight_only_fast_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, wo.Params, c_int, c_int, c_int) void;
extern fn tf_weight_only_argmax_cuda_fused_cpu([*]const u16, [*]const u8, [*]i32, wo.Params, c_int) void;
const T = std.testing;
const Trace = struct {
    var live: usize = 0;
    var fail_at: ?usize = null;
    var calls: usize = 0;
    var sync_fail = false;
    var last_params: wo.Params = undefined;
    var last_gx: c_uint = 0;
    var last_gy: c_uint = 0;
    var last_bx: c_uint = 0;
    var argmax_x: u64 = 0;
    var argmax_w: u64 = 0;
    var argmax_p: wo.Params = undefined;
    var argmax_meta: wo.ArgmaxMeta = undefined;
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
        const span = std.mem.span(name);
        for (C.names, 0..) |n, i| if (std.mem.eql(u8, n, span)) {
            out.* = @ptrFromInt(i + 1);
            return 0;
        };
        for (C.fast_names, 0..) |n, i| if (std.mem.eql(u8, n, span)) {
            out.* = @ptrFromInt(100 + i);
            return 0;
        };
        for (C.argmax_names, 0..) |n, i| if (std.mem.eql(u8, n, span)) {
            out.* = @ptrFromInt(300 + i);
            return 0;
        };
        return cu.abi.error_not_found;
    }
    fn attribute(out: *c_int, _: cu.abi.FunctionAttribute, f: cu.abi.Function) callconv(.c) cu.abi.Result {
        const id = @intFromPtr(f);
        out.* = if (id < 100 and fail_at == id - 1) 64 else 128;
        return 0;
    }
    fn sync(_: cu.abi.Stream) callconv(.c) cu.abi.Result {
        return if (sync_fail) cu.abi.error_not_ready else 0;
    }
    fn read(comptime V: type, args: ?[*]?*anyopaque, i: usize) V {
        return @as(*const V, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(f: cu.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: cu.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cu.abi.Result {
        const id = @intFromPtr(f);
        last_gx = gx;
        last_gy = gy;
        last_bx = bx;
        std.debug.assert(gz == 1 and by == 1 and bz == 1 and shared == 0);
        calls += 1;
        if (id >= 300) {
            const idx = id - 300;
            if (idx < 5) {
                argmax_x = read(u64, args, 0);
                argmax_w = read(u64, args, 1);
                argmax_p = read(wo.Params, args, 3);
                argmax_meta = read(wo.ArgmaxMeta, args, 4);
                std.debug.assert(bx == 128);
            } else {
                const out_ptr: [*]i32 = @ptrFromInt(read(u64, args, 1));
                tf_weight_only_argmax_cuda_fused_cpu(@ptrFromInt(argmax_x), @ptrFromInt(argmax_w), out_ptr, argmax_p, argmax_meta.cols_per_tg);
                std.debug.assert(bx == 128 and gx == @as(c_uint, @intCast(argmax_p.rows)));
            }
            return 0;
        }
        const p = read(wo.Params, args, 5);
        last_params = p;
        if (id >= 100) {
            const control: c_int = @intCast((id - 100) / C.fast_bases.len);
            tf_weight_only_fast_cpu(@ptrFromInt(read(u64, args, 0)), @ptrFromInt(read(u64, args, 1)), @ptrFromInt(read(u64, args, 2)), @ptrFromInt(read(u64, args, 3)), @ptrFromInt(read(u64, args, 4)), p, control, read(c_int, args, 6), 0);
            return 0;
        }
        std.debug.assert(gx == (@as(u32, @intCast(p.n)) + 3) / 4 and gy == p.rows and bx == 128);
        tf_weight_only_cpu(@ptrFromInt(read(u64, args, 0)), @ptrFromInt(read(u64, args, 1)), @ptrFromInt(read(u64, args, 2)), @ptrFromInt(read(u64, args, 3)), @ptrFromInt(read(u64, args, 4)), p, @intCast(id - 1), read(c_int, args, 6));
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
    const text = try M.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), (@embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal")), true);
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

test "weight-only launch: fast and fused argmax opt-in paths match baseline on CUDA and Metal" {
    const a = T.allocator;
    const x_arr = try a.alignedAlloc(u16, .@"16", 4 * 512);
    defer a.free(x_arr);
    const w_arr = try a.alignedAlloc(u8, .@"16", 7 * 512 * 2);
    defer a.free(w_arr);
    var dummy: [16]u8 align(16) = @splat(0);
    var base_out: [4 * 7]u16 align(16) = @splat(0);
    var fast_out: [4 * 7]u16 align(16) = @splat(0);
    var parts_buf: [4 * 4 * 4]u32 align(16) = @splat(0);
    var argmax_out: [4]u32 align(16) = @splat(0);
    @memset(x_arr, 0);
    @memset(w_arr, 0);
    for (0..4) |r| {
        x_arr[r * 512] = 0x3f80;
        std.mem.writeInt(u16, w_arr[2 * ((r + 1) * 512) ..][0..2], 0x4000, .little);
    }
    std.mem.writeInt(u16, w_arr[2 * (5 * 512) ..][0..2], 0x4080, .little);
    const p: wo.Params = .{ .rows = 4, .n = 7, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 };

    // CUDA opt-in fast + argmax launch
    {
        var d = driver();
        const stream = cu.Stream.borrowed(&d, null);
        const image: [8]u8 align(8) = @splat(1);
        var k = try C.Kernels.loadWithOptions(&d, &image, true, .{ .fast = true, .fused_argmax = true });
        try T.expect(k.fast_enabled and k.supportsFusedArgmax(p));
        const xb = buf(&d, std.mem.sliceAsBytes(x_arr));
        const wb = buf(&d, w_arr);
        const sb = buf(&d, &dummy);
        const bo = buf(&d, std.mem.sliceAsBytes(&base_out));
        const fo = buf(&d, std.mem.sliceAsBytes(&fast_out));
        const pb = buf(&d, std.mem.sliceAsBytes(&parts_buf));
        const ao = buf(&d, std.mem.sliceAsBytes(&argmax_out));
        try k.testEncode(stream, p, view(&xb), view(&wb), view(&sb), view(&sb), view(&bo), .production, 0);
        try k.encode(stream, p, view(&xb), view(&wb), view(&sb), view(&sb), view(&fo));
        try T.expectEqualSlices(u16, &base_out, &fast_out);
        try T.expectEqual(@as(c_uint, 7), Trace.last_gx);
        try T.expectEqual(@as(c_uint, 1), Trace.last_gy);
        try T.expectEqual(@as(c_uint, 32), Trace.last_bx);
        try k.encodeArgmax(stream, p, view(&xb), view(&wb), view(&pb), view(&ao));
        for (argmax_out) |pick| try T.expectEqual(@as(u32, 5), pick);
        try k.close(stream);
        try T.expectEqual(@as(usize, 0), Trace.live);
    }

    // Metal opt-in fast + argmax launch
    {
        const text = try M.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), (@embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal")), true);
        defer a.free(text);
        var k = try M.Kernels.loadWithOptions(.{}, text, true, .{ .fast = true, .fused_argmax = true });
        try T.expect(k.fast_enabled and k.supportsFusedArgmax(p));
        const xv = mv(std.mem.sliceAsBytes(x_arr));
        const wv = mv(w_arr);
        const sv = mv(&dummy);
        const bv = mv(std.mem.sliceAsBytes(&base_out));
        const fv = mv(std.mem.sliceAsBytes(&fast_out));
        const pv = mv(std.mem.sliceAsBytes(&parts_buf));
        const av = mv(std.mem.sliceAsBytes(&argmax_out));
        @memset(&base_out, 0);
        @memset(&fast_out, 0);
        @memset(&argmax_out, 0);
        try k.testEncode(.{}, p, xv, wv, sv, sv, bv, .production, 0);
        try k.encode(.{}, p, xv, wv, sv, sv, fv);
        try T.expectEqualSlices(u16, &base_out, &fast_out);
        try T.expectEqual(@as(usize, 7), metal.groups.width);
        try T.expectEqual(@as(usize, 1), metal.groups.height);
        try T.expectEqual(@as(usize, 32), metal.threads.width);
        try k.encodeArgmax(.{}, p, xv, wv, pv, av);
        for (argmax_out) |pick| try T.expectEqual(@as(u32, 5), pick);
        k.deinit();
        try T.expectEqual(@as(usize, 0), metal.live);
    }
}
