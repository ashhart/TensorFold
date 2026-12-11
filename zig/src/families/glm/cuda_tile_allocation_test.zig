//! Exercise the real tiler at the CUDA allocator boundary against the frozen main production implementation.
const std = @import("std");
const cuda = @import("cuda");
const actual = @import("cuda_tile.zig");
const baseline = @import("cuda_tile_main_test.zig");
const mm = @import("cuda_mm.zig");
const ranks = @import("cuda_ranks.zig");
const Weights = @import("cuda_weights.zig").Weights;
const t = std.testing;
const Event = struct { kind: enum { alloc, free }, ptr: u64, bytes: usize };
const Trace = struct { events: [16]Event = undefined, count: usize = 0, launches: usize = 0 };
const Record = struct {
    var trace: Trace = .{};
    var next: u64 = 0x10000000;
    var allocations: [8]Event = undefined;
    var count: usize = 0;
    fn alloc(out: *u64, bytes: usize) callconv(.c) c_int {
        out.* = next;
        next += bytes + 4096;
        const event: Event = .{ .kind = .alloc, .ptr = out.*, .bytes = bytes };
        allocations[count] = event;
        count += 1;
        trace.events[trace.count] = event;
        trace.count += 1;
        return 0;
    }
    fn free(ptr: u64) callconv(.c) c_int {
        for (allocations[0..count]) |a| if (a.ptr == ptr) {
            trace.events[trace.count] = .{ .kind = .free, .ptr = ptr, .bytes = a.bytes };
            trace.count += 1;
            return 0;
        };
        unreachable;
    }
    fn copy(_: u64, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn fill(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn download(dst: ?*anyopaque, _: u64, bytes: usize) callconv(.c) c_int {
        @memset(@as([*]u8, @ptrCast(dst.?))[0..bytes], 0);
        return 0;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) c_int {
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) c_int {
        out.* = 0;
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        trace.launches += 1;
        return 0;
    }
};
fn run(comptime Tiler: type, n: usize, hidden: usize, settings: ranks.Settings) !Trace {
    Record.trace = .{};
    Record.next = 0x10000000;
    Record.count = 0;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemAlloc_v2 = Record.alloc;
    d.api.cuMemFree_v2 = Record.free;
    d.api.cuMemcpyDtoDAsync_v2 = Record.copy;
    d.api.cuMemsetD8Async = Record.fill;
    d.api.cuMemcpyDtoH_v2 = Record.download;
    d.api.cuStreamSynchronize = Record.sync;
    d.api.cuLaunchKernel = Record.launch;
    d.api.cuCtxGetDevice = Record.device;
    d.api.cuDeviceGetAttribute = Record.attribute;
    cuda.download_stage.forget();
    defer cuda.download_stage.forget();
    var kernels: mm.Kernels = undefined;
    kernels.tile = .{ .d = &d, .handle = @ptrFromInt(1) };
    kernels.tile12 = .{ .d = &d, .handle = @ptrFromInt(2) };
    kernels.pdl = false;
    var w: Weights = .{ .gpa = t.allocator, .config = undefined, .share = undefined };
    w.config.hidden = @intCast(hidden);
    w.share.vocab = .{ .lo = 0, .hi = n };
    w.head = .{ .bf16 = if (n == 0) 0 else 0x1000 };
    var packs: mm.Packed = .{};
    defer t.allocator.free(packs.ptrs);
    defer t.allocator.free(packs.bits);
    const tiler: Tiler = .{ .gpa = t.allocator, .mk = &kernels, .s = .{ .d = &d, .handle = null }, .d = &d, .enabled = settings.tiled, .dense = settings.dense_bits, .head = settings.head_bits, .packs = &packs };
    try tiler.apply(&w);
    return Record.trace;
}
fn same(a: Trace, b: Trace) !void {
    if (a.count != b.count) std.debug.print("main allocation trace: {any}\ncurrent allocation trace: {any}\n", .{ a.events[0..a.count], b.events[0..b.count] });
    try t.expectEqual(a.count, b.count);
    for (a.events[0..a.count], b.events[0..b.count]) |x, y| try t.expectEqualDeep(x, y);
    try t.expectEqual(a.launches, b.launches);
}
test "GLM tiler allocations: unset widths match main's exact allocation and free order" {
    const Env = struct {
        fn get(_: [:0]const u8) ?[]const u8 {
            return null;
        }
    };
    var problem: []const u8 = "";
    const settings = try ranks.Settings.read(&Env.get, &problem);
    try t.expectEqual(@as(u8, 16), settings.dense_bits);
    try t.expectEqual(@as(u8, 16), settings.head_bits);
    for ([_]usize{ 64, 128, 256, 0 }) |n| for ([_]usize{ 64, 128 }) |hidden| {
        const main = try run(baseline.Tiler, n, hidden, settings);
        const current = try run(actual.Tiler, n, hidden, settings);
        try same(main, current);
        try t.expectEqual(@as(usize, if (n == 0) 0 else 2), main.count);
        if (n != 0) {
            try t.expectEqual(n * hidden * 2, main.events[0].bytes);
            try t.expectEqual(@as(usize, 1), main.launches);
        }
    };
}
test "GLM tiler allocations: only an eligible width12 linear obtains the raw counter" {
    const settings: ranks.Settings = .{ .head_bits = 12 };
    const selected = try run(actual.Tiler, 128, 128, settings);
    try t.expectEqual(@as(usize, 4), selected.count);
    try t.expect(selected.events[0].kind == .alloc);
    try t.expectEqual(@as(usize, 128 * 128 * 2), selected.events[0].bytes);
    try t.expectEqual(@as(usize, 4), selected.events[1].bytes);
    try t.expect(selected.events[2].kind == .free);
    try t.expectEqual(@as(usize, 4), selected.events[2].bytes);
    const empty = try run(actual.Tiler, 0, 128, settings);
    try t.expectEqual(@as(usize, 0), empty.count);
}
test "GLM tiler allocations: a dense12 setting without a dense linear adds no counter" {
    const main = try run(baseline.Tiler, 128, 128, .{});
    const current = try run(actual.Tiler, 128, 128, .{ .dense_bits = 12 });
    try same(main, current);
}
