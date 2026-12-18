const std = @import("std");
const cuda = @import("cuda");
const tp = @import("tp");
const dk = @import("dsv41_kernels");
const env = @import("sys").env;
const Kv = @import("cuda_kv.zig").Kv;
const Config = @import("config.zig").Config;
const t = std.testing;
const abi = cuda.abi;
const agree_bytes = 4 * 64 * 512 * 2;

var held: [16]?[]u8 = @splat(null);
var sizes: [16]usize = @splat(0);
var count: usize = 0;
var live: usize = 0;

fn alloc(out: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
    const bytes = t.allocator.alloc(u8, n) catch return abi.error_not_ready;
    held[count] = bytes;
    sizes[count] = n;
    count += 1;
    live += n;
    out.* = count * 256;
    return 0;
}

fn free(ptr: abi.DevicePtr) callconv(.c) abi.Result {
    const i = ptr / 256 - 1;
    const bytes = held[i].?;
    live -= bytes.len;
    t.allocator.free(bytes);
    held[i] = null;
    return 0;
}

fn fill8(_: abi.DevicePtr, _: u8, _: usize) callconv(.c) abi.Result {
    return 0;
}

fn fill32(_: abi.DevicePtr, _: u32, _: usize) callconv(.c) abi.Result {
    return 0;
}

fn fill8Async(p: abi.DevicePtr, v: u8, n: usize, _: abi.Stream) callconv(.c) abi.Result {
    return fill8(p, v, n);
}

fn fill32Async(p: abi.DevicePtr, v: u32, n: usize, _: abi.Stream) callconv(.c) abi.Result {
    return fill32(p, v, n);
}

fn streamCreate(out: *abi.Stream, _: c_uint) callconv(.c) abi.Result {
    out.* = null;
    return 0;
}

fn streamDestroy(_: abi.Stream) callconv(.c) abi.Result {
    return 0;
}

const names = [_][:0]const u8{
    "TF_DSV41_KV_SPLIT_COMPACT", "TF_DSV41_KV_SPLIT_DEDUP",
    "TF_DSV41_KV_SPLIT_HISTORY", "TF_DSV41_KV_SKIP_CLEAN_SYNC",
};

const Environment = struct {
    saved: [names.len]?[:0]u8 = @splat(null),

    fn init() !Environment {
        var e: Environment = .{};
        errdefer for (e.saved) |value| if (value) |s| t.allocator.free(s);
        for (names, 0..) |name, i| {
            if (@import("sys").environment.Process.get(.{}, name)) |value| e.saved[i] = try t.allocator.dupeSentinel(u8, value, 0);
        }
        return e;
    }

    fn deinit(e: *Environment) void {
        for (names, e.saved) |name, value| {
            if (value) |s| {
                _ = env.setenv(name, s, 1);
                t.allocator.free(s);
            } else _ = env.unsetenv(name);
        }
    }

    fn set(history: [:0]const u8, dedup: bool) void {
        _ = env.setenv(names[0], "force", 1);
        _ = env.setenv(names[1], if (dedup) "1" else "0", 1);
        _ = env.setenv(names[2], history, 1);
        _ = env.setenv(names[3], "0", 1);
    }
};

fn initCase(gpa: std.mem.Allocator) !void {
    var d = @import("load_mock.zig").init();
    d.api.cuMemAlloc_v2 = alloc;
    d.api.cuMemFree_v2 = free;
    d.api.cuMemsetD8_v2 = fill8;
    d.api.cuMemsetD32_v2 = fill32;
    d.api.cuMemsetD8Async = fill8Async;
    d.api.cuMemsetD32Async = fill32Async;
    d.api.cuStreamCreate = streamCreate;
    d.api.cuStreamDestroy_v2 = streamDestroy;
    const before = cuda.memory.usage(false);
    count = 0;
    live = 0;
    var kernels: dk.Kernels = undefined;
    kernels.ops.kv_hist = null;
    const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    kernels.ops.kv_dedup = @splat(f);
    var runner: @import("run.zig").Runner = .{ .gpa = gpa, .d = &d, .stream = .{ .d = &d, .handle = null }, .kernels = &kernels, .triton = undefined, .weights = undefined };
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    var group = tp.host.Group.init(2);
    var rank = group.rank(1);
    const cfg: Config = .{ .layers = 3 };
    const result = Kv.init(gpa, &d, &ctx, &cfg, .{ .tokens = 1024, .capacity = 256, .split = true }, &runner, rank.iface());
    if (result) |k| {
        try t.expect(k.agree != null);
        try t.expectEqual(@as(usize, agree_bytes), k.agree.?.len);
        try k.close();
    } else |_| {}
    try t.expectEqual(@as(usize, 0), live);
    for (held) |bytes| try t.expect(bytes == null);
    const after = cuda.memory.usage(false);
    try t.expectEqual(before.device, after.device);
    try t.expectEqual(before.allocs, after.allocs);
    if (result) |_| {} else |err| return err;
}

test "KV init: agreement and dedup scratch unwind after missing history kernels or invalid history" {
    var e = try Environment.init();
    defer e.deinit();
    for ([_]bool{ false, true }) |dedup| {
        Environment.set("1", dedup);
        try t.expectError(error.MissingKernel, initCase(t.allocator));
        try t.expectEqual(@as(usize, agree_bytes), sizes[count - 1]);
        Environment.set("invalid", dedup);
        try t.expectError(error.InvalidEnvironment, initCase(t.allocator));
        try t.expectEqual(@as(usize, agree_bytes), sizes[count - 1]);
    }
}

test "KV init: host OOM and every device allocation OOM release all scratch" {
    var e = try Environment.init();
    defer e.deinit();
    for ([_]bool{ false, true }) |dedup| {
        Environment.set("0", dedup);
        try t.checkAllAllocationFailures(t.allocator, initCase, .{});
        try initCase(t.allocator);
        const allocations = count;
        const lengths = sizes;
        try t.expectEqual(@as(usize, agree_bytes), lengths[allocations - 1]);
        const before = cuda.memory.usage(false);
        var budget: u64 = before.device + before.host;
        for (lengths[0..allocations]) |n| {
            budget += n;
            const old = try cuda.memory.setAllocationLimit(budget - 1);
            defer _ = cuda.memory.setAllocationLimit(old) catch unreachable;
            try t.expectError(error.OutOfDeviceMemory, initCase(t.allocator));
        }
    }
}
