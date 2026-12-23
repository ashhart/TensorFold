//! The dense DFlash2 ops' RoPE call run by qwen4_dflash2.cu's own body on the CPU, from the words the ops upload.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense").dflash2_ops;
const Ops = dense.Ops;
const t = std.testing;

/// The kernel's source compiled for the CPU (build/qwen4_dflash2_cuda_host.zig).
extern fn tf_q4d2_cpu_rope(x: [*]const u16, pos: [*]const i32, table: [*]const f32, rows: u32, heads: u32, dim: u32, y: [*]u16) void;

const Rope = extern struct { rows: u32, heads: u32, dim: u32 };

/// A device whose memory is the host's: copies land at once and the one kernel launched is the rope's.
const Device = struct {
    var uploads: usize = 0;
    var launches: usize = 0;

    fn host(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        const p = t.allocator.alignedAlloc(u8, .@"16", len + 16) catch return cuda.abi.error_not_ready;
        std.mem.writeInt(usize, p[0..8], p.len, .little);
        out.* = p.ptr + 16;
        return 0;
    }
    fn free(p: ?*anyopaque) callconv(.c) cuda.abi.Result {
        const base = @as([*]align(16) u8, @ptrCast(@alignCast(p.?))) - 16;
        t.allocator.free(@as([]align(16) u8, @alignCast(base[0..std.mem.readInt(usize, base[0..8], .little)])));
        return 0;
    }
    fn copy(to: u64, from: ?*const anyopaque, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        @memcpy(@as([*]u8, @ptrFromInt(to))[0..len], @as([*]const u8, @ptrCast(from.?))[0..len]);
        uploads += 1;
        return 0;
    }
    fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const p = params.?;
        const a = arg(Rope, p[3]);
        tf_q4d2_cpu_rope(@ptrFromInt(arg(u64, p[0])), @ptrFromInt(arg(u64, p[1])), @ptrFromInt(arg(u64, p[2])), a.rows, a.heads, a.dim, @ptrFromInt(arg(u64, p[4])));
        launches += 1;
        return 0;
    }
    fn arg(comptime T: type, p: ?*anyopaque) T {
        return std.mem.bytesToValue(T, @as([*]const u8, @ptrCast(p.?))[0..@sizeOf(T)]);
    }
    fn ok(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn event(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(8);
        return 0;
    }
    fn record(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn done(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        return 0;
    }
};

fn wide(x: u16) f64 {
    return @as(f32, @bitCast(@as(u32, x) << 16));
}

test "dense DFlash2 RoPE: the uploaded words turn every pair by its position's angle in the kernel's own body" {
    var d: cuda.Driver = undefined;
    d.api.cuMemHostAlloc = Device.host;
    d.api.cuMemFreeHost = Device.free;
    d.api.cuMemcpyHtoDAsync_v2 = Device.copy;
    d.api.cuStreamSynchronize = Device.ok;
    d.api.cuEventCreate = Device.event;
    d.api.cuEventRecord = Device.record;
    d.api.cuEventQuery = Device.done;
    d.api.cuEventDestroy_v2 = Device.done;
    d.api.cuLaunchKernel = Device.launch;
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x1800) };
    defer {
        s.synchronize() catch unreachable;
        cuda.copy_source.dropSpares(&d, cuda.copy_source.current());
    }
    const bytes = 1 << 20; // past every offset the ops use, so a wrong word reads as zero, not out of bounds
    const small = try t.allocator.alignedAlloc(u8, .@"16", bytes);
    defer t.allocator.free(small);
    @memset(small, 0);
    const scratch = try t.allocator.alignedAlloc(u8, .@"16", bytes);
    defer t.allocator.free(scratch);
    const rows = 9;
    const heads = 2;
    const dim = 128;
    var x: [rows * heads * dim]u16 = undefined;
    var rng: std.Random.DefaultPrng = .init(43);
    for (&x) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().float(f32) - 0.5)) >> 16);
    var o: Ops = .{ .a = t.allocator, .t = undefined, .c = .{ .hidden = heads * dim, .tap_count = 1 }, .caches = &.{}, .cap = 0 };
    defer o.views.deinit(t.allocator);
    o.t.d = &d;
    o.t.s = s;
    o.rope_fn = .{ .d = &d, .handle = @ptrFromInt(16) };
    o.small = .{ .d = &d, .ptr = @intFromPtr(small.ptr), .len = bytes, .borrowed = true };
    o.scratch = .{ .d = &d, .ptr = @intFromPtr(scratch.ptr), .len = bytes, .borrowed = true };
    Device.uploads = 0;
    Device.launches = 0;
    var per: usize = 0;
    for ([_]struct { u64, f64 }{ .{ 0, 1e7 }, .{ 8190, 1e7 }, .{ 8190, 1.2e8 } }) |case| {
        var positions: [rows]u64 = undefined;
        for (&positions, 0..) |*p, i| p.* = case[0] + i;
        for (0..2) |again| { // a frame's second layer: the same positions, no new upload
            const before = Device.uploads;
            const in = try o.tapView(@intFromPtr(&x), rows); // any packed rows the ops can read back by handle
            const got = (try o.ops().vtable.rope(&o, 1, in, .{ .positions = &positions, .heads = heads, .dim = dim, .theta = case[1] })).handle;
            if (again == 0) per = Device.uploads - before else try t.expectEqual(before, Device.uploads);
            const y = @as([*]const u16, @ptrFromInt(o.views.items[got - 2].ptr))[0 .. rows * heads * dim];
            for (positions, 0..) |pos, r| for (0..heads) |h| for (0..dim / 2) |i| {
                const angle = @as(f64, @floatFromInt(pos)) / std.math.pow(f64, case[1], @as(f64, @floatFromInt(2 * i)) / dim);
                const at = (r * heads + h) * dim + i;
                const lo = wide(x[at]);
                const hi = wide(x[at + dim / 2]);
                // bf16's rounding, and the f32 angle's at positions near 8K
                try t.expectApproxEqAbs(lo * @cos(angle) - hi * @sin(angle), wide(y[at]), 4e-3);
                try t.expectApproxEqAbs(hi * @cos(angle) + lo * @sin(angle), wide(y[at + dim / 2]), 4e-3);
            };
        }
    }
    try t.expect(per > 0);
    try t.expectEqual(@as(usize, 6), Device.launches);
    // a pass of prompt rows, the widest the ops take: its last row turns by its own position
    const most = dense.absorb_rows;
    const many = try t.allocator.alloc(u16, most * heads * dim);
    defer t.allocator.free(many);
    for (many, 0..) |*v, i| v.* = x[i % x.len];
    var positions: [most]u64 = undefined;
    for (&positions, 0..) |*p, i| p.* = 4096 + i;
    const in = try o.tapView(@intFromPtr(many.ptr), most);
    const got = (try o.ops().vtable.rope(&o, 1, in, .{ .positions = &positions, .heads = heads, .dim = dim, .theta = 1e7 })).handle;
    const row = (most - 1) * heads * dim;
    const y = @as([*]const u16, @ptrFromInt(o.views.items[got - 2].ptr))[row .. row + dim];
    for (0..dim / 2) |i| {
        const angle = @as(f64, @floatFromInt(positions[most - 1])) / std.math.pow(f64, 1e7, @as(f64, @floatFromInt(2 * i)) / dim);
        try t.expectApproxEqAbs(wide(many[row + i]) * @cos(angle) - wide(many[row + i + dim / 2]) * @sin(angle), wide(y[i]), 4e-3);
    }
    try t.expectError(error.DFlash2AbsorbRows, o.tapView(@intFromPtr(many.ptr), most + 1));
}
