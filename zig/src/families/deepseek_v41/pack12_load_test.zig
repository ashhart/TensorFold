//! TF_DSV41_PACK12 at the start (pack12_load.zig) over a driver whose device memory is the host's.
const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const abi = cuda.abi;
const load = @import("pack12_load.zig");
const Weights = @import("cuda_weights.zig").Weights;
const Runner = @import("run.zig").Runner;
const p12 = dk.pack12;
const t = std.testing;
const D = 5120;

const Device = struct {
    var spans: std.AutoHashMapUnmanaged(u64, []align(256) u8) = .empty;
    /// the check kernels' launches: the matrix, its twin, the last argument, the grid
    var checks: std.ArrayList(struct { w: u64, at: u64, last: c_int, grid: [2]c_uint }) = .empty;
    /// values the check kernels find changed in every twin
    var lost: i32 = 0;

    fn alloc(out: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        const s = t.allocator.alignedAlloc(u8, .fromByteUnits(256), n) catch return 1;
        out.* = @intFromPtr(s.ptr);
        spans.put(t.allocator, out.*, s) catch return 1;
        return 0;
    }
    fn free(p: abi.DevicePtr) callconv(.c) abi.Result {
        t.allocator.free((spans.fetchRemove(p) orelse return 1).value);
        return 0;
    }
    fn up(dst: abi.DevicePtr, src: ?*const anyopaque, n: usize) callconv(.c) abi.Result {
        @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn down(dst: ?*anyopaque, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
        return 0;
    }
    fn fill(p: abi.DevicePtr, v: u8, n: usize) callconv(.c) abi.Result {
        @memset(@as([*]u8, @ptrFromInt(p))[0..n], v);
        return 0;
    }
    fn function(out: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
        out.* = @ptrFromInt(if (std.mem.endsWith(u8, std.mem.span(name), "_pack12_check")) 2 else @as(usize, 1));
        return 0;
    }
    fn launch(f: abi.Function, gx: c_uint, gy: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        if (@intFromPtr(f.?) != 2) return 1; // the start launches the two checks alone
        const a = args.?;
        const bad: *i32 = @ptrFromInt(@as(*const u64, @ptrCast(@alignCast(a[2].?))).*);
        checks.append(t.allocator, .{ .w = @as(*const u64, @ptrCast(@alignCast(a[0].?))).*, .at = @as(*const u64, @ptrCast(@alignCast(a[1].?))).*, .last = @as(*const c_int, @ptrCast(@alignCast(a[3].?))).*, .grid = .{ gx, gy } }) catch return 1;
        bad.* += lost;
        return 0;
    }
    fn zero(out: *abi.Device) callconv(.c) abi.Result {
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, _: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
        out.* = 0;
        return 0;
    }
    fn sync(_: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
};

/// A rank with the gates of two layers and a draft layer, and the mixers of two layers.
const Rank = struct {
    d: cuda.Driver,
    k: dk.Kernels,
    w: Weights,
    r: Runner,
    arena: std.heap.ArenaAllocator,

    fn open(m: *Rank) !void {
        Device.lost = 0;
        m.d = undefined;
        m.d.func_name = null;
        m.d.api.cuMemAlloc_v2 = Device.alloc;
        m.d.api.cuMemFree_v2 = Device.free;
        m.d.api.cuMemcpyHtoD_v2 = Device.up;
        m.d.api.cuMemcpyDtoH_v2 = Device.down;
        m.d.api.cuMemsetD8_v2 = Device.fill;
        m.d.api.cuCtxGetDevice = Device.zero;
        m.d.api.cuDeviceGetAttribute = Device.attribute;
        m.d.api.cuStreamSynchronize = Device.sync;
        m.d.api.cuLaunchKernel = Device.launch;
        m.d.api.cuModuleGetFunction = Device.function;
        m.k = undefined;
        for (&m.k.mods) |*x| x.* = .{ .d = &m.d, .handle = @ptrFromInt(1) };
        m.k.ops.pack12 = null;
        m.w = .{ .gpa = t.allocator };
        m.arena = .init(t.allocator);
        m.r = .{ .gpa = t.allocator, .d = &m.d, .stream = .{ .d = &m.d, .handle = null }, .kernels = &m.k, .triton = undefined, .weights = &m.w };
        for ([_][]const u8{ "L0.moe.gate", "L1.moe.gate", "L40.moe.gate", "L0.moe.bias" }, [_]usize{ 24, 24, 8, 1 }) |name, rows| {
            const p = try matrix(&m.w, &m.d, rows * D);
            try m.w.map.put(t.allocator, try t.allocator.dupe(u8, name), .{ .ptr = p, .len = 2 * rows * D, .kind = .bf16, .sha256 = undefined, .shape = .{ rows, D, 1, 1 }, .rank = 2 });
        }
        for ([_][]const u8{ "s.L0.hc_attn.fn16", "s.L0.hc_ffn.fn16", "s.L1.hc_attn.fn16", "s.L1.hc_ffn.fn16" }) |role|
            try m.r.external(role, try matrix(&m.w, &m.d, p12.mixer.kinds * p12.mixer.columns));
    }

    fn close(m: *Rank) void {
        m.r.deinit();
        m.w.close() catch unreachable;
        m.arena.deinit();
        Device.checks.clearAndFree(t.allocator);
        t.expectEqual(0, Device.spans.count()) catch @panic("device memory lost");
        Device.spans.clearAndFree(t.allocator);
    }

    fn matrix(w: *Weights, d: *const cuda.Driver, n: usize) !u64 {
        const b = try cuda.DeviceBuffer.alloc(d, 2 * n);
        try w.bufs.append(t.allocator, b);
        var prng = std.Random.DefaultPrng.init(n);
        for (values(b.ptr, n)) |*v| v.* = 0x3c00 | (prng.random().int(u16) & 0x83ff);
        return b.ptr;
    }

    fn values(p: u64, n: usize) []u16 {
        return @as([*]u16, @ptrFromInt(p))[0..n];
    }

    fn install(m: *Rank, bits: u2) !void {
        try load.install(m.arena.allocator(), &m.d, &m.k, &m.w, &m.r, &.{ 0, 1 }, @bitCast(bits), 0);
    }
};

test "pack12 at the start: each matrix asked for has its twin on the device, checked there, and nothing else has one" {
    for ([_]struct { bits: u2, twins: u32 }{ .{ .bits = 1, .twins = 3 }, .{ .bits = 2, .twins = 4 }, .{ .bits = 3, .twins = 7 } }) |c| {
        var m: Rank = undefined;
        try m.open();
        defer m.close();
        try m.install(c.bits);
        const set = m.k.ops.pack12.?;
        try t.expectEqual(c.twins, set.twins.count());
        try t.expectEqual(c.twins, Device.checks.items.len);
        var held: u64 = 0;
        for (Device.checks.items) |x| {
            const twin = set.twins.get(x.w).?;
            try t.expectEqual(x.at, twin.at);
            held += twin.bytes;
            const plain = Rank.values(x.w, twin.plain / 2);
            const bytes = @as([*]const u8, @ptrFromInt(twin.at))[0..twin.bytes];
            if (twin.lines == 0) { // the check walks every row
                try t.expectEqual([2]c_uint{ @intCast(plain.len / D), 1 }, x.grid);
                try t.expectEqual(@as(c_int, @intCast(plain.len / D)), x.last);
                const p = (try p12.gate.pack(t.allocator, plain)).?;
                defer t.allocator.free(p.bytes);
                try t.expectEqualSlices(u8, p.bytes, bytes);
            } else {
                try t.expectEqual([2]c_uint{ 40, 4 }, x.grid);
                try t.expectEqual(@as(c_int, twin.lines), x.last);
                const p = (try p12.mixer.pack(t.allocator, plain)).?;
                defer t.allocator.free(p.bytes);
                try t.expectEqualSlices(u8, p.bytes, bytes);
            }
        }
        try t.expect(held <= load.resident(&m.w, 2, @bitCast(c.bits)));
    }
}

test "pack12 at the start: one value changed refuses the start, and no launch may use a twin" {
    var m: Rank = undefined;
    try m.open();
    defer m.close();
    Device.lost = 1;
    try t.expectError(error.Pack12NotExact, m.install(1));
    try t.expectEqual(null, m.k.ops.pack12);
}

test "pack12 at the start: a matrix that does not pack stays in BF16, and the ranks' digests tell" {
    var digests: [2]u64 = undefined;
    for (&digests, 0..) |*digest, i| {
        var m: Rank = undefined;
        try m.open();
        defer m.close();
        const gate = m.w.map.get("L1.moe.gate").?;
        const mixer = m.r.addressOf("s.L1.hc_ffn.fn16").?;
        var prng = std.Random.DefaultPrng.init(5);
        if (i == 1) for ([_][]u16{ Rank.values(gate.ptr, 24 * D), Rank.values(mixer, p12.mixer.kinds * p12.mixer.columns) }) |v| {
            for (v) |*x| x.* = prng.random().int(u16); // every binade there is
        };
        try m.install(3);
        const set = m.k.ops.pack12.?;
        try t.expectEqual(@as(u32, if (i == 0) 7 else 5), set.twins.count());
        try t.expectEqual(i == 0, set.twins.contains(gate.ptr) and set.twins.contains(mixer));
        digest.* = set.digest;
    }
    try t.expect(digests[0] != digests[1]);
}
