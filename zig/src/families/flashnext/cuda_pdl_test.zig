//! Record the production CUDA boundary: changing PDL changes only the launch attribute.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const policy = @import("cuda_pdl.zig");
const S = @import("cuda_shape.zig").flashnext;
const Glue = @import("cuda_glue.zig").NS(S).Glue;
const Kernels = @import("cuda_batch_kernels.zig").NS(S).Kernels;
const ops = @import("cuda_batch_ops.zig").NS(S);
const gdn = @import("cuda_gdn_fused.zig").NS(S);
const env = @import("sys").env;

const Record = struct {
    grid: [3]u32,
    block: [3]u32,
    shared: u32,
    stream: cuda.abi.Stream,
    function: cuda.abi.Function,
    pdl: bool,
    bytes: [256]u8 = @splat(0),
    used: usize = 0,
};
const Mock = struct {
    var got: Record = undefined;
    var sizes: []const u16 = &.{};
    var calls: usize = 0;
    var capability_calls: usize = 0;
    var major: c_int = 12;
    var minor: c_int = 1;
    fn record(f: cuda.abi.Function, grid: [3]u32, block: [3]u32, shared: u32, s: cuda.abi.Stream, args: ?[*]?*anyopaque, pdl: bool) cuda.abi.Result {
        got = .{ .grid = grid, .block = block, .shared = shared, .stream = s, .function = f, .pdl = pdl };
        for (sizes, 0..) |n, i| {
            const p: [*]const u8 = @ptrCast(args.?[i].?);
            @memcpy(got.bytes[got.used..][0..n], p[0..n]);
            got.used += n;
        }
        calls += 1;
        return 0;
    }
    fn plain(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, s: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return record(f, .{ gx, gy, gz }, .{ bx, by, bz }, shared, s, args, false);
    }
    fn extended(c: *const cuda.abi.LaunchConfig, f: cuda.abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        std.debug.assert(c.num_attrs == 1);
        std.debug.assert(c.attrs.?[0].id == .programmatic_stream_serialization and c.attrs.?[0].value.int == 1);
        return record(f, .{ c.grid_x, c.grid_y, c.grid_z }, .{ c.block_x, c.block_y, c.block_z }, c.shared_bytes, c.stream, args, true);
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        capability_calls += 1;
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, key: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = if (key == .compute_capability_major) major else minor;
        return 0;
    }
};
fn driver() cuda.Driver {
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Mock.plain;
    d.api.cuLaunchKernelEx = Mock.extended;
    d.api.cuCtxGetDevice = Mock.device;
    d.api.cuDeviceGetAttribute = Mock.attribute;
    return d;
}
fn function(d: *const cuda.Driver) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(0x40) };
}
fn stream(d: *const cuda.Driver) cuda.Stream {
    return .{ .d = d, .handle = @ptrFromInt(0x80) };
}
fn same(off: Record) !void {
    try t.expect(!off.pdl and Mock.got.pdl);
    var on = Mock.got;
    on.pdl = false;
    try t.expectEqualDeep(off, on);
}
fn expected(a: *cuda.Args) void {
    Mock.sizes = a.sizes[0..a.count];
}
fn bytes(a: *const cuda.Args) !void {
    var payload: [256]u8 = @splat(0);
    var used: usize = 0;
    for (a.offsets[0..a.count], a.sizes[0..a.count]) |at, n| {
        @memcpy(payload[used..][0..n], a.storage[at..][0..n]);
        used += n;
    }
    try t.expectEqual(used, Mock.got.used);
    try t.expectEqualSlices(u8, &payload, &Mock.got.bytes);
}

test "Flash Next PDL: strict opt-in defaults off, refuses malformed values and gates sm90" {
    const name = "TF_FLASHNEXT_PDL";
    const saved = if (std.c.getenv(name)) |p| try t.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer {
        if (saved) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else {
            _ = env.unsetenv(name);
        }
    }
    const d = driver();
    Mock.capability_calls = 0;
    _ = env.unsetenv(name);
    try t.expect(!try policy.read(&d));
    _ = env.setenv(name, "0", 1);
    try t.expect(!try policy.read(&d));
    try t.expectEqual(@as(usize, 0), Mock.capability_calls);
    for ([_][]const u8{ "yes", "2", "1 ", "00" }) |bad| {
        const z = try t.allocator.dupeSentinel(u8, bad, 0);
        defer t.allocator.free(z);
        _ = env.setenv(name, z, 1);
        try t.expectError(error.InvalidEnvironment, policy.read(&d));
    }
    _ = env.setenv(name, "1", 1);
    for ([_]u32{ 80, 89, 90, 100, 121 }) |cap| {
        Mock.major = @intCast(cap / 10);
        Mock.minor = @intCast(cap % 10);
        try t.expectEqual(cap >= 90, try policy.read(&d));
    }
}

test "Flash Next PDL: HC and attention preserve argument bytes and launch geometry" {
    const d = driver();
    const f = function(&d);
    const s = stream(&d);
    var g: Glue = undefined;
    g.f.add_streams = f;
    g.f.gate = f;
    var a: cuda.Args = .{};
    for ([_]u64{ 0x1000, 0x2000, 0x3000 }) |v| a.add(v);
    a.add(@as(c_int, 512));
    a.add(@as(c_int, 4));
    expected(&a);
    g.pdl = false;
    try g.addStreams(s, 0x1000, 0x2000, 0x3000, 3, 512, 4);
    const off = Mock.got;
    try bytes(&a);
    try t.expectEqual([3]u32{ 3, 2, 1 }, off.grid);
    g.pdl = true;
    try g.addStreams(s, 0x1000, 0x2000, 0x3000, 3, 512, 4);
    try same(off);
    Mock.sizes = &.{ 8, 8, 8, 8, 4, 4 };
    g.pdl = false;
    try g.attnGate(s, 1, 2, 3, 4, 2, 100, 24, 256);
    const gate = Mock.got;
    g.pdl = true;
    try g.attnGate(s, 1, 2, 3, 4, 2, 100, 24, 256);
    try same(gate);
}

test "Flash Next PDL: shared router stays plain by default, guarded logits shapes and topk retain bytes" {
    const d = driver();
    const f = function(&d);
    const s = stream(&d);
    var router: cuda.route_rows.RouteRows = .{
        .mod = undefined,
        .logits_fn = f,
        .few_fn = f,
        .w1_fn = f,
        .eb2_k256_fn = f,
        .eb4_k128_fn = f,
        .wide_fn = f,
        .mid32_fn = f,
        .mid64_fn = f,
        .slice_fn = f,
        .fused_fn = f,
        .fused_v2_fn = f,
        .topk_fn = f,
        .topk_warp_fn = f,
        .topk_warp_ep_fn = f,
        .topk_plan_r8_fn = f,
        .logits_topk_bm128_fn = f,
    };
    try t.expect(!router.pdl);
    Mock.sizes = &.{ 8, 4, 8, 8, 4, 4, 4 };
    for ([_]usize{ 1, 16, 17, 512 }) |rows| {
        // d=6144 exceeds slice_most so rows 1..16 hit guarded few_fn, 17 hits logits_fn, 512 hits wide_fn.
        router.pdl = false;
        try router.logits(s, 0x1000, 6144, 0x2000, 0x3000, rows, 6144, 512);
        const off = Mock.got;
        router.pdl = true;
        try router.logits(s, 0x1000, 6144, 0x2000, 0x3000, rows, 6144, 512);
        try same(off);
    }
    // Unguarded slice_fn stays plain even when router.pdl is set.
    router.pdl = true;
    try router.logits(s, 0x1000, 256, 0x2000, 0x3000, 1, 256, 512);
    try t.expect(!Mock.got.pdl);
    // Guarded block topk (> warp_experts) takes pdl; unguarded warp topk stays plain.
    Mock.sizes = &.{ 8, 4, 4, 4, 8, 8, 4, 4 };
    router.pdl = false;
    try router.topk(s, 1, 521, 520, 10, 2, 3, 11, 2, true);
    const off = Mock.got;
    router.pdl = true;
    try router.topk(s, 1, 521, 520, 10, 2, 3, 11, 2, true);
    try same(off);
    Mock.sizes = &.{ 8, 4, 4, 4, 8, 8, 4, 4, 4 };
    try router.topk(s, 1, 513, 512, 10, 2, 3, 11, 2, true);
    try t.expect(!Mock.got.pdl);
    const calls = Mock.calls;
    try t.expectError(error.RowShape, router.logits(s, 1, 256, 0x2000, 3, 1, 256, 512));
    try router.logits(s, 0x1000, 256, 0x2000, 3, 0, 256, 512);
    try t.expectEqual(calls, Mock.calls);
}

test "Flash Next PDL: batch sum keeps bytes, no-op copies issue no dependent launch" {
    const d = driver();
    const s = stream(&d);
    var k: Kernels = undefined;
    k.sum = function(&d);
    Mock.sizes = &.{ 8, 8, 4, 8, 4 };
    k.pdl = false;
    try ops.sumSlices(&k, s, 1, 2, true, 257, 8);
    const off = Mock.got;
    k.pdl = true;
    try ops.sumSlices(&k, s, 1, 2, true, 257, 8);
    try same(off);
    const calls = Mock.calls;
    try ops.copyCols(&k, s, 1, 16, 0, 16, 16, 1);
    try t.expectEqual(calls, Mock.calls);
}

test "Flash Next PDL: full and half GDN fused and norm preserve bytes and shared memory" {
    const d = driver();
    const f = function(&d);
    const s = stream(&d);
    for ([_]@import("cuda_heads.zig").NS(S).Heads{ .full, .half }) |h| {
        const in: gdn.In = .{ .proj = 1, .conv = 2, .cw = 3, .a_log = 4, .dt = 5, .state = 6, .state_out = 6, .norm = 7, .heads = h };
        const sizes = [_]u16{ 8, 8, 8, 8, 8, 8, 8, 4, 8, 4, 8, 8, 8, 4, 8, 4, 8 };
        Mock.sizes = sizes[0..if (h.nv == 48) 17 else 13];
        try gdn.launch(f, false, s, in, 64, 8, 9);
        const off = Mock.got;
        try gdn.launch(f, true, s, in, 64, 8, 9);
        try same(off);
        try t.expect(off.shared > 0);
        Mock.sizes = &.{ 8, 8, 8, 4, 8, 8 };
        try gdn.norm(f, false, s, 1, 2, 3, 4, 5, 17, h);
        const norm = Mock.got;
        try gdn.norm(f, true, s, 1, 2, 3, 4, 5, 17, h);
        try same(norm);
    }
}

/// A router whose kernels are each their own handle, so a recorded launch names the kernel it took.
fn router121(d: *const cuda.Driver) cuda.route_rows.RouteRows {
    const h = struct {
        fn at(dr: *const cuda.Driver, v: usize) cuda.Function {
            return .{ .d = dr, .handle = @ptrFromInt(v) };
        }
    }.at;
    return .{
        .mod = undefined,
        .sm = 121,
        .logits_fn = h(d, 0x100),
        .few_fn = h(d, 0x110),
        .w1_fn = h(d, 0x120),
        .eb2_k256_fn = h(d, 0x130),
        .eb4_k128_fn = h(d, 0x140),
        .wide_fn = h(d, 0x150),
        .mid32_fn = h(d, 0x160),
        .mid64_fn = h(d, 0x170),
        .slice_fn = h(d, 0x180),
        .fused_fn = h(d, 0x190),
        .fused_v2_fn = h(d, 0x1a0),
        .topk_fn = h(d, 0x1b0),
        .topk_warp_fn = h(d, 0x1c0),
        .topk_warp_ep_fn = h(d, 0x1d0),
        .topk_plan_r8_fn = h(d, 0x1e0),
        .logits_topk_bm128_fn = h(d, 0x1f0),
    };
}

fn took(r: Record) usize {
    return @intFromPtr(r.function);
}

test "Flash Next PDL: sm_121 router logits take EB2 through 8 rows and EB4 through 32, then sm 0's launch" {
    const d = driver();
    const s = stream(&d);
    const rr = cuda.route_rows;
    var router = router121(&d);
    var base = router;
    base.sm = 0;
    Mock.sizes = &.{ 8, 4, 8, 8, 4, 4, 4 };
    const Want = struct { rows: usize, f: usize, grid: [3]u32, shared: u32 };
    for ([_]Want{
        .{ .rows = 1, .f = 0x130, .grid = .{ 1, 129, 1 }, .shared = rr.eb2_k256_shared },
        .{ .rows = 8, .f = 0x130, .grid = .{ 1, 129, 1 }, .shared = rr.eb2_k256_shared },
        .{ .rows = 9, .f = 0x140, .grid = .{ 1, 65, 1 }, .shared = rr.eb4_k128_shared },
        .{ .rows = 32, .f = 0x140, .grid = .{ 2, 65, 1 }, .shared = rr.eb4_k128_shared },
    }) |w| {
        router.pdl = false;
        try router.logits(s, 0x1000, 2560, 0x2000, 0x3000, w.rows, 2560, 257);
        const off = Mock.got;
        try t.expectEqual(w.f, took(off));
        try t.expectEqual(w.grid, off.grid);
        try t.expectEqual([3]u32{ 32, 1, 1 }, off.block);
        try t.expectEqual(w.shared, off.shared);
        router.pdl = true;
        try router.logits(s, 0x1000, 2560, 0x2000, 0x3000, w.rows, 2560, 257);
        try same(off);
        // sm 0 takes neither split at those rows, with the same argument bytes
        try base.logits(s, 0x1000, 2560, 0x2000, 0x3000, w.rows, 2560, 257);
        try t.expectEqualSlices(u8, &off.bytes, &Mock.got.bytes);
        try t.expect(took(Mock.got) != 0x130 and took(Mock.got) != 0x140);
    }
    for ([_]usize{ 33, 64, 300 }) |rows| for ([_]bool{ false, true }) |pdl| {
        router.pdl = pdl;
        base.pdl = pdl;
        try base.logits(s, 0x1000, 2560, 0x2000, 0x3000, rows, 2560, 257);
        const want = Mock.got;
        try router.logits(s, 0x1000, 2560, 0x2000, 0x3000, rows, 2560, 257);
        try t.expectEqualDeep(want, Mock.got);
    };
}

test "Flash Next PDL: the fused plan and BM128 router refuse unsupported shapes before any launch" {
    const d = driver();
    const s = stream(&d);
    const router = router121(&d);
    const calls = Mock.calls;
    // rows, experts, picks, slots: 1-8 rows, 1-256 experts, 1-8 picks within them, the picks and the shared slot
    for ([_][4]usize{
        .{ 0, 256, 8, 9 },  .{ 9, 256, 8, 9 }, .{ 8, 257, 8, 9 },  .{ 8, 0, 1, 2 },   .{ 8, 256, 0, 1 },
        .{ 8, 256, 9, 10 }, .{ 8, 4, 5, 6 },   .{ 8, 256, 8, 10 }, .{ 8, 256, 8, 8 },
    }) |v| try t.expectError(error.RowShape, router.topkPlanR8(s, 0x1000, v[1] + 1, v[1], v[2], v[0], v[3], 1, 2, 3, 4, 5));
    try t.expectError(error.RowShape, router.topkPlanR8(s, 0x1000, 256, 256, 8, 8, 9, 1, 2, 3, 4, 5)); // no gate column
    const Bm = struct { x: u64 = 0x1000, x_ld: usize = 2560, w: u64 = 0x2000, rows: usize = 256, d: usize = 2560, e: usize = 256, k: usize = 8, slots: usize = 9, shared: bool = true };
    for ([_]Bm{
        .{ .rows = 255 },    .{ .d = 2576 },  .{ .d = 0 },                      .{ .x_ld = 2564 }, .{ .x = 0x1008 },
        .{ .w = 0x2008 },    .{ .e = 0 },     .{ .e = 257 },                    .{ .k = 0 },       .{ .k = 9, .slots = 10 },
        .{ .e = 4, .k = 5 }, .{ .slots = 8 }, .{ .shared = false, .slots = 7 },
    }) |v| try t.expect(!try router.logitsTopkBm128(s, v.x, v.x_ld, v.w, 3, 4, v.rows, v.d, v.e, v.k, v.slots, v.shared));
    try t.expectEqual(calls, Mock.calls);
}

test "Flash Next PDL: the fused plan follows the router's PDL, BM128 stays a plain launch at an odd 37 experts" {
    const d = driver();
    const s = stream(&d);
    var router = router121(&d);
    Mock.sizes = &.{ 8, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8 };
    router.pdl = false;
    try router.topkPlanR8(s, 0x1000, 257, 256, 8, 8, 9, 1, 2, 3, 4, 5);
    const off = Mock.got;
    try t.expectEqual(@as(usize, 0x1e0), took(off));
    try t.expectEqual([3]u32{ 1, 1, 1 }, off.grid);
    try t.expectEqual([3]u32{ 256, 1, 1 }, off.block);
    router.pdl = true;
    try router.topkPlanR8(s, 0x1000, 257, 256, 8, 8, 9, 1, 2, 3, 4, 5);
    try same(off);
    Mock.sizes = &.{ 8, 4, 8, 8, 8, 4, 4, 4, 4, 4, 4 };
    for ([_]bool{ false, true }) |pdl| {
        router.pdl = pdl;
        try t.expect(try router.logitsTopkBm128(s, 0x1000, 2560, 0x2000, 3, 4, 300, 2560, 37, 6, 7, true));
        try t.expect(!Mock.got.pdl);
        try t.expectEqual(@as(usize, 0x1f0), took(Mock.got));
        try t.expectEqual([3]u32{ 3, 1, 1 }, Mock.got.grid);
        try t.expectEqual([3]u32{ 512, 1, 1 }, Mock.got.block);
        try t.expectEqual(cuda.route_rows.fused_bm128_shared, Mock.got.shared);
    }
}
