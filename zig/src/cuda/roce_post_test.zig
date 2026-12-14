//! The actual RoCE gather/post launch, its frozen gather prefix and refusals, recorded without a GPU.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const Gather = @import("roce.zig").Gather;
const Layout = @import("roce_layout.zig").Layout;
const post = @import("roce_launch.zig");
const t = std.testing;
const Seen = struct {
    var calls: usize = 0;
    var f: usize = 0;
    var grid: u32 = 0;
    var block: u32 = 0;
    var args: [20]u64 = @splat(0);
    fn launch(fun: abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, argv: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        calls += 1;
        f = @intFromPtr(fun);
        grid = gx;
        block = bx;
        args = @splat(0);
        for (0..@as(usize, if (f == 2) 20 else 14)) |i| {
            const p = argv.?[i].?;
            args[i] = if (i == 2 or i == 3 or (i >= 10 and i <= 13) or i >= 18)
                @as(*align(1) const u32, @ptrCast(p)).*
            else
                @as(*align(1) const u64, @ptrCast(p)).*;
        }
        return abi.success;
    }
};
fn gather(d: *Driver) Gather {
    var g: Gather = undefined;
    g.d = d;
    g.f = .{ .d = d, .handle = @ptrFromInt(1) };
    g.post_fn = .{ .d = d, .handle = @ptrFromInt(2) };
    g.sum_f32_fn = .{ .d = d, .handle = @ptrFromInt(3) };
    g.region_dev = 0x100000;
    g.layout = Layout.of(65536, 2);
    g.counters = .{ .d = d, .ptr = 0x20000, .len = 256 };
    g.rank = 1;
    g.world = 2;
    g.plan = .{};
    g.plan.stripes = 2;
    g.max_bytes = 65536;
    g.gathers = 0;
    return g;
}

test "GLM gather post: actual launch retains the fourteen gather arguments, grid class and counters" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.launch;
    var g = gather(&d);
    const s: Stream = .{ .d = &d, .handle = null };
    const p: post.Post = .{ .x = 0x40000, .out = 0x40000, .post = 0x50000, .comb = 0x60000, .rows = 3, .dims = 4096, .hc = true };
    Seen.calls = 0;
    try g.gather(s.handle, 0x70000, 0x80000, p.bytes());
    const frozen = [_]u64{ 0x70000, 0x80000, 3072, 1, 0x100000 + g.layout.recv, 0x100000 + g.layout.flags, 0x100000 + g.layout.send, 0x100000 + g.layout.ctrl, g.layout.slot_bytes, 0x20000, 2, 100_000_000, 2, 2 };
    try t.expectEqualSlices(u64, &frozen, Seen.args[0..14]);
    try t.expectEqual(@as(usize, 1), Seen.f);
    try t.expect(try g.gatherPost(s.handle, 0x70000, 0x80000, p));
    try t.expectEqualSlices(u64, &frozen, Seen.args[0..14]);
    try t.expectEqualSlices(u64, &.{ 0x40000, 0x40000, 0x50000, 0x60000, 4096, 1 }, Seen.args[14..20]);
    try t.expectEqual(@as(usize, 2), Seen.f);
    try t.expectEqual(@as(u32, 4), Seen.grid);
    try t.expectEqual(@as(u32, 512), Seen.block);
    try t.expectEqual(@as(u64, 2), g.gathers);
    try t.expectEqual(@as(usize, 2), Seen.calls);
}

test "GLM gather post: old images, non-TP2 groups and oversize calls leave the old path available" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    var g = gather(&d);
    var p: post.Post = .{ .x = 0x40000, .out = 0x40000, .rows = 1, .dims = 6144, .hc = false };
    const f = g.post_fn;
    g.post_fn = null;
    try t.expect(!try g.gatherPost(null, 0, 0, p));
    g.post_fn = f;
    g.world = 3;
    try t.expect(!try g.gatherPost(null, 0, 0, p));
    g.world = 2;
    p.rows = 32;
    try t.expect(!try g.gatherPost(null, 0, 0, p));
    try t.expectEqual(@as(u64, 0), g.gathers);
}

test "GLM gather post: malformed post geometry refuses before any launch or division" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    var g = gather(&d);
    const good: post.Post = .{ .x = 0x40000, .out = 0x40000, .post = 0x50000, .comb = 0x60000, .rows = 1, .dims = 4096, .hc = true };
    var p = good;
    p.rows = 0;
    try t.expectError(error.BadPostShape, g.gatherPost(null, 0, 0, p));
    p = good;
    p.dims = 7;
    try t.expectError(error.BadPostShape, g.gatherPost(null, 0, 0, p));
    p = good;
    p.comb = 0;
    try t.expectError(error.BadPostShape, g.gatherPost(null, 0, 0, p));
    p = good;
    p.out += 2;
    try t.expectError(error.Misaligned, g.gatherPost(null, 0, 0, p));
    try t.expectEqual(@as(u64, 0), g.gathers);
}

test "RoCE sumF32: in-place launch reuses the fourteen gather arguments and falls back cleanly when ineligible" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.launch;
    var g = gather(&d);
    const s: Stream = .{ .d = &d, .handle = null };
    Seen.calls = 0;
    try t.expect(try g.sumF32(s.handle, 0x70000, 32768));
    const want = [_]u64{ 0x70000, 0x70000, 2048, 1, 0x100000 + g.layout.recv, 0x100000 + g.layout.flags, 0x100000 + g.layout.send, 0x100000 + g.layout.ctrl, g.layout.slot_bytes, 0x20000, 1, 100_000_000, 2, 2 };
    try t.expectEqualSlices(u64, &want, Seen.args[0..14]);
    try t.expectEqual(@as(usize, 3), Seen.f);
    try t.expectEqual(@as(u32, 2), Seen.grid);
    try t.expectEqual(@as(u32, 512), Seen.block);
    try t.expectEqual(@as(u64, 1), g.gathers);
    try t.expect(!try g.sumF32(s.handle, 0x70004, 32768)); // misaligned
    try t.expect(!try g.sumF32(s.handle, 0x70000, g.max_bytes + 16)); // oversize
    g.sum_f32_fn = null;
    try t.expect(!try g.sumF32(s.handle, 0x70000, 32768)); // missing kernel
    try t.expectEqual(@as(usize, 1), Seen.calls);
}
