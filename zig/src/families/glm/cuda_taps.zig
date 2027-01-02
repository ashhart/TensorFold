//! DFlash2's taps on the target's forward: after each tapped layer, its rows' 4-stream mean into one tap slot.
const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");

/// The target layers DFlash2 reads (incoai/GLM-5.3-Flash-DFlash2's target_layer_ids), in tap-slot order.
pub const layers = [_]usize{ 5, 14, 24, 33, 42 };

/// df_tap's D: the hidden size of a residual stream and of a tap slot.
pub const hidden = 4096;

/// Layer `j`'s tap slot, or null when DFlash2 does not read layer `j`.
pub fn slot(j: usize) ?i32 {
    for (layers, 0..) |l, i| if (l == j) return @intCast(i);
    return null;
}

/// Where a forward's taps go: rows [R][5 * hidden] bf16 at `out`, through glm_dflash's df_tap.
pub const Taps = struct {
    f: cuda.Function,
    out: u64,
    layers: *const [layers.len]usize = &layers, // GLM-5.4: passes over its unrolled loop
    hidden: usize = hidden,
    streams: usize = 4, // the residual's

    /// After layer `j` (nothing off the tapped ones): rows lo..lo + n of residual `x` (bf16 [rows][streams][hidden]).
    pub fn at(t: Taps, s: cuda.Stream, j: usize, x: u64, lo: usize, n: usize) !void {
        const k: i32 = for (t.layers, 0..) |l, i| {
            if (l == j) break @intCast(i);
        } else return;
        if (n == 0) return;
        var a: cuda.Args = .{};
        a.add(x + lo * t.streams * t.hidden * 2);
        a.add(t.out + lo * layers.len * t.hidden * 2);
        a.add(k);
        a.add(@as(i32, 0)); // the mean of the streams (df_tap's mode 0)
        try cuda_pdl.launch(t.f, .{ .grid = .{ .x = @intCast(n), .y = @intCast(t.hidden / 1024) }, .block = .{ .x = 256 } }, s, &a);
    }
};

test "GLM-5.4 drafter: a tap fires on its pass alone, at that model's width and streams, and Flash's at its layers" {
    const Fake = struct {
        var fired: usize = 0;
        var x: u64 = 0;
        var out: u64 = 0;
        var k: i32 = 0;
        var grid: [2]c_uint = @splat(0);
        fn launch(_: cuda.abi.Function, gx: c_uint, gy: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
            fired += 1;
            x = @as(*const u64, @ptrCast(@alignCast(args.?[0].?))).*;
            out = @as(*const u64, @ptrCast(@alignCast(args.?[1].?))).*;
            k = @as(*const i32, @ptrCast(@alignCast(args.?[2].?))).*;
            grid = .{ gx, gy };
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Fake.launch;
    d.api.cuLaunchKernelEx = cuda_pdl.forwardEx(Fake.launch);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const df = @import("dflash.zig");
    for ([_]df.Shape{ df.flash, df.loop }, [_]usize{ 45, 106 }) |shape, runs| {
        const t: Taps = .{ .f = .{ .d = &d, .handle = null }, .out = 0x100000, .layers = &shape.taps, .hidden = shape.d, .streams = shape.streams };
        Fake.fired = 0;
        var next: usize = 0;
        for (0..runs) |j| {
            try t.at(s, j, 0x9000, 3, 2);
            if (next < shape.taps.len and shape.taps[next] == j) {
                try std.testing.expectEqual(@as(i32, @intCast(next)), Fake.k);
                next += 1;
            }
            try std.testing.expectEqual(next, Fake.fired);
        }
        try std.testing.expectEqual(shape.taps.len, Fake.fired);
        try std.testing.expectEqual(@as(u64, 0x9000 + 3 * shape.streams * shape.d * 2), Fake.x);
        try std.testing.expectEqual(@as(u64, 0x100000 + 3 * shape.tapRow()), Fake.out);
        try std.testing.expectEqual([2]c_uint{ 2, @intCast(shape.d / 1024) }, Fake.grid);
    }
}
