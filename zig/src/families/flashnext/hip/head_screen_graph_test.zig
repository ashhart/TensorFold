//! Real graph choice, screen staging and draw consumer over partially written logits on a recording HIP runtime.
const std = @import("std");
const hip = @import("hip");
const draw = @import("hip_serve").draw;
const engine = @import("engine.zig");
const screen = @import("head_screen.zig");
const t = std.testing;
const Record = struct {
    var scans: usize = 0;
    fn download(dst: [*]u8, src: hip.abi.DevicePtr, n: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        @memcpy(dst[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn wait(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        return 0;
    }
    fn arg(comptime T: type, args: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(_: hip.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        scans += 1;
        const row: [*]const u16 = @ptrFromInt(arg(u64, args, 0));
        const n: usize = @intCast(arg(c_int, args, 2));
        const out: *i32 = @ptrFromInt(arg(u64, args, 3));
        var best: usize = 0;
        for (1..n) |i| {
            const x: f32 = @bitCast(@as(u32, row[i]) << 16);
            const y: f32 = @bitCast(@as(u32, row[best]) << 16);
            if (x > y) best = i;
        }
        out.* = @intCast(best);
        return 0;
    }
};
test "head screen graph: repeated ready shapes stay eager and never scan poisoned pruned logits" {
    var r: hip.Runtime = undefined;
    r.api.hipMemcpyDtoHAsync = Record.download;
    r.api.hipStreamSynchronize = Record.wait;
    r.api.hipModuleLaunchKernel = Record.launch;
    var launcher: hip.launches.Launcher = undefined;
    launcher.r = &r;
    launcher.fuse = false;
    launcher.op.argmax = .{ .r = &r, .handle = @ptrFromInt(1) };
    const ops: hip.ops.Ops = .{ .l = &launcher, .bf16 = true, .stream = null, .arena = undefined };
    const stream: hip.Stream = .{ .r = &r, .handle = null };
    var e: engine.Engine = undefined;
    e.graphed = true;
    e.chosen = null;
    e.anchor = null;
    e.weights.model.head_screen = @as(@TypeOf(e.weights.model.head_screen.?), undefined);
    e.weights.model.tp = null;
    e.weights.model.act = .bf16;
    e.weights.model.head.k = 128;
    e.weights.model.head.n = 128;
    e.graphs = engine.Graphs.init(t.allocator);
    defer e.graphs.deinit();
    const entry = try e.graphs.find(.{ .count = 0, .tree = false });
    entry.state = .ready;
    const clock = e.graphs.clock;
    var host: [draw.Drawer.deviceBytes(1) + draw.max_screen_rows * 4]u8 align(16) = @splat(0);
    var device: [draw.Drawer.deviceBytes(1)]u8 align(16) = @splat(0);
    e.drawer = .{ .gpa = t.allocator, .d = &r, .dtype = .bf16, .vocab = 128, .rows = 1, .host = .{ .r = &r, .bytes = &host }, .dev = .{ .r = &r, .ptr = @ptrCast(&device), .len = device.len }, .row = undefined };
    var row: [128]u16 = @splat(0x7f80);
    row[7] = 0x3f80;
    const logits: hip.ops.Tensor = .{ .ptr = @intFromPtr(&row), .kind = .bf16 };
    const requests = [_]draw.Request{.{ .sampling = null, .position = 0 }};
    var out: [1]u32 = undefined;
    Record.scans = 0;
    for (0..6) |_| {
        const pick = try e.choose(&.{});
        screen.stageK(&e, &requests);
        try t.expect(!e.drawer.screen_argmaxed);
        @as(*i32, @ptrFromInt(e.drawer.argmaxAt())).* = 7;
        // The recorded eager producer publishes its host flag; a captured device replay cannot publish that flag.
        if (pick == .eager) e.drawer.screen_argmaxed = true;
        try e.drawer.draw(ops, stream, logits, &requests, &out, e.drawer.screen_argmaxed);
        try t.expectEqual(@as(u32, 7), out[0]);
        try t.expectEqual(engine.Pick.eager, pick);
        try t.expect(e.chosen == null);
        try t.expectEqual(clock, e.graphs.clock);
        try t.expectEqual(@as(usize, 0), Record.scans);
    }
    try e.drawer.draw(ops, stream, logits, &requests, &out, false);
    try t.expectEqual(@as(u32, 0), out[0]);
    try t.expectEqual(@as(usize, 1), Record.scans);
    try t.expectEqual(@as(u16, 0x7f80), row[0]);
    e.weights.model.head_screen = null;
    try t.expectEqual(engine.Pick.replay, try e.choose(&.{}));
}
