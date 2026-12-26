//! Host regressions for Inkling 2 Mini CUDA vision lane lifetime: slot release and stream sync before free.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const Backend = @import("loop_backend.zig").Backend;
const fixture = @import("loop_graph_fixture.zig");
const mock = @import("loop_masks_driver.zig");
fn memsetOk(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
    return 0;
}

const t = std.testing;
const a = t.allocator;

const Context = struct {
    d: cuda.Driver = undefined,
    f: fixture.Fixture = undefined,
    b: Backend = undefined,
    fn init(c: *@This()) !void {
        c.d = mock.driver(&c.f.kernels);
        try c.f.init(&c.d);
        c.b = try Backend.init(a, &c.d, &c.f.model, &c.f.kernels, .{ .d = &c.d, .handle = @ptrFromInt(1) });
    }
    fn deinit(c: *@This()) void {
        c.b.deinit();
        c.f.deinit();
        mock.close(&c.d);
    }
    /// The fixture's slot addresses are placeholders: opening()'s reset writes nothing on the host.
    fn skipReset(c: *@This()) void {
        c.d.api.cuMemsetD8Async = memsetOk;
    }
    fn held(c: *const @This()) usize {
        var n: usize = 0;
        for (c.b.streams) |x| n += @intFromBool(x != null);
        for (c.b.lanes_) |x| n += @intFromBool(x != null);
        return n;
    }
};

fn promptStream(s: *lanes.Stream, tokens: []u32) void {
    s.* = std.mem.zeroes(lanes.Stream);
    s.context = .empty;
    s.context.appendSlice(a, tokens) catch unreachable;
    s.prompt_len = tokens.len;
}

test "CUDA vision lifecycle: a failing opening() releases the lane slot it just claimed" {
    var c: Context = .{};
    try c.init();
    defer c.deinit();
    c.skipReset();
    const backend = c.b.backend();
    var px: [4]f32 = @splat(0);
    const imgs = [_]lanes.stream.Image{.{ .pixels = &px, .gh = 1, .gw = 1, .at = 1, .tokens = 1 }};
    var tokens = [_]u32{ 1, 2, 3, 4 };

    // No tower loaded: opening() claims a slot, then refuses the image request.
    var s = std.mem.zeroes(lanes.Stream);
    promptStream(&s, &tokens);
    defer s.context.deinit(a);
    s.images = &imgs;
    try t.expectEqual(@as(usize, 0), c.held());
    try t.expectError(error.Inkling2LoopTextOnly, backend.vtable.prefill(backend.ptr, &s));
    try t.expectEqual(@as(usize, 0), c.held());
    try t.expectError(error.Inkling2LoopTextOnly, backend.vtable.prefill_step.?(backend.ptr, &s, 0));
    try t.expectEqual(@as(usize, 0), c.held());

    // Every slot refused in turn stays free for the next stream.
    for (0..c.b.held + 1) |_| {
        _ = backend.vtable.prefill(backend.ptr, &s) catch {};
    }
    try t.expectEqual(@as(usize, 0), c.held());
}

test "CUDA vision lifecycle: a failing opening() keeps a slot the stream already held" {
    var c: Context = .{};
    try c.init();
    defer c.deinit();
    c.skipReset();
    const backend = c.b.backend();
    var px: [4]f32 = @splat(0);
    const imgs = [_]lanes.stream.Image{.{ .pixels = &px, .gh = 1, .gw = 1, .at = 1, .tokens = 1 }};
    var tokens = [_]u32{ 1, 2, 3, 4 };
    var s = std.mem.zeroes(lanes.Stream);
    promptStream(&s, &tokens);
    defer s.context.deinit(a);
    s.images = &imgs;
    c.b.streams[0] = &s;
    c.b.lanes_[0] = .{ .last = c.b.slot[0][0].ptr, .rule = c.b.slot[0][1].ptr };
    try t.expectError(error.Inkling2LoopTextOnly, backend.vtable.prefill(backend.ptr, &s));
    try t.expect(c.b.streams[0] == &s);
    backend.vtable.release(backend.ptr, &s);
    try t.expectEqual(@as(usize, 0), c.held());
}

test "CUDA vision lifecycle: release synchronizes the stream before freeing encoded image rows" {
    var c: Context = .{};
    try c.init();
    defer c.deinit();
    c.skipReset();
    const backend = c.b.backend();
    var s = std.mem.zeroes(lanes.Stream);
    const buf = try cuda.DeviceBuffer.alloc(&c.d, 256);
    c.b.streams[0] = &s;
    c.b.lanes_[0] = .{ .last = c.b.slot[0][0].ptr, .rule = c.b.slot[0][1].ptr };
    c.b.lanes_[0].?.encoded = .{ .gpa = a, .buf = buf };
    mock.watched = buf.ptr;
    mock.synchronized = false;
    mock.unordered = 0;
    backend.vtable.release(backend.ptr, &s);
    try t.expectEqual(@as(usize, 0), mock.unordered);
    try t.expect(mock.synchronized);
    try t.expectEqual(@as(usize, 0), c.held());
    try t.expect(c.b.lanes_[0] == null);
}

test "CUDA vision lifecycle: backend deinit synchronizes before freeing encoded image rows" {
    var c: Context = .{};
    try c.init();
    var s = std.mem.zeroes(lanes.Stream);
    const buf = try cuda.DeviceBuffer.alloc(&c.d, 256);
    c.b.streams[0] = &s;
    c.b.lanes_[0] = .{ .last = c.b.slot[0][0].ptr, .rule = c.b.slot[0][1].ptr };
    c.b.lanes_[0].?.encoded = .{ .gpa = a, .buf = buf };
    mock.watched = buf.ptr;
    mock.synchronized = false;
    mock.unordered = 0;
    c.deinit();
    try t.expectEqual(@as(usize, 0), mock.unordered);
}

test "CUDA vision lifecycle: encodeStream drains the stream before its error-path free" {
    const src = @embedFile("cuda_vision.zig");
    const at = std.mem.indexOf(u8, src, "var buf = try cuda.DeviceBuffer.alloc").?;
    const tail = src[at..];
    const sync = std.mem.indexOf(u8, tail, "s.synchronize() catch {};").?;
    const free = std.mem.indexOf(u8, tail, "buf.free();").?;
    try t.expect(sync < free);
    try t.expect(std.mem.indexOf(u8, src, "PlanResult") == null);
    try t.expect(std.mem.indexOf(u8, src, "identity.withGrid(") != null);
    try t.expect(std.mem.indexOf(u8, src, ".{ p.rows, p.cols }") != null);
}
