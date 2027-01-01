//! Host regressions for Inkling 2 Mini CUDA Backend WFE wait teardown and single-sync firstMasked logprobs.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const Backend = @import("loop_backend.zig").Backend;
const fixture = @import("loop_graph_fixture.zig");
const mock = @import("loop_masks_driver.zig");

const t = std.testing;
const a = t.allocator;

const Order = struct {
    var stream_destroyed: bool = false;
    var marker_freed: bool = false;
    var sync_after_destroy: usize = 0;
    var sync_calls: usize = 0;
    var orig_sync: @FieldType(cuda.abi.Api, "cuStreamSynchronize") = undefined;
    var orig_host_free: @FieldType(cuda.abi.Api, "cuMemFreeHost") = undefined;
    var marker_ptr: ?*anyopaque = null;

    fn sync(s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        if (stream_destroyed) sync_after_destroy += 1;
        sync_calls += 1;
        return orig_sync(s);
    }

    fn hostFree(p: ?*anyopaque) callconv(.c) cuda.abi.Result {
        if (p == marker_ptr) {
            if (stream_destroyed) sync_after_destroy += 1;
            marker_freed = true;
        }
        return orig_host_free(p);
    }

    fn streamDestroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        stream_destroyed = true;
        return 0;
    }
};

test "Inkling backend wait: waiter drains pending marker before stream teardown and firstMasked syncs once" {
    var f: fixture.Fixture = undefined;
    var d = mock.driver(&f.kernels);
    Order.stream_destroyed = false;
    Order.marker_freed = false;
    Order.sync_after_destroy = 0;
    Order.sync_calls = 0;
    Order.marker_ptr = null;
    Order.orig_sync = d.api.cuStreamSynchronize;
    Order.orig_host_free = d.api.cuMemFreeHost;
    d.api.cuStreamSynchronize = Order.sync;
    d.api.cuMemFreeHost = Order.hostFree;
    d.api.cuStreamDestroy_v2 = Order.streamDestroy;

    try f.init(&d);
    var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var b = try Backend.init(a, &d, &f.model, &f.kernels, stream);
    defer {
        f.deinit();
        mock.close(&d);
    }

    var s = std.mem.zeroes(lanes.Stream);
    s.logprobs = 2;
    b.streams[0] = &s;
    b.lanes_[0] = .{ .len = 2, .last = b.slot[0][0].ptr, .rule = b.slot[0][1].ptr, .sampled = false };
    const logits: [*]f32 = @ptrFromInt(b.slot[0][0].ptr);
    logits[0] = 100;
    logits[5] = 2.0;

    const be = b.backend();
    const h = try be.vtable.first_masked.?(be.ptr, &s, 2, &.{});
    try t.expectEqual(@as(usize, 1), Order.sync_calls);
    const row = try be.vtable.first_row.?(be.ptr, &s);
    try t.expectEqual(try be.vtable.read(be.ptr, h), row.token);
    try t.expectEqual(@as(usize, 2), Order.sync_calls);

    // Seed a pending WFE marker on the waiter to prove Backend.deinit drains and frees before stream.deinit.
    const marker = try cuda.HostBuffer.alloc(&d, 64);
    Order.marker_ptr = marker.bytes.ptr;
    b.waiter.buf = marker;
    b.waiter.pending = stream;
    b.deinit();
    try t.expect(Order.marker_freed);
    try t.expect(!Order.stream_destroyed);
    try t.expectEqual(@as(usize, 3), Order.sync_calls);
    stream.deinit();
    try t.expect(Order.stream_destroyed);
    try t.expectEqual(@as(usize, 0), Order.sync_after_destroy);
}
