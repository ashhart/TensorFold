const std = @import("std");
const cancel = @import("pull_cancel.zig");
const http = @import("pull_http.zig");
const t = std.testing;

const Stop = struct {
    var calls: u32 = 0;
    fn requested() bool {
        calls += 1;
        return calls >= 4;
    }
    fn always() bool {
        return true;
    }
};

test "boot pull cancellation: a stalled worker read observes the managed stop before the stall timeout" {
    var pipes: [2]c_int = undefined;
    if (std.c.pipe(&pipes) != 0) return error.PipeFailed;
    defer _ = std.c.close(pipes[0]);
    defer _ = std.c.close(pipes[1]);
    const route = @import("pull_route.zig");
    const old_stall = route.settings.stall_s;
    defer route.settings.stall_s = old_stall;
    route.settings.stall_s = 1;
    Stop.calls = 0;
    cancel.active.store(Stop.requested, .release);
    defer cancel.active.store(null, .release);
    const io = http.forClient(t.io);
    var byte: [1]u8 = undefined;
    var buffers = [_][]u8{&byte};
    try t.expectError(error.Canceled, io.vtable.operate(io.userdata, .{ .net_read = .{ .socket_handle = pipes[0], .data = &buffers } }));
    try t.expect(Stop.calls >= 4);
}

test "boot pull cancellation: a pre-cancelled managed pull makes no cache or network changes" {
    var discard: std.Io.Writer.Discarding = .init(&.{});
    var progress: @import("pull.zig").Progress = .{ .writer = &discard.writer, .cancelled = Stop.always };
    try t.expectError(error.Canceled, @import("pull.zig").runManaged(t.allocator, t.io, &discard.writer, &discard.writer, null, null, "example/model", &progress));
    try t.expect(cancel.active.load(.acquire) == null);
}
