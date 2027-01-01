const std = @import("std");
const t = std.testing;
const source = @import("copy_source.zig");
const graph = @import("graph.zig");
const Stream = @import("stream.zig").Stream;
const Fake = @import("copy_source_extra_fake.zig").Fake;
test "synchronous temporary sources refuse capture through real graph wrappers" {
    var d = Fake.init();
    source.setCurrent(@ptrFromInt(51));
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    try graph.beginCapture(s, .thread_local);
    Fake.fail = false;
    const got: ?anyerror = if (source.synchronousCopy(&d, 256, &.{3}, t.allocator)) |_| null else |e| e;
    var g = try graph.endCapture(s);
    g.deinit();
    try source.synchronizeContext(&d);
    try t.expectEqual(@as(?anyerror, error.UnownedCaptureSource), got);
}
test "ending a second context capture cannot unguard the first capture" {
    var d = Fake.init();
    const a: Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    const b: Stream = .{ .d = &d, .handle = @ptrFromInt(2) };
    source.setCurrent(@ptrFromInt(51));
    try graph.beginCapture(a, .thread_local);
    source.setCurrent(@ptrFromInt(52));
    try graph.beginCapture(b, .thread_local);
    var gb = try graph.endCapture(b);
    gb.deinit();
    source.setCurrent(@ptrFromInt(51));
    const got: ?anyerror = if (source.enqueue(&d, 256, &.{4}, a)) |_| null else |e| e;
    var ga = try graph.endCapture(a);
    ga.deinit();
    Fake.fail = false;
    try source.synchronizeContext(&d);
    try t.expectEqual(@as(?anyerror, error.UnownedCaptureSource), got);
}
test "stable Buffer survives capture, two marked replays, graph disposal and failed completion" {
    for (0..3) |failure| {
        var d = Fake.init();
        source.setCurrent(@ptrFromInt(53));
        const s: Stream = .{ .d = &d, .handle = @ptrFromInt(3) };
        var b = try source.Buffer.alloc(&d, 16);
        @memset(b.bytes, 0x41);
        try graph.beginCapture(s, .thread_local);
        Fake.fail_event = failure == 1;
        Fake.fail_record = failure == 2;
        if (failure == 0) try b.copyTo(.{ .d = &d, .ptr = 256, .len = 16 }, 0, b.bytes, s) else try t.expectError(error.NotReady, b.copyTo(.{ .d = &d, .ptr = 256, .len = 16 }, 0, b.bytes, s));
        var g = try graph.endCapture(s);
        var exec = try g.instantiate();
        try b.mark(s);
        try exec.launchOn(s);
        Fake.fail = false;
        try b.wait();
        try t.expectEqual(@as(u8, 0x41), Fake.result[0]);
        @memset(b.bytes, 0x42);
        try b.mark(s);
        try exec.launchOn(s);
        Fake.fail = true;
        try t.expectError(error.NotReady, b.wait());
        try t.expect(Fake.pending.?.ptr == b.bytes.ptr);
        exec.deinit();
        g.deinit();
        b.free();
        try t.expectEqual(@as(usize, 1), source.retained());
        try t.expectEqual(@as(usize, 0), Fake.early);
        Fake.fail = false;
        try source.synchronizeContext(&d);
        try t.expectEqual(@as(u8, 0x42), Fake.result[0]);
        try t.expectEqual(@as(usize, 2), Fake.replays);
        try t.expectEqual(@as(usize, 0), source.retained());
    }
}

test "capture start rollback and failed end preserve the temporary-source guard" {
    var d = Fake.init();
    source.setCurrent(@ptrFromInt(54));
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(4) };
    Fake.fail_begin = true;
    try t.expectError(error.NotReady, graph.beginCapture(s, .thread_local));
    Fake.fail = false;
    try source.synchronousCopy(&d, 256, &.{1}, t.allocator);
    Fake.fail_begin = false;
    try graph.beginCapture(s, .thread_local);
    Fake.fail_end = true;
    try t.expectError(error.NotReady, graph.endCapture(s));
    try t.expectError(error.UnownedCaptureSource, source.synchronousCopy(&d, 256, &.{2}, t.allocator));
    Fake.fail_end = false;
    var g = try graph.endCapture(s);
    g.deinit();
    try source.synchronousCopy(&d, 256, &.{3}, t.allocator);
}
test "an invalidated end that stops the capture releases the temporary-source guard and the stream" {
    var d = Fake.init();
    source.setCurrent(@ptrFromInt(56));
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(6) };
    try graph.beginCapture(s, .thread_local);
    Fake.invalidate_end = true;
    try t.expectError(error.NotReady, graph.endCapture(s));
    try t.expectEqual(@import("abi.zig").CaptureStatus.none, try graph.captureStatus(s));
    Fake.fail = false;
    try source.synchronousCopy(&d, 256, &.{4}, t.allocator);
    Fake.invalidate_end = false;
    try graph.beginCapture(s, .thread_local);
    var g = try graph.endCapture(s);
    g.deinit();
}
const OtherThread = struct {
    const Driver = @import("driver.zig").Driver;
    var result: ?anyerror = null;
    fn run(d: *Driver) void {
        source.setCurrent(@ptrFromInt(55));
        result = if (source.synchronousCopy(d, 256, &.{1}, t.allocator)) |_| null else |e| e;
    }
};
test "a registered capture guards temporary uploads on another submitting thread" {
    var d = Fake.init();
    source.setCurrent(@ptrFromInt(55));
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(5) };
    try graph.beginCapture(s, .thread_local);
    const worker = try std.Thread.spawn(.{}, OtherThread.run, .{&d});
    worker.join();
    var g = try graph.endCapture(s);
    g.deinit();
    try t.expectEqual(@as(?anyerror, error.UnownedCaptureSource), OtherThread.result);
}

test "active capture fast-path count tracks begin, nested contexts, duplicate refusal and end" {
    const capture = @import("copy_source_capture.zig");
    var d = Fake.init();
    const s1: Stream = .{ .d = &d, .handle = @ptrFromInt(0x11) };
    const s2: Stream = .{ .d = &d, .handle = @ptrFromInt(0x12) };
    const c1: @import("abi.zig").Context = @ptrFromInt(0x61);
    const c2: @import("abi.zig").Context = @ptrFromInt(0x62);
    try t.expectEqual(@as(usize, 0), capture.activeCount());
    try t.expect(!capture.active(&d, c1));

    try capture.begin(s1, c1, .thread_local);
    defer capture.end(s1, c1);
    try t.expectEqual(@as(usize, 1), capture.activeCount());
    try t.expect(capture.active(&d, c1));
    try t.expect(!capture.active(&d, c2));
    try t.expectError(error.UnownedCaptureSource, capture.begin(s1, c1, .thread_local));
    try t.expectEqual(@as(usize, 1), capture.activeCount());

    try capture.begin(s2, c2, .global);
    try t.expectEqual(@as(usize, 2), capture.activeCount());
    try t.expect(capture.active(&d, c2));
    capture.end(s2, c2);
    try t.expectEqual(@as(usize, 1), capture.activeCount());
    capture.end(s2, c2); // duplicate end is a no-op and must not underflow activeCount
    try t.expectEqual(@as(usize, 1), capture.activeCount());
}
