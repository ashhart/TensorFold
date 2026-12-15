//! The overlap owner through the real stream, event and memory wrappers on a recording driver, then injected faults.
const std = @import("std");
const abi = @import("abi.zig");
const ep = @import("ep_overlap.zig");
const owner = @import("ep_overlap_cuda.zig");
const memory = @import("memory.zig");
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;
const t = std.testing;

/// Every driver call in order, as (call, first handle, second handle or flag).
const Call = struct { what: enum { stream_create, stream_destroy, stream_sync, event_create, event_destroy, record, wait, alloc, free, launch }, a: usize = 0, b: usize = 0 };
const Fake = struct {
    var calls: [64]Call = undefined;
    var n: usize = 0;
    var next: usize = 0x100;
    /// Main-stream launches not yet proven done by a sync of the main stream, and a stream whose drain never completes.
    var main_pending: usize = 0;
    var stuck: ?usize = null;
    fn log(c: Call) void {
        calls[n] = c;
        n += 1;
    }
    fn streamCreate(out: *abi.Stream, flags: c_uint) callconv(.c) abi.Result {
        next += 1;
        out.* = @ptrFromInt(next);
        log(.{ .what = .stream_create, .a = next, .b = flags });
        return 0;
    }
    fn streamDestroy(s: abi.Stream) callconv(.c) abi.Result {
        log(.{ .what = .stream_destroy, .a = @intFromPtr(s) });
        return 0;
    }
    fn streamSync(s: abi.Stream) callconv(.c) abi.Result {
        log(.{ .what = .stream_sync, .a = @intFromPtr(s) });
        if (stuck == @intFromPtr(s)) return abi.error_not_ready;
        if (@intFromPtr(s) == 0x50) main_pending = 0;
        return 0;
    }
    fn eventCreate(out: *abi.Event, flags: c_uint) callconv(.c) abi.Result {
        next += 1;
        out.* = @ptrFromInt(next);
        log(.{ .what = .event_create, .a = next, .b = flags });
        return 0;
    }
    fn eventDestroy(e: abi.Event) callconv(.c) abi.Result {
        log(.{ .what = .event_destroy, .a = @intFromPtr(e) });
        return 0;
    }
    fn record(e: abi.Event, s: abi.Stream) callconv(.c) abi.Result {
        log(.{ .what = .record, .a = @intFromPtr(e), .b = @intFromPtr(s) });
        return 0;
    }
    fn wait(s: abi.Stream, e: abi.Event, _: c_uint) callconv(.c) abi.Result {
        log(.{ .what = .wait, .a = @intFromPtr(s), .b = @intFromPtr(e) });
        return 0;
    }
    fn alloc(out: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
        out.* = 0x7000_0000;
        log(.{ .what = .alloc, .a = out.*, .b = len });
        return 0;
    }
    fn free(p: abi.DevicePtr) callconv(.c) abi.Result {
        log(.{ .what = .free, .a = p });
        return 0;
    }
    fn driver() Driver {
        n = 0;
        main_pending = 0;
        stuck = null;
        var d: Driver = undefined;
        d.api.cuStreamCreate = streamCreate;
        d.api.cuStreamDestroy_v2 = streamDestroy;
        d.api.cuStreamSynchronize = streamSync;
        d.api.cuEventCreate = eventCreate;
        d.api.cuEventDestroy_v2 = eventDestroy;
        d.api.cuEventRecord = record;
        d.api.cuStreamWaitEvent = wait;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        return d;
    }
};

/// Each launch's work, stream handle and the shared span it was given.
const Launched = struct { work: ep.Work, stream: usize, shared: ep.Span };
const Kernels = struct {
    seen: *std.ArrayList(Launched),
    pub fn launch(k: Kernels, w: ep.Work, s: Stream, _: usize, shared: ep.Span) !void {
        try k.seen.append(t.allocator, .{ .work = w, .stream = @intFromPtr(s.handle), .shared = shared });
        if (@intFromPtr(s.handle) == 0x50) Fake.main_pending += 1;
        Fake.log(.{ .what = .launch }); // a launch's place among the driver calls
    }
};

test "EP shared overlap owner: off holds no stream, event or buffer and makes no driver call" {
    var d = Fake.driver();
    const main: Stream = .{ .d = &d, .handle = @ptrFromInt(0x50) };
    try t.expect(try owner.CudaOwner.init(.{ .d = &d }, main, .off, 4096, 2) == null);
    try t.expectEqual(@as(usize, 0), Fake.n);
}

test "EP shared overlap owner: one step forks, joins and merges on the real wrappers; teardown drains first" {
    var d = Fake.driver();
    const main: Stream = .{ .d = &d, .handle = @ptrFromInt(0x50) };
    const before = memory.usage(false).device;
    var o = (try owner.CudaOwner.init(.{ .d = &d }, main, .on, 64, 2)).?;
    const c = try ep.cost(.on, 64, 2);
    try t.expectEqual(before + c.bytes, memory.usage(false).device);
    try t.expectEqual(Call{ .what = .stream_create, .a = @intFromPtr(o.side.handle), .b = abi.stream_non_blocking }, Fake.calls[0]);
    try t.expectEqual(abi.event_disable_timing, @as(c_uint, @intCast(Fake.calls[1].b)));
    try t.expectEqual(abi.event_disable_timing, @as(c_uint, @intCast(Fake.calls[2].b)));
    try t.expectEqual(Call{ .what = .alloc, .a = 0x7000_0000, .b = c.bytes }, Fake.calls[3]);
    var seen: std.ArrayList(Launched) = .empty;
    defer seen.deinit(t.allocator);
    const x: ep.Span = .{ .ptr = 0x1000_0000, .len = 32 * 64 * 2 };
    const routed: ep.Span = .{ .ptr = 0x2000_0000, .len = 32 * 64 * 2 };
    Fake.n = 0;
    try t.expect(try o.step(8, x, routed, Kernels{ .seen = &seen }));
    const main_h: usize = 0x50;
    const side_h = @intFromPtr(o.side.handle);
    const fork = @intFromPtr(o.fork.handle);
    const join = @intFromPtr(o.join.handle);
    const launch: Call = .{ .what = .launch };
    try t.expectEqualSlices(Call, &.{ launch, .{ .what = .record, .a = fork, .b = main_h }, .{ .what = .wait, .a = side_h, .b = fork }, launch, .{ .what = .record, .a = join, .b = side_h }, launch, .{ .what = .wait, .a = main_h, .b = join }, launch }, Fake.calls[0..Fake.n]);
    const want = [_]struct { ep.Work, usize }{ .{ .route, main_h }, .{ .shared, side_h }, .{ .routed, main_h }, .{ .merge, main_h } };
    for (seen.items, want) |got, w| {
        try t.expectEqual(w[0], got.work);
        try t.expectEqual(w[1], got.stream);
        try t.expectEqual(ep.Span{ .ptr = 0x7000_0000, .len = c.bytes }, got.shared);
    }
    Fake.n = 0;
    try t.expect(!try o.step(ep.max_rows + 1, x, routed, Kernels{ .seen = &seen })); // the caller's serial path
    try t.expectEqual(@as(usize, 0), Fake.n);
    try t.expectError(error.SharedBufferAlias, o.step(8, .{ .ptr = 0x7000_0000 - 16, .len = x.len }, routed, Kernels{ .seen = &seen }));
    try t.expectEqual(@as(usize, 0), Fake.n);
    try t.expectError(error.ResidualRoutedAlias, o.step(8, x, .{ .ptr = x.ptr + 64, .len = x.len }, Kernels{ .seen = &seen }));
    try t.expectEqual(@as(usize, 0), Fake.n);
    try o.deinit();
    try t.expectEqual(Call{ .what = .stream_sync, .a = side_h }, Fake.calls[0]);
    try t.expectEqual(Call{ .what = .stream_sync, .a = main_h }, Fake.calls[1]);
    try t.expectEqual(Call{ .what = .stream_destroy, .a = side_h }, Fake.calls[3]);
    try t.expectEqual(Call{ .what = .event_destroy, .a = join }, Fake.calls[4]);
    try t.expectEqual(Call{ .what = .event_destroy, .a = fork }, Fake.calls[5]);
    try t.expectEqual(Call{ .what = .free, .a = 0x7000_0000 }, Fake.calls[6]);
    try t.expectEqual(before, memory.usage(false).device);
}

test "EP shared overlap owner: a refused shared-output budget unwinds the side stream and both events" {
    var d = Fake.driver();
    const main: Stream = .{ .d = &d, .handle = @ptrFromInt(0x50) };
    const used = memory.usage(false);
    const previous = try memory.setAllocationLimit(used.device + used.host + 1024);
    defer _ = memory.setAllocationLimit(previous) catch unreachable;
    try t.expectError(error.OutOfDeviceMemory, owner.CudaOwner.init(.{ .d = &d }, main, .on, 4096, 2));
    const kinds = [_]@TypeOf(Fake.calls[0].what){ .stream_create, .event_create, .event_create, .event_destroy, .event_destroy, .stream_sync, .stream_destroy };
    try t.expectEqual(kinds.len, Fake.n);
    for (kinds, Fake.calls[0..Fake.n]) |k, call| try t.expectEqual(k, call.what);
    try t.expectEqual(Fake.calls[1].a, Fake.calls[4].a); // reverse order: the second event first
    try t.expectEqual(used.device, memory.usage(false).device);
}

/// Streams, events and buffers as numbered handles; the call at `fail_at` fails; drops are logged in order.
const Faulty = struct {
    var at: usize = 0;
    var fail_at: ?usize = null;
    var drops: [8]u8 = undefined;
    var dropped: usize = 0;
    var issued: [24]u8 = undefined;
    var issues: usize = 0;
    pub const Stream = u8;
    pub const Event = u8;
    pub const Buffer = u8;
    fn next(made: u8) !u8 {
        defer at += 1;
        if (fail_at == at) return error.CudaFailed;
        return made;
    }
    pub fn stream(_: Faulty) !u8 {
        return next('s');
    }
    pub fn event(_: Faulty) !u8 {
        return next(if (at == 1) 'f' else 'j');
    }
    pub fn buffer(_: Faulty, _: usize) !u8 {
        return next('b');
    }
    fn drop(x: *u8) void {
        drops[dropped] = x.*;
        dropped += 1;
    }
    pub const dropStream = drop;
    pub const dropEvent = drop;
    pub const dropBuffer = drop;
    fn issue(c: u8) !void {
        _ = try next(c);
        issued[issues] = c;
        issues += 1;
    }
    pub fn record(e: u8, _: u8) !void {
        try issue(if (e == 'f') 'F' else 'J');
    }
    pub fn wait(_: u8, e: u8) !void {
        try issue(if (e == 'f') 'f' else 'j');
    }
    /// A drain logged as Y (side) or Z (main).
    pub fn sync(s: u8) !void {
        try issue(if (s == 's') 'Y' else 'Z');
    }
    pub fn span(_: u8) ep.Span {
        return .{ .ptr = 0x9000_0000, .len = ep.max_rows * 64 * 2 };
    }
    fn reset(fail: ?usize) void {
        at = 0;
        fail_at = fail;
        dropped = 0;
        issues = 0;
    }
};
const FaultyKernels = struct {
    pub fn launch(_: FaultyKernels, w: ep.Work, _: u8, _: usize, _: ep.Span) !void {
        try Faulty.issue(switch (w) {
            .route => 'r',
            .shared => 's',
            .routed => 'e',
            .merge => 'm',
        });
    }
};

test "EP shared overlap owner: each failed create unwinds exactly what was made, newest first" {
    const wants = [_][]const u8{ "", "s", "fs", "jfs" };
    for (wants, 0..) |want, fail| {
        Faulty.reset(fail);
        try t.expectError(error.CudaFailed, owner.Owner(Faulty).init(.{}, 'm', .on, 64, 2));
        try t.expectEqualStrings(want, Faulty.drops[0..Faulty.dropped]);
    }
}

test "EP shared overlap owner: a failed record, wait or launch fails closed and teardown still drains first" {
    const x: ep.Span = .{ .ptr = 0x1000_0000, .len = 1 << 16 };
    const routed: ep.Span = .{ .ptr = 0x2000_0000, .len = 1 << 16 };
    for (0..ep.overlapped.len) |op| {
        Faulty.reset(4 + ep.overlapped.len + op); // four creates, one whole step, then the failure
        var o = (try owner.Owner(Faulty).init(.{}, 'm', .on, 64, 2)).?;
        try t.expect(try o.step(4, x, routed, FaultyKernels{}));
        try t.expectEqualStrings("rFfsJejm", Faulty.issued[0..Faulty.issues]);
        try t.expectError(error.CudaFailed, o.step(4, x, routed, FaultyKernels{}));
        try t.expectEqualStrings("rFfsJejm"[0..op], Faulty.issued[ep.overlapped.len..Faulty.issues]);
        try t.expectError(error.OverlapFailed, o.step(4, x, routed, FaultyKernels{}));
        try t.expectError(error.OverlapFailed, o.step(ep.max_rows + 1, x, routed, FaultyKernels{}));
        try t.expectEqual(ep.overlapped.len + op, Faulty.issues);
        try o.deinit();
        try t.expectEqualStrings("YZ", Faulty.issued[ep.overlapped.len + op .. Faulty.issues]);
        try t.expectEqualStrings("sjfb", Faulty.drops[0..Faulty.dropped]);
    }
}

test "EP shared overlap owner: a failed side or main drain releases nothing, fails closed and a retry releases all" {
    const x: ep.Span = .{ .ptr = 0x1000_0000, .len = 1 << 16 };
    const routed: ep.Span = .{ .ptr = 0x2000_0000, .len = 1 << 16 };
    for ([_][]const u8{ "Y", "YZ" }) |reached| {
        Faulty.reset(4 + ep.overlapped.len + reached.len - 1);
        var o = (try owner.Owner(Faulty).init(.{}, 'm', .on, 64, 2)).?;
        try t.expect(try o.step(4, x, routed, FaultyKernels{}));
        try t.expectError(error.CudaFailed, o.deinit());
        try t.expectEqual(@as(usize, 0), Faulty.dropped);
        try t.expectEqualStrings(reached[0 .. reached.len - 1], Faulty.issued[ep.overlapped.len..Faulty.issues]);
        try t.expectError(error.OverlapFailed, o.step(4, x, routed, FaultyKernels{}));
        try o.deinit();
        try t.expectEqualStrings("sjfb", Faulty.drops[0..Faulty.dropped]);
    }
}

/// A sub-allocator that hands the freed shared output straight back, as an arena does; it notes a free under live work.
const Recycler = struct {
    held: bool = false,
    frees: usize = 0,
    early: usize = 0,
    fn alloc(ctx: *anyopaque, _: usize) ?abi.DevicePtr {
        const r: *Recycler = @ptrCast(@alignCast(ctx));
        if (r.held) return null;
        r.held = true;
        return 0x6000_0000;
    }
    fn free(ctx: *anyopaque, p: abi.DevicePtr) bool {
        const r: *Recycler = @ptrCast(@alignCast(ctx));
        if (p != 0x6000_0000 or !r.held) return false;
        r.held = false;
        r.frees += 1;
        r.early += Fake.main_pending;
        return true;
    }
};

test "EP shared overlap owner: a merge still queued on the main stream keeps the shared output out of the arena" {
    for ([_]?usize{ null, 0x50, 0 }) |stuck| {
        var d = Fake.driver();
        var arena: Recycler = .{};
        memory.setHook(.{ .ctx = &arena, .alloc = Recycler.alloc, .free = Recycler.free });
        defer memory.setHook(null);
        const main: Stream = .{ .d = &d, .handle = @ptrFromInt(0x50) };
        const before = memory.usage(false).device;
        var o = (try owner.CudaOwner.init(.{ .d = &d }, main, .on, 64, 2)).?;
        try t.expectEqual(@as(abi.DevicePtr, 0x6000_0000), o.shared.ptr);
        var seen: std.ArrayList(Launched) = .empty;
        defer seen.deinit(t.allocator);
        const x: ep.Span = .{ .ptr = 0x1000_0000, .len = 32 * 64 * 2 };
        try t.expect(try o.step(8, x, .{ .ptr = 0x2000_0000, .len = x.len }, Kernels{ .seen = &seen }));
        try t.expectEqual(@as(usize, 3), Fake.main_pending); // route, routed and the merge reading the shared output
        if (stuck) |h| {
            Fake.stuck = if (h == 0) @intFromPtr(o.side.handle) else h;
            Fake.n = 0;
            try t.expectError(error.NotReady, o.deinit());
            for (Fake.calls[0..Fake.n]) |c| try t.expect(c.what == .stream_sync);
            try t.expect(arena.held and arena.frees == 0);
            try t.expectEqual(before + (try ep.cost(.on, 64, 2)).bytes, memory.usage(false).device);
            try t.expectError(error.OverlapFailed, o.step(8, x, .{ .ptr = 0x2000_0000, .len = x.len }, Kernels{ .seen = &seen }));
            Fake.stuck = null;
        }
        try o.deinit();
        try t.expectEqual(@as(usize, 1), arena.frees);
        try t.expectEqual(@as(usize, 0), arena.early);
        try t.expectEqual(before, memory.usage(false).device);
    }
}
