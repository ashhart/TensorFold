//! Host regression tests for lane image buffer retention when `clearImages` cannot prove the stream drained.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const c = @import("muse_glimmer_config");
const eng = @import("engine.zig");
const kv = @import("kv.zig");
const ops = @import("ops.zig");
const lanes_mod = @import("lanes.zig");
const Hip = lanes_mod.Hip;
const Lane = lanes_mod.Lane;
const VisBuf = lanes_mod.VisBuf;

const Mock = struct {
    const State = struct {
        next_dev: usize = 1,
        dev_allocs: usize = 0,
        dev_frees: usize = 0,
        dev_live: [64]bool = @splat(false),
        d2d_calls: usize = 0,
        sync_calls: usize = 0,
        bind_calls: usize = 0,
        fail_bind: bool = false,
        fail_sync: bool = false,
        in_flight: usize = 0,
        freed_while_in_flight: bool = false,
        double_free: bool = false,
    };
    var s: State = .{};

    fn reset() void {
        s = .{};
    }

    fn setDevice(_: hip.abi.Device) callconv(.c) hip.abi.Result {
        s.bind_calls += 1;
        return if (s.fail_bind) 1 else 0;
    }

    fn devMalloc(out: *hip.abi.DevicePtr, _: usize) callconv(.c) hip.abi.Result {
        const id = s.next_dev;
        s.next_dev += 1;
        s.dev_allocs += 1;
        s.dev_live[id] = true;
        out.* = @ptrFromInt(id * 0x10000);
        return 0;
    }

    fn devFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
        if (s.in_flight > 0) s.freed_while_in_flight = true;
        const id = @intFromPtr(ptr) / 0x10000;
        if (id == 0 or id >= s.dev_live.len or !s.dev_live[id]) {
            s.double_free = true;
            return 1;
        }
        s.dev_live[id] = false;
        s.dev_frees += 1;
        return 0;
    }

    fn d2d(_: hip.abi.DevicePtr, _: hip.abi.DevicePtr, _: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        s.d2d_calls += 1;
        s.in_flight += 1;
        return 0;
    }

    fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        s.sync_calls += 1;
        if (s.fail_sync) return 1;
        s.in_flight = 0;
        return 0;
    }

    fn errName(_: hip.abi.Result) callconv(.c) ?[*:0]const u8 {
        return "mockError";
    }

    fn runtime() hip.Runtime {
        var r: hip.Runtime = undefined;
        r.api.hipSetDevice = setDevice;
        r.api.hipMalloc = devMalloc;
        r.api.hipFree = devFree;
        r.api.hipMemcpyDtoDAsync = d2d;
        r.api.hipStreamSynchronize = sync;
        r.api.hipGetErrorName = errName;
        return r;
    }
};

fn initMockHip(a: std.mem.Allocator, e: *eng.Engine) !*Hip {
    const plan = kv.Plan.of(4096, 256, eng.round_rows, 2, 64);
    e.driver = Mock.runtime();
    e.ctx = .{ .r = &e.driver, .device = 0, .handle = null };
    e.stream = .{ .r = &e.driver, .handle = null };
    e.chunk = 256;
    e.window = 4096;
    e.sized = false;
    e.cache_bytes = 0;
    e.cache_slots = 0;
    e.kv = .{
        .plan = plan,
        .pools = undefined,
        .tables = .{ .r = &e.driver, .ptr = @ptrFromInt(0x1000), .len = plan.tableWords() * 4 },
        .owned = try a.alloc(u32, plan.tableWords()),
        .book = try core.kv_pool.Pool.init(a, plan.pages, kv.fullPageBytes()),
        .leases = try a.alloc(core.kv_pool.Lease, plan.streams),
    };
    @memset(e.kv.leases, .{});
    return Hip.init(a, e);
}

fn freeMockKv(a: std.mem.Allocator, k: *kv.Kv) void {
    for (k.leases) |*l| k.book.finish(l);
    a.free(k.leases);
    k.book.deinit();
    a.free(k.owned);
}

fn attachVis(a: std.mem.Allocator, h: *Hip, lane: *Lane, rows: u32) !void {
    const vb = try a.create(VisBuf);
    errdefer a.destroy(vb);
    vb.* = .{ .buf = try hip.DeviceBuffer.alloc(&h.e.driver, @as(u64, rows) * c.hidden * 2) };
    const spans = try a.alloc(@import("muse_glimmer_hip_vision").splice.Span, 1);
    spans[0] = .{ .pos = 1, .src_row = 0, .count = rows };
    lane.vis = vb;
    lane.spans = spans;
}

test "muse_glimmer hip vision: clearImages frees after proven stream drain" {
    const a = std.testing.allocator;
    Mock.reset();
    const e = try a.create(eng.Engine);
    defer a.destroy(e);
    const h = try initMockHip(a, e);
    defer freeMockKv(a, &e.kv);
    defer h.deinit();

    var lane: Lane = .{ .slot = 0, .stream = undefined };
    try attachVis(a, h, &lane, 4);

    // Queue a real D2D splice reading from lane.vis onto e.stream.
    const prompt = [_]u32{ 10, 99, 99, 99, 99, 11 };
    var span_buf: [lanes_mod.max_images]eng.Splice.Span = undefined;
    const seg = h.segment(&lane, &prompt, 0, prompt.len, &span_buf);
    try std.testing.expect(seg.splice != null);
    try ops.spliceRows(&h.e.driver, h.e.stream, 0x800000, c.hidden, &[_]eng.Segment{seg});
    try std.testing.expectEqual(@as(usize, 1), Mock.s.in_flight);

    // Stream sync succeeds: buffer freed after sync, zero retained, repeat call is a no-op.
    h.clearImages(&lane);
    try std.testing.expect(lane.vis == null and lane.spans.len == 0);
    try std.testing.expectEqual(@as(usize, 0), h.retained_vis.count);
    try std.testing.expectEqual(@as(usize, 1), Mock.s.dev_frees);
    try std.testing.expectEqual(@as(usize, 0), Mock.s.in_flight);
    try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
    h.clearImages(&lane);
    try std.testing.expectEqual(@as(usize, 1), Mock.s.dev_frees);
}

test "muse_glimmer hip vision: clearImages retains image buffer on sync failure until stream quiesces" {
    const a = std.testing.allocator;
    Mock.reset();
    const e = try a.create(eng.Engine);
    defer a.destroy(e);
    const h = try initMockHip(a, e);
    defer freeMockKv(a, &e.kv);
    defer h.deinit();

    var lane1: Lane = .{ .slot = 0, .stream = undefined };
    try attachVis(a, h, &lane1, 4);
    const prompt = [_]u32{ 10, 99, 99, 99, 99, 11 };
    var span_buf: [lanes_mod.max_images]eng.Splice.Span = undefined;
    const seg = h.segment(&lane1, &prompt, 0, prompt.len, &span_buf);
    try ops.spliceRows(&h.e.driver, h.e.stream, 0x800000, c.hidden, &[_]eng.Segment{seg});

    // Stream sync fails while D2D splice is still in flight: buffer must be retained, never freed.
    Mock.s.fail_sync = true;
    h.clearImages(&lane1);
    try std.testing.expect(lane1.vis == null and lane1.spans.len == 0);
    try std.testing.expectEqual(@as(usize, 1), h.retained_vis.count);
    try std.testing.expectEqual(@as(usize, 0), Mock.s.dev_frees);
    try std.testing.expect(!Mock.s.freed_while_in_flight);
    try std.testing.expect(!h.retained_vis.drain(a, h.e.stream));
    try std.testing.expectEqual(@as(usize, 0), Mock.s.dev_frees);

    // Once stream sync recovers, a subsequent clearImages drains both the new lane and the retained buffer.
    var lane2: Lane = .{ .slot = 1, .stream = undefined };
    try attachVis(a, h, &lane2, 2);
    Mock.s.fail_sync = false;
    h.clearImages(&lane2);
    try std.testing.expectEqual(@as(usize, 0), h.retained_vis.count);
    try std.testing.expectEqual(@as(usize, 2), Mock.s.dev_frees);
    try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
}

test "muse_glimmer hip vision: bind failure retains buffer and teardown respects quiescence" {
    const a = std.testing.allocator;
    for ([_]bool{ true, false }) |quiesce_at_deinit| {
        Mock.reset();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ha = if (quiesce_at_deinit) a else arena.allocator();
        const e = try a.create(eng.Engine);
        defer a.destroy(e);
        const h = try initMockHip(ha, e);
        defer freeMockKv(ha, &e.kv);

        var lane: Lane = .{ .slot = 0, .stream = undefined };
        try attachVis(ha, h, &lane, 4);
        const prompt = [_]u32{ 10, 99, 99, 99, 99, 11 };
        var span_buf: [lanes_mod.max_images]eng.Splice.Span = undefined;
        try ops.spliceRows(&h.e.driver, h.e.stream, 0x800000, c.hidden, &[_]eng.Segment{h.segment(&lane, &prompt, 0, prompt.len, &span_buf)});

        // Context bind failure skips sync/free and retains ownership.
        Mock.s.fail_bind = true;
        Mock.s.fail_sync = true;
        h.clearImages(&lane);
        try std.testing.expectEqual(@as(usize, 0), Mock.s.sync_calls);
        try std.testing.expectEqual(@as(usize, 1), h.retained_vis.count);
        try std.testing.expectEqual(@as(usize, 0), Mock.s.dev_frees);

        if (quiesce_at_deinit) {
            Mock.s.fail_bind = false;
            Mock.s.fail_sync = false;
        }
        h.deinit();
        try std.testing.expectEqual(@as(usize, if (quiesce_at_deinit) 1 else 0), Mock.s.dev_frees);
        try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
    }
}
