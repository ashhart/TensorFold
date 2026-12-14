//! A test driver whose stream work waits in queues until a sync forces it, then runs in a chosen unfair order.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const Driver = cuda.Driver;
const gpa = std.testing.allocator;

/// Which runnable stream goes first: the first created (compute) or the last (copies), each as far as it can.
pub const Order = enum { first_stream_first, last_stream_first };

const Copy = struct { dst: usize, src: usize, len: usize };
const Mark = struct { event: usize, gen: u64 };
const Op = union(enum) { copy: Copy, record: Mark, wait: Mark };
const Queue = struct { ops: std.ArrayList(Op) = .empty, head: usize = 0, live: bool = false };
const Ev = struct { recorded: u64 = 0, done: u64 = 0, live: bool = false };
const Span = struct { at: usize, len: usize };

pub const max_streams = 4;
pub var order: Order = .first_stream_first;
var queues: [max_streams]Queue = @splat(.{});
var events: std.ArrayList(Ev) = .empty;
var spans: std.ArrayList(Span) = .empty;
var dead: std.ArrayList(Span) = .empty;
/// Copies run so far.
pub var copies: usize = 0;
/// Copies that touched memory no live allocation holds (a use after free).
pub var wild: usize = 0;
/// Frees of a span a queued copy still touches.
pub var freed_busy: usize = 0;
/// When nonzero, the call this many calls from now fails with NOT_READY, once.
pub var fail_device_alloc_in: usize = 0;
pub var fail_host_alloc_in: usize = 0;
pub var fail_copy_in: usize = 0;
pub var fail_event_in: usize = 0;
pub var fail_record_in: usize = 0;
pub var fail_wait_in: usize = 0;
pub var fail_sync_in: usize = 0;

/// A fresh driver; every counter and queue starts empty.
pub fn driver() Driver {
    reset();
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemAlloc_v2 = devAlloc;
    d.api.cuMemFree_v2 = devFree;
    d.api.cuMemHostAlloc = hostAlloc;
    d.api.cuMemFreeHost = hostFree;
    d.api.cuMemcpyHtoDAsync_v2 = htod;
    d.api.cuMemcpyDtoHAsync_v2 = dtoh;
    d.api.cuMemcpyDtoDAsync_v2 = dtod;
    d.api.cuStreamCreate = streamCreate;
    d.api.cuStreamDestroy_v2 = streamDestroy;
    d.api.cuStreamSynchronize = streamSync;
    d.api.cuStreamQuery = streamQuery;
    d.api.cuStreamWaitEvent = streamWait;
    d.api.cuEventCreate = eventCreate;
    d.api.cuEventDestroy_v2 = eventDestroy;
    d.api.cuEventRecord = eventRecord;
    d.api.cuEventSynchronize = eventSync;
    d.api.cuEventQuery = eventQuery;
    return d;
}

/// Queues, events and allocations left behind (retained by a failed drain) are released; counters stay to read.
pub fn deinit() void {
    for (spans.items) |s| gpa.free(@as([*]align(16) u8, @ptrFromInt(s.at))[0..s.len]);
    for (&queues) |*q| q.ops.deinit(gpa);
    events.deinit(gpa);
    spans.deinit(gpa);
    dead.deinit(gpa);
    dead = .empty;
    queues = @splat(.{});
    events = .empty;
    spans = .empty;
}

fn reset() void {
    deinit();
    order = .first_stream_first;
    copies = 0;
    wild = 0;
    freed_busy = 0;
    fail_device_alloc_in = 0;
    fail_host_alloc_in = 0;
    fail_copy_in = 0;
    fail_event_in = 0;
    fail_record_in = 0;
    fail_wait_in = 0;
    fail_sync_in = 0;
}

/// The bytes behind a device or host address (both are host memory here).
pub fn bytes(at: u64, len: usize) []u8 {
    return @as([*]u8, @ptrFromInt(at))[0..len];
}

/// Everything queued runs, in the current order.
pub fn settle() void {
    while (step()) {}
    for (queues) |q| if (q.live and q.head < q.ops.items.len) @panic("fake device: queued work can never run");
}

/// Live streams with work still queued.
pub fn pending() usize {
    var n: usize = 0;
    for (queues) |q| n += q.ops.items.len - q.head;
    return n;
}

pub fn liveAllocations() usize {
    return spans.items.len;
}

fn fails(c: *usize) bool {
    if (c.* == 0) return false;
    c.* -= 1;
    return c.* == 0;
}

fn runnable(q: *const Queue) bool {
    if (!q.live or q.head == q.ops.items.len) return false;
    return switch (q.ops.items[q.head]) {
        .wait => |m| events.items[m.event].done >= m.gen,
        else => true,
    };
}

/// One op of the preferred runnable stream; false when nothing can run.
fn step() bool {
    var i: usize = 0;
    while (i < max_streams) : (i += 1) {
        const s = if (order == .first_stream_first) i else max_streams - 1 - i;
        const q = &queues[s];
        if (!runnable(q)) continue;
        const op = q.ops.items[q.head];
        q.head += 1;
        switch (op) {
            .copy => |c| run(c),
            .record => |m| events.items[m.event].done = @max(events.items[m.event].done, m.gen),
            .wait => {},
        }
        if (q.head == q.ops.items.len) {
            q.ops.clearRetainingCapacity();
            q.head = 0;
        }
        return true;
    }
    return false;
}

fn overlaps(s: Span, at: usize, len: usize) bool {
    return at < s.at + s.len and s.at < at + len;
}

/// Bytes inside memory this driver freed and has not handed out again (test memory outside it is the host's own).
fn freedBytes(at: usize, len: usize) bool {
    for (dead.items) |s| if (overlaps(s, at, len)) return true;
    return false;
}

fn run(c: Copy) void {
    copies += 1;
    if (freedBytes(c.dst, c.len) or freedBytes(c.src, c.len)) {
        wild += 1;
        return;
    }
    @memcpy(bytes(c.dst, c.len), bytes(c.src, c.len));
}

fn touches(at: usize, len: usize) bool {
    for (queues) |q| for (q.ops.items[q.head..]) |op| switch (op) {
        .copy => |c| if ((c.dst < at + len and at < c.dst + c.len) or (c.src < at + len and at < c.src + c.len)) return true,
        else => {},
    };
    return false;
}

fn take(len: usize) ?usize {
    const all = gpa.alignedAlloc(u8, .@"16", len) catch return null;
    const span: Span = .{ .at = @intFromPtr(all.ptr), .len = len };
    spans.append(gpa, span) catch {
        gpa.free(all);
        return null;
    };
    var i: usize = 0;
    while (i < dead.items.len) {
        if (overlaps(dead.items[i], span.at, span.len)) _ = dead.swapRemove(i) else i += 1;
    }
    return span.at;
}

fn give(at: usize) void {
    for (spans.items, 0..) |s, i| if (s.at == at) {
        if (touches(s.at, s.len)) freed_busy += 1;
        const base: [*]align(16) u8 = @ptrFromInt(s.at);
        gpa.free(base[0..s.len]);
        dead.append(gpa, s) catch @panic("fake device: out of memory");
        _ = spans.swapRemove(i);
        return;
    };
    @panic("fake device: free of an address never allocated");
}

fn devAlloc(out: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
    if (fails(&fail_device_alloc_in)) return abi.error_not_ready;
    out.* = take(len) orelse return abi.error_not_ready;
    return abi.success;
}

fn devFree(p: abi.DevicePtr) callconv(.c) abi.Result {
    give(@intCast(p));
    return abi.success;
}

fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
    if (fails(&fail_host_alloc_in)) return abi.error_not_ready;
    out.* = @ptrFromInt(take(len) orelse return abi.error_not_ready);
    return abi.success;
}

fn hostFree(p: ?*anyopaque) callconv(.c) abi.Result {
    give(@intFromPtr(p.?));
    return abi.success;
}

fn queueOf(s: abi.Stream) *Queue {
    const i = @intFromPtr(s) -% 1;
    if (s == null or i >= max_streams or !queues[i].live) @panic("fake device: work on a stream it never made");
    return &queues[i];
}

fn push(s: abi.Stream, op: Op) abi.Result {
    queueOf(s).ops.append(gpa, op) catch return abi.error_not_ready;
    return abi.success;
}

fn enqueue(dst: usize, src: usize, len: usize, s: abi.Stream) abi.Result {
    if (fails(&fail_copy_in)) return abi.error_not_ready;
    return push(s, .{ .copy = .{ .dst = dst, .src = src, .len = len } });
}

fn htod(dst: abi.DevicePtr, src: ?*const anyopaque, len: usize, s: abi.Stream) callconv(.c) abi.Result {
    return enqueue(@intCast(dst), @intFromPtr(src.?), len, s);
}

fn dtoh(dst: ?*anyopaque, src: abi.DevicePtr, len: usize, s: abi.Stream) callconv(.c) abi.Result {
    return enqueue(@intFromPtr(dst.?), @intCast(src), len, s);
}

fn dtod(dst: abi.DevicePtr, src: abi.DevicePtr, len: usize, s: abi.Stream) callconv(.c) abi.Result {
    return enqueue(@intCast(dst), @intCast(src), len, s);
}

fn streamCreate(out: *abi.Stream, _: c_uint) callconv(.c) abi.Result {
    for (&queues, 0..) |*q, i| if (!q.live) {
        q.* = .{ .live = true };
        out.* = @ptrFromInt(i + 1);
        return abi.success;
    };
    return abi.error_not_ready;
}

fn streamDestroy(s: abi.Stream) callconv(.c) abi.Result {
    const q = queueOf(s);
    if (q.head < q.ops.items.len) @panic("fake device: a stream destroyed with work queued");
    q.ops.deinit(gpa);
    q.* = .{};
    return abi.success;
}

fn streamSync(s: abi.Stream) callconv(.c) abi.Result {
    const q = queueOf(s);
    if (fails(&fail_sync_in)) return abi.error_not_ready;
    while (q.head < q.ops.items.len) if (!step()) @panic("fake device: a stream wait can never finish");
    return abi.success;
}

fn streamQuery(s: abi.Stream) callconv(.c) abi.Result {
    const q = queueOf(s);
    return if (q.head < q.ops.items.len) abi.error_not_ready else abi.success;
}

fn eventOf(e: abi.Event) *Ev {
    const i = @intFromPtr(e) -% 1;
    if (e == null or i >= events.items.len or !events.items[i].live) @panic("fake device: an event it never made");
    return &events.items[i];
}

fn streamWait(s: abi.Stream, e: abi.Event, _: c_uint) callconv(.c) abi.Result {
    if (fails(&fail_wait_in)) return abi.error_not_ready;
    const ev = eventOf(e);
    return push(s, .{ .wait = .{ .event = @intFromPtr(e) - 1, .gen = ev.recorded } });
}

fn eventCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
    if (fails(&fail_event_in)) return abi.error_not_ready;
    events.append(gpa, .{ .live = true }) catch return abi.error_not_ready;
    out.* = @ptrFromInt(events.items.len);
    return abi.success;
}

fn eventDestroy(e: abi.Event) callconv(.c) abi.Result {
    eventOf(e).live = false;
    return abi.success;
}

fn eventRecord(e: abi.Event, s: abi.Stream) callconv(.c) abi.Result {
    if (fails(&fail_record_in)) return abi.error_not_ready;
    const ev = eventOf(e);
    const r = push(s, .{ .record = .{ .event = @intFromPtr(e) - 1, .gen = ev.recorded + 1 } });
    if (r == abi.success) ev.recorded += 1;
    return r;
}

fn eventSync(e: abi.Event) callconv(.c) abi.Result {
    const ev = eventOf(e);
    while (ev.done < ev.recorded) if (!step()) @panic("fake device: an event wait can never finish");
    return abi.success;
}

fn eventQuery(e: abi.Event) callconv(.c) abi.Result {
    const ev = eventOf(e);
    return if (ev.done >= ev.recorded) abi.success else abi.error_not_ready;
}
