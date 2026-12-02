//! TF_X_START_COPY=N: a synchronous upload through pinned buffers N host threads fill, the same bytes, the same order.
const std = @import("std");
const memory = @import("memory.zig");
const abi = @import("abi.zig");
const custody_sync = @import("copy_source_sync.zig");
const streams = @import("stream.zig");
const xstart = @import("xstart.zig");
const source = @import("copy_source.zig");
const Driver = @import("driver.zig").Driver;

// Three 16 MiB pinned buffers: N host threads fill one while the device copy of the piece before runs.
const fast_piece = 16 << 20;
const fast_slots = 3;
const FastJob = struct { dst: [*]u8 = undefined, src: [*]const u8 = undefined, len: usize = 0 };
var fast_threads_env: ?usize = null;
fn fastThreads() usize {
    if (fast_threads_env) |n| return n;
    const n = xstart.copyThreads();
    fast_threads_env = n;
    return n;
}
// Only the thread between begin and end (the model load) takes the fast path; every other upload does not.
var fast_owner: std.atomic.Value(u64) = .init(0);
fn threadKey() u64 {
    return @as(u64, std.Thread.getCurrentId()) + 1;
}
pub fn mine() bool {
    const o = fast_owner.load(.acquire);
    return o != 0 and o == threadKey();
}
/// The calling thread's uploads take the fast path until end (only when TF_X_START_COPY is set).
pub fn begin() void {
    if (fastThreads() == 0) return;
    fast_owner.store(threadKey(), .release);
}
/// Back to the old path; the pinned buffers are freed and the copy threads stop. Idempotent.
pub fn end() void {
    if (fast_owner.load(.acquire) == 0) return;
    fastRelease();
    fast_owner.store(0, .release);
}
var fast_d: ?*const Driver = null;
var fast_context: abi.Context = null;
var fast_buf: [fast_slots]?memory.HostBuffer = @splat(null);
var fast_ev: [fast_slots]abi.Event = @splat(null);
var fast_used: [fast_slots]bool = @splat(false);
var fast_poisoned = false;
var fast_workers: [32]?std.Thread = @splat(null);
var fast_count: usize = 0; // threads copying a piece, the caller's included
var fast_m: custody_sync.Mutex = .{};
var fast_go: custody_sync.Condition = .{};
var fast_done: custody_sync.Condition = .{};
var fast_gen: u64 = 0;
var fast_pending: usize = 0;
var fast_quit = false;
var fast_job: FastJob = .{};

fn fastSlice(job: FastJob, i: usize, n: usize) void {
    const from = job.len * i / n;
    const to = job.len * (i + 1) / n;
    if (to > from) @memcpy(job.dst[from..to], job.src[from..to]);
}

fn fastWorker(i: usize) void {
    var seen: u64 = 0;
    while (true) {
        fast_m.lock();
        while (fast_gen == seen and !fast_quit) fast_go.wait(&fast_m);
        if (fast_quit) {
            fast_m.unlock();
            return;
        }
        seen = fast_gen;
        const job = fast_job;
        const n = fast_count;
        fast_m.unlock();
        fastSlice(job, i, n);
        fast_m.lock();
        fast_pending -= 1;
        if (fast_pending == 0) fast_done.broadcast();
        fast_m.unlock();
    }
}

/// `dst` gets `src`'s bytes, copied by every pool thread (small pieces by the caller alone).
fn fastParallel(dst: []u8, src: []const u8) void {
    const job: FastJob = .{ .dst = dst.ptr, .src = src.ptr, .len = src.len };
    if (fast_count <= 1 or src.len < 1 << 20) return fastSlice(job, 0, 1);
    fast_m.lock();
    fast_job = job;
    fast_pending = fast_count - 1;
    fast_gen += 1;
    fast_go.broadcast();
    fast_m.unlock();
    fastSlice(job, 0, fast_count);
    fast_m.lock();
    while (fast_pending > 0) fast_done.wait(&fast_m);
    fast_m.unlock();
}

fn fastSetup(d: *const Driver, context: abi.Context) @import("driver.zig").Error!void {
    if (fast_poisoned) return error.Invalid;
    if (fast_d) |old| {
        if (old == d and fast_context == context) return;
        fastRelease();
    }
    errdefer fastRelease();
    fast_d = d;
    fast_context = context;
    for (&fast_buf, &fast_ev) |*b, *e| {
        b.* = try memory.HostBuffer.alloc(d, fast_piece);
        try d.check(d.api.cuEventCreate(e, abi.event_disable_timing), "cuEventCreate");
    }
    const want = fastThreads();
    fast_quit = false;
    fast_count = 1;
    for (1..want) |i| {
        fast_workers[i] = std.Thread.spawn(.{}, fastWorker, .{i}) catch break;
        fast_count = i + 1;
    }
}

/// Waits for the pinned buffers' last copies, frees them and stops the copy threads (the next upload sets up again).
pub fn fastRelease() void {
    const d = fast_d orelse return;
    for (&fast_buf, &fast_ev, &fast_used) |*b, *e, *u| {
        if (u.* and e.* != null and d.api.cuEventSynchronize(e.*) != abi.success) {
            fast_poisoned = true; // a copy may still read the buffer: keep it, refuse the fast path from now on
            return;
        }
        u.* = false;
        if (e.* != null) _ = d.api.cuEventDestroy_v2(e.*);
        e.* = null;
        if (b.*) |*x| x.free();
        b.* = null;
    }
    fast_m.lock();
    fast_quit = true;
    fast_go.broadcast();
    fast_m.unlock();
    for (&fast_workers) |*w| if (w.*) |t| {
        t.join();
        w.* = null;
    };
    fast_count = 0;
    fast_d = null;
    fast_context = null;
}

pub fn copy(d: *const Driver, context: abi.Context, dst: u64, bytes: []const u8) @import("driver.zig").Error!void {
    try fastSetup(d, context);
    const timed = xstart.enabled();
    var host_ns: u64 = 0;
    var at: usize = 0;
    var piece: usize = 0;
    errdefer fast_poisoned = true; // a failed copy may still read a buffer: never free or reuse them
    while (at < bytes.len) : (piece += 1) {
        const n = @min(bytes.len - at, fast_piece);
        const k = piece % fast_slots;
        if (fast_used[k]) try d.check(d.api.cuEventSynchronize(fast_ev[k]), "cuEventSynchronize");
        fast_used[k] = false;
        const buf = fast_buf[k].?.bytes[0..n];
        const t0 = if (timed) xstart.monoNs() else 0;
        fastParallel(buf, bytes[at..][0..n]);
        if (timed) host_ns += xstart.monoNs() - t0;
        try d.check(d.api.cuMemcpyHtoDAsync_v2(std.math.add(u64, dst, at) catch return error.Invalid, buf.ptr, n, null), "cuMemcpyHtoDAsync");
        try d.check(d.api.cuEventRecord(fast_ev[k], null), "cuEventRecord");
        fast_used[k] = true;
        at += n;
    }
    const t1 = if (timed) xstart.monoNs() else 0;
    try source.synchronizeStream(d, null);
    for (&fast_used) |*u| u.* = false;
    if (timed) {
        _ = xstart.copy_host_ns.fetchAdd(host_ns, .monotonic);
        _ = xstart.copy_dev_ns.fetchAdd(xstart.monoNs() - t1, .monotonic);
        _ = xstart.copy_bytes.fetchAdd(bytes.len, .monotonic);
        _ = xstart.copy_calls.fetchAdd(1, .monotonic);
    }
}



/// One default upload with the x-start timing marks around it: the host copy, then the device copy's issue.
pub fn timedUpload(d: *const Driver, dst: u64, owned: []u8, bytes: []const u8) abi.Result {
    const timed = xstart.enabled();
    const t0 = if (timed) xstart.monoNs() else 0;
    @memcpy(owned, bytes);
    const t1 = if (timed) xstart.monoNs() else 0;
    const result = d.api.cuMemcpyHtoD_v2(dst, owned.ptr, owned.len);
    if (timed) {
        _ = xstart.copy_host_ns.fetchAdd(t1 - t0, .monotonic);
        _ = xstart.copy_dev_ns.fetchAdd(xstart.monoNs() - t1, .monotonic);
        _ = xstart.copy_bytes.fetchAdd(bytes.len, .monotonic);
        _ = xstart.copy_calls.fetchAdd(1, .monotonic);
    }
    return result;
}
