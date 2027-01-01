//! The forward's greedy pick: each rank's best column (host or GPU), all-gathered, lower rank wins.

const std = @import("std");
const cuda = @import("cuda");
const run = @import("run.zig");
const hooks = @import("forward_hooks.zig");
const ph = @import("phases.zig");
const fwd = @import("forward.zig");
const fwd_follow = @import("forward_follow.zig");
const Forward = fwd.Forward;
const kops = fwd.kops;
const op_greedy = fwd_follow.op_greedy;

fn ensurePickHost(d: *const cuda.Driver, slot: *?cuda.HostBuffer, need: usize) !void {
    if (slot.*) |b| if (b.bytes.len >= need) return;
    const next = try cuda.HostBuffer.alloc(d, @max(need, 1 << 20));
    if (slot.*) |*old| old.free();
    slot.* = next;
}

fn ensurePickDev(d: *const cuda.Driver, slot: *?cuda.DeviceBuffer, need: usize) !void {
    if (slot.*) |b| if (b.len >= need) return;
    const next = try cuda.DeviceBuffer.alloc(d, @max(need, 4096));
    if (slot.*) |*old| old.free();
    slot.* = next;
}

/// Greedy choices of the last window's rows: each rank's max (lowest column), all-gathered (lower rank wins).
pub fn greedy(f: *Forward, out: []u32) !void {
    if (f.leads()) try f.link.?.send(&.{ op_greedy, @intCast(out.len) });
    const tc = ph.start(f.phases, .candidates);
    defer tc.stop();
    const r = f.runner;
    const n = out.len;
    const W: usize = f.comm.world();
    const vocab_part = try @import("partition.zig").share(f.cfg.vocab, f.comm.rank(), W);
    const V: usize = vocab_part.len;
    // pinned: the logits [n, V], then the pairs [2n] and every rank's [W][2n] (reused, no allocation a window)
    const lb = std.mem.alignForward(usize, 4 * n * V, 8);
    const need = lb + 16 * n * (W + 1);
    try ensurePickHost(r.d, &f.pick_host, need);
    try ensurePickDev(r.d, &f.pick_dev, 16 * n * (W + 1));
    const hb = f.pick_host.?.bytes;
    const host: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hb[0 .. 4 * n * V]));
    const pairs: []f64 = @alignCast(std.mem.bytesAsSlice(f64, hb[lb..need]));
    const dev = f.pick_dev.?;
    const logits = r.addressOf("w.logits") orelse return error.Unbound;
    if (f.grammar) |g| try g.apply(g.ptr, 0, @intCast(n));
    if (f.greedy_gpu == null) f.greedy_gpu = try @import("sys").environment.read(bool, "TF_DSV41_GREEDY_GPU", false);
    if (f.greedy_gpu.? and V <= 1 << 16) {
        // the device pick: topk_keys' best column a row, [n] fp32 values + [n] int64 columns back, not logits
        const vals_dev = try f.greedyScratch(r, n);
        const cols_dev = vals_dev + std.mem.alignForward(u64, 4 * n, 16);
        const k = r.kernels.others(r.stream);
        try k.topKeys(logits, V, n, V, 1, vals_dev, cols_dev, r.kernels.wideLogits());
        f.pick_last = null;
        if (k.f.pick_pack != null and k.f.pick_merge != null and n <= kops.glue.pick_max_rows) {
            // the pairs, their exchange and the merge on the device; one copy back (glue.cu pick_*)
            const ids_dev = cols_dev + 8 * n;
            const out_dev = ids_dev + 8 * n;
            try k.pickPack(vals_dev, cols_dev, n, vocab_part.lo, dev.ptr);
            try f.comm.allGather(dev.ptr, dev.ptr + 16 * n, 2 * n, .f64, r.stream.handle);
            const chain = if (f.slot.pending) |p| p.n == n and f.ids.len >= n else false;
            const start: i64 = if (f.slot.pending) |p| @intCast(p.start) else 0;
            const ih: []i64 = @alignCast(std.mem.bytesAsSlice(i64, hb[0 .. 8 * n]));
            if (chain) {
                for (ih, f.ids[0..n]) |*x, t| x.* = t;
                try cuda.copy_source.enqueue(r.d, ids_dev, std.mem.sliceAsBytes(ih[0..n]), r.stream);
            }
            try k.pickMerge(dev.ptr + 16 * n, W, n, if (chain) ids_dev else 0, start, out_dev);
            const oh: []i64 = @alignCast(std.mem.bytesAsSlice(i64, hb[std.mem.alignForward(usize, 8 * n, 16)..][0 .. 8 * (n + 3)]));
            try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(oh.ptr, out_dev, 8 * (n + 3), r.stream.handle), "cuMemcpyDtoHAsync");
            f.pick_last = .{ .out = out_dev, .n = @intCast(n), .chain = chain, .start = @intCast(start), .host = oh.ptr };
            if (f.after_pick) |h| {
                // work from the device pick (speculative DSpark pass) follows the copy back; the host waits on it
                if (f.pick_done == null) f.pick_done = try cuda.Event.init(r.d, false);
                try f.pick_done.?.record(r.stream);
                try h.run(h.ctx, f.pick_last.?);
                try f.pick_done.?.synchronize();
            } else try r.stream.synchronize();
            for (out, oh[0..n]) |*o, x| o.* = @intCast(x);
            return;
        }
        const vh: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hb[0 .. 4 * n]));
        const ch: []i64 = @alignCast(std.mem.bytesAsSlice(i64, hb[std.mem.alignForward(usize, 4 * n, 16)..][0 .. 8 * n]));
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(vh.ptr, vals_dev, 4 * n, r.stream.handle), "cuMemcpyDtoHAsync");
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(ch.ptr, cols_dev, 8 * n, r.stream.handle), "cuMemcpyDtoHAsync");
        try r.stream.synchronize();
        for (0..n) |row| {
            pairs[2 * row] = vh[row];
            pairs[2 * row + 1] = @floatFromInt(@as(usize, @intCast(ch[row])) + vocab_part.lo);
        }
    } else {
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(host.ptr, logits, 4 * n * V, r.stream.handle), "cuMemcpyDtoHAsync");
        try r.stream.synchronize();
        const argmax = (try hooks.greedy()).argmax;
        for (0..n) |row| {
            const vals = host[row * V ..][0..V];
            const best = argmax(vals);
            pairs[2 * row] = vals[best];
            pairs[2 * row + 1] = @floatFromInt(best + vocab_part.lo);
        }
    }
    const all = try exchangePairs(r.d, r.stream, f.comm, &f.pick_host, dev, pairs, n);
    for (out, 0..) |*o, row| {
        var bk: usize = 0;
        for (1..W) |k| if (all[2 * (k * n + row)] > all[2 * (bk * n + row)]) {
            bk = k;
        };
        o.* = @intFromFloat(all[2 * (bk * n + row) + 1]);
    }
}

/// Exchanges pinned `pairs` across ranks; any error after H2D quarantines the pinned buffer until stream completion.
fn exchangePairs(
    d: *const cuda.Driver,
    stream: cuda.Stream,
    comm: anytype,
    host_slot: *?cuda.HostBuffer,
    dev: cuda.DeviceBuffer,
    pairs: []f64,
    n: usize,
) ![]const f64 {
    try d.check(d.api.cuMemcpyHtoDAsync_v2(dev.ptr, pairs.ptr, 16 * n, stream.handle), "cuMemcpyHtoDAsync");
    errdefer if (host_slot.*) |pinned| {
        host_slot.* = null;
        cuda.copy_source.retainPinned(d, pinned, stream);
    };
    try comm.allGather(dev.ptr, dev.ptr + 16 * n, 2 * n, .f64, stream.handle);
    const all = pairs[2 * n ..];
    try dev.downloadAsync(16 * n, std.mem.sliceAsBytes(all), stream.handle);
    try stream.synchronize();
    return all;
}

/// The GPU pick's device scratch: [n] fp32 values, [n] int64 columns, [n] int64 window ids, [n + 3] int64 out.
pub fn greedyScratch(f: *Forward, r: *run.Runner, n: usize) !u64 {
    const bytes = std.mem.alignForward(usize, 4 * n, 16) + 8 * n + 8 * n + 8 * (n + 3);
    if (f.greedy_dev == null or f.greedy_dev.?.len < bytes) {
        const next = try cuda.DeviceBuffer.alloc(r.d, @max(bytes, 4096));
        if (f.greedy_dev) |*old| old.free();
        f.greedy_dev = next;
    }
    return f.greedy_dev.?.ptr;
}

test "dsv41 forward_sample: pick buffer growth retains live buffers on OOM without double-free" {
    const t = std.testing;
    const Fake = struct {
        var host_slots: [2][64]u8 align(16) = .{ @splat(0), @splat(0) };
        var host_calls: usize = 0;
        var host_fail_at: usize = 0;
        var host_frees: usize = 0;
        var dev_calls: usize = 0;
        var dev_fail_at: usize = 0;
        var dev_frees: usize = 0;
        fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            host_calls += 1;
            if (host_calls == host_fail_at) return cuda.abi.error_not_ready;
            out.* = &host_slots[(host_calls - 1) & 1];
            return 0;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
            host_frees += 1;
            return 0;
        }
        fn devAlloc(out: *u64, _: usize) callconv(.c) cuda.abi.Result {
            dev_calls += 1;
            if (dev_calls == dev_fail_at) return cuda.abi.error_not_ready;
            out.* = 0x10000 + @as(u64, dev_calls) * 0x1000;
            return 0;
        }
        fn devFree(_: u64) callconv(.c) cuda.abi.Result {
            dev_frees += 1;
            return 0;
        }
        fn errStr(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = "mock";
            return 0;
        }
    };
    Fake.host_calls = 0;
    Fake.host_fail_at = 2;
    Fake.host_frees = 0;
    Fake.dev_calls = 0;
    Fake.dev_fail_at = 2;
    Fake.dev_frees = 0;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuMemAlloc_v2 = Fake.devAlloc;
    d.api.cuMemFree_v2 = Fake.devFree;
    d.api.cuGetErrorName = Fake.errStr;
    d.api.cuGetErrorString = Fake.errStr;

    var host_slot: ?cuda.HostBuffer = null;
    defer if (host_slot) |*b| b.free();
    try ensurePickHost(&d, &host_slot, 64);
    const first_host_ptr = host_slot.?.bytes.ptr;
    try t.expectError(error.NotReady, ensurePickHost(&d, &host_slot, 2 << 20));
    try t.expectEqual(first_host_ptr, host_slot.?.bytes.ptr);
    try t.expectEqual(@as(usize, 0), Fake.host_frees);

    var dev_slot: ?cuda.DeviceBuffer = null;
    defer if (dev_slot) |*b| b.free();
    try ensurePickDev(&d, &dev_slot, 64);
    const first_dev_ptr = dev_slot.?.ptr;
    try t.expectError(error.NotReady, ensurePickDev(&d, &dev_slot, 8192));
    try t.expectEqual(first_dev_ptr, dev_slot.?.ptr);
    try t.expectEqual(@as(usize, 0), Fake.dev_frees);
}

test "dsv41 forward_sample: error after pinned H2D quarantines pick_host until stream completion" {
    const t = std.testing;
    const R = cuda.abi.Result;
    const Fake = struct {
        var host_buf: ?[]align(16) u8 = null;
        var host_frees: usize = 0;
        var h2d_calls: usize = 0;
        var sync_calls: usize = 0;
        fn reset() void {
            host_buf = null;
            host_frees = 0;
            h2d_calls = 0;
            sync_calls = 0;
        }
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) R {
            const b = t.allocator.alignedAlloc(u8, .@"16", @max(len, 64)) catch return cuda.abi.error_not_ready;
            @memset(b, 0);
            host_buf = b;
            out.* = b.ptr;
            return cuda.abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) R {
            if (host_buf) |b| t.allocator.free(b);
            host_buf = null;
            host_frees += 1;
            return cuda.abi.success;
        }
        fn h2dAsync(_: u64, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) R {
            h2d_calls += 1;
            return cuda.abi.success;
        }
        fn streamSync(_: cuda.abi.Stream) callconv(.c) R {
            sync_calls += 1;
            return cuda.abi.success;
        }
    };
    const FailingComm = struct {
        fn allGather(_: @This(), _: u64, _: u64, _: usize, _: anytype, _: cuda.abi.Stream) !void {
            return error.NotReady;
        }
    };
    const prev = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x6163));
    defer cuda.copy_source.setCurrent(prev);
    Fake.reset();
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuMemcpyHtoDAsync_v2 = Fake.h2dAsync;
    d.api.cuStreamSynchronize = Fake.streamSync;

    const stream = cuda.Stream.borrowed(&d, @ptrFromInt(0x64));
    var host_slot: ?cuda.HostBuffer = try cuda.HostBuffer.alloc(&d, 64);
    const dev: cuda.DeviceBuffer = .{ .d = &d, .ptr = 0x2000_0000, .len = 64, .borrowed = true };
    const pairs: []f64 = @alignCast(std.mem.bytesAsSlice(f64, host_slot.?.bytes[0..64]));
    const retained_before = cuda.copy_source.retained();

    try t.expectError(error.NotReady, exchangePairs(&d, stream, FailingComm{}, &host_slot, dev, pairs, 1));
    try t.expectEqual(@as(usize, 1), Fake.h2d_calls);
    try t.expect(host_slot == null);
    try t.expectEqual(@as(usize, 0), Fake.host_frees);
    try t.expectEqual(retained_before + 1, cuda.copy_source.retained());

    // Stream completion releases the quarantined pinned buffer cleanly.
    try stream.synchronize();
    try t.expectEqual(@as(usize, 1), Fake.sync_calls);
    try t.expectEqual(@as(usize, 1), Fake.host_frees);
    try t.expectEqual(retained_before, cuda.copy_source.retained());
}
