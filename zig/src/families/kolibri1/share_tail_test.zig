//! Kolibri's real blob copies on the host driver, with no CUDA device.
const std = @import("std");
const t = std.testing;
const Device = @import("cuda").paging_test_device.Device;
const cuda = @import("cuda");
const kv = @import("core").kv_pool;
const kp = @import("core").kv_prompts;
const Stream = @import("lanes").Stream;
const Kolibri = @import("backend.zig").Kolibri;
const native = @import("native.zig");
const fwd = @import("forward.zig");
const snap = @import("snap.zig");
const cfg = @import("config.zig");

fn pinned() !fwd.Model {
    var why: cfg.Why = .{};
    var m: fwd.Model = undefined;
    m.c = try cfg.parse(t.allocator, cfg.pinned, &why);
    m.context = 65536;
    m.ix = null;
    return m;
}

test "Kolibri tail: five-page bound and explicit fallback" {
    var m = try pinned();
    var x: Kolibri = undefined;
    x.m = &m;
    try t.expectEqual(@as(u64, 10 << 20), m.pageBytes());
    try t.expectEqual(@as(?usize, 5), native.share_tail_pages(&x));
    x.prompts = null;
    try t.expectEqual(@as(u64, 8535 * 20480 + (40 << 20)), native.snap_bytes(&x, 8535));
    x.prompts = .{ .ctx = &x, .vtable = undefined };
    try t.expectEqual(@as(u64, 40 << 20), native.snap_bytes(&x, 8192));
    try t.expectEqual(@as(u64, 50 << 20), native.snap_bytes(&x, 8535));
    for (0..512) |r| try t.expect(snap.blobPages(&m, 8192 + r, 8192) <= native.share_tail_pages(&x).?);
    m.c.v11 = true;
    try t.expect(native.share_tail_pages(&x) == null);
}

test "Kolibri tail: restore reproduces full K/V and wrapped rings" {
    const d = Device.driver();
    const queue: cuda.Stream = .{ .d = &d, .handle = Device.stream };
    var m = try pinned();
    m.d = &d;
    m.paged = true;
    m.context = 17 * 512;
    m.ring = 8;
    m.c.layers = 2;
    m.c.full[1] = true;
    m.c.head_dim = 1;
    m.c.kv_heads = 1;
    m.c.window = 5;
    var ids: [34]u32 = undefined;
    for (0..17) |i| ids[i] = @intCast(16 - i);
    m.ids = &ids;
    var full: [2][20 * 512]u16 = undefined;
    var rings: [2][16]u16 = undefined;
    var k = [_]u64{ @intFromPtr(&rings[0]), @intFromPtr(&full[0]) };
    var v = [_]u64{ @intFromPtr(&rings[1]), @intFromPtr(&full[1]) };
    m.k = &k;
    m.v = &v;
    var blob = [_]u32{ 19, 18 };
    for ([_]u32{ 8535, 45, 511, 512, 513 }) |at| {
        const base = at / 512 * 512;
        const n = at / 512;
        @memcpy(ids[17..][0..n], ids[0..n]);
        ids[17 + n] = 17;
        for (0..2) |i| {
            @memset(&full[i], 0xffff);
            @memset(&rings[i], 0xffff);
            for (0..at) |p| full[i][ids[p / 512] * 512 + p % 512] = @intCast(i * 10000 + p);
            for (at - 4..at) |p| rings[i][p % 8] = @intCast(i * 10000 + p);
        }
        const pages = snap.blobPages(&m, at, snap.edge(at));
        const saved = try snap.save(t.allocator, &m, queue, 0, at, snap.edge(at), blob[0..pages]);
        defer snap.drop(t.allocator, queue, saved);
        try t.expectEqual(base, saved.from);
        for (0..2) |i| {
            @memset(rings[i][0..8], 0xeeee);
            @memset(full[i][ids[n] * 512 ..][0..512], 0xeeee); // the original lane wrote past its mark
        }
        var request: Stream = undefined;
        request.cached = 0;
        try t.expectEqual(at, try snap.resumeShared(&m, queue, 1, saved, at, &request));
        try t.expectEqual(at, request.cached);
        for (0..2) |i| {
            for (0..at) |p| {
                const row = ids[17 + p / 512] * 512 + p % 512;
                try t.expectEqual(@as(u16, @intCast(i * 10000 + p)), full[i][row]);
            }
            for (full[i][17 * 512 + at % 512 .. 18 * 512]) |word| try t.expectEqual(@as(u16, 0xffff), word);
            for (at - 4..at) |p| try t.expectEqual(@as(u16, @intCast(i * 10000 + p)), rings[i][8 + p % 8]);
        }
    }
}

test "Kolibri tail: pending restore survives root reclaim and releases on failure" {
    const Pressure = struct {
        fn reclaim(ctx: *anyopaque, want: usize) bool {
            const x: *Kolibri = @ptrCast(@alignCast(ctx));
            const k = @constCast(x.pending orelse return false);
            if (!native.snap_reclaimable(x, k)) return false;
            x.dropState(k);
            return x.pool.?.available() >= want;
        }
        fn fail(_: *anyopaque, _: []const u32, _: usize) anyerror!void {
            return error.MapFailed;
        }
    };
    const d = Device.driver();
    var m = try pinned();
    var x: Kolibri = undefined;
    x.gpa = t.allocator;
    x.m = &m;
    x.s = .{ .d = &d, .handle = Device.stream };
    x.pool = try kv.Pool.init(t.allocator, 2, m.pageBytes());
    const pool = &x.pool.?;
    defer pool.deinit();
    try pool.joinReclaim(.{ .ctx = &x, .call = Pressure.reclaim });
    defer pool.leaveReclaim(&x);
    x.prompts = .{ .ctx = &x, .vtable = undefined };
    var request: Stream = undefined;
    request.cache_why = .{ .resumed = 45 };
    request.cached = 0;
    const k = try t.allocator.create(snap.Saved);
    k.* = .{ .at = 45, .blob = try kp.holdBlob(t.allocator, pool, 1) };
    try x.restoreState(&request, k);
    try t.expect(x.pending == k);
    var lease: kv.Lease = .{};
    try pool.promise(&lease, 2); // the promise between lookup and mapping must reclaim the snapshot
    try t.expect(x.pending == null);
    try pool.cover(&lease, 2, null);
    try t.expectEqual(@as(usize, 0), try snap.resumeShared(&m, x.s, 0, x.pending, 45, &request));
    try t.expect(request.cache_why.?.reason == .restore_failed and request.cached == 0 and Device.dtods == 0);
    try t.expectError(error.KeptStateMismatch, snap.resumeShared(&m, x.s, 0, null, 513, &request));
    pool.finish(&lease);
    var cancelled: kv.Lease = .{};
    try pool.promise(&cancelled, 2);
    try t.expectError(error.MapFailed, pool.cover(&cancelled, 1, .{ .ctx = &x, .write = Pressure.fail }));
    pool.finish(&cancelled);
    try t.expect(pool.idle() and pool.available() == 2);
}

test "Kolibri read waits through host_wait.Waiter and propagates sync failure" {
    const Fake = struct {
        var syncs: usize = 0;
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            syncs += 1;
            return cuda.abi.error_not_ready;
        }
    };
    Fake.syncs = 0;
    var d: cuda.Driver = undefined;
    d.api.cuStreamSynchronize = Fake.sync;
    var x: Kolibri = undefined;
    x.s = .{ .d = &d, .handle = null };
    x.waiter = .{};
    defer x.waiter.deinit();
    x.next = 1;
    try t.expectError(error.NotReady, x.backend().vtable.read(&x, 0));
    try t.expectEqual(@as(usize, 1), Fake.syncs);
}
