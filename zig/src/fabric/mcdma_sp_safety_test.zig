// Plan tampering, byte-span refusal, epoch bounds and rank-order witnesses over local transport windows.
const std = @import("std");
const t = std.testing;
const sp = @import("mcdma_sp.zig");
const fake = @import("fake.zig");
test "SP safety: plan overflow, last column edge, bad rank and forged plan are refused" {
    try t.expectError(error.TooLarge, sp.SpPrefillPlan.init(1, 0xfffffff0, 0xffffffff, 1, 0xffffffff, 65536));
    const edge = try sp.SpPrefillPlan.init(1, 16, 0xffffffff, 1, 0, 65536);
    const last = try edge.colGroup(edge.col_groups - 1);
    try t.expectEqual(@as(u32, 0xffffffff), last.end);
    try t.expectError(error.InvalidPlan, edge.shardOf(1));
    try t.expectError(error.OutOfBounds, edge.ownerOfRow(16));
    const p = try sp.SpPrefillPlan.init(1, 16, 32, 16, 1, 65536);
    const cl = try fake.Cluster.init(t.allocator, 1, p.windowBytes(), .immediate, null);
    defer cl.deinit();
    var forged = p;
    forged.shards[0].end = 17;
    try t.expectError(error.InvalidPlan, sp.SpChannel.init(cl.endpoint(0), forged, 0));
    try t.expectError(error.OutOfBounds, sp.SpChannel.init(cl.endpoint(0), p, std.math.maxInt(usize) - 63));
}
test "SP safety: rank fold is ordered, nonfinite-safe, and invalid spans leave output unchanged" {
    const a = [_]f32{ 1e8, std.math.inf(f32), -0.0 };
    const b = [_]f32{ -1e8, -std.math.inf(f32), -0.0 };
    const c = [_]f32{ 1, 0, -0.0 };
    const parts = [_][]const f32{ &a, &b, &c };
    var out: [3]u16 = @splat(0xa5a5);
    try sp.rankFoldBf16(&parts, &out);
    try t.expectEqual(sp.toBf16(1), out[0]);
    try t.expect(std.math.isNan(sp.fromBf16(out[1])));
    try t.expectEqual(@as(u16, 0x8000), out[2]);
    out = @splat(0xa5a5);
    try t.expectError(error.OutOfBounds, sp.rankFoldBf16(&.{a[0..1]}, &out));
    try t.expectError(error.InvalidPlan, sp.rankFoldColGroups(&parts, 1, 3, 0, &out));
    for (out) |v| try t.expectEqual(@as(u16, 0xa5a5), v);
}
test "SP safety: descriptor counts, buffer alias and wrapped epochs refuse before posting" {
    const p = try sp.SpPrefillPlan.init(1, 16, 32, 16, 1, 65536);
    const cl = try fake.Cluster.init(t.allocator, 1, p.windowBytes(), .immediate, null);
    defer cl.deinit();
    var ch = try sp.SpChannel.init(cl.endpoint(0), p, 0);
    var recv: [1][]const u8 = undefined;
    try t.expectError(error.InvalidPlan, ch.allToAllTokens(&.{}, &recv));
    try t.expectEqual(@as(u64, 0), ch.step);
    var local: [16 * 32]u16 = @splat(0);
    var full: [16 * 32]u16 = @splat(0);
    try t.expectError(error.InvalidPlan, ch.allGatherBf16(&local, &full, std.mem.sliceAsBytes(&local)));
    try t.expectEqual(@as(u64, 0), ch.step);
    ch.step = 0xffffffff;
    ch.completed = ch.step;
    try t.expectError(error.TooLarge, ch.allToAllTokens(&.{&.{}}, &recv));
    ch.poisoned = true;
    try t.expectError(error.Poisoned, ch.allToAllTokens(&.{&.{}}, &recv));
    try ch.drain();
    try t.expectEqual(@as(usize, 0), ch.own.len);
}
const rdma = @import("rdma.zig");
const Fault = struct {
    upstream: rdma.Rdma,
    write_fails: bool = false,
    flush_failures: usize = 0,
    flushes: usize = 0,
    fn get(p: *anyopaque) *Fault {
        return @ptrCast(@alignCast(p));
    }
    fn endpoint(f: *Fault) rdma.Rdma {
        return .{ .ptr = f, .vtable = &vt };
    }
    fn rank(p: *anyopaque) u32 {
        return get(p).upstream.rank();
    }
    fn size(p: *anyopaque) u32 {
        return get(p).upstream.size();
    }
    fn window(p: *anyopaque) []align(rdma.page) u8 {
        return get(p).upstream.window();
    }
    fn write(p: *anyopaque, peer: u32, at: usize, bytes: []const u8) rdma.Error!void {
        const f = get(p);
        if (f.write_fails) return error.PeerDown;
        return f.upstream.write(peer, at, bytes);
    }
    fn signal(p: *anyopaque, peer: u32, at: usize, value: u64) rdma.Error!void {
        return get(p).upstream.signal(peer, at, value);
    }
    fn fetch(p: *anyopaque, peer: u32, at: usize, value: u64) rdma.Error!u64 {
        return get(p).upstream.fetchAdd(peer, at, value);
    }
    fn read(p: *anyopaque, peer: u32, at: usize, out: []u8) rdma.Error!void {
        return get(p).upstream.read(peer, at, out);
    }
    fn link(p: *anyopaque, peer: u32) rdma.LinkKind {
        return get(p).upstream.link(peer);
    }
    fn flush(p: *anyopaque) rdma.Error!void {
        const f = get(p);
        f.flushes += 1;
        if (f.flush_failures > 0) {
            f.flush_failures -= 1;
            return error.Timeout;
        }
        return f.upstream.flush();
    }
    const vt: rdma.Rdma.VTable = .{ .rank = rank, .size = size, .window = window, .write = write, .signal = signal, .fetch_add = fetch, .read = read, .flush = flush, .link = link };
};
test "SP safety: post failure poisons the channel, flushes once, and drains before buffer release" {
    const p = try sp.SpPrefillPlan.init(2, 16, 32, 16, 1, 65536);
    const cl = try fake.Cluster.init(t.allocator, 2, p.windowBytes(), .immediate, null);
    defer cl.deinit();
    var f: Fault = .{ .upstream = cl.endpoint(0), .write_fails = true };
    var ch = try sp.SpChannel.init(f.endpoint(), p, 0);
    var recv: [2][]const u8 = undefined;
    try t.expectError(error.PeerDown, ch.allToAllTokens(&.{ &.{}, &.{ 1, 2, 3, 4 } }, &recv));
    try t.expect(ch.poisoned);
    try t.expectEqual(@as(usize, 1), f.flushes);
    try t.expectError(error.Poisoned, ch.allToAllTokens(&.{ &.{}, &.{} }, &recv));
    try ch.drain();
    try t.expectEqual(ch.step, ch.completed);
    try t.expect(ch.poisoned);
}
test "SP safety: peer timeout and repeated drain failure retain permanent refusal until successful quiescence" {
    const p = try sp.SpPrefillPlan.init(2, 16, 32, 16, 1, 65536);
    const cl = try fake.Cluster.init(t.allocator, 2, p.windowBytes(), .immediate, null);
    defer cl.deinit();
    var f: Fault = .{ .upstream = cl.endpoint(0), .flush_failures = 2 };
    var ch = try sp.SpChannel.init(f.endpoint(), p, 0);
    ch.max_spins = 0;
    var recv: [2][]const u8 = undefined;
    const send = [_][]const u8{ &.{ 1, 2 }, &.{ 3, 4 } };
    try t.expectError(error.PeerTimeout, ch.allToAllTokens(&send, &recv));
    try t.expectEqual(@as(usize, 2), ch.own.len);
    try t.expectError(error.Timeout, ch.drain());
    try t.expectEqual(@as(usize, 2), ch.own.len);
    try ch.drain();
    try t.expectEqual(@as(usize, 0), ch.own.len);
    try t.expectEqual(@as(usize, 3), f.flushes);
    try t.expect(ch.poisoned);
}
test "SP safety: planted oversized signal length is rejected before reading a peer slot" {
    const p = try sp.SpPrefillPlan.init(2, 16, 32, 16, 1, 65536);
    const cl = try fake.Cluster.init(t.allocator, 2, p.windowBytes(), .immediate, null);
    defer cl.deinit();
    var ch = try sp.SpChannel.init(cl.endpoint(0), p, 0);
    const at = (p.world + 1) * 8;
    std.mem.writeInt(u64, ch.ep.window()[at..][0..8], (@as(u64, 1) << 32) | @as(u64, p.slotBytes() + 1), .little);
    var recv: [2][]const u8 = undefined;
    try t.expectError(error.Stale, ch.allToAllTokens(&.{ &.{}, &.{} }, &recv));
    try t.expect(ch.poisoned);
    try ch.drain();
}
