const std = @import("std");
const p = @import("peer_fabric.zig");
const t = std.testing;
const Fault = enum { healthy, asymmetric, zero, bit, tail, stale, denied, topology, copy, timeout, late, cancelled, consensus };
const Fake = struct {
    rank: usize,
    world: usize,
    fault: Fault = .healthy,
    calls: usize = 0,
    aborts: usize = 0,
    agreements: usize = 0,
    tick: u64 = 1,
    seen: [4][4]bool = @splat(@splat(false)),
    pub fn now(f: *Fake) u64 {
        return f.tick;
    }
    pub fn topology(f: *Fake, rank: usize, world: usize) !void {
        try t.expectEqual(f.rank, rank);
        try t.expectEqual(f.world, world);
        if (f.fault == .topology) return error.PeerFabricTopology;
        if (f.fault == .denied) return error.PeerFabricAccess;
    }
    pub fn roundTrip(f: *Fake, source: usize, destination: usize, expected: []const u8, returned: []u8, _: u64) !void {
        f.calls += 1;
        f.seen[source][destination] = true;
        if (f.fault == .copy) return error.DriverCopyFailure;
        if (f.fault == .timeout) return error.PeerFabricTimeout;
        if (f.fault == .cancelled) return error.PeerFabricAborted;
        if (f.fault == .late) f.tick = 1001;
        if (source != f.rank) return;
        @memcpy(returned, expected);
        switch (f.fault) {
            .asymmetric => if (source == 1 and destination == 0) {
                @memset(returned, 0);
            },
            .zero => @memset(returned, 0),
            .bit => returned[p.bytes / 2] ^= 1,
            .tail => returned[p.bytes - 1] ^= 1,
            .stale => p.pattern(returned, destination, source),
            else => {},
        }
    }
    pub fn consensus(f: *Fake, _: u64) !void {
        f.agreements += 1;
        if (f.fault == .consensus or (f.fault == .asymmetric and f.rank == 0)) return error.PeerFabricAborted;
    }
    pub fn abort(f: *Fake, _: anyerror) void {
        f.aborts += 1;
    }
};

test "peer fabric: healthy two and four rank full meshes certify every ordered pair" {
    for ([_]usize{ 2, 4 }) |world| for (0..world) |rank| {
        var f: Fake = .{ .rank = rank, .world = world };
        const receipt = try p.verify(t.allocator, rank, world, .nccl, 1000, &f);
        try t.expectEqual(world - 1, receipt.pairs);
        try t.expectEqual(p.bytes, receipt.bytes_per_pair);
        try t.expectEqual(world * (world - 1), f.calls);
        try t.expectEqual(@as(usize, 1), f.agreements);
        try t.expectEqual(@as(usize, 0), f.aborts);
        for (0..world) |source| for (0..world) |destination| try t.expectEqual(source != destination, f.seen[source][destination]);
    };
}

test "peer fabric: single rank performs no allocations, copies or consensus" {
    var f: Fake = .{ .rank = 0, .world = 1, .fault = .copy };
    const receipt = try p.verify(std.testing.failing_allocator, 0, 1, .nccl, 1000, &f);
    try t.expectEqual(@as(usize, 0), receipt.pairs);
    try t.expectEqual(@as(usize, 0), f.calls);
    try t.expectEqual(@as(usize, 0), f.agreements);
}

test "peer fabric: distinct ordered-pair patterns have no zero bytes and replay exactly" {
    const a = try t.allocator.alloc(u8, p.bytes);
    defer t.allocator.free(a);
    const b = try t.allocator.alloc(u8, p.bytes);
    defer t.allocator.free(b);
    var hashes: [12][32]u8 = undefined;
    var count: usize = 0;
    for (0..4) |source| for (0..4) |destination| {
        if (source == destination) continue;
        p.pattern(a, source, destination);
        p.pattern(b, source, destination);
        try t.expectEqualSlices(u8, a, b);
        for (a) |byte| try t.expect(byte != 0);
        const digest = try p.compare(a, b);
        for (hashes[0..count]) |old| try t.expect(!std.mem.eql(u8, &old, &digest));
        hashes[count] = digest;
        count += 1;
    };
}

test "peer fabric: asymmetric one-way break is caught on its origin" {
    var healthy: Fake = .{ .rank = 0, .world = 2, .fault = .asymmetric };
    try t.expectError(error.PeerFabricAborted, p.verify(t.allocator, 0, 2, .nccl, 1000, &healthy));
    var broken: Fake = .{ .rank = 1, .world = 2, .fault = .asymmetric };
    try t.expectError(error.PeerFabricZeroFill, p.verify(t.allocator, 1, 2, .nccl, 1000, &broken));
    try t.expectEqual(@as(usize, 1), broken.aborts);
}

fn refuse(fault: Fault, expected: anyerror) !void {
    var f: Fake = .{ .rank = 0, .world = 4, .fault = fault };
    try t.expectError(expected, p.verify(t.allocator, 0, 4, .ipc, 1000, &f));
    try t.expectEqual(@as(usize, 1), f.aborts);
    if (fault == .denied or fault == .topology) try t.expectEqual(@as(usize, 0), f.calls) else try t.expect(f.calls > 0);
}

test "peer fabric: silent zero fill never passes a successful transport status" {
    try refuse(.zero, error.PeerFabricZeroFill);
}
test "peer fabric: planted single-bit corruption is detected" {
    try refuse(.bit, error.PeerFabricMismatch);
}
test "peer fabric: last-byte corruption proves the full MiB is checked" {
    try refuse(.tail, error.PeerFabricMismatch);
}
test "peer fabric: stale reverse-pair payload fails its seeded identity" {
    try refuse(.stale, error.PeerFabricMismatch);
}
test "peer fabric: denied peer access refuses before copying" {
    try refuse(.denied, error.PeerFabricAccess);
}
test "peer fabric: partial topology refuses before copying" {
    try refuse(.topology, error.PeerFabricTopology);
}
test "peer fabric: driver copy failure aborts admission" {
    try refuse(.copy, error.PeerFabricCopy);
}
test "peer fabric: timeout aborts admission" {
    try refuse(.timeout, error.PeerFabricTimeout);
}
test "peer fabric: planted successful-but-late completion is refused" {
    try refuse(.late, error.PeerFabricTimeout);
}
test "peer fabric: cancelled transport aborts admission" {
    try refuse(.cancelled, error.PeerFabricAborted);
}
test "peer fabric: remote failure at final consensus refuses a locally healthy rank" {
    try refuse(.consensus, error.PeerFabricAborted);
}
