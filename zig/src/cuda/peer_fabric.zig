//! Mandatory ordered-pair integrity admission; transport callbacks retain ownership until completion or abort.
const std = @import("std");
pub const bytes: usize = 1 << 20;
pub const seed: u64 = 0x98dba174e2376f05;
pub const max_world: usize = 64;
pub const Route = enum { nccl, ipc, host, link };
pub const Error = error{ PeerFabricTopology, PeerFabricAccess, PeerFabricCopy, PeerFabricMismatch, PeerFabricZeroFill, PeerFabricTimeout, PeerFabricAborted };
pub const Receipt = struct {
    rank: usize,
    world: usize,
    route: Route,
    pairs: usize = 0,
    bytes_per_pair: usize = 0,
    digest: [32]u8 = @splat(0),
};

pub fn pattern(out: []u8, source: usize, destination: usize) void {
    var state = seed ^ (@as(u64, @intCast(source)) << 32) ^ @as(u64, @intCast(destination));
    var at: usize = 0;
    while (at < out.len) {
        state +%= 0x9e3779b97f4a7c15;
        var word = state;
        word = (word ^ (word >> 30)) *% 0xbf58476d1ce4e5b9;
        word = (word ^ (word >> 27)) *% 0x94d049bb133111eb;
        word ^= word >> 31;
        for (0..@min(8, out.len - at)) |i| {
            out[at + i] = @intCast(((word >> @as(u6, @intCast(i * 8))) & 255) % 255 + 1);
        }
        at += @min(8, out.len - at);
    }
}

pub fn compare(expected: []const u8, returned: []const u8) Error![32]u8 {
    if (expected.len != bytes or returned.len != bytes) return error.PeerFabricCopy;
    if (!std.mem.eql(u8, expected, returned)) {
        for (returned) |v| if (v != 0) return error.PeerFabricMismatch;
        return error.PeerFabricZeroFill;
    }
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(returned, &digest, .{});
    return digest;
}

pub fn classify(err: anyerror) Error {
    return switch (err) {
        error.PeerFabricTopology => error.PeerFabricTopology,
        error.PeerFabricAccess => error.PeerFabricAccess,
        error.PeerFabricMismatch => error.PeerFabricMismatch,
        error.PeerFabricZeroFill => error.PeerFabricZeroFill,
        error.PeerFabricTimeout => error.PeerFabricTimeout,
        error.PeerFabricAborted => error.PeerFabricAborted,
        else => error.PeerFabricCopy,
    };
}

pub fn verify(a: std.mem.Allocator, rank: usize, world: usize, route: Route, limit_ms: u64, transport: anytype) !Receipt {
    return verifyInner(a, rank, world, route, limit_ms, transport) catch |err| {
        transport.abort(err);
        return err;
    };
}
fn verifyInner(a: std.mem.Allocator, rank: usize, world: usize, route: Route, limit_ms: u64, transport: anytype) !Receipt {
    if (world == 0 or rank >= world or world > max_world or limit_ms == 0) return error.PeerFabricTopology;
    var receipt: Receipt = .{ .rank = rank, .world = world, .route = route };
    if (world == 1) return receipt;
    transport.topology(rank, world) catch |err| return classify(err);
    const until = std.math.add(u64, transport.now(), limit_ms) catch return error.PeerFabricTimeout;
    const expected = try a.alloc(u8, bytes);
    defer a.free(expected);
    const returned = try a.alloc(u8, bytes);
    defer a.free(returned);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (0..world) |source| for (0..world) |destination| {
        if (source == destination) continue;
        if (transport.now() >= until) return error.PeerFabricTimeout;
        pattern(expected, source, destination);
        @memset(returned, 0);
        transport.roundTrip(source, destination, expected, returned, until) catch |err| return classify(err);
        if (transport.now() >= until) return error.PeerFabricTimeout;
        if (rank == source) {
            const digest = try compare(expected, returned);
            hash.update(&digest);
            receipt.pairs += 1;
        }
    };
    transport.consensus(until) catch |err| return classify(err);
    if (transport.now() >= until) return error.PeerFabricTimeout;
    hash.final(&receipt.digest);
    receipt.bytes_per_pair = bytes;
    return receipt;
}
