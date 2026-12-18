//! Multi-rank (TP=2 and TP=4) control-channel handshake, fan-out broadcast, and ack helpers.

const std = @import("std");
const wire = @import("cuda_rank_wire.zig");

/// Exchanges identical `Identity` structs between leader rank 0 and every follower rank 1..world-1.
pub fn exchangeHello(
    comptime Identity: type,
    peers: wire.Peers,
    world: usize,
    rank: usize,
    mine: Identity,
    until: u64,
) !void {
    const hello: wire.Header = .{ .kind = .hello, .arg = rank, .bytes = @sizeOf(Identity) };
    if (rank == 0) {
        for (peers.slice(), 0..) |link, idx| {
            const peer_rank = idx + 1;
            var peer: Identity = undefined;
            try link.sendHeader(hello, until);
            try link.send(std.mem.asBytes(&mine), until);
            const h = try link.receiveHeader(until);
            if (h.kind != .hello or h.sequence != 0 or h.arg != peer_rank or
                h.bytes != @sizeOf(Identity) or h.flags != 0 or h.object != 0)
            {
                return error.RankIdentity;
            }
            try link.receive(std.mem.asBytes(&peer), until);
            if (!std.mem.eql(u8, std.mem.asBytes(&mine), std.mem.asBytes(&peer))) return error.RankIdentity;
        }
        return;
    }
    _ = world;
    const link = peers.leader();
    var peer: Identity = undefined;
    const h = try link.receiveHeader(until);
    if (h.kind != .hello or h.sequence != 0 or h.arg != 0 or
        h.bytes != @sizeOf(Identity) or h.flags != 0 or h.object != 0)
    {
        return error.RankIdentity;
    }
    try link.receive(std.mem.asBytes(&peer), until);
    try link.sendHeader(hello, until);
    try link.send(std.mem.asBytes(&mine), until);
    if (!std.mem.eql(u8, std.mem.asBytes(&mine), std.mem.asBytes(&peer))) return error.RankIdentity;
}

/// Computes the global minimum `room` across leader rank 0 and all follower ranks.
pub fn exchangeRoom(links: []const wire.Link, world: usize, rank: usize, local: u64, until: u64) !u64 {
    const mine: wire.Header = .{ .kind = .ready, .arg = local };
    if (rank == 0) {
        var lowest = local;
        for (links) |link| {
            try link.sendHeader(mine, until);
            const peer = try link.receiveHeader(until);
            if (peer.kind != .ready or peer.sequence != 0 or peer.object != 0 or
                peer.bytes != 0 or peer.flags != 0)
            {
                return error.BadRankFrame;
            }
            lowest = @min(lowest, peer.arg);
        }
        if (world > 2) {
            const agreed: wire.Header = .{ .kind = .ready, .arg = lowest };
            for (links) |link| try link.sendHeader(agreed, until);
        }
        return lowest;
    }
    const link = links[0];
    const h = try link.receiveHeader(until);
    try link.sendHeader(mine, until);
    if (h.kind != .ready or h.sequence != 0 or h.object != 0 or h.bytes != 0 or h.flags != 0) {
        return error.BadRankFrame;
    }
    if (world > 2) {
        const agreed = try link.receiveHeader(until);
        if (agreed.kind != .ready or agreed.sequence != 0 or agreed.object != 0 or
            agreed.bytes != 0 or agreed.flags != 0)
        {
            return error.BadRankFrame;
        }
        return agreed.arg;
    }
    return @min(local, h.arg);
}

/// Sends one command header and payload from leader rank 0 to every follower rank.
pub fn sendCommand(links: []const wire.Link, h: wire.Header, payload: []const u8, until: u64) !void {
    for (links) |link| {
        try link.sendHeader(h, until);
        try link.send(payload, until);
    }
}

/// Waits for matching acks from every follower rank; surfaces OOM or remote errors cleanly.
pub fn receiveAcks(links: []const wire.Link, sent: wire.Header, until: u64) !void {
    var first_err: ?anyerror = null;
    for (links) |link| {
        const h = try link.receiveHeader(until);
        if (h.kind != .ack or h.sequence != sent.sequence or h.object != sent.object or
            h.bytes != 0 or h.arg != 0)
        {
            return error.BadRankFrame;
        }
        if (h.flags == 1 and first_err == null) {
            first_err = error.OutOfDeviceMemory;
        } else if (h.flags != 0 and first_err == null) {
            first_err = error.RemoteRank;
        }
    }
    if (first_err) |e| return e;
}
