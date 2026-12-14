//! A ring of four ranks with no opposite links: each rank's two neighbour communicators, split from the world's.
const std = @import("std");
const sys = @import("sys");
const nccl = @import("nccl.zig");
const driver = @import("driver.zig");
const stream_ = @import("stream.zig");
const memory = @import("memory.zig");

/// The link to the previous rank (this rank receives there, its rank 1) and to the next (it sends, its rank 0).
pub const Links = struct {
    prev: nccl.Comm,
    next: nccl.Comm,
};

/// Split `call` for `rank` of four: links (0,1) and (2,3), then (1,2) and (3,0); each link's sender is key 0.
pub fn plan(rank: usize, call: usize) struct { color: c_int, key: c_int, next: bool } {
    const next = (rank % 2 == 0) == (call == 0);
    const color = (if (call == 0) rank else (rank + 1) % 4) / 2;
    return .{ .color = @intCast(color), .key = if (next) 0 else 1, .next = next };
}

/// A rank's links before the vote: none named, named files that fit, or a text or files this rank can't use.
pub const Local = enum(u8) { none = 0, fit = 1, unfit = 2 };

/// One rank's side of the vote; it copies its paths and NCCL_GRAPH_FILE only when it names fitting graphs.
pub const Side = struct {
    paths: [2][512]u8 = undefined,
    named: [2][:0]const u8 = undefined,
    saved: [512]u8 = undefined,
    was: ?[:0]const u8 = null,
    mine: u8 = 0,
    too_long: bool = false,

    /// `env` is NCCL_GRAPH_FILE as this rank has it; a copy that doesn't fit 512 bytes is this rank's vote of 2.
    pub fn init(s: *Side, graphs: ?[2][]const u8, local: Local, env: ?[]const u8) void {
        s.* = .{ .mine = @backingInt(local) };
        if (local != .fit) return;
        const g = graphs orelse {
            s.mine = @backingInt(Local.unfit);
            return;
        };
        for (g, &s.paths, &s.named) |path, *buf, *z| {
            z.* = std.fmt.bufPrintSentinel(buf, "{s}", .{path}, 0) catch {
                s.too_long = true;
                continue;
            };
        }
        if (env) |v| s.was = std.fmt.bufPrintSentinel(&s.saved, "{s}", .{v}, 0) catch blk: {
            s.too_long = true;
            break :blk null;
        };
        if (s.too_long) s.mine = @backingInt(Local.unfit);
    }

    /// The vote's outcome on this rank: every rank refuses together, this one naming its own too-long path.
    pub fn verdict(s: *const Side, votes: []const u8) !bool {
        const all = tally(votes);
        if (s.too_long) return error.GraphPathTooLong;
        return all;
    }
};

/// Every rank of four calls it, after one vote: null when none names graphs, a refusal on every rank when any refuses.
pub fn open(lib: *const nccl.Library, d: *const driver.Driver, comm: nccl.Comm, rank: usize, world: usize, graphs: ?[2][]const u8, local: Local) !?Links {
    if (world != 4 or rank >= world) return error.BadWorld;
    var side: Side = .{};
    side.init(graphs, local, sys.getenv("NCCL_GRAPH_FILE"));
    const votes = try vote(lib, d, comm, rank, side.mine);
    if (!try side.verdict(&votes)) return null;
    var out: Links = .{ .prev = null, .next = null };
    errdefer close(lib, &out);
    defer _ = if (side.was) |v| sys.env.setenv("NCCL_GRAPH_FILE", v, 1) else sys.env.unsetenv("NCCL_GRAPH_FILE");
    for (0..2) |call| {
        const p = plan(rank, call);
        // the split's own topology search reads it: this link's two NICs, not the world's ring
        _ = sys.env.setenv("NCCL_GRAPH_FILE", side.named[@intFromBool(p.next)], 1);
        var child: nccl.Comm = null;
        try lib.check(lib.api.ncclCommSplit(comm, p.color, p.key, &child, null), "ncclCommSplit");
        if (p.next) out.next = child else out.prev = child;
    }
    return out;
}

/// Each rank's byte over `comm` (Local: 0 none, 1 fit, 2 unfit), the same four on every rank.
fn vote(lib: *const nccl.Library, d: *const driver.Driver, comm: nccl.Comm, rank: usize, mine: u8) ![4]u8 {
    var s = try stream_.Stream.init(d, false);
    defer s.deinit();
    var dev = try memory.DeviceBuffer.alloc(d, 4);
    defer dev.free();
    try dev.uploadAsync(rank, &.{mine}, s.handle);
    try lib.check(lib.api.ncclAllGather(dev.ptr + rank, dev.ptr, 1, .u8, comm, s.handle), "ncclAllGather");
    try s.synchronize();
    var all: [4]u8 = undefined;
    try dev.download(0, &all);
    return all;
}

/// The votes' verdict, alike on every rank: open the links (true), none named (false), or a refusal.
pub fn tally(votes: []const u8) error{ LinkGraphsUnfit, LinkGraphsDiffer }!bool {
    var named: usize = 0;
    for (votes) |v| {
        if (v == 2) return error.LinkGraphsUnfit;
        named += @intFromBool(v != 0);
    }
    if (named == 0) return false;
    return if (named == votes.len) true else error.LinkGraphsDiffer;
}

pub fn close(lib: *const nccl.Library, l: *Links) void {
    if (l.next != null) _ = lib.api.ncclCommDestroy(l.next);
    if (l.prev != null) _ = lib.api.ncclCommDestroy(l.prev);
    l.* = .{ .prev = null, .next = null };
}

pub fn abort(lib: *const nccl.Library, l: *const Links) void {
    if (l.next != null) _ = lib.api.ncclCommAbort(l.next);
    if (l.prev != null) _ = lib.api.ncclCommAbort(l.prev);
}

test "four ranks' two splits pair every link once, its sender key 0, each rank's next and prev link once each" {
    var seen: [4][2]bool = @splat(.{ false, false });
    for (0..2) |call| {
        var members: [2][2]usize = undefined;
        var count: [2]usize = .{ 0, 0 };
        for (0..4) |r| {
            const p = plan(r, call);
            const c: usize = @intCast(p.color);
            try std.testing.expect(c < 2 and count[c] < 2);
            members[c][@intCast(p.key)] = r;
            count[c] += 1;
            try std.testing.expect(!seen[r][@intFromBool(p.next)]);
            seen[r][@intFromBool(p.next)] = true;
        }
        for (members, count) |m, n| {
            try std.testing.expectEqual(@as(usize, 2), n);
            try std.testing.expectEqual((m[0] + 1) % 4, m[1]); // key 0 sends to key 1, the next rank along the ring
        }
    }
    for (seen) |s| try std.testing.expect(s[0] and s[1]);
}
