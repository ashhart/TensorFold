//! Main's existing frame is the absence contract; every mixed launch mask must refuse before loaded-policy I/O.
const std = @import("std");
const t = std.testing;
const protocol = @import("session_protocol.zig");
const main_identity = [2]i64{ 0x4453563431534553, 3 };
const launch_bit: i64 = 1 << 32;
const Event = struct { send: bool, peer: usize, count: usize, words: [2]i64 = @splat(0) };
const Link = struct {
    rank: u32,
    world: u32,
    flags: [4]bool = @splat(false),
    events: [12]Event = undefined,
    count: usize = 0,
    clocks: usize = 0,
    pub fn protocolNow(l: *Link) u64 {
        l.clocks += 1;
        return 42;
    }
    fn same(l: *Link) bool {
        for (l.flags[0..l.world]) |flag| if (flag != l.flags[0]) return false;
        return true;
    }
    fn note(l: *Link, send: bool, peer: usize, words: []const i64, deadline: u64) !void {
        try t.expectEqual(@as(u64, 42 + 5 * std.time.ns_per_s), deadline);
        if (words.len != 1 and words.len != 2) return error.UnexpectedControlBytes;
        l.events[l.count] = .{ .send = send, .peer = peer, .count = words.len };
        @memcpy(l.events[l.count].words[0..words.len], words);
        l.count += 1;
    }
    pub fn protocolSend(l: *Link, peer: usize, words: []const i64, deadline: u64) !void {
        try l.note(true, peer, words, deadline);
    }
    pub fn protocolRecv(l: *Link, peer: usize, words: []i64, deadline: u64) !void {
        if (words.len == 2) {
            @memcpy(words, &main_identity);
            if (l.flags[peer]) words[1] |= launch_bit;
        } else if (words.len == 1) words[0] = @intFromBool(l.same()) else return error.UnexpectedControlBytes;
        try l.note(false, peer, words, deadline);
    }
};
fn event(l: *Link, index: *usize, send: bool, peer: usize, words: []const i64) !void {
    const got = l.events[index.*];
    try t.expectEqual(send, got.send);
    try t.expectEqual(peer, got.peer);
    try t.expectEqual(words.len, got.count);
    try t.expectEqualSlices(i64, words, got.words[0..got.count]);
    index.* += 1;
}
test "default path: absent GLP preflight sends exactly main messages and uses main deadline" {
    for ([_]u32{ 2, 4 }) |world| for (0..world) |rank| {
        var link: Link = .{ .rank = @intCast(rank), .world = world };
        try protocol.preflight(&link);
        var index: usize = 0;
        if (rank == 0) {
            for (1..world) |peer| {
                try event(&link, &index, true, peer, &main_identity);
                try event(&link, &index, false, peer, &main_identity);
            }
            for (1..world) |peer| try event(&link, &index, true, peer, &.{1});
        } else {
            try event(&link, &index, false, 0, &main_identity);
            try event(&link, &index, true, 0, &main_identity);
            try event(&link, &index, false, 0, &.{1});
        }
        try t.expectEqual(index, link.count);
        try t.expectEqual(@as(usize, 1), link.clocks);
    };
}
test "default path: every rank agrees from its launch flag and mixed masks refuse on every rank" {
    for ([_]u32{ 2, 4 }) |world| {
        const combinations = @as(usize, 1) << @intCast(world);
        for (0..combinations) |mask| for (0..world) |rank| {
            var link: Link = .{ .rank = @intCast(rank), .world = world };
            for (link.flags[0..world], 0..) |*flag, i| flag.* = mask & (@as(usize, 1) << @intCast(i)) != 0;
            const result = if (link.flags[rank]) protocol.preflightGlp(&link) else protocol.preflight(&link);
            if (mask == 0 or mask == combinations - 1) try result else try t.expectError(error.SessionProtocolMismatch, result);
            try t.expectEqual(@as(usize, if (rank == 0) (world - 1) * 3 else 3), link.count);
        };
    }
    var solo: Link = .{ .rank = 0, .world = 1 };
    try protocol.preflight(&solo);
    try protocol.preflightGlp(&solo);
    try t.expectEqual(@as(usize, 0), solo.count);
    try t.expectEqual(@as(usize, 0), solo.clocks);
}
