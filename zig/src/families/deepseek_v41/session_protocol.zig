//! Host control-channel preflight: every rank accepts the same session protocol before model boot plans.
const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const tp = @import("tp");

/// 7: TP=2 boot exchanges execution witness peer facts over PlanLink when rank 0 enables --execution-witness.
pub const identity = [2]i64{ 0x4453563431534553, 7 };
const timeout_ns = 5 * std.time.ns_per_s;

pub fn preflight(plan: *tp.planlink.PlanLink) !void {
    try agree(plan, identity);
}

/// Named refusal when a rank's DSpark drafts setting disagrees with rank 0.
pub fn draftsRefusal(buf: []u8, rank: usize, own: bool, leader: bool) []const u8 {
    return std.fmt.bufPrint(buf, "boot: rank {d} has drafts={s}, but rank 0 has drafts={s}; pass matching --no-drafts or TF_DSV41_DRAFTS on every rank", .{ rank, if (own) "on" else "off", if (leader) "on" else "off" }) catch buf;
}

fn refuseDrafts(rank: usize, own: bool, leader: bool) void {
    var buf: [256]u8 = undefined;
    if (!quiet) std.log.scoped(.dsv41).err("{s}", .{draftsRefusal(&buf, rank, own, leader)});
}

/// Every rank must agree on DSpark drafts before pack open and weight allocation.
pub fn agreeDrafts(plan: *tp.planlink.PlanLink, drafts: bool) !void {
    if (plan.world == 0 or plan.rank >= plan.world or plan.world > tp.planlink.max_ranks)
        return error.BadSessionProtocolRank;
    if (plan.world == 1) return;
    const deadline = tp.sock.nowNs() + timeout_ns;
    const mine = [_]i64{@intFromBool(drafts)};
    var peer: [1]i64 = undefined;
    if (plan.rank == 0) {
        var ok = true;
        for (1..plan.world) |rank| {
            try send(plan, rank, &mine, deadline);
            try recv(plan, rank, &peer, deadline);
            if (peer[0] != mine[0]) {
                refuseDrafts(rank, peer[0] != 0, drafts);
                ok = false;
            }
        }
        const verdict = [_]i64{@intFromBool(ok)};
        for (1..plan.world) |rank| try send(plan, rank, &verdict, deadline);
        if (!ok) return error.SessionDraftsMismatch;
    } else {
        try recv(plan, 0, &peer, deadline);
        try send(plan, 0, &mine, deadline);
        var verdict: [1]i64 = undefined;
        try recv(plan, 0, &verdict, deadline);
        if (mine[0] != peer[0]) refuseDrafts(plan.rank, drafts, peer[0] != 0);
        if (verdict[0] != 1 or mine[0] != peer[0]) return error.SessionDraftsMismatch;
    }
}

fn send(plan: *tp.planlink.PlanLink, peer: usize, words: []const i64, deadline: u64) !void {
    try tp.sock.sendBefore(plan.fds[peer], std.mem.sliceAsBytes(words), deadline);
}

fn recv(plan: *tp.planlink.PlanLink, peer: usize, words: []i64, deadline: u64) !void {
    try tp.sock.recvExact(plan.fds[peer], std.mem.sliceAsBytes(words), deadline);
}

fn agree(plan: *tp.planlink.PlanLink, mine: [2]i64) !void {
    if (plan.world == 0 or plan.rank >= plan.world or plan.world > tp.planlink.max_ranks)
        return error.BadSessionProtocolRank;
    if (plan.world == 1) return;
    const deadline = tp.sock.nowNs() + timeout_ns;
    var peer: [2]i64 = undefined;
    if (plan.rank == 0) {
        var ok = true;
        for (1..plan.world) |rank| {
            try send(plan, rank, &mine, deadline);
            try recv(plan, rank, &peer, deadline);
            ok = ok and std.mem.eql(i64, &mine, &peer);
        }
        const verdict = [_]i64{@intFromBool(ok)};
        for (1..plan.world) |rank| try send(plan, rank, &verdict, deadline);
        if (!ok) return error.SessionProtocolMismatch;
    } else {
        try recv(plan, 0, &peer, deadline);
        try send(plan, 0, &mine, deadline);
        var verdict: [1]i64 = undefined;
        try recv(plan, 0, &verdict, deadline);
        if (verdict[0] != 1 or !std.mem.eql(i64, &mine, &peer)) return error.SessionProtocolMismatch;
    }
}

fn run(plan: *tp.planlink.PlanLink, mine: [2]i64, result: *?anyerror) void {
    agree(plan, mine) catch |err| {
        result.* = err;
    };
}

fn runDrafts(plan: *tp.planlink.PlanLink, drafts: bool, result: *?anyerror) void {
    agreeDrafts(plan, drafts) catch |err| {
        result.* = err;
    };
}

test "session protocol: real host plan sockets accept identical ranks and both refuse either changed identity" {
    const t = std.testing;
    for (0..3) |scenario| {
        const listener = try tp.bootstrap.testListener();
        defer tp.sock.close(listener.fd);
        const deadline = tp.sock.nowNs() + timeout_ns;
        const follower_fd = try tp.sock.connect("localhost", listener.port, deadline);
        const root_fd = try tp.sock.accept(listener.fd, deadline);
        var root_fds: [tp.planlink.max_ranks]tp.sock.Fd = @splat(-1);
        var follower_fds = root_fds;
        root_fds[1] = root_fd;
        follower_fds[0] = follower_fd;
        var root = tp.planlink.PlanLink.init(0, 2, root_fds);
        defer root.close();
        var follower = tp.planlink.PlanLink.init(1, 2, follower_fds);
        defer follower.close();
        var root_identity = identity;
        var follower_identity = identity;
        if (scenario == 1) root_identity[1] += 1;
        if (scenario == 2) follower_identity[0] ^= 1;
        var result: [2]?anyerror = .{ null, null };
        const thread = try std.Thread.spawn(.{}, run, .{ &follower, follower_identity, &result[1] });
        run(&root, root_identity, &result[0]);
        thread.join();
        const expected: ?anyerror = if (scenario == 0) null else error.SessionProtocolMismatch;
        for (result) |err| try t.expectEqual(expected, err);
        if (scenario == 0) {
            try root.send(&.{99});
            var next: [1]i64 = undefined;
            try t.expectEqualSlices(i64, &.{99}, try follower.recv(&next));
        }
    }
}

test "session protocol: solo uses no sockets and invalid ranks fail before control I/O" {
    var plan = tp.planlink.PlanLink.init(0, 1, @splat(-1));
    try preflight(&plan);
    try agreeDrafts(&plan, true);
    try agreeDrafts(&plan, false);
    plan.world = 0;
    try std.testing.expectError(error.BadSessionProtocolRank, preflight(&plan));
    try std.testing.expectError(error.BadSessionProtocolRank, agreeDrafts(&plan, true));
    plan.world = 2;
    plan.rank = 2;
    try std.testing.expectError(error.BadSessionProtocolRank, preflight(&plan));
    try std.testing.expectError(error.BadSessionProtocolRank, agreeDrafts(&plan, false));
}

test "session protocol: drafts agreement accepts matching ranks and refuses mismatch on both" {
    const t = std.testing;
    const cases = [_]struct { root: bool, follower: bool }{
        .{ .root = true, .follower = true },
        .{ .root = false, .follower = false },
        .{ .root = false, .follower = true },
        .{ .root = true, .follower = false },
    };
    for (cases) |c| {
        const listener = try tp.bootstrap.testListener();
        defer tp.sock.close(listener.fd);
        const deadline = tp.sock.nowNs() + timeout_ns;
        const follower_fd = try tp.sock.connect("localhost", listener.port, deadline);
        const root_fd = try tp.sock.accept(listener.fd, deadline);
        var root_fds: [tp.planlink.max_ranks]tp.sock.Fd = @splat(-1);
        var follower_fds = root_fds;
        root_fds[1] = root_fd;
        follower_fds[0] = follower_fd;
        var root = tp.planlink.PlanLink.init(0, 2, root_fds);
        defer root.close();
        var follower = tp.planlink.PlanLink.init(1, 2, follower_fds);
        defer follower.close();
        var result: [2]?anyerror = .{ null, null };
        const thread = try std.Thread.spawn(.{}, runDrafts, .{ &follower, c.follower, &result[1] });
        runDrafts(&root, c.root, &result[0]);
        thread.join();
        const expected: ?anyerror = if (c.root == c.follower) null else error.SessionDraftsMismatch;
        for (result) |err| try t.expectEqual(expected, err);
        if (c.root == c.follower) {
            try root.send(&.{99});
            var next: [1]i64 = undefined;
            try t.expectEqualSlices(i64, &.{99}, try follower.recv(&next));
        }
    }
}

test "session protocol: drafts agreement refuses all 3 ranks when only rank 2 disagrees" {
    const t = std.testing;
    const listener = try tp.bootstrap.testListener();
    defer tp.sock.close(listener.fd);
    const deadline = tp.sock.nowNs() + timeout_ns;
    var root_fds: [tp.planlink.max_ranks]tp.sock.Fd = @splat(-1);
    var f1_fds = root_fds;
    var f2_fds = root_fds;
    f1_fds[0] = try tp.sock.connect("localhost", listener.port, deadline);
    root_fds[1] = try tp.sock.accept(listener.fd, deadline);
    f2_fds[0] = try tp.sock.connect("localhost", listener.port, deadline);
    root_fds[2] = try tp.sock.accept(listener.fd, deadline);
    var root = tp.planlink.PlanLink.init(0, 3, root_fds);
    defer root.close();
    var f1 = tp.planlink.PlanLink.init(1, 3, f1_fds);
    defer f1.close();
    var f2 = tp.planlink.PlanLink.init(2, 3, f2_fds);
    defer f2.close();
    var result: [3]?anyerror = .{ null, null, null };
    const t1 = try std.Thread.spawn(.{}, runDrafts, .{ &f1, false, &result[1] });
    const t2 = try std.Thread.spawn(.{}, runDrafts, .{ &f2, true, &result[2] });
    runDrafts(&root, false, &result[0]);
    t1.join();
    t2.join();
    for (result) |err| try t.expectEqual(@as(?anyerror, error.SessionDraftsMismatch), err);
}

test "session protocol: drafts refusal names rank, both sides and flags; cuda_model agrees before pack open" {
    const t = std.testing;
    var buf: [256]u8 = undefined;
    try t.expectEqualStrings(
        "boot: rank 1 has drafts=on, but rank 0 has drafts=off; pass matching --no-drafts or TF_DSV41_DRAFTS on every rank",
        draftsRefusal(&buf, 1, true, false),
    );
    try t.expectEqualStrings(
        "boot: rank 2 has drafts=off, but rank 0 has drafts=on; pass matching --no-drafts or TF_DSV41_DRAFTS on every rank",
        draftsRefusal(&buf, 2, false, true),
    );
    const src = @embedFile("cuda_model.zig");
    const pre = std.mem.indexOf(u8, src, "@import(\"session_protocol.zig\").preflight(&m.session.plan)") orelse return error.TestUnexpectedResult;
    const bud = std.mem.indexOf(u8, src, "@import(\"session_budget.zig\").agree(&m.session.plan") orelse return error.TestUnexpectedResult;
    const dr = std.mem.indexOf(u8, src, "@import(\"session_protocol.zig\").agreeDrafts(&m.session.plan, o.drafts)") orelse return error.TestUnexpectedResult;
    const pack = std.mem.indexOf(u8, src, "Pack.open(") orelse return error.TestUnexpectedResult;
    const dspark = std.mem.indexOf(u8, src, "dspark_emit.blocks(") orelse return error.TestUnexpectedResult;
    try t.expect(pre < bud and bud < dr and dr < pack and pack < dspark);
}
