//! Host tests for two-host TP=2 DeepSeek-V4.1 CUDA execution witness (Slice 3 of #10687).
const std = @import("std");
const api = @import("engine_api");
const tp = @import("tp");
const witness = @import("cuda_witness.zig");
const peers = @import("cuda_witness_peers.zig");
const t = std.testing;

fn validPair() [2]peers.Peer {
    return .{
        .{
            .binary = @splat(0x11),
            .kernels = @splat(0x22),
            .weights = @splat(0x33),
            .engram = @splat(0x40),
            .boot = @splat(0xA0),
            .device = @splat(0xD0),
            .capability = 121,
            .driver = 13000,
            .sms = 48,
            .prepared = 0,
        },
        .{
            .binary = @splat(0x11),
            .kernels = @splat(0x22),
            .weights = @splat(0x33),
            .engram = @splat(0x41), // rank 1 holds its own r1of2 Engram shard
            .boot = @splat(0xB1), // rank 1 lives on a second host with its own boot id
            .device = @splat(0xD1),
            .capability = 121,
            .driver = 13000,
            .sms = 48,
            .prepared = 0,
        },
    };
}

test "DeepSeek TP=2 witness: agree admits two hosts on an authenticated link and fails closed on every mismatch" {
    const base = validPair();
    const d0 = peers.agree(&base, true) orelse return error.TestUnexpectedResult;

    // Unauthenticated link (no --rank-secret) MUST fail closed.
    try t.expectEqual(@as(?[32]u8, null), peers.agree(&base, false));
    try t.expectEqual(@as(?[32]u8, null), peers.agree(base[0..1], true));

    // Binary, kernels, or weights mismatch across ranks MUST fail closed.
    inline for (.{ "binary", "kernels", "weights" }) |f| {
        var bad = base;
        @field(bad[1], f)[0] ^= 0xff;
        try t.expectEqual(@as(?[32]u8, null), peers.agree(&bad, true));
    }

    // Any missing (all-zero) required digest on either rank MUST fail closed.
    inline for (.{ "binary", "kernels", "weights", "engram", "boot", "device" }) |f| {
        var z0 = base;
        @field(z0[0], f) = @splat(0);
        try t.expectEqual(@as(?[32]u8, null), peers.agree(&z0, true));
        var z1 = base;
        @field(z1[1], f) = @splat(0);
        try t.expectEqual(@as(?[32]u8, null), peers.agree(&z1, true));
    }

    // Distinct host boot id, rank 1 Engram shard, or GPU facts each move the folded engine digest.
    var moved = base;
    moved[1].boot[0] ^= 1;
    try t.expect(!std.mem.eql(u8, &d0, &(peers.agree(&moved, true) orelse return error.TestUnexpectedResult)));
    moved = base;
    moved[1].engram[0] ^= 1;
    try t.expect(!std.mem.eql(u8, &d0, &(peers.agree(&moved, true) orelse return error.TestUnexpectedResult)));
    moved = base;
    moved[1].driver += 1;
    try t.expect(!std.mem.eql(u8, &d0, &(peers.agree(&moved, true) orelse return error.TestUnexpectedResult)));
}

test "DeepSeek TP=2 witness: in-process auth/seal gate and checkpoint-free prepared exclusion" {
    try t.expect(peers.shouldExchange(true, true, true));
    try t.expect(!peers.shouldExchange(false, true, true));
    try t.expect(!peers.shouldExchange(true, false, true));
    try t.expect(!peers.shouldExchange(true, true, false));
    try t.expect(!peers.shouldExchange(true, false, false));

    try t.expect(peers.shouldFollow(1, true, true));
    try t.expect(!peers.shouldFollow(0, true, true));
    try t.expect(!peers.shouldFollow(1, false, true));
    try t.expect(!peers.shouldFollow(1, true, false));
    try t.expect(!peers.shouldFollow(1, false, false));

    const base = validPair();
    const ok = peers.evaluate(&base, true) orelse return error.TestUnexpectedResult;
    try t.expect(ok == .agreed);

    // Checkpoint-free prepared follower (weights digest zero) preserves .prepared_excluded on authenticated link.
    var prep_follower = base;
    prep_follower[1].prepared = 1;
    prep_follower[1].weights = @splat(0);
    const pf = peers.evaluate(&prep_follower, true) orelse return error.TestUnexpectedResult;
    try t.expectEqual(peers.Outcome.prepared_excluded, pf);
    // Unauthenticated prepared follower still fails closed to null (unsupported_path).
    try t.expectEqual(@as(?peers.Outcome, null), peers.evaluate(&prep_follower, false));
    // Prepared follower with mismatched binary or kernels still fails closed to null.
    var prep_bad_bin = prep_follower;
    prep_bad_bin[1].binary[0] ^= 1;
    try t.expectEqual(@as(?peers.Outcome, null), peers.evaluate(&prep_bad_bin, true));
    var prep_bad_kern = prep_follower;
    prep_bad_kern[1].kernels[0] ^= 1;
    try t.expectEqual(@as(?peers.Outcome, null), peers.evaluate(&prep_bad_kern, true));

    // Non-prepared follower with zero weights still fails closed to null.
    var nonprep_zero = base;
    nonprep_zero[1].weights = @splat(0);
    try t.expectEqual(@as(?peers.Outcome, null), peers.evaluate(&nonprep_zero, true));
}

test "DeepSeek TP=2 witness: PlanLink exchange blocks unkeyed/unsealed facts and preserves prepared exclusion" {
    const Want = enum { none, agreed, prepared_excluded };
    const Case = struct {
        witness_on: bool,
        auth: bool,
        sealed: bool,
        tamper_weights: bool,
        follower_prepared: bool,
        follower_zero_weights: bool,
        want: Want,
        want_builds: usize,
    };
    const cases = [_]Case{
        .{ .witness_on = false, .auth = true, .sealed = true, .tamper_weights = false, .follower_prepared = false, .follower_zero_weights = false, .want = .none, .want_builds = 0 },
        .{ .witness_on = true, .auth = true, .sealed = true, .tamper_weights = false, .follower_prepared = false, .follower_zero_weights = false, .want = .agreed, .want_builds = 1 },
        .{ .witness_on = true, .auth = true, .sealed = true, .tamper_weights = false, .follower_prepared = true, .follower_zero_weights = true, .want = .prepared_excluded, .want_builds = 1 },
        .{ .witness_on = true, .auth = false, .sealed = false, .tamper_weights = false, .follower_prepared = false, .follower_zero_weights = false, .want = .none, .want_builds = 0 },
        .{ .witness_on = true, .auth = true, .sealed = false, .tamper_weights = false, .follower_prepared = false, .follower_zero_weights = false, .want = .none, .want_builds = 0 },
        .{ .witness_on = true, .auth = false, .sealed = true, .tamper_weights = false, .follower_prepared = false, .follower_zero_weights = false, .want = .none, .want_builds = 0 },
        .{ .witness_on = true, .auth = true, .sealed = true, .tamper_weights = true, .follower_prepared = false, .follower_zero_weights = false, .want = .none, .want_builds = 1 },
    };
    const C = struct { p: peers.Peer, builds: *usize };
    const Runner = struct {
        fn build(c: C) peers.Peer {
            c.builds.* += 1;
            return c.p;
        }
        fn follow(link: *tp.planlink.PlanLink, auth: bool, p: peers.Peer, builds: *usize, out_err: *?anyerror) void {
            _ = peers.exchange(link, false, auth, C{ .p = p, .builds = builds }, build) catch |e| {
                out_err.* = e;
            };
        }
    };
    const session_key: [32]u8 = @splat(0x42);
    for (cases) |c| {
        const listener = try tp.bootstrap.testListener();
        defer tp.sock.close(listener.fd);
        const deadline = tp.sock.nowNs() + 5 * std.time.ns_per_s;
        var root_fds: [tp.planlink.max_ranks]tp.sock.Fd = @splat(-1);
        var f_fds = root_fds;
        f_fds[0] = try tp.sock.connect("localhost", listener.port, deadline);
        root_fds[1] = try tp.sock.accept(listener.fd, deadline);
        if (c.sealed) {
            try tp.sock.seal(f_fds[0], &session_key, true);
            try tp.sock.seal(root_fds[1], &session_key, false);
        }
        var root = tp.planlink.PlanLink.init(0, 2, root_fds);
        defer root.close();
        var follower = tp.planlink.PlanLink.init(1, 2, f_fds);
        defer follower.close();
        var pair = validPair();
        if (c.tamper_weights) pair[1].weights[0] ^= 0x01;
        if (c.follower_prepared) pair[1].prepared = 1;
        if (c.follower_zero_weights) pair[1].weights = @splat(0);
        var root_builds: usize = 0;
        var follower_builds: usize = 0;
        var ferr: ?anyerror = null;
        const th = try std.Thread.spawn(.{}, Runner.follow, .{ &follower, c.auth, pair[1], &follower_builds, &ferr });
        const got = try peers.exchange(&root, c.witness_on, c.auth, C{ .p = pair[0], .builds = &root_builds }, Runner.build);
        th.join();
        try t.expectEqual(@as(?anyerror, null), ferr);
        try t.expectEqual(c.want_builds, root_builds);
        try t.expectEqual(c.want_builds, follower_builds);
        switch (c.want) {
            .none => try t.expectEqual(@as(?peers.Outcome, null), got),
            .agreed => try t.expect(got != null and got.? == .agreed),
            .prepared_excluded => try t.expectEqual(@as(?peers.Outcome, .prepared_excluded), got),
        }
    }
}

test "DeepSeek TP=2 witness: wanted, pathOf, bindWithPeers, and Engram r0of2 stamping" {
    const base_open: api.Open = .{ .dir = "/d", .model_type = "deepseek_v41", .execution_witness = true };
    try t.expect(witness.wanted(base_open));
    var tp2_open = base_open;
    tp2_open.tp = 2;
    tp2_open.rank = 0;
    try t.expect(witness.wanted(tp2_open));
    var tp2_r1 = tp2_open;
    tp2_r1.rank = 1;
    try t.expect(!witness.wanted(tp2_r1));
    var tp4 = base_open;
    tp4.tp = 4;
    try t.expect(!witness.wanted(tp4));

    const exl3 =
        \\{"model_type":"deepseek_v41","quantization_config":{"quant_method":"exl3","avg_bits":2.92}}
    ;
    const device: witness.Device = .{ .name = "GB10", .capability = 121, .driver = 13000 };
    const peer_d = peers.agree(&validPair(), true).?;

    // Missing peer agreement at TP=2 fails closed to unsupported_path (returns false).
    {
        var w: witness.Witness = .{ .gpa = t.allocator, .io = t.io, .arena = .init(t.allocator), .dir = "", .stamps = &.{}, .backend = .{ .engram = "/e", .world = 2 } };
        defer w.arena.deinit();
        try t.expect(!try witness.bindWithPeers(&w, exl3, 2, null, device, .{ 48, 32768, 1, 2 }, null));
    }

    // Agreed TP=2 binds path deepseek_v41-flash/cuda/tp2/exl3-2.92bpw/text and folds peers_digest into keep().
    {
        var w: witness.Witness = .{ .gpa = t.allocator, .io = t.io, .arena = .init(t.allocator), .dir = "", .stamps = &.{}, .backend = .{ .engram = "/e", .world = 2 } };
        defer w.arena.deinit();
        try t.expect(try witness.bindWithPeers(&w, exl3, 2, null, device, .{ 48, 32768, 1, 2 }, peer_d));
        try t.expectEqualStrings("deepseek_v41-flash/cuda/tp2/exl3-2.92bpw/text", w.path.?);
        try t.expect(w.state == .pending);
        try t.expectEqualSlices(u8, &peer_d, &w.backend.peers_digest.?);
    }

    // Agreed TP=2 with DSpark loaded stays on path with feature_excluded.
    {
        var w: witness.Witness = .{ .gpa = t.allocator, .io = t.io, .arena = .init(t.allocator), .dir = "", .stamps = &.{}, .backend = .{ .engram = "/e", .world = 2 } };
        defer w.arena.deinit();
        try t.expect(try witness.bindWithPeers(&w, exl3, 2, .dspark, device, .{ 48, 32768, 1, 2 }, peer_d));
        try t.expectEqualStrings("deepseek_v41-flash/cuda/tp2/exl3-2.92bpw/text", w.path.?);
        try t.expectEqual(api.execution_witness.Reason.feature_excluded, w.state.unknown);
    }

    // Authenticated checkpoint-free prepared follower preserves feature_excluded on path.
    {
        var w: witness.Witness = .{ .gpa = t.allocator, .io = t.io, .arena = .init(t.allocator), .dir = "", .stamps = &.{}, .backend = .{ .engram = "/e", .world = 2 } };
        defer w.arena.deinit();
        try t.expect(try witness.bindWithPeerState(&w, exl3, 2, .prepared, device, .{ 48, 32768, 1, 2 }, .prepared_excluded));
        try t.expectEqualStrings("deepseek_v41-flash/cuda/tp2/exl3-2.92bpw/text", w.path.?);
        try t.expectEqual(api.execution_witness.Reason.feature_excluded, w.state.unknown);
    }

    // Unauthenticated prepared load (peer_state == null) fails closed to unsupported_path.
    {
        var w: witness.Witness = .{ .gpa = t.allocator, .io = t.io, .arena = .init(t.allocator), .dir = "", .stamps = &.{}, .backend = .{ .engram = "/e", .world = 2 } };
        defer w.arena.deinit();
        try t.expect(!try witness.bindWithPeerState(&w, exl3, 2, .prepared, device, .{ 48, 32768, 1, 2 }, null));
    }
}

test "DeepSeek TP=2 witness: cuda_model and serve_engine wire exchangeBoot and peer-aware bind" {
    const model_src = @embedFile("cuda_model.zig");
    try t.expect(std.mem.indexOf(u8, model_src, "@import(\"cuda_witness_peers.zig\").exchangeBoot(") != null);
    const serve_src = @embedFile("serve_engine.zig");
    try t.expect(std.mem.indexOf(u8, serve_src, "w != null") != null);
}

test "DeepSeek TP=2 witness: world=2 stamps r0of2 Engram shards and folds peers_digest into Backend.keep" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.createDirPath(t.io, "assets/aot/cubins");
    try tmp.dir.createDirPath(t.io, "engram");
    try tmp.dir.createDirPath(t.io, "ckpt");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "ckpt/config.json", .data = "{\"text_config\":{\"engram_layer_ids\":[1]}}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "assets/rope.bin", .data = "rope" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "assets/engram-token-map.bin", .data = "map" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "assets/aot/aot.json", .data = "{\"kernels\":[]}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "engram/engram-l1-r0of1.bin", .data = "tp1" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "engram/engram-l1-r0of2.bin", .data = "tp2-r0" });
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var b: witness.Backend = .{
        .assets = try std.fs.path.join(a, &.{ root, "assets" }),
        .engram = try std.fs.path.join(a, &.{ root, "engram" }),
        .dir = try std.fs.path.join(a, &.{ root, "ckpt" }),
        .world = 2,
        .peers_digest = @splat(0x55),
    };
    var paths: std.ArrayList([]const u8) = .empty;
    try b.stamp(a, t.io, &paths);
    const last = paths.items[paths.items.len - 1];
    try t.expect(std.mem.endsWith(u8, last, "engram/engram-l1-r0of2.bin"));
    var h1 = std.crypto.hash.sha2.Sha256.init(.{});
    try b.keep(&h1, a, t.io);
    const d1 = h1.finalResult();
    b.peers_digest = @splat(0x66);
    var h2 = std.crypto.hash.sha2.Sha256.init(.{});
    try b.keep(&h2, a, t.io);
    const d2 = h2.finalResult();
    try t.expect(!std.mem.eql(u8, &d1, &d2));
}
