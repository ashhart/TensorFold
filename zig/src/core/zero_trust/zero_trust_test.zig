const std = @import("std");
const testing = std.testing;
const body = @import("body_rate.zig");
const bind = @import("bind_policy.zig");
const auth = @import("rendezvous_hmac.zig");
const second = std.time.ns_per_s;
const key: auth.Key = @splat(7);

fn join(nonce: u8) auth.Join {
    return .{ .group_id = "test-group", .peer_rank = 1, .world_size = 4, .challenge_nonce = @splat(nonce) };
}

test "body defaults allow grace and permanently reject a silent body after grace" {
    const config: body.Config = .{};
    try testing.expectEqual(@as(u64, 262_144), config.min_bytes_per_sec);
    var guard = body.Guard.init(config, 100);
    try testing.expectEqual(.ok, guard.observe(100, 0));
    try testing.expectEqual(.ok, guard.observe(100 + config.grace_period_ns, 0));
    try testing.expectEqual(.timeout_408, guard.observe(101 + config.grace_period_ns, 0));
    try testing.expectEqual(.timeout_408, guard.observe(102 + config.grace_period_ns, 1_000_000));
}

test "body rate includes the grace interval and accepts the exact cumulative floor" {
    var guard = body.Guard.init(.{}, 0);
    try testing.expectEqual(.ok, guard.observe(second, 262_144));
    try testing.expectEqual(.ok, guard.observe(2 * second, 262_144));
    try testing.expectEqual(@as(u64, 2 * second), guard.elapsed_ns);
    try testing.expectEqual(@as(u64, 524_288), guard.received_bytes);
    try testing.expectEqual(.timeout_408, guard.observe(3 * second, 262_143));
    var trickle = body.Guard.init(.{}, 0);
    try testing.expectEqual(.ok, trickle.observe(second, 1));
    try testing.expectEqual(.timeout_408, trickle.observe(second + 1, 1));
}

test "body rate keeps fractional nanosecond comparisons exact" {
    var exact = body.Guard.init(.{ .min_bytes_per_sec = second, .grace_period_ns = 0 }, 0);
    try testing.expectEqual(.ok, exact.observe(1, 1));
    var below = body.Guard.init(.{ .min_bytes_per_sec = second + 1, .grace_period_ns = 0 }, 0);
    try testing.expectEqual(.timeout_408, below.observe(1, 1));
}

test "body hard deadline wins over grace, throughput and a disabled rate floor" {
    var idle = body.Guard.init(.{
        .min_bytes_per_sec = 0,
        .grace_period_ns = 200,
        .body_read_timeout_ns = 100,
    }, 50);
    try testing.expectEqual(.ok, idle.observe(149, 0));
    try testing.expectEqual(.timeout_408, idle.observe(150, 0));
    var fast = body.Guard.init(.{ .body_read_timeout_ns = 2 * second }, 0);
    try testing.expectEqual(.ok, fast.observe(second, 1_000_000));
    try testing.expectEqual(.timeout_408, fast.observe(2 * second, 1_000_000));
    var immediate = body.Guard.init(.{ .body_read_timeout_ns = 0 }, 123);
    try testing.expectEqual(.timeout_408, immediate.observe(123, 1));
}

test "body clock regression, wrap and cumulative byte overflow fail closed" {
    var backwards = body.Guard.init(.{}, 100);
    try testing.expectEqual(.ok, backwards.observe(200, 1));
    try testing.expectEqual(.timeout_408, backwards.observe(199, 1));
    var before_start = body.Guard.init(.{}, 100);
    try testing.expectEqual(.timeout_408, before_start.observe(99, 0));
    const max = std.math.maxInt(u64);
    var wrapped = body.Guard.init(.{}, max - 1);
    try testing.expectEqual(.ok, wrapped.observe(max, 0));
    try testing.expectEqual(.timeout_408, wrapped.observe(0, 0));
    var overflow = body.Guard.init(.{}, 0);
    try testing.expectEqual(.ok, overflow.observe(0, max));
    try testing.expectEqual(.timeout_408, overflow.observe(0, 1));
    try testing.expectEqual(.timeout_408, overflow.observe(0, 0));
}

test "body wide products never overflow u64 or round away the rate floor" {
    const max = std.math.maxInt(u64);
    var guard = body.Guard.init(.{
        .min_bytes_per_sec = max,
        .grace_period_ns = 0,
        .body_read_timeout_ns = max,
    }, 0);
    try testing.expectEqual(.ok, guard.observe(second, max));
    try testing.expectEqual(.timeout_408, guard.observe(max - 1, 0));
}

test "body cumulative accounting is independent of read chunk sizes" {
    var chunks = body.Guard.init(.{}, 0);
    var single = body.Guard.init(.{}, 0);
    try testing.expectEqual(.ok, chunks.observe(second / 2, 131_072));
    try testing.expectEqual(.ok, chunks.observe(second, 131_072));
    try testing.expectEqual(.ok, chunks.observe(2 * second, 262_144));
    try testing.expectEqual(.ok, single.observe(2 * second, 524_288));
    try testing.expectEqual(single.received_bytes, chunks.received_bytes);
    try testing.expectEqual(single.elapsed_ns, chunks.elapsed_ns);
}

test "bind policy always allows canonical loopback targets without keys" {
    const targets = [_][]const u8{
        "127.0.0.1", "127.0.0.0", "127.255.255.255", "127.2.3.4",
        "::1",       "[::1]",     "0:0:0:0:0:0:0:1", "localhost",
        "LOCALHOST", "LocalHost",
    };
    for (targets) |target| {
        try testing.expectEqual(.loopback, bind.classify(target));
        try testing.expectEqual(.allow, (bind.Policy{}).check(target));
    }
}

test "bind policy refuses keyless wildcard, network and unresolved hostname targets" {
    const targets = [_][]const u8{
        "0.0.0.0",     "::",      "[::]",           "198.51.100.2",      "203.0.113.2",      "192.0.2.5",
        "2001:db8::1", "fe80::1", "server.example", "localhost.example", "::ffff:127.0.0.1",
    };
    for (targets) |target| {
        try testing.expectEqual(.non_loopback, bind.classify(target));
        try testing.expectEqual(.refuse_keyless_network_bind, (bind.Policy{}).check(target));
        try testing.expectEqual(.allow, (bind.Policy{ .has_api_keys = true }).check(target));
        try testing.expectEqual(.allow, (bind.Policy{ .allow_keyless_network_bind = true }).check(target));
        try testing.expectEqual(.allow, (bind.Policy{
            .has_api_keys = true,
            .allow_keyless_network_bind = true,
        }).check(target));
    }
}

test "bind policy does not guess loopback from ambiguous or malformed text" {
    const targets = [_][]const u8{
        "",            ":",                     "127.1",      "127.0.0.1:8080", "127.0.0.1.example", "0127.0.0.1",
        "127.0.0.256", "localhost\x00.example", " localhost", "[::1]:8080",     "[127.0.0.1]",       "::1%scope",
    };
    for (targets) |target| {
        try testing.expectEqual(.refuse_keyless_network_bind, (bind.Policy{}).check(target));
    }
    const oversized: [300]u8 = @splat(':');
    try testing.expectEqual(.non_loopback, bind.classify(&oversized));
}

test "bind policy can recheck resolved addresses independently of a hostname" {
    const policy: bind.Policy = .{};
    try testing.expectEqual(.allow, policy.check("localhost"));
    try testing.expectEqual(.allow, policy.checkAddress(try std.Io.net.IpAddress.parse("127.5.6.7", 80)));
    try testing.expectEqual(.allow, policy.checkAddress(try std.Io.net.IpAddress.parse("::1", 80)));
    try testing.expectEqual(.refuse_keyless_network_bind, policy.checkAddress(
        try std.Io.net.IpAddress.parse("192.0.2.5", 80),
    ));
    try testing.expectEqual(.refuse_keyless_network_bind, policy.checkAddress(
        try std.Io.net.IpAddress.parse("::", 80),
    ));
}

test "rendezvous transcript matches an independent HMAC SHA256 vector" {
    const tag = try auth.sign(key, join(9));
    try testing.expectEqualStrings(
        "441add121e3e056e50d016b7a50994e9fc99ed89dee43f5fd8166d40bf20c0a9",
        &std.fmt.bytesToHex(tag, .lower),
    );
}

test "rendezvous authenticates once and keeps the coordinator usable after replay" {
    var session = try auth.Session.init(key, "test-group", 4, second);
    const request = join(9);
    const tag = try auth.sign(key, request);
    try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, 0));
    try testing.expectEqual(.accepted, try session.verify(request, tag, 0));
    try testing.expectError(error.ChallengeReplayed, session.verify(request, tag, 0));
    var next = join(10);
    next.peer_rank = 2;
    try testing.expectEqual(.issued, session.issueChallenge(next.peer_rank, next.challenge_nonce, 0));
    try testing.expectEqual(.accepted, try session.verify(next, try auth.sign(key, next), 0));
}

test "rendezvous checks every tag byte without consuming an unauthenticated challenge" {
    var session = try auth.Session.init(key, "test-group", 4, second);
    const request = join(9);
    const tag = try auth.sign(key, request);
    try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, 0));
    for (0..tag.len) |i| {
        var forged = tag;
        forged[i] ^= 1;
        try testing.expectEqual(.drop_unauthenticated, try session.verify(request, forged, 0));
    }
    try testing.expectEqual(.accepted, try session.verify(request, tag, 0));
}

test "rendezvous binds group, peer rank, world size and coordinator-issued nonce" {
    var session = try auth.Session.init(key, "test-group", 4, second);
    const request = join(9);
    const tag = try auth.sign(key, request);
    try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, 0));
    var changed = request;
    changed.group_id = "other-group";
    try testing.expectEqual(.drop_unauthenticated, try session.verify(changed, try auth.sign(key, changed), 0));
    changed = request;
    changed.peer_rank = 2;
    try testing.expectEqual(.drop_unauthenticated, try session.verify(changed, try auth.sign(key, changed), 0));
    changed = request;
    changed.world_size = 5;
    try testing.expectEqual(.drop_unauthenticated, try session.verify(changed, try auth.sign(key, changed), 0));
    changed = join(10);
    try testing.expectEqual(.drop_unknown_challenge, try session.verify(changed, try auth.sign(key, changed), 0));
    const variants = [_]auth.Join{
        .{ .group_id = "test-grouq", .peer_rank = 1, .world_size = 4, .challenge_nonce = request.challenge_nonce },
        .{ .group_id = "test-group", .peer_rank = 2, .world_size = 4, .challenge_nonce = request.challenge_nonce },
        .{ .group_id = "test-group", .peer_rank = 1, .world_size = 5, .challenge_nonce = request.challenge_nonce },
        join(10),
    };
    for (variants) |variant| {
        try testing.expect(!std.crypto.timing_safe.eql(auth.Tag, tag, try auth.sign(key, variant)));
    }
    try testing.expectEqual(.accepted, try session.verify(request, tag, 0));
}

test "rendezvous rejects invalid joins and configuration with recoverable verdicts" {
    try testing.expectError(error.InvalidSession, auth.Session.init(@splat(0), "test-group", 4, second));
    try testing.expectError(error.InvalidSession, auth.Session.init(key, "", 4, second));
    try testing.expectError(error.InvalidSession, auth.Session.init(key, "test-group", 0, second));
    var session = try auth.Session.init(key, "test-group", 4, second);
    const valid = join(9);
    var invalid = valid;
    invalid.world_size = 0;
    try testing.expectError(error.InvalidJoin, auth.sign(key, invalid));
    try testing.expectEqual(.drop_invalid, try session.verify(invalid, @splat(0), 0));
    invalid = valid;
    invalid.peer_rank = 4;
    try testing.expectError(error.InvalidJoin, auth.sign(key, invalid));
    try testing.expectEqual(.drop_invalid, try session.verify(invalid, @splat(0), 0));
    invalid = valid;
    invalid.group_id = "";
    try testing.expectError(error.InvalidJoin, auth.sign(key, invalid));
    try testing.expectEqual(.drop_invalid, try session.verify(invalid, @splat(0), 0));
    try testing.expectEqual(.invalid_peer, session.issueChallenge(4, valid.challenge_nonce, 0));
    try testing.expectEqual(.issued, session.issueChallenge(valid.peer_rank, valid.challenge_nonce, 0));
    try testing.expectEqual(.accepted, try session.verify(valid, try auth.sign(key, valid), 0));
}

test "rendezvous bounded storage never evicts consumed nonces or permits reissuance" {
    var session = try auth.Rendezvous(2).init(key, "test-group", 4, second);
    const first = join(1);
    const second_join = join(2);
    try testing.expectEqual(.issued, session.issueChallenge(first.peer_rank, first.challenge_nonce, 0));
    try testing.expectEqual(.duplicate_nonce, session.issueChallenge(2, first.challenge_nonce, 0));
    const first_tag = try auth.sign(key, first);
    try testing.expectEqual(.accepted, try session.verify(first, first_tag, 0));
    try testing.expectEqual(.issued, session.issueChallenge(second_join.peer_rank, second_join.challenge_nonce, 0));
    try testing.expectEqual(.accepted, try session.verify(second_join, try auth.sign(key, second_join), 0));
    try testing.expectEqual(.capacity_exhausted, session.issueChallenge(1, join(3).challenge_nonce, 0));
    try testing.expectEqual(.duplicate_nonce, session.issueChallenge(1, first.challenge_nonce, 0));
    try testing.expectError(error.ChallengeReplayed, session.verify(first, first_tag, 0));
}

test "rendezvous key rotation isolates sessions and wrong keys leave the challenge usable" {
    const request = join(9);
    const new_key: auth.Key = @splat(8);
    var session = try auth.Session.init(new_key, "test-group", 4, second);
    try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, 0));
    try testing.expectEqual(.drop_unauthenticated, try session.verify(request, try auth.sign(key, request), 0));
    try testing.expectEqual(.accepted, try session.verify(request, try auth.sign(new_key, request), 0));
}

test "rendezvous requires a positive challenge lifetime" {
    try testing.expectError(error.InvalidMaxAge, auth.Session.init(key, "test-group", 4, 0));
}

test "rendezvous accepts issuance time and the inclusive lifetime boundary" {
    for ([_]u64{ 0, 9, 10 }) |age_ns| {
        var session = try auth.Session.init(key, "test-group", 4, 10);
        const request = join(9);
        try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, 100));
        try testing.expectEqual(.accepted, try session.verify(request, try auth.sign(key, request), 100 + age_ns));
    }
}

test "rendezvous expiry preserves nonce history and leaves other challenges usable" {
    var session = try auth.Rendezvous(2).init(key, "test-group", 4, 10);
    const request = join(9);
    const tag = try auth.sign(key, request);
    try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, 100));
    try testing.expectError(error.ChallengeExpired, session.verify(request, tag, 111));
    try testing.expectError(error.ChallengeExpired, session.verify(request, tag, 112));
    try testing.expectError(error.ChallengeExpired, session.verify(request, @splat(0), 112));
    try testing.expect(!session.entries[0].consumed);
    try testing.expectEqual(.duplicate_nonce, session.issueChallenge(request.peer_rank, request.challenge_nonce, 112));
    const next = join(10);
    try testing.expectEqual(.issued, session.issueChallenge(next.peer_rank, next.challenge_nonce, 112));
    try testing.expectEqual(.accepted, try session.verify(next, try auth.sign(key, next), 113));
    try testing.expectEqual(.capacity_exhausted, session.issueChallenge(1, join(11).challenge_nonce, 113));
    try testing.expectError(error.ChallengeExpired, session.verify(request, tag, std.math.maxInt(u64)));
}

test "rendezvous clock regression never consumes a pending challenge" {
    var session = try auth.Session.init(key, "test-group", 4, 10);
    const request = join(9);
    const tag = try auth.sign(key, request);
    try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, 100));
    try testing.expectError(error.ClockRegression, session.verify(request, tag, 99));
    try testing.expectError(error.ClockRegression, session.verify(request, tag, 0));
    try testing.expect(!session.entries[0].consumed);
    try testing.expectEqual(.accepted, try session.verify(request, tag, 100));
}

test "rendezvous consumed challenges stay replay errors across expiry and clock regression" {
    var session = try auth.Session.init(key, "test-group", 4, 10);
    const request = join(9);
    const tag = try auth.sign(key, request);
    try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, 100));
    try testing.expectEqual(.accepted, try session.verify(request, tag, 110));
    for ([_]u64{ 0, 99, 100, 110, 111, std.math.maxInt(u64) }) |now_ns| {
        try testing.expectError(error.ChallengeReplayed, session.verify(request, tag, now_ns));
        try testing.expectError(error.ChallengeReplayed, session.verify(request, @splat(0), now_ns));
    }
    try testing.expectEqual(.duplicate_nonce, session.issueChallenge(request.peer_rank, request.challenge_nonce, 111));
}

test "rendezvous lifetime arithmetic handles the full timestamp range without wrapping" {
    const max = std.math.maxInt(u64);
    const request = join(9);
    const tag = try auth.sign(key, request);
    for ([_]u64{ 0, 1, max - 1 }) |issued_ns| {
        var session = try auth.Session.init(key, "test-group", 4, max);
        try testing.expectEqual(.issued, session.issueChallenge(request.peer_rank, request.challenge_nonce, issued_ns));
        if (issued_ns > 0) try testing.expectError(error.ClockRegression, session.verify(request, tag, 0));
        try testing.expectEqual(.accepted, try session.verify(request, tag, max));
    }
}
