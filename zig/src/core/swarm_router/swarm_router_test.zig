const std = @import("std");
const testing = std.testing;
const sr = @import("root.zig");

const model_a: sr.Digest = @splat(0xaa);
const model_b: sr.Digest = @splat(0xbb);
const seal_gold: sr.Digest = .{
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
    0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
    0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x01,
};
const seal_alt: sr.Digest = @splat(0x55);

fn makePeer(
    id: []const u8,
    backend: sr.Backend,
    weight_digest: sr.Digest,
    seal: sr.Digest,
    max_parallel: u32,
    active_requests: u32,
    kv_hit_ratio_bps: u16,
    est_queue_wait_us: u64,
) sr.Peer {
    return .{
        .peer_id = id,
        .backend = backend,
        .weight_digest = weight_digest,
        .exactness_seal = seal,
        .max_parallel = max_parallel,
        .active_requests = active_requests,
        .kv_hit_ratio_bps = kv_hit_ratio_bps,
        .est_queue_wait_us = est_queue_wait_us,
        .healthy = true,
    };
}

test "mixed metal cuda xpu vulkan cpu routing prefers prefix affinity in normal mode" {
    var router = sr.SwarmRouter.init(testing.allocator, .{
        .require_exact_seal = true,
        .affinity_weight_us_per_bps = 10,
    });
    defer router.deinit();

    try router.registerPeer(makePeer("peer-vulkan", .vulkan, model_a, seal_gold, 4, 0, 2000, 1_000));
    try router.registerPeer(makePeer("peer-metal", .metal, model_a, seal_gold, 4, 1, 9500, 20_000));
    try router.registerPeer(makePeer("peer-cuda", .cuda, model_a, seal_gold, 8, 2, 8000, 12_000));
    try router.registerPeer(makePeer("peer-xpu", .xpu, model_a, seal_gold, 4, 0, 5000, 500));
    try router.registerPeer(makePeer("peer-cpu", .cpu, model_a, seal_gold, 2, 0, 1000, 100));

    const decision = try router.select(.{ .weight_digest = model_a });
    try testing.expectEqualStrings("peer-metal", decision.peer_id);
    try testing.expectEqual(sr.Backend.metal, decision.backend);
    try testing.expectEqual(@as(i128, 75_000), decision.score);
    try testing.expect(!decision.bypass_cache);

    try router.updateTelemetry("peer-metal", 9500, 40_000);
    const next_decision = try router.select(.{ .weight_digest = model_a });
    try testing.expectEqualStrings("peer-cuda", next_decision.peer_id);
    try testing.expectEqual(sr.Backend.cuda, next_decision.backend);
    try testing.expectEqual(@as(i128, 68_000), next_decision.score);

    const score_extreme = sr.computeServingScore(sr.max_kv_hit_ratio_bps, std.math.maxInt(u64), std.math.maxInt(u64));
    const expected_extreme = @as(i128, sr.max_kv_hit_ratio_bps - 1) * @as(i128, std.math.maxInt(u64));
    try testing.expectEqual(expected_extreme, score_extreme);
}

test "routing is 100 percent permutation-invariant across all 24 peer registration orders" {
    const base_peers = [_]sr.Peer{
        makePeer("node-delta", .vulkan, model_a, seal_gold, 4, 1, 7000, 20_000),
        makePeer("node-beta", .cuda, model_a, seal_gold, 4, 2, 7000, 20_000),
        makePeer("node-alpha", .metal, model_a, seal_gold, 4, 2, 7000, 20_000),
        makePeer("node-gamma", .xpu, model_a, seal_gold, 4, 1, 7000, 20_000),
    };

    var perm_count: usize = 0;
    for (0..4) |p0| {
        for (0..4) |p1| {
            if (p1 == p0) continue;
            for (0..4) |p2| {
                if (p2 == p0 or p2 == p1) continue;
                for (0..4) |p3| {
                    if (p3 == p0 or p3 == p1 or p3 == p2) continue;
                    perm_count += 1;
                    var router = sr.SwarmRouter.init(testing.allocator, .{ .require_exact_seal = true });
                    defer router.deinit();

                    try router.registerPeer(base_peers[p0]);
                    try router.registerPeer(base_peers[p1]);
                    try router.registerPeer(base_peers[p2]);
                    try router.registerPeer(base_peers[p3]);

                    const serving = try router.select(.{ .weight_digest = model_a });
                    try testing.expectEqualStrings("node-alpha", serving.peer_id);
                    try testing.expectEqual(sr.Backend.metal, serving.backend);

                    const audit = try router.select(.{
                        .weight_digest = model_a,
                        .audit = .{ .bypass_cache = true },
                    });
                    try testing.expectEqualStrings("node-delta", audit.peer_id);
                    try testing.expectEqual(sr.Backend.vulkan, audit.backend);
                }
            }
        }
    }
    try testing.expectEqual(@as(usize, 24), perm_count);
}

test "exactness-seal enforcement refuses unsealed peers and every single-bit digest flip" {
    var router = sr.SwarmRouter.init(testing.allocator, .{});
    defer router.deinit();

    try router.registerPeer(makePeer("unsealed-fast", .cuda, model_a, sr.zero_digest, 8, 0, 10_000, 10));
    try router.registerPeer(makePeer("sealed-alt", .xpu, model_a, seal_alt, 4, 0, 9_000, 50));
    try router.registerPeer(makePeer("sealed-gold", .metal, model_a, seal_gold, 4, 0, 4_000, 500));

    const open_pick = try router.select(.{ .weight_digest = model_a });
    try testing.expectEqualStrings("unsealed-fast", open_pick.peer_id);

    const any_sealed_pick = try router.select(.{
        .weight_digest = model_a,
        .require_exact_seal = true,
    });
    try testing.expectEqualStrings("sealed-alt", any_sealed_pick.peer_id);

    const pinned_pick = try router.select(.{
        .weight_digest = model_a,
        .audit = .{ .required_seal = seal_gold },
    });
    try testing.expectEqualStrings("sealed-gold", pinned_pick.peer_id);

    for (0..seal_gold.len) |byte_idx| {
        for (0..8) |bit_idx| {
            var flipped = seal_gold;
            flipped[byte_idx] ^= @as(u8, 1) << @intCast(bit_idx);
            try testing.expectError(error.SealMismatch, router.select(.{
                .weight_digest = model_a,
                .audit = .{ .required_seal = flipped },
            }));
        }
    }

    try testing.expectError(error.NoEligiblePeer, router.select(.{
        .weight_digest = model_b,
        .require_exact_seal = true,
    }));

    var sealed_only_router = sr.SwarmRouter.init(testing.allocator, .{
        .require_exact_seal = true,
        .expected_seal = seal_gold,
    });
    defer sealed_only_router.deinit();
    try sealed_only_router.registerPeer(makePeer("unsealed-only", .vulkan, model_a, sr.zero_digest, 4, 0, 10_000, 1));
    try testing.expectError(error.SealMismatch, sealed_only_router.select(.{ .weight_digest = model_a }));

    try sealed_only_router.registerPeer(makePeer("gold-node", .cuda, model_a, seal_gold, 4, 0, 5_000, 10));
    try testing.expectError(error.SealMismatch, sealed_only_router.select(.{
        .weight_digest = model_a,
        .audit = .{ .required_seal = seal_alt },
    }));
}

test "bypass header accepts only exact lowercase tokens and rejects empty, whitespace and case variants" {
    for ([_][]const u8{ "1", "true", "yes" }) |val| try testing.expect(try sr.parseBypassCache(val));
    for ([_][]const u8{ "0", "false", "no" }) |val| try testing.expect(!try sr.parseBypassCache(val));

    const invalid_bypass = [_][]const u8{
        "",        "  ",    " ",       "   ",   "\t",          "\t ",      " \t\t ",
        " 1",      "1 ",    "\t1",     "1\t",   " true",       "true ",    "\ttrue",
        "true\t",  " yes ", "\tno\t",  " 0",    "false ",      "no\t",     "\tfalse",
        "tr ue",   "y es",  "fa\tlse", "n o",   "1 1",         "TRUE",     "True",
        "tRUE",    "YES",   "Yes",     "yeS",   "FALSE",       "False",    "NO",
        "No",      "nO",    "2",       "-1",    "+1",          "on",       "off",
        "y",       "n",     "t",       "f",     "true, false", "true\r\n", "1\n",
        "yes\x00", "maybe", "null",    "true1", "false0",      "yes!",     "01",
    };
    for (invalid_bypass) |val| {
        try testing.expectError(error.InvalidBypassHeader, sr.parseBypassCache(val));
    }
}

test "seal header requires exact sha256 prefix and 64 lowercase hex digits with no whitespace" {
    const formatted = comptime sr.formatSealHeader(seal_gold);
    const parsed_seal = try sr.parseRequireSeal(&formatted);
    try testing.expectEqualSlices(u8, &seal_gold, &parsed_seal);
    try testing.expectEqual(@as(?sr.Digest, null), try sr.parseOptionalRequireSeal(null));

    const prefix_len = sr.audit_header.seal_prefix.len;
    var upper_hex = formatted;
    for (upper_hex[prefix_len..]) |*ch| ch.* = std.ascii.toUpper(ch.*);
    var one_upper = formatted;
    const letter = std.mem.indexOfAny(u8, one_upper[prefix_len..], "abcdef").?;
    one_upper[prefix_len + letter] = std.ascii.toUpper(one_upper[prefix_len + letter]);

    const hex64: [64]u8 = @splat('a');
    const zero_seal_hdr = sr.formatSealHeader(sr.zero_digest);
    const invalid_seals = [_][]const u8{
        "",
        " ",
        "\t",
        "  \t ",
        " " ++ formatted,
        formatted ++ " ",
        "\t" ++ formatted,
        formatted ++ "\t",
        " " ++ formatted ++ "\t",
        " sha256:" ++ hex64[0..63],
        "\tsha256:" ++ hex64[0..63],
        "sha256:" ++ hex64[0..63] ++ " ",
        "sha256:" ++ hex64[0..63] ++ "\t",
        "sha256: " ++ hex64[0..63],
        "sha256:\t" ++ hex64[0..63],
        "sha256:" ++ hex64[0..31] ++ " " ++ hex64[32..],
        "sha256:" ++ hex64[0..31] ++ "\t" ++ hex64[32..],
        &upper_hex,
        &one_upper,
        "SHA256:" ++ hex64,
        "Sha256:" ++ hex64,
        &zero_seal_hdr,
        "sha512:" ++ hex64,
        "sha256:" ++ hex64[0..62],
        "sha256:" ++ hex64 ++ "0",
        "sha256:zz" ++ hex64[2..],
        "sha256:g" ++ hex64[1..],
        "sha256:" ++ hex64[0..63] ++ "\n",
        "sha256" ++ hex64 ++ ":",
        hex64 ++ "1234567",
    };
    for (invalid_seals) |val| {
        try testing.expectError(error.InvalidSealHeader, sr.parseRequireSeal(val));
    }
}

test "audit header slices match names case-insensitively but fail closed on padded, mixed-case or duplicate values" {
    const formatted = comptime sr.formatSealHeader(seal_gold);
    const valid_headers = [_]sr.Header{
        .{ .name = "Content-Type", .value = "application/json" },
        .{ .name = "x-tensorfold-bypass-cache", .value = "yes" },
        .{ .name = "X-TENSORFOLD-REQUIRE-SEAL", .value = &formatted },
    };
    const parsed = try sr.parseHeaders(&valid_headers);
    try testing.expect(parsed.bypass_cache);
    try testing.expectEqualSlices(u8, &seal_gold, &parsed.required_seal.?);

    for ([_][]const u8{ "", " ", " yes ", "YeS", "\t1" }) |val| {
        const hdrs = [_]sr.Header{.{ .name = sr.bypass_cache_header, .value = val }};
        try testing.expectError(error.InvalidBypassHeader, sr.parseHeaders(&hdrs));
    }
    for ([_][]const u8{ "", " " ++ formatted, formatted ++ " ", formatted ++ "\t" }) |val| {
        const hdrs = [_]sr.Header{.{ .name = sr.require_seal_header, .value = val }};
        try testing.expectError(error.InvalidSealHeader, sr.parseHeaders(&hdrs));
    }

    const dup_bypass = [_]sr.Header{
        .{ .name = sr.bypass_cache_header, .value = "1" },
        .{ .name = "x-tensorfold-bypass-cache", .value = "0" },
    };
    try testing.expectError(error.DuplicateBypassHeader, sr.parseHeaders(&dup_bypass));

    const dup_seal = [_]sr.Header{
        .{ .name = sr.require_seal_header, .value = &formatted },
        .{ .name = "x-tensorfold-require-seal", .value = &formatted },
    };
    try testing.expectError(error.DuplicateSealHeader, sr.parseHeaders(&dup_seal));
}

test "bypass cache mode ignores KV affinity and routes by queue wait, active requests, peer_id" {
    var router = sr.SwarmRouter.init(testing.allocator, .{});
    defer router.deinit();

    try router.registerPeer(makePeer("hot-metal", .metal, model_a, seal_gold, 8, 0, 10_000, 15_000));
    try router.registerPeer(makePeer("cold-xpu-busy", .xpu, model_a, seal_gold, 8, 3, 0, 2_000));
    try router.registerPeer(makePeer("cold-vulkan-b", .vulkan, model_a, seal_gold, 8, 1, 0, 2_000));
    try router.registerPeer(makePeer("cold-cuda-a", .cuda, model_a, seal_gold, 8, 1, 0, 2_000));

    const normal_lease = try router.acquireFromHeaders(model_a, &.{
        .{ .name = sr.bypass_cache_header, .value = "false" },
    }, true);
    try testing.expectEqualStrings("hot-metal", router.leasePeerId(normal_lease.lease_id).?);
    try testing.expect(!normal_lease.bypass_cache);
    try router.release(normal_lease);

    const seal_hdr = sr.formatSealHeader(seal_gold);
    const audit_lease_1 = try router.acquireFromHeaders(model_a, &.{
        .{ .name = sr.bypass_cache_header, .value = "true" },
        .{ .name = sr.require_seal_header, .value = &seal_hdr },
    }, false);
    try testing.expectEqualStrings("cold-cuda-a", router.leasePeerId(audit_lease_1.lease_id).?);
    try testing.expect(audit_lease_1.bypass_cache);

    const audit_lease_2 = try router.acquireFromHeaders(model_a, &.{
        .{ .name = sr.bypass_cache_header, .value = "1" },
        .{ .name = sr.require_seal_header, .value = &seal_hdr },
    }, false);
    try testing.expectEqualStrings("cold-vulkan-b", router.leasePeerId(audit_lease_2.lease_id).?);

    for ([_][]const u8{ "definitely", "", " ", "TRUE", " 1" }) |val| {
        try testing.expectError(error.InvalidBypassHeader, router.acquireFromHeaders(model_a, &.{
            .{ .name = sr.bypass_cache_header, .value = val },
        }, false));
    }
    try testing.expectEqual(@as(usize, 2), router.activeLeaseCount());

    try router.release(audit_lease_1);
    try router.release(audit_lease_2);
    try testing.expectEqual(@as(usize, 0), router.activeLeaseCount());
}

test "runtime setMaxParallel supports clean drain without corrupting active_requests and enforces strict_positive" {
    var router = sr.SwarmRouter.init(testing.allocator, .{ .strict_positive_parallel = false });
    defer router.deinit();

    try router.registerPeer(makePeer("cuda-0", .cuda, model_a, seal_gold, 4, 0, 9_000, 100));

    const l1 = try router.acquire(.{ .weight_digest = model_a });
    const l2 = try router.acquire(.{ .weight_digest = model_a });
    const l3 = try router.acquire(.{ .weight_digest = model_a });
    try testing.expectEqual(@as(u32, 3), router.getPeer("cuda-0").?.active_requests);

    try router.setMaxParallel("cuda-0", 1);
    const after_lower = router.getPeer("cuda-0").?;
    try testing.expectEqual(@as(u32, 1), after_lower.max_parallel);
    try testing.expectEqual(@as(u32, 3), after_lower.active_requests);
    try testing.expect(after_lower.isDraining());
    try testing.expectError(error.NoEligiblePeer, router.acquire(.{ .weight_digest = model_a }));

    try router.setMaxParallel("cuda-0", 0);
    const draining_zero = router.getPeer("cuda-0").?;
    try testing.expectEqual(@as(u32, 0), draining_zero.max_parallel);
    try testing.expectEqual(@as(u32, 3), draining_zero.active_requests);
    try testing.expectError(error.NoEligiblePeer, router.acquire(.{ .weight_digest = model_a }));

    try router.release(l1);
    try router.release(l2);
    try testing.expectEqual(@as(u32, 1), router.getPeer("cuda-0").?.active_requests);
    try testing.expectError(error.NoEligiblePeer, router.acquire(.{ .weight_digest = model_a }));

    try router.setMaxParallel("cuda-0", 1);
    try testing.expectError(error.NoEligiblePeer, router.acquire(.{ .weight_digest = model_a }));

    try router.release(l3);
    try testing.expectEqual(@as(u32, 0), router.getPeer("cuda-0").?.active_requests);
    const l4 = try router.acquire(.{ .weight_digest = model_a });
    try testing.expectEqual(@as(u32, 1), router.getPeer("cuda-0").?.active_requests);
    try router.release(l4);

    try testing.expectError(error.InvalidMaxParallel, router.setMaxParallelChecked("cuda-0", 0, true));
    try testing.expectEqual(@as(u32, 1), router.getPeer("cuda-0").?.max_parallel);
    try testing.expectError(error.UnknownPeer, router.setMaxParallel("missing-peer", 2));

    var strict_router = sr.SwarmRouter.init(testing.allocator, .{ .strict_positive_parallel = true });
    defer strict_router.deinit();
    try testing.expectError(error.InvalidMaxParallel, strict_router.registerPeer(
        makePeer("zero-cap", .cpu, model_a, seal_gold, 0, 0, 0, 0),
    ));
    try strict_router.registerPeer(makePeer("strict-node", .metal, model_a, seal_gold, 2, 0, 0, 0));
    try testing.expectError(error.InvalidMaxParallel, strict_router.setMaxParallel("strict-node", 0));
    try testing.expectEqual(@as(u32, 2), strict_router.getPeer("strict-node").?.max_parallel);
}

test "lease tracking guards double release, unknown lease ids, busy unregister and overflow without mutation" {
    var router = sr.SwarmRouter.init(testing.allocator, .{});
    defer router.deinit();

    try router.registerPeer(makePeer("xpu-0", .xpu, model_a, seal_gold, 3, 0, 5_000, 100));
    const l1 = try router.acquire(.{ .weight_digest = model_a });
    const l2 = try router.acquire(.{ .weight_digest = model_a });
    try testing.expectEqual(@as(u32, 2), router.getPeer("xpu-0").?.active_requests);
    try testing.expectEqualStrings("xpu-0", router.leasePeerId(l1.lease_id).?);

    try testing.expectError(error.PeerBusy, router.unregisterPeer("xpu-0"));
    try router.release(l1);
    try testing.expectEqual(@as(u32, 1), router.getPeer("xpu-0").?.active_requests);
    try testing.expect(router.leasePeerId(l1.lease_id) == null);

    try testing.expectError(error.DoubleRelease, router.release(l1));
    try testing.expectEqual(@as(u32, 1), router.getPeer("xpu-0").?.active_requests);

    var forged = l2;
    for ([_]u64{ 0, 3, 999, std.math.maxInt(u64) }) |bad_id| {
        forged.lease_id = bad_id;
        try testing.expectError(error.UnknownLease, router.release(forged));
    }
    try testing.expectEqual(@as(u32, 1), router.getPeer("xpu-0").?.active_requests);
    try testing.expectEqual(@as(usize, 1), router.activeLeaseCount());

    try router.registerPeer(makePeer("metal-0", .metal, model_a, seal_gold, 2, 0, 1_000, 100));
    try router.release(l2);
    try testing.expectEqual(@as(u32, 0), router.getPeer("xpu-0").?.active_requests);
    try testing.expectEqual(@as(u32, 0), router.getPeer("metal-0").?.active_requests);
    try testing.expectError(error.DoubleRelease, router.release(l2));

    try router.unregisterPeer("xpu-0");
    try testing.expectEqual(@as(usize, 1), router.peerCount());
    try testing.expectError(error.UnknownPeer, router.unregisterPeer("xpu-0"));

    router.next_lease_id = std.math.maxInt(u64);
    try testing.expectError(error.LeaseIdOverflow, router.acquire(.{ .weight_digest = model_a }));
    try testing.expectEqual(@as(u32, 0), router.getPeer("metal-0").?.active_requests);
    try testing.expectEqual(@as(usize, 0), router.activeLeaseCount());
}

test "stale lease copy released after its peer is unregistered returns DoubleRelease without reading freed memory" {
    var router = sr.SwarmRouter.init(testing.allocator, .{});
    defer router.deinit();

    try router.registerPeer(makePeer("keep-cuda", .cuda, model_a, seal_gold, 4, 0, 1_000, 900));
    try router.registerPeer(makePeer("gone-metal", .metal, model_a, seal_gold, 4, 0, 9_000, 100));

    const lease = try router.acquire(.{ .weight_digest = model_a });
    const stale_copy = lease;
    try testing.expectEqual(@as(u32, 1), router.getPeer("gone-metal").?.active_requests);
    try router.release(lease);
    try router.unregisterPeer("gone-metal");
    try testing.expectEqual(@as(usize, 1), router.peerCount());

    try testing.expectError(error.DoubleRelease, router.release(stale_copy));
    try testing.expectEqual(@as(u32, 0), router.getPeer("keep-cuda").?.active_requests);
    try testing.expectEqual(@as(usize, 0), router.activeLeaseCount());

    try router.registerPeer(makePeer("gone-metal", .metal, model_a, seal_gold, 4, 0, 9_000, 100));
    const fresh = try router.acquire(.{ .weight_digest = model_a });
    try testing.expectError(error.DoubleRelease, router.release(stale_copy));
    try testing.expectEqual(@as(u32, 1), router.getPeer("gone-metal").?.active_requests);
    try testing.expectEqual(@as(usize, 1), router.activeLeaseCount());
    try router.release(fresh);
    try testing.expectEqual(@as(u32, 0), router.getPeer("gone-metal").?.active_requests);
}

test "active lease keeps its own owner key when the registry entry is removed underneath it" {
    var router = sr.SwarmRouter.init(testing.allocator, .{});
    defer router.deinit();

    try router.registerPeer(makePeer("vulkan-7", .vulkan, model_a, seal_gold, 2, 0, 0, 10));
    const lease = try router.acquire(.{ .weight_digest = model_a });
    try router.registry.releaseSlot("vulkan-7");
    try router.registry.unregister("vulkan-7");

    try testing.expectEqualStrings("vulkan-7", router.leasePeerId(lease.lease_id).?);
    try testing.expectError(error.UnknownPeer, router.release(lease));
    try testing.expectEqual(@as(usize, 1), router.activeLeaseCount());
}

test "validation errors and health transitions preserve registry invariants" {
    var router = sr.SwarmRouter.init(testing.allocator, .{});
    defer router.deinit();

    try testing.expectError(error.InvalidPeerId, router.registerPeer(
        makePeer("", .cpu, model_a, seal_gold, 1, 0, 0, 0),
    ));
    try testing.expectError(error.InvalidPeerId, router.registerPeer(
        makePeer(&.{ 0xff, 0xfe }, .cpu, model_a, seal_gold, 1, 0, 0, 0),
    ));
    try testing.expectError(error.InvalidKvHitRatio, router.registerPeer(
        makePeer("bad-bps", .cuda, model_a, seal_gold, 1, 0, 10_001, 0),
    ));
    try testing.expectEqual(@as(usize, 0), router.peerCount());

    try router.registerPeer(makePeer("alpha", .metal, model_a, seal_gold, 2, 0, 5_000, 100));
    try testing.expectError(error.DuplicatePeer, router.registerPeer(
        makePeer("alpha", .cuda, model_a, seal_gold, 4, 0, 8_000, 50),
    ));
    try testing.expectEqual(sr.Backend.metal, router.getPeer("alpha").?.backend);

    try testing.expectError(error.InvalidKvHitRatio, router.updateTelemetry("alpha", 10_001, 10));
    try testing.expectEqual(@as(u16, 5_000), router.getPeer("alpha").?.kv_hit_ratio_bps);

    try router.setHealth("alpha", false);
    try testing.expectError(error.NoEligiblePeer, router.select(.{ .weight_digest = model_a }));
    try router.setHealth("alpha", true);
    try router.updateSeal("alpha", sr.zero_digest);
    try testing.expectError(error.SealMismatch, router.select(.{
        .weight_digest = model_a,
        .require_exact_seal = true,
    }));
}

fn oomLifecycle(alloc: std.mem.Allocator) !void {
    var router = sr.SwarmRouter.init(alloc, .{ .require_exact_seal = true });
    defer router.deinit();

    const specs = [_]sr.Peer{
        makePeer("metal-01", .metal, model_a, seal_gold, 2, 0, 8_000, 500),
        makePeer("cuda-02", .cuda, model_a, seal_gold, 2, 0, 7_000, 400),
        makePeer("xpu-03", .xpu, model_a, seal_gold, 2, 0, 6_000, 300),
        makePeer("vulkan-04", .vulkan, model_a, seal_gold, 2, 0, 5_000, 200),
    };
    for (specs) |p| {
        const before = router.peerCount();
        router.registerPeer(p) catch |err| {
            try testing.expectEqual(before, router.peerCount());
            return err;
        };
    }

    var leases: [4]sr.Lease = undefined;
    var acquired: usize = 0;
    errdefer {
        for (leases[0..acquired]) |lease| {
            router.release(lease) catch unreachable;
        }
    }

    for (0..leases.len) |i| {
        const before_leases = router.activeLeaseCount();
        leases[i] = router.acquire(.{
            .weight_digest = model_a,
            .audit = .{ .bypass_cache = (i % 2 == 1), .required_seal = seal_gold },
        }) catch |err| {
            try testing.expectEqual(before_leases, router.activeLeaseCount());
            return err;
        };
        acquired += 1;
    }

    try router.setMaxParallel("metal-01", 0);
    for (leases[0..acquired]) |lease| {
        try router.release(lease);
    }
    acquired = 0;
    try router.unregisterPeer("metal-01");
    try testing.expectEqual(@as(usize, 3), router.peerCount());
}

test "OOM failures preserve no-mutation invariants and leak zero bytes" {
    try testing.checkAllAllocationFailures(testing.allocator, oomLifecycle, .{});
}
