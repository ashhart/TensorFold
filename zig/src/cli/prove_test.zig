//! Host tests for `tensorfold prove` receipts: Merkle shape, claims, verdicts, Ed25519 and every tamper class.

const std = @import("std");
const t = std.testing;
const seal = @import("verify_seal.zig");
const rc = @import("prove_receipt.zig");
const pj = @import("prove_json.zig");
const Ed25519 = rc.Ed25519;

/// A 64-character lowercase hex digest made of one repeated digit.
fn hx(comptime c: u8) []const u8 {
    return comptime &@as([64]u8, @splat(c));
}

const Logits = enum { same, other, none };

fn checks(comptime tok: u8, logits: Logits) [4]seal.CheckResult {
    const lg: ?[]const u8 = switch (logits) {
        .same => hx('1'),
        .other => hx('2'),
        .none => null,
    };
    var out: [4]seal.CheckResult = undefined;
    for (&out, [_]seal.CheckName{ .repeat_deterministic, .drafted_equals_plain, .resumed_equals_fresh, .concurrent_equals_solo }) |*c, name| c.* = .{
        .name = name,
        .passed = true,
        .token_count = 64,
        .baseline_token_sha256 = hx(tok),
        .candidate_token_sha256 = hx(tok),
        .baseline_content_sha256 = hx('c'),
        .candidate_content_sha256 = hx('c'),
        .baseline_logit_sha256 = lg,
        .candidate_logit_sha256 = lg,
    };
    return out;
}

fn sealJson(a: std.mem.Allocator, url: []const u8, max_tokens: u32, cs: []const seal.CheckResult) ![]u8 {
    return seal.encodeJsonAlloc(a, seal.buildReceipt(url, "demo", seal.sha256Hex("prompt"), max_tokens, 16, cs));
}

fn key(comptime b: u8) !Ed25519.KeyPair {
    return Ed25519.KeyPair.generateDeterministic(@splat(b));
}

/// Two backends (CUDA at C=16, Metal at C=16) whose every run holds the same token and logit digests.
fn twoBackends(a: std.mem.Allocator, metal_logits: Logits) !rc.Receipt {
    const cuda = checks('a', .same);
    const metal = checks('a', metal_logits);
    var why: []const u8 = "";
    const in = [_]rc.SealInput{
        .{ .label = "cuda", .receipt = try pj.readSeal(a, try sealJson(a, "http://cuda:8080", 64, &cuda), &why) },
        .{ .label = "metal", .receipt = try pj.readSeal(a, try sealJson(a, "http://metal:8080", 64, &metal), &why) },
    };
    return rc.build(a, &in, rc.genesis, try key(7));
}

test "prove: Ed25519 signs deterministically (RFC 8032 test 1)" {
    var seed: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&seed, "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
    const kp = try Ed25519.KeyPair.generateDeterministic(seed);
    try t.expectEqualStrings("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", &std.fmt.bytesToHex(kp.public_key.toBytes(), .lower));
    const sig = try kp.sign("", null);
    const want = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b";
    try t.expectEqualStrings(want, &std.fmt.bytesToHex(sig.toBytes(), .lower));
}

test "prove: RFC 6962 Merkle tree hash splits at the largest power of two below n" {
    const Sha256 = std.crypto.hash.sha2.Sha256;
    var h: [5]rc.Digest = undefined;
    for (&h, 0..) |*d, i| Sha256.hash(&.{@as(u8, @intCast(i))}, d, .{});
    const n = struct {
        fn f(l: rc.Digest, r: rc.Digest) rc.Digest {
            var s = Sha256.init(.{});
            s.update(&.{0x01});
            s.update(&l);
            s.update(&r);
            return s.finalResult();
        }
    }.f;
    var empty: rc.Digest = undefined;
    Sha256.hash("", &empty, .{});
    try t.expectEqualSlices(u8, &empty, &rc.merkleRoot(&.{}));
    try t.expectEqualSlices(u8, &h[0], &rc.merkleRoot(h[0..1]));
    try t.expectEqualSlices(u8, &n(h[0], h[1]), &rc.merkleRoot(h[0..2]));
    try t.expectEqualSlices(u8, &n(n(h[0], h[1]), h[2]), &rc.merkleRoot(h[0..3]));
    try t.expectEqualSlices(u8, &n(n(h[0], h[1]), n(h[2], h[3])), &rc.merkleRoot(h[0..4]));
    try t.expectEqualSlices(u8, &n(n(n(h[0], h[1]), n(h[2], h[3])), h[4]), &rc.merkleRoot(&h));
    // a leaf hash is domain-separated from a node: the 0x00 prefix, so no leaf can pose as an inner node
    const leaf: rc.Leaf = .{ .source = 0, .check = .repeat_deterministic, .role = .baseline, .concurrency = 1, .drafted = false, .token_count = 1, .token_sha256 = h[0], .content_sha256 = h[1], .logit_sha256 = null };
    var with_logits = leaf;
    with_logits.logit_sha256 = h[2];
    try t.expect(!std.mem.eql(u8, &rc.leafHash(leaf), &rc.leafHash(with_logits)));
}

test "prove: two backends, every axis exact: PROVEN, verified, pinned, C=1 vs C=16, deterministic bytes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try twoBackends(a, .same);
    try t.expectEqual(rc.Verdict.PROVEN, r.verdict);
    try t.expectEqual(@as(usize, 16), r.leaves.len);
    try t.expectEqual(@as(usize, 12), r.claims.len);
    var axes: [5]usize = @splat(0);
    for (r.claims) |c| {
        try t.expectEqual(rc.Status.exact, c.status);
        axes[@backingInt(c.axis)] += 1;
    }
    try t.expectEqualSlices(usize, &.{ 2, 2, 2, 2, 4 }, &axes);
    const conc = for (r.claims) |c| {
        if (c.axis == .concurrency) break c;
    } else unreachable;
    try t.expectEqual(@as(u32, 1), r.leaves[conc.left].concurrency);
    try t.expectEqual(@as(u32, 16), r.leaves[conc.right].concurrency);
    const spec = for (r.claims) |c| {
        if (c.axis == .speculation) break c;
    } else unreachable;
    try t.expect(!r.leaves[spec.left].drafted and r.leaves[spec.right].drafted);

    const all = [_]rc.Axis{ .repeat, .speculation, .resumed, .concurrency, .backend };
    const pin = (try key(7)).public_key.toBytes();
    try t.expectEqual(rc.Problem.none, try rc.check(a, r, .{ .pin = pin, .axes = &all, .concurrency = 16 }));

    // JSON round trip keeps every byte the signature covers; a rebuild signs the same bytes again
    const text = try pj.encode(a, r);
    const back = try pj.decode(a, text);
    try t.expectEqual(rc.Problem.none, try rc.check(a, back, .{ .pin = pin }));
    try t.expectEqualStrings(text, try pj.encode(a, back));
    try t.expectEqualStrings(text, try pj.encode(a, try twoBackends(a, .same)));
}

test "prove: a backend whose logits differ by any bit is NOT_PROVEN; missing logits prove tokens only" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const diverged = try twoBackends(a, .other);
    try t.expectEqual(rc.Verdict.NOT_PROVEN, diverged.verdict);
    for (diverged.claims) |c| try t.expectEqual(if (c.axis == .backend) rc.Status.diverged else rc.Status.exact, c.status);
    try t.expectEqual(rc.Problem.not_proven, try rc.check(a, diverged, .{}));

    const bare = try twoBackends(a, .none);
    try t.expectEqual(rc.Verdict.NOT_PROVEN, bare.verdict);
    for (bare.claims) |c| if (c.axis == .backend) try t.expectEqual(rc.Status.tokens_only, c.status);

    // the reference run itself without a logit digest proves tokens only, never exact
    const none = checks('a', .none);
    var why: []const u8 = "";
    const in = [_]rc.SealInput{.{ .label = "cuda", .receipt = try pj.readSeal(a, try sealJson(a, "u", 64, &none), &why) }};
    const tokens = try rc.build(a, &in, rc.genesis, try key(7));
    try t.expectEqual(rc.Verdict.NOT_PROVEN, tokens.verdict);
    for (tokens.claims) |c| try t.expectEqual(rc.Status.tokens_only, c.status);
}

test "prove: a failed verify seal keeps the receipt NOT_PROVEN even when its digests agree" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cs = checks('a', .same);
    cs[1].candidate_token_sha256 = hx('b');
    cs[1].passed = false;
    cs[1].token_diffs = 3;
    var why: []const u8 = "";
    const in = [_]rc.SealInput{.{ .label = "cuda", .receipt = try pj.readSeal(a, try sealJson(a, "u", 64, &cs), &why) }};
    const r = try rc.build(a, &in, rc.genesis, try key(7));
    try t.expectEqual(rc.Verdict.NOT_PROVEN, r.verdict);
    try t.expectEqual(rc.Status.diverged, r.claims[1].status);
    try t.expectEqual(rc.Axis.speculation, r.claims[1].axis);
}

test "prove: every tamper class is caught by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try twoBackends(a, .same);
    const leaves = try a.dupe(rc.Leaf, good.leaves);
    const claims = try a.dupe(rc.Claim, good.claims);
    const sources = try a.dupe(rc.Source, good.sources);

    var r = good;
    leaves[3].logit_sha256.?[31] ^= 1;
    r.leaves = leaves;
    try t.expectEqual(rc.Problem.merkle_mismatch, try rc.check(a, r, .{}));
    leaves[3] = good.leaves[3];
    leaves[3].content_sha256[31] ^= 1;
    try t.expectEqual(rc.Problem.merkle_mismatch, try rc.check(a, r, .{}));
    leaves[3] = good.leaves[3];

    r = good;
    r.claims = claims[0 .. claims.len - 1];
    try t.expectEqual(rc.Problem.claims_mismatch, try rc.check(a, r, .{}));
    r.claims = claims;
    claims[0].status = .tokens_only;
    try t.expectEqual(rc.Problem.claims_mismatch, try rc.check(a, r, .{}));
    claims[0] = good.claims[0];

    r = good;
    r.verdict = .NOT_PROVEN;
    try t.expectEqual(rc.Problem.verdict_mismatch, try rc.check(a, r, .{}));

    r = good;
    sources[1].url = "http://elsewhere:8080";
    r.sources = sources;
    try t.expectEqual(rc.Problem.digest_mismatch, try rc.check(a, r, .{}));
    sources[1] = good.sources[1];
    sources[1].seal_sha256[31] ^= 1;
    try t.expectEqual(rc.Problem.digest_mismatch, try rc.check(a, r, .{}));
    r.prev_sha256 = @splat(9);
    r.sources = good.sources;
    try t.expectEqual(rc.Problem.digest_mismatch, try rc.check(a, r, .{}));

    // a forger who edits and re-digests without the key still fails the signature
    r = good;
    sources[1] = good.sources[1];
    sources[1].model = "other";
    r.sources = sources;
    r.receipt_sha256 = rc.receiptDigest(r);
    try t.expectEqual(rc.Problem.bad_signature, try rc.check(a, r, .{}));

    r = good;
    r.signature[0] ^= 0x80;
    try t.expectEqual(rc.Problem.bad_signature, try rc.check(a, r, .{}));

    r = good;
    r.leaves = leaves[0 .. leaves.len - 1];
    try t.expectEqual(rc.Problem.bad_leaves, try rc.check(a, r, .{}));
    // a pair whose source does not exist, then a second pair for one source and check
    r.leaves = leaves;
    leaves[0].source = 2;
    leaves[1].source = 2;
    try t.expectEqual(rc.Problem.bad_leaves, try rc.check(a, r, .{}));
    leaves[0] = good.leaves[2];
    leaves[1] = good.leaves[3];
    try t.expectEqual(rc.Problem.bad_leaves, try rc.check(a, r, .{}));

    r = good;
    r.schema_version = 2;
    try t.expectEqual(rc.Problem.unsupported_schema, try rc.check(a, r, .{}));

    try t.expectEqual(rc.Problem.signer_not_pinned, try rc.check(a, good, .{ .pin = (try key(8)).public_key.toBytes() }));
}

test "prove: policy asks for axes and a C=N claim the receipt does not hold" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try twoBackends(a, .same);
    try t.expectEqual(rc.Problem.concurrency_missing, try rc.check(a, r, .{ .concurrency = 32 }));
    const cs = checks('a', .same);
    var why: []const u8 = "";
    const in = [_]rc.SealInput{.{ .label = "cuda", .receipt = try pj.readSeal(a, try sealJson(a, "u", 64, cs[0..2]), &why) }};
    const one = try rc.build(a, &in, rc.genesis, try key(7));
    try t.expectEqual(rc.Verdict.PROVEN, one.verdict);
    try t.expectEqual(rc.Problem.axis_missing, try rc.check(a, one, .{ .axes = &.{.backend} }));
    try t.expectEqual(rc.Problem.axis_missing, try rc.check(a, one, .{ .axes = &.{.concurrency} }));
    try t.expectEqual(rc.Problem.none, try rc.check(a, one, .{ .axes = &.{ .repeat, .speculation } }));
}

test "prove: seals refused on stale digest, duplicate label, different request or no evidence" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cs = checks('a', .same);
    const text = try sealJson(a, "u", 64, &cs);
    const edited = try std.mem.replaceOwned(u8, a, text, "\"url\": \"u\"", "\"url\": \"v\"");
    try t.expect(!std.mem.eql(u8, text, edited));
    var why: []const u8 = "";
    try t.expectError(error.SealNotValid, pj.readSeal(a, edited, &why));
    try t.expect(std.mem.indexOf(u8, why, "seal_sha256") != null);
    try t.expectError(error.SealNotValid, pj.readSeal(a, "{", &why));
    try t.expect(std.mem.indexOf(u8, why, "failed to parse") != null);

    const s64 = try pj.readSeal(a, text, &why);
    const s32 = try pj.readSeal(a, try sealJson(a, "u", 32, &cs), &why);
    const k = try key(7);
    try t.expectError(error.DuplicateLabel, rc.build(a, &.{ .{ .label = "x", .receipt = s64 }, .{ .label = "x", .receipt = s64 } }, rc.genesis, k));
    try t.expectError(error.SourcesDisagree, rc.build(a, &.{ .{ .label = "x", .receipt = s64 }, .{ .label = "y", .receipt = s32 } }, rc.genesis, k));
    try t.expectError(error.NoSources, rc.build(a, &.{}, rc.genesis, k));
    const twice = try pj.readSeal(a, try sealJson(a, "u", 64, &.{ cs[0], cs[0] }), &why);
    try t.expectError(error.BadLeaves, rc.build(a, &.{.{ .label = "x", .receipt = twice }}, rc.genesis, k));
    for (&cs) |*c| c.enabled = false;
    const off = try pj.readSeal(a, try sealJson(a, "u", 64, &cs), &why);
    try t.expectError(error.NoEvidence, rc.build(a, &.{.{ .label = "x", .receipt = off }}, rc.genesis, k));
}

test "prove: receipt JSON is strict: unknown fields, uppercase hex and out-of-range indices refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = try pj.encode(a, try twoBackends(a, .same));
    const extra = try std.mem.replaceOwned(u8, a, text, "\"schema_version\": 1,", "\"schema_version\": 1, \"note\": 1,");
    try t.expectError(error.BadReceipt, pj.decode(a, extra));
    const hexr = (try pj.decode(a, text)).receipt_sha256;
    const lower = std.fmt.bytesToHex(hexr, .lower);
    const upper = std.fmt.bytesToHex(hexr, .upper);
    try t.expectError(error.BadReceipt, pj.decode(a, try std.mem.replaceOwned(u8, a, text, &lower, &upper)));
    // two sources and 16 leaves: the first index past the end is refused as well as a wild one
    for ([_][2][]const u8{
        .{ "\"left\": 0,", "\"left\": 16," },
        .{ "\"left\": 0,", "\"left\": 99," },
        .{ "\"right\": 1,", "\"right\": 16," },
        .{ "\"source\": 1,", "\"source\": 2," },
        .{ "\"source\": 1,", "\"source\": 99999999," },
        .{ "\"source\": 1,", "\"source\": 4294967295," },
    }) |edit| {
        const stray = try std.mem.replaceOwned(u8, a, text, edit[0], edit[1]);
        try t.expect(!std.mem.eql(u8, text, stray));
        try t.expectError(error.BadReceipt, pj.decode(a, stray));
    }
}

test "prove: golden receipt: fixed seals and seed give these bytes, and a receipt already issued still verifies" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // made by a separate implementation of the format, not by this code: a new format needs a new schema_version
    const golden = @embedFile("fixtures/prove_receipt_v1.json");
    try t.expectEqualStrings(golden, try std.fmt.allocPrint(a, "{s}\n", .{try pj.encode(a, try twoBackends(a, .same))}));
    const pin = rc.parseHex("ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c").?;
    try t.expectEqual(rc.Problem.none, try rc.check(a, try pj.decode(a, golden), .{ .pin = pin, .concurrency = 16 }));
    // the labels, and the leaf without logits, that only a NOT_PROVEN receipt holds
    const diverged = "ba11726a007c1dee0b4910c6d7dd33199671b6cb43368bae8f194f8b9b296668";
    try t.expectEqualStrings(diverged, &std.fmt.bytesToHex((try twoBackends(a, .other)).receipt_sha256, .lower));
    const digest_without_logits = "7fbfa73f207b460a5427adff8bfcbfcb8f65212491d25e78d29ce9a5a5841751";
    try t.expectEqualStrings(digest_without_logits, &std.fmt.bytesToHex((try twoBackends(a, .none)).receipt_sha256, .lower));
}

test "prove: no stored receipt verifies with one byte changed in any signed field" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cs = checks('a', .same);
    var why: []const u8 = "";
    const in = [_]rc.SealInput{.{ .label = "cuda", .receipt = try pj.readSeal(a, try sealJson(a, "u", 64, cs[3..]), &why) }};
    const text = try pj.encode(a, try rc.build(a, &in, rc.genesis, try key(7)));
    try t.expectEqual(rc.Problem.none, try rc.check(a, try pj.decode(a, text), .{}));
    var scratch = std.heap.ArenaAllocator.init(t.allocator);
    defer scratch.deinit();
    for (0..std.mem.indexOf(u8, text, "\"public_key\"").?) |i| {
        const was = text[i];
        if (std.ascii.isWhitespace(was)) continue;
        defer text[i] = was;
        text[i] = if (was == '0') '1' else '0';
        _ = scratch.reset(.retain_capacity);
        const r = pj.decode(scratch.allocator(), text) catch continue;
        try t.expect(try rc.check(scratch.allocator(), r, .{}) != .none);
    }
}

test {
    _ = @import("prove_cli_test.zig");
}
