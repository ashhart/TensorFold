//! Adversarial host tests for pin manifest parsing, Ed25519 attestation, pack walk and OOM safety.
const std = @import("std");
const testing = std.testing;
const pin_table = @import("pin_table.zig");
const attestation = @import("attestation.zig");

const Ed25519 = std.crypto.sign.Ed25519;
const Sha256 = std.crypto.hash.sha2.Sha256;

const test_repo_id = "tensorfold/qwen4-27b-tfq";
const test_revision: [40]u8 = "0123456789abcdef0123456789abcdef01234567".*;
const test_key_id = "tf-release-ephemeral-1";
const test_now: i64 = 1_760_000_000;
const test_ts: i64 = 1_759_999_900;

fn sha256Bytes(data: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    Sha256.hash(data, &out, .{});
    return out;
}

fn testKeyPair(fill: u8) Ed25519.KeyPair {
    const seed: [Ed25519.KeyPair.seed_length]u8 = @splat(fill);
    return Ed25519.KeyPair.generateDeterministic(seed) catch unreachable;
}

const PackFixture = struct {
    tmp: testing.TmpDir,
    manifest_text: []u8,
    table: pin_table.PinTable,
    key_pair: Ed25519.KeyPair,
    att: attestation.ReleaseAttestation,
    trusted: [1]attestation.TrustedKey,

    fn init(allocator: std.mem.Allocator) !PackFixture {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();

        const cfg = "{\"arch\":\"qwen4\",\"quant\":\"tfq\"}";
        const shard = "tensorfold-packed-weights-sample-payload-0123456789";
        const empty = "";

        try tmp.dir.createDirPath(testing.io, "weights");
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = cfg });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "weights/shard-00001.tfq", .data = shard });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "weights/empty.marker", .data = empty });

        const cfg_hex = pin_table.formatHexDigest(sha256Bytes(cfg));
        const shard_hex = pin_table.formatHexDigest(sha256Bytes(shard));
        const empty_hex = pin_table.formatHexDigest(sha256Bytes(empty));

        const manifest_text = try std.fmt.allocPrint(
            allocator,
            "format=tensorfold-pack-pins-v1\nrepo_id={s}\nrevision={s}\n" ++
                "file=weights/shard-00001.tfq\t{d}\t{s}\n" ++
                "file=config.json\t{d}\t{s}\n" ++
                "file=weights/empty.marker\t{d}\t{s}\n",
            .{ test_repo_id, &test_revision, shard.len, &shard_hex, cfg.len, &cfg_hex, empty.len, &empty_hex },
        );
        errdefer allocator.free(manifest_text);

        var table = try pin_table.parseManifest(allocator, manifest_text);
        errdefer table.deinit(allocator);

        const subject = try pin_table.computeDigest(allocator, &table);
        const kp = testKeyPair(0x42);
        const att = try attestation.signReleaseAttestation(
            kp,
            test_key_id,
            subject,
            table.repo_id,
            table.revision,
            test_ts,
        );
        return .{
            .tmp = tmp,
            .manifest_text = manifest_text,
            .table = table,
            .key_pair = kp,
            .att = att,
            .trusted = .{.{ .key_id = test_key_id, .public_key = kp.public_key.toBytes() }},
        };
    }

    fn trustStore(self: *const PackFixture) attestation.TrustStore {
        return .{ .trusted = &self.trusted };
    }

    fn policy() attestation.VerifyPolicy {
        return .{ .now_unix = test_now, .max_age_seconds = 3600, .max_future_skew_seconds = 300 };
    }

    fn deinit(self: *PackFixture, allocator: std.mem.Allocator) void {
        self.table.deinit(allocator);
        allocator.free(self.manifest_text);
        self.tmp.cleanup();
    }
};

test "pin table canonical serialization is deterministic and order-invariant" {
    const a = testing.allocator;
    const h1 = pin_table.formatHexDigest(sha256Bytes("alpha"));
    const h2 = pin_table.formatHexDigest(sha256Bytes("beta"));

    const m_a = try std.fmt.allocPrint(
        a,
        "format=tensorfold-pack-pins-v1\nrepo_id={s}\nrevision={s}\n" ++
            "file=weights/b.tfq\t4\t{s}\nfile=config.json\t5\t{s}\n",
        .{ test_repo_id, &test_revision, &h2, &h1 },
    );
    defer a.free(m_a);

    const m_b = try std.fmt.allocPrint(
        a,
        "format=tensorfold-pack-pins-v1\nrepo_id={s}\nrevision={s}\n" ++
            "file=config.json\t5\t{s}\nfile=weights/b.tfq\t4\t{s}\n",
        .{ test_repo_id, &test_revision, &h1, &h2 },
    );
    defer a.free(m_b);

    var t_a = try pin_table.parseManifest(a, m_a);
    defer t_a.deinit(a);
    var t_b = try pin_table.parseManifest(a, m_b);
    defer t_b.deinit(a);

    const c_a = try pin_table.canonicalSerialize(a, &t_a);
    defer a.free(c_a);
    const c_b = try pin_table.canonicalSerialize(a, &t_b);
    defer a.free(c_b);

    try testing.expectEqualStrings(c_a, c_b);
    try testing.expectEqualStrings(m_b, c_a);
    const d_a = try pin_table.computeDigest(a, &t_a);
    const d_b = try pin_table.computeDigest(a, &t_b);
    try testing.expectEqualSlices(u8, &d_a, &d_b);

    t_b.entries[0].byte_size += 1;
    const d_mut = try pin_table.computeDigest(a, &t_b);
    try testing.expect(!std.mem.eql(u8, &d_a, &d_mut));
}

test "pin table rejects traversal, absolute paths, duplicates, collisions and missing fields" {
    const a = testing.allocator;
    const zero_hex = "0000000000000000000000000000000000000000000000000000000000000000";
    const upper_hex: [64]u8 = @splat('A');
    const bad_paths = [_][]const u8{
        "",
        "/etc/passwd",
        "../escape.bin",
        "weights/../../escape.bin",
        "a/../b.bin",
        "./config.json",
        "a/./b.bin",
        "weights/",
        "weights//shard.tfq",
        "weights\\shard.tfq",
        "C:shard.tfq",
        "cfg\x00.json",
        "cfg\x1f.json",
    };
    for (bad_paths) |p| {
        try testing.expectError(error.InvalidPath, pin_table.validateRelPath(p));
    }

    try testing.expectError(error.InvalidRepoId, pin_table.validateRepoId("no-slash"));
    try testing.expectError(error.InvalidRepoId, pin_table.validateRepoId("a/b/c"));
    try testing.expectError(error.InvalidRepoId, pin_table.validateRepoId("../model"));
    try testing.expectError(error.InvalidRepoId, pin_table.validateRepoId("org/.."));
    try testing.expectError(error.InvalidRepoId, pin_table.validateRepoId("org/bad name"));
    try testing.expectError(error.InvalidRevision, pin_table.validateRevision("0123456789abcdef"));
    try testing.expectError(error.InvalidRevision, pin_table.validateRevision("0123456789ABCDEF0123456789abcdef01234567"));
    try testing.expectError(error.InvalidByteSize, pin_table.parseByteSize("01"));
    try testing.expectError(error.InvalidByteSize, pin_table.parseByteSize("+5"));
    try testing.expectError(error.InvalidByteSize, pin_table.parseByteSize("999999999999999999999999"));
    try testing.expectError(error.InvalidHexDigest, pin_table.parseHexDigest(&upper_hex));

    const bad_manifests = [_]struct { text: []const u8, err: pin_table.Error }{
        .{ .text = "", .err = error.MissingFormat },
        .{ .text = "format=wrong-v1\nrepo_id=a/b\nrevision=" ++ test_revision ++ "\nfile=x\t1\t" ++ zero_hex ++ "\n", .err = error.InvalidFormat },
        .{ .text = "repo_id=a/b\nrevision=" ++ test_revision ++ "\nfile=x\t1\t" ++ zero_hex ++ "\n", .err = error.MissingFormat },
        .{ .text = "format=tensorfold-pack-pins-v1\nrevision=" ++ test_revision ++ "\nfile=x\t1\t" ++ zero_hex ++ "\n", .err = error.MissingRepoId },
        .{ .text = "format=tensorfold-pack-pins-v1\nrepo_id=a/b\nfile=x\t1\t" ++ zero_hex ++ "\n", .err = error.MissingRevision },
        .{ .text = "format=tensorfold-pack-pins-v1\nrepo_id=a/b\nrevision=" ++ test_revision ++ "\n", .err = error.EmptyFileList },
        .{ .text = "format=tensorfold-pack-pins-v1\nrepo_id=a/b\nrepo_id=a/b\nrevision=" ++ test_revision ++ "\nfile=x\t1\t" ++ zero_hex ++ "\n", .err = error.DuplicateHeader },
        .{ .text = "format=tensorfold-pack-pins-v1\nrepo_id=a/b\nrevision=" ++ test_revision ++ "\nextra=1\nfile=x\t1\t" ++ zero_hex ++ "\n", .err = error.UnknownField },
        .{ .text = "format=tensorfold-pack-pins-v1\r\nrepo_id=a/b\nrevision=" ++ test_revision ++ "\nfile=x\t1\t" ++ zero_hex ++ "\n", .err = error.MalformedLine },
        .{ .text = "format=tensorfold-pack-pins-v1\nrepo_id=a/b\nrevision=" ++ test_revision ++ "\nfile=x\t1\t" ++ zero_hex ++ "\tbad\n", .err = error.MalformedLine },
        .{ .text = "format=tensorfold-pack-pins-v1\nrepo_id=a/b\nrevision=" ++ test_revision ++ "\nfile=x\t1\t" ++ zero_hex ++ "\nfile=x\t2\t" ++ zero_hex ++ "\n", .err = error.DuplicatePath },
        .{ .text = "format=tensorfold-pack-pins-v1\nrepo_id=a/b\nrevision=" ++ test_revision ++ "\nfile=w\t1\t" ++ zero_hex ++ "\nfile=w-meta\t1\t" ++ zero_hex ++ "\nfile=w/a\t1\t" ++ zero_hex ++ "\n", .err = error.PathCollision },
    };
    for (bad_manifests) |case| {
        try testing.expectError(case.err, pin_table.parseManifest(a, case.text));
    }
}

test "valid round-trip sign, serialize, parse and pack directory verification" {
    const a = testing.allocator;
    var fx = try PackFixture.init(a);
    defer fx.deinit(a);

    const encoded = try attestation.serializeAttestation(a, &fx.att);
    defer a.free(encoded);
    var parsed = try attestation.parseAttestation(a, encoded);
    defer parsed.deinit(a);

    const receipt = try attestation.verifyPackDirectory(
        a,
        testing.io,
        fx.tmp.dir,
        &fx.table,
        &parsed.attestation,
        fx.trustStore(),
        PackFixture.policy(),
    );
    try testing.expectEqualSlices(u8, &fx.att.subject_sha256, &receipt.subject_sha256);
    try testing.expectEqualStrings(test_key_id, receipt.key_id);
    try testing.expectEqual(test_ts, receipt.timestamp_utc);
    try testing.expectEqual(@as(usize, 3), receipt.verified_files);
    try testing.expectEqual(@as(u64, 30 + 51), receipt.verified_bytes);
}

test "one-bit tamper on every attested field is rejected" {
    const a = testing.allocator;
    var fx = try PackFixture.init(a);
    defer fx.deinit(a);

    const trust = fx.trustStore();
    const pol = PackFixture.policy();
    const subject = fx.att.subject_sha256;

    var bad_sig = fx.att;
    bad_sig.signature[0] ^= 0x01;
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&bad_sig, subject, test_repo_id, test_revision, trust, pol),
    );
    var bad_sig_tail = fx.att;
    bad_sig_tail.signature[63] ^= 0x80;
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&bad_sig_tail, subject, test_repo_id, test_revision, trust, pol),
    );

    var bad_digest = fx.att;
    bad_digest.subject_sha256[0] ^= 0x01;
    try testing.expectError(
        error.SubjectDigestMismatch,
        attestation.verifyReleaseAttestation(&bad_digest, subject, test_repo_id, test_revision, trust, pol),
    );
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&bad_digest, bad_digest.subject_sha256, test_repo_id, test_revision, trust, pol),
    );

    const forged_repo = "tensorfold/qwen4-27b-tfr";
    var bad_repo = fx.att;
    bad_repo.repo_id = forged_repo;
    try testing.expectError(
        error.RepoIdMismatch,
        attestation.verifyReleaseAttestation(&bad_repo, subject, test_repo_id, test_revision, trust, pol),
    );
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&bad_repo, subject, forged_repo, test_revision, trust, pol),
    );

    var forged_rev = test_revision;
    forged_rev[39] = '6';
    var bad_rev = fx.att;
    bad_rev.revision = forged_rev;
    try testing.expectError(
        error.RevisionMismatch,
        attestation.verifyReleaseAttestation(&bad_rev, subject, test_repo_id, test_revision, trust, pol),
    );
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&bad_rev, subject, test_repo_id, forged_rev, trust, pol),
    );

    var bad_domain = fx.att;
    bad_domain.domain = "tensorfold-attestation-v2\n";
    try testing.expectError(
        error.InvalidDomain,
        attestation.verifyReleaseAttestation(&bad_domain, subject, test_repo_id, test_revision, trust, pol),
    );

    const digest_hex = pin_table.formatHexDigest(subject);
    const wrong_dom_payload = try std.fmt.allocPrint(
        a,
        "other-domain-v1\n{s}\n{s}\n{s}\n{d}\n",
        .{ &digest_hex, test_repo_id, &test_revision, test_ts },
    );
    defer a.free(wrong_dom_payload);
    var wrong_dom_att = fx.att;
    wrong_dom_att.signature = (try fx.key_pair.sign(wrong_dom_payload, null)).toBytes();
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&wrong_dom_att, subject, test_repo_id, test_revision, trust, pol),
    );

    var bad_ts = fx.att;
    bad_ts.timestamp_utc = test_ts + 1;
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&bad_ts, subject, test_repo_id, test_revision, trust, pol),
    );
}

test "key revocation precedence, allowlist enforcement and timestamp bounds" {
    const a = testing.allocator;
    var fx = try PackFixture.init(a);
    defer fx.deinit(a);

    const subject = fx.att.subject_sha256;
    const pol = PackFixture.policy();

    const revoked_store = attestation.TrustStore{
        .trusted = &fx.trusted,
        .revoked_key_ids = &.{test_key_id},
    };
    try testing.expectError(
        error.RevokedKey,
        attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, revoked_store, pol),
    );

    const empty_store = attestation.TrustStore{ .trusted = &.{} };
    try testing.expectError(
        error.UntrustedKey,
        attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, empty_store, pol),
    );

    const dup_keys = [_]attestation.TrustedKey{ fx.trusted[0], fx.trusted[0] };
    try testing.expectError(
        error.DuplicateTrustedKey,
        attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, .{ .trusted = &dup_keys }, pol),
    );

    const other_kp = testKeyPair(0x99);
    const wrong_signer_att = try attestation.signReleaseAttestation(
        other_kp,
        test_key_id,
        subject,
        test_repo_id,
        test_revision,
        test_ts,
    );
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&wrong_signer_att, subject, test_repo_id, test_revision, fx.trustStore(), pol),
    );

    const zero_keys = [_]attestation.TrustedKey{.{ .key_id = test_key_id, .public_key = @splat(0) }};
    try testing.expectError(
        error.InvalidSignature,
        attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, .{ .trusted = &zero_keys }, pol),
    );

    const exact_age_pol = attestation.VerifyPolicy{ .now_unix = test_ts + 3600, .max_age_seconds = 3600, .max_future_skew_seconds = 300 };
    try attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, fx.trustStore(), exact_age_pol);
    const expired_pol = attestation.VerifyPolicy{ .now_unix = test_ts + 3601, .max_age_seconds = 3600, .max_future_skew_seconds = 300 };
    try testing.expectError(
        error.AttestationExpired,
        attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, fx.trustStore(), expired_pol),
    );

    const exact_skew_pol = attestation.VerifyPolicy{ .now_unix = test_ts - 300, .max_age_seconds = 3600, .max_future_skew_seconds = 300 };
    try attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, fx.trustStore(), exact_skew_pol);
    const future_pol = attestation.VerifyPolicy{ .now_unix = test_ts - 301, .max_age_seconds = 3600, .max_future_skew_seconds = 300 };
    try testing.expectError(
        error.TimestampInFuture,
        attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, fx.trustStore(), future_pol),
    );

    var max_ts_att = fx.att;
    max_ts_att.timestamp_utc = std.math.maxInt(i64);
    try testing.expectError(
        error.TimestampInFuture,
        attestation.verifyReleaseAttestation(&max_ts_att, subject, test_repo_id, test_revision, fx.trustStore(), pol),
    );
    var min_ts_att = fx.att;
    min_ts_att.timestamp_utc = std.math.minInt(i64);
    try testing.expectError(
        error.InvalidTimestamp,
        attestation.verifyReleaseAttestation(&min_ts_att, subject, test_repo_id, test_revision, fx.trustStore(), pol),
    );
    try testing.expectError(
        error.InvalidPolicy,
        attestation.verifyReleaseAttestation(&fx.att, subject, test_repo_id, test_revision, fx.trustStore(), .{
            .now_unix = test_now,
            .max_age_seconds = -1,
            .max_future_skew_seconds = 0,
        }),
    );
}

test "pack directory rejects symlinks, extra files, empty dirs, missing files, size and hash drift" {
    const a = testing.allocator;
    const pol = PackFixture.policy();

    {
        var fx = try PackFixture.init(a);
        defer fx.deinit(a);
        try fx.tmp.dir.symLink(testing.io, "config.json", "alias.json", .{});
        try testing.expectError(
            error.SymlinkNotAllowed,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
    }
    {
        var fx = try PackFixture.init(a);
        defer fx.deinit(a);
        try fx.tmp.dir.symLink(testing.io, "weights", "weights_link", .{});
        try testing.expectError(
            error.SymlinkNotAllowed,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
    }
    {
        var fx = try PackFixture.init(a);
        defer fx.deinit(a);
        try fx.tmp.dir.writeFile(testing.io, .{ .sub_path = "weights/rogue.bin", .data = "extra" });
        try testing.expectError(
            error.UnexpectedExtraFile,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
    }
    {
        var fx = try PackFixture.init(a);
        defer fx.deinit(a);
        try fx.tmp.dir.createDirPath(testing.io, "weights/empty_sub");
        try testing.expectError(
            error.UnexpectedExtraDirectory,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
    }
    {
        var fx = try PackFixture.init(a);
        defer fx.deinit(a);
        try fx.tmp.dir.deleteFile(testing.io, "weights/empty.marker");
        try testing.expectError(
            error.MissingFile,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
    }
    {
        var fx = try PackFixture.init(a);
        defer fx.deinit(a);
        try fx.tmp.dir.deleteFile(testing.io, "config.json");
        try fx.tmp.dir.symLink(testing.io, "weights/shard-00001.tfq", "config.json", .{});
        try testing.expectError(
            error.SymlinkNotAllowed,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
    }
    {
        var fx = try PackFixture.init(a);
        defer fx.deinit(a);
        try fx.tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"arch\":\"qwen4\",\"quant\":\"tfq\"}!" });
        try testing.expectError(
            error.FileSizeMismatch,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
        try fx.tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"arch\":\"qwen4\",\"quant\":\"tfq\"" });
        try testing.expectError(
            error.FileSizeMismatch,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
    }
    {
        var fx = try PackFixture.init(a);
        defer fx.deinit(a);
        try fx.tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"arch\":\"qwen4\",\"quant\":\"tfp\"}" });
        try testing.expectError(
            error.FileHashMismatch,
            attestation.verifyPackDirectory(a, testing.io, fx.tmp.dir, &fx.table, &fx.att, fx.trustStore(), pol),
        );
    }
}

fn oomExercise(
    allocator: std.mem.Allocator,
    pack_dir: std.Io.Dir,
    manifest_text: []const u8,
    att_text: []const u8,
    trust: attestation.TrustStore,
    policy: attestation.VerifyPolicy,
) !void {
    var table = try pin_table.parseManifest(allocator, manifest_text);
    defer table.deinit(allocator);

    const canonical = try pin_table.canonicalSerialize(allocator, &table);
    defer allocator.free(canonical);

    const digest = try pin_table.computeDigest(allocator, &table);
    const payload = try attestation.buildSigningPayload(allocator, digest, table.repo_id, table.revision, test_ts);
    defer allocator.free(payload);

    var owned = try attestation.parseAttestation(allocator, att_text);
    defer owned.deinit(allocator);

    const reencoded = try attestation.serializeAttestation(allocator, &owned.attestation);
    defer allocator.free(reencoded);

    const receipt = try attestation.verifyPackDirectory(
        allocator,
        testing.io,
        pack_dir,
        &table,
        &owned.attestation,
        trust,
        policy,
    );
    try testing.expectEqual(@as(usize, 3), receipt.verified_files);
}

test "zero-leak OOM coverage across manifest, attestation and pack directory verification" {
    const a = testing.allocator;
    var fx = try PackFixture.init(a);
    defer fx.deinit(a);

    const att_text = try attestation.serializeAttestation(a, &fx.att);
    defer a.free(att_text);

    try testing.checkAllAllocationFailures(
        a,
        oomExercise,
        .{ fx.tmp.dir, fx.manifest_text, att_text, fx.trustStore(), PackFixture.policy() },
    );
}
