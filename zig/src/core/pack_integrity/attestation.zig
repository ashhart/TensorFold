//! Local Ed25519 release attestation and pack-directory verifier with injected time and symlink refusal.
const std = @import("std");
const pin_table = @import("pin_table.zig");

const Ed25519 = std.crypto.sign.Ed25519;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const default_domain: []const u8 = "tensorfold-attestation-v1\n";
pub const attestation_format: []const u8 = "tensorfold-attestation-v1";
pub const max_key_id_len: usize = 128;
pub const max_dir_depth: usize = 64;
pub const max_payload_len: usize = default_domain.len + pin_table.sha256_hex_len + 1 +
    pin_table.max_repo_id_len + 1 + pin_table.revision_len + 1 + 20 + 1;

pub const Error = pin_table.Error || error{
    InvalidDomain,
    InvalidKeyId,
    InvalidTimestamp,
    InvalidPolicy,
    TimestampInFuture,
    AttestationExpired,
    SubjectDigestMismatch,
    RepoIdMismatch,
    RevisionMismatch,
    DuplicateTrustedKey,
    RevokedKey,
    UntrustedKey,
    InvalidPublicKey,
    InvalidSignature,
    SigningFailed,
    MissingSubjectDigest,
    MissingTimestamp,
    MissingKeyId,
    MissingSignature,
    SymlinkNotAllowed,
    UnsupportedEntryKind,
    DirectoryTooDeep,
    UnexpectedExtraFile,
    UnexpectedExtraDirectory,
    MissingFile,
    FileSizeMismatch,
    FileHashMismatch,
    ByteCountOverflow,
    AccessDenied,
    IoError,
};

pub const ReleaseAttestation = struct {
    domain: []const u8 = default_domain,
    subject_sha256: [pin_table.sha256_len]u8,
    repo_id: []const u8,
    revision: [pin_table.revision_len]u8,
    timestamp_utc: i64,
    key_id: []const u8,
    signature: [Ed25519.Signature.encoded_length]u8,
};

pub const OwnedAttestation = struct {
    attestation: ReleaseAttestation,

    /// Releases heap slices owned by a parsed attestation.
    pub fn deinit(self: *OwnedAttestation, allocator: std.mem.Allocator) void {
        allocator.free(self.attestation.repo_id);
        allocator.free(self.attestation.key_id);
        self.* = undefined;
    }
};

pub const TrustedKey = struct {
    key_id: []const u8,
    public_key: [Ed25519.PublicKey.encoded_length]u8,
};

pub const TrustStore = struct {
    trusted: []const TrustedKey,
    revoked_key_ids: []const []const u8 = &.{},
};

pub const VerifyPolicy = struct {
    now_unix: i64,
    max_age_seconds: i64 = 30 * 24 * 60 * 60,
    max_future_skew_seconds: i64 = 300,
};

pub const VerificationReceipt = struct {
    subject_sha256: [pin_table.sha256_len]u8,
    key_id: []const u8,
    timestamp_utc: i64,
    verified_files: usize,
    verified_bytes: u64,
};

/// Validates a signing key identifier against the restricted ASCII character set.
pub fn validateKeyId(key_id: []const u8) Error!void {
    if (key_id.len == 0 or key_id.len > max_key_id_len) return error.InvalidKeyId;
    for (key_id) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == ':' or c == '-';
        if (!ok) return error.InvalidKeyId;
    }
}

/// Encodes the canonical domain-separated signing payload into a caller-provided stack buffer.
pub fn encodeSigningPayload(
    buf: *[max_payload_len]u8,
    subject_sha256: [pin_table.sha256_len]u8,
    repo_id: []const u8,
    revision: [pin_table.revision_len]u8,
    timestamp_utc: i64,
) Error![]const u8 {
    try pin_table.validateRepoId(repo_id);
    try pin_table.validateRevision(&revision);
    if (timestamp_utc <= 0) return error.InvalidTimestamp;
    const digest_hex = pin_table.formatHexDigest(subject_sha256);
    return std.fmt.bufPrint(
        buf,
        "{s}{s}\n{s}\n{s}\n{d}\n",
        .{ default_domain, &digest_hex, repo_id, &revision, timestamp_utc },
    ) catch unreachable;
}

/// Allocates a copy of the canonical domain-separated signing payload.
pub fn buildSigningPayload(
    allocator: std.mem.Allocator,
    subject_sha256: [pin_table.sha256_len]u8,
    repo_id: []const u8,
    revision: [pin_table.revision_len]u8,
    timestamp_utc: i64,
) Error![]u8 {
    var buf: [max_payload_len]u8 = undefined;
    const slice = try encodeSigningPayload(&buf, subject_sha256, repo_id, revision, timestamp_utc);
    return allocator.dupe(u8, slice);
}

/// Signs canonical release attestation metadata with an Ed25519 key pair under `default_domain`.
pub fn signReleaseAttestation(
    key_pair: Ed25519.KeyPair,
    key_id: []const u8,
    subject_sha256: [pin_table.sha256_len]u8,
    repo_id: []const u8,
    revision: [pin_table.revision_len]u8,
    timestamp_utc: i64,
) Error!ReleaseAttestation {
    try validateKeyId(key_id);
    var payload_buf: [max_payload_len]u8 = undefined;
    const payload = try encodeSigningPayload(&payload_buf, subject_sha256, repo_id, revision, timestamp_utc);
    const sig = key_pair.sign(payload, null) catch return error.SigningFailed;
    return .{
        .domain = default_domain,
        .subject_sha256 = subject_sha256,
        .repo_id = repo_id,
        .revision = revision,
        .timestamp_utc = timestamp_utc,
        .key_id = key_id,
        .signature = sig.toBytes(),
    };
}

/// Serializes a validated release attestation into deterministic `tensorfold-attestation-v1` lines.
pub fn serializeAttestation(allocator: std.mem.Allocator, att: *const ReleaseAttestation) Error![]u8 {
    if (!std.mem.eql(u8, att.domain, default_domain)) return error.InvalidDomain;
    try pin_table.validateRepoId(att.repo_id);
    try pin_table.validateRevision(&att.revision);
    try validateKeyId(att.key_id);
    if (att.timestamp_utc <= 0) return error.InvalidTimestamp;

    const digest_hex = pin_table.formatHexDigest(att.subject_sha256);
    const sig_hex = pin_table.formatHexBytes(Ed25519.Signature.encoded_length, att.signature);
    return std.fmt.allocPrint(
        allocator,
        "format={s}\nsubject_sha256={s}\nrepo_id={s}\nrevision={s}\ntimestamp_utc={d}\nkey_id={s}\nsignature={s}\n",
        .{ attestation_format, &digest_hex, att.repo_id, &att.revision, att.timestamp_utc, att.key_id, &sig_hex },
    );
}

/// Parses canonical `tensorfold-attestation-v1` text into an owned `ReleaseAttestation`.
pub fn parseAttestation(allocator: std.mem.Allocator, text: []const u8) Error!OwnedAttestation {
    if (text.len == 0) return error.MissingFormat;
    const body = if (text[text.len - 1] == '\n') text[0 .. text.len - 1] else text;
    if (body.len == 0) return error.MissingFormat;

    var has_format = false;
    var subject_sha256: ?[pin_table.sha256_len]u8 = null;
    var repo_id_raw: ?[]const u8 = null;
    var revision: ?[pin_table.revision_len]u8 = null;
    var timestamp_utc: ?i64 = null;
    var key_id_raw: ?[]const u8 = null;
    var signature: ?[Ed25519.Signature.encoded_length]u8 = null;

    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or std.mem.indexOfScalar(u8, line, '\r') != null) return error.MalformedLine;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.MalformedLine;
        const key = line[0..eq];
        const val = line[eq + 1 ..];
        if (std.mem.eql(u8, key, "format")) {
            if (has_format) return error.DuplicateHeader;
            if (!std.mem.eql(u8, val, attestation_format)) return error.InvalidDomain;
            has_format = true;
        } else if (std.mem.eql(u8, key, "subject_sha256")) {
            if (subject_sha256 != null) return error.DuplicateHeader;
            subject_sha256 = try pin_table.parseHexDigest(val);
        } else if (std.mem.eql(u8, key, "repo_id")) {
            if (repo_id_raw != null) return error.DuplicateHeader;
            try pin_table.validateRepoId(val);
            repo_id_raw = val;
        } else if (std.mem.eql(u8, key, "revision")) {
            if (revision != null) return error.DuplicateHeader;
            try pin_table.validateRevision(val);
            var rev_buf: [pin_table.revision_len]u8 = undefined;
            @memcpy(&rev_buf, val);
            revision = rev_buf;
        } else if (std.mem.eql(u8, key, "timestamp_utc")) {
            if (timestamp_utc != null) return error.DuplicateHeader;
            timestamp_utc = try parsePositiveTimestamp(val);
        } else if (std.mem.eql(u8, key, "key_id")) {
            if (key_id_raw != null) return error.DuplicateHeader;
            try validateKeyId(val);
            key_id_raw = val;
        } else if (std.mem.eql(u8, key, "signature")) {
            if (signature != null) return error.DuplicateHeader;
            signature = try pin_table.parseHexBytes(Ed25519.Signature.encoded_length, val);
        } else {
            return error.UnknownField;
        }
    }

    if (!has_format) return error.MissingFormat;
    const digest = subject_sha256 orelse return error.MissingSubjectDigest;
    const repo_slice = repo_id_raw orelse return error.MissingRepoId;
    const rev = revision orelse return error.MissingRevision;
    const ts = timestamp_utc orelse return error.MissingTimestamp;
    const key_slice = key_id_raw orelse return error.MissingKeyId;
    const sig = signature orelse return error.MissingSignature;

    const owned_repo = try allocator.dupe(u8, repo_slice);
    errdefer allocator.free(owned_repo);
    const owned_key = try allocator.dupe(u8, key_slice);
    return .{ .attestation = .{
        .domain = default_domain,
        .subject_sha256 = digest,
        .repo_id = owned_repo,
        .revision = rev,
        .timestamp_utc = ts,
        .key_id = owned_key,
        .signature = sig,
    } };
}

fn parsePositiveTimestamp(text: []const u8) Error!i64 {
    const raw = pin_table.parseByteSize(text) catch return error.InvalidTimestamp;
    if (raw == 0 or raw > @as(u64, std.math.maxInt(i64))) return error.InvalidTimestamp;
    return @intCast(raw);
}

/// Verifies domain, freshness bounds, key revocation/allowlist, metadata bindings and strict Ed25519 signature.
pub fn verifyReleaseAttestation(
    att: *const ReleaseAttestation,
    expected_subject_sha256: [pin_table.sha256_len]u8,
    expected_repo_id: []const u8,
    expected_revision: [pin_table.revision_len]u8,
    trust: TrustStore,
    policy: VerifyPolicy,
) Error!void {
    if (policy.now_unix <= 0 or policy.max_age_seconds < 0 or policy.max_future_skew_seconds < 0) {
        return error.InvalidPolicy;
    }
    if (!std.mem.eql(u8, att.domain, default_domain)) return error.InvalidDomain;
    try pin_table.validateRepoId(expected_repo_id);
    try pin_table.validateRepoId(att.repo_id);
    try pin_table.validateRevision(&expected_revision);
    try pin_table.validateRevision(&att.revision);
    try validateKeyId(att.key_id);
    if (att.timestamp_utc <= 0) return error.InvalidTimestamp;

    const now: i128 = policy.now_unix;
    const ts: i128 = att.timestamp_utc;
    if (ts > now + @as(i128, policy.max_future_skew_seconds)) return error.TimestampInFuture;
    if (now - ts > @as(i128, policy.max_age_seconds)) return error.AttestationExpired;

    const matched_key = try resolveTrustedKey(trust, att.key_id);
    if (!std.crypto.timing_safe.eql([pin_table.sha256_len]u8, att.subject_sha256, expected_subject_sha256)) {
        return error.SubjectDigestMismatch;
    }
    if (!std.mem.eql(u8, att.repo_id, expected_repo_id)) return error.RepoIdMismatch;
    if (!std.mem.eql(u8, &att.revision, &expected_revision)) return error.RevisionMismatch;

    var payload_buf: [max_payload_len]u8 = undefined;
    const payload = try encodeSigningPayload(
        &payload_buf,
        att.subject_sha256,
        att.repo_id,
        att.revision,
        att.timestamp_utc,
    );
    const pk = Ed25519.PublicKey.fromBytes(matched_key.public_key) catch return error.InvalidPublicKey;
    const sig = Ed25519.Signature.fromBytes(att.signature);
    sig.verifyStrict(payload, pk) catch return error.InvalidSignature;
}

fn resolveTrustedKey(trust: TrustStore, key_id: []const u8) Error!TrustedKey {
    for (trust.revoked_key_ids) |revoked| try validateKeyId(revoked);
    for (trust.trusted, 0..) |entry, i| {
        try validateKeyId(entry.key_id);
        for (trust.trusted[i + 1 ..]) |other| {
            if (std.mem.eql(u8, entry.key_id, other.key_id)) return error.DuplicateTrustedKey;
        }
    }
    for (trust.revoked_key_ids) |revoked| {
        if (std.mem.eql(u8, revoked, key_id)) return error.RevokedKey;
    }
    for (trust.trusted) |entry| {
        if (std.mem.eql(u8, entry.key_id, key_id)) return entry;
    }
    return error.UntrustedKey;
}

/// Verifies a pack directory against a signed pin table, rejecting symlinks, extra entries, size and hash drift.
pub fn verifyPackDirectory(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack_dir: std.Io.Dir,
    table: *const pin_table.PinTable,
    att: *const ReleaseAttestation,
    trust: TrustStore,
    policy: VerifyPolicy,
) Error!VerificationReceipt {
    const subject_sha256 = try pin_table.computeDigest(allocator, table);
    try verifyReleaseAttestation(att, subject_sha256, table.repo_id, table.revision, trust, policy);

    const order = try pin_table.sortedEntryIndices(allocator, table.entries);
    defer allocator.free(order);
    const seen = try allocator.alloc(bool, table.entries.len);
    defer allocator.free(seen);
    @memset(seen, false);

    var scan_root = pack_dir.openDir(io, ".", .{
        .iterate = true,
        .follow_symlinks = false,
    }) catch |err| return mapDirOpenError(err);
    defer scan_root.close(io);

    var rel_buf: std.ArrayList(u8) = .empty;
    defer rel_buf.deinit(allocator);
    var state = WalkState{
        .entries = table.entries,
        .order = order,
        .seen = seen,
    };
    try walkDir(allocator, io, scan_root, &rel_buf, 0, &state);

    for (seen) |ok| {
        if (!ok) return error.MissingFile;
    }
    return .{
        .subject_sha256 = subject_sha256,
        .key_id = att.key_id,
        .timestamp_utc = att.timestamp_utc,
        .verified_files = state.verified_files,
        .verified_bytes = state.verified_bytes,
    };
}

const WalkState = struct {
    entries: []const pin_table.PinEntry,
    order: []const usize,
    seen: []bool,
    verified_files: usize = 0,
    verified_bytes: u64 = 0,
};

fn walkDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    cur_dir: std.Io.Dir,
    rel_buf: *std.ArrayList(u8),
    depth: usize,
    state: *WalkState,
) Error!void {
    var it = cur_dir.iterate();
    while (it.next(io) catch |err| return mapIoError(err)) |entry| {
        if (entry.kind == .sym_link) return error.SymlinkNotAllowed;
        const st = cur_dir.statFile(io, entry.name, .{ .follow_symlinks = false }) catch |err| {
            return mapStatError(err);
        };
        const saved_len = rel_buf.items.len;
        defer rel_buf.shrinkRetainingCapacity(saved_len);
        if (saved_len > 0) try rel_buf.append(allocator, '/');
        try rel_buf.appendSlice(allocator, entry.name);

        switch (st.kind) {
            .sym_link => return error.SymlinkNotAllowed,
            .directory => {
                if (depth >= max_dir_depth) return error.DirectoryTooDeep;
                var sub = cur_dir.openDir(io, entry.name, .{
                    .iterate = true,
                    .follow_symlinks = false,
                }) catch |err| return mapDirOpenError(err);
                defer sub.close(io);
                const before_files = state.verified_files;
                try walkDir(allocator, io, sub, rel_buf, depth + 1, state);
                if (state.verified_files == before_files) return error.UnexpectedExtraDirectory;
            },
            .file => {
                const idx = pin_table.findEntryIndex(state.entries, state.order, rel_buf.items) orelse {
                    return error.UnexpectedExtraFile;
                };
                if (state.seen[idx]) return error.DuplicatePath;
                const expected = state.entries[idx];
                try verifySingleFile(io, cur_dir, entry.name, expected);
                state.seen[idx] = true;
                state.verified_files += 1;
                state.verified_bytes = std.math.add(u64, state.verified_bytes, expected.byte_size) catch {
                    return error.ByteCountOverflow;
                };
            },
            else => return error.UnsupportedEntryKind,
        }
    }
}

fn verifySingleFile(io: std.Io, cur_dir: std.Io.Dir, name: []const u8, expected: pin_table.PinEntry) Error!void {
    var file = cur_dir.openFile(io, name, .{
        .mode = .read_only,
        .allow_directory = false,
        .follow_symlinks = false,
    }) catch |err| return mapFileOpenError(err);
    defer file.close(io);

    const fstat = file.stat(io) catch |err| return mapIoError(err);
    if (fstat.kind != .file) return error.UnsupportedEntryKind;
    if (fstat.size != expected.byte_size) return error.FileSizeMismatch;

    var hasher = Sha256.init(.{});
    var buf: [16 * 1024]u8 = undefined;
    var total_bytes: u64 = 0;
    while (true) {
        const got = file.readStreaming(io, &.{&buf}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return mapIoError(err),
        };
        if (got == 0) break;
        total_bytes = std.math.add(u64, total_bytes, got) catch return error.FileSizeMismatch;
        if (total_bytes > expected.byte_size) return error.FileSizeMismatch;
        hasher.update(buf[0..got]);
    }
    if (total_bytes != expected.byte_size) return error.FileSizeMismatch;
    var digest: [pin_table.sha256_len]u8 = undefined;
    hasher.final(&digest);
    if (!std.crypto.timing_safe.eql([pin_table.sha256_len]u8, digest, expected.sha256)) {
        return error.FileHashMismatch;
    }
}

fn mapDirOpenError(err: anyerror) Error {
    return switch (err) {
        error.SymLinkLoop, error.NotDir => error.SymlinkNotAllowed,
        error.FileNotFound => error.MissingFile,
        error.AccessDenied => error.AccessDenied,
        else => error.IoError,
    };
}

fn mapFileOpenError(err: anyerror) Error {
    return switch (err) {
        error.SymLinkLoop => error.SymlinkNotAllowed,
        error.IsDir => error.UnsupportedEntryKind,
        error.FileNotFound => error.MissingFile,
        error.AccessDenied => error.AccessDenied,
        else => error.IoError,
    };
}

fn mapStatError(err: anyerror) Error {
    return switch (err) {
        error.SymLinkLoop => error.SymlinkNotAllowed,
        error.FileNotFound => error.MissingFile,
        error.AccessDenied => error.AccessDenied,
        else => error.IoError,
    };
}

fn mapIoError(err: anyerror) Error {
    return switch (err) {
        error.AccessDenied => error.AccessDenied,
        else => error.IoError,
    };
}
