//! `tensorfold prove` receipts: verify seals as SHA-256 Merkle leaves, derived parity claims, Ed25519 signatures.

const std = @import("std");
const seal = @import("verify_seal.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;
pub const Ed25519 = std.crypto.sign.Ed25519;

pub const schema_version: u32 = 1;
const leaf_domain = "tensorfold-prove-leaf-v1";
const receipt_domain = "tensorfold-prove-receipt-v1";
const signature_domain = "tensorfold-prove-signature-v1";

pub const Digest = [Sha256.digest_length]u8;
/// The previous receipt of a genesis receipt: no chain behind it.
pub const genesis: Digest = @splat(0);

/// What a parity claim varies while everything else stays fixed.
pub const Axis = enum {
    repeat,
    speculation,
    resumed,
    concurrency,
    backend,

    pub fn parse(text: []const u8) ?Axis {
        return std.meta.stringToEnum(Axis, text);
    }
};

pub const Role = enum { baseline, candidate };

/// exact: tokens and logit digests both match; tokens_only: tokens match, a run sent no logit digest.
pub const Status = enum { exact, tokens_only, diverged };

/// One verify seal a receipt was built from (its self-digest checked when it was read).
pub const Source = struct {
    label: []const u8,
    url: []const u8,
    model: []const u8,
    prompt_sha256: Digest,
    max_tokens: u32,
    concurrency: u32,
    verdict: []const u8,
    seal_sha256: Digest,
};

/// One run's evidence: which seal and check produced it, its stream count, and its digests.
pub const Leaf = struct {
    source: u32,
    check: seal.CheckName,
    role: Role,
    concurrency: u32,
    drafted: bool,
    token_count: u64,
    token_sha256: Digest,
    content_sha256: Digest,
    logit_sha256: ?Digest,
};

/// Two leaves that must hold the same bits; left is the reference run.
pub const Claim = struct { axis: Axis, left: u32, right: u32, status: Status };

pub const Verdict = enum { PROVEN, NOT_PROVEN };

pub const Receipt = struct {
    schema_version: u32 = schema_version,
    prev_sha256: Digest = genesis,
    sources: []const Source,
    leaves: []const Leaf,
    merkle_root: Digest,
    claims: []const Claim,
    verdict: Verdict,
    receipt_sha256: Digest,
    public_key: [Ed25519.PublicKey.encoded_length]u8,
    signature: [Ed25519.Signature.encoded_length]u8,
};

pub const BuildError = error{ NoSources, DuplicateLabel, BadSealDigest, SourcesDisagree, NoEvidence } || Allocator.Error;

fn lp(h: *Sha256, bytes: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, bytes.len, .little);
    h.update(&len);
    h.update(bytes);
}

fn int(h: *Sha256, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
}

/// RFC 6962 leaf hash: SHA-256(0x00 || the leaf's canonical, length-prefixed bytes).
pub fn leafHash(l: Leaf) Digest {
    var h = Sha256.init(.{});
    h.update(&.{0x00});
    lp(&h, leaf_domain);
    int(&h, l.source);
    lp(&h, l.check.label());
    lp(&h, @tagName(l.role));
    int(&h, l.concurrency);
    int(&h, @intFromBool(l.drafted));
    int(&h, l.token_count);
    h.update(&l.token_sha256);
    h.update(&l.content_sha256);
    if (l.logit_sha256) |d| {
        int(&h, 1);
        h.update(&d);
    } else int(&h, 0);
    return h.finalResult();
}

fn node(left: Digest, right: Digest) Digest {
    var h = Sha256.init(.{});
    h.update(&.{0x01});
    h.update(&left);
    h.update(&right);
    return h.finalResult();
}

/// RFC 6962 Merkle tree hash over leaf hashes: split at the largest power of two below n.
pub fn merkleRoot(hashes: []const Digest) Digest {
    if (hashes.len == 0) {
        var empty = Sha256.init(.{});
        return empty.finalResult();
    }
    if (hashes.len == 1) return hashes[0];
    var k: usize = 1;
    while (k * 2 < hashes.len) k *= 2;
    return node(merkleRoot(hashes[0..k]), merkleRoot(hashes[k..]));
}

pub fn leavesRoot(a: Allocator, leaves: []const Leaf) Allocator.Error!Digest {
    const hashes = try a.alloc(Digest, leaves.len);
    defer a.free(hashes);
    for (leaves, hashes) |l, *d| d.* = leafHash(l);
    return merkleRoot(hashes);
}

/// Decodes a 64-character lowercase hex digest.
pub fn parseHex(text: []const u8) ?Digest {
    if (!seal.isLowerHex64(text)) return null;
    var d: Digest = undefined;
    _ = std.fmt.hexToBytes(&d, text) catch return null;
    return d;
}

fn axisOf(c: seal.CheckName) Axis {
    return switch (c) {
        .repeat_deterministic => .repeat,
        .drafted_equals_plain => .speculation,
        .resumed_equals_fresh => .resumed,
        .concurrent_equals_solo => .concurrency,
    };
}

/// The status two runs earn: equal tokens and equal logit digests, both present, are exact.
pub fn compare(left: Leaf, right: Leaf) Status {
    if (left.token_count != right.token_count) return .diverged;
    if (!std.mem.eql(u8, &left.token_sha256, &right.token_sha256)) return .diverged;
    const ll = left.logit_sha256 orelse return .tokens_only;
    const rl = right.logit_sha256 orelse return .tokens_only;
    return if (std.mem.eql(u8, &ll, &rl)) .exact else .diverged;
}

fn findBaseline(leaves: []const Leaf, source: u32, name: seal.CheckName) ?u32 {
    for (leaves, 0..) |l, i| if (l.source == source and l.check == name and l.role == .baseline) return @intCast(i);
    return null;
}

/// Every claim the leaves support, in fixed order: each seal's own checks, then each later seal against the first.
pub fn deriveClaims(a: Allocator, sources: []const Source, leaves: []const Leaf) (Allocator.Error || error{BadLeaves})![]Claim {
    var out: std.ArrayList(Claim) = .empty;
    errdefer out.deinit(a);
    if (leaves.len % 2 != 0) return error.BadLeaves;
    var i: usize = 0;
    while (i < leaves.len) : (i += 2) {
        const b = leaves[i];
        const c = leaves[i + 1];
        if (b.role != .baseline or c.role != .candidate or b.source != c.source or b.check != c.check) return error.BadLeaves;
        if (b.source >= sources.len) return error.BadLeaves;
        // a seal holds a check once; with repeats, a crafted 4 MiB file derives millions of backend claims
        if (findBaseline(leaves[0..i], b.source, b.check) != null) return error.BadLeaves;
        try out.append(a, .{ .axis = axisOf(b.check), .left = @intCast(i), .right = @intCast(i + 1), .status = compare(b, c) });
    }
    for (sources, 0..) |s, si| {
        if (si == 0) continue;
        for (leaves, 0..) |l, li| {
            if (l.source != 0 or l.role != .baseline) continue;
            const other = findBaseline(leaves, @intCast(si), l.check) orelse continue;
            if (l.check == .concurrent_equals_solo and sources[0].concurrency != s.concurrency) continue;
            const r = leaves[other];
            try out.append(a, .{ .axis = .backend, .left = @intCast(li), .right = other, .status = compare(l, r) });
        }
    }
    return out.toOwnedSlice(a);
}

/// PROVEN needs at least one claim, every claim exact and every source seal a PASS.
pub fn deriveVerdict(sources: []const Source, claims: []const Claim) Verdict {
    if (claims.len == 0) return .NOT_PROVEN;
    for (sources) |s| if (!std.mem.eql(u8, s.verdict, "PASS")) return .NOT_PROVEN;
    for (claims) |c| if (c.status != .exact) return .NOT_PROVEN;
    return .PROVEN;
}

/// Canonical receipt digest: every source, the Merkle root of the leaves, every claim and the verdict.
pub fn receiptDigest(r: Receipt) Digest {
    var h = Sha256.init(.{});
    lp(&h, receipt_domain);
    int(&h, r.schema_version);
    h.update(&r.prev_sha256);
    int(&h, r.sources.len);
    for (r.sources) |s| {
        lp(&h, s.label);
        lp(&h, s.url);
        lp(&h, s.model);
        h.update(&s.prompt_sha256);
        int(&h, s.max_tokens);
        int(&h, s.concurrency);
        lp(&h, s.verdict);
        h.update(&s.seal_sha256);
    }
    int(&h, r.leaves.len);
    h.update(&r.merkle_root);
    int(&h, r.claims.len);
    for (r.claims) |c| {
        lp(&h, @tagName(c.axis));
        int(&h, c.left);
        int(&h, c.right);
        lp(&h, @tagName(c.status));
    }
    lp(&h, @tagName(r.verdict));
    return h.finalResult();
}

fn message(d: Digest) [signature_domain.len + 32]u8 {
    var m: [signature_domain.len + 32]u8 = undefined;
    @memcpy(m[0..signature_domain.len], signature_domain);
    @memcpy(m[signature_domain.len..], &d);
    return m;
}

/// One seal as it enters a receipt: its label and its parsed, self-digest-checked contents.
pub const SealInput = struct { label: []const u8, receipt: seal.SealReceipt };

fn digestOf(text: []const u8) BuildError!Digest {
    return parseHex(text) orelse error.BadSealDigest;
}

fn optDigest(text: ?[]const u8) BuildError!?Digest {
    const t = text orelse return null;
    return try digestOf(t);
}

/// Builds leaves and claims from verify seals and signs the canonical digest (deterministic: RFC 8032, no noise).
pub fn build(a: Allocator, inputs: []const SealInput, prev: Digest, key: Ed25519.KeyPair) (BuildError || error{BadLeaves} || SignError)!Receipt {
    if (inputs.len == 0) return error.NoSources;
    const sources = try a.alloc(Source, inputs.len);
    var leaves: std.ArrayList(Leaf) = .empty;
    for (inputs, sources, 0..) |in, *s, si| {
        for (inputs[0..si]) |earlier| if (std.mem.eql(u8, earlier.label, in.label)) return error.DuplicateLabel;
        const r = in.receipt;
        if (si > 0) {
            const first = inputs[0].receipt;
            const same = std.mem.eql(u8, &first.prompt_sha256, &r.prompt_sha256) and first.max_tokens == r.max_tokens;
            if (!same) return error.SourcesDisagree;
        }
        s.* = .{
            .label = in.label,
            .url = r.url,
            .model = r.model,
            .prompt_sha256 = try digestOf(&r.prompt_sha256),
            .max_tokens = r.max_tokens,
            .concurrency = r.concurrency,
            .verdict = r.verdict,
            .seal_sha256 = try digestOf(&r.seal_sha256),
        };
        for (r.checks) |c| {
            if (!c.enabled) continue;
            const wide: u32 = if (c.name == .concurrent_equals_solo) r.concurrency else 1;
            const base: Leaf = .{
                .source = @intCast(si),
                .check = c.name,
                .role = .baseline,
                .concurrency = 1,
                .drafted = false,
                .token_count = c.token_count,
                .token_sha256 = try digestOf(c.baseline_token_sha256),
                .content_sha256 = try digestOf(c.baseline_content_sha256),
                .logit_sha256 = try optDigest(c.baseline_logit_sha256),
            };
            var cand = base;
            cand.role = .candidate;
            cand.concurrency = wide;
            cand.drafted = c.name == .drafted_equals_plain;
            cand.token_sha256 = try digestOf(c.candidate_token_sha256);
            cand.content_sha256 = try digestOf(c.candidate_content_sha256);
            cand.logit_sha256 = try optDigest(c.candidate_logit_sha256);
            try leaves.append(a, base);
            try leaves.append(a, cand);
        }
    }
    if (leaves.items.len == 0) return error.NoEvidence;
    const claims = try deriveClaims(a, sources, leaves.items);
    var r: Receipt = .{
        .prev_sha256 = prev,
        .sources = sources,
        .leaves = leaves.items,
        .merkle_root = try leavesRoot(a, leaves.items),
        .claims = claims,
        .verdict = deriveVerdict(sources, claims),
        .receipt_sha256 = undefined,
        .public_key = key.public_key.toBytes(),
        .signature = undefined,
    };
    r.receipt_sha256 = receiptDigest(r);
    const sig = try key.sign(&message(r.receipt_sha256), null);
    r.signature = sig.toBytes();
    return r;
}

pub const SignError = error{ IdentityElement, NonCanonical, KeyMismatch, WeakPublicKey };

/// What a verifier asks of a receipt beyond integrity: a pinned signer, axes present, a C=N concurrency claim.
pub const Policy = struct {
    pin: ?[Ed25519.PublicKey.encoded_length]u8 = null,
    axes: []const Axis = &.{},
    concurrency: ?u32 = null,
};

pub const Problem = enum {
    none,
    unsupported_schema,
    bad_leaves,
    merkle_mismatch,
    claims_mismatch,
    verdict_mismatch,
    digest_mismatch,
    bad_signature,
    signer_not_pinned,
    not_proven,
    axis_missing,
    concurrency_missing,

    pub fn detail(p: Problem) []const u8 {
        return switch (p) {
            .none => "receipt verified: signature, Merkle root, claims and verdict recomputed",
            .unsupported_schema => "unsupported prove receipt schema_version",
            .bad_leaves => "leaves are not one baseline/candidate pair per check of a known source",
            .merkle_mismatch => "merkle_root does not match the leaves: evidence was edited",
            .claims_mismatch => "claims differ from the claims the leaves derive: claims were edited or dropped",
            .verdict_mismatch => "verdict differs from the verdict the claims derive",
            .digest_mismatch => "receipt_sha256 does not match the canonical receipt digest",
            .bad_signature => "Ed25519 signature does not verify against the receipt digest and public key",
            .signer_not_pinned => "receipt is signed by a key other than the pinned --pubkey",
            .not_proven => "receipt is authentic but its verdict is NOT_PROVEN: some claim is not 0-ULP exact",
            .axis_missing => "a required parity axis has no exact claim in the receipt",
            .concurrency_missing => "no exact concurrency claim holds C=1 against the required stream count",
        };
    }
};

/// Recomputes everything the receipt states; the first problem found is returned (none: verified and proven).
pub fn check(a: Allocator, r: Receipt, policy: Policy) Allocator.Error!Problem {
    if (r.schema_version != schema_version) return .unsupported_schema;
    const derived = deriveClaims(a, r.sources, r.leaves) catch |e| switch (e) {
        error.BadLeaves => return .bad_leaves,
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer a.free(derived);
    if (!std.mem.eql(u8, &(try leavesRoot(a, r.leaves)), &r.merkle_root)) return .merkle_mismatch;
    if (derived.len != r.claims.len) return .claims_mismatch;
    for (derived, r.claims) |d, c| if (!std.meta.eql(d, c)) return .claims_mismatch;
    if (deriveVerdict(r.sources, r.claims) != r.verdict) return .verdict_mismatch;
    if (!std.mem.eql(u8, &receiptDigest(r), &r.receipt_sha256)) return .digest_mismatch;
    const pk = Ed25519.PublicKey.fromBytes(r.public_key) catch return .bad_signature;
    const sig = Ed25519.Signature.fromBytes(r.signature);
    sig.verifyStrict(&message(r.receipt_sha256), pk) catch return .bad_signature;
    if (policy.pin) |p| if (!std.mem.eql(u8, &p, &r.public_key)) return .signer_not_pinned;
    if (r.verdict != .PROVEN) return .not_proven;
    for (policy.axes) |want| {
        const found = for (r.claims) |c| {
            if (c.axis == want and c.status == .exact) break true;
        } else false;
        if (!found) return .axis_missing;
    }
    if (policy.concurrency) |n| {
        const found = for (r.claims) |c| {
            if (c.axis != .concurrency or c.status != .exact) continue;
            if (r.leaves[c.left].concurrency == 1 and r.leaves[c.right].concurrency == n) break true;
        } else false;
        if (!found) return .concurrency_missing;
    }
    return .none;
}
