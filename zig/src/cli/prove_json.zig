//! JSON for `tensorfold prove`: verify seals read after their self-digest checks, receipts written and read back.

const std = @import("std");
const seal = @import("verify_seal.zig");
const verify_json = @import("verify_json.zig");
const rc = @import("prove_receipt.zig");
const json_typed = @import("core").json_typed;
const Allocator = std.mem.Allocator;

pub const SealError = error{ BadSeal, SealNotValid } || Allocator.Error;

/// Parses a `tensorfold verify --out` seal into `a` once its SHA-256 self-digest and counters check out.
pub fn readSeal(a: Allocator, raw: []const u8, why: *[]const u8) SealError!seal.SealReceipt {
    const res = verify_json.verifySealJson(a, raw) catch return error.BadSeal;
    if (res.status != .valid) {
        why.* = res.detail;
        return error.SealNotValid;
    }
    const jr = json_typed.parseFromSliceLeaky(verify_json.JsonReceipt, a, raw, .{}) catch return error.BadSeal;
    const checks = try a.alloc(seal.CheckResult, jr.checks.len);
    for (jr.checks, checks) |jc, *c| c.* = .{
        .name = seal.CheckName.parse(jc.name) orelse return error.BadSeal,
        .enabled = jc.enabled,
        .passed = jc.passed,
        .runs = jc.runs,
        .token_count = jc.token_count,
        .token_diffs = jc.token_diffs,
        .baseline_token_sha256 = jc.baseline_token_sha256,
        .candidate_token_sha256 = jc.candidate_token_sha256,
        .baseline_content_sha256 = jc.baseline_content_sha256,
        .candidate_content_sha256 = jc.candidate_content_sha256,
        .baseline_logit_sha256 = jc.baseline_logit_sha256,
        .candidate_logit_sha256 = jc.candidate_logit_sha256,
        .cached_tokens = jc.cached_tokens,
        .unproven = jc.unproven,
        .fresh_cached_tokens = jc.fresh_cached_tokens,
        .drafted_tokens = jc.drafted_tokens,
        .accepted_tokens = jc.accepted_tokens,
        .overlap_ns = jc.overlap_ns,
    };
    var r: seal.SealReceipt = .{
        .schema_version = jr.schema_version,
        .verdict = jr.verdict,
        .url = jr.url,
        .model = jr.model,
        .prompt_sha256 = undefined,
        .max_tokens = jr.max_tokens,
        .concurrency = jr.concurrency,
        .checks_enabled = jr.checks_enabled,
        .checks_passed = jr.checks_passed,
        .checks_failed = jr.checks_failed,
        .total_token_diffs = jr.total_token_diffs,
        .checks = checks,
        .seal_sha256 = undefined,
    };
    @memcpy(&r.prompt_sha256, jr.prompt_sha256);
    @memcpy(&r.seal_sha256, jr.seal_sha256);
    return r;
}

const JsonSource = struct {
    label: []const u8,
    url: []const u8,
    model: []const u8,
    prompt_sha256: []const u8,
    max_tokens: u32,
    concurrency: u32,
    verdict: []const u8,
    seal_sha256: []const u8,
};

const JsonLeaf = struct {
    source: u32,
    check: []const u8,
    role: []const u8,
    concurrency: u32,
    drafted: bool,
    token_count: u64,
    token_sha256: []const u8,
    content_sha256: []const u8,
    logit_sha256: ?[]const u8 = null,
};

const JsonClaim = struct { axis: []const u8, left: u32, right: u32, status: []const u8 };

const JsonReceipt = struct {
    schema_version: u32,
    prev_sha256: []const u8,
    sources: []const JsonSource,
    leaves: []const JsonLeaf,
    merkle_root: []const u8,
    claims: []const JsonClaim,
    verdict: []const u8,
    receipt_sha256: []const u8,
    public_key: []const u8,
    signature: []const u8,
};

fn hex(a: Allocator, d: anytype) Allocator.Error![]const u8 {
    return a.dupe(u8, &std.fmt.bytesToHex(d, .lower));
}

/// Writes a receipt as indented JSON: digests, key and signature in lowercase hex.
pub fn encode(a: Allocator, r: rc.Receipt) Allocator.Error![]u8 {
    const sources = try a.alloc(JsonSource, r.sources.len);
    for (r.sources, sources) |s, *j| j.* = .{
        .label = s.label,
        .url = s.url,
        .model = s.model,
        .prompt_sha256 = try hex(a, s.prompt_sha256),
        .max_tokens = s.max_tokens,
        .concurrency = s.concurrency,
        .verdict = s.verdict,
        .seal_sha256 = try hex(a, s.seal_sha256),
    };
    const leaves = try a.alloc(JsonLeaf, r.leaves.len);
    for (r.leaves, leaves) |l, *j| j.* = .{
        .source = l.source,
        .check = l.check.label(),
        .role = @tagName(l.role),
        .concurrency = l.concurrency,
        .drafted = l.drafted,
        .token_count = l.token_count,
        .token_sha256 = try hex(a, l.token_sha256),
        .content_sha256 = try hex(a, l.content_sha256),
        .logit_sha256 = if (l.logit_sha256) |d| try hex(a, d) else null,
    };
    const claims = try a.alloc(JsonClaim, r.claims.len);
    for (r.claims, claims) |c, *j| j.* = .{ .axis = @tagName(c.axis), .left = c.left, .right = c.right, .status = @tagName(c.status) };
    const jr: JsonReceipt = .{
        .schema_version = r.schema_version,
        .prev_sha256 = try hex(a, r.prev_sha256),
        .sources = sources,
        .leaves = leaves,
        .merkle_root = try hex(a, r.merkle_root),
        .claims = claims,
        .verdict = @tagName(r.verdict),
        .receipt_sha256 = try hex(a, r.receipt_sha256),
        .public_key = try hex(a, r.public_key),
        .signature = try hex(a, r.signature),
    };
    return std.json.Stringify.valueAlloc(a, jr, .{ .whitespace = .indent_2, .emit_null_optional_fields = false });
}

pub const DecodeError = error{BadReceipt} || Allocator.Error;

fn dig(text: []const u8) DecodeError!rc.Digest {
    return rc.parseHex(text) orelse error.BadReceipt;
}

fn fixed(comptime n: usize, text: []const u8) DecodeError![n]u8 {
    if (text.len != 2 * n) return error.BadReceipt;
    for (text) |ch| if (!((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'))) return error.BadReceipt;
    var out: [n]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, text) catch return error.BadReceipt;
    return out;
}

fn tag(comptime E: type, text: []const u8) DecodeError!E {
    return std.meta.stringToEnum(E, text) orelse error.BadReceipt;
}

/// Reads a receipt into `a`, refusing unknown fields, non-canonical hex and stray indices; rc.check verifies it.
pub fn decode(a: Allocator, raw: []const u8) DecodeError!rc.Receipt {
    const jr = json_typed.parseFromSliceLeaky(JsonReceipt, a, raw, .{ .ignore_unknown_fields = false }) catch return error.BadReceipt;
    const sources = try a.alloc(rc.Source, jr.sources.len);
    for (jr.sources, sources) |j, *s| s.* = .{
        .label = j.label,
        .url = j.url,
        .model = j.model,
        .prompt_sha256 = try dig(j.prompt_sha256),
        .max_tokens = j.max_tokens,
        .concurrency = j.concurrency,
        .verdict = j.verdict,
        .seal_sha256 = try dig(j.seal_sha256),
    };
    const leaves = try a.alloc(rc.Leaf, jr.leaves.len);
    for (jr.leaves) |j| if (j.source >= jr.sources.len) return error.BadReceipt;
    for (jr.leaves, leaves) |j, *l| l.* = .{
        .source = j.source,
        .check = seal.CheckName.parse(j.check) orelse return error.BadReceipt,
        .role = try tag(rc.Role, j.role),
        .concurrency = j.concurrency,
        .drafted = j.drafted,
        .token_count = j.token_count,
        .token_sha256 = try dig(j.token_sha256),
        .content_sha256 = try dig(j.content_sha256),
        .logit_sha256 = if (j.logit_sha256) |t| try dig(t) else null,
    };
    const claims = try a.alloc(rc.Claim, jr.claims.len);
    for (jr.claims, claims) |j, *c| {
        c.* = .{ .axis = try tag(rc.Axis, j.axis), .left = j.left, .right = j.right, .status = try tag(rc.Status, j.status) };
        if (c.left >= leaves.len or c.right >= leaves.len) return error.BadReceipt;
    }
    return .{
        .schema_version = jr.schema_version,
        .prev_sha256 = try dig(jr.prev_sha256),
        .sources = sources,
        .leaves = leaves,
        .merkle_root = try dig(jr.merkle_root),
        .claims = claims,
        .verdict = try tag(rc.Verdict, jr.verdict),
        .receipt_sha256 = try dig(jr.receipt_sha256),
        .public_key = try fixed(32, jr.public_key),
        .signature = try fixed(64, jr.signature),
    };
}
