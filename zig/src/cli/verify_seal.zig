//! Bit-exactness verification data model, diff localization, and unkeyed SHA-256 self-digest seals.

const std = @import("std");
const verify_json = @import("verify_json.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const encodeJsonAlloc = verify_json.encodeJsonAlloc;
pub const verifySealJson = verify_json.verifySealJson;

pub const current_schema_version: u32 = 1;
const seal_domain = "tensorfold-exactness-seal-v1";

pub const CheckName = enum {
    repeat_deterministic,
    drafted_equals_plain,
    resumed_equals_fresh,
    concurrent_equals_solo,

    pub fn label(self: CheckName) []const u8 {
        return switch (self) {
            .repeat_deterministic => "repeat_deterministic",
            .drafted_equals_plain => "drafted_equals_plain",
            .resumed_equals_fresh => "resumed_equals_fresh",
            .concurrent_equals_solo => "concurrent_equals_solo",
        };
    }

    pub fn parse(text: []const u8) ?CheckName {
        if (std.mem.eql(u8, text, "repeat_deterministic") or std.mem.eql(u8, text, "repeat")) {
            return .repeat_deterministic;
        }
        if (std.mem.eql(u8, text, "drafted_equals_plain") or std.mem.eql(u8, text, "drafted")) {
            return .drafted_equals_plain;
        }
        if (std.mem.eql(u8, text, "resumed_equals_fresh") or std.mem.eql(u8, text, "resumed")) {
            return .resumed_equals_fresh;
        }
        if (std.mem.eql(u8, text, "concurrent_equals_solo") or std.mem.eql(u8, text, "concurrent")) {
            return .concurrent_equals_solo;
        }
        return null;
    }
};

/// How a reply proves its tokens: the complete ID list, or the server's full canonical digest of it.
pub const TokenEvidence = enum { token_ids, canonical_hash };

pub const Reply = struct {
    token_evidence: TokenEvidence,
    token_ids: []const u32 = &.{},
    token_sha256: [64]u8,
    content: []const u8 = "",
    content_sha256: [64]u8,
    logit_sha256: ?[64]u8 = null,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    /// Prompt tokens served from the cache; null when the reply does not report them.
    cached_tokens: ?u64 = null,
    finish_reason: ?[]const u8 = null,
    drafts_enabled: ?bool = null,
    drafted_tokens: ?u64 = null,
    accepted_tokens: ?u64 = null,
    /// The server's own decode seconds for this reply, in nanoseconds (`tensorfold.seconds`).
    decode_ns: ?u64 = null,
    /// When the client sent the request and read the whole reply, on one monotonic clock.
    sent_ns: ?u64 = null,
    received_ns: ?u64 = null,
    /// Logprob entries naming neither raw bytes nor a token ID: their identity is display text alone.
    logprob_unverified: u64 = 0,
};

pub const DiffKind = enum {
    token_mismatch,
    token_count_mismatch,
    token_sha_mismatch,
    content_mismatch,
    logit_sha_mismatch,
    empty_reply,
    request_error,
    missing_evidence,
    incomplete_reply,

    pub fn label(self: DiffKind) []const u8 {
        return switch (self) {
            .token_mismatch => "token_mismatch",
            .token_count_mismatch => "token_count_mismatch",
            .token_sha_mismatch => "token_sha_mismatch",
            .content_mismatch => "content_mismatch",
            .logit_sha_mismatch => "logit_sha_mismatch",
            .empty_reply => "empty_reply",
            .request_error => "request_error",
            .missing_evidence => "missing_evidence",
            .incomplete_reply => "incomplete_reply",
        };
    }

    pub fn parse(text: []const u8) ?DiffKind {
        if (std.mem.eql(u8, text, "token_mismatch")) return .token_mismatch;
        if (std.mem.eql(u8, text, "token_count_mismatch")) return .token_count_mismatch;
        if (std.mem.eql(u8, text, "token_sha_mismatch")) return .token_sha_mismatch;
        if (std.mem.eql(u8, text, "content_mismatch")) return .content_mismatch;
        if (std.mem.eql(u8, text, "logit_sha_mismatch")) return .logit_sha_mismatch;
        if (std.mem.eql(u8, text, "empty_reply")) return .empty_reply;
        if (std.mem.eql(u8, text, "request_error")) return .request_error;
        if (std.mem.eql(u8, text, "missing_evidence")) return .missing_evidence;
        if (std.mem.eql(u8, text, "incomplete_reply")) return .incomplete_reply;
        return null;
    }
};

pub const Diff = struct {
    kind: DiffKind,
    first_diff_index: ?usize = null,
    lane_index: ?u32 = null,
    expected_token: ?u32 = null,
    actual_token: ?u32 = null,
    expected_len: usize = 0,
    actual_len: usize = 0,
    expected_sha256: []const u8 = "",
    actual_sha256: []const u8 = "",
    detail: []const u8 = "",
};

pub const CheckResult = struct {
    name: CheckName,
    enabled: bool = true,
    passed: bool,
    runs: u32 = 2,
    token_count: usize = 0,
    token_diffs: usize = 0,
    baseline_token_sha256: []const u8 = "",
    candidate_token_sha256: []const u8 = "",
    baseline_content_sha256: []const u8 = "",
    candidate_content_sha256: []const u8 = "",
    baseline_logit_sha256: ?[]const u8 = null,
    candidate_logit_sha256: ?[]const u8 = null,
    cached_tokens: ?u64 = null,
    /// Equal replies without positive evidence that the checked mode ran: neither PASS nor FAIL.
    unproven: ?[]const u8 = null,
    fresh_cached_tokens: ?u64 = null,
    drafted_tokens: ?u64 = null,
    accepted_tokens: ?u64 = null,
    /// A lower bound on the decode time concurrent lanes provably shared, in nanoseconds.
    overlap_ns: ?u64 = null,
    diff: ?Diff = null,
};

/// How one enabled check counts toward the verdict.
pub const Outcome = enum { pass, fail, unproven };

/// A diff or token diff fails a check; equal replies without coverage evidence leave it unproven.
pub fn outcomeOf(c: CheckResult) Outcome {
    if (c.diff != null or c.token_diffs != 0) return .fail;
    if (c.unproven != null) return .unproven;
    return if (c.passed) .pass else .fail;
}

pub const SealReceipt = struct {
    schema_version: u32 = current_schema_version,
    verdict: []const u8,
    url: []const u8,
    model: []const u8,
    prompt_sha256: [64]u8,
    max_tokens: u32,
    concurrency: u32,
    checks_enabled: u32,
    checks_passed: u32,
    checks_failed: u32,
    total_token_diffs: usize,
    checks: []const CheckResult,
    seal_sha256: [64]u8,
};

pub const CompareOutcome = struct {
    token_diffs: usize = 0,
    diff: ?Diff = null,
};

pub const VerifySealStatus = enum {
    valid,
    invalid_json,
    unsupported_schema,
    seal_mismatch,
    verdict_inconsistent,
};

pub const VerifySealResult = struct {
    status: VerifySealStatus,
    verdict: []const u8 = "",
    expected_seal: [64]u8 = @splat('0'),
    claimed_seal: []const u8 = "",
    detail: []const u8 = "",
};

/// Computes lowercase hex SHA-256 of arbitrary bytes.
pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var h = Sha256.init(.{});
    h.update(bytes);
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

/// Computes canonical server-compatible token SHA-256 (SHA-256 of comma-joined decimal token IDs).
pub fn tokenIdsSha256Hex(token_ids: []const u32) [64]u8 {
    var h = Sha256.init(.{});
    var buf: [16]u8 = undefined;
    for (token_ids, 0..) |id, idx| {
        if (idx > 0) h.update(",");
        const digits = std.fmt.bufPrint(&buf, "{d}", .{id}) catch unreachable;
        h.update(digits);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

/// Validates a 64-character lowercase hexadecimal digest string.
pub fn isLowerHex64(text: []const u8) bool {
    if (text.len != 64) return false;
    for (text) |ch| {
        const ok = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f');
        if (!ok) return false;
    }
    return true;
}

fn coversTokens(r: Reply) bool {
    if (r.completion_tokens == 0) return false;
    return switch (r.token_evidence) {
        .token_ids => r.token_ids.len == r.completion_tokens,
        .canonical_hash => true,
    };
}

fn tokenless(r: Reply) bool {
    return r.completion_tokens == 0 or (r.token_evidence == .token_ids and r.token_ids.len == 0);
}

/// A pair qualifies only on token evidence covering every reported token, plus logprobs for both when requested.
pub fn requireEvidence(expected: Reply, actual: Reply, need_logprobs: bool, lane_index: ?u32) ?Diff {
    const tokens_ok = coversTokens(expected) and coversTokens(actual);
    const logprobs_ok = !need_logprobs or (expected.logit_sha256 != null and actual.logit_sha256 != null);
    if (tokens_ok and logprobs_ok) return null;
    return .{
        .kind = .missing_evidence,
        .lane_index = lane_index,
        .expected_len = expected.token_ids.len,
        .actual_len = actual.token_ids.len,
        .detail = if (tokens_ok) "requested logprobs are missing" else "token evidence does not cover every token",
    };
}

fn missingDraftDiff(expected: Reply, actual: Reply, detail: []const u8) Diff {
    return .{
        .kind = .missing_evidence,
        .expected_len = expected.token_ids.len,
        .actual_len = actual.token_ids.len,
        .expected_sha256 = &expected.token_sha256,
        .actual_sha256 = &actual.token_sha256,
        .detail = detail,
    };
}

/// Draft verification fails closed unless the candidate actually ran drafting and the baseline did not.
pub fn requireDraftEvidence(plain: Reply, drafted: Reply) ?Diff {
    if (drafted.drafts_enabled == false) return missingDraftDiff(plain, drafted, "server has drafting disabled");
    const count = drafted.drafted_tokens orelse return missingDraftDiff(plain, drafted, "missing speculative.drafted telemetry");
    if (count == 0) return missingDraftDiff(plain, drafted, "zero tokens drafted; drafting was inactive");
    if ((drafted.accepted_tokens orelse 0) > count) {
        return missingDraftDiff(plain, drafted, "speculative.accepted exceeds speculative.drafted");
    }
    if (plain.drafts_enabled == true or (plain.drafted_tokens orelse 0) > 0) {
        return missingDraftDiff(plain, drafted, "baseline plain request unexpectedly used drafting");
    }
    return null;
}

/// Compares baseline vs candidate byte-for-byte: tokens, token SHA-256, content bytes and the logprob digest.
pub fn compareReplies(expected: Reply, actual: Reply, lane_index: ?u32) CompareOutcome {
    // a reply without tokens is empty whatever its content: equal text never stands in for an equal token stream
    if (tokenless(expected) or tokenless(actual)) {
        return .{
            .token_diffs = 1,
            .diff = .{
                .kind = .empty_reply,
                .lane_index = lane_index,
                .expected_len = expected.token_ids.len,
                .actual_len = actual.token_ids.len,
                .expected_sha256 = &expected.token_sha256,
                .actual_sha256 = &actual.token_sha256,
                .detail = "server returned an empty reply",
            },
        };
    }

    if (expected.token_ids.len > 0 or actual.token_ids.len > 0) {
        const min_len = @min(expected.token_ids.len, actual.token_ids.len);
        var diffs: usize = 0;
        var first_idx: ?usize = null;
        for (0..min_len) |i| {
            if (expected.token_ids[i] != actual.token_ids[i]) {
                diffs += 1;
                if (first_idx == null) first_idx = i;
            }
        }
        const len_diff = @max(expected.token_ids.len, actual.token_ids.len) - min_len;
        diffs += len_diff;
        if (first_idx) |idx| {
            return .{
                .token_diffs = diffs,
                .diff = .{
                    .kind = .token_mismatch,
                    .first_diff_index = idx,
                    .lane_index = lane_index,
                    .expected_token = expected.token_ids[idx],
                    .actual_token = actual.token_ids[idx],
                    .expected_len = expected.token_ids.len,
                    .actual_len = actual.token_ids.len,
                    .expected_sha256 = &expected.token_sha256,
                    .actual_sha256 = &actual.token_sha256,
                    .detail = "token IDs diverged",
                },
            };
        }
        if (len_diff > 0) {
            return .{
                .token_diffs = diffs,
                .diff = .{
                    .kind = .token_count_mismatch,
                    .first_diff_index = min_len,
                    .lane_index = lane_index,
                    .expected_len = expected.token_ids.len,
                    .actual_len = actual.token_ids.len,
                    .expected_sha256 = &expected.token_sha256,
                    .actual_sha256 = &actual.token_sha256,
                    .detail = "token count diverged",
                },
            };
        }
    }

    if (expected.completion_tokens != actual.completion_tokens) {
        return .{
            .token_diffs = 1,
            .diff = .{
                .kind = .token_count_mismatch,
                .lane_index = lane_index,
                .expected_len = @intCast(expected.completion_tokens),
                .actual_len = @intCast(actual.completion_tokens),
                .expected_sha256 = &expected.token_sha256,
                .actual_sha256 = &actual.token_sha256,
                .detail = "completion token count diverged",
            },
        };
    }

    if (!std.mem.eql(u8, &expected.token_sha256, &actual.token_sha256)) {
        return .{
            .token_diffs = 1,
            .diff = .{
                .kind = .token_sha_mismatch,
                .lane_index = lane_index,
                .expected_len = expected.token_ids.len,
                .actual_len = actual.token_ids.len,
                .expected_sha256 = &expected.token_sha256,
                .actual_sha256 = &actual.token_sha256,
                .detail = "token SHA-256 digest diverged",
            },
        };
    }

    if (!std.mem.eql(u8, expected.content, actual.content) or
        !std.mem.eql(u8, &expected.content_sha256, &actual.content_sha256))
    {
        const min_bytes = @min(expected.content.len, actual.content.len);
        var byte_idx: usize = min_bytes;
        for (0..min_bytes) |i| {
            if (expected.content[i] != actual.content[i]) {
                byte_idx = i;
                break;
            }
        }
        return .{
            .token_diffs = 1,
            .diff = .{
                .kind = .content_mismatch,
                .first_diff_index = byte_idx,
                .lane_index = lane_index,
                .expected_len = expected.content.len,
                .actual_len = actual.content.len,
                .expected_sha256 = &expected.content_sha256,
                .actual_sha256 = &actual.content_sha256,
                .detail = "reply content bytes diverged",
            },
        };
    }

    if (expected.logit_sha256 != null or actual.logit_sha256 != null) {
        const exp_l: []const u8 = if (expected.logit_sha256) |*l| l else "";
        const act_l: []const u8 = if (actual.logit_sha256) |*l| l else "";
        if (!std.mem.eql(u8, exp_l, act_l)) {
            return .{
                .token_diffs = 1,
                .diff = .{
                    .kind = .logit_sha_mismatch,
                    .lane_index = lane_index,
                    .expected_len = expected.token_ids.len,
                    .actual_len = actual.token_ids.len,
                    .expected_sha256 = exp_l,
                    .actual_sha256 = act_l,
                    .detail = "logprob evidence digest diverged",
                },
            };
        }
    }

    return .{ .token_diffs = 0, .diff = null };
}

fn hashBytes(h: *Sha256, tag: []const u8, bytes: []const u8) void {
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, tag.len, .little);
    h.update(&len_buf);
    h.update(tag);
    std.mem.writeInt(u64, &len_buf, bytes.len, .little);
    h.update(&len_buf);
    h.update(bytes);
}

fn hashU64(h: *Sha256, tag: []const u8, val: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, val, .little);
    hashBytes(h, tag, &buf);
}

fn hashBool(h: *Sha256, tag: []const u8, val: bool) void {
    const b = [_]u8{if (val) 1 else 0};
    hashBytes(h, tag, &b);
}

fn hashOptStr(h: *Sha256, tag: []const u8, val: ?[]const u8) void {
    if (val) |s| {
        hashBool(h, tag, true);
        hashBytes(h, tag, s);
    } else {
        hashBool(h, tag, false);
    }
}

fn hashOptU64(h: *Sha256, tag: []const u8, val: ?u64) void {
    if (val) |v| {
        hashBool(h, tag, true);
        hashU64(h, tag, v);
    } else {
        hashBool(h, tag, false);
    }
}

/// Computes the domain-separated canonical SHA-256 seal digest binding every field of a SealReceipt.
pub fn computeSealSha256(r: SealReceipt) [64]u8 {
    var h = Sha256.init(.{});
    hashBytes(&h, "domain", seal_domain);
    hashU64(&h, "schema_version", r.schema_version);
    hashBytes(&h, "verdict", r.verdict);
    hashBytes(&h, "url", r.url);
    hashBytes(&h, "model", r.model);
    hashBytes(&h, "prompt_sha256", &r.prompt_sha256);
    hashU64(&h, "max_tokens", r.max_tokens);
    hashU64(&h, "concurrency", r.concurrency);
    hashU64(&h, "checks_enabled", r.checks_enabled);
    hashU64(&h, "checks_passed", r.checks_passed);
    hashU64(&h, "checks_failed", r.checks_failed);
    hashU64(&h, "total_token_diffs", r.total_token_diffs);
    hashU64(&h, "checks_len", r.checks.len);
    for (r.checks) |c| {
        hashBytes(&h, "check.name", c.name.label());
        hashBool(&h, "check.enabled", c.enabled);
        hashBool(&h, "check.passed", c.passed);
        hashU64(&h, "check.runs", c.runs);
        hashU64(&h, "check.token_count", c.token_count);
        hashU64(&h, "check.token_diffs", c.token_diffs);
        hashBytes(&h, "check.baseline_token_sha256", c.baseline_token_sha256);
        hashBytes(&h, "check.candidate_token_sha256", c.candidate_token_sha256);
        hashBytes(&h, "check.baseline_content_sha256", c.baseline_content_sha256);
        hashBytes(&h, "check.candidate_content_sha256", c.candidate_content_sha256);
        hashOptStr(&h, "check.baseline_logit_sha256", c.baseline_logit_sha256);
        hashOptStr(&h, "check.candidate_logit_sha256", c.candidate_logit_sha256);
        hashOptU64(&h, "check.cached_tokens", c.cached_tokens);
        // coverage fields came after schema 1's first seals: each is bound only when set, so those still verify
        if (c.unproven) |u| hashBytes(&h, "check.unproven", u);
        if (c.fresh_cached_tokens) |v| hashU64(&h, "check.fresh_cached_tokens", v);
        if (c.drafted_tokens) |v| hashU64(&h, "check.drafted_tokens", v);
        if (c.accepted_tokens) |v| hashU64(&h, "check.accepted_tokens", v);
        if (c.overlap_ns) |v| hashU64(&h, "check.overlap_ns", v);
        if (c.diff) |d| {
            hashBool(&h, "check.has_diff", true);
            hashBytes(&h, "diff.kind", d.kind.label());
            hashOptU64(&h, "diff.first_diff_index", if (d.first_diff_index) |i| @as(u64, i) else null);
            hashOptU64(&h, "diff.lane_index", if (d.lane_index) |i| @as(u64, i) else null);
            hashOptU64(&h, "diff.expected_token", if (d.expected_token) |t| @as(u64, t) else null);
            hashOptU64(&h, "diff.actual_token", if (d.actual_token) |t| @as(u64, t) else null);
            hashU64(&h, "diff.expected_len", d.expected_len);
            hashU64(&h, "diff.actual_len", d.actual_len);
            hashBytes(&h, "diff.expected_sha256", d.expected_sha256);
            hashBytes(&h, "diff.actual_sha256", d.actual_sha256);
            hashBytes(&h, "diff.detail", d.detail);
        } else {
            hashBool(&h, "check.has_diff", false);
        }
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

/// Builds a finalized SealReceipt: counts, a PASS, FAIL or UNPROVEN verdict, and seal_sha256.
pub fn buildReceipt(
    url: []const u8,
    model: []const u8,
    prompt_sha256: [64]u8,
    max_tokens: u32,
    concurrency: u32,
    checks: []const CheckResult,
) SealReceipt {
    var enabled: u32 = 0;
    var passed: u32 = 0;
    var failed: u32 = 0;
    var total_diffs: usize = 0;
    for (checks) |c| {
        if (!c.enabled) continue;
        enabled += 1;
        // saturates: a crafted seal can hold counts whose sum passes 2^64
        total_diffs +|= c.token_diffs;
        switch (outcomeOf(c)) {
            .pass => passed += 1,
            .fail => failed += 1,
            .unproven => {},
        }
    }
    const any_fail = enabled == 0 or failed > 0 or total_diffs > 0;
    var receipt: SealReceipt = .{
        .schema_version = current_schema_version,
        .verdict = if (any_fail) "FAIL" else if (passed < enabled) "UNPROVEN" else "PASS",
        .url = url,
        .model = model,
        .prompt_sha256 = prompt_sha256,
        .max_tokens = max_tokens,
        .concurrency = concurrency,
        .checks_enabled = enabled,
        .checks_passed = passed,
        .checks_failed = failed,
        .total_token_diffs = total_diffs,
        .checks = checks,
        .seal_sha256 = @splat('0'),
    };
    receipt.seal_sha256 = computeSealSha256(receipt);
    return receipt;
}
