//! JSON serialization and self-digest checks for `tensorfold verify` exactness seals (integrity, not authorship).

const std = @import("std");
const seal = @import("verify_seal.zig");
const json_typed = @import("core").json_typed;
const Allocator = std.mem.Allocator;

pub const JsonDiff = struct {
    kind: []const u8,
    first_diff_index: ?usize = null,
    lane_index: ?u32 = null,
    expected_token: ?u32 = null,
    actual_token: ?u32 = null,
    expected_len: usize,
    actual_len: usize,
    expected_sha256: []const u8,
    actual_sha256: []const u8,
    detail: []const u8,
};

pub const JsonCheck = struct {
    name: []const u8,
    enabled: bool,
    passed: bool,
    runs: u32,
    token_count: usize,
    token_diffs: usize,
    baseline_token_sha256: []const u8,
    candidate_token_sha256: []const u8,
    baseline_content_sha256: []const u8,
    candidate_content_sha256: []const u8,
    baseline_logit_sha256: ?[]const u8 = null,
    candidate_logit_sha256: ?[]const u8 = null,
    cached_tokens: ?u64 = null,
    unproven: ?[]const u8 = null,
    fresh_cached_tokens: ?u64 = null,
    drafted_tokens: ?u64 = null,
    accepted_tokens: ?u64 = null,
    overlap_ns: ?u64 = null,
    diff: ?JsonDiff = null,
};

pub const JsonReceipt = struct {
    schema_version: u32,
    verdict: []const u8,
    url: []const u8,
    model: []const u8,
    prompt_sha256: []const u8,
    max_tokens: u32,
    concurrency: u32,
    checks_enabled: u32,
    checks_passed: u32,
    checks_failed: u32,
    total_token_diffs: usize,
    checks: []const JsonCheck,
    seal_sha256: []const u8,
};

/// Serializes a SealReceipt as indented JSON suitable for stdout or saving to disk.
pub fn encodeJsonAlloc(a: Allocator, r: seal.SealReceipt) ![]u8 {
    var list: std.ArrayList(JsonCheck) = .empty;
    defer list.deinit(a);
    for (r.checks) |c| {
        const jd: ?JsonDiff = if (c.diff) |d| .{
            .kind = d.kind.label(),
            .first_diff_index = d.first_diff_index,
            .lane_index = d.lane_index,
            .expected_token = d.expected_token,
            .actual_token = d.actual_token,
            .expected_len = d.expected_len,
            .actual_len = d.actual_len,
            .expected_sha256 = d.expected_sha256,
            .actual_sha256 = d.actual_sha256,
            .detail = d.detail,
        } else null;
        try list.append(a, .{
            .name = c.name.label(),
            .enabled = c.enabled,
            .passed = c.passed,
            .runs = c.runs,
            .token_count = c.token_count,
            .token_diffs = c.token_diffs,
            .baseline_token_sha256 = c.baseline_token_sha256,
            .candidate_token_sha256 = c.candidate_token_sha256,
            .baseline_content_sha256 = c.baseline_content_sha256,
            .candidate_content_sha256 = c.candidate_content_sha256,
            .baseline_logit_sha256 = c.baseline_logit_sha256,
            .candidate_logit_sha256 = c.candidate_logit_sha256,
            .cached_tokens = c.cached_tokens,
            .unproven = c.unproven,
            .fresh_cached_tokens = c.fresh_cached_tokens,
            .drafted_tokens = c.drafted_tokens,
            .accepted_tokens = c.accepted_tokens,
            .overlap_ns = c.overlap_ns,
            .diff = jd,
        });
    }
    const payload: JsonReceipt = .{
        .schema_version = r.schema_version,
        .verdict = r.verdict,
        .url = r.url,
        .model = r.model,
        .prompt_sha256 = &r.prompt_sha256,
        .max_tokens = r.max_tokens,
        .concurrency = r.concurrency,
        .checks_enabled = r.checks_enabled,
        .checks_passed = r.checks_passed,
        .checks_failed = r.checks_failed,
        .total_token_diffs = r.total_token_diffs,
        .checks = list.items,
        .seal_sha256 = &r.seal_sha256,
    };
    return std.json.Stringify.valueAlloc(a, payload, .{ .whitespace = .indent_2 });
}

/// Parses a JSON exactness seal and recomputes its unkeyed SHA-256 self-digest, catching edits that leave it stale.
pub fn verifySealJson(a: Allocator, raw: []const u8) !seal.VerifySealResult {
    const parsed = json_typed.parseFromSlice(JsonReceipt, a, raw, .{ .ignore_unknown_fields = false }) catch {
        return .{ .status = .invalid_json, .detail = "failed to parse exactness seal JSON" };
    };
    defer parsed.deinit();
    const jr = parsed.value;
    if (jr.schema_version != seal.current_schema_version) {
        return .{ .status = .unsupported_schema, .detail = "unsupported exactness seal schema_version" };
    }
    if (!seal.isLowerHex64(jr.prompt_sha256) or !seal.isLowerHex64(jr.seal_sha256)) {
        return .{ .status = .invalid_json, .detail = "prompt_sha256 or seal_sha256 is not a valid 64-char hex digest" };
    }

    var checks = try a.alloc(seal.CheckResult, jr.checks.len);
    defer a.free(checks);
    for (jr.checks, 0..) |jc, i| {
        const name = seal.CheckName.parse(jc.name) orelse {
            return .{ .status = .invalid_json, .detail = "unknown check name in seal JSON" };
        };
        const diff: ?seal.Diff = if (jc.diff) |jd| .{
            .kind = seal.DiffKind.parse(jd.kind) orelse {
                return .{ .status = .invalid_json, .detail = "unknown diff kind in seal JSON" };
            },
            .first_diff_index = jd.first_diff_index,
            .lane_index = jd.lane_index,
            .expected_token = jd.expected_token,
            .actual_token = jd.actual_token,
            .expected_len = jd.expected_len,
            .actual_len = jd.actual_len,
            .expected_sha256 = jd.expected_sha256,
            .actual_sha256 = jd.actual_sha256,
            .detail = jd.detail,
        } else null;
        checks[i] = .{
            .name = name,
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
            .diff = diff,
        };
    }

    var prompt_sha: [64]u8 = undefined;
    @memcpy(&prompt_sha, jr.prompt_sha256);
    var claimed_sha: [64]u8 = undefined;
    @memcpy(&claimed_sha, jr.seal_sha256);

    const reconstructed: seal.SealReceipt = .{
        .schema_version = jr.schema_version,
        .verdict = jr.verdict,
        .url = jr.url,
        .model = jr.model,
        .prompt_sha256 = prompt_sha,
        .max_tokens = jr.max_tokens,
        .concurrency = jr.concurrency,
        .checks_enabled = jr.checks_enabled,
        .checks_passed = jr.checks_passed,
        .checks_failed = jr.checks_failed,
        .total_token_diffs = jr.total_token_diffs,
        .checks = checks,
        .seal_sha256 = claimed_sha,
    };
    const expected = seal.computeSealSha256(reconstructed);
    if (!std.mem.eql(u8, &expected, jr.seal_sha256)) {
        return .{
            .status = .seal_mismatch,
            .verdict = try a.dupe(u8, jr.verdict),
            .expected_seal = expected,
            .claimed_seal = try a.dupe(u8, jr.seal_sha256),
            .detail = "seal_sha256 digest mismatch: receipt contents were modified",
        };
    }

    // Cross-check internal verdict arithmetic even if someone recomputed a forged hash with inconsistent counts.
    const recomputed = seal.buildReceipt(jr.url, jr.model, prompt_sha, jr.max_tokens, jr.concurrency, checks);
    const counts_ok = recomputed.checks_enabled == jr.checks_enabled and
        recomputed.checks_passed == jr.checks_passed and
        recomputed.checks_failed == jr.checks_failed and
        recomputed.total_token_diffs == jr.total_token_diffs and
        std.mem.eql(u8, recomputed.verdict, jr.verdict);
    if (!counts_ok) {
        return .{
            .status = .verdict_inconsistent,
            .verdict = try a.dupe(u8, jr.verdict),
            .expected_seal = expected,
            .claimed_seal = try a.dupe(u8, jr.seal_sha256),
            .detail = "verdict or check counters are inconsistent with per-check results",
        };
    }

    return .{
        .status = .valid,
        .verdict = try a.dupe(u8, jr.verdict),
        .expected_seal = expected,
        .claimed_seal = try a.dupe(u8, jr.seal_sha256),
        .detail = "exactness seal SHA-256 verified",
    };
}
