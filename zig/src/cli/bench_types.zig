//! Data types, deterministic prompt generation, statistics math, and secret scrubbing for `tensorfold bench`.

const std = @import("std");
const bench_args = @import("bench_args.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const schema_version: u32 = 1;
pub const suite_spec_version = "tensorfold-bench-suite-v1";
pub const report_kind = "tensorfold-bench-v1";

pub const Message = struct {
    role: []const u8,
    content: []const u8,
};

pub const TokenEvidence = enum {
    token_ids,
    canonical_hash,
    content_only,

    pub fn label(self: TokenEvidence) []const u8 {
        return switch (self) {
            .token_ids => "token_ids",
            .canonical_hash => "canonical_hash",
            .content_only => "content_only",
        };
    }
};

pub const TargetInfo = struct {
    url: []const u8,
    model: []const u8 = "",
    version: []const u8 = "unknown",
    backend: []const u8 = "unknown",
    device: []const u8 = "unknown",
    max_batch_size: ?u32 = null,
    peak_memory_bytes: ?u64 = null,
    active_memory_bytes: ?u64 = null,
    memory_limit_bytes: ?u64 = null,
    revision: ?[]const u8 = null,
    config_sha256: ?[]const u8 = null,
    tokenizer_sha256: ?[]const u8 = null,
    quantization: ?[]const u8 = null,
    cpu_model: ?[]const u8 = null,
    gpu_name: ?[]const u8 = null,
    gpu_count: ?u32 = null,
    system_memory_bytes: ?u64 = null,
    health_ok: bool = false,
};

pub const PrefillCase = struct {
    name: []const u8,
    target_prompt_tokens: u32,
    prompt_tokens: ?u64 = null,
    cached_tokens: u64 = 0,
    uncached_prompt_tokens: ?u64 = null,
    ttft_ms: f64 = 0,
    prefill_ms: f64 = 0,
    prefill_tok_s: ?f64 = null,
    timing_source: []const u8 = "client_ttft",
    token_sha256: []const u8 = "",
    ok: bool = false,
    error_detail: ?[]const u8 = null,
};

pub const DecodeCase = struct {
    name: []const u8,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    ttft_ms: f64 = 0,
    decode_ms: ?f64 = null,
    decode_tok_s: ?f64 = null,
    server_decode_tok_s: ?f64 = null,
    itl_p50_ms: ?f64 = null,
    itl_p95_ms: ?f64 = null,
    itl_mean_ms: ?f64 = null,
    token_sha256: []const u8 = "",
    content_sha256: []const u8 = "",
    token_evidence: TokenEvidence = .content_only,
    drafts_enabled: ?bool = null,
    spec_rounds: ?u64 = null,
    spec_drafted: ?u64 = null,
    spec_accepted: ?u64 = null,
    ok: bool = false,
    error_detail: ?[]const u8 = null,
};

pub const ConcurrencyLevel = struct {
    concurrency: u32,
    requests_total: u32 = 0,
    requests_ok: u32 = 0,
    requests_failed: u32 = 0,
    retries: u32 = 0,
    wall_ms: f64 = 0,
    total_completion_tokens: u64 = 0,
    aggregate_tok_s: f64 = 0,
    per_stream_tok_s: ?f64 = null,
    ttft_p50_ms: f64 = 0,
    ttft_p95_ms: f64 = 0,
    e2e_p50_ms: f64 = 0,
    e2e_p95_ms: f64 = 0,
    first_error: ?[]const u8 = null,
};

pub const CacheCase = struct {
    prompt_tokens_cold: u64 = 0,
    prompt_tokens_warm: u64 = 0,
    cached_tokens: u64 = 0,
    cache_hit_ratio: f64 = 0,
    cold_ttft_ms: f64 = 0,
    warm_ttft_ms: f64 = 0,
    ttft_speedup: f64 = 0,
    cold_token_sha256: []const u8 = "",
    warm_token_sha256: []const u8 = "",
    token_parity: bool = false,
    used_cache_salt: bool = false,
    ok: bool = false,
    error_detail: ?[]const u8 = null,
};

pub const ExactnessCheck = struct {
    name: []const u8,
    passed: bool,
    status: []const u8,
    token_count: u64 = 0,
    baseline_sha256: []const u8 = "",
    candidate_sha256: []const u8 = "",
    baseline_tok_s: ?f64 = null,
    candidate_tok_s: ?f64 = null,
    speedup: ?f64 = null,
    drafts_active: ?bool = null,
    detail: ?[]const u8 = null,
};

pub const ExactnessSummary = struct {
    exact: bool = true,
    checks_total: u32 = 0,
    checks_passed: u32 = 0,
    checks_failed: u32 = 0,
    token_sha256: []const u8 = "",
    checks: []const ExactnessCheck = &.{},
};

pub const BenchReport = struct {
    run_id: []const u8,
    tensorfold_version: []const u8,
    suite: bench_args.SuiteKind,
    suite_sha256: [64]u8,
    seed: u64,
    max_tokens: u32,
    timeout_s: u32,
    command: []const u8,
    created_at_s: i64,
    finished_at_s: i64,
    target: TargetInfo,
    compare_url: ?[]const u8 = null,
    prefill: []const PrefillCase = &.{},
    decode: ?DecodeCase = null,
    concurrency: []const ConcurrencyLevel = &.{},
    cache: ?CacheCase = null,
    exactness: ?ExactnessSummary = null,
    errors: u32 = 0,
    token_sha256: []const u8 = "",
    exact: ?bool = null,
    verdict: []const u8 = "PASS",
    notes: []const []const u8 = &.{},
};

/// Computes lowercase hex SHA-256 of arbitrary bytes.
pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// Computes canonical SHA-256 over comma-joined decimal token IDs (identical to `tensorfold verify`).
pub fn tokenIdsSha256Hex(ids: []const u32) [64]u8 {
    var h = Sha256.init(.{});
    var num_buf: [16]u8 = undefined;
    for (ids, 0..) |id, idx| {
        if (idx > 0) h.update(",");
        const s = std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch unreachable;
        h.update(s);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

/// True when `text` is a 64-character lowercase hexadecimal digest.
pub fn isLowerHex64(text: []const u8) bool {
    if (text.len != 64) return false;
    for (text) |ch| {
        const ok = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f');
        if (!ok) return false;
    }
    return true;
}

/// Linear-interpolated percentile `q` in `[0, 1]` over a slice (sorts a scratch copy in `a`).
pub fn percentile(a: Allocator, values: []const f64, q: f64) Allocator.Error!f64 {
    if (values.len == 0) return 0;
    const sorted = try a.dupe(f64, values);
    defer a.free(sorted);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    if (sorted.len == 1) return sorted[0];
    const clamped = @min(@max(q, 0.0), 1.0);
    const pos = @as(f64, @floatFromInt(sorted.len - 1)) * clamped;
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(lo + 1, sorted.len - 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

pub fn mean(values: []const f64) f64 {
    if (values.len == 0) return 0;
    var sum: f64 = 0;
    for (values) |v| sum += v;
    return sum / @as(f64, @floatFromInt(values.len));
}

/// Scrubs every non-empty secret value from `text`, replacing occurrences with `[REDACTED]`.
pub fn scrubSecrets(a: Allocator, text: []const u8, secrets: []const []const u8) Allocator.Error![]u8 {
    var current = try a.dupe(u8, text);
    for (secrets) |secret| {
        if (secret.len == 0) continue;
        if (std.mem.indexOf(u8, current, secret) == null) continue;
        var out: std.Io.Writer.Allocating = .init(a);
        errdefer out.deinit();
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, current, pos, secret)) |hit| {
            out.writer.writeAll(current[pos..hit]) catch return error.OutOfMemory;
            out.writer.writeAll("[REDACTED]") catch return error.OutOfMemory;
            pos = hit + secret.len;
        }
        out.writer.writeAll(current[pos..]) catch return error.OutOfMemory;
        a.free(current);
        current = try out.toOwnedSlice();
    }
    return current;
}

const corpus_sentences = [_][]const u8{
    "Deterministic inference records every token digest so repeated runs prove identical output across hardware.",
    "Cold prefill measures uncached prompt ingestion bandwidth before the first generated token leaves the server.",
    "Sustained single-stream decode tracks inter-token latency percentiles across continuous generation rounds.",
    "Concurrent serving aggregates throughput while counting every timed-out or refused request without omission.",
    "Prefix-cache reuse compares cold turn latency against warm turn resumption on a shared multi-turn context.",
    "Speculative decoding must match plain greedy decoding token for token under canonical SHA-256 verification.",
    "Memory headroom determines batch admission, prompt-cache capacity, and steady-state serving stability.",
    "Reproducible receipts bind software version, model revision, precision, and exact flags to every measurement.",
};

/// Generates a deterministic fixed-seed prompt sized to approximately `target_tokens` tokens (~4 chars/token).
pub fn generatePrompt(a: Allocator, seed: u64, tag: []const u8, target_tokens: u32) Allocator.Error![]u8 {
    const target_bytes: usize = @as(usize, target_tokens) * 4;
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    w.print(
        "Benchmark case {s} (seed={d}, target_tokens={d}). Read the technical log below and summarize the key invariant in one sentence.\n\n",
        .{ tag, seed, target_tokens },
    ) catch return error.OutOfMemory;
    var state: u64 = seed ^ 0x9e3779b97f4a7c15;
    for (tag) |b| state = (state *% 6364136223846793005) +% b +% 1;
    var block: u32 = 0;
    while (out.written().len + 96 < target_bytes) : (block += 1) {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const idx: usize = @intCast((state >> 32) % corpus_sentences.len);
        const code: u32 = @intCast((state >> 16) & 0xffff);
        w.print("[entry-{d:0>4}-{x:0>4}] {s}\n", .{ block, code, corpus_sentences[idx] }) catch {
            return error.OutOfMemory;
        };
    }
    w.writeAll("\nAnswer concisely in plain text.") catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

pub const decode_prompt =
    "Explain step by step how attention key-value caching avoids recomputing earlier token projections during " ++
    "autoregressive decoding, then trace a four-token example with clear numbered steps.";

pub const exactness_prompt =
    "Write a concise, deterministic four-step explanation of how SHA-256 hashes a 512-bit message block " ++
    "using message schedule expansion and compression rounds.";

pub const cache_fixed_ack =
    "Acknowledged: the shared technical context is loaded and ready for follow-up questions.";

pub const cache_followup_prompt =
    "Summarize the core deterministic verification invariant from the shared context in two concise sentences.";

/// Generates a deterministic per-lane prompt for concurrent multi-stream benchmarks.
pub fn generateLanePrompt(a: Allocator, seed: u64, concurrency: u32, lane: u32) Allocator.Error![]u8 {
    var state: u64 = seed ^ (@as(u64, concurrency) << 16) ^ lane;
    state = state *% 6364136223846793005 +% 1442695040888963407;
    const idx: usize = @intCast((state >> 32) % corpus_sentences.len);
    return std.fmt.allocPrint(
        a,
        "Concurrent lane {d}/{d} (seed={d}): {s} Explain this principle in structured technical prose.",
        .{ lane + 1, concurrency, seed, corpus_sentences[idx] },
    );
}

/// Computes a deterministic SHA-256 digest binding suite spec, seed, sizes, concurrency levels, and max tokens.
pub fn computeSuiteSha256(opts: bench_args.Options) [64]u8 {
    var h = Sha256.init(.{});
    var buf: [64]u8 = undefined;
    h.update(suite_spec_version);
    h.update("\x00");
    h.update(opts.suite.label());
    h.update("\x00");
    h.update(std.fmt.bufPrint(&buf, "seed={d};max={d};pt=", .{ opts.seed, opts.max_tokens }) catch unreachable);
    for (opts.prompt_tokens, 0..) |pt, idx| {
        if (idx > 0) h.update(",");
        h.update(std.fmt.bufPrint(&buf, "{d}", .{pt}) catch unreachable);
    }
    h.update(";cc=");
    for (opts.concurrency, 0..) |cc, idx| {
        if (idx > 0) h.update(",");
        h.update(std.fmt.bufPrint(&buf, "{d}", .{cc}) catch unreachable);
    }
    h.update("\x00");
    h.update(decode_prompt);
    h.update("\x00");
    h.update(exactness_prompt);
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}
