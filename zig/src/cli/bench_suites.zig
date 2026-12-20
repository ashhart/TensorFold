//! Benchmark suite executors (prefill, decode, concurrency, prefix cache, exactness) for `tensorfold bench`.

const std = @import("std");
const args_mod = @import("bench_args.zig");
const types = @import("bench_types.zig");
const client = @import("bench_client.zig");
const Allocator = std.mem.Allocator;

fn replyDecodeTokS(r: client.StreamReply) ?f64 {
    if (r.server_decode_tps) |tps| if (std.math.isFinite(tps) and tps > 0) return tps;
    const span = r.decode_span_ms orelse return null;
    if (!std.math.isFinite(span) or span <= 0 or r.completion_tokens == 0) return null;
    const count = if (r.deliveries >= 2 and r.completion_tokens > 1) r.completion_tokens - 1 else r.completion_tokens;
    return @as(f64, @floatFromInt(count)) / (span / 1000.0);
}

fn callWithSaltFallback(
    a: Allocator,
    transport: client.Transport,
    req_in: client.ChatRequest,
    used_salt: *bool,
) client.ChatOutcome {
    var req = req_in;
    const first = transport.chat(a, req);
    if (first.err) |e| if (e == error.UnsupportedCacheSalt and req.cache_salt != null) {
        used_salt.* = false;
        req.cache_salt = null;
        return transport.chat(a, req);
    };
    return first;
}

fn outcomeErrorText(a: Allocator, outcome: client.ChatOutcome) []const u8 {
    if (outcome.detail) |d| if (d.len > 0) return d;
    if (outcome.err) |e| return a.dupe(u8, @errorName(e)) catch "request failed";
    return "request failed";
}

/// Runs cold prefill cases (`pp512`, `pp2048`, `pp8192`, ...) with unique per-run cache salt isolation.
pub fn runPrefill(
    a: Allocator,
    opts: args_mod.Options,
    model: []const u8,
    transport: client.Transport,
    run_nonce: []const u8,
    errors: *u32,
) Allocator.Error![]types.PrefillCase {
    var out: std.ArrayList(types.PrefillCase) = .empty;
    for (opts.prompt_tokens) |target_toks| {
        const name = try std.fmt.allocPrint(a, "pp{d}", .{target_toks});
        const prompt = try types.generatePrompt(a, opts.seed, name, target_toks);
        const msgs = [_]types.Message{.{ .role = "user", .content = prompt }};
        const salt = try std.fmt.allocPrint(a, "tf-bench-cold-{s}-{s}", .{ run_nonce, name });
        var used_salt = true;
        const outcome = callWithSaltFallback(a, transport, .{
            .model = model,
            .messages = &msgs,
            .max_tokens = 8,
            .temperature = 0.0,
            .cache_salt = salt,
            .case_tag = name,
        }, &used_salt);
        if (outcome.reply) |rep| {
            const p_toks: ?u64 = if (rep.prompt_tokens > 0) rep.prompt_tokens else null;
            const uncached: ?u64 = if (p_toks) |n| (if (n >= rep.cached_tokens) n - rep.cached_tokens else null) else null;
            const pref_ms = rep.server_prefill_ms orelse rep.ttft_ms;
            const source: []const u8 = if (rep.server_prefill_ms != null) "server" else "client_ttft";
            const pref_tps: ?f64 = if (uncached) |n|
                (if (pref_ms > 0) @as(f64, @floatFromInt(n)) / (pref_ms / 1000.0) else null)
            else
                null;
            try out.append(a, .{
                .name = name,
                .target_prompt_tokens = target_toks,
                .prompt_tokens = p_toks,
                .cached_tokens = rep.cached_tokens,
                .uncached_prompt_tokens = uncached,
                .ttft_ms = rep.ttft_ms,
                .prefill_ms = pref_ms,
                .prefill_tok_s = pref_tps,
                .timing_source = source,
                .token_sha256 = try a.dupe(u8, &rep.token_sha256),
                .ok = true,
            });
        } else {
            errors.* += 1;
            try out.append(a, .{
                .name = name,
                .target_prompt_tokens = target_toks,
                .ok = false,
                .error_detail = outcomeErrorText(a, outcome),
            });
        }
    }
    return out.toOwnedSlice(a);
}

/// Runs sustained single-stream decode (`tg{max_tokens}`) and computes p50/p95 inter-token latency.
pub fn runDecode(
    a: Allocator,
    opts: args_mod.Options,
    model: []const u8,
    transport: client.Transport,
    run_nonce: []const u8,
    errors: *u32,
) Allocator.Error!types.DecodeCase {
    const name = try std.fmt.allocPrint(a, "tg{d}", .{opts.max_tokens});
    const msgs = [_]types.Message{.{ .role = "user", .content = types.decode_prompt }};
    const salt = try std.fmt.allocPrint(a, "tf-bench-decode-{s}", .{run_nonce});
    var used_salt = true;
    const outcome = callWithSaltFallback(a, transport, .{
        .model = model,
        .messages = &msgs,
        .max_tokens = opts.max_tokens,
        .temperature = 0.0,
        .cache_salt = salt,
        .ignore_eos = true,
        .case_tag = name,
    }, &used_salt);
    if (outcome.reply) |rep| {
        const itl_p50: ?f64 = if (rep.gaps_ms.len >= 2) try types.percentile(a, rep.gaps_ms, 0.50) else null;
        const itl_p95: ?f64 = if (rep.gaps_ms.len >= 2) try types.percentile(a, rep.gaps_ms, 0.95) else null;
        const itl_mean: ?f64 = if (rep.gaps_ms.len > 0) types.mean(rep.gaps_ms) else null;
        return .{
            .name = name,
            .prompt_tokens = rep.prompt_tokens,
            .completion_tokens = rep.completion_tokens,
            .ttft_ms = rep.ttft_ms,
            .decode_ms = rep.decode_span_ms,
            .decode_tok_s = replyDecodeTokS(rep),
            .server_decode_tok_s = rep.server_decode_tps,
            .itl_p50_ms = itl_p50,
            .itl_p95_ms = itl_p95,
            .itl_mean_ms = itl_mean,
            .token_sha256 = try a.dupe(u8, &rep.token_sha256),
            .content_sha256 = try a.dupe(u8, &rep.content_sha256),
            .token_evidence = rep.token_evidence,
            .drafts_enabled = rep.drafts_enabled,
            .spec_rounds = rep.spec_rounds,
            .spec_drafted = rep.spec_drafted,
            .spec_accepted = rep.spec_accepted,
            .ok = true,
        };
    }
    errors.* += 1;
    return .{ .name = name, .ok = false, .error_detail = outcomeErrorText(a, outcome) };
}

const WorkerSlot = struct {
    transport: client.Transport,
    req: client.ChatRequest,
    ready: *std.atomic.Value(u32),
    go: *std.atomic.Value(bool),
    arena: std.heap.ArenaAllocator = undefined,
    outcome: client.ChatOutcome = .{},

    fn run(self: *WorkerSlot) void {
        self.arena = .init(std.heap.smp_allocator);
        _ = self.ready.fetchAdd(1, .acq_rel);
        while (!self.go.load(.acquire)) std.atomic.spinLoopHint();
        self.outcome = self.transport.chat(self.arena.allocator(), self.req);
    }
};

/// Runs synchronized concurrent multi-stream waves across configured concurrency levels.
pub fn runConcurrency(
    a: Allocator,
    io: std.Io,
    opts: args_mod.Options,
    model: []const u8,
    transport: client.Transport,
    errors: *u32,
) Allocator.Error![]types.ConcurrencyLevel {
    var levels: std.ArrayList(types.ConcurrencyLevel) = .empty;
    errdefer {
        for (levels.items) |level| if (level.first_error) |message| a.free(message);
        levels.deinit(a);
    }
    for (opts.concurrency) |conc| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const work = arena.allocator();
        const n: usize = conc;
        const msgs = try work.alloc([1]types.Message, n);
        const slots = try work.alloc(WorkerSlot, n);
        const threads = try work.alloc(?std.Thread, n);
        @memset(threads, null);

        var ready = std.atomic.Value(u32).init(0);
        var go = std.atomic.Value(bool).init(false);
        var spawned: usize = 0;
        var spawn_failed: u32 = 0;
        for (0..n) |i| {
            const p = try types.generateLanePrompt(work, opts.seed, conc, @intCast(i));
            msgs[i] = .{.{ .role = "user", .content = p }};
            slots[i] = .{
                .transport = transport,
                .req = .{
                    .model = model,
                    .messages = &msgs[i],
                    .max_tokens = opts.max_tokens,
                    .temperature = 0.0,
                    .case_tag = "concurrency",
                    .lane_index = @intCast(i),
                },
                .ready = &ready,
                .go = &go,
            };
        }
        for (0..n) |i| {
            threads[i] = std.Thread.spawn(.{}, WorkerSlot.run, .{&slots[i]}) catch blk: {
                spawn_failed += 1;
                break :blk null;
            };
            if (threads[i] != null) spawned += 1;
        }
        while (ready.load(.acquire) < spawned) std.atomic.spinLoopHint();
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        go.store(true, .release);
        for (threads) |mt| if (mt) |t| t.join();
        const t1 = std.Io.Clock.awake.now(io).toNanoseconds();
        defer for (0..n) |i| if (threads[i] != null) slots[i].arena.deinit();

        const wall_ms = @as(f64, @floatFromInt(@as(i64, @intCast(@max(@as(i96, 1), t1 - t0))))) / 1e6;
        var ok_count: u32 = 0;
        var fail_count: u32 = spawn_failed;
        var total_tokens: u64 = 0;
        var first_err: ?[]const u8 = if (spawn_failed > 0) "thread spawn failed" else null;
        var ttfts: std.ArrayList(f64) = .empty;
        var e2es: std.ArrayList(f64) = .empty;
        var rates: std.ArrayList(f64) = .empty;

        for (0..n) |i| {
            if (threads[i] == null) continue;
            if (slots[i].outcome.reply) |rep| {
                ok_count += 1;
                total_tokens += rep.completion_tokens;
                try ttfts.append(work, rep.ttft_ms);
                try e2es.append(work, rep.wall_ms);
                if (replyDecodeTokS(rep)) |rate| try rates.append(work, rate);
            } else {
                fail_count += 1;
                if (first_err == null) first_err = try work.dupe(u8, outcomeErrorText(work, slots[i].outcome));
            }
        }
        errors.* += fail_count;
        const agg_tps = if (wall_ms > 0 and total_tokens > 0)
            @as(f64, @floatFromInt(total_tokens)) / (wall_ms / 1000.0)
        else
            0;
        const message = if (first_err) |value| try a.dupe(u8, value) else null;
        errdefer if (message) |value| a.free(value);
        try levels.append(a, .{
            .concurrency = conc,
            .requests_total = conc,
            .requests_ok = ok_count,
            .requests_failed = fail_count,
            .retries = 0,
            .wall_ms = wall_ms,
            .total_completion_tokens = total_tokens,
            .aggregate_tok_s = agg_tps,
            .per_stream_tok_s = if (rates.items.len > 0) try types.percentile(work, rates.items, 0.50) else null,
            .ttft_p50_ms = try types.percentile(work, ttfts.items, 0.50),
            .ttft_p95_ms = try types.percentile(work, ttfts.items, 0.95),
            .e2e_p50_ms = try types.percentile(work, e2es.items, 0.50),
            .e2e_p95_ms = try types.percentile(work, e2es.items, 0.95),
            .first_error = message,
        });
    }
    return levels.toOwnedSlice(a);
}

/// Measures multi-turn prefix-cache reuse (cold turn vs warm primed turn) and token SHA-256 parity.
pub fn runCache(
    a: Allocator,
    opts: args_mod.Options,
    model: []const u8,
    transport: client.Transport,
    run_nonce: []const u8,
    errors: *u32,
    notes: *std.ArrayList([]const u8),
) Allocator.Error!types.CacheCase {
    const prefix_size: u32 = @min(@max(opts.prompt_tokens[0], 512), 2048);
    const prefix = try types.generatePrompt(a, opts.seed, "cache-prefix", prefix_size);
    const prime_msgs = [_]types.Message{.{ .role = "user", .content = prefix }};
    const turn2_msgs = [_]types.Message{
        .{ .role = "user", .content = prefix },
        .{ .role = "assistant", .content = types.cache_fixed_ack },
        .{ .role = "user", .content = types.cache_followup_prompt },
    };
    const cold_salt = try std.fmt.allocPrint(a, "tf-bench-cache-cold-{s}", .{run_nonce});
    const warm_salt = try std.fmt.allocPrint(a, "tf-bench-cache-warm-{s}", .{run_nonce});
    var use_salt = true;
    const cold_out = callWithSaltFallback(a, transport, .{
        .model = model,
        .messages = &turn2_msgs,
        .max_tokens = @min(opts.max_tokens, 64),
        .temperature = 0.0,
        .cache_salt = cold_salt,
        .case_tag = "cache_cold",
    }, &use_salt);
    const cold_rep = cold_out.reply orelse {
        errors.* += 1;
        return .{ .ok = false, .error_detail = outcomeErrorText(a, cold_out) };
    };
    if (!use_salt) {
        try notes.append(a, "server did not accept cache_salt; prefix-cache test ran without salt isolation");
    }
    const prime_out = transport.chat(a, .{
        .model = model,
        .messages = &prime_msgs,
        .max_tokens = 16,
        .temperature = 0.0,
        .cache_salt = if (use_salt) warm_salt else null,
        .case_tag = "cache_prime",
    });
    if (prime_out.reply == null) {
        errors.* += 1;
        return .{ .ok = false, .error_detail = outcomeErrorText(a, prime_out) };
    }
    const warm_out = transport.chat(a, .{
        .model = model,
        .messages = &turn2_msgs,
        .max_tokens = @min(opts.max_tokens, 64),
        .temperature = 0.0,
        .cache_salt = if (use_salt) warm_salt else null,
        .case_tag = "cache_warm",
    });
    const warm_rep = warm_out.reply orelse {
        errors.* += 1;
        return .{ .ok = false, .error_detail = outcomeErrorText(a, warm_out) };
    };
    const hit_ratio = if (warm_rep.prompt_tokens > 0)
        @as(f64, @floatFromInt(warm_rep.cached_tokens)) / @as(f64, @floatFromInt(warm_rep.prompt_tokens))
    else
        0;
    const speedup = if (warm_rep.ttft_ms > 0) cold_rep.ttft_ms / warm_rep.ttft_ms else 0;
    const parity = repliesMatch(cold_rep, warm_rep);
    return .{
        .prompt_tokens_cold = cold_rep.prompt_tokens,
        .prompt_tokens_warm = warm_rep.prompt_tokens,
        .cached_tokens = warm_rep.cached_tokens,
        .cache_hit_ratio = hit_ratio,
        .cold_ttft_ms = cold_rep.ttft_ms,
        .warm_ttft_ms = warm_rep.ttft_ms,
        .ttft_speedup = speedup,
        .cold_token_sha256 = try a.dupe(u8, &cold_rep.token_sha256),
        .warm_token_sha256 = try a.dupe(u8, &warm_rep.token_sha256),
        .token_parity = parity,
        .used_cache_salt = use_salt,
        .ok = true,
    };
}

pub fn repliesMatch(a_rep: client.StreamReply, b_rep: client.StreamReply) bool {
    for ([_]client.StreamReply{ a_rep, b_rep }) |reply| {
        if (reply.completion_tokens == 0) return false;
        switch (reply.token_evidence) {
            .token_ids => if (reply.token_ids.len != reply.completion_tokens) return false,
            .canonical_hash => if (!types.isLowerHex64(&reply.token_sha256)) return false,
            .content_only => return false,
        }
    }
    if (a_rep.completion_tokens != b_rep.completion_tokens) return false;
    if (!std.mem.eql(u8, &a_rep.token_sha256, &b_rep.token_sha256)) return false;
    if (!std.mem.eql(u8, &a_rep.content_sha256, &b_rep.content_sha256)) return false;
    if (a_rep.token_ids.len > 0 and b_rep.token_ids.len > 0) {
        if (!std.mem.eql(u32, a_rep.token_ids, b_rep.token_ids)) return false;
    }
    return true;
}

/// Runs repeat parity, plain-vs-speculative parity, and optional `--compare-url` exactness witness checks.
pub fn runExactness(
    a: Allocator,
    opts: args_mod.Options,
    model: []const u8,
    primary: client.Transport,
    compare_opt: ?client.Transport,
    errors: *u32,
    notes: *std.ArrayList([]const u8),
) Allocator.Error!types.ExactnessSummary {
    var checks: std.ArrayList(types.ExactnessCheck) = .empty;
    const msgs = [_]types.Message{.{ .role = "user", .content = types.exactness_prompt }};
    const witness_max: u32 = @min(opts.max_tokens, 64);

    const r1 = primary.chat(a, .{
        .model = model,
        .messages = &msgs,
        .max_tokens = witness_max,
        .temperature = 0.0,
        .draft = false,
        .ignore_eos = true,
        .case_tag = "exact_repeat_1",
    });
    const r2 = primary.chat(a, .{
        .model = model,
        .messages = &msgs,
        .max_tokens = witness_max,
        .temperature = 0.0,
        .draft = false,
        .ignore_eos = true,
        .case_tag = "exact_repeat_2",
    });
    var baseline_opt: ?client.StreamReply = null;
    if (r1.reply != null and r2.reply != null) {
        const rep1 = r1.reply.?;
        const rep2 = r2.reply.?;
        baseline_opt = rep1;
        const ok = repliesMatch(rep1, rep2);
        try checks.append(a, .{
            .name = "repeat_parity",
            .passed = ok,
            .status = if (ok) "pass" else "diverged",
            .token_count = rep1.completion_tokens,
            .baseline_sha256 = try a.dupe(u8, &rep1.token_sha256),
            .candidate_sha256 = try a.dupe(u8, &rep2.token_sha256),
            .detail = if (ok) null else "repeated greedy runs produced different token_sha256",
        });
    } else {
        errors.* += 1;
        const err_txt = if (r1.reply == null) outcomeErrorText(a, r1) else outcomeErrorText(a, r2);
        try checks.append(a, .{ .name = "repeat_parity", .passed = false, .status = "error", .detail = err_txt });
    }

    const plain_out = if (baseline_opt != null) r1 else primary.chat(a, .{
        .model = model,
        .messages = &msgs,
        .max_tokens = witness_max,
        .temperature = 0.0,
        .draft = false,
        .ignore_eos = true,
        .case_tag = "exact_plain",
    });
    const spec_out = primary.chat(a, .{
        .model = model,
        .messages = &msgs,
        .max_tokens = witness_max,
        .temperature = 0.0,
        .draft = true,
        .ignore_eos = true,
        .case_tag = "exact_spec",
    });
    if (plain_out.reply != null and spec_out.reply != null) {
        const p_rep = plain_out.reply.?;
        const s_rep = spec_out.reply.?;
        const ok = repliesMatch(p_rep, s_rep);
        const drafts_active = (s_rep.drafts_enabled == true) or ((s_rep.spec_drafted orelse 0) > 0);
        const plain_tps = replyDecodeTokS(p_rep);
        const spec_tps = replyDecodeTokS(s_rep);
        const speedup: ?f64 = if (drafts_active and plain_tps != null and spec_tps != null)
            spec_tps.? / plain_tps.?
        else
            null;
        if (!drafts_active) {
            try notes.append(a, "server reported drafts disabled; draft_vs_plain_parity verified tokens without speedup");
        }
        try checks.append(a, .{
            .name = "draft_vs_plain_parity",
            .passed = ok,
            .status = if (!ok) "diverged" else if (drafts_active) "pass" else "pass_drafts_disabled",
            .token_count = p_rep.completion_tokens,
            .baseline_sha256 = try a.dupe(u8, &p_rep.token_sha256),
            .candidate_sha256 = try a.dupe(u8, &s_rep.token_sha256),
            .baseline_tok_s = plain_tps,
            .candidate_tok_s = spec_tps,
            .speedup = speedup,
            .drafts_active = drafts_active,
            .detail = if (ok) null else "speculative decode diverged from plain greedy decode",
        });
    } else {
        errors.* += 1;
        const err_txt = if (plain_out.reply == null) outcomeErrorText(a, plain_out) else outcomeErrorText(a, spec_out);
        try checks.append(a, .{
            .name = "draft_vs_plain_parity",
            .passed = false,
            .status = "error",
            .detail = err_txt,
        });
    }

    if (compare_opt) |cmp| {
        const cmp_out = cmp.chat(a, .{
            .model = model,
            .messages = &msgs,
            .max_tokens = witness_max,
            .temperature = 0.0,
            .draft = false,
            .ignore_eos = true,
            .case_tag = "exact_compare",
        });
        if (baseline_opt != null and cmp_out.reply != null) {
            const base_rep = baseline_opt.?;
            const cmp_rep = cmp_out.reply.?;
            const ok = repliesMatch(base_rep, cmp_rep);
            try checks.append(a, .{
                .name = "compare_url_parity",
                .passed = ok,
                .status = if (ok) "pass" else "diverged",
                .token_count = base_rep.completion_tokens,
                .baseline_sha256 = try a.dupe(u8, &base_rep.token_sha256),
                .candidate_sha256 = try a.dupe(u8, &cmp_rep.token_sha256),
                .detail = if (ok) null else "--compare-url produced different token_sha256",
            });
        } else {
            errors.* += 1;
            const err_txt = if (cmp_out.reply == null) outcomeErrorText(a, cmp_out) else "baseline request failed";
            try checks.append(a, .{
                .name = "compare_url_parity",
                .passed = false,
                .status = "error",
                .detail = err_txt,
            });
        }
    }

    var passed: u32 = 0;
    var failed: u32 = 0;
    for (checks.items) |c| {
        if (c.passed) passed += 1 else failed += 1;
    }
    const witness_sha: []const u8 = if (baseline_opt) |b| try a.dupe(u8, &b.token_sha256) else "";
    return .{
        .exact = failed == 0 and passed > 0,
        .checks_total = @intCast(checks.items.len),
        .checks_passed = passed,
        .checks_failed = failed,
        .token_sha256 = witness_sha,
        .checks = try checks.toOwnedSlice(a),
    };
}
