//! `tensorfold verify`: 1-command bit-exactness verification suite and SHA-256 seal CLI.

const std = @import("std");
pub const seal = @import("verify_seal.zig");
pub const client = @import("verify_client.zig");
pub const audit = @import("verify_audit.zig");
pub const kl_pack = @import("verify_kl_pack.zig");
pub const coverage = @import("verify_coverage.zig");
const args_mod = @import("verify_args.zig");
const Allocator = std.mem.Allocator;

pub const default_url = args_mod.default_url;
pub const default_max_tokens = args_mod.default_max_tokens;
pub const default_concurrency = args_mod.default_concurrency;
pub const default_prompt = args_mod.default_prompt;
pub const usage = args_mod.usage;
pub const Action = args_mod.Action;
pub const CheckMask = args_mod.CheckMask;
pub const Options = args_mod.Options;
pub const parseArgs = args_mod.parseArgs;
pub const renderSummary = args_mod.renderSummary;

pub const max_seal_file_bytes: usize = 4 << 20;

const resume_prefix_header =
    "Reference specification for deterministic prompt-cache verification:\n" ++
    "Section 1: Bit-exact inference requires identical token IDs across repeated greedy runs, " ++
    "speculative drafting versus plain decode, warm prompt-cache resumption versus cold prefill, " ++
    "and concurrent multi-stream batching versus solo execution.\n" ++
    "Section 2: Canonical token digests hash comma-joined decimal token IDs with SHA-256.\n" ++
    "Section 3: Every check reports exact first-divergence token coordinates on any mismatch.\n\n";

const resume_prime_ask = "Acknowledge the reference specification in one short sentence.";
const resume_fixed_ack = "Acknowledged: bit-exact token identity holds across repeat, draft, resume, " ++
    "and concurrent modes.";
const resume_followup_ask = "List the three sections in order, one short line each.";

const default_lane_prompts = [_][]const u8{
    "List the first eight prime numbers separated by commas and nothing else.",
    "Describe a quiet harbor at dawn in two concise sentences.",
    "Explain binary search invariants in three short bullet points.",
    "Repeat this exact phrase twice: deterministic tokens prove exact execution.",
};

fn dupeHex(a: Allocator, hex: [64]u8) Allocator.Error![]const u8 {
    return a.dupe(u8, &hex);
}

fn dupeOptHex(a: Allocator, opt: ?[64]u8) Allocator.Error!?[]const u8 {
    return if (opt) |h| try a.dupe(u8, &h) else null;
}

fn errorCheckResult(
    a: Allocator,
    name: seal.CheckName,
    runs: u32,
    err: client.CallError,
) Allocator.Error!seal.CheckResult {
    const detail = try std.fmt.allocPrint(a, "request failed: {s}", .{@errorName(err)});
    return .{
        .name = name,
        .enabled = true,
        .passed = false,
        .runs = runs,
        .token_count = 0,
        .token_diffs = 1,
        .diff = .{ .kind = .request_error, .detail = detail },
    };
}

fn dupeDiff(a: Allocator, d: seal.Diff) Allocator.Error!seal.Diff {
    return .{
        .kind = d.kind,
        .first_diff_index = d.first_diff_index,
        .lane_index = d.lane_index,
        .expected_token = d.expected_token,
        .actual_token = d.actual_token,
        .expected_len = d.expected_len,
        .actual_len = d.actual_len,
        .expected_sha256 = try a.dupe(u8, d.expected_sha256),
        .actual_sha256 = try a.dupe(u8, d.actual_sha256),
        .detail = try a.dupe(u8, d.detail),
    };
}

/// The first reason a pair fails before its replies are compared: missing evidence or a short reply.
fn pairFailure(a: Allocator, opts: Options, baseline: seal.Reply, candidate: seal.Reply, lane: ?u32) !?seal.Diff {
    if (seal.requireEvidence(baseline, candidate, opts.logprobs, lane)) |d| return d;
    if (try coverage.requireBudget(a, baseline, opts.max_tokens, lane)) |d| return d;
    return coverage.requireBudget(a, candidate, opts.max_tokens, lane);
}

/// Missing evidence or a short reply fails the pair before comparison, so neither ever reads as equal.
fn compareWithEvidence(
    a: Allocator,
    opts: Options,
    baseline: seal.Reply,
    candidate: seal.Reply,
    lane: ?u32,
) !seal.CompareOutcome {
    if (try pairFailure(a, opts, baseline, candidate, lane)) |d| return .{ .token_diffs = 1, .diff = d };
    return seal.compareReplies(baseline, candidate, lane);
}

/// What a check saw of its mode actually running, and why that falls short of proving it (null: proven).
const Coverage = struct {
    cached_tokens: ?u64 = null,
    fresh_cached_tokens: ?u64 = null,
    drafted_tokens: ?u64 = null,
    accepted_tokens: ?u64 = null,
    gap: ?[]const u8 = null,
};

fn pairResult(
    a: Allocator,
    opts: Options,
    name: seal.CheckName,
    runs: u32,
    baseline: seal.Reply,
    candidate: seal.Reply,
    cov: Coverage,
) Allocator.Error!seal.CheckResult {
    const draft_diff = if (name == .drafted_equals_plain) seal.requireDraftEvidence(baseline, candidate) else null;
    const cmp: seal.CompareOutcome = if (try pairFailure(a, opts, baseline, candidate, null)) |d|
        .{ .token_diffs = 1, .diff = d }
    else if (draft_diff) |d|
        .{ .token_diffs = 1, .diff = d }
    else
        seal.compareReplies(baseline, candidate, null);
    const failed = cmp.token_diffs != 0 or cmp.diff != null;
    const gaps = [_]?[]const u8{ try coverage.logprobGap(a, &.{ baseline, candidate }), cov.gap };
    const gap = if (failed) null else try coverage.joinGaps(a, &gaps);
    const token_count: usize = if (baseline.token_ids.len > 0)
        baseline.token_ids.len
    else
        @intCast(baseline.completion_tokens);
    return .{
        .name = name,
        .enabled = true,
        .passed = !failed and gap == null,
        .runs = runs,
        .token_count = token_count,
        .token_diffs = cmp.token_diffs,
        .baseline_token_sha256 = try dupeHex(a, baseline.token_sha256),
        .candidate_token_sha256 = try dupeHex(a, candidate.token_sha256),
        .baseline_content_sha256 = try dupeHex(a, baseline.content_sha256),
        .candidate_content_sha256 = try dupeHex(a, candidate.content_sha256),
        .baseline_logit_sha256 = try dupeOptHex(a, baseline.logit_sha256),
        .candidate_logit_sha256 = try dupeOptHex(a, candidate.logit_sha256),
        .cached_tokens = cov.cached_tokens,
        .unproven = gap,
        .fresh_cached_tokens = cov.fresh_cached_tokens,
        .drafted_tokens = cov.drafted_tokens,
        .accepted_tokens = cov.accepted_tokens,
        .diff = if (cmp.diff) |d| try dupeDiff(a, d) else null,
    };
}

fn baseRequest(opts: Options, messages: []const client.Message, tag: []const u8) client.Request {
    return .{
        .model = opts.model,
        .messages = messages,
        .max_tokens = opts.max_tokens,
        .temperature = 0.0,
        .return_token_ids = true,
        .logprobs = opts.logprobs,
        .top_logprobs = if (opts.logprobs) 5 else null,
        .ignore_eos = true,
        .check_tag = tag,
    };
}

fn runRepeatCheck(a: Allocator, opts: Options, responder: client.Responder) Allocator.Error!seal.CheckResult {
    const msgs = [_]client.Message{.{ .role = "user", .content = opts.prompt }};
    var r1_req = baseRequest(opts, &msgs, "repeat_1");
    r1_req.draft = false;
    var r2_req = baseRequest(opts, &msgs, "repeat_2");
    r2_req.draft = false;
    const first = responder.call(a, r1_req) catch |err| return errorCheckResult(a, .repeat_deterministic, 2, err);
    const second = responder.call(a, r2_req) catch |err| return errorCheckResult(a, .repeat_deterministic, 2, err);
    return pairResult(a, opts, .repeat_deterministic, 2, first, second, .{});
}

fn runDraftedCheck(a: Allocator, opts: Options, responder: client.Responder) Allocator.Error!seal.CheckResult {
    const msgs = [_]client.Message{.{ .role = "user", .content = opts.prompt }};
    var plain_req = baseRequest(opts, &msgs, "drafted_plain");
    plain_req.draft = false;
    var draft_req = baseRequest(opts, &msgs, "drafted_on");
    draft_req.draft = true;
    const plain = responder.call(a, plain_req) catch |err| return errorCheckResult(a, .drafted_equals_plain, 2, err);
    const drafted = responder.call(a, draft_req) catch |err| return errorCheckResult(a, .drafted_equals_plain, 2, err);
    return pairResult(a, opts, .drafted_equals_plain, 2, plain, drafted, .{
        .drafted_tokens = drafted.drafted_tokens,
        .accepted_tokens = drafted.accepted_tokens,
        .gap = try coverage.draftGap(a, drafted),
    });
}

fn runResumedCheck(
    a: Allocator,
    opts: Options,
    primary: client.Responder,
    cold_opt: ?client.Responder,
) Allocator.Error!seal.CheckResult {
    const prefix_text = try std.fmt.allocPrint(a, "{s}Subject: {s}\n\n{s}", .{
        resume_prefix_header,
        opts.prompt,
        resume_prime_ask,
    });
    const prime_msgs = [_]client.Message{.{ .role = "user", .content = prefix_text }};
    const turn2_msgs = [_]client.Message{
        .{ .role = "user", .content = prefix_text },
        .{ .role = "assistant", .content = resume_fixed_ack },
        .{ .role = "user", .content = resume_followup_ask },
    };

    var cold_req = baseRequest(opts, &turn2_msgs, "resumed_fresh");
    cold_req.draft = false;
    cold_req.cache_salt = try std.fmt.allocPrint(a, "tf-verify-cold-{s}", .{opts.salt_nonce});
    const fresh = callSalted(a, cold_opt orelse primary, &cold_req) catch |err| {
        return errorCheckResult(a, .resumed_equals_fresh, 3, err);
    };

    var prime_req = baseRequest(opts, &prime_msgs, "resumed_prime");
    prime_req.draft = false;
    prime_req.max_tokens = @min(opts.max_tokens, 16);
    prime_req.cache_salt = try std.fmt.allocPrint(a, "tf-verify-warm-{s}", .{opts.salt_nonce});
    _ = callSalted(a, primary, &prime_req) catch |err| return errorCheckResult(a, .resumed_equals_fresh, 3, err);

    var warm_req = baseRequest(opts, &turn2_msgs, "resumed_warm");
    warm_req.draft = false;
    warm_req.cache_salt = prime_req.cache_salt;
    const resumed = primary.call(a, warm_req) catch |err| return errorCheckResult(a, .resumed_equals_fresh, 3, err);

    return pairResult(a, opts, .resumed_equals_fresh, 3, fresh, resumed, .{
        .cached_tokens = resumed.cached_tokens,
        .fresh_cached_tokens = fresh.cached_tokens,
        .gap = try coverage.cacheGap(a, fresh, resumed),
    });
}

/// Calls with the request's cache salt, then once without it when the server refuses salts.
fn callSalted(a: Allocator, responder: client.Responder, req: *client.Request) client.CallError!seal.Reply {
    return responder.call(a, req.*) catch |err| {
        if (err != error.UnsupportedCacheSalt or req.cache_salt == null) return err;
        req.cache_salt = null;
        return responder.call(a, req.*);
    };
}

const ConcurrentSlot = struct {
    responder: client.Responder,
    req: client.Request,
    ready: *std.atomic.Value(u32),
    go: *std.atomic.Value(bool),
    arena: std.heap.ArenaAllocator = undefined,
    reply: ?seal.Reply = null,
    err: ?client.CallError = null,

    fn run(self: *ConcurrentSlot) void {
        self.arena = .init(std.heap.smp_allocator);
        _ = self.ready.fetchAdd(1, .acq_rel);
        while (!self.go.load(.acquire)) std.atomic.spinLoopHint();
        const got = self.responder.call(self.arena.allocator(), self.req) catch |e| {
            self.err = e;
            return;
        };
        self.reply = got;
    }
};

fn lanePrompt(a: Allocator, opts: Options, idx: u32) Allocator.Error![]const u8 {
    if (std.mem.eql(u8, opts.prompt, default_prompt)) {
        return default_lane_prompts[idx % default_lane_prompts.len];
    }
    return std.fmt.allocPrint(a, "[lane {d}] {s}", .{ idx, opts.prompt });
}

fn aggregateDigest(replies: []const seal.Reply, field: enum { token, content, logit }) ?[64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var any_logit = false;
    for (replies) |r| switch (field) {
        .token => h.update(&r.token_sha256),
        .content => h.update(&r.content_sha256),
        .logit => if (r.logit_sha256) |l| {
            any_logit = true;
            h.update(&l);
        },
    };
    if (field == .logit and !any_logit) return null;
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

fn runConcurrentCheck(a: Allocator, opts: Options, responder: client.Responder) Allocator.Error!seal.CheckResult {
    const n: usize = opts.concurrency;
    const total_runs: u32 = opts.concurrency * 2;
    const prompts = try a.alloc([]const u8, n);
    const solo_replies = try a.alloc(seal.Reply, n);
    const lane_msgs = try a.alloc([1]client.Message, n);

    for (0..n) |i| {
        prompts[i] = try lanePrompt(a, opts, @intCast(i));
        lane_msgs[i] = .{.{ .role = "user", .content = prompts[i] }};
        var req = baseRequest(opts, &lane_msgs[i], "concurrent_solo");
        req.draft = false;
        req.lane_index = @intCast(i);
        solo_replies[i] = responder.call(a, req) catch |err| {
            return errorCheckResult(a, .concurrent_equals_solo, total_runs, err);
        };
    }

    var ready = std.atomic.Value(u32).init(0);
    var go = std.atomic.Value(bool).init(false);
    const slots = try a.alloc(ConcurrentSlot, n);
    const threads = try a.alloc(?std.Thread, n);
    @memset(threads, null);

    var spawned: usize = 0;
    for (0..n) |i| {
        var req = baseRequest(opts, &lane_msgs[i], "concurrent_batch");
        req.draft = false;
        req.lane_index = @intCast(i);
        slots[i] = .{ .responder = responder, .req = req, .ready = &ready, .go = &go };
        threads[i] = std.Thread.spawn(.{}, ConcurrentSlot.run, .{&slots[i]}) catch {
            go.store(true, .release);
            for (threads[0..spawned]) |mt| if (mt) |t| t.join();
            for (0..spawned) |k| slots[k].arena.deinit();
            return errorCheckResult(a, .concurrent_equals_solo, total_runs, error.ConnectFailed);
        };
        spawned += 1;
    }

    while (ready.load(.acquire) < opts.concurrency) std.atomic.spinLoopHint();
    go.store(true, .release);

    for (threads) |mt| if (mt) |t| t.join();
    defer for (slots) |*s| s.arena.deinit();

    const batch_replies = try a.alloc(seal.Reply, n);
    for (0..n) |i| {
        if (slots[i].err) |e| return errorCheckResult(a, .concurrent_equals_solo, total_runs, e);
        const lane_reply = slots[i].reply orelse
            return errorCheckResult(a, .concurrent_equals_solo, total_runs, error.InvalidResponse);
        batch_replies[i] = lane_reply;
    }

    var total_tokens: usize = 0;
    var total_diffs: usize = 0;
    var first_diff: ?seal.Diff = null;
    for (0..n) |i| {
        total_tokens += if (solo_replies[i].token_ids.len > 0)
            solo_replies[i].token_ids.len
        else
            @intCast(solo_replies[i].completion_tokens);
        const cmp = try compareWithEvidence(a, opts, solo_replies[i], batch_replies[i], @intCast(i));
        total_diffs += cmp.token_diffs;
        if (first_diff == null and cmp.diff != null) {
            first_diff = try dupeDiff(a, cmp.diff.?);
        }
    }

    const solo_tok = aggregateDigest(solo_replies, .token).?;
    const batch_tok = aggregateDigest(batch_replies, .token).?;
    const solo_cnt = aggregateDigest(solo_replies, .content).?;
    const batch_cnt = aggregateDigest(batch_replies, .content).?;
    const solo_log = aggregateDigest(solo_replies, .logit);
    const batch_log = aggregateDigest(batch_replies, .logit);
    const failed = total_diffs != 0 or first_diff != null;
    const shared = coverage.overlap(batch_replies);
    const gaps = [_]?[]const u8{
        try coverage.logprobGap(a, solo_replies),
        try coverage.logprobGap(a, batch_replies),
        shared.gap,
    };
    const gap = if (failed) null else try coverage.joinGaps(a, &gaps);

    return .{
        .name = .concurrent_equals_solo,
        .enabled = true,
        .passed = !failed and gap == null,
        .runs = total_runs,
        .token_count = total_tokens,
        .token_diffs = total_diffs,
        .baseline_token_sha256 = try dupeHex(a, solo_tok),
        .candidate_token_sha256 = try dupeHex(a, batch_tok),
        .baseline_content_sha256 = try dupeHex(a, solo_cnt),
        .candidate_content_sha256 = try dupeHex(a, batch_cnt),
        .baseline_logit_sha256 = try dupeOptHex(a, solo_log),
        .candidate_logit_sha256 = try dupeOptHex(a, batch_log),
        .unproven = gap,
        .overlap_ns = shared.ns,
        .diff = first_diff,
    };
}

/// Runs the enabled exactness checks against `primary` (and optional `cold_opt`); builds the self-digested receipt.
pub fn runSuite(
    a: Allocator,
    opts: Options,
    primary: client.Responder,
    cold_opt: ?client.Responder,
) Allocator.Error!seal.SealReceipt {
    var results: std.ArrayList(seal.CheckResult) = .empty;
    if (opts.checks.repeat_deterministic) {
        try results.append(a, try runRepeatCheck(a, opts, primary));
    }
    if (opts.checks.drafted_equals_plain) {
        try results.append(a, try runDraftedCheck(a, opts, primary));
    }
    if (opts.checks.resumed_equals_fresh) {
        try results.append(a, try runResumedCheck(a, opts, primary, cold_opt));
    }
    if (opts.checks.concurrent_equals_solo) {
        try results.append(a, try runConcurrentCheck(a, opts, primary));
    }
    const prompt_sha = seal.sha256Hex(opts.prompt);
    return seal.buildReceipt(
        opts.url,
        opts.model,
        prompt_sha,
        opts.max_tokens,
        opts.concurrency,
        try results.toOwnedSlice(a),
    );
}

fn resolveApiKey(opts: Options, env: *const std.process.Environ.Map) ?[]const u8 {
    if (opts.api_key) |k| return k;
    const raw = env.get("TENSORFOLD_API_KEY") orelse return null;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n");
        if (trimmed.len > 0) return trimmed;
    }
    return null;
}

fn runCheckSeal(a: Allocator, io: std.Io, out: *std.Io.Writer, err_w: *std.Io.Writer, opts: Options) !u8 {
    const path = opts.check_seal_path.?;
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_seal_file_bytes)) catch |e| {
        try err_w.print("tensorfold verify: cannot read seal file '{s}': {s}\n", .{ path, @errorName(e) });
        return 1;
    };
    const res = try seal.verifySealJson(a, raw);
    const valid = res.status == .valid;
    if (opts.json) {
        const JsonOut = struct {
            valid: bool,
            status: []const u8,
            verdict: []const u8,
            expected_seal_sha256: []const u8,
            claimed_seal_sha256: []const u8,
            detail: []const u8,
        };
        const encoded = try std.json.Stringify.valueAlloc(a, JsonOut{
            .valid = valid,
            .status = @tagName(res.status),
            .verdict = res.verdict,
            .expected_seal_sha256 = &res.expected_seal,
            .claimed_seal_sha256 = res.claimed_seal,
            .detail = res.detail,
        }, .{ .whitespace = .indent_2 });
        try out.print("{s}\n", .{encoded});
    } else if (valid) {
        try out.print("Seal: VALID (verdict: {s})  SHA-256: {s}\n", .{ res.verdict, &res.expected_seal });
    } else {
        try err_w.print("Seal: INVALID ({s}): {s}\n", .{ @tagName(res.status), res.detail });
    }
    return if (valid) 0 else 1;
}

/// Runs `tensorfold verify` using caller-supplied responders (used by CLI `run` and host tests).
pub fn runWithResponders(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    opts: Options,
    primary: client.Responder,
    cold_opt: ?client.Responder,
) !u8 {
    var run_opts = opts;
    var nonce: [16]u8 = undefined;
    if (run_opts.salt_nonce.len == 0) {
        io.random(&nonce);
        run_opts.salt_nonce = try a.dupe(u8, &std.fmt.bytesToHex(nonce, .lower));
    }
    const receipt = try runSuite(a, run_opts, primary, cold_opt);
    const encoded = try seal.encodeJsonAlloc(a, receipt);
    if (opts.out_path) |path| {
        const with_nl = try std.fmt.allocPrint(a, "{s}\n", .{encoded});
        std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = with_nl }) catch |e| {
            try err_w.print("tensorfold verify: cannot write seal '{s}': {s}\n", .{ path, @errorName(e) });
            return 1;
        };
    }
    if (opts.json) {
        try out.print("{s}\n", .{encoded});
    } else {
        try renderSummary(out, receipt);
    }
    if (std.mem.eql(u8, receipt.verdict, "PASS")) return 0;
    return if (std.mem.eql(u8, receipt.verdict, "UNPROVEN")) unproven_exit else 1;
}

/// Exit status of a run whose replies matched without proving every checked mode ran.
pub const unproven_exit: u8 = 3;

/// CLI entrypoint for `tensorfold verify`.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    env: *const std.process.Environ.Map,
    args: []const []const u8,
) !u8 {
    const opts = parseArgs(args) orelse {
        try err_w.writeAll(usage);
        return 2;
    };
    switch (opts.action) {
        .help => {
            try out.writeAll(usage);
            return 0;
        },
        .check_seal => return runCheckSeal(a, io, out, err_w, opts),
        .audit_weights => return audit.runCli(a, io, out, false, opts.auditSlice(), opts.max_z, opts.json),
        .audit_gguf => return audit.runCli(a, io, out, true, opts.auditSlice(), opts.max_z, opts.json),
        .kl_pack_emit => return kl_pack.runEmit(
            a,
            io,
            out,
            err_w,
            opts.url,
            opts.model,
            opts.prompt,
            opts.max_tokens,
            opts.top_k,
            resolveApiKey(opts, env),
            opts.timeout_s,
            opts.out_path,
            opts.json,
        ),
        .kl_pack_diff => return kl_pack.runDiff(
            a,
            io,
            out,
            err_w,
            opts.kl_baseline.?,
            opts.kl_candidate.?,
            opts.max_kl_nats,
            opts.max_jsd_bits,
            opts.json,
        ),
        .run => {
            const api_key = resolveApiKey(opts, env);
            var primary_http: client.HttpResponder = .{
                .io = io,
                .base_url = opts.url,
                .api_key = api_key,
                .timeout_s = opts.timeout_s,
            };
            var cold_http: client.HttpResponder = .{
                .io = io,
                .base_url = opts.cold_url orelse opts.url,
                .api_key = api_key,
                .timeout_s = opts.timeout_s,
            };
            const cold_opt: ?client.Responder = if (opts.cold_url != null) cold_http.responder() else null;
            return runWithResponders(a, io, out, err_w, opts, primary_http.responder(), cold_opt);
        },
    }
}
