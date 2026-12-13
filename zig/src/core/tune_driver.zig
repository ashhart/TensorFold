//! `tensorfold tune --run`'s search: a deterministic corpus over an injected harness, gated on tokens and logprobs.

const std = @import("std");
const runner = @import("tune_runner.zig");
const registry = @import("tune_registry.zig");
const recipe = @import("tune_recipe.zig");
const fingerprint = @import("tune_fingerprint.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Override = runner.Override;
pub const Knob = runner.Knob;
pub const ProbeResult = runner.ProbeResult;

/// One prompt's reply: its token ids (borrowed until the next call) and the digest of its logit evidence.
pub const PromptRun = struct {
    tokens: []const u32,
    logits_sha256: [32]u8,
    decode_ns: u64,
    ttft_ns: u64,
};

/// Where replies come from: a host fake in tests, a serve child per setting on a device (server/tune_serve.zig).
pub const Harness = struct {
    ctx: *anyopaque,
    evidence: recipe.Evidence,
    /// Starts serving with exactly `overrides` on top of the defaults (a fresh process for a real engine).
    beginFn: *const fn (ctx: *anyopaque, overrides: []const Override) anyerror!void,
    runFn: *const fn (ctx: *anyopaque, index: usize, prompt: []const u8, max_tokens: u32) anyerror!PromptRun,
    /// Stops what begin started; an error means a child was not confirmed gone, and tuning stops for good.
    endFn: *const fn (ctx: *anyopaque) anyerror!void,
};

pub const Corpus = struct { prompts: []const []const u8, max_tokens: u32 };

/// Greedy prose, code, arithmetic, structured text and a long list: the fixed corpus every recipe is proved on.
pub const builtin_corpus: Corpus = .{ .max_tokens = 128, .prompts = &.{
    "Explain in three short paragraphs why the sky looks blue during the day and red at sunset.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and two tests.",
    "Compute 17 * 23 + 144 / 12 step by step and state the final integer result.",
    "List the planets of the solar system in order from the sun, one per line, with one fact about each.",
    "Return a JSON object with keys name, version and features describing a small command-line text editor.",
    "Summarize the rules of chess for a beginner in exactly five numbered points.",
    "Write a C function that reverses a null-terminated string in place and explain its edge cases.",
    "Translate this sentence into French, Spanish and German: The library opens at nine in the morning.",
} };

/// SHA-256 over the prompt count, each prompt's length and bytes, and the token limit.
pub fn corpusSha256(c: Corpus) [32]u8 {
    var h = Sha256.init(.{});
    h.update("tensorfold-tune-corpus-v1\n");
    var n: [8]u8 = undefined;
    std.mem.writeInt(u64, &n, c.prompts.len, .little);
    h.update(&n);
    for (c.prompts) |p| {
        std.mem.writeInt(u64, &n, p.len, .little);
        h.update(&n);
        h.update(p);
    }
    std.mem.writeInt(u64, &n, c.max_tokens, .little);
    h.update(&n);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// The runner's Probe over a corpus: every reply's token ids and logit digest folded into the two hashes it gates.
pub const CorpusProbe = struct {
    harness: Harness,
    corpus: Corpus,
    measurements: usize = 0,
    /// Latched by the first failed teardown: no later measurement begins, so nothing after it can make a recipe.
    stuck: bool = false,

    pub fn probe(self: *CorpusProbe) runner.Probe {
        return .{ .ctx = self, .measureFn = measure };
    }

    fn measure(raw: *anyopaque, overrides: []const Override) anyerror!ProbeResult {
        const self: *CorpusProbe = @ptrCast(@alignCast(raw));
        if (self.stuck) return error.ChildTeardownFailed;
        self.measurements += 1;
        self.harness.beginFn(self.harness.ctx, overrides) catch |e| {
            try self.teardown();
            return e;
        };
        const got = self.collect() catch |e| {
            try self.teardown();
            return e;
        };
        try self.teardown();
        return got;
    }

    /// endFn, latching its failure: a teardown error outranks the measurement's own result or error.
    fn teardown(self: *CorpusProbe) error{ChildTeardownFailed}!void {
        self.harness.endFn(self.harness.ctx) catch {
            self.stuck = true;
            return error.ChildTeardownFailed;
        };
    }

    fn collect(self: *CorpusProbe) anyerror!ProbeResult {
        var tok_h = Sha256.init(.{});
        var log_h = Sha256.init(.{});
        var committed: u64 = 0;
        var decode_ns: u64 = 0;
        var ttft_ns: u64 = 0;
        var worst_ms: f64 = 0;
        var buf: [8]u8 = undefined;
        for (self.corpus.prompts, 0..) |prompt, i| {
            const r = try self.harness.runFn(self.harness.ctx, i, prompt, self.corpus.max_tokens);
            std.mem.writeInt(u64, &buf, i, .little);
            tok_h.update(&buf);
            log_h.update(&buf);
            std.mem.writeInt(u64, &buf, r.tokens.len, .little);
            tok_h.update(&buf);
            for (r.tokens) |t| {
                var w: [4]u8 = undefined;
                std.mem.writeInt(u32, &w, t, .little);
                tok_h.update(&w);
            }
            log_h.update(&r.logits_sha256);
            committed += r.tokens.len;
            decode_ns += r.decode_ns;
            ttft_ns += r.ttft_ns;
            if (r.tokens.len > 0) worst_ms = @max(worst_ms, nsToMs(r.decode_ns) / @as(f64, @floatFromInt(r.tokens.len)));
        }
        var out: ProbeResult = .{ .tokens_sha256 = undefined, .logits_sha256 = undefined, .median_tok_s = 0, .p95_ms = worst_ms };
        tok_h.final(&out.tokens_sha256);
        log_h.final(&out.logits_sha256);
        if (decode_ns > 0) out.median_tok_s = @as(f64, @floatFromInt(committed)) / (@as(f64, @floatFromInt(decode_ns)) / std.time.ns_per_s);
        if (self.corpus.prompts.len > 0) out.ttft_ms = nsToMs(ttft_ns) / @as(f64, @floatFromInt(self.corpus.prompts.len));
        return out;
    }
};

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
}

pub const Options = struct {
    corpus: Corpus = builtin_corpus,
    target: registry.Target,
    fingerprint: fingerprint.Fingerprint,
    created_utc: []const u8,
    min_gain_pct: f64 = recipe.min_gain_floor_pct,
    budget_seconds: f64 = 1800,
    /// The sweep's knobs in place of the registry's for `target` (tests); each must still pass the registry.
    knobs: ?[]const Knob = null,
    now_ns_ctx: ?*anyopaque = null,
    nowNsFn: ?*const fn (ctx: *anyopaque) i128 = null,
};

pub const Verdict = enum {
    winner,
    no_candidates,
    no_gain,
    sweep_invalidated,
    confirm_mismatch,
    confirm_below_gain,

    pub fn label(v: Verdict) []const u8 {
        return @tagName(v);
    }
};

pub const Outcome = struct {
    verdict: Verdict,
    baseline: ProbeResult,
    sweep: ?runner.SweepResult = null,
    /// The final A-B-B-A confirmation's four runs (defaults, kept, kept, defaults), when the sweep kept a setting.
    confirm: ?[4]ProbeResult = null,
    /// The recipe to save, on `winner` only; its strings live in `arena`.
    body: ?recipe.Body = null,
    arena: std.heap.ArenaAllocator,

    pub fn deinit(self: *Outcome, a: Allocator) void {
        if (self.sweep) |*s| s.deinit(a);
        self.arena.deinit();
        self.* = undefined;
    }
};

pub const Error = error{ GainBelowFloor, NondeterministicBaseline, InvalidBaseline, NotExactKnob, InvalidConfig, ChildTeardownFailed };

fn sameHashes(x: ProbeResult, y: ProbeResult) bool {
    return std.mem.eql(u8, &x.tokens_sha256, &y.tokens_sha256) and std.mem.eql(u8, &x.logits_sha256, &y.logits_sha256);
}

fn validRate(r: ProbeResult) bool {
    return std.math.isFinite(r.median_tok_s) and r.median_tok_s > 0;
}

/// Baseline twice (refused unless identical), the exact-only sweep, then an A-B-B-A confirmation of its result.
pub fn tune(a: Allocator, io: std.Io, harness: Harness, o: Options) !Outcome {
    if (!std.math.isFinite(o.min_gain_pct) or o.min_gain_pct < recipe.min_gain_floor_pct) return error.GainBelowFloor;
    if (o.corpus.prompts.len == 0 or o.corpus.max_tokens == 0) return error.InvalidConfig;
    var cp: CorpusProbe = .{ .harness = harness, .corpus = o.corpus };
    const probe = cp.probe();
    var out: Outcome = .{ .verdict = .no_candidates, .baseline = undefined, .arena = .init(a) };
    errdefer out.deinit(a);
    const owned = if (o.knobs == null) try registry.eligibleKnobs(a, o.target) else null;
    defer if (owned) |ks| registry.freeKnobs(a, ks);
    const knobs = o.knobs orelse owned.?;
    for (knobs) |k| if (registry.exactness(k) != null) return error.NotExactKnob;
    const first = try probe.measure(&.{});
    const second = try probe.measure(&.{});
    if (!validRate(first) or !validRate(second)) return error.InvalidBaseline;
    if (!sameHashes(first, second)) return error.NondeterministicBaseline;
    out.baseline = first;
    if (knobs.len == 0) return out;
    out.sweep = try runner.runSweep(a, io, probe, .{
        .backend = o.target.backend.scope(),
        .budget_seconds = o.budget_seconds,
        .min_gain_pct = o.min_gain_pct,
        .allow_order_affecting = false,
        .knobs = knobs,
        .now_ns_ctx = o.now_ns_ctx,
        .nowNsFn = o.nowNsFn,
    });
    const sweep = &out.sweep.?;
    if (!sweep.exact_verified) {
        out.verdict = .sweep_invalidated;
        return out;
    }
    if (sweep.overrides.len == 0) {
        out.verdict = .no_gain;
        return out;
    }
    const ov = sweep.overrides;
    const c: [4]ProbeResult = .{ try probe.measure(&.{}), try probe.measure(ov), try probe.measure(ov), try probe.measure(&.{}) };
    out.confirm = c;
    for (c) |r| if (!sameHashes(r, first)) {
        out.verdict = .confirm_mismatch;
        return out;
    };
    for (c) |r| if (!validRate(r)) {
        out.verdict = .confirm_below_gain;
        return out;
    };
    const max_a = @max(c[0].median_tok_s, c[3].median_tok_s);
    const min_b = @min(c[1].median_tok_s, c[2].median_tok_s);
    if (min_b < max_a * (1.0 + o.min_gain_pct / 100.0)) {
        out.verdict = .confirm_below_gain;
        return out;
    }
    if (cp.stuck) return error.ChildTeardownFailed;
    out.body = try receiptBody(out.arena.allocator(), o, harness.evidence, first, c, ov);
    try recipe.verify(out.body.?, o.fingerprint, o.target);
    out.verdict = .winner;
    return out;
}

fn receiptBody(a: Allocator, o: Options, evidence: recipe.Evidence, base: ProbeResult, c: [4]ProbeResult, ov: []const Override) !recipe.Body {
    const mean_a = 0.5 * (c[0].median_tok_s + c[3].median_tok_s);
    const mean_b = 0.5 * (c[1].median_tok_s + c[2].median_tok_s);
    const overrides = try a.alloc(Override, ov.len);
    for (ov, overrides) |src, *dst| dst.* = .{ .name = try a.dupe(u8, src.name), .value = try a.dupe(u8, src.value) };
    const fp = try fingerprint.dupe(a, o.fingerprint);
    const fp_id = fingerprint.id(fp);
    const corpus = std.fmt.bytesToHex(corpusSha256(o.corpus), .lower);
    const tokens = std.fmt.bytesToHex(base.tokens_sha256, .lower);
    const logits = std.fmt.bytesToHex(base.logits_sha256, .lower);
    return .{
        .fingerprint_id = try a.dupe(u8, &fp_id),
        .fingerprint = fp,
        .overrides = overrides,
        .receipt = .{
            .corpus_sha256 = try a.dupe(u8, &corpus),
            .prompts = @intCast(o.corpus.prompts.len),
            .tokens_sha256 = try a.dupe(u8, &tokens),
            .logits_sha256 = try a.dupe(u8, &logits),
            .logit_evidence = evidence,
            .baseline_tok_s = mean_a,
            .candidate_tok_s = mean_b,
            .baseline_ttft_ms = 0.5 * (c[0].ttft_ms + c[3].ttft_ms),
            .candidate_ttft_ms = 0.5 * (c[1].ttft_ms + c[2].ttft_ms),
            .gain_pct = (mean_b - mean_a) / mean_a * 100.0,
            .min_gain_pct = o.min_gain_pct,
        },
        .created_utc = try a.dupe(u8, o.created_utc),
    };
}
