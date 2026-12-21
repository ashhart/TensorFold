//! Exact top-K forward KL (nats) and JSD (bits) provable lower bounds and self-digests for KL drift packs.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const pack_schema_version: u32 = 1;
const pack_domain = "tensorfold-kl-pack-v1";
const inv_ln2: f64 = 1.0 / std.math.ln2;
const golden_ratio_inv: f64 = 0.6180339887498949;
const prob_mass_eps: f64 = 1e-5;
const order_eps: f64 = 1e-12;
const min_p_eps: f64 = 1e-15;

fn tailZeroEps(count: usize) f64 {
    const n: f64 = @floatFromInt(@max(count, 1));
    return n * 4.0 * std.math.floatEps(f64);
}

fn klTermLog(p: f64, lp: f64, lq: f64) f64 {
    if (p <= min_p_eps) return 0.0;
    if (!std.math.isFinite(lq)) return std.math.inf(f64);
    return p * (lp - lq);
}

fn logSumExp2(a: f64, b: f64) f64 {
    const hi = @max(a, b);
    const lo = @min(a, b);
    return hi + std.math.log1p(@exp(lo - hi));
}

fn omittedTailMass(top: []const TopLogprob, sum_p: f64) f64 {
    if (top.len == 0 or sum_p >= 1.0) return 0.0;
    if (top.len == 1) {
        const lp = top[0].logprob;
        return if (!std.math.isFinite(lp) or lp >= 0.0) 0.0 else -std.math.expm1(lp);
    }
    return if (sum_p >= 1.0 - tailZeroEps(top.len)) 0.0 else 1.0 - sum_p;
}

pub const TopLogprob = struct {
    token: []const u8,
    logprob: f64,
};

pub const StepDist = struct {
    token: []const u8,
    token_id: ?u32 = null,
    top: []const TopLogprob,
};

pub const KlPack = struct {
    schema_version: u32 = pack_schema_version,
    model: []const u8,
    prompt_sha256: [64]u8,
    top_k: u8,
    steps: []const StepDist,
    pack_sha256: [64]u8,
};

pub const StepDivergence = struct {
    step_index: usize,
    kl_nats: f64,
    jsd_bits: f64,
    top1_match: bool,
    base_top1: []const u8,
    cand_top1: []const u8,
};

pub const PackDiff = struct {
    schema_version: u32 = pack_schema_version,
    verdict: []const u8,
    baseline_model: []const u8,
    candidate_model: []const u8,
    prompt_match: bool,
    steps_compared: usize,
    mean_kl_nats: f64,
    max_kl_nats: f64,
    p95_kl_nats: f64,
    mean_jsd_bits: f64,
    max_jsd_bits: f64,
    top1_match_rate: f64,
    first_top1_diff_index: ?usize,
    max_kl_limit: f64,
    max_jsd_limit: f64,
    detail: []const u8,
    step_diffs: []const StepDivergence,
};

fn klTerm(p: f64, q: f64) f64 {
    if (p <= min_p_eps) return 0.0;
    if (q <= 0.0) return std.math.inf(f64);
    return p * @log(p / q);
}

fn jsdTwoTerm(p: f64, q: f64) f64 {
    const m = 0.5 * (p + q);
    if (m <= 0.0) return 0.0;
    return 0.5 * klTerm(p, m) + 0.5 * klTerm(q, m);
}

fn evalJsdCoarse(base_jsd_nats: f64, p1: f64, p2: f64, q1: f64, q2: f64) f64 {
    return base_jsd_nats + jsdTwoTerm(p1, q1) + jsdTwoTerm(p2, q2);
}

fn minimizeJsd1D(base_jsd_nats: f64, total_p: f64, q1: f64, q2: f64, cap: f64) f64 {
    if (cap <= 0.0) return evalJsdCoarse(base_jsd_nats, 0.0, total_p, q1, q2);
    var lo: f64 = 0.0;
    var hi: f64 = @min(cap, total_p);
    var c = hi - golden_ratio_inv * (hi - lo);
    var d = lo + golden_ratio_inv * (hi - lo);
    var fc = evalJsdCoarse(base_jsd_nats, c, total_p - c, q1, q2);
    var fd = evalJsdCoarse(base_jsd_nats, d, total_p - d, q1, q2);
    for (0..64) |_| {
        if (fc < fd) {
            hi = d;
            d = c;
            fd = fc;
            c = hi - golden_ratio_inv * (hi - lo);
            fc = evalJsdCoarse(base_jsd_nats, c, total_p - c, q1, q2);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + golden_ratio_inv * (hi - lo);
            fd = evalJsdCoarse(base_jsd_nats, d, total_p - d, q1, q2);
        }
    }
    const mid = 0.5 * (lo + hi);
    return @min(
        evalJsdCoarse(base_jsd_nats, mid, total_p - mid, q1, q2),
        @min(
            evalJsdCoarse(base_jsd_nats, 0.0, total_p, q1, q2),
            evalJsdCoarse(base_jsd_nats, @min(cap, total_p), total_p - @min(cap, total_p), q1, q2),
        ),
    );
}

fn minimizeJsd1DQ(base_jsd_nats: f64, p1: f64, p2: f64, total_q: f64, cap: f64) f64 {
    return minimizeJsd1D(base_jsd_nats, total_q, p1, p2, cap);
}

fn normProb(lp: f64) f64 {
    if (!std.math.isFinite(lp)) return 0.0;
    const p = @exp(lp);
    return if (p > 1.0) 1.0 else if (p < 0.0) 0.0 else p;
}

/// Computes provable exact lower bounds on forward KL(P||Q) in nats and symmetric JSD(P,Q) in bits from top-K logprobs.
pub fn computeStepDivergence(
    a: Allocator,
    step_index: usize,
    base: StepDist,
    cand: StepDist,
) !StepDivergence {
    const QEntry = struct { prob: f64, logprob: f64 };
    var q_map: std.StringHashMapUnmanaged(QEntry) = .empty;
    defer q_map.deinit(a);
    var p_sum: f64 = 0.0;
    var p_min: f64 = 1.0;
    for (base.top) |entry| {
        const p = normProb(entry.logprob);
        p_sum += p;
        if (p < p_min) p_min = p;
    }
    const p_scale: f64 = if (p_sum > 1.0) 1.0 / p_sum else 1.0;
    const ln_p_scale: f64 = @log(p_scale);
    const p_tail: f64 = omittedTailMass(base.top, p_sum);
    if (base.top.len == 0) p_min = 0.0 else p_min *= p_scale;

    var q_sum: f64 = 0.0;
    var q_min: f64 = 1.0;
    var q_min_lp: f64 = 0.0;
    for (cand.top) |entry| {
        const q = normProb(entry.logprob);
        q_sum += q;
        if (q < q_min) q_min = q;
        if (entry.logprob < q_min_lp) q_min_lp = entry.logprob;
    }
    const q_scale: f64 = if (q_sum > 1.0) 1.0 / q_sum else 1.0;
    const ln_q_scale: f64 = @log(q_scale);
    const q_tail: f64 = omittedTailMass(cand.top, q_sum);
    if (cand.top.len == 0) q_min = 0.0 else q_min *= q_scale;
    q_min_lp += ln_q_scale;

    for (cand.top) |entry| {
        const q = normProb(entry.logprob) * q_scale;
        const lq = entry.logprob + ln_q_scale;
        const gop = try q_map.getOrPut(a, entry.token);
        if (gop.found_existing) {
            gop.value_ptr.prob += q;
            gop.value_ptr.logprob = logSumExp2(gop.value_ptr.logprob, lq);
        } else {
            gop.value_ptr.* = .{ .prob = q, .logprob = lq };
        }
    }

    var p_matched: std.StringHashMapUnmanaged(void) = .empty;
    defer p_matched.deinit(a);
    var inter_kl: f64 = 0.0;
    var inter_jsd_nats: f64 = 0.0;
    var p_only_mass: f64 = 0.0;
    var p_only_count: usize = 0;

    for (base.top) |entry| {
        const p = normProb(entry.logprob) * p_scale;
        const slp = entry.logprob + ln_p_scale;
        if (q_map.get(entry.token)) |qe| {
            if (!p_matched.contains(entry.token)) {
                try p_matched.put(a, entry.token, {});
                inter_kl += klTermLog(p, slp, qe.logprob);
                inter_jsd_nats += jsdTwoTerm(p, qe.prob);
            }
        } else {
            p_only_mass += p;
            p_only_count += 1;
        }
    }

    var q_only_mass: f64 = 0.0;
    var q_only_count: usize = 0;
    var q_it = q_map.iterator();
    while (q_it.next()) |kv| {
        if (!p_matched.contains(kv.key_ptr.*)) {
            q_only_mass += kv.value_ptr.prob;
            q_only_count += 1;
        }
    }

    const total_p_rem = p_only_mass + p_tail;
    const total_q_rem = q_only_mass + q_tail;
    const p_b_cap = @min(p_tail, @as(f64, @floatFromInt(q_only_count)) * p_min);
    const q_a_cap = @min(q_tail, @as(f64, @floatFromInt(p_only_count)) * q_min);

    // Coarse-graining 1: I union {B, A union C}, minimizing convex KL over p(B) in [0, p_b_cap].
    const p_b_unclamped = total_q_rem > 0.0 and total_p_rem * q_only_mass <= p_b_cap * total_q_rem;
    const p_b_opt: f64 = if (p_b_unclamped)
        total_p_rem * (q_only_mass / total_q_rem)
    else
        @min(p_b_cap, total_p_rem);
    const p_rem_for_tail: f64 = if (p_b_unclamped)
        total_p_rem * (q_tail / total_q_rem)
    else
        p_only_mass + @max(0.0, p_tail - p_b_opt);
    const kl_1 = inter_kl + klTerm(p_b_opt, q_only_mass) + klTerm(p_rem_for_tail, q_tail);

    // Coarse-graining 2: I union {A, B union C}, minimizing convex KL over q(A) in [0, q_a_cap].
    const q_a_unclamped = total_p_rem > 0.0 and total_q_rem * p_only_mass <= q_a_cap * total_p_rem;
    const q_a_opt: f64 = if (q_a_unclamped)
        total_q_rem * (p_only_mass / total_p_rem)
    else
        @min(q_a_cap, total_q_rem);
    const q_rem_for_tail: f64 = if (q_a_unclamped)
        total_q_rem * (p_tail / total_p_rem)
    else
        q_only_mass + @max(0.0, q_tail - q_a_opt);
    const term_a: f64 = if (!q_a_unclamped and q_a_opt <= 0.0 and q_tail > 0.0 and
        p_only_count > 0 and p_only_mass > min_p_eps)
    blk: {
        const log_cap = @min(@log(q_tail), @log(@as(f64, @floatFromInt(p_only_count))) + q_min_lp);
        break :blk klTermLog(p_only_mass, @log(p_only_mass), log_cap);
    } else klTerm(p_only_mass, q_a_opt);
    const kl_2 = inter_kl + term_a + klTerm(p_tail, q_rem_for_tail);
    const kl_nats = @max(0.0, @max(kl_1, kl_2));

    const jsd_1 = minimizeJsd1D(inter_jsd_nats, total_p_rem, q_only_mass, q_tail, p_b_cap);
    const jsd_2 = minimizeJsd1DQ(inter_jsd_nats, p_only_mass, p_tail, total_q_rem, q_a_cap);
    const jsd_bits = std.math.clamp(@max(jsd_1, jsd_2) * inv_ln2, 0.0, 1.0);

    const b1 = if (base.top.len > 0) base.top[0].token else base.token;
    const c1 = if (cand.top.len > 0) cand.top[0].token else cand.token;
    return .{
        .step_index = step_index,
        .kl_nats = kl_nats,
        .jsd_bits = jsd_bits,
        .top1_match = std.mem.eql(u8, b1, c1),
        .base_top1 = b1,
        .cand_top1 = c1,
    };
}

fn hashBytes(h: *Sha256, tag: []const u8, bytes: []const u8) void {
    var lb: [8]u8 = undefined;
    std.mem.writeInt(u64, &lb, tag.len, .little);
    h.update(&lb);
    h.update(tag);
    std.mem.writeInt(u64, &lb, bytes.len, .little);
    h.update(&lb);
    h.update(bytes);
}

fn hashU64(h: *Sha256, tag: []const u8, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    hashBytes(h, tag, &b);
}

/// Computes the domain-separated SHA-256 self-digest over every field and IEEE-754 logprob bit of a KlPack.
pub fn computePackSha256(pack: KlPack) [64]u8 {
    var h = Sha256.init(.{});
    hashBytes(&h, "domain", pack_domain);
    hashU64(&h, "schema_version", pack.schema_version);
    hashBytes(&h, "model", pack.model);
    hashBytes(&h, "prompt_sha256", &pack.prompt_sha256);
    hashU64(&h, "top_k", pack.top_k);
    hashU64(&h, "steps_len", pack.steps.len);
    for (pack.steps) |st| {
        hashBytes(&h, "step.token", st.token);
        hashU64(&h, "step.has_id", if (st.token_id != null) 1 else 0);
        if (st.token_id) |tid| hashU64(&h, "step.token_id", tid);
        hashU64(&h, "step.top_len", st.top.len);
        for (st.top) |tp| {
            hashBytes(&h, "top.token", tp.token);
            const bits: u64 = @bitCast(tp.logprob);
            hashU64(&h, "top.logprob_bits", bits);
        }
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

pub const PackValidationError = error{
    InvalidKlPackTopK,
    EmptyKlPack,
    EmptyStepLogprobs,
    InvalidStepTopCount,
    DuplicateTopToken,
    InvalidLogprob,
    UnsortedTopLogprobs,
    InvalidProbMass,
};

/// Validates non-empty top-K probability evidence, unique tokens, ordering, and total mass <= 1 + eps.
pub fn validatePackEvidence(a: Allocator, pack: KlPack) (PackValidationError || Allocator.Error)!void {
    if (pack.top_k == 0) return error.InvalidKlPackTopK;
    if (pack.steps.len == 0) return error.EmptyKlPack;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(a);
    for (pack.steps) |st| {
        if (st.top.len == 0) return error.EmptyStepLogprobs;
        if (st.top.len > pack.top_k) return error.InvalidStepTopCount;
        seen.clearRetainingCapacity();
        var sum_p: f64 = 0.0;
        var prev_lp: f64 = 0.0;
        for (st.top, 0..) |entry, j| {
            if (!std.math.isFinite(entry.logprob) or entry.logprob > 0.0) return error.InvalidLogprob;
            if (j > 0 and entry.logprob > prev_lp + order_eps) return error.UnsortedTopLogprobs;
            prev_lp = entry.logprob;
            const gop = try seen.getOrPut(a, entry.token);
            if (gop.found_existing) return error.DuplicateTopToken;
            sum_p += @exp(entry.logprob);
        }
        if (sum_p > 1.0 + prob_mass_eps) return error.InvalidProbMass;
    }
}

/// Computes aggregate KL/JSD pack diff statistics and applies max-KL / max-JSD thresholds.
pub fn diffPacks(
    a: Allocator,
    base: KlPack,
    cand: KlPack,
    max_kl_limit: f64,
    max_jsd_limit: f64,
) !PackDiff {
    const prompt_match = std.mem.eql(u8, &base.prompt_sha256, &cand.prompt_sha256);
    var evidence_ok = true;
    validatePackEvidence(a, base) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => evidence_ok = false,
    };
    if (evidence_ok) {
        validatePackEvidence(a, cand) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => evidence_ok = false,
        };
    }

    const n = @min(base.steps.len, cand.steps.len);
    const diffs = try a.alloc(StepDivergence, n);
    errdefer a.free(diffs);
    const kl_vals = try a.alloc(f64, n);
    defer a.free(kl_vals);

    var sum_kl: f64 = 0.0;
    var max_kl: f64 = 0.0;
    var sum_jsd: f64 = 0.0;
    var max_jsd: f64 = 0.0;
    var top1_matches: usize = 0;
    var first_diff: ?usize = null;

    for (0..n) |i| {
        const d = try computeStepDivergence(a, i, base.steps[i], cand.steps[i]);
        diffs[i] = d;
        kl_vals[i] = d.kl_nats;
        sum_kl += d.kl_nats;
        sum_jsd += d.jsd_bits;
        if (d.kl_nats > max_kl) max_kl = d.kl_nats;
        if (d.jsd_bits > max_jsd) max_jsd = d.jsd_bits;
        if (d.top1_match) top1_matches += 1 else if (first_diff == null) first_diff = i;
    }

    var p95_kl: f64 = 0.0;
    if (n > 0) {
        std.mem.sort(f64, kl_vals, {}, std.sort.asc(f64));
        const p95_idx = @min(n - 1, (n * 95 + 99) / 100 -| 1);
        p95_kl = kl_vals[p95_idx];
    }

    const len_match = base.steps.len == cand.steps.len and n > 0;
    const within_bounds = std.math.isFinite(max_kl) and max_kl <= max_kl_limit and
        std.math.isFinite(max_jsd) and max_jsd <= max_jsd_limit;
    const pass = evidence_ok and prompt_match and len_match and within_bounds;
    const detail: []const u8 = if (!evidence_ok)
        "empty or invalid top-K logprob evidence"
    else if (!prompt_match)
        "prompt_sha256 mismatch between baseline and candidate packs"
    else if (!len_match)
        "step count mismatch or empty pack"
    else if (!within_bounds)
        "forward KL or JSD exceeded configured drift threshold"
    else
        "within KL/JSD drift bounds";

    return .{
        .verdict = if (pass) "PASS" else "FAIL",
        .baseline_model = base.model,
        .candidate_model = cand.model,
        .prompt_match = prompt_match,
        .steps_compared = n,
        .mean_kl_nats = if (n > 0) sum_kl / @as(f64, @floatFromInt(n)) else 0.0,
        .max_kl_nats = max_kl,
        .p95_kl_nats = p95_kl,
        .mean_jsd_bits = if (n > 0) sum_jsd / @as(f64, @floatFromInt(n)) else 0.0,
        .max_jsd_bits = max_jsd,
        .top1_match_rate = if (n > 0) @as(f64, @floatFromInt(top1_matches)) / @as(f64, @floatFromInt(n)) else 0.0,
        .first_top1_diff_index = first_diff,
        .max_kl_limit = max_kl_limit,
        .max_jsd_limit = max_jsd_limit,
        .detail = detail,
        .step_diffs = diffs,
    };
}
