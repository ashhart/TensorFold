const std = @import("std");
const fp = @import("fingerprint.zig");
const knobs = @import("knobs.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const gov = @import("governor.zig");

pub const MemoryBudget = struct {
    context_tokens: u32,
    resident_bytes: u64,
    kv_bytes_per_token: u64,
    scratch_bytes_per_token: u64,

    pub fn fits(self: MemoryBudget, hw: fp.HardwareFingerprint, cfg: knobs.CandidateConfig) bool {
        hw.validate() catch return false;
        cfg.validate() catch return false;
        if (self.context_tokens < cfg.prefill_chunk.tokens() or self.kv_bytes_per_token == 0 or
            self.scratch_bytes_per_token == 0) return false;
        const kv = @as(u128, self.context_tokens) * self.kv_bytes_per_token;
        const scratch = @as(u128, cfg.prefill_chunk.tokens()) * self.scratch_bytes_per_token;
        const needed = @as(u128, self.resident_bytes) + (kv + scratch) * cfg.concurrency;
        return needed <= @as(u128, hw.memory_gib) * 1024 * 1024 * 1024;
    }
};

pub const Options = struct {
    enabled: bool = false,
    key: store.StoreKey,
    hardware: fp.HardwareFingerprint,
    budget: MemoryBudget,
    concurrency_bucket: u16 = 1,
    prompt_domain: knobs.PromptDomain = .mixed,
    min_improvement_bps: u32 = 200,

    fn valid(self: Options) bool {
        self.key.validate() catch return false;
        const hw = self.hardware.hwHash() catch return false;
        return std.mem.eql(u8, &hw, &self.key.hw) and self.concurrency_bucket > 0 and
            self.concurrency_bucket <= knobs.max_concurrency and self.min_improvement_bps > 0 and
            self.min_improvement_bps <= 10_000;
    }

    fn accepts(self: Options, cfg: knobs.CandidateConfig) bool {
        cfg.validate() catch return false;
        if (cfg.domain != self.prompt_domain or cfg.concurrency != self.concurrency_bucket or
            !cfg.dispatch.runsOn(self.hardware.backend)) return false;
        if (cfg.backend_knobs) |b| if (!b.kernel.runsOn(self.hardware.backend)) return false;
        return self.budget.fits(self.hardware, cfg);
    }
};

fn sameKey(a: store.StoreKey, b: store.StoreKey) bool {
    return std.meta.eql(a, b);
}

pub const Resolution = struct {
    config: knobs.CandidateConfig = .canonical,
    verified: bool = false,
    gain_bps: u32 = 0,
};

pub fn resolveKnobs(options: Options, profile: ?*const store.Profile) Resolution {
    if (!options.enabled or !options.valid()) return .{};
    const p = profile orelse return .{};
    if (!sameKey(options.key, p.key) or p.poisoned) return .{};
    const w = p.winnerForBucket(options.prompt_domain, options.concurrency_bucket) orelse return .{};
    if (!w.sealed() or p.isBlacklisted(w.id) or w.gain_bps < options.min_improvement_bps or
        w.gain_bps > 10_000) return .{};
    const cfg = w.id.decode() catch return .{};
    if (!options.accepts(cfg)) return .{};
    return .{ .config = cfg, .verified = true, .gain_bps = w.gain_bps };
}

pub const KnobId = enum { assignment };

pub const BlacklistEntry = struct {
    hw_fingerprint: fp.Hex,
    model_sha: fp.Hex,
    binary_sha: fp.Hex,
    knob_id: KnobId = .assignment,
    candidate_value: knobs.CandidateId,

    pub fn of(key: store.StoreKey, id: knobs.CandidateId) BlacklistEntry {
        return .{ .hw_fingerprint = key.hw, .model_sha = key.model, .binary_sha = key.binary, .candidate_value = id };
    }

    pub fn digest(self: BlacklistEntry) gate.Digest {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("tensorfold.autotune.blacklist.v1");
        h.update(&self.hw_fingerprint);
        h.update(&self.model_sha);
        h.update(&self.binary_sha);
        h.update(@tagName(self.knob_id));
        h.update(&(self.candidate_value.assignmentId() catch self.candidate_value).text());
        return h.finalResult();
    }
};

pub fn canTrial(options: Options, profile: *const store.Profile, cfg: knobs.CandidateConfig) bool {
    if (!options.enabled or !options.valid() or !sameKey(options.key, profile.key) or
        !options.accepts(cfg)) return false;
    if (cfg.prefill_chunk == knobs.CandidateConfig.canonical.prefill_chunk and cfg.dispatch == .default) {
        const same = if (cfg.backend_knobs) |b|
            b.horizon.value == knobs.CandidateConfig.canonical.draft_depth.value and b.kernel == .default
        else
            cfg.draft_depth.value == knobs.CandidateConfig.canonical.draft_depth.value;
        if (same) return false;
    }
    return !profile.isBlacklisted(cfg.id() catch return false);
}

pub const Evidence = struct {
    reference: gate.ExactnessReceipt,
    candidate: gate.ExactnessReceipt,
    reference_latency_ns: u64,
    candidate_latency_ns: u64,
};

pub const Promotion = enum { promoted, below_threshold, blacklisted };

// Reference evidence must come from the canonical configuration at the same workload and bucket.
pub fn promote(
    a: std.mem.Allocator,
    options: Options,
    profile: *store.Profile,
    cfg: knobs.CandidateConfig,
    evidence: Evidence,
) !Promotion {
    const id = try cfg.id();
    if (profile.isBlacklisted(id)) return error.Blacklisted;
    if (!canTrial(options, profile, cfg)) return error.Ineligible;
    if (evidence.reference.token_count == 0 or evidence.reference.logit_count == 0) return error.BadEvidence;
    const verdict = gate.receiptVerdict(evidence.reference, evidence.candidate);
    if (verdict != .exact) {
        try profile.blacklist(a, gate.markerFor(id, verdict).?);
        return .blacklisted;
    }
    if (evidence.reference_latency_ns == 0 or evidence.candidate_latency_ns == 0) return error.BadLatency;
    const gain = gov.gainBps(evidence.reference_latency_ns, evidence.candidate_latency_ns);
    if (gain < options.min_improvement_bps) return .below_threshold;
    if (profile.winnerForBucket(cfg.domain, cfg.concurrency)) |w| {
        if (w.sealed() and w.gain_bps >= gain) return .below_threshold;
    }
    try profile.promote(a, .{
        .id = id,
        .gain_bps = gain,
        .verified = true,
        .reference = evidence.reference.seal(),
        .candidate = evidence.candidate.seal(),
    });
    return .promoted;
}

pub fn latencyNanoseconds(value: f64) error{BadLatency}!u64 {
    if (!std.math.isFinite(value) or value < 1 or value >= 18_446_744_073_709_551_616.0)
        return error.BadLatency;
    return @intFromFloat(value);
}
