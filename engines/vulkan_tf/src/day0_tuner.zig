//! Autonomous Day-0 Vulkan 0-ULP self-tuner: Wave32/Wave64 search, atomic chip cache, transfer, and telemetry.
const std = @import("std");
const cg = @import("day0_codegen.zig");
const cache_mod = @import("day0_cache.zig");
const verify_mod = @import("day0_verify.zig");
const gpu = @import("gpu.zig");
const appendJsonEscaped = @import("server_request.zig").appendJsonEscaped;
const Allocator = std.mem.Allocator;

pub const max_targets: usize = 64;
pub const max_tested_per_target: usize = 48;
pub const fast_idle_ns: u64 = 250_000_000;
pub const min_promote_gain_pct: f64 = 1.0;

pub const CandidateOrigin = enum(u8) {
    cache = 0,
    transfer = 1,
    sweep = 2,
    mutate = 3,
};

pub const SuggestedCandidate = struct {
    genome: cg.Day0Genome,
    origin: CandidateOrigin,
};

pub const NextJob = struct {
    target_idx: usize,
    key: cg.KernelKey,
    genome: cg.Day0Genome,
    origin: CandidateOrigin,
};

pub const TargetRecord = struct {
    active: bool = false,
    id: u32 = 0,
    key: cg.KernelKey = .{ .kind = .day0_gemv },
    calls: u64 = 0,
    witness_calls: u64 = 0,
    baseline_genome: cg.Day0Genome = .{},
    active_genome: cg.Day0Genome = .{},
    baseline_pipe: ?gpu.Pipeline = null,
    active_pipe: ?gpu.Pipeline = null,
    baseline_us: f64 = 0.0,
    active_us: f64 = 0.0,
    gain_pct: f64 = 0.0,
    promotions: u32 = 0,
    bit_exact: bool = true,
    origin: CandidateOrigin = .sweep,
    tested: [max_tested_per_target]cg.Day0Genome = undefined,
    tested_len: usize = 0,
    converged: bool = false,

    pub fn hasTested(self: *const TargetRecord, g: cg.Day0Genome) bool {
        for (self.tested[0..self.tested_len]) |t| if (t.eql(g)) return true;
        return false;
    }

    pub fn markTested(self: *TargetRecord, g: cg.Day0Genome) void {
        if (self.hasTested(g)) return;
        if (self.tested_len < max_tested_per_target) {
            self.tested[self.tested_len] = g;
            self.tested_len += 1;
        }
    }

    pub fn isEvolved(self: *const TargetRecord) bool {
        return self.promotions > 0;
    }

    pub fn isProven(self: *const TargetRecord) bool {
        return self.bit_exact and self.promotions > 0 and self.witness_calls > 0;
    }
};

pub const SummaryStats = struct {
    shapes: usize = 0,
    evolved: u32 = 0,
    proven: u32 = 0,
    cache_hits: u64 = 0,
    compiled: u64 = 0,
    promoted: u64 = 0,
    rejected: u64 = 0,
    transfers: u64 = 0,
    exact_checks: u64 = 0,
    exact_passes: u64 = 0,
    overall_gain_pct: f64 = 0.0,
};

pub const Day0Tuner = struct {
    caps: cg.SubgroupCaps,
    cache: cache_mod.Day0Cache,
    targets: [max_targets]TargetRecord = @splat(.{}),
    target_count: usize = 0,
    continuous: bool = true,
    paused: bool = false,
    cache_hits: u64 = 0,
    total_compiled: u64 = 0,
    total_promoted: u64 = 0,
    total_rejected: u64 = 0,
    total_transfers: u64 = 0,
    total_exact_checks: u64 = 0,
    total_exact_passes: u64 = 0,

    pub fn init(a: Allocator, caps: cg.SubgroupCaps, cache_path: ?[]const u8) Day0Tuner {
        return .{
            .caps = caps,
            .cache = cache_mod.Day0Cache.init(a, cache_path),
        };
    }

    pub fn deinit(self: *Day0Tuner, a: Allocator, ctx: ?*gpu.Context) void {
        if (ctx) |c| {
            for (self.targets[0..self.target_count]) |*t| {
                if (t.active_pipe) |ap| {
                    const is_same = if (t.baseline_pipe) |bp| bp.handle == ap.handle else false;
                    if (!is_same) c.destroyPipeline(ap);
                    t.active_pipe = null;
                }
                if (t.baseline_pipe) |bp| {
                    c.destroyPipeline(bp);
                    t.baseline_pipe = null;
                }
            }
        }
        self.cache.deinit(a);
        self.target_count = 0;
    }

    /// Registers a Day-0 kernel shape for tracking and live evolution (returns existing index if present).
    pub fn registerTarget(self: *Day0Tuner, raw_key: cg.KernelKey, base_pipe: ?gpu.Pipeline) ?usize {
        const key = raw_key.canonical();
        for (self.targets[0..self.target_count], 0..) |*t, idx| {
            if (t.key.eql(key)) {
                if (t.baseline_pipe == null and base_pipe != null) {
                    t.baseline_pipe = base_pipe;
                    if (t.active_pipe == null) t.active_pipe = base_pipe;
                }
                return idx;
            }
        }
        if (self.target_count >= max_targets) return null;
        const idx = self.target_count;
        const base_g = cg.baselineGenome(key, self.caps);
        self.targets[idx] = .{
            .active = true,
            .id = @intCast(idx + 1),
            .key = key,
            .baseline_genome = base_g,
            .active_genome = base_g,
            .baseline_pipe = base_pipe,
            .active_pipe = base_pipe,
        };
        self.targets[idx].markTested(base_g);
        self.target_count += 1;
        return idx;
    }

    pub fn recordCall(self: *Day0Tuner, target_idx: usize) void {
        if (target_idx >= self.target_count) return;
        self.targets[target_idx].calls += 1;
        if (self.targets[target_idx].promotions > 0) self.targets[target_idx].witness_calls += 1;
    }

    pub fn activePipeline(self: *const Day0Tuner, target_idx: usize) ?gpu.Pipeline {
        if (target_idx >= self.target_count) return null;
        return self.targets[target_idx].active_pipe orelse self.targets[target_idx].baseline_pipe;
    }

    pub fn activeGenome(self: *const Day0Tuner, target_idx: usize) cg.Day0Genome {
        if (target_idx >= self.target_count) return .{};
        return self.targets[target_idx].active_genome;
    }

    /// Generates prioritized candidates: exact cache -> top-3 transfer -> Wave32/64 sweep -> mutations.
    pub fn suggestCandidates(
        self: *const Day0Tuner,
        raw_key: cg.KernelKey,
        best_opt: ?cg.Day0Genome,
        include_mutations: bool,
        out: []SuggestedCandidate,
    ) usize {
        const key = raw_key.canonical();
        if (!key.kind.isTunable()) return 0;
        var count: usize = 0;

        if (self.cache.findExact(key)) |hit| {
            count = pushUnique(out, count, .{ .genome = hit.genome, .origin = .cache }, key, self.caps);
        }

        var xfers: [3]cg.Day0Genome = undefined;
        const n_xfers = self.cache.findNearestTransfers(key, self.caps, &xfers);
        for (xfers[0..n_xfers]) |xg| {
            count = pushUnique(out, count, .{ .genome = xg, .origin = .transfer }, key, self.caps);
        }

        count = appendCuratedSweep(out, count, key, self.caps);
        if (include_mutations) {
            if (best_opt) |champ| count = appendMutations(out, count, key, champ, self.caps);
        }
        return count;
    }

    /// Picks the hottest eligible target and next untried genome when idle (or forced).
    pub fn pickNextCandidate(self: *Day0Tuner, now_ns: u64, last_infer_ns: u64, force_step: bool) ?NextJob {
        if (self.paused or self.target_count == 0) return null;
        if (!force_step and last_infer_ns > 0 and now_ns -| last_infer_ns < fast_idle_ns) return null;

        var best_idx: ?usize = null;
        var best_cand: ?SuggestedCandidate = null;
        var best_score: f64 = -1.0;

        for (self.targets[0..self.target_count], 0..) |*t, idx| {
            if (!t.active or !t.key.kind.isTunable()) continue;
            if (t.converged and !force_step) continue;

            var cands: [48]SuggestedCandidate = undefined;
            const champ: ?cg.Day0Genome = if (t.promotions > 0) t.active_genome else null;
            const n_cands = self.suggestCandidates(t.key, champ, self.continuous, &cands);
            var next_c: ?SuggestedCandidate = null;
            for (cands[0..n_cands]) |c| {
                if (!t.hasTested(c.genome)) {
                    next_c = c;
                    break;
                }
            }
            if (next_c == null) {
                t.converged = true;
                continue;
            }
            const cand = next_c.?;
            const prio: f64 = switch (cand.origin) {
                .cache => 1000.0,
                .transfer => 100.0,
                .sweep => 10.0,
                .mutate => 1.0,
            };
            const score = targetHeat(t.key, t.calls) * prio;
            if (score > best_score) {
                best_score = score;
                best_idx = idx;
                best_cand = cand;
            }
        }

        if (best_idx) |idx| {
            const cand = best_cand.?;
            self.targets[idx].markTested(cand.genome);
            return .{
                .target_idx = idx,
                .key = self.targets[idx].key,
                .genome = cand.genome,
                .origin = cand.origin,
            };
        }
        return null;
    }

    /// Evaluates a verified outcome, promoting strictly 0-ULP faster winners and persisting to chip cache.
    pub fn applyOutcome(
        self: *Day0Tuner,
        a: Allocator,
        target_idx: usize,
        genome: cg.Day0Genome,
        origin: CandidateOrigin,
        outcome: verify_mod.VerifyOutcome,
        cand_pipe: ?gpu.Pipeline,
        ctx: ?*gpu.Context,
    ) bool {
        if (target_idx >= self.target_count) return false;
        const t = &self.targets[target_idx];
        self.total_compiled += 1;
        self.total_exact_checks += 1;
        if (outcome.bit_exact and outcome.passed_exact and outcome.sentinel_intact) {
            self.total_exact_passes += 1;
        }
        const beats_base = outcome.gain_pct >= min_promote_gain_pct or (origin == .cache and t.promotions == 0 and outcome.gain_pct >= 0.0);
        const beats_champ = if (t.promotions == 0)
            true
        else blk: {
            const faster_gain = outcome.gain_pct >= t.gain_pct + min_promote_gain_pct;
            const faster_us = if (t.active_us > 0.0 and outcome.cand_us > 0.0)
                outcome.cand_us < t.active_us * (1.0 - min_promote_gain_pct / 100.0)
            else
                true;
            break :blk faster_gain and faster_us;
        };
        const accept_gain = !outcome.noisy and beats_base and beats_champ;
        const promote = outcome.passed_exact and outcome.bit_exact and outcome.sentinel_intact and accept_gain;

        if (!promote) {
            self.total_rejected += 1;
            if (ctx) |c| if (cand_pipe) |cp| c.destroyPipeline(cp);
            return false;
        }

        if (ctx) |c| {
            if (t.active_pipe) |old| {
                const is_base = if (t.baseline_pipe) |bp| bp.handle == old.handle else false;
                if (!is_base) c.destroyPipeline(old);
            }
        }
        if (cand_pipe != null) t.active_pipe = cand_pipe;
        t.active_genome = genome;
        t.origin = origin;
        if (t.baseline_us == 0.0 and outcome.base_us > 0.0) t.baseline_us = outcome.base_us;
        t.active_us = outcome.cand_us;
        t.gain_pct = if (t.baseline_us > 0.0 and t.active_us > 0.0)
            (t.baseline_us - t.active_us) / t.baseline_us * 100.0
        else
            outcome.gain_pct;
        t.promotions += 1;
        t.bit_exact = true;
        t.converged = false;

        self.total_promoted += 1;
        if (origin == .cache) self.cache_hits += 1;
        if (origin == .transfer) self.total_transfers += 1;

        self.cache.upsert(.{
            .key = t.key,
            .genome = genome,
            .base_us = t.baseline_us,
            .best_us = t.active_us,
            .gain_pct = t.gain_pct,
            .bit_exact = true,
        });
        self.cache.saveAtomic(a) catch {};
        return true;
    }

    /// Runs one live GPU evolution step: synthesize SPIR-V -> compile VkPipeline -> 0-ULP verify -> promote.
    pub fn stepGpu(self: *Day0Tuner, a: Allocator, ctx: *gpu.Context, now_ns: u64, last_infer_ns: u64, force_step: bool) !bool {
        const job = self.pickNextCandidate(now_ns, last_infer_ns, force_step) orelse return false;
        const t = &self.targets[job.target_idx];
        const ref_pipe = t.baseline_pipe orelse return false;

        const spv_words = cg.synthesize(a, job.key, job.genome, self.caps) catch {
            self.total_rejected += 1;
            return false;
        };
        defer a.free(spv_words);

        var name_buf: [32]u8 = undefined;
        const pname = job.genome.formatDna(job.key.kind, &name_buf);
        const cand_pipe = cg.createPipelineForGenome(ctx, spv_words, pname, job.genome) catch {
            self.total_rejected += 1;
            return false;
        };

        const outcome = verify_mod.verifyOnGpu(a, ctx, job.key, ref_pipe, cand_pipe, t.baseline_genome, job.genome) catch {
            ctx.destroyPipeline(cand_pipe);
            self.total_rejected += 1;
            return false;
        };
        return self.applyOutcome(a, job.target_idx, job.genome, job.origin, outcome, cand_pipe, ctx);
    }

    pub fn summary(self: *const Day0Tuner) SummaryStats {
        var s = SummaryStats{
            .shapes = self.target_count,
            .cache_hits = self.cache_hits,
            .compiled = self.total_compiled,
            .promoted = self.total_promoted,
            .rejected = self.total_rejected,
            .transfers = self.total_transfers,
            .exact_checks = self.total_exact_checks,
            .exact_passes = self.total_exact_passes,
        };
        var w_base: f64 = 0.0;
        var w_act: f64 = 0.0;
        for (self.targets[0..self.target_count]) |*t| {
            if (t.isEvolved()) s.evolved += 1;
            if (t.isProven()) s.proven += 1;
            if (t.baseline_us > 0.0 and t.active_us > 0.0) {
                const w: f64 = @floatFromInt(@max(t.calls, 1));
                w_base += t.baseline_us * w;
                w_act += t.active_us * w;
            }
        }
        if (w_base > 0.0) s.overall_gain_pct = (w_base - w_act) / w_base * 100.0;
        return s;
    }

    /// Renders `/v1/myelin/status` JSON telemetry with shapes, evolved, proven, cache_hits, and overall_gain_pct.
    pub fn renderStatusJson(self: *const Day0Tuner, a: Allocator, chip_name: []const u8, model_name: []const u8) ![]u8 {
        const s = self.summary();
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);

        try out.appendSlice(a, "{\"enabled\":true,\"engine\":\"tensorfold-vulkan_tf\",\"mode\":\"myelin\",\"continuous\":");
        try out.appendSlice(a, if (self.continuous) "true" else "false");
        try out.appendSlice(a, ",\"paused\":");
        try out.appendSlice(a, if (self.paused) "true" else "false");
        try out.appendSlice(a, ",\"chip\":\"");
        try appendJsonEscaped(a, &out, chip_name);
        try out.appendSlice(a, "\",\"model\":\"");
        try appendJsonEscaped(a, &out, model_name);

        const hdr = try std.fmt.allocPrint(
            a,
            "\",\"vendor_id\":\"0x{x:0>4}\",\"device_id\":\"0x{x:0>4}\",\"cache_hits\":{d},\"cache_entries\":{d},\"summary\":{{\"shapes\":{d},\"evolved\":{d},\"proven\":{d},\"cache_hits\":{d},\"compiled\":{d},\"promoted\":{d},\"rejected\":{d},\"transfers\":{d},\"exact_checks\":{d},\"exact_passes\":{d},\"overall_gain_pct\":{d:.2}}},\"shapes\":[",
            .{
                self.caps.vendor_id,
                self.caps.device_id,
                s.cache_hits,
                self.cache.count,
                s.shapes,
                s.evolved,
                s.proven,
                s.cache_hits,
                s.compiled,
                s.promoted,
                s.rejected,
                s.transfers,
                s.exact_checks,
                s.exact_passes,
                s.overall_gain_pct,
            },
        );
        defer a.free(hdr);
        try out.appendSlice(a, hdr);

        for (self.targets[0..self.target_count], 0..) |*t, i| {
            if (i > 0) try out.append(a, ',');
            var bbuf: [48]u8 = undefined;
            var abuf: [48]u8 = undefined;
            const entry = try std.fmt.allocPrint(
                a,
                "{{\"id\":{d},\"kind\":\"{s}\",\"k\":{d},\"n\":{d},\"dtype\":\"{s}\",\"bits\":{d},\"group\":{d},\"calls\":{d},\"witness_calls\":{d},\"promotions\":{d},\"evolved\":{},\"proven\":{},\"bit_exact\":{},\"origin\":\"{s}\",\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"gain_pct\":{d:.2},\"baseline_dna\":\"{s}\",\"active_dna\":\"{s}\"}}",
                .{
                    t.id,
                    @tagName(t.key.kind),
                    t.key.k,
                    t.key.n,
                    @tagName(t.key.dtype),
                    t.key.bits,
                    t.key.group,
                    t.calls,
                    t.witness_calls,
                    t.promotions,
                    t.isEvolved(),
                    t.isProven(),
                    t.bit_exact,
                    @tagName(t.origin),
                    t.baseline_us,
                    t.active_us,
                    t.gain_pct,
                    t.baseline_genome.formatDna(t.key.kind, &bbuf),
                    t.active_genome.formatDna(t.key.kind, &abuf),
                },
            );
            defer a.free(entry);
            try out.appendSlice(a, entry);
        }
        try out.appendSlice(a, "]}");
        return out.toOwnedSlice(a);
    }
};

fn targetHeat(key: cg.KernelKey, calls: u64) f64 {
    const c: f64 = @floatFromInt(@max(calls, 1));
    const kf: f64 = @floatFromInt(@max(key.k, 1));
    const nf: f64 = @floatFromInt(@max(key.n, 1));
    const work: f64 = switch (key.kind) {
        .day0_gemm, .day0_qmm => 3.5 * kf * nf / 1e6,
        .day0_gemv, .day0_qmv => 1.5 * kf * nf / 1e6,
        .day0_attn, .day0_prefill => 2.0 * kf * nf / 1e6,
        .day0_deltanet => 1.2 * kf * nf / 1e6,
        .day0_add_norm => 0.2 * kf / 1e3,
        else => 0.05,
    };
    return c * @max(work, 0.01);
}

fn pushUnique(out: []SuggestedCandidate, count: usize, cand: SuggestedCandidate, key: cg.KernelKey, caps: cg.SubgroupCaps) usize {
    if (count >= out.len) return count;
    if (!cg.isValidGenome(cand.genome, key, caps)) return count;
    for (out[0..count]) |ex| if (ex.genome.eql(cand.genome)) return count;
    out[count] = cand;
    return count + 1;
}

fn appendCuratedSweep(out: []SuggestedCandidate, start: usize, key: cg.KernelKey, caps: cg.SubgroupCaps) usize {
    var count = start;
    const waves = [_]u8{ 32, 64 };
    switch (key.kind) {
        .day0_gemv => {
            for (waves) |sg| {
                const list = [_]cg.Day0Genome{
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 8, .k_unroll = 1, .vec4_loads = true, .lds_tile = 0 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 16, .k_unroll = 1, .vec4_loads = true, .lds_tile = 0 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 2, .rows_per_wg = 4, .k_unroll = 2, .vec4_loads = true, .lds_tile = 0 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 8, .k_unroll = 2, .vec4_loads = true, .lds_tile = 0 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 8, .k_unroll = 1, .vec4_loads = true, .lds_tile = 2048 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 8, .rows_per_wg = 8, .k_unroll = 1, .vec4_loads = true, .lds_tile = 0 },
                };
                for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, caps);
            }
        },
        .day0_qmv => {
            for (waves) |sg| {
                const list = [_]cg.Day0Genome{
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 4, .k_unroll = 1, .vec4_loads = false, .lds_tile = 0 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 8, .k_unroll = 1, .vec4_loads = false, .lds_tile = 0 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 2, .rows_per_wg = 4, .k_unroll = 1, .vec4_loads = false, .lds_tile = 0 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 8, .k_unroll = 1, .vec4_loads = false, .lds_tile = 2048 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 8, .rows_per_wg = 8, .k_unroll = 1, .vec4_loads = false, .lds_tile = 0 },
                };
                for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, caps);
            }
        },
        .day0_gemm => {
            for (waves) |sg| {
                const list = [_]cg.Day0Genome{
                    .{ .subgroup_size = sg, .local_size_x = 128, .k_unroll = 2, .vec4_loads = true, .tile_m = 8, .tile_n = 32 },
                    .{ .subgroup_size = sg, .local_size_x = 128, .k_unroll = 2, .vec4_loads = true, .tile_m = 16, .tile_n = 32 },
                    .{ .subgroup_size = sg, .local_size_x = 256, .k_unroll = 2, .vec4_loads = true, .tile_m = 16, .tile_n = 64 },
                };
                for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, caps);
            }
        },
        .day0_qmm => {
            for (waves) |sg| {
                const list = [_]cg.Day0Genome{
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 4, .tile_m = 4 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 4, .tile_m = 8 },
                    .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 2, .rows_per_wg = 2, .tile_m = 8 },
                };
                for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, caps);
            }
        },
        .day0_add_norm => {
            for (waves) |sg| {
                for ([_]u16{ 128, 256, 512 }) |lx| {
                    count = pushUnique(out, count, .{
                        .genome = .{ .subgroup_size = sg, .local_size_x = lx, .rows_per_wg = 1 },
                        .origin = .sweep,
                    }, key, caps);
                }
            }
        },
        .day0_attn, .day0_prefill, .day0_deltanet => {
            for (waves) |sg| {
                count = pushUnique(out, count, .{
                    .genome = .{ .subgroup_size = sg, .local_size_x = sg, .rows_per_wg = 1 },
                    .origin = .sweep,
                }, key, caps);
                count = pushUnique(out, count, .{
                    .genome = .{ .subgroup_size = sg, .local_size_x = @as(u16, sg) * 4, .rows_per_wg = 1 },
                    .origin = .sweep,
                }, key, caps);
            }
        },
        else => {},
    }
    return count;
}

fn appendMutations(out: []SuggestedCandidate, start: usize, key: cg.KernelKey, best: cg.Day0Genome, caps: cg.SubgroupCaps) usize {
    var count = start;
    for ([_]u8{ 32, 64 }) |sg| {
        var c = best;
        c.subgroup_size = sg;
        c.local_size_x = @max(@as(u16, sg), (c.local_size_x / sg) * sg);
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, caps);
    }
    for ([_]u8{ 1, 2, 4 }) |ku| {
        var c = best;
        c.k_unroll = ku;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, caps);
    }
    for ([_]u16{ 0, 1024, 2048 }) |lds| {
        var c = best;
        c.lds_tile = lds;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, caps);
    }
    {
        var c = best;
        c.vec4_loads = !best.vec4_loads;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, caps);
    }
    return count;
}
