//! Strict FP32 Ling-3.2-Flash sigmoid+bias grouped Top-K router and 1M YaRN/NTK RoPE reference.
const std = @import("std");
const cfg_mod = @import("config.zig");

pub const MAX_EXPERTS = cfg_mod.MAX_EXPERTS;
pub const MAX_TOP_K = cfg_mod.MAX_TOP_K;
pub const MAX_GROUPS = cfg_mod.MAX_GROUPS;
pub const MAX_POSITION_EMBEDDINGS = cfg_mod.MAX_POSITION_EMBEDDINGS;
pub const RopeScalingKind = cfg_mod.RopeScalingKind;
pub const RopeScheduleConfig = cfg_mod.RopeScheduleConfig;
pub const LingConfig = cfg_mod.LingConfig;

pub const RouteError = error{
    InvalidRouterSpec,
    LengthMismatch,
    NonFiniteInput,
    NonFiniteOutput,
    ZeroWeightNorm,
};

pub const RopeError = error{
    InvalidRopeSchedule,
    PositionOutOfRange,
    LengthMismatch,
    NonFiniteFrequency,
    OutOfMemory,
};

/// Routing geometry for Ling-3.2-Flash sigmoid-with-expert-bias grouped Top-K selection.
pub const RouterSpec = struct {
    num_experts: u32,
    top_k: u32,
    n_group: u32 = 1,
    topk_group: u32 = 1,
    routed_scaling_factor: f32 = 1.0,
    norm_topk_prob: bool = true,
    norm_eps: f32 = 1e-20,

    pub fn fromConfig(c: LingConfig) RouterSpec {
        return .{
            .num_experts = c.num_experts,
            .top_k = c.num_experts_per_tok,
            .n_group = c.n_group,
            .topk_group = c.topk_group,
            .routed_scaling_factor = c.routed_scaling_factor,
            .norm_topk_prob = c.norm_topk_prob,
        };
    }

    pub fn validate(self: RouterSpec) RouteError!void {
        if (self.num_experts == 0 or self.num_experts > MAX_EXPERTS) return error.InvalidRouterSpec;
        if (self.top_k == 0 or self.top_k > MAX_TOP_K or self.top_k > self.num_experts) {
            return error.InvalidRouterSpec;
        }
        if (self.n_group == 0 or self.n_group > MAX_GROUPS or self.num_experts % self.n_group != 0) {
            return error.InvalidRouterSpec;
        }
        const gs = self.num_experts / self.n_group;
        if (self.n_group > 1 and gs < 2) return error.InvalidRouterSpec;
        if (self.topk_group == 0 or self.topk_group > self.n_group) return error.InvalidRouterSpec;
        const kept_cap = std.math.mul(u32, self.topk_group, gs) catch return error.InvalidRouterSpec;
        if (self.top_k > kept_cap) return error.InvalidRouterSpec;
        if (!std.math.isFinite(self.routed_scaling_factor) or self.routed_scaling_factor <= 0.0) {
            return error.InvalidRouterSpec;
        }
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps < 0.0) {
            return error.InvalidRouterSpec;
        }
    }
};

pub const ExpertPick = struct {
    expert_id: u32,
    weight: f32,
};

pub const RouteReceipt = struct {
    selected_count: u32,
    kept_group_mask: u32,
    raw_weight_sum: f32,
    scaled_weight_sum: f32,
};

/// Strict IEEE-754 FP32 overflow-free logistic sigmoid matching Ling router semantics.
pub fn sigmoidStrictF32(x: f32) f32 {
    @setFloatMode(.strict);
    const a: f32 = @abs(x);
    const y: f32 = 1.0 / (1.0 + @exp(a));
    return if (x < 0.0) y else 1.0 - y;
}

/// Bit-exact strict-FP32 sigmoid+bias grouped Top-K router with lowest-ID tie-breaking.
pub fn routeSigmoidGroupedTopK(
    spec: RouterSpec,
    logits: []const f32,
    expert_bias: []const f32,
    out_picks: []ExpertPick,
) RouteError!RouteReceipt {
    @setFloatMode(.strict);
    try spec.validate();

    const ne: usize = @intCast(spec.num_experts);
    const topk: usize = @intCast(spec.top_k);
    if (logits.len != ne or expert_bias.len != ne or out_picks.len != topk) {
        return error.LengthMismatch;
    }

    var scores: [MAX_EXPERTS]f32 = undefined;
    var choice: [MAX_EXPERTS]f32 = undefined;
    var eligible: [MAX_EXPERTS]bool = @splat(true);

    for (0..ne) |e| {
        const l = logits[e];
        const b = expert_bias[e];
        if (!std.math.isFinite(l) or !std.math.isFinite(b)) return error.NonFiniteInput;
        const s = sigmoidStrictF32(l);
        const c = s + b;
        if (!std.math.isFinite(s) or !std.math.isFinite(c)) return error.NonFiniteOutput;
        scores[e] = s;
        choice[e] = c;
    }

    var kept_mask: u32 = 0;
    if (spec.n_group > 1) {
        const ng: usize = @intCast(spec.n_group);
        const gs: usize = @intCast(spec.num_experts / spec.n_group);
        var gscore: [MAX_GROUPS]f32 = @splat(-std.math.inf(f32));
        for (0..ng) |g| {
            var best_a: f32 = -std.math.inf(f32);
            var best_b: f32 = -std.math.inf(f32);
            for (0..gs) |j| {
                const c = choice[g * gs + j];
                if (c > best_a) {
                    best_b = best_a;
                    best_a = c;
                } else if (c > best_b) {
                    best_b = c;
                }
            }
            const gsum = best_a + best_b;
            if (!std.math.isFinite(gsum)) return error.NonFiniteOutput;
            gscore[g] = gsum;
        }

        var g_live: [MAX_GROUPS]bool = @splat(true);
        for (0..@as(usize, @intCast(spec.topk_group))) |_| {
            var best_g: usize = ng;
            var best_s: f32 = -std.math.inf(f32);
            for (0..ng) |g| {
                if (!g_live[g]) continue;
                if (best_g == ng or gscore[g] > best_s or (gscore[g] == best_s and g < best_g)) {
                    best_s = gscore[g];
                    best_g = g;
                }
            }
            std.debug.assert(best_g < ng);
            g_live[best_g] = false;
            kept_mask |= @as(u32, 1) << @intCast(best_g);
        }

        for (0..ne) |e| {
            const g: u5 = @intCast(e / gs);
            if (((kept_mask >> g) & 1) == 0) eligible[e] = false;
        }
    } else {
        kept_mask = 1;
    }

    var raw_sum: f32 = 0.0;
    for (0..topk) |slot| {
        var best_id: usize = ne;
        var best_c: f32 = -std.math.inf(f32);
        for (0..ne) |e| {
            if (!eligible[e]) continue;
            if (best_id == ne or choice[e] > best_c or (choice[e] == best_c and e < best_id)) {
                best_c = choice[e];
                best_id = e;
            }
        }
        std.debug.assert(best_id < ne);
        eligible[best_id] = false;
        const w = scores[best_id];
        out_picks[slot] = .{ .expert_id = @intCast(best_id), .weight = w };
        raw_sum += w;
    }

    var scaled_sum: f32 = 0.0;
    if (spec.norm_topk_prob) {
        const denom: f32 = raw_sum + spec.norm_eps;
        if (!std.math.isFinite(denom) or denom <= 0.0) return error.ZeroWeightNorm;
        for (out_picks) |*p| {
            const nw = (p.weight / denom) * spec.routed_scaling_factor;
            if (!std.math.isFinite(nw)) return error.NonFiniteOutput;
            p.weight = nw;
            scaled_sum += nw;
        }
    } else {
        for (out_picks) |*p| {
            const sw = p.weight * spec.routed_scaling_factor;
            if (!std.math.isFinite(sw)) return error.NonFiniteOutput;
            p.weight = sw;
            scaled_sum += sw;
        }
    }
    if (!std.math.isFinite(scaled_sum)) return error.NonFiniteOutput;

    return .{
        .selected_count = spec.top_k,
        .kept_group_mask = kept_mask,
        .raw_weight_sum = raw_sum,
        .scaled_weight_sum = scaled_sum,
    };
}

/// Computes the exact YaRN attention scaling factor (mscale) in strict FP64.
pub fn yarnMscale(factor: f64, mscale: f64, mscale_all_dim: f64, override: ?f64) RopeError!f64 {
    @setFloatMode(.strict);
    if (override) |ov| {
        if (!std.math.isFinite(ov) or ov <= 0.0) return error.InvalidRopeSchedule;
        return ov;
    }
    if (!std.math.isFinite(factor) or factor < 1.0) return error.InvalidRopeSchedule;
    if (!std.math.isFinite(mscale) or mscale <= 0.0) return error.InvalidRopeSchedule;
    if (!std.math.isFinite(mscale_all_dim) or mscale_all_dim < 0.0) return error.InvalidRopeSchedule;
    if (factor == 1.0) return 1.0;

    const num = 0.1 * mscale * @log(factor) + 1.0;
    if (mscale_all_dim > 0.0) {
        const den = 0.1 * mscale_all_dim * @log(factor) + 1.0;
        if (!std.math.isFinite(den) or den <= 0.0) return error.InvalidRopeSchedule;
        const ratio = num / den;
        if (!std.math.isFinite(ratio) or ratio <= 0.0) return error.InvalidRopeSchedule;
        return ratio;
    }
    if (!std.math.isFinite(num) or num <= 0.0) return error.InvalidRopeSchedule;
    return num;
}

/// Precomputed FP64 and FP32 partial-RoPE / YaRN / NTK inverse-frequency schedule table.
pub const RopeTable = struct {
    rotary_dim: u32,
    max_position_embeddings: u32,
    attention_factor_f64: f64,
    attention_factor_f32: f32,
    inv_freq_f64: []f64,
    inv_freq_f32: []f32,

    pub fn deinit(self: *RopeTable, allocator: std.mem.Allocator) void {
        allocator.free(self.inv_freq_f32);
        allocator.free(self.inv_freq_f64);
        self.* = undefined;
    }

    pub fn halfDim(self: *const RopeTable) usize {
        return self.inv_freq_f64.len;
    }

    /// Evaluates exact FP64 scaled cos and sin at position pos up to max_position_embeddings.
    pub fn evalCosSinF64(
        self: *const RopeTable,
        pos: u32,
        out_cos: []f64,
        out_sin: []f64,
    ) RopeError!void {
        @setFloatMode(.strict);
        if (pos > self.max_position_embeddings) return error.PositionOutOfRange;
        const half = self.inv_freq_f64.len;
        if (out_cos.len != half or out_sin.len != half) return error.LengthMismatch;
        const pos_f: f64 = @floatFromInt(pos);
        const scale = self.attention_factor_f64;
        for (self.inv_freq_f64, 0..) |inv_f, k| {
            const angle = pos_f * inv_f;
            const c = @cos(angle) * scale;
            const s = @sin(angle) * scale;
            if (!std.math.isFinite(c) or !std.math.isFinite(s)) return error.NonFiniteFrequency;
            out_cos[k] = c;
            out_sin[k] = s;
        }
    }

    /// Evaluates phase-accurate FP32 scaled cos and sin at pos <= 1M within <= 1 ULP of FP64.
    pub fn evalCosSinF32(
        self: *const RopeTable,
        pos: u32,
        out_cos: []f32,
        out_sin: []f32,
    ) RopeError!void {
        @setFloatMode(.strict);
        if (pos > self.max_position_embeddings) return error.PositionOutOfRange;
        const half = self.inv_freq_f64.len;
        if (out_cos.len != half or out_sin.len != half) return error.LengthMismatch;
        const pos_f: f64 = @floatFromInt(pos);
        const scale = self.attention_factor_f64;
        for (self.inv_freq_f64, 0..) |inv_f, k| {
            const angle = pos_f * inv_f;
            const c32: f32 = @floatCast(@cos(angle) * scale);
            const s32: f32 = @floatCast(@sin(angle) * scale);
            if (!std.math.isFinite(c32) or !std.math.isFinite(s32)) return error.NonFiniteFrequency;
            out_cos[k] = c32;
            out_sin[k] = s32;
        }
    }
};

/// Builds a validated FP64/FP32 inverse-frequency RoPE table supporting positions up to 1M.
pub fn buildRopeTable(
    allocator: std.mem.Allocator,
    schedule: RopeScheduleConfig,
    max_position_embeddings: u32,
) RopeError!RopeTable {
    @setFloatMode(.strict);
    if (schedule.rotary_dim < 2 or schedule.rotary_dim > cfg_mod.MAX_HEAD_DIM or schedule.rotary_dim % 2 != 0) {
        return error.InvalidRopeSchedule;
    }
    if (max_position_embeddings == 0 or max_position_embeddings > MAX_POSITION_EMBEDDINGS) {
        return error.InvalidRopeSchedule;
    }
    if (!std.math.isFinite(schedule.rope_theta) or schedule.rope_theta <= 1.0) {
        return error.InvalidRopeSchedule;
    }
    if (!std.math.isFinite(schedule.factor) or schedule.factor < 1.0 or
        schedule.factor > cfg_mod.MAX_ROPE_FACTOR)
    {
        return error.InvalidRopeSchedule;
    }
    if (schedule.original_max_position_embeddings == 0 or
        schedule.original_max_position_embeddings > max_position_embeddings)
    {
        return error.InvalidRopeSchedule;
    }
    if (!std.math.isFinite(schedule.beta_fast) or !std.math.isFinite(schedule.beta_slow) or
        schedule.beta_slow <= 0.0 or schedule.beta_fast <= schedule.beta_slow)
    {
        return error.InvalidRopeSchedule;
    }

    const attn_f64 = switch (schedule.kind) {
        .yarn => try yarnMscale(
            schedule.factor,
            schedule.mscale,
            schedule.mscale_all_dim,
            schedule.attention_factor_override,
        ),
        .default, .ntk => if (schedule.attention_factor_override) |ov| blk: {
            if (!std.math.isFinite(ov) or ov <= 0.0) return error.InvalidRopeSchedule;
            break :blk ov;
        } else 1.0,
    };
    const attn_f32: f32 = @floatCast(attn_f64);
    if (!std.math.isFinite(attn_f32) or attn_f32 <= 0.0) return error.NonFiniteFrequency;

    const half: usize = @intCast(schedule.rotary_dim / 2);
    const inv_f64 = try allocator.alloc(f64, half);
    errdefer allocator.free(inv_f64);
    const inv_f32 = try allocator.alloc(f32, half);
    errdefer allocator.free(inv_f32);

    const dim_f: f64 = @floatFromInt(schedule.rotary_dim);
    const log_base = @log(schedule.rope_theta);
    const orig_f: f64 = @floatFromInt(schedule.original_max_position_embeddings);

    const low_raw = @floor(yarnCorrectionDim(schedule.beta_fast, dim_f, log_base, orig_f));
    const high_raw = @ceil(yarnCorrectionDim(schedule.beta_slow, dim_f, log_base, orig_f));
    const all_interp = high_raw <= 0.0;
    const all_extrap = low_raw >= dim_f - 1.0;
    const low = std.math.clamp(low_raw, 0.0, dim_f - 1.0);
    const high_clamped = std.math.clamp(high_raw, low, dim_f - 1.0);
    const high = if (high_clamped == low) high_clamped + 0.001 else high_clamped;

    const ntk_base = if (schedule.kind == .ntk and schedule.factor > 1.0) blk: {
        const exp_scale = if (schedule.rotary_dim > 2)
            std.math.pow(f64, schedule.factor, dim_f / (dim_f - 2.0))
        else
            schedule.factor;
        break :blk schedule.rope_theta * exp_scale;
    } else schedule.rope_theta;

    for (0..half) |k| {
        const kf: f64 = @floatFromInt(k);
        const exponent = (2.0 * kf) / dim_f;
        const freq_val: f64 = switch (schedule.kind) {
            .default => 1.0 / std.math.pow(f64, schedule.rope_theta, exponent),
            .ntk => 1.0 / std.math.pow(f64, ntk_base, exponent),
            .yarn => blk: {
                const pos_freq = std.math.pow(f64, schedule.rope_theta, exponent);
                const extra = 1.0 / pos_freq;
                const inter = 1.0 / (schedule.factor * pos_freq);
                const ramp: f64 = if (all_interp)
                    1.0
                else if (all_extrap)
                    0.0
                else
                    std.math.clamp((kf - low) / (high - low), 0.0, 1.0);
                break :blk inter * ramp + extra * (1.0 - ramp);
            },
        };
        if (!std.math.isFinite(freq_val) or freq_val <= 0.0) return error.NonFiniteFrequency;
        const f32_val: f32 = @floatCast(freq_val);
        if (!std.math.isFinite(f32_val) or f32_val <= 0.0) return error.NonFiniteFrequency;
        inv_f64[k] = freq_val;
        inv_f32[k] = f32_val;
    }

    return .{
        .rotary_dim = schedule.rotary_dim,
        .max_position_embeddings = max_position_embeddings,
        .attention_factor_f64 = attn_f64,
        .attention_factor_f32 = attn_f32,
        .inv_freq_f64 = inv_f64,
        .inv_freq_f32 = inv_f32,
    };
}

/// Computes unsigned IEEE-754 FP32 ULP distance between two finite floats.
pub fn ulpDistanceF32(a: f32, b: f32) u32 {
    if (!std.math.isFinite(a) or !std.math.isFinite(b)) return std.math.maxInt(u32);
    if (a == b) return 0;
    const oa = orderedF32Bits(a);
    const ob = orderedF32Bits(b);
    return if (oa >= ob) oa - ob else ob - oa;
}

fn orderedF32Bits(x: f32) u32 {
    if (x == 0.0) return 0x8000_0000;
    const bits: u32 = @bitCast(x);
    return if ((bits & 0x8000_0000) != 0)
        0x8000_0000 -% (bits & 0x7fff_ffff)
    else
        bits ^ 0x8000_0000;
}

fn yarnCorrectionDim(rotations: f64, dim: f64, log_base: f64, orig_max_pos: f64) f64 {
    return (dim * @log(orig_max_pos / (rotations * 2.0 * std.math.pi))) / (2.0 * log_base);
}
