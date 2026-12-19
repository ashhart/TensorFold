//! Strict 0-ULP FP32 reference comparing ungrouped and LJF-grouped batched MoE FC1 execution.
const std = @import("std");
const plan_mod = @import("ljf_plan.zig");

pub const LjfPlan = plan_mod.LjfPlan;

pub const Fc1Error = error{
    InvalidDimensions,
    InvalidActivation,
    InvalidPlan,
    LengthMismatch,
    ExpertOutOfRange,
    DuplicateExpertInToken,
    InvalidRoutingWeight,
    NonFiniteInput,
    NonFiniteOutput,
    OutOfMemory,
};

/// Supported gated FC1 activations evaluated in strict IEEE-754 FP32.
pub const Activation = union(enum) {
    silu,
    clamped_relu2: f32,

    pub fn validate(self: Activation) Fc1Error!void {
        switch (self) {
            .silu => {},
            .clamped_relu2 => |limit| {
                if (!std.math.isFinite(limit) or limit <= 0.0) {
                    return error.InvalidActivation;
                }
            },
        }
    }
};

/// Contiguous FP32 gate and up projection matrices shaped [num_experts, inter_dim, hidden_dim].
pub const ExpertWeights = struct {
    num_experts: u32,
    hidden_dim: u32,
    inter_dim: u32,
    w_gate: []const f32,
    w_up: []const f32,

    pub fn validate(self: ExpertWeights) Fc1Error!void {
        if (self.num_experts == 0 or self.num_experts > plan_mod.MAX_EXPERTS) {
            return error.InvalidDimensions;
        }
        if (self.hidden_dim == 0 or self.inter_dim == 0) {
            return error.InvalidDimensions;
        }
        const expected = try checkedMatrixElems(self.num_experts, self.inter_dim, self.hidden_dim);
        if (self.w_gate.len != expected or self.w_up.len != expected) {
            return error.LengthMismatch;
        }
        for (self.w_gate) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteInput;
        }
        for (self.w_up) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteInput;
        }
    }

    pub fn gateRow(self: ExpertWeights, expert_id: u32, neuron: usize) []const f32 {
        const h: usize = @intCast(self.hidden_dim);
        const inter: usize = @intCast(self.inter_dim);
        const offset = (@as(usize, @intCast(expert_id)) * inter + neuron) * h;
        return self.w_gate[offset .. offset + h];
    }

    pub fn upRow(self: ExpertWeights, expert_id: u32, neuron: usize) []const f32 {
        const h: usize = @intCast(self.hidden_dim);
        const inter: usize = @intCast(self.inter_dim);
        const offset = (@as(usize, @intCast(expert_id)) * inter + neuron) * h;
        return self.w_up[offset .. offset + h];
    }
};

/// Exact 32-bit IEEE-754 parity report between ungrouped and LJF-grouped FC1 outputs.
pub const BitExactReport = struct {
    matched: bool,
    total_elements: usize,
    mismatch_count: usize,
    first_mismatch_index: ?usize,
    first_expected_bits: u32,
    first_actual_bits: u32,
};

/// Evaluates strict sequential FP32 dot product without reassociation or contraction drift.
pub fn dotStrictF32(a: []const f32, b: []const f32) f32 {
    @setFloatMode(.strict);
    std.debug.assert(a.len == b.len);
    var acc: f32 = 0.0;
    for (a, b) |x, y| {
        acc += x * y;
    }
    return acc;
}

/// Evaluates gated activation in strict IEEE-754 FP32 for SwiGLU or Clamped-ReLU2.
pub fn applyActivationStrict(gate: f32, up: f32, activation: Activation) Fc1Error!f32 {
    @setFloatMode(.strict);
    try activation.validate();
    if (!std.math.isFinite(gate) or !std.math.isFinite(up)) return error.NonFiniteOutput;
    const out: f32 = switch (activation) {
        .silu => blk: {
            const denom: f32 = 1.0 + @exp(-gate);
            const silu_v: f32 = gate / denom;
            break :blk silu_v * up;
        },
        .clamped_relu2 => |limit| blk: {
            const pos: f32 = if (gate > 0.0) gate else 0.0;
            const clamped: f32 = if (pos < limit) pos else limit;
            const sq: f32 = clamped * clamped;
            break :blk sq * up;
        },
    };
    if (!std.math.isFinite(out)) return error.NonFiniteOutput;
    return out;
}

/// Computes baseline ungrouped FC1 directly per (token, top_k slot) into out[slot * inter_dim..].
pub fn evalUngroupedFc1(
    batch_tokens: u32,
    top_k: u32,
    expert_ids: []const u32,
    expert_weights: []const f32,
    hidden: []const f32,
    weights: ExpertWeights,
    activation: Activation,
    apply_router_weight: bool,
    out: []f32,
) Fc1Error!void {
    @setFloatMode(.strict);
    try activation.validate();
    try weights.validate();
    if (batch_tokens == 0 or batch_tokens > plan_mod.MAX_BATCH_TOKENS) {
        return error.InvalidDimensions;
    }
    if (top_k == 0 or top_k > plan_mod.MAX_TOP_K or top_k > weights.num_experts) {
        return error.InvalidDimensions;
    }

    const total_assignments = std.math.mul(usize, @intCast(batch_tokens), @intCast(top_k)) catch {
        return error.InvalidDimensions;
    };
    const h: usize = @intCast(weights.hidden_dim);
    const inter: usize = @intCast(weights.inter_dim);
    const expected_hidden = std.math.mul(usize, @intCast(batch_tokens), h) catch {
        return error.InvalidDimensions;
    };
    const expected_out = std.math.mul(usize, total_assignments, inter) catch {
        return error.InvalidDimensions;
    };
    if (expert_ids.len != total_assignments or expert_weights.len != total_assignments or
        hidden.len != expected_hidden or out.len != expected_out)
    {
        return error.LengthMismatch;
    }
    for (hidden) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }

    const k_usize: usize = @intCast(top_k);
    for (0..@as(usize, @intCast(batch_tokens))) |t| {
        const base = t * k_usize;
        const row_ids = expert_ids[base .. base + k_usize];
        const row_w = expert_weights[base .. base + k_usize];
        for (row_ids, row_w, 0..) |eid, w, slot| {
            if (eid >= weights.num_experts) return error.ExpertOutOfRange;
            if (!std.math.isFinite(w) or w <= 0.0) return error.InvalidRoutingWeight;
            for (row_ids[0..slot]) |prev| {
                if (prev == eid) return error.DuplicateExpertInToken;
            }
        }
    }

    for (0..@as(usize, @intCast(batch_tokens))) |t| {
        const x = hidden[t * h .. (t + 1) * h];
        for (0..k_usize) |s| {
            const flat = t * k_usize + s;
            const eid = expert_ids[flat];
            const rw = expert_weights[flat];
            const dst = out[flat * inter .. (flat + 1) * inter];
            for (0..inter) |j| {
                const g_val = dotStrictF32(x, weights.gateRow(eid, j));
                const u_val = dotStrictF32(x, weights.upRow(eid, j));
                var y = try applyActivationStrict(g_val, u_val, activation);
                if (apply_router_weight) {
                    y = y * rw;
                    if (!std.math.isFinite(y)) return error.NonFiniteOutput;
                }
                dst[j] = y;
            }
        }
    }
}

/// Executes unified LJF gather, tile-bucketed grouped FC1, and inverse scatter-back in strict FP32.
pub fn evalLjfGroupedFc1(
    allocator: std.mem.Allocator,
    plan: *const LjfPlan,
    hidden: []const f32,
    weights: ExpertWeights,
    activation: Activation,
    apply_router_weight: bool,
    out: []f32,
) Fc1Error!void {
    @setFloatMode(.strict);
    try activation.validate();
    try weights.validate();
    if (!plan.validateInvariants()) return error.InvalidPlan;
    if (plan.num_experts != weights.num_experts) return error.InvalidPlan;

    const h: usize = @intCast(weights.hidden_dim);
    const inter: usize = @intCast(weights.inter_dim);
    const n_assign: usize = @intCast(plan.total_assignments);
    const expected_hidden = std.math.mul(usize, @intCast(plan.batch_tokens), h) catch {
        return error.InvalidDimensions;
    };
    const expected_out = std.math.mul(usize, n_assign, inter) catch {
        return error.InvalidDimensions;
    };
    const gathered_elems = std.math.mul(usize, n_assign, h) catch {
        return error.InvalidDimensions;
    };
    if (hidden.len != expected_hidden or out.len != expected_out) {
        return error.LengthMismatch;
    }
    for (hidden) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }

    const gathered_x = try allocator.alloc(f32, gathered_elems);
    defer allocator.free(gathered_x);

    const grouped_out = try allocator.alloc(f32, expected_out);
    defer allocator.free(grouped_out);

    for (0..n_assign) |g| {
        const tok: usize = @intCast(plan.grouped_token_ids[g]);
        @memcpy(gathered_x[g * h .. (g + 1) * h], hidden[tok * h .. (tok + 1) * h]);
    }

    for (plan.tiles) |tile| {
        const eid = tile.expert_id;
        const start: usize = @intCast(tile.row_start);
        const len: usize = @intCast(tile.row_len);
        for (start..start + len) |g| {
            const x = gathered_x[g * h .. (g + 1) * h];
            const rw = plan.grouped_weights[g];
            const dst = grouped_out[g * inter .. (g + 1) * inter];
            for (0..inter) |j| {
                const g_val = dotStrictF32(x, weights.gateRow(eid, j));
                const u_val = dotStrictF32(x, weights.upRow(eid, j));
                var y = try applyActivationStrict(g_val, u_val, activation);
                if (apply_router_weight) {
                    y = y * rw;
                    if (!std.math.isFinite(y)) return error.NonFiniteOutput;
                }
                dst[j] = y;
            }
        }
    }

    for (0..n_assign) |orig_slot| {
        const g: usize = @intCast(plan.scatter_index[orig_slot]);
        @memcpy(
            out[orig_slot * inter .. (orig_slot + 1) * inter],
            grouped_out[g * inter .. (g + 1) * inter],
        );
    }
}

/// Compares two FP32 slices for exact 0-ULP bit-for-bit identity via @bitCast(u32).
pub fn compareBitExact(expected: []const f32, actual: []const f32) BitExactReport {
    if (expected.len != actual.len) {
        return .{
            .matched = false,
            .total_elements = @max(expected.len, actual.len),
            .mismatch_count = @max(expected.len, actual.len) - @min(expected.len, actual.len),
            .first_mismatch_index = @min(expected.len, actual.len),
            .first_expected_bits = 0,
            .first_actual_bits = 0,
        };
    }
    var mismatches: usize = 0;
    var first_idx: ?usize = null;
    var first_exp: u32 = 0;
    var first_act: u32 = 0;
    for (expected, actual, 0..) |e, a, idx| {
        const eb: u32 = @bitCast(e);
        const ab: u32 = @bitCast(a);
        if (eb != ab) {
            if (first_idx == null) {
                first_idx = idx;
                first_exp = eb;
                first_act = ab;
            }
            mismatches += 1;
        }
    }
    return .{
        .matched = mismatches == 0,
        .total_elements = expected.len,
        .mismatch_count = mismatches,
        .first_mismatch_index = first_idx,
        .first_expected_bits = first_exp,
        .first_actual_bits = first_act,
    };
}

fn checkedMatrixElems(num_experts: u32, inter_dim: u32, hidden_dim: u32) Fc1Error!usize {
    const ei = std.math.mul(usize, @intCast(num_experts), @intCast(inter_dim)) catch {
        return error.InvalidDimensions;
    };
    return std.math.mul(usize, ei, @intCast(hidden_dim)) catch error.InvalidDimensions;
}
