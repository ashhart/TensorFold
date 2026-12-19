//! Bit-exact zero-skipping sparse FC2 reference kernels and LJF multi-token expert planner.
const std = @import("std");
const active_mask = @import("active_mask.zig");
const w2_col = @import("w2_col.zig");

pub const Error = active_mask.Error || w2_col.Error || error{
    NonFiniteWeight,
    NonFiniteOutput,
    InvalidIndex,
    InvalidPlanConfig,
    ExpertOutOfRange,
    DuplicateExpertRoute,
};

pub const default_lane_radix: usize = 16;

fn validateBf16Shape(
    w: []const u16,
    out_dim: usize,
    inter_dim: usize,
    out_len: usize,
) Error!void {
    if (out_dim == 0 or inter_dim == 0) return error.InvalidShape;
    const total = std.math.mul(usize, out_dim, inter_dim) catch return error.DimensionOverflow;
    if (w.len != total) return error.BufferSizeMismatch;
    if (out_len < out_dim) return error.OutputTooSmall;
}

fn validateActiveInputs(
    activations: []const f32,
    inter_dim: usize,
) Error!void {
    if (inter_dim > std.math.maxInt(u32)) return error.DimensionOverflow;
    if (activations.len != inter_dim) return error.BufferSizeMismatch;
    for (activations) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteActivation;
    }
}

/// Dense ordered f32 FC2 oracle over row-major BF16 `w2_row[out_dim, inter_dim]` (seeded at `+0.0`).
pub fn denseOrderedAccumBf16(
    activations: []const f32,
    w2_row: []const u16,
    out_dim: usize,
    inter_dim: usize,
    out: []f32,
) Error!void {
    try validateBf16Shape(w2_row, out_dim, inter_dim, out.len);
    try validateActiveInputs(activations, inter_dim);
    if (w2_col.hasNonFiniteBf16(w2_row)) return error.NonFiniteWeight;

    for (0..out_dim) |o| {
        var acc: f32 = 0.0;
        const row = w2_row[o * inter_dim .. (o + 1) * inter_dim];
        for (0..inter_dim) |k| {
            const prod = activations[k] * w2_col.bf16ToF32(row[k]);
            acc = acc + prod;
            if (!std.math.isFinite(acc)) return error.NonFiniteOutput;
        }
        out[o] = acc;
    }
}

/// Zero-skipping ordered f32 FC2 over `w2_col[inter_dim, out_dim]`; 0-ULP equal to dense oracle.
pub fn sparseOrderedAccumBf16(
    activations: []const f32,
    w2_column_major: []const u16,
    out_dim: usize,
    inter_dim: usize,
    out: []f32,
) Error!active_mask.ActiveMaskSummary {
    try validateBf16Shape(w2_column_major, out_dim, inter_dim, out.len);
    try validateActiveInputs(activations, inter_dim);
    if (w2_col.hasNonFiniteBf16(w2_column_major)) return error.NonFiniteWeight;

    // Seed strictly with +0.0 so IEEE-754 RN addition of omitted +-0.0 terms is bit-identical.
    for (0..out_dim) |o| out[o] = 0.0;

    var active_count: u32 = 0;
    for (0..inter_dim) |k| {
        const a = activations[k];
        if (a == 0.0) continue;
        active_count += 1;
        const col = w2_column_major[k * out_dim .. (k + 1) * out_dim];
        for (0..out_dim) |o| {
            const prod = a * w2_col.bf16ToF32(col[o]);
            const next = out[o] + prod;
            if (!std.math.isFinite(next)) return error.NonFiniteOutput;
            out[o] = next;
        }
    }

    const total: u32 = @intCast(inter_dim);
    const zero_count: u64 = total - active_count;
    return .{
        .total_dim = total,
        .active_count = active_count,
        .sparsity_bps = @intCast((zero_count * 10000) / total),
        .has_nonfinite = false,
    };
}

/// Deterministic pairwise binary-tree reduction matching fixed-radix lane-tree accumulation.
pub fn pairwiseTreeReduce(terms: []f32) Error!f32 {
    if (terms.len == 0) return 0.0;
    for (terms) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteOutput;
    }
    var n = terms.len;
    while (n > 1) {
        const pairs = n / 2;
        for (0..pairs) |i| {
            const sum = terms[2 * i] + terms[2 * i + 1];
            if (!std.math.isFinite(sum)) return error.NonFiniteOutput;
            terms[i] = sum;
        }
        if ((n & 1) == 1) {
            terms[pairs] = terms[n - 1];
            n = pairs + 1;
        } else {
            n = pairs;
        }
    }
    // Canonicalize -0.0 to +0.0 on exact cancellation so zero outputs have one bit pattern.
    return if (terms[0] == 0.0) 0.0 else terms[0];
}

/// Fixed-radix (`radix` power-of-2, e.g. 16-lane) deterministic tree FC2 over `w2_col` BF16.
pub fn sparseTreeAccumBf16(
    allocator: std.mem.Allocator,
    activations: []const f32,
    w2_column_major: []const u16,
    out_dim: usize,
    inter_dim: usize,
    radix: usize,
    out: []f32,
) Error!active_mask.ActiveMaskSummary {
    if (radix == 0 or (radix & (radix - 1)) != 0) return error.InvalidShape;
    try validateBf16Shape(w2_column_major, out_dim, inter_dim, out.len);
    try validateActiveInputs(activations, inter_dim);
    if (w2_col.hasNonFiniteBf16(w2_column_major)) return error.NonFiniteWeight;

    const indices = try allocator.alloc(u32, inter_dim);
    defer allocator.free(indices);
    const values = try allocator.alloc(f32, inter_dim);
    defer allocator.free(values);
    const summary = try active_mask.extractActiveIndices(activations, indices, values);

    const active_n: usize = summary.active_count;
    if (active_n == 0) {
        for (0..out_dim) |o| out[o] = 0.0;
        return summary;
    }

    const bucket_count = (active_n + radix - 1) / radix;
    const lane_buf = try allocator.alloc(f32, radix);
    defer allocator.free(lane_buf);
    const bucket_partials = try allocator.alloc(f32, bucket_count);
    defer allocator.free(bucket_partials);

    for (0..out_dim) |o| {
        for (0..bucket_count) |b| {
            const start = b * radix;
            const end = @min(start + radix, active_n);
            const count = end - start;
            for (0..count) |j| {
                const k: usize = indices[start + j];
                const prod = values[start + j] * w2_col.bf16ToF32(w2_column_major[k * out_dim + o]);
                if (!std.math.isFinite(prod)) return error.NonFiniteOutput;
                lane_buf[j] = prod;
            }
            bucket_partials[b] = try pairwiseTreeReduce(lane_buf[0..count]);
        }
        out[o] = try pairwiseTreeReduce(bucket_partials);
    }
    return summary;
}

/// Dense ordered f32 FC2 oracle over row-major MXFP4 blocks `[out_dim/32, inter_dim]`.
pub fn denseOrderedAccumMxfp4(
    activations: []const f32,
    w2_blocks_row: []const w2_col.Mxfp4Block,
    out_dim: usize,
    inter_dim: usize,
    out: []f32,
) Error!void {
    const out_blocks = try w2_col.mxfp4OutBlocks(out_dim);
    if (inter_dim == 0) return error.InvalidShape;
    const total = std.math.mul(usize, out_blocks, inter_dim) catch return error.DimensionOverflow;
    if (w2_blocks_row.len != total) return error.BufferSizeMismatch;
    if (out.len < out_dim) return error.OutputTooSmall;
    try validateActiveInputs(activations, inter_dim);
    if (w2_col.hasNonFiniteMxfp4(w2_blocks_row)) return error.NonFiniteWeight;

    for (0..out_dim) |o| out[o] = 0.0;
    var decoded: [w2_col.mxfp4_group_size]f32 = undefined;
    for (0..inter_dim) |k| {
        const a = activations[k];
        for (0..out_blocks) |ob| {
            w2_col.decodeMxfp4Block(w2_blocks_row[ob * inter_dim + k], &decoded);
            const base = ob * w2_col.mxfp4_group_size;
            for (0..w2_col.mxfp4_group_size) |lane| {
                const next = out[base + lane] + a * decoded[lane];
                if (!std.math.isFinite(next)) return error.NonFiniteOutput;
                out[base + lane] = next;
            }
        }
    }
}

/// Zero-skipping ordered f32 FC2 over column-major MXFP4 blocks `[inter_dim, out_dim/32]`.
pub fn sparseOrderedAccumMxfp4(
    activations: []const f32,
    w2_blocks_col: []const w2_col.Mxfp4Block,
    out_dim: usize,
    inter_dim: usize,
    out: []f32,
) Error!active_mask.ActiveMaskSummary {
    const out_blocks = try w2_col.mxfp4OutBlocks(out_dim);
    if (inter_dim == 0) return error.InvalidShape;
    const total = std.math.mul(usize, out_blocks, inter_dim) catch return error.DimensionOverflow;
    if (w2_blocks_col.len != total) return error.BufferSizeMismatch;
    if (out.len < out_dim) return error.OutputTooSmall;
    try validateActiveInputs(activations, inter_dim);
    if (w2_col.hasNonFiniteMxfp4(w2_blocks_col)) return error.NonFiniteWeight;

    for (0..out_dim) |o| out[o] = 0.0;
    var decoded: [w2_col.mxfp4_group_size]f32 = undefined;
    var active_count: u32 = 0;
    for (0..inter_dim) |k| {
        const a = activations[k];
        if (a == 0.0) continue;
        active_count += 1;
        const col = w2_blocks_col[k * out_blocks .. (k + 1) * out_blocks];
        for (0..out_blocks) |ob| {
            w2_col.decodeMxfp4Block(col[ob], &decoded);
            const base = ob * w2_col.mxfp4_group_size;
            for (0..w2_col.mxfp4_group_size) |lane| {
                const next = out[base + lane] + a * decoded[lane];
                if (!std.math.isFinite(next)) return error.NonFiniteOutput;
                out[base + lane] = next;
            }
        }
    }

    const total_dim: u32 = @intCast(inter_dim);
    const zero_count: u64 = total_dim - active_count;
    return .{
        .total_dim = total_dim,
        .active_count = active_count,
        .sparsity_bps = @intCast((zero_count * 10000) / total_dim),
        .has_nonfinite = false,
    };
}

/// Batched multi-token sparse ordered BF16 FC2 (`c` rows `[batch_tokens, inter_dim]`).
pub fn sparseOrderedBatchBf16(
    activations_batch: []const f32,
    w2_column_major: []const u16,
    batch_tokens: usize,
    out_dim: usize,
    inter_dim: usize,
    out_batch: []f32,
) Error!u64 {
    if (batch_tokens == 0) return error.InvalidShape;
    const in_total = std.math.mul(usize, batch_tokens, inter_dim) catch return error.DimensionOverflow;
    const out_total = std.math.mul(usize, batch_tokens, out_dim) catch return error.DimensionOverflow;
    if (activations_batch.len != in_total or out_batch.len < out_total) return error.BufferSizeMismatch;
    var total_active: u64 = 0;
    for (0..batch_tokens) |t| {
        const x = activations_batch[t * inter_dim .. (t + 1) * inter_dim];
        const y = out_batch[t * out_dim .. (t + 1) * out_dim];
        const summary = try sparseOrderedAccumBf16(x, w2_column_major, out_dim, inter_dim, y);
        total_active += summary.active_count;
    }
    return total_active;
}

pub const ExpertJob = struct {
    expert_id: u32,
    token_offset: u32,
    token_count: u32,
    merged_small: bool,
};

pub const LjfDispatchPlan = struct {
    jobs: []ExpertJob,
    token_indices: []u32,
    heavy_count: usize,
    merged_small_count: usize,
    total_assignments: usize,

    pub fn deinit(self: *LjfDispatchPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.jobs);
        allocator.free(self.token_indices);
        self.* = undefined;
    }

    pub fn heavyJobs(self: *const LjfDispatchPlan) []const ExpertJob {
        return self.jobs[0..self.heavy_count];
    }

    pub fn mergedSmallJobs(self: *const LjfDispatchPlan) []const ExpertJob {
        return self.jobs[self.heavy_count..];
    }

    pub fn jobTokens(self: *const LjfDispatchPlan, job: ExpertJob) []const u32 {
        return self.token_indices[job.token_offset .. job.token_offset + job.token_count];
    }
};

fn ljfLessThan(_: void, a: ExpertJob, b: ExpertJob) bool {
    if (a.token_count != b.token_count) return a.token_count > b.token_count;
    return a.expert_id < b.expert_id;
}

/// Plans Longest-Job-First expert dispatch, partitioning `y >= mcnt` heavy vs `y < mcnt` merged jobs.
pub fn planLjfGroups(
    allocator: std.mem.Allocator,
    num_experts: u32,
    batch_tokens: u32,
    top_k: u32,
    token_experts: []const u32,
    mcnt_threshold: u32,
) Error!LjfDispatchPlan {
    if (num_experts == 0 or batch_tokens == 0 or top_k == 0 or mcnt_threshold == 0) {
        return error.InvalidPlanConfig;
    }
    if (top_k > num_experts) return error.InvalidPlanConfig;
    const total = std.math.mul(usize, batch_tokens, top_k) catch return error.DimensionOverflow;
    if (total > std.math.maxInt(u32)) return error.DimensionOverflow;
    if (token_experts.len != total) return error.InvalidPlanConfig;

    const counts = try allocator.alloc(u32, num_experts);
    defer allocator.free(counts);
    @memset(counts, 0);

    for (0..batch_tokens) |t| {
        const row = token_experts[t * top_k .. (t + 1) * top_k];
        for (row, 0..) |e, i| {
            if (e >= num_experts) return error.ExpertOutOfRange;
            for (row[0..i]) |prev| {
                if (prev == e) return error.DuplicateExpertRoute;
            }
            counts[e] += 1;
        }
    }

    var active_experts: usize = 0;
    for (counts) |c| {
        if (c > 0) active_experts += 1;
    }

    const jobs = try allocator.alloc(ExpertJob, active_experts);
    errdefer allocator.free(jobs);
    const token_indices = try allocator.alloc(u32, total);
    errdefer allocator.free(token_indices);

    var j: usize = 0;
    for (counts, 0..) |c, e| {
        if (c > 0) {
            jobs[j] = .{
                .expert_id = @intCast(e),
                .token_offset = 0,
                .token_count = c,
                .merged_small = c < mcnt_threshold,
            };
            j += 1;
        }
    }
    std.mem.sort(ExpertJob, jobs, {}, ljfLessThan);

    const expert_slot = try allocator.alloc(u32, num_experts);
    defer allocator.free(expert_slot);
    @memset(expert_slot, std.math.maxInt(u32));

    var offset: u32 = 0;
    var heavy: usize = 0;
    for (jobs, 0..) |*job, idx| {
        job.token_offset = offset;
        offset += job.token_count;
        if (!job.merged_small) heavy += 1;
        expert_slot[job.expert_id] = @intCast(idx);
    }

    const cursors = try allocator.alloc(u32, active_experts);
    defer allocator.free(cursors);
    @memset(cursors, 0);

    for (0..batch_tokens) |t| {
        const row = token_experts[t * top_k .. (t + 1) * top_k];
        for (row) |e| {
            const idx = expert_slot[e];
            const dst = jobs[idx].token_offset + cursors[idx];
            token_indices[dst] = @intCast(t);
            cursors[idx] += 1;
        }
    }

    return .{
        .jobs = jobs,
        .token_indices = token_indices,
        .heavy_count = heavy,
        .merged_small_count = active_experts - heavy,
        .total_assignments = total,
    };
}
