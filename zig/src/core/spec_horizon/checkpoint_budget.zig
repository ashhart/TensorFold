//! Intermediate prefill prefix KV checkpoint planner with strictly bounded extra work overhead.

const std = @import("std");

pub const default_extra_work_fraction: f64 = 0.05;
pub const default_max_checkpoints: u32 = 32;
pub const default_barrier_chunk_fraction: f64 = 0.15;
pub const default_write_cost_ratio: f64 = 0.015;

pub const Error = error{
    InvalidChunkTokens,
    InvalidBlockTokens,
    InvalidExtraWorkFraction,
    InvalidCostModel,
    BufferTooSmall,
};

/// Cost parameters bounding checkpoint flush barriers and incremental KV persistence overhead.
pub const CostModel = struct {
    barrier_chunk_fraction: f64 = default_barrier_chunk_fraction,
    write_cost_ratio: f64 = default_write_cost_ratio,

    /// Reject negative or non-finite checkpoint cost ratios.
    pub fn validate(self: CostModel) Error!void {
        if (!std.math.isFinite(self.barrier_chunk_fraction) or self.barrier_chunk_fraction < 0.0) {
            return error.InvalidCostModel;
        }
        if (!std.math.isFinite(self.write_cost_ratio) or self.write_cost_ratio < 0.0) {
            return error.InvalidCostModel;
        }
    }
};

/// Planning inputs specifying prompt length, prefill chunking, KV block grid, and extra-work cap.
pub const Request = struct {
    prompt_tokens: u64,
    chunk_tokens: u64,
    block_tokens: u64,
    extra_work_fraction: f64 = default_extra_work_fraction,
    max_checkpoints: u32 = default_max_checkpoints,
    cost_model: CostModel = .{},

    /// Validate chunk/block alignment inputs and extra-work fraction in `[0.0, 1.0]`.
    pub fn validate(self: Request) Error!void {
        if (self.chunk_tokens == 0) return error.InvalidChunkTokens;
        if (self.block_tokens == 0) return error.InvalidBlockTokens;
        if (!std.math.isFinite(self.extra_work_fraction) or
            self.extra_work_fraction < 0.0 or
            self.extra_work_fraction > 1.0)
        {
            return error.InvalidExtraWorkFraction;
        }
        try self.cost_model.validate();
    }
};

/// Summary metadata for a deterministic intermediate checkpoint plan.
pub const PlanSummary = struct {
    prompt_tokens: u64,
    grid_tokens: u64,
    checkpoint_count: u32,
    max_interior_slots: u64,
    actual_extra_work_fraction: f64,
    budget_extra_work_fraction: f64,
    last_checkpoint_token: u64,
};

/// Stack-slice result returned by `planInto`.
pub const SlicePlan = struct {
    summary: PlanSummary,
    positions: []u64,
};

/// Heap-owned checkpoint plan returned by `plan`.
pub const OwnedPlan = struct {
    summary: PlanSummary,
    positions: []u64,

    /// Release the owned checkpoint position slice (no-op when empty).
    pub fn deinit(self: *OwnedPlan, allocator: std.mem.Allocator) void {
        if (self.positions.len > 0) allocator.free(self.positions);
        self.positions = &.{};
    }
};

/// Reuse metrics for a follow-up turn or mid-prompt edit against planned checkpoints.
pub const WarmHitStats = struct {
    reused_tokens: u64,
    recompute_tokens: u64,
    reuse_fraction: f64,
};

/// Overflow-safe least common multiple of positive chunk and block token sizes.
pub fn checkedLcm(a: u64, b: u64) ?u64 {
    if (a == 0 or b == 0) return null;
    const g = std.math.gcd(a, b);
    const scaled = a / g;
    const product = @mulWithOverflow(scaled, b);
    return if (product[1] != 0) null else product[0];
}

/// Overflow-safe check for whether `prompt_tokens < 2 * chunk_tokens`.
pub fn isPromptTooShort(prompt_tokens: u64, chunk_tokens: u64) bool {
    if (chunk_tokens > std.math.maxInt(u64) / 2) return true;
    return prompt_tokens < chunk_tokens * 2;
}

/// Exact extra-work fraction incurred by `checkpoint_count` checkpoints ending at `last_checkpoint_token`.
pub fn extraWorkFraction(request: Request, checkpoint_count: u32, last_checkpoint_token: u64) Error!f64 {
    try request.validate();
    if (checkpoint_count == 0 or request.prompt_tokens == 0) return 0.0;
    const p: f64 = @floatFromInt(request.prompt_tokens);
    const c: f64 = @floatFromInt(request.chunk_tokens);
    const k: f64 = @floatFromInt(checkpoint_count);
    const last: f64 = @floatFromInt(last_checkpoint_token);
    const barrier_ratio = (k * request.cost_model.barrier_chunk_fraction) * (c / p);
    const write_ratio = request.cost_model.write_cost_ratio * (last / p);
    return barrier_ratio + write_ratio;
}

/// Compute the deterministic checkpoint count and bounded overhead summary without allocating.
pub fn planSummary(request: Request) Error!PlanSummary {
    try request.validate();
    const grid = checkedLcm(request.chunk_tokens, request.block_tokens) orelse {
        return emptySummary(request, 0, 0);
    };
    if (request.extra_work_fraction == 0.0 or
        request.max_checkpoints == 0 or
        isPromptTooShort(request.prompt_tokens, request.chunk_tokens))
    {
        return emptySummary(request, grid, 0);
    }
    const max_interior_slots = (request.prompt_tokens - 1) / grid;
    if (max_interior_slots == 0) {
        return emptySummary(request, grid, 0);
    }

    const hi_u64 = @min(@as(u64, request.max_checkpoints), max_interior_slots);
    var lo: u32 = 0;
    var hi: u32 = @intCast(hi_u64);
    var best_k: u32 = 0;
    var best_last: u64 = 0;
    var best_fraction: f64 = 0.0;

    while (lo <= hi) {
        const mid = lo + (hi - lo) / 2;
        if (mid == 0) {
            lo = 1;
            continue;
        }
        const last_pos = lastPositionForCount(request.prompt_tokens, grid, max_interior_slots, mid);
        const frac = try extraWorkFraction(request, mid, last_pos);
        if (frac <= request.extra_work_fraction) {
            best_k = mid;
            best_last = last_pos;
            best_fraction = frac;
            if (mid == std.math.maxInt(u32)) break;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }

    return .{
        .prompt_tokens = request.prompt_tokens,
        .grid_tokens = grid,
        .checkpoint_count = best_k,
        .max_interior_slots = max_interior_slots,
        .actual_extra_work_fraction = best_fraction,
        .budget_extra_work_fraction = request.extra_work_fraction,
        .last_checkpoint_token = best_last,
    };
}

/// Write exact grid-aligned checkpoint positions into a caller-provided slice without allocating.
pub fn planInto(request: Request, out_positions: []u64) Error!SlicePlan {
    const summary = try planSummary(request);
    if (out_positions.len < summary.checkpoint_count) return error.BufferTooSmall;
    if (summary.checkpoint_count == 0) {
        return .{ .summary = summary, .positions = out_positions[0..0] };
    }
    var prev_idx: u64 = 0;
    const count: u64 = summary.checkpoint_count;
    var step: u64 = 1;
    while (step <= count) : (step += 1) {
        const idx = gridIndexForStep(
            request.prompt_tokens,
            summary.grid_tokens,
            summary.max_interior_slots,
            count,
            step,
            prev_idx,
        );
        out_positions[@intCast(step - 1)] = idx * summary.grid_tokens;
        prev_idx = idx;
    }
    std.debug.assert(out_positions[summary.checkpoint_count - 1] == summary.last_checkpoint_token);
    return .{
        .summary = summary,
        .positions = out_positions[0..summary.checkpoint_count],
    };
}

/// Allocate and return exact grid-aligned intermediate checkpoint positions for `request`.
pub fn plan(allocator: std.mem.Allocator, request: Request) (Error || std.mem.Allocator.Error)!OwnedPlan {
    const summary = try planSummary(request);
    if (summary.checkpoint_count == 0) {
        return .{ .summary = summary, .positions = &.{} };
    }
    const positions = try allocator.alloc(u64, summary.checkpoint_count);
    errdefer allocator.free(positions);
    const filled = try planInto(request, positions);
    return .{
        .summary = filled.summary,
        .positions = filled.positions,
    };
}

/// Return the largest planned checkpoint position `<= first_edited_token`, or `null` if none precedes the edit.
pub fn nearestCheckpointForEdit(positions: []const u64, first_edited_token: u64) ?u64 {
    if (positions.len == 0 or first_edited_token < positions[0]) return null;
    var lo: usize = 0;
    var hi: usize = positions.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (positions[mid] <= first_edited_token) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return if (lo == 0) null else positions[lo - 1];
}

/// Compute warm-hit prefix reuse statistics for a follow-up edit at `first_edited_token`.
pub fn warmHitStats(positions: []const u64, prompt_tokens: u64, first_edited_token: u64) WarmHitStats {
    if (prompt_tokens == 0) {
        return .{ .reused_tokens = 0, .recompute_tokens = 0, .reuse_fraction = 0.0 };
    }
    const edit_pos = @min(first_edited_token, prompt_tokens);
    const reused = @min(nearestCheckpointForEdit(positions, edit_pos) orelse 0, prompt_tokens);
    const recompute = prompt_tokens - reused;
    return .{
        .reused_tokens = reused,
        .recompute_tokens = recompute,
        .reuse_fraction = @as(f64, @floatFromInt(reused)) / @as(f64, @floatFromInt(prompt_tokens)),
    };
}

fn emptySummary(request: Request, grid: u64, max_interior_slots: u64) PlanSummary {
    return .{
        .prompt_tokens = request.prompt_tokens,
        .grid_tokens = grid,
        .checkpoint_count = 0,
        .max_interior_slots = max_interior_slots,
        .actual_extra_work_fraction = 0.0,
        .budget_extra_work_fraction = request.extra_work_fraction,
        .last_checkpoint_token = 0,
    };
}

fn gridIndexForStep(
    prompt_tokens: u64,
    grid_tokens: u64,
    max_interior_slots: u64,
    count: u64,
    step: u64,
    prev_idx: u64,
) u64 {
    if (count == max_interior_slots) return step;
    const target_tokens: u128 = (@as(u128, prompt_tokens) * @as(u128, step)) / @as(u128, count + 1);
    const grid_u128: u128 = grid_tokens;
    const ideal_u128: u128 = (target_tokens + grid_u128 / 2) / grid_u128;
    const min_idx: u64 = prev_idx + 1;
    const max_idx: u64 = max_interior_slots - (count - step);
    const ideal_clamped: u64 = if (ideal_u128 > max_idx) max_idx else @intCast(ideal_u128);
    return @max(ideal_clamped, min_idx);
}

fn lastPositionForCount(prompt_tokens: u64, grid_tokens: u64, max_interior_slots: u64, count: u32) u64 {
    const count_u64: u64 = count;
    const last_idx = gridIndexForStep(
        prompt_tokens,
        grid_tokens,
        max_interior_slots,
        count_u64,
        count_u64,
        count_u64 - 1,
    );
    return last_idx * grid_tokens;
}
