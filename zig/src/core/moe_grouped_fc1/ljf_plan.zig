//! Unified Longest-Job-First (LJF) grouped MoE FC1 work-unit planner for up to 512 experts.
const std = @import("std");

pub const MAX_EXPERTS: u32 = 512;
pub const MAX_TOP_K: u32 = 16;
pub const MAX_BATCH_TOKENS: u32 = 4096;
pub const SUPPORTED_TILE_M = [_]u16{ 1, 2, 4, 8, 16 };

pub const PlanError = error{
    InvalidNumExperts,
    InvalidTopK,
    EmptyBatch,
    BatchTooLarge,
    InvalidDimensions,
    InvalidTileBucket,
    LengthMismatch,
    ExpertOutOfRange,
    DuplicateExpertInToken,
    InvalidRoutingWeight,
    ScratchBudgetOverflow,
    ScratchBudgetExceeded,
    OutOfMemory,
};

/// Configuration bounds for unified LJF grouped MoE FC1 planning and scratch budgeting.
pub const PlanConfig = struct {
    num_experts: u32,
    top_k: u32,
    max_tile_m: u16 = 16,
    hidden_dim: u32 = 1,
    inter_dim: u32 = 1,
    elem_bytes: u32 = @sizeOf(f32),
    max_scratch_bytes: u64 = 0,

    pub fn validate(self: PlanConfig) PlanError!void {
        if (self.num_experts == 0 or self.num_experts > MAX_EXPERTS) {
            return error.InvalidNumExperts;
        }
        if (self.top_k == 0 or self.top_k > MAX_TOP_K or self.top_k > self.num_experts) {
            return error.InvalidTopK;
        }
        if (self.hidden_dim == 0 or self.inter_dim == 0 or self.elem_bytes == 0) {
            return error.InvalidDimensions;
        }
        if (!isValidTileBucket(self.max_tile_m)) {
            return error.InvalidTileBucket;
        }
    }
};

/// One active expert's contiguous row span and tile bucket inside the unified LJF table.
pub const ExpertJob = struct {
    expert_id: u32,
    row_offset: u32,
    token_count: u32,
    tile_m: u16,
    tile_count: u32,
    is_singleton: bool,
    launch_slot: u32,
};

/// One tile work unit emitted in LJF order for a single unified grouped FC1 kernel launch.
pub const TileWorkUnit = struct {
    job_index: u32,
    expert_id: u32,
    row_start: u32,
    row_len: u16,
    tile_m: u16,
    tile_index_in_expert: u32,
};

/// Overflow-checked scratch memory and launch-geometry summary for one LJF plan.
pub const ScratchBudget = struct {
    total_assignments: u32,
    active_experts: u32,
    singleton_experts: u32,
    multi_token_experts: u32,
    total_tiles: u32,
    max_tokens_per_expert: u32,
    gathered_input_bytes: u64,
    fc1_output_bytes: u64,
    index_map_bytes: u64,
    total_scratch_bytes: u64,
};

/// Complete LJF-sorted expert schedule, tile queue, gather permutation, and inverse scatter map.
pub const LjfPlan = struct {
    num_experts: u32,
    top_k: u32,
    batch_tokens: u32,
    total_assignments: u32,
    max_tile_m: u16,
    active_experts: []u32,
    expert_offsets: []u32,
    jobs: []ExpertJob,
    tiles: []TileWorkUnit,
    row_order: []u32,
    scatter_index: []u32,
    grouped_token_ids: []u32,
    grouped_weights: []f32,
    budget: ScratchBudget,

    pub fn deinit(self: *LjfPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.grouped_weights);
        allocator.free(self.grouped_token_ids);
        allocator.free(self.scatter_index);
        allocator.free(self.row_order);
        allocator.free(self.tiles);
        allocator.free(self.jobs);
        allocator.free(self.expert_offsets);
        allocator.free(self.active_experts);
        self.* = undefined;
    }

    /// Verifies LJF ordering, bijection of gather/scatter maps, offsets, and tile coverage.
    pub fn validateInvariants(self: *const LjfPlan) bool {
        if (self.num_experts == 0 or self.num_experts > MAX_EXPERTS) return false;
        if (self.top_k == 0 or self.top_k > MAX_TOP_K or self.top_k > self.num_experts) return false;
        if (self.batch_tokens == 0 or self.batch_tokens > MAX_BATCH_TOKENS) return false;
        if (!isValidTileBucket(self.max_tile_m)) return false;

        const expected_total = std.math.mul(u32, self.batch_tokens, self.top_k) catch return false;
        if (self.total_assignments != expected_total) return false;

        const n_assign: usize = @intCast(self.total_assignments);
        const n_active = self.jobs.len;
        if (n_active == 0 or n_active > @as(usize, self.num_experts)) return false;
        if (self.active_experts.len != n_active) return false;
        if (self.expert_offsets.len != n_active + 1) return false;
        if (self.row_order.len != n_assign or self.scatter_index.len != n_assign) return false;
        if (self.grouped_token_ids.len != n_assign or self.grouped_weights.len != n_assign) return false;
        if (self.expert_offsets[0] != 0 or self.expert_offsets[n_active] != self.total_assignments) {
            return false;
        }

        var seen_experts: [MAX_EXPERTS]bool = @splat(false);
        var cursor: u32 = 0;
        var singletons: u32 = 0;
        var multi: u32 = 0;
        var total_tiles: u32 = 0;
        for (self.jobs, 0..) |job, j| {
            if (job.expert_id >= self.num_experts) return false;
            if (seen_experts[@intCast(job.expert_id)]) return false;
            seen_experts[@intCast(job.expert_id)] = true;
            if (self.active_experts[j] != job.expert_id) return false;
            if (job.launch_slot != @as(u32, @intCast(j))) return false;
            if (job.token_count == 0 or job.row_offset != cursor) return false;
            const next_cursor = std.math.add(u32, cursor, job.token_count) catch return false;
            if (next_cursor > self.total_assignments) return false;
            if (self.expert_offsets[j] != cursor) return false;
            if (self.expert_offsets[j + 1] != next_cursor) return false;
            if (job.tile_m != selectTileM(job.token_count, self.max_tile_m)) return false;
            if (job.is_singleton != (job.token_count == 1)) return false;
            if (job.tile_count != countTilesForRows(job.token_count, self.max_tile_m)) return false;
            if (j > 0) {
                const prev = self.jobs[j - 1];
                if (prev.token_count < job.token_count) return false;
                if (prev.token_count == job.token_count and prev.expert_id >= job.expert_id) {
                    return false;
                }
            }
            const start_u: usize = @intCast(cursor);
            const end_u: usize = @intCast(next_cursor);
            for (start_u..end_u) |g| {
                const orig = self.row_order[g];
                if (orig >= self.total_assignments) return false;
                if (g > start_u and orig <= self.row_order[g - 1]) return false;
                if (self.grouped_token_ids[g] != orig / self.top_k) return false;
                if (g > start_u and self.grouped_token_ids[g] <= self.grouped_token_ids[g - 1]) {
                    return false;
                }
                if (!std.math.isFinite(self.grouped_weights[g]) or self.grouped_weights[g] <= 0.0) {
                    return false;
                }
            }
            if (job.is_singleton) singletons += 1 else multi += 1;
            total_tiles = std.math.add(u32, total_tiles, job.tile_count) catch return false;
            cursor = next_cursor;
        }
        if (cursor != self.total_assignments) return false;
        if (self.tiles.len != @as(usize, total_tiles)) return false;
        if (self.budget.total_assignments != self.total_assignments) return false;
        if (self.budget.active_experts != @as(u32, @intCast(n_active))) return false;
        if (self.budget.singleton_experts != singletons) return false;
        if (self.budget.multi_token_experts != multi) return false;
        if (self.budget.total_tiles != total_tiles) return false;
        if (self.budget.max_tokens_per_expert != self.jobs[0].token_count) return false;

        for (0..n_assign) |s| {
            const g = self.scatter_index[s];
            if (g >= self.total_assignments) return false;
            if (self.row_order[@intCast(g)] != @as(u32, @intCast(s))) return false;
        }
        for (0..n_assign) |g| {
            const orig = self.row_order[g];
            if (orig >= self.total_assignments) return false;
            if (self.scatter_index[@intCast(orig)] != @as(u32, @intCast(g))) return false;
        }

        var tile_row_cursor: u32 = 0;
        var expected_job: u32 = 0;
        var expected_tile_in_job: u32 = 0;
        for (self.tiles) |tile| {
            if (expected_job >= @as(u32, @intCast(n_active))) return false;
            if (tile.job_index != expected_job) return false;
            if (tile.tile_index_in_expert != expected_tile_in_job) return false;
            const job = self.jobs[@intCast(tile.job_index)];
            const job_end = std.math.add(u32, job.row_offset, job.token_count) catch return false;
            if (tile.expert_id != job.expert_id) return false;
            if (tile.row_start != tile_row_cursor) return false;
            if (tile.row_start < job.row_offset or tile.row_start >= job_end) return false;
            if (tile.row_len == 0 or tile.row_len > tile.tile_m) return false;
            if (!isValidTileBucket(tile.tile_m) or tile.tile_m > self.max_tile_m) return false;
            if (tile.tile_m != selectTileM(@as(u32, tile.row_len), self.max_tile_m)) return false;
            const next_tile_cursor = std.math.add(u32, tile_row_cursor, @as(u32, tile.row_len)) catch return false;
            if (next_tile_cursor > job_end) return false;
            const is_last_tile = (expected_tile_in_job + 1 == job.tile_count);
            if (!is_last_tile and tile.row_len != self.max_tile_m) return false;
            tile_row_cursor = next_tile_cursor;
            expected_tile_in_job += 1;
            if (is_last_tile) {
                if (tile_row_cursor != job_end) return false;
                expected_job += 1;
                expected_tile_in_job = 0;
            }
        }
        return tile_row_cursor == self.total_assignments and
            expected_job == @as(u32, @intCast(n_active)) and
            expected_tile_in_job == 0;
    }
};

pub fn isValidTileBucket(tile_m: u16) bool {
    for (SUPPORTED_TILE_M) |bucket| {
        if (bucket == tile_m) return true;
    }
    return false;
}

/// Picks the smallest supported tile bucket covering token_count, capped at max_tile_m.
pub fn selectTileM(token_count: u32, max_tile_m: u16) u16 {
    std.debug.assert(token_count > 0);
    std.debug.assert(isValidTileBucket(max_tile_m));
    for (SUPPORTED_TILE_M) |bucket| {
        if (bucket >= max_tile_m) return max_tile_m;
        if (token_count <= @as(u32, bucket)) return bucket;
    }
    return max_tile_m;
}

/// Computes overflow-checked scratch bytes for a single unified LJF grouped FC1 launch.
pub fn computeScratchBudget(
    cfg: PlanConfig,
    total_assignments: u32,
    active_experts: u32,
    singleton_experts: u32,
    multi_token_experts: u32,
    total_tiles: u32,
    max_tokens_per_expert: u32,
) PlanError!ScratchBudget {
    try cfg.validate();
    const n64: u64 = total_assignments;
    const h64: u64 = cfg.hidden_dim;
    const i64_dim: u64 = cfg.inter_dim;
    const eb64: u64 = cfg.elem_bytes;

    const gathered_elems = std.math.mul(u64, n64, h64) catch return error.ScratchBudgetOverflow;
    const gathered_bytes = std.math.mul(u64, gathered_elems, eb64) catch return error.ScratchBudgetOverflow;

    const out_elems = std.math.mul(u64, n64, i64_dim) catch return error.ScratchBudgetOverflow;
    const out_bytes = std.math.mul(u64, out_elems, eb64) catch return error.ScratchBudgetOverflow;

    const per_assign_meta = std.math.mul(u64, n64, @sizeOf(u32) * 3 + @sizeOf(f32)) catch {
        return error.ScratchBudgetOverflow;
    };
    const expert_meta = std.math.mul(u64, @as(u64, active_experts), @sizeOf(u32) * 2 + @sizeOf(ExpertJob)) catch {
        return error.ScratchBudgetOverflow;
    };
    const tile_meta = std.math.mul(u64, @as(u64, total_tiles), @sizeOf(TileWorkUnit)) catch {
        return error.ScratchBudgetOverflow;
    };
    const meta_a = std.math.add(u64, per_assign_meta, expert_meta) catch return error.ScratchBudgetOverflow;
    const meta_b = std.math.add(u64, meta_a, tile_meta) catch return error.ScratchBudgetOverflow;
    const index_bytes = std.math.add(u64, meta_b, @sizeOf(u32)) catch return error.ScratchBudgetOverflow;

    const sum_io = std.math.add(u64, gathered_bytes, out_bytes) catch return error.ScratchBudgetOverflow;
    const total_bytes = std.math.add(u64, sum_io, index_bytes) catch return error.ScratchBudgetOverflow;
    if (cfg.max_scratch_bytes > 0 and total_bytes > cfg.max_scratch_bytes) {
        return error.ScratchBudgetExceeded;
    }

    return .{
        .total_assignments = total_assignments,
        .active_experts = active_experts,
        .singleton_experts = singleton_experts,
        .multi_token_experts = multi_token_experts,
        .total_tiles = total_tiles,
        .max_tokens_per_expert = max_tokens_per_expert,
        .gathered_input_bytes = gathered_bytes,
        .fc1_output_bytes = out_bytes,
        .index_map_bytes = index_bytes,
        .total_scratch_bytes = total_bytes,
    };
}

/// Builds a unified LJF-sorted grouped FC1 launch plan with exact gather and scatter bijections.
pub fn buildLjfPlan(
    allocator: std.mem.Allocator,
    cfg: PlanConfig,
    batch_tokens: u32,
    expert_ids: []const u32,
    expert_weights: []const f32,
) PlanError!LjfPlan {
    try cfg.validate();
    if (batch_tokens == 0) return error.EmptyBatch;
    if (batch_tokens > MAX_BATCH_TOKENS) return error.BatchTooLarge;

    const total_assignments = std.math.mul(u32, batch_tokens, cfg.top_k) catch {
        return error.ScratchBudgetOverflow;
    };
    const n_assign: usize = @intCast(total_assignments);
    if (expert_ids.len != n_assign or expert_weights.len != n_assign) {
        return error.LengthMismatch;
    }

    const n_experts: usize = @intCast(cfg.num_experts);
    const counts = try allocator.alloc(u32, n_experts);
    defer allocator.free(counts);
    @memset(counts, 0);

    const k_usize: usize = @intCast(cfg.top_k);
    for (0..@as(usize, @intCast(batch_tokens))) |t| {
        const base = t * k_usize;
        const row_ids = expert_ids[base .. base + k_usize];
        const row_w = expert_weights[base .. base + k_usize];
        for (row_ids, row_w, 0..) |eid, w, slot| {
            if (eid >= cfg.num_experts) return error.ExpertOutOfRange;
            if (!std.math.isFinite(w) or w <= 0.0) return error.InvalidRoutingWeight;
            for (row_ids[0..slot]) |prev_eid| {
                if (prev_eid == eid) return error.DuplicateExpertInToken;
            }
            counts[@intCast(eid)] += 1;
        }
    }

    var n_active_u32: u32 = 0;
    var singletons: u32 = 0;
    var multi: u32 = 0;
    var max_per_expert: u32 = 0;
    var total_tiles: u32 = 0;
    for (counts) |c| {
        if (c == 0) continue;
        n_active_u32 += 1;
        if (c == 1) singletons += 1 else multi += 1;
        if (c > max_per_expert) max_per_expert = c;
        const tiles_for_expert = countTilesForRows(c, cfg.max_tile_m);
        total_tiles = std.math.add(u32, total_tiles, tiles_for_expert) catch {
            return error.ScratchBudgetOverflow;
        };
    }

    const budget = try computeScratchBudget(
        cfg,
        total_assignments,
        n_active_u32,
        singletons,
        multi,
        total_tiles,
        max_per_expert,
    );

    const n_active: usize = @intCast(n_active_u32);
    const active_experts = try allocator.alloc(u32, n_active);
    errdefer allocator.free(active_experts);

    const expert_offsets = try allocator.alloc(u32, n_active + 1);
    errdefer allocator.free(expert_offsets);

    const jobs = try allocator.alloc(ExpertJob, n_active);
    errdefer allocator.free(jobs);

    const tiles = try allocator.alloc(TileWorkUnit, @intCast(total_tiles));
    errdefer allocator.free(tiles);

    const row_order = try allocator.alloc(u32, n_assign);
    errdefer allocator.free(row_order);

    const scatter_index = try allocator.alloc(u32, n_assign);
    errdefer allocator.free(scatter_index);

    const grouped_token_ids = try allocator.alloc(u32, n_assign);
    errdefer allocator.free(grouped_token_ids);

    const grouped_weights = try allocator.alloc(f32, n_assign);
    errdefer allocator.free(grouped_weights);

    const expert_to_job = try allocator.alloc(u32, n_experts);
    defer allocator.free(expert_to_job);
    @memset(expert_to_job, std.math.maxInt(u32));

    const write_cursors = try allocator.alloc(u32, n_active);
    defer allocator.free(write_cursors);

    var active_pos: usize = 0;
    for (counts, 0..) |c, eid| {
        if (c == 0) continue;
        jobs[active_pos] = .{
            .expert_id = @intCast(eid),
            .row_offset = 0,
            .token_count = c,
            .tile_m = selectTileM(c, cfg.max_tile_m),
            .tile_count = countTilesForRows(c, cfg.max_tile_m),
            .is_singleton = c == 1,
            .launch_slot = 0,
        };
        active_pos += 1;
    }

    std.mem.sort(ExpertJob, jobs, {}, lessLjfJob);

    var row_cursor: u32 = 0;
    var tile_cursor: usize = 0;
    expert_offsets[0] = 0;
    for (jobs, 0..) |*job, j| {
        job.row_offset = row_cursor;
        job.launch_slot = @intCast(j);
        active_experts[j] = job.expert_id;
        expert_to_job[@intCast(job.expert_id)] = @intCast(j);
        write_cursors[j] = row_cursor;

        var rem = job.token_count;
        var tile_row = row_cursor;
        var t_idx: u32 = 0;
        while (rem > 0) {
            const step_u16 = selectTileM(rem, cfg.max_tile_m);
            const take: u16 = @intCast(@min(rem, @as(u32, step_u16)));
            tiles[tile_cursor] = .{
                .job_index = @intCast(j),
                .expert_id = job.expert_id,
                .row_start = tile_row,
                .row_len = take,
                .tile_m = step_u16,
                .tile_index_in_expert = t_idx,
            };
            tile_cursor += 1;
            tile_row += @as(u32, take);
            rem -= @as(u32, take);
            t_idx += 1;
        }
        std.debug.assert(t_idx == job.tile_count);

        row_cursor += job.token_count;
        expert_offsets[j + 1] = row_cursor;
    }
    std.debug.assert(row_cursor == total_assignments);
    std.debug.assert(tile_cursor == tiles.len);

    for (expert_ids, expert_weights, 0..) |eid, w, orig_slot| {
        const job_idx = expert_to_job[@intCast(eid)];
        std.debug.assert(job_idx < n_active);
        const dst = write_cursors[@intCast(job_idx)];
        write_cursors[@intCast(job_idx)] = dst + 1;
        const dst_u: usize = @intCast(dst);
        const orig_u32: u32 = @intCast(orig_slot);
        row_order[dst_u] = orig_u32;
        scatter_index[orig_slot] = dst;
        grouped_token_ids[dst_u] = orig_u32 / cfg.top_k;
        grouped_weights[dst_u] = w;
    }

    return .{
        .num_experts = cfg.num_experts,
        .top_k = cfg.top_k,
        .batch_tokens = batch_tokens,
        .total_assignments = total_assignments,
        .max_tile_m = cfg.max_tile_m,
        .active_experts = active_experts,
        .expert_offsets = expert_offsets,
        .jobs = jobs,
        .tiles = tiles,
        .row_order = row_order,
        .scatter_index = scatter_index,
        .grouped_token_ids = grouped_token_ids,
        .grouped_weights = grouped_weights,
        .budget = budget,
    };
}

fn countTilesForRows(rows: u32, max_tile_m: u16) u32 {
    const cap: u32 = @as(u32, max_tile_m);
    return ((rows - 1) / cap) + 1;
}

fn lessLjfJob(_: void, a: ExpertJob, b: ExpertJob) bool {
    if (a.token_count != b.token_count) return a.token_count > b.token_count;
    return a.expert_id < b.expert_id;
}
