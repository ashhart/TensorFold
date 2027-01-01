//! Zero-copy unified-memory Metal page alignment, residency validation, and grouped routing plan for Qwen4 MoE.
const std = @import("std");
pub const oracle = @import("metal_safetensors_moe_oracle.zig");
pub const prefill_tiles = @import("moe_prefill_tile_plan.zig");

pub const page_size: u64 = 16384;
pub const decode_tile_pairs: usize = 1;
pub const prefill_tile_pairs: usize = 4;

pub const PageError = error{
    NullMappingBase,
    BasePointerUnaligned,
    MappingLengthUnaligned,
    EmptySlab,
    IntegerOverflow,
    OutOfBounds,
    TailExceedsMapping,
    InvalidMemoryBudget,
    InsufficientUnifiedMemory,
};

pub const RoutingError = error{
    InvalidRoutingShape,
    TopKExceedsExperts,
    RoutingLengthMismatch,
    ExpertIdOutOfRange,
    DuplicateExpertInToken,
    NonFiniteRoutingWeight,
    NonFiniteActivation,
    IntegerOverflow,
    OutputShapeMismatch,
};

/// Page-aligned zero-copy window for MTLDevice.newBufferWithBytesNoCopy over an mmap'd safetensors slab.
pub const NoCopyWindow = struct {
    buffer_base_addr: u64,
    window_offset: u64,
    window_len: u64,
    tensor_offset_in_buffer: u64,
    tensor_byte_len: u64,
    tail_padding_bytes: u64,
};

pub const ResidencyBudget = struct {
    recommended_max_working_set: u64,
    already_resident_bytes: u64,
    os_headroom_bytes: u64,
    active_scratch_bytes: u64,
};

pub const ResidencyReport = struct {
    fixed_bytes: u64,
    available_for_experts: u64,
    required_resident_bytes: u64,
    remaining_headroom_bytes: u64,
};

pub const ShardWindowRef = struct {
    shard_id: u32,
    window_offset: u64,
    window_len: u64,
};

pub const ShardResidencySummary = struct {
    unique_resident_bytes: u64,
    raw_window_bytes: u64,
    merged_spans: usize,
    report: ResidencyReport,
};

fn addU64(lhs: u64, rhs: u64) PageError!u64 {
    return std.math.add(u64, lhs, rhs) catch error.IntegerOverflow;
}

/// Round byte length up to Apple Silicon 16 KiB page granularity with strict u64 overflow rejection.
pub fn alignUpPage(bytes: u64) PageError!u64 {
    if (bytes == 0) return 0;
    const padded = try addU64(bytes, page_size - 1);
    return padded & ~(page_size - 1);
}

/// Compute exact 16 KiB page-aligned NoCopy buffer window covering [byte_offset, byte_offset + byte_len).
pub fn computeNoCopyWindow(
    mapping_base: u64,
    file_size: u64,
    mapped_len: u64,
    byte_offset: u64,
    byte_len: u64,
) PageError!NoCopyWindow {
    if (mapping_base == 0) return error.NullMappingBase;
    if ((mapping_base % page_size) != 0) return error.BasePointerUnaligned;
    if (mapped_len == 0 or (mapped_len % page_size) != 0) return error.MappingLengthUnaligned;
    if (file_size == 0) return error.OutOfBounds;
    const min_mapped = try alignUpPage(file_size);
    if (mapped_len < min_mapped) return error.TailExceedsMapping;
    _ = try addU64(mapping_base, mapped_len);
    if (byte_len == 0) return error.EmptySlab;
    const byte_end = try addU64(byte_offset, byte_len);
    if (byte_end > file_size) return error.OutOfBounds;
    const window_offset = byte_offset & ~(page_size - 1);
    const aligned_end = try alignUpPage(byte_end);
    if (aligned_end > mapped_len) return error.TailExceedsMapping;
    const window_len = aligned_end - window_offset;
    const buffer_base_addr = try addU64(mapping_base, window_offset);
    _ = try addU64(buffer_base_addr, window_len);
    return .{
        .buffer_base_addr = buffer_base_addr,
        .window_offset = window_offset,
        .window_len = window_len,
        .tensor_offset_in_buffer = byte_offset - window_offset,
        .tensor_byte_len = byte_len,
        .tail_padding_bytes = aligned_end - byte_end,
    };
}

/// Compute exact 16 KiB NoCopy window for a safetensors entry [entry_begin, entry_end) after data_offset.
pub fn computeSafetensorsWindow(
    mapping_base: u64,
    file_size: u64,
    mapped_len: u64,
    data_offset: u64,
    entry_begin: u64,
    entry_end: u64,
) PageError!NoCopyWindow {
    if (entry_end <= entry_begin) return error.EmptySlab;
    const byte_offset = try addU64(data_offset, entry_begin);
    const byte_len = entry_end - entry_begin;
    return computeNoCopyWindow(mapping_base, file_size, mapped_len, byte_offset, byte_len);
}

/// Validate unified-memory working-set headroom against fixed residency and required expert bytes.
pub fn validateResidencyBudget(
    budget: ResidencyBudget,
    required_resident_bytes: u64,
) PageError!ResidencyReport {
    if (budget.recommended_max_working_set == 0) return error.InvalidMemoryBudget;
    const resident_plus_os = try addU64(budget.already_resident_bytes, budget.os_headroom_bytes);
    const fixed_bytes = try addU64(resident_plus_os, budget.active_scratch_bytes);
    if (fixed_bytes > budget.recommended_max_working_set) return error.InsufficientUnifiedMemory;
    const available = budget.recommended_max_working_set - fixed_bytes;
    if (required_resident_bytes > available) return error.InsufficientUnifiedMemory;
    return .{
        .fixed_bytes = fixed_bytes,
        .available_for_experts = available,
        .required_resident_bytes = required_resident_bytes,
        .remaining_headroom_bytes = available - required_resident_bytes,
    };
}

fn shardWindowLessThan(_: void, lhs: ShardWindowRef, rhs: ShardWindowRef) bool {
    if (lhs.shard_id != rhs.shard_id) return lhs.shard_id < rhs.shard_id;
    if (lhs.window_offset != rhs.window_offset) return lhs.window_offset < rhs.window_offset;
    return lhs.window_len < rhs.window_len;
}

/// Coalesce overlapping 16 KiB windows per shard and validate unified-memory residency headroom.
pub fn planShardResidency(
    allocator: std.mem.Allocator,
    windows: []const ShardWindowRef,
    budget: ResidencyBudget,
) (PageError || std.mem.Allocator.Error)!ShardResidencySummary {
    var raw_bytes: u64 = 0;
    for (windows) |w| {
        if (w.window_len == 0) return error.EmptySlab;
        if ((w.window_offset % page_size) != 0) return error.BasePointerUnaligned;
        if ((w.window_len % page_size) != 0) return error.MappingLengthUnaligned;
        _ = try addU64(w.window_offset, w.window_len);
        raw_bytes = try addU64(raw_bytes, w.window_len);
    }
    if (windows.len == 0) {
        const report = try validateResidencyBudget(budget, 0);
        return .{
            .unique_resident_bytes = 0,
            .raw_window_bytes = 0,
            .merged_spans = 0,
            .report = report,
        };
    }
    const sorted = try allocator.dupe(ShardWindowRef, windows);
    defer allocator.free(sorted);
    std.mem.sort(ShardWindowRef, sorted, {}, shardWindowLessThan);
    var cur_shard = sorted[0].shard_id;
    var cur_begin = sorted[0].window_offset;
    var cur_end = sorted[0].window_offset + sorted[0].window_len;
    var unique_bytes: u64 = 0;
    var merged_spans: usize = 1;
    for (sorted[1..]) |w| {
        const w_end = w.window_offset + w.window_len;
        if (w.shard_id == cur_shard and w.window_offset <= cur_end) {
            if (w_end > cur_end) cur_end = w_end;
        } else {
            unique_bytes = try addU64(unique_bytes, cur_end - cur_begin);
            cur_shard = w.shard_id;
            cur_begin = w.window_offset;
            cur_end = w_end;
            merged_spans += 1;
        }
    }
    unique_bytes = try addU64(unique_bytes, cur_end - cur_begin);
    const report = try validateResidencyBudget(budget, unique_bytes);
    return .{
        .unique_resident_bytes = unique_bytes,
        .raw_window_bytes = raw_bytes,
        .merged_spans = merged_spans,
        .report = report,
    };
}

pub const DispatchMode = enum {
    decode_1tok,
    prefill_4pair,

    pub fn tilePairs(self: DispatchMode) usize {
        return switch (self) {
            .decode_1tok => decode_tile_pairs,
            .prefill_4pair => prefill_tile_pairs,
        };
    }
};

pub const DispatchTile = struct {
    expert_id: u32,
    bucket_begin: u32,
    pair_count: u16,
    tile_index_in_expert: u32,
};

pub const PlanBufferLayout = struct {
    expert_offsets_off: usize,
    bucket_tokens_off: usize,
    bucket_pairs_off: usize,
    bucket_weights_off: usize,
    tiles_off: usize,
    active_experts_off: usize,
    total_bytes: usize,
    max_tiles: usize,
    mode: DispatchMode,
    tile_pairs: usize,
};

fn addUsize(lhs: usize, rhs: usize) RoutingError!usize {
    return std.math.add(usize, lhs, rhs) catch error.IntegerOverflow;
}

fn mulUsize(lhs: usize, rhs: usize) RoutingError!usize {
    return std.math.mul(usize, lhs, rhs) catch error.IntegerOverflow;
}

fn align16(n: usize) RoutingError!usize {
    const padded = try addUsize(n, 15);
    return padded & ~@as(usize, 15);
}

/// Select 1-token decode vs 4-pair grouped prefill dispatch geometry.
pub fn selectDispatchMode(num_tokens: usize) DispatchMode {
    return if (num_tokens <= 1) .decode_1tok else .prefill_4pair;
}

/// Exact tight worst-case upper bound on dispatch tiles for (num_tokens, top_k, num_experts).
pub fn maxDispatchTiles(num_tokens: usize, top_k: usize, num_experts: usize) RoutingError!usize {
    if (num_tokens == 0 or top_k == 0 or num_experts == 0) return error.InvalidRoutingShape;
    if (top_k > num_experts) return error.TopKExceedsExperts;
    const total_pairs = try mulUsize(num_tokens, top_k);
    const tile_pairs = selectDispatchMode(num_tokens).tilePairs();
    const max_active = @min(num_experts, total_pairs);
    const pair_limit = try addUsize(max_active, (total_pairs - max_active) / tile_pairs);
    const tiles_per_expert = (num_tokens - 1) / tile_pairs + 1;
    // Distinct choices cap each expert at num_tokens pairs; the smaller limit is attainable.
    const expert_limit = std.math.mul(usize, max_active, tiles_per_expert) catch return pair_limit;
    return @min(pair_limit, expert_limit);
}

/// Compute 16-byte aligned device plan buffer offsets and total capacity bytes for Metal routing.
pub fn planBufferLayout(
    num_tokens: usize,
    top_k: usize,
    num_experts: usize,
) RoutingError!PlanBufferLayout {
    const max_tiles = try maxDispatchTiles(num_tokens, top_k, num_experts);
    const total_pairs = try mulUsize(num_tokens, top_k);
    const mode = selectDispatchMode(num_tokens);
    const offsets_len = try addUsize(num_experts, 1);
    const max_active = @min(num_experts, total_pairs);
    var at: usize = 0;
    const expert_offsets_off = at;
    at = try align16(try addUsize(at, try mulUsize(offsets_len, @sizeOf(u32))));
    const bucket_tokens_off = at;
    at = try align16(try addUsize(at, try mulUsize(total_pairs, @sizeOf(u32))));
    const bucket_pairs_off = at;
    at = try align16(try addUsize(at, try mulUsize(total_pairs, @sizeOf(u32))));
    const bucket_weights_off = at;
    at = try align16(try addUsize(at, try mulUsize(total_pairs, @sizeOf(f32))));
    const tiles_off = at;
    at = try align16(try addUsize(at, try mulUsize(max_tiles, @sizeOf(DispatchTile))));
    const active_experts_off = at;
    at = try align16(try addUsize(at, try mulUsize(max_active, @sizeOf(u32))));
    return .{
        .expert_offsets_off = expert_offsets_off,
        .bucket_tokens_off = bucket_tokens_off,
        .bucket_pairs_off = bucket_pairs_off,
        .bucket_weights_off = bucket_weights_off,
        .tiles_off = tiles_off,
        .active_experts_off = active_experts_off,
        .total_bytes = at,
        .max_tiles = max_tiles,
        .mode = mode,
        .tile_pairs = mode.tilePairs(),
    };
}

/// Deterministic CSR expert-grouped routing plan with canonical (expert_id ASC, token_index ASC) ordering.
pub const Plan = struct {
    num_tokens: usize,
    top_k: usize,
    num_experts: usize,
    mode: DispatchMode,
    tile_pairs: usize,
    expert_offsets: []u32,
    bucket_tokens: []u32,
    bucket_pairs: []u32,
    bucket_weights: []f32,
    active_experts: []u32,
    tiles: []DispatchTile,

    pub fn build(
        allocator: std.mem.Allocator,
        num_tokens: usize,
        top_k: usize,
        num_experts: usize,
        expert_ids: []const u32,
        routing_weights: ?[]const f32,
    ) (RoutingError || std.mem.Allocator.Error)!Plan {
        if (num_tokens == 0 or top_k == 0 or num_experts == 0) return error.InvalidRoutingShape;
        if (top_k > num_experts) return error.TopKExceedsExperts;
        if (num_tokens >= std.math.maxInt(u32) or num_experts >= std.math.maxInt(u32)) {
            return error.IntegerOverflow;
        }
        const total_pairs = try mulUsize(num_tokens, top_k);
        if (total_pairs > std.math.maxInt(u32)) return error.IntegerOverflow;
        if (expert_ids.len != total_pairs) return error.RoutingLengthMismatch;
        if (routing_weights) |weights| {
            if (weights.len != total_pairs) return error.RoutingLengthMismatch;
            for (weights) |w| {
                if (!std.math.isFinite(w)) return error.NonFiniteRoutingWeight;
            }
        }

        const counts = try allocator.alloc(u32, num_experts);
        defer allocator.free(counts);
        @memset(counts, 0);

        const last_token = try allocator.alloc(u32, num_experts);
        defer allocator.free(last_token);
        const sentinel = std.math.maxInt(u32);
        @memset(last_token, sentinel);

        for (0..num_tokens) |tok| {
            const tok_u32: u32 = @intCast(tok);
            const row = expert_ids[tok * top_k ..][0..top_k];
            for (row) |eid| {
                if (eid >= num_experts) return error.ExpertIdOutOfRange;
                if (last_token[eid] == tok_u32) return error.DuplicateExpertInToken;
                last_token[eid] = tok_u32;
                counts[eid] += 1;
            }
        }

        const mode = selectDispatchMode(num_tokens);
        const tile_pairs = mode.tilePairs();
        const offsets_len = try addUsize(num_experts, 1);
        const expert_offsets = try allocator.alloc(u32, offsets_len);
        errdefer allocator.free(expert_offsets);

        var running: u32 = 0;
        var active_count: usize = 0;
        var tile_count: usize = 0;
        for (0..num_experts) |e| {
            expert_offsets[e] = running;
            const c = counts[e];
            running += c;
            if (c > 0) {
                active_count += 1;
                tile_count += (@as(usize, c) + tile_pairs - 1) / tile_pairs;
            }
        }
        expert_offsets[num_experts] = running;

        const bucket_tokens = try allocator.alloc(u32, total_pairs);
        errdefer allocator.free(bucket_tokens);
        const bucket_pairs = try allocator.alloc(u32, total_pairs);
        errdefer allocator.free(bucket_pairs);
        const bucket_weights = try allocator.alloc(f32, total_pairs);
        errdefer allocator.free(bucket_weights);
        const active_experts = try allocator.alloc(u32, active_count);
        errdefer allocator.free(active_experts);
        const tiles = try allocator.alloc(DispatchTile, tile_count);
        errdefer allocator.free(tiles);

        const cursors = try allocator.dupe(u32, expert_offsets[0..num_experts]);
        defer allocator.free(cursors);

        for (0..num_tokens) |tok| {
            const tok_u32: u32 = @intCast(tok);
            const base_pair = tok * top_k;
            for (0..top_k) |slot| {
                const pair_idx = base_pair + slot;
                const eid = expert_ids[pair_idx];
                const dst = cursors[eid];
                cursors[eid] = dst + 1;
                bucket_tokens[dst] = tok_u32;
                bucket_pairs[dst] = @intCast(pair_idx);
                bucket_weights[dst] = if (routing_weights) |w| w[pair_idx] else 1.0;
            }
        }

        var active_idx: usize = 0;
        var tile_idx: usize = 0;
        for (0..num_experts) |e| {
            const begin = expert_offsets[e];
            const end = expert_offsets[e + 1];
            const count: usize = @intCast(end - begin);
            if (count == 0) continue;
            active_experts[active_idx] = @intCast(e);
            active_idx += 1;
            var local_off: usize = 0;
            var expert_tile: u32 = 0;
            while (local_off < count) {
                const take = @min(tile_pairs, count - local_off);
                tiles[tile_idx] = .{
                    .expert_id = @intCast(e),
                    .bucket_begin = begin + @as(u32, @intCast(local_off)),
                    .pair_count = @intCast(take),
                    .tile_index_in_expert = expert_tile,
                };
                tile_idx += 1;
                expert_tile += 1;
                local_off += take;
            }
        }

        return .{
            .num_tokens = num_tokens,
            .top_k = top_k,
            .num_experts = num_experts,
            .mode = mode,
            .tile_pairs = tile_pairs,
            .expert_offsets = expert_offsets,
            .bucket_tokens = bucket_tokens,
            .bucket_pairs = bucket_pairs,
            .bucket_weights = bucket_weights,
            .active_experts = active_experts,
            .tiles = tiles,
        };
    }

    pub fn deinit(self: *Plan, allocator: std.mem.Allocator) void {
        allocator.free(self.tiles);
        allocator.free(self.active_experts);
        allocator.free(self.bucket_weights);
        allocator.free(self.bucket_pairs);
        allocator.free(self.bucket_tokens);
        allocator.free(self.expert_offsets);
        self.* = undefined;
    }

    pub fn expertRange(self: *const Plan, expert_id: u32) RoutingError!struct { begin: usize, end: usize } {
        if (expert_id >= self.num_experts) return error.ExpertIdOutOfRange;
        return .{
            .begin = self.expert_offsets[expert_id],
            .end = self.expert_offsets[expert_id + 1],
        };
    }

    /// Accumulate expert outputs into token_outputs in canonical ascending expert_id order for 0-ULP invariance.
    pub fn accumulateTokenOutputs(
        self: *const Plan,
        hidden: usize,
        pair_outputs: []const f32,
        token_outputs: []f32,
    ) RoutingError!void {
        if (hidden == 0) return error.OutputShapeMismatch;
        const total_pairs = try mulUsize(self.num_tokens, self.top_k);
        const want_pair_elems = try mulUsize(total_pairs, hidden);
        const want_tok_elems = try mulUsize(self.num_tokens, hidden);
        if (pair_outputs.len != want_pair_elems or token_outputs.len != want_tok_elems) {
            return error.OutputShapeMismatch;
        }
        @memset(token_outputs, 0.0);
        for (self.active_experts) |eid| {
            const begin: usize = self.expert_offsets[eid];
            const end: usize = self.expert_offsets[eid + 1];
            for (begin..end) |pos| {
                const tok: usize = self.bucket_tokens[pos];
                const pair_idx: usize = self.bucket_pairs[pos];
                const w = self.bucket_weights[pos];
                const src = pair_outputs[pair_idx * hidden ..][0..hidden];
                const dst = token_outputs[tok * hidden ..][0..hidden];
                for (0..hidden) |d| {
                    const x = src[d];
                    if (!std.math.isFinite(x)) return error.NonFiniteActivation;
                    const next = dst[d] + (w * x);
                    if (!std.math.isFinite(next)) return error.NonFiniteActivation;
                    dst[d] = next;
                }
            }
        }
    }
};

pub const RoutingPlan = Plan;
