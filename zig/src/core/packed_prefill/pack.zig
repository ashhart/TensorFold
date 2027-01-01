//! Flat packed prefill descriptor builder, strict invariant validator, causal mask, and exact logit/commit unpack.
const std = @import("std");
const Allocator = std.mem.Allocator;
const cohort_mod = @import("cohort.zig");

pub const PackedShape = cohort_mod.PackedShape;
pub const invalid_lane: u16 = std.math.maxInt(u16);
pub const invalid_kv_offset: u64 = std.math.maxInt(u64);

pub const Error = error{
    InvalidShape,
    InsufficientLanes,
    TooManyLanes,
    EmptyLane,
    ModalityUnsupported,
    ResumedUnsupported,
    LaneExceedsMaxReq,
    BatchExceedsPackedLimit,
    DuplicateLane,
    DuplicateRequest,
    PositionOverflow,
    KvOverflow,
    KvOutOfBounds,
    OverlappingKvSlots,
    InvalidDescriptor,
    BufferLengthMismatch,
    VocabOverflow,
    OutOfMemory,
};

/// One lane's raw input tokens and disjoint KV allocation presented to `PackedPrefillBatch.build`.
pub const LaneInput = struct {
    request_id: u64,
    lane_id: u32,
    offer_index: u32,
    tokens: []const u32,
    pos_offset: u32 = 0,
    kv_base: u64,
    kv_capacity: u64,
    has_vision: bool = false,
    has_audio: bool = false,
};

/// Immutable per-lane slice metadata embedded in a validated `PackedPrefillBatch`.
pub const LaneDescriptor = struct {
    request_id: u64,
    lane_id: u32,
    offer_index: u32,
    token_start: u32,
    token_len: u32,
    pos_offset: u32,
    kv_base: u64,
    kv_capacity: u64,
    sample_row: u32,
    logit_slot: u32,

    pub fn kvWriteStart(self: LaneDescriptor) u64 {
        return self.kv_base + self.pos_offset;
    }

    pub fn kvWriteEnd(self: LaneDescriptor) u64 {
        return self.kv_base + self.pos_offset + self.token_len;
    }
};

pub const BuildOptions = struct {
    pad_to_shape: bool = true,
    pad_token_id: u32 = 0,
};

pub const LogitLayout = enum {
    compact_per_lane,
    full_packed_rows,
};

pub const LaneStatus = enum {
    ok,
    failed,
    cancelled,
};

/// Destination buffer for one lane's unpacked final-token logits (null skips scatter for failed/cancelled lanes).
pub const LaneLogitOut = struct {
    status: LaneStatus = .ok,
    logits: ?[]f32,
};

/// Exact per-lane token and KV commit record returned by `commitConsumedTokens`.
pub const LaneCommit = struct {
    request_id: u64,
    lane_id: u32,
    offer_index: u32,
    status: LaneStatus,
    consumed_tokens: u32,
    new_kv_len: u32,
    kv_write_start: u64,
    kv_write_end: u64,
    sample_row: u32,
};

/// Flat packed multi-request prefill descriptor with strict per-lane isolation invariants.
pub const PackedPrefillBatch = struct {
    shape: PackedShape,
    lane_count: u16,
    active_tokens: u32,
    padded_tokens: u32,
    tokens: []u32,
    positions: []u32,
    lane_indices: []u16,
    kv_offsets: []u64,
    sample_mask: []u8,
    sample_rows: []u32,
    lanes: []LaneDescriptor,

    pub fn deinit(self: *PackedPrefillBatch, gpa: Allocator) void {
        gpa.free(self.tokens);
        gpa.free(self.positions);
        gpa.free(self.lane_indices);
        gpa.free(self.kv_offsets);
        gpa.free(self.sample_mask);
        gpa.free(self.sample_rows);
        gpa.free(self.lanes);
        self.* = undefined;
    }

    /// Builds and validates a flat `PackedPrefillBatch` from `inputs` under `shape`.
    pub fn build(gpa: Allocator, shape: PackedShape, inputs: []const LaneInput, opts: BuildOptions) Error!PackedPrefillBatch {
        if (!shape.isValid()) return error.InvalidShape;
        if (inputs.len < cohort_mod.min_batch) return error.InsufficientLanes;
        if (inputs.len > shape.max_lanes) return error.TooManyLanes;

        var total_tokens: u32 = 0;
        for (inputs, 0..) |inp, i| {
            if (inp.tokens.len == 0) return error.EmptyLane;
            if (shape.text_only and (inp.has_vision or inp.has_audio)) return error.ModalityUnsupported;
            if (!shape.allows_resumed and inp.pos_offset > 0) return error.ResumedUnsupported;
            if (inp.tokens.len > shape.max_req_tokens) return error.LaneExceedsMaxReq;
            const len_u32: u32 = @intCast(inp.tokens.len);
            total_tokens = std.math.add(u32, total_tokens, len_u32) catch return error.BatchExceedsPackedLimit;
            if (total_tokens > shape.packed_tokens) return error.BatchExceedsPackedLimit;

            const end_pos = std.math.add(u32, inp.pos_offset, len_u32) catch return error.PositionOverflow;
            if (inp.kv_capacity == 0 or @as(u64, end_pos) > inp.kv_capacity) return error.KvOutOfBounds;
            const kv_end = std.math.add(u64, inp.kv_base, inp.kv_capacity) catch return error.KvOverflow;
            if (kv_end == invalid_kv_offset) return error.KvOverflow;

            for (inputs[0..i]) |prev| {
                if (prev.lane_id == inp.lane_id) return error.DuplicateLane;
                if (prev.request_id == inp.request_id) return error.DuplicateRequest;
                const prev_end = prev.kv_base + prev.kv_capacity;
                if (rangesOverlap(prev.kv_base, prev_end, inp.kv_base, kv_end)) return error.OverlappingKvSlots;
            }
        }

        const padded: u32 = if (opts.pad_to_shape) shape.packed_tokens else total_tokens;
        const tokens = try gpa.alloc(u32, padded);
        errdefer gpa.free(tokens);
        const positions = try gpa.alloc(u32, padded);
        errdefer gpa.free(positions);
        const lane_indices = try gpa.alloc(u16, padded);
        errdefer gpa.free(lane_indices);
        const kv_offsets = try gpa.alloc(u64, padded);
        errdefer gpa.free(kv_offsets);
        const sample_mask = try gpa.alloc(u8, padded);
        errdefer gpa.free(sample_mask);
        const sample_rows = try gpa.alloc(u32, inputs.len);
        errdefer gpa.free(sample_rows);
        const lanes = try gpa.alloc(LaneDescriptor, inputs.len);
        errdefer gpa.free(lanes);

        @memset(tokens[total_tokens..], opts.pad_token_id);
        @memset(positions[total_tokens..], 0);
        @memset(lane_indices[total_tokens..], invalid_lane);
        @memset(kv_offsets[total_tokens..], invalid_kv_offset);
        @memset(sample_mask, 0);

        var cursor: u32 = 0;
        for (inputs, 0..) |inp, lane_idx| {
            const len_u32: u32 = @intCast(inp.tokens.len);
            const start = cursor;
            const end = start + len_u32;
            @memcpy(tokens[start..end], inp.tokens);
            @memset(lane_indices[start..end], @intCast(lane_idx));
            for (positions[start..end], kv_offsets[start..end], 0..) |*position, *kv_offset, local| {
                const pos = inp.pos_offset + @as(u32, @intCast(local));
                position.* = pos;
                kv_offset.* = inp.kv_base + @as(u64, pos);
            }
            const sample_row = end - 1;
            sample_mask[sample_row] = 1;
            sample_rows[lane_idx] = sample_row;
            lanes[lane_idx] = .{
                .request_id = inp.request_id,
                .lane_id = inp.lane_id,
                .offer_index = inp.offer_index,
                .token_start = start,
                .token_len = len_u32,
                .pos_offset = inp.pos_offset,
                .kv_base = inp.kv_base,
                .kv_capacity = inp.kv_capacity,
                .sample_row = sample_row,
                .logit_slot = @intCast(lane_idx),
            };
            cursor = end;
        }

        const batch: PackedPrefillBatch = .{
            .shape = shape,
            .lane_count = @intCast(inputs.len),
            .active_tokens = total_tokens,
            .padded_tokens = padded,
            .tokens = tokens,
            .positions = positions,
            .lane_indices = lane_indices,
            .kv_offsets = kv_offsets,
            .sample_mask = sample_mask,
            .sample_rows = sample_rows,
            .lanes = lanes,
        };
        try batch.validate();
        return batch;
    }

    /// Re-verifies every structural, monotonicity, KV-disjointness, sample-mask, and padding invariant.
    pub fn validate(self: *const PackedPrefillBatch) Error!void {
        if (!self.shape.isValid()) return error.InvalidShape;
        if (self.lane_count < cohort_mod.min_batch) return error.InsufficientLanes;
        if (self.lane_count > self.shape.max_lanes) return error.TooManyLanes;
        if (self.active_tokens == 0 or self.active_tokens > self.shape.packed_tokens) return error.BatchExceedsPackedLimit;
        if (self.padded_tokens < self.active_tokens or self.padded_tokens > self.shape.packed_tokens) return error.InvalidDescriptor;
        const p: usize = self.padded_tokens;
        const b: usize = self.lane_count;
        if (self.tokens.len != p or self.positions.len != p or self.lane_indices.len != p or
            self.kv_offsets.len != p or self.sample_mask.len != p) return error.InvalidDescriptor;
        if (self.sample_rows.len != b or self.lanes.len != b) return error.InvalidDescriptor;

        var expected_start: u32 = 0;
        var sample_ones: u32 = 0;
        for (self.lanes, 0..) |lane, i| {
            if (lane.token_len == 0) return error.EmptyLane;
            if (lane.token_len > self.shape.max_req_tokens) return error.LaneExceedsMaxReq;
            if (!self.shape.allows_resumed and lane.pos_offset > 0) return error.ResumedUnsupported;
            if (lane.token_start != expected_start) return error.InvalidDescriptor;
            if (lane.logit_slot != i) return error.InvalidDescriptor;
            const lane_end = std.math.add(u32, lane.token_start, lane.token_len) catch return error.InvalidDescriptor;
            if (lane_end > self.active_tokens or @as(usize, lane_end) > p) return error.InvalidDescriptor;
            const end_pos = std.math.add(u32, lane.pos_offset, lane.token_len) catch return error.PositionOverflow;
            if (@as(u64, end_pos) > lane.kv_capacity) return error.KvOutOfBounds;
            const kv_end = std.math.add(u64, lane.kv_base, lane.kv_capacity) catch return error.KvOverflow;
            if (kv_end == invalid_kv_offset) return error.KvOverflow;
            for (self.lanes[0..i]) |prev| {
                if (prev.lane_id == lane.lane_id) return error.DuplicateLane;
                if (prev.request_id == lane.request_id) return error.DuplicateRequest;
                if (rangesOverlap(prev.kv_base, prev.kv_base + prev.kv_capacity, lane.kv_base, kv_end)) {
                    return error.OverlappingKvSlots;
                }
            }
            const want_sample = lane_end - 1;
            if (lane.sample_row != want_sample or self.sample_rows[i] != want_sample) return error.InvalidDescriptor;
            for (0..lane.token_len) |local| {
                const local_u32: u32 = @intCast(local);
                const row = lane.token_start + local_u32;
                const pos = lane.pos_offset + local_u32;
                if (self.lane_indices[row] != @as(u16, @intCast(i))) return error.InvalidDescriptor;
                if (self.positions[row] != pos) return error.InvalidDescriptor;
                if (self.kv_offsets[row] != lane.kv_base + @as(u64, pos)) return error.InvalidDescriptor;
                const want_mask: u8 = if (row == want_sample) 1 else 0;
                if (self.sample_mask[row] != want_mask) return error.InvalidDescriptor;
                sample_ones += want_mask;
            }
            expected_start = lane_end;
        }
        if (expected_start != self.active_tokens or sample_ones != self.lane_count) return error.InvalidDescriptor;
        for (self.active_tokens..self.padded_tokens) |pad_row| {
            if (self.positions[pad_row] != 0) return error.InvalidDescriptor;
            if (self.lane_indices[pad_row] != invalid_lane) return error.InvalidDescriptor;
            if (self.kv_offsets[pad_row] != invalid_kv_offset) return error.InvalidDescriptor;
            if (self.sample_mask[pad_row] != 0) return error.InvalidDescriptor;
        }
    }

    /// Whether flat row `row` is an inert tail padding slot past `active_tokens`.
    pub fn isPaddingRow(self: *const PackedPrefillBatch, row: u32) bool {
        return row >= self.active_tokens and row < self.padded_tokens;
    }

    /// Strict per-lane causal attention predicate against any (key_lane, key_pos) KV entry (cached or packed).
    pub fn attendsTo(self: *const PackedPrefillBatch, query_row: u32, key_lane: u16, key_pos: u32) bool {
        if (query_row >= self.active_tokens or query_row >= self.lane_indices.len or query_row >= self.positions.len) return false;
        const q_lane = self.lane_indices[query_row];
        if (q_lane == invalid_lane or q_lane >= self.lanes.len or key_lane != q_lane) return false;
        return key_pos <= self.positions[query_row];
    }

    /// Strict per-lane causal attention predicate between two flat rows in this packed batch.
    pub fn attendsToPacked(self: *const PackedPrefillBatch, query_row: u32, key_row: u32) bool {
        if (query_row >= self.active_tokens or key_row >= self.active_tokens) return false;
        if (key_row >= self.lane_indices.len or key_row >= self.positions.len) return false;
        return self.attendsTo(query_row, self.lane_indices[key_row], self.positions[key_row]);
    }

    /// Bitwise-exact scatter of final-token logits from packed rows back to each healthy lane's output buffer.
    pub fn scatterFinalLogits(
        self: *const PackedPrefillBatch,
        packed_logits: []const f32,
        vocab_size: usize,
        layout: LogitLayout,
        lane_outputs: []LaneLogitOut,
    ) Error!void {
        if (vocab_size == 0) return error.BufferLengthMismatch;
        if (lane_outputs.len != self.lane_count) return error.BufferLengthMismatch;
        const min_rows: usize = switch (layout) {
            .compact_per_lane => self.lane_count,
            .full_packed_rows => self.active_tokens,
        };
        const min_elems = std.math.mul(usize, min_rows, vocab_size) catch return error.VocabOverflow;
        if (packed_logits.len < min_elems) return error.BufferLengthMismatch;
        if (layout == .full_packed_rows) {
            const max_elems = std.math.mul(usize, self.padded_tokens, vocab_size) catch return error.VocabOverflow;
            if (packed_logits.len != min_elems and packed_logits.len != max_elems) return error.BufferLengthMismatch;
        } else if (packed_logits.len != min_elems) {
            return error.BufferLengthMismatch;
        }

        for (self.lanes, lane_outputs, 0..) |lane, out, i| {
            if (lane.sample_row >= self.active_tokens or lane.sample_row >= self.sample_mask.len) return error.InvalidDescriptor;
            if (self.sample_mask[lane.sample_row] != 1) return error.InvalidDescriptor;
            if (out.status != .ok) continue;
            const dst = out.logits orelse return error.BufferLengthMismatch;
            if (dst.len != vocab_size) return error.BufferLengthMismatch;
            const src_row: usize = switch (layout) {
                .compact_per_lane => i,
                .full_packed_rows => lane.sample_row,
            };
            const offset = std.math.mul(usize, src_row, vocab_size) catch return error.VocabOverflow;
            const end_off = std.math.add(usize, offset, vocab_size) catch return error.VocabOverflow;
            if (end_off > packed_logits.len) return error.InvalidDescriptor;
            @memcpy(dst, packed_logits[offset..end_off]);
        }
    }

    /// Produces per-lane consumed-token and KV commit records while strictly isolating failed or cancelled lanes.
    pub fn commitConsumedTokens(
        self: *const PackedPrefillBatch,
        lane_status: []const LaneStatus,
        commits: []LaneCommit,
    ) Error!void {
        if (lane_status.len != self.lane_count or commits.len != self.lane_count) return error.BufferLengthMismatch;
        for (self.lanes, lane_status, commits) |lane, st, *commit| {
            const committed = st == .ok;
            const consumed: u32 = if (committed) lane.token_len else 0;
            const kv_start = lane.kvWriteStart();
            const kv_end = if (committed) lane.kvWriteEnd() else kv_start;
            commit.* = .{
                .request_id = lane.request_id,
                .lane_id = lane.lane_id,
                .offer_index = lane.offer_index,
                .status = st,
                .consumed_tokens = consumed,
                .new_kv_len = lane.pos_offset + consumed,
                .kv_write_start = kv_start,
                .kv_write_end = kv_end,
                .sample_row = lane.sample_row,
            };
        }
    }
};

fn rangesOverlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) bool {
    return a_start < b_end and b_start < a_end;
}
