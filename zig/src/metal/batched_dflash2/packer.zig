//! Ragged verify-batch packer for 1..16 concurrent DFlash2 requests with checked sizing and KV page bounds.
const std = @import("std");

pub const max_streams: usize = 16;
pub const max_block_rows: u32 = 16;
pub const max_total_rows: usize = max_streams * max_block_rows;

pub const Error = error{
    InvalidGeometry,
    InvalidStreamCount,
    InvalidDraftCount,
    InvalidTokenId,
    InvalidSlot,
    DuplicateSlot,
    DuplicateRequestId,
    PositionOverflow,
    ContextExceeded,
    InsufficientPageTable,
    InvalidPageId,
    BufferSizeOverflow,
    BufferLimitExceeded,
    SlotOverlap,
    OutOfMemory,
};

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    seed: u64 = 0,
    stream_salt: u64 = 0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
};

pub const Geometry = struct {
    hidden: u32,
    vocab: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    page_tokens: u32,
    max_context: u32,
    elem_bytes: u32 = 2,

    pub fn check(g: Geometry) Error!void {
        if (g.hidden == 0 or g.vocab == 0 or g.q_heads == 0 or g.kv_heads == 0 or
            g.head_dim == 0 or g.page_tokens == 0 or g.max_context == 0 or g.elem_bytes == 0)
        {
            return error.InvalidGeometry;
        }
        if (g.q_heads % g.kv_heads != 0) return error.InvalidGeometry;
        if (g.head_dim % 2 != 0) return error.InvalidGeometry;
        const proj_dim = std.math.mul(u32, g.q_heads, g.head_dim) catch return error.InvalidGeometry;
        if (proj_dim != g.hidden) return error.InvalidGeometry;
    }
};

pub const RequestSpec = struct {
    request_id: u64,
    slot: u8,
    anchor_token: u32,
    draft_tokens: []const u32,
    kv_len: u32,
    page_table: []const u32,
    max_pages_total: u32,
    sampling: SamplingParams = .{},
};

pub const PackedRow = struct {
    stream_index: u8,
    slot: u8,
    row_in_stream: u8,
    token_id: u32,
    abs_pos: u32,
    causal_limit: u32,
    page_table_offset: u32,
    page_count: u32,
};

pub const RequestSpan = struct {
    request_id: u64,
    slot: u8,
    row_start: u32,
    row_count: u32,
    kv_len: u32,
    page_table_offset: u32,
    page_count: u32,
    readback_byte_offset: u64,
    readback_byte_len: u64,
    sampling: SamplingParams,
};

pub const BufferPlan = struct {
    total_rows: u32,
    total_page_entries: u32,
    token_ids_bytes: u64,
    row_meta_bytes: u64,
    page_table_bytes: u64,
    hidden_bytes: u64,
    logits_bytes: u64,
    readback_slot_bytes: u64,
    readback_total_bytes: u64,
    total_bytes: u64,

    pub fn compute(geo: Geometry, total_rows: u32, total_page_entries: u32, max_buffer_bytes: u64) Error!BufferPlan {
        try geo.check();
        const rows_u64: u64 = total_rows;
        const token_ids_bytes = checkedMul(rows_u64, @sizeOf(u32)) orelse return error.BufferSizeOverflow;
        const row_meta_bytes = checkedMul(rows_u64, @sizeOf(@import("row_meta.zig").RowMeta)) orelse return error.BufferSizeOverflow;
        const page_table_bytes = checkedMul(@as(u64, total_page_entries), @sizeOf(u32)) orelse return error.BufferSizeOverflow;
        const hidden_elems = checkedMul(rows_u64, geo.hidden) orelse return error.BufferSizeOverflow;
        const hidden_bytes = checkedMul(hidden_elems, geo.elem_bytes) orelse return error.BufferSizeOverflow;
        const logits_elems = checkedMul(rows_u64, geo.vocab) orelse return error.BufferSizeOverflow;
        const logits_bytes = checkedMul(logits_elems, @sizeOf(f32)) orelse return error.BufferSizeOverflow;
        const slot_elems = checkedMul(@as(u64, max_block_rows), geo.vocab) orelse return error.BufferSizeOverflow;
        const readback_slot_bytes = checkedMul(slot_elems, @sizeOf(f32)) orelse return error.BufferSizeOverflow;
        const readback_total_bytes = checkedMul(@as(u64, max_streams), readback_slot_bytes) orelse return error.BufferSizeOverflow;

        var total: u64 = 0;
        const parts = [_]u64{
            token_ids_bytes,
            row_meta_bytes,
            page_table_bytes,
            hidden_bytes,
            logits_bytes,
            readback_total_bytes,
        };
        for (parts) |part| {
            if (part > max_buffer_bytes) return error.BufferLimitExceeded;
            total = checkedAdd(total, part) orelse return error.BufferSizeOverflow;
        }
        return .{
            .total_rows = total_rows,
            .total_page_entries = total_page_entries,
            .token_ids_bytes = token_ids_bytes,
            .row_meta_bytes = row_meta_bytes,
            .page_table_bytes = page_table_bytes,
            .hidden_bytes = hidden_bytes,
            .logits_bytes = logits_bytes,
            .readback_slot_bytes = readback_slot_bytes,
            .readback_total_bytes = readback_total_bytes,
            .total_bytes = total,
        };
    }
};

pub const PackedBatch = struct {
    geometry: Geometry,
    spans: [max_streams]RequestSpan = undefined,
    stream_count: u8 = 0,
    rows: [max_total_rows]PackedRow = undefined,
    row_count: u32 = 0,
    page_indices: []u32 = &.{},
    plan: BufferPlan = undefined,

    pub fn deinit(self: *PackedBatch, a: std.mem.Allocator) void {
        if (self.page_indices.len > 0) a.free(self.page_indices);
        self.page_indices = &.{};
        self.stream_count = 0;
        self.row_count = 0;
    }

    pub fn activeSpans(self: *const PackedBatch) []const RequestSpan {
        return self.spans[0..self.stream_count];
    }

    pub fn activeRows(self: *const PackedBatch) []const PackedRow {
        return self.rows[0..self.row_count];
    }

    pub fn pageTableFor(self: *const PackedBatch, span: RequestSpan) []const u32 {
        return self.page_indices[span.page_table_offset .. span.page_table_offset + span.page_count];
    }

    pub fn spanByRequestId(self: *const PackedBatch, request_id: u64) ?RequestSpan {
        for (self.activeSpans()) |span| {
            if (span.request_id == request_id) return span;
        }
        return null;
    }
};

pub fn pagesNeeded(tokens: u32, page_tokens: u32) Error!u32 {
    if (page_tokens == 0) return error.InvalidGeometry;
    if (tokens == 0) return 0;
    const rounded = std.math.add(u32, tokens, page_tokens - 1) catch return error.PositionOverflow;
    return rounded / page_tokens;
}

pub fn checkedMul(a: u64, b: u64) ?u64 {
    return std.math.mul(u64, a, b) catch null;
}

pub fn checkedAdd(a: u64, b: u64) ?u64 {
    return std.math.add(u64, a, b) catch null;
}

/// Packs 1..16 concurrent DFlash2 verify requests into one ragged Metal pass with strict bounds checks.
pub fn pack(
    a: std.mem.Allocator,
    geo: Geometry,
    requests: []const RequestSpec,
    max_metal_buffer_bytes: u64,
) Error!PackedBatch {
    try geo.check();
    if (requests.len == 0 or requests.len > max_streams) return error.InvalidStreamCount;

    var used_slots: [max_streams]bool = @splat(false);
    var total_rows: u32 = 0;
    var total_pages: u32 = 0;

    for (requests, 0..) |req, idx| {
        if (req.slot >= max_streams) return error.InvalidSlot;
        if (used_slots[req.slot]) return error.DuplicateSlot;
        used_slots[req.slot] = true;
        for (requests[0..idx]) |prev| {
            if (prev.request_id == req.request_id) return error.DuplicateRequestId;
        }
        if (req.draft_tokens.len >= max_block_rows) return error.InvalidDraftCount;
        if (req.anchor_token >= geo.vocab) return error.InvalidTokenId;
        for (req.draft_tokens) |tok| {
            if (tok >= geo.vocab) return error.InvalidTokenId;
        }
        const rows_u32: u32 = @intCast(1 + req.draft_tokens.len);
        const end_pos = std.math.add(u32, req.kv_len, rows_u32) catch return error.PositionOverflow;
        if (end_pos > geo.max_context) return error.ContextExceeded;
        const needed = try pagesNeeded(end_pos, geo.page_tokens);
        if (req.page_table.len < needed) return error.InsufficientPageTable;
        for (req.page_table[0..needed]) |pid| {
            if (pid >= req.max_pages_total) return error.InvalidPageId;
        }
        total_rows = std.math.add(u32, total_rows, rows_u32) catch return error.BufferSizeOverflow;
        total_pages = std.math.add(u32, total_pages, needed) catch return error.BufferSizeOverflow;
    }

    const plan = try BufferPlan.compute(geo, total_rows, total_pages, max_metal_buffer_bytes);
    const page_indices = try a.alloc(u32, total_pages);
    errdefer a.free(page_indices);

    var batch: PackedBatch = .{
        .geometry = geo,
        .stream_count = @intCast(requests.len),
        .row_count = total_rows,
        .page_indices = page_indices,
        .plan = plan,
    };

    var row_cursor: u32 = 0;
    var page_cursor: u32 = 0;
    for (requests, 0..) |req, s_idx| {
        const rows_u32: u32 = @intCast(1 + req.draft_tokens.len);
        const end_pos = std.math.add(u32, req.kv_len, rows_u32) catch return error.PositionOverflow;
        const needed = try pagesNeeded(end_pos, geo.page_tokens);
        @memcpy(page_indices[page_cursor .. page_cursor + needed], req.page_table[0..needed]);

        const rb_offset = checkedMul(@as(u64, req.slot), plan.readback_slot_bytes) orelse return error.BufferSizeOverflow;
        const rb_len = checkedMul(@as(u64, rows_u32), checkedMul(@as(u64, geo.vocab), @sizeOf(f32)) orelse return error.BufferSizeOverflow) orelse return error.BufferSizeOverflow;
        if (rb_len > plan.readback_slot_bytes) return error.BufferSizeOverflow;

        batch.spans[s_idx] = .{
            .request_id = req.request_id,
            .slot = req.slot,
            .row_start = row_cursor,
            .row_count = rows_u32,
            .kv_len = req.kv_len,
            .page_table_offset = page_cursor,
            .page_count = needed,
            .readback_byte_offset = rb_offset,
            .readback_byte_len = rb_len,
            .sampling = req.sampling,
        };

        var r: u32 = 0;
        while (r < rows_u32) : (r += 1) {
            const abs_pos = std.math.add(u32, req.kv_len, r) catch return error.PositionOverflow;
            const causal_limit = std.math.add(u32, abs_pos, 1) catch return error.PositionOverflow;
            const tok = if (r == 0) req.anchor_token else req.draft_tokens[r - 1];
            batch.rows[row_cursor + r] = .{
                .stream_index = @intCast(s_idx),
                .slot = req.slot,
                .row_in_stream = @intCast(r),
                .token_id = tok,
                .abs_pos = abs_pos,
                .causal_limit = causal_limit,
                .page_table_offset = page_cursor,
                .page_count = needed,
            };
        }
        row_cursor += rows_u32;
        page_cursor += needed;
    }

    try verifyDisjointReadbacks(&batch);
    return batch;
}

/// Verifies every active request owns a pairwise-disjoint readback byte range.
pub fn verifyDisjointReadbacks(batch: *const PackedBatch) Error!void {
    const spans = batch.activeSpans();
    for (spans, 0..) |lhs, i| {
        const lhs_end = checkedAdd(lhs.readback_byte_offset, lhs.readback_byte_len) orelse return error.BufferSizeOverflow;
        for (spans[i + 1 ..]) |rhs| {
            const rhs_end = checkedAdd(rhs.readback_byte_offset, rhs.readback_byte_len) orelse return error.BufferSizeOverflow;
            if (lhs.readback_byte_offset < rhs_end and rhs.readback_byte_offset < lhs_end) {
                return error.SlotOverlap;
            }
        }
    }
}
