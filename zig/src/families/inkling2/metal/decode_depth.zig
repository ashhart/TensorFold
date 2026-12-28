//! Parallelize main's independent 1,024-key raw states while preserving both ordered folds.
const p = @import("attention_plan.zig");

pub const min_context: u32 = 1024;
pub const max_context: u32 = 1048576;
pub const max_stride: u32 = max_context / raw_chunk;
pub const raw_chunk: u32 = p.global_sub;
pub const per_chunk: u32 = p.subs;
pub const Plan = struct {
    live_keys: u32,
    raw_stride: u32,
    active_subs: u32,
    original_chunks: u32,
    raw_grid: [3]u32,
    fold_grid: [3]u32,
};

pub const Request = struct {
    decode: bool,
    pending_rows: ?usize = null,
    original: bool,
    segments: usize,
    /// Total disjoint partial slots available to a straight verification, not the one-row pooled stride.
    verify_slots: usize = 0,
};

/// Bound the raw layout by the served context and the partial slots actually allocated per head.
pub fn capacity(context: usize, allocated: u32) u32 {
    if (context == 0 or context > max_context) return 0;
    const chunks: u32 = @intCast((context - 1) / p.global_chunk + 1);
    return @min(allocated, chunks * per_chunk);
}

/// Keep the served request gate beside the geometry so dispatch tests exercise both.
pub fn selectServed(request: Request, r: p.Rows, l: p.Layer, stride: u32, allocated_stride: u32) ?Plan {
    if (!request.original or request.segments != 1) return null;
    if (r.rows == 1) {
        if (!request.decode and request.pending_rows != 1) return null;
        return select(r, l, stride, allocated_stride);
    }
    if (request.decode or r.prompt or r.rows < 2 or r.rows > 16 or request.pending_rows != r.rows) return null;
    // Gate on the first query position; size the raw layout through the last query, including any chunk crossing.
    if (r.last_pos < 2048 + r.rows - 1 or r.last_pos >= 65536 + r.rows) return null;
    if (!global(r, l) or l.ring <= r.last_pos) return null;
    var plan = geometry(r.last_pos, stride, allocated_stride) orelse return null;
    const heads = r.heads * r.rows;
    if (request.verify_slots < heads * plan.raw_stride) return null;
    // All pairs fit one raw tile; the fold and final merge each read the position of their own row.
    plan.fold_grid[0] = heads;
    return plan;
}

/// The explicit capacity is the caller's real allocation, not the number of currently active chunks.
pub fn geometry(last_pos: u32, original_stride: u32, capacity_stride: u32) ?Plan {
    if (last_pos >= max_context) return null;
    const cap = @min(capacity_stride, max_stride);
    const needed = last_pos / p.global_chunk + 1;
    if (original_stride != needed or original_stride > cap / per_chunk) return null;
    return .{
        .live_keys = last_pos + 1,
        .raw_stride = original_stride * per_chunk,
        .active_subs = last_pos / raw_chunk + 1,
        .original_chunks = original_stride,
        .raw_grid = .{ 1, 8, last_pos / raw_chunk + 1 },
        .fold_grid = .{ 24, 1, 1 },
    };
}

fn global(r: p.Rows, l: p.Layer) bool {
    return r.streams == 1 and r.heads == 24 and r.kv_heads == 8 and
        l.window == 0 and l.tau and l.ring != 0 and l.chunk == p.global_chunk;
}

pub fn select(r: p.Rows, l: p.Layer, original_stride: u32, capacity_stride: u32) ?Plan {
    if (r.rows != 1 or !global(r, l)) return null;
    if (r.last_pos < min_context - 1) return null;
    return geometry(r.last_pos, original_stride, capacity_stride);
}

test {
    _ = @import("decode_depth_test.zig");
}
