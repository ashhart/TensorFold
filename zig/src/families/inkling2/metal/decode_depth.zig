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

pub const Request = struct { decode: bool, pending_rows: ?usize = null, original: bool, segments: usize };

/// Bound the raw layout by the served context and the partial slots actually allocated per head.
pub fn capacity(context: usize, allocated: u32) u32 {
    if (context == 0 or context > max_context) return 0;
    const chunks: u32 = @intCast((context - 1) / p.global_chunk + 1);
    return @min(allocated, chunks * per_chunk);
}

/// Keep the served request gate beside the geometry so dispatch tests exercise both.
pub fn selectServed(request: Request, r: p.Rows, l: p.Layer, stride: u32, allocated_stride: u32) ?Plan {
    if (!(request.decode or request.pending_rows == 1) or !request.original or request.segments != 1) return null;
    return select(r, l, stride, allocated_stride);
}

/// Global prompts use direct M5 tiles and only their own row's partials. Rows.prompt selects sliding tiles instead.
pub fn selectPrompt(request: Request, prompt: bool, units: bool, r: p.Rows, l: p.Layer, stride: u32, allocated_stride: u32) ?Plan {
    if (!prompt or !units or request.decode or request.pending_rows != null or !request.original or request.segments != 1) return null;
    if (r.rows <= 512 or r.rows > 1024 or r.streams != 1 or r.heads != 24 or r.kv_heads != 8) return null;
    if (l.window != 0 or !l.tau or l.chunk != p.global_chunk or !p.tilesStayInRing(l) or r.last_pos >= l.ring) return null;
    if (r.last_pos >= 65536 or r.last_pos + 1 < r.rows) return null;
    var plan = geometry(r.last_pos, stride, allocated_stride) orelse return null;
    plan.raw_grid[0] = (3 * r.rows + p.prompt_pairs - 1) / p.prompt_pairs;
    plan.fold_grid[0] = r.rows * r.heads;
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

pub fn select(r: p.Rows, l: p.Layer, original_stride: u32, capacity_stride: u32) ?Plan {
    if (r.rows != 1 or r.streams != 1 or r.heads != 24 or r.kv_heads != 8) return null;
    if (l.window != 0 or !l.tau or l.ring == 0 or l.chunk != p.global_chunk) return null;
    if (r.last_pos < min_context - 1) return null;
    return geometry(r.last_pos, original_stride, capacity_stride);
}

test {
    _ = @import("decode_depth_test.zig");
}
