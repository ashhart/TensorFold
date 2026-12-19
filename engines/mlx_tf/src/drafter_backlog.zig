//! The drafter's context backlog as ring-bounded chunks, appended in one command buffer with one wait.
const bounds = @import("drafter_bounds.zig");

/// Rows of context taps one append covers, at most `max_rows` and never across the ring's end.
pub const Chunk = bounds.ContextSpan;

/// A backlog of at most `window - 1` rows: full-width chunks plus one split where the ring wraps.
pub fn maxChunks(window: u32, max_rows: u32) usize {
    if (window == 0 or max_rows == 0) return 0;
    return @as(usize, (window - 1) / max_rows) + 1;
}

/// The chunks a flush appends, and the context range they leave; `propose` folds a short unwrapped tail itself.
pub fn Plan(comptime window: u32, comptime max_rows: u32) type {
    comptime {
        if (window == 0 or max_rows == 0) {
            @compileError("drafter_backlog.Plan requires non-zero window and max_rows");
        }
    }
    return struct {
        const Self = @This();
        pub const capacity = maxChunks(window, max_rows) + 1;
        buf: [capacity]Chunk = undefined,
        len: usize = 0,
        /// The range after dropping context older than the window, before any chunk lands.
        clamped_begin: u64,
        clamped_end: u64,
        ctx_begin: u64,
        ctx_end: u64,

        pub fn chunks(self: *const Self) []const Chunk {
            return self.buf[0..self.len];
        }

        /// The same chunks, in the same order, as one append and wait per chunk would run.
        pub fn make(committed_end: u64, ctx_begin: u64, ctx_end: u64) bounds.Error!Self {
            try bounds.contextRange(committed_end, ctx_begin, ctx_end);
            var p: Self = .{ .clamped_begin = ctx_begin, .clamped_end = ctx_end, .ctx_begin = ctx_begin, .ctx_end = ctx_end };
            const oldest = committed_end -| (@as(u64, window) - 1);
            if (p.ctx_end < oldest) {
                p.ctx_begin = oldest;
                p.ctx_end = oldest;
            }
            p.clamped_begin = p.ctx_begin;
            p.clamped_end = p.ctx_end;
            while (committed_end > p.ctx_end) {
                const behind = committed_end - p.ctx_end;
                const slot: u32 = @intCast(p.ctx_end % window);
                if (behind <= bounds.block_rows and behind <= window - slot) break;
                const n: u32 = @intCast(@min(@min(behind, max_rows), window - slot));
                if (p.len >= capacity) return error.BacklogCapacityExceeded;
                p.buf[p.len] = .{ .slot = slot, .first_pos = @intCast(p.ctx_end), .rows = n };
                p.len += 1;
                p.ctx_end += n;
                p.ctx_begin = @max(p.ctx_begin, p.ctx_end -| (@as(u64, window) - 1));
            }
            return p;
        }
    };
}

fn ctxCanReset(ctx: anytype) bool {
    const T = @TypeOf(ctx);
    const Base = if (@typeInfo(T) == .pointer) @typeInfo(T).pointer.child else T;
    if (comptime @hasDecl(Base, "canReset")) return ctx.canReset();
    return true;
}

/// Encode every chunk into one command buffer and wait once; `owner.encodeChunk` ends each chunk with a barrier.
pub fn appendAll(ctx: anytype, owner: anytype, chunks: []const Chunk) !void {
    if (chunks.len == 0) return;
    if (!ctxCanReset(ctx)) return error.ModelBusy;
    const cb_raw = ctx.beginCommandBuffer();
    var cb = if (@typeInfo(@TypeOf(cb_raw)) == .error_union) try cb_raw else cb_raw;
    const enc_raw = cb.beginCompute();
    var enc = if (@typeInfo(@TypeOf(enc_raw)) == .error_union) try enc_raw else enc_raw;
    var enc_ended = false;
    errdefer if (!enc_ended) enc.end();
    for (chunks) |c| {
        const res = owner.encodeChunk(&enc, c);
        if (@typeInfo(@TypeOf(res)) == .error_union) try res;
    }
    enc.end();
    enc_ended = true;
    const commit_raw = cb.commit();
    if (@typeInfo(@TypeOf(commit_raw)) == .error_union) try commit_raw;
    try ctx.waitIdle();
}
