//! Model-agnostic FITQ 2.0 Metal 3.2 batched-decode planner and bounded-scratch encoder (0-ULP row-invariant).
const std = @import("std");
const v2 = @import("fitq2_metal.zig");

/// Maximum rows a single Metal 3.2 FITQ 2.0 GEMV kernel handles.
pub const max_chunk_rows: u32 = 4;
/// Maximum concurrent decode or verify rows in one stack-allocated batch plan.
pub const max_batched_rows: u32 = 64;
/// Maximum kernel chunks per batch plan (`64 / 4`).
pub const max_chunks: usize = max_batched_rows / max_chunk_rows;

/// Batched Metal 3.2 FITQ 2.0 decode request for `1..max_batched_rows` rows.
pub const BatchedRequest = struct {
    n: u32,
    k: u32,
    total_rows: u32,
    code: u32,
    rot_in: u32 = 1,
    has_in_signs: u32 = 0,
    rot_out: u32 = 1,
    has_out_signs: u32 = 0,
    out_f32: u32 = 1,
    /// Optional explicit K-split; null selects `v2.chooseSplitK(n, k, code)` for 0-ULP M=1 parity.
    split_k: ?u32 = null,
};

/// One `1..4`-row GEMV launch and optional split-K/rotation reduction within a batch.
pub const Chunk = struct {
    row_start: u32,
    rows: u32,
    gemv_args: v2.GemvArgs,
    reduce_args: ?v2.GemvArgs,
    symbol: []const u8,
    grid_x: u32,
    threads: u32,
    x_byte_off: usize,
    y_byte_off: usize,
};

/// Stack-allocated, overflow-checked batched FITQ 2.0 Metal 3.2 decode plan.
pub const Plan = struct {
    n: u32,
    k: u32,
    total_rows: u32,
    code: u32,
    split_k: u32,
    rot_in: u32,
    has_in_signs: u32,
    rot_out: u32,
    has_out_signs: u32,
    out_f32: u32,
    needs_reduce: bool,
    max_chunk_rows_used: u32,
    chunk_count: usize,
    chunks_buf: [max_chunks]Chunk,
    x_bytes: usize,
    x_rot_bytes: usize,
    partial_bytes: usize,
    y_bytes: usize,

    pub fn chunks(self: *const Plan) []const Chunk {
        return self.chunks_buf[0..self.chunk_count];
    }
};

fn mulSize(a: usize, b: usize) v2.EncodeError!usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

fn addSize(a: usize, b: usize) v2.EncodeError!usize {
    return std.math.add(usize, a, b) catch error.Overflow;
}

fn checkAlign(off: usize, align_bytes: usize) v2.EncodeError!void {
    if ((off & (align_bytes - 1)) != 0) return error.MisalignedBuffer;
}

fn refAvailableBytes(ref: anytype) v2.EncodeError!usize {
    const T = @TypeOf(ref);
    const B = @TypeOf(ref.buf);
    if (comptime !@hasField(T, "len") and !@hasDecl(B, "length"))
        @compileError("fitq2_batched buffer reference requires either a .len field or a buf.length() method");
    const off: usize = @intCast(ref.off);
    if (comptime @hasDecl(B, "length")) {
        const total: usize = @intCast(ref.buf.length());
        if (off > total) return error.BadShape;
        const avail = total - off;
        if (comptime @hasField(T, "len")) {
            const view_len: usize = @intCast(ref.len);
            if (view_len > avail) return error.BadShape;
            return view_len;
        }
        return avail;
    }
    return @intCast(ref.len);
}

fn refAliasLen(ref: anytype, need: usize) usize {
    return if (@hasField(@TypeOf(ref), "len")) @intCast(ref.len) else need;
}

fn checkRefCapacity(ref: anytype, need: usize) v2.EncodeError!void {
    _ = try addSize(@intCast(ref.off), need);
    if ((try refAvailableBytes(ref)) < need) return error.BadShape;
}

fn sliceRef(ref: anytype, delta: usize, slice_len: usize) v2.EncodeError!@TypeOf(ref) {
    var out = ref;
    out.off = try addSize(ref.off, delta);
    if (@hasField(@TypeOf(ref), "len")) out.len = @intCast(slice_len);
    return out;
}

fn resolveGemvPipe(pipes: anytype, sym: []const u8) v2.EncodeError!@TypeOf(pipes.reduce) {
    const raw = pipes.gemv(sym);
    if (@typeInfo(@TypeOf(raw)) == .error_union) {
        return raw catch return error.UnknownKernel;
    }
    return raw;
}

/// Computes bounded FP32 partial-scratch bytes reused across `<=4`-row chunks.
pub fn batchedPartialBytes(n: u32, total_rows: u32, split_k: u32, rot_out: u32) v2.EncodeError!usize {
    if (total_rows == 0 or total_rows > max_batched_rows) return error.BadRows;
    if (split_k == 0) return error.InvalidSplitK;
    if (n == 0 or (n % v2.tile_dim) != 0) return error.BadShape;
    if (rot_out != 1 and rot_out != 128) return error.BadShape;
    if (split_k == 1 and rot_out == 1) return 0;
    const chunk_rows = @min(total_rows, max_chunk_rows);
    return try mulSize(split_k, try mulSize(try mulSize(chunk_rows, n), 4));
}

/// Builds a deterministic, 0-ULP row-invariant batched decode plan for `1..64` rows.
pub fn planBatchedGemv(req: BatchedRequest) v2.EncodeError!Plan {
    if (req.total_rows == 0 or req.total_rows > max_batched_rows) return error.BadRows;
    if (req.n == 0 or req.k == 0 or (req.n % v2.tile_dim) != 0 or (req.k % v2.tile_dim) != 0) return error.BadShape;
    if (req.code != v2.plain8_code_id and req.code >= v2.specs.len) return error.BadCode;
    if (req.rot_in != 1 and req.rot_in != 128) return error.BadShape;
    if (req.rot_out != 1 and req.rot_out != 128) return error.BadShape;
    if ((req.k % req.rot_in) != 0 or (req.n % req.rot_out) != 0) return error.BadShape;

    const sk = req.split_k orelse v2.chooseSplitK(req.n, req.k, req.code);
    if (sk == 0) return error.InvalidSplitK;

    const elem_b: usize = if (req.out_f32 != 0) 4 else 2;
    const x_row_bytes = try mulSize(req.k, 4);
    const y_row_bytes = try mulSize(req.n, elem_b);
    const x_bytes = try mulSize(req.total_rows, x_row_bytes);
    const y_bytes = try mulSize(req.total_rows, y_row_bytes);
    const x_rot_bytes: usize = if (req.rot_in == 128) x_bytes else 0;
    const needs_reduce = (sk > 1) or (req.rot_out == 128);
    const partial_bytes = try batchedPartialBytes(req.n, req.total_rows, sk, req.rot_out);

    var plan = Plan{
        .n = req.n,
        .k = req.k,
        .total_rows = req.total_rows,
        .code = req.code,
        .split_k = sk,
        .rot_in = req.rot_in,
        .has_in_signs = req.has_in_signs,
        .rot_out = req.rot_out,
        .has_out_signs = req.has_out_signs,
        .out_f32 = req.out_f32,
        .needs_reduce = needs_reduce,
        .max_chunk_rows_used = @min(req.total_rows, max_chunk_rows),
        .chunk_count = 0,
        .chunks_buf = undefined,
        .x_bytes = x_bytes,
        .x_rot_bytes = x_rot_bytes,
        .partial_bytes = partial_bytes,
        .y_bytes = y_bytes,
    };

    var row: u32 = 0;
    while (row < req.total_rows) {
        const take = @min(max_chunk_rows, req.total_rows - row);
        const stage_f32_for_rot = (sk == 1) and (req.rot_out == 128);
        const gemv_args = v2.GemvArgs{
            .n = req.n,
            .k = req.k,
            .rows = take,
            .rot_out = if (stage_f32_for_rot) 1 else req.rot_out,
            .has_out_signs = if (stage_f32_for_rot) 0 else req.has_out_signs,
            .out_f32 = if (stage_f32_for_rot) 1 else req.out_f32,
            .split_k = sk,
            .code = req.code,
        };
        const reduce_args: ?v2.GemvArgs = if (needs_reduce) v2.GemvArgs{
            .n = req.n,
            .k = req.k,
            .rows = take,
            .rot_out = req.rot_out,
            .has_out_signs = req.has_out_signs,
            .out_f32 = req.out_f32,
            .split_k = sk,
            .code = req.code,
        } else null;
        const sym = try v2.gemvKernel(gemv_args);
        const entry = try v2.entryBySymbol(sym);
        const grid_x = try v2.gemvGridX(gemv_args, sym);
        plan.chunks_buf[plan.chunk_count] = .{
            .row_start = row,
            .rows = take,
            .gemv_args = gemv_args,
            .reduce_args = reduce_args,
            .symbol = sym,
            .grid_x = grid_x,
            .threads = entry.threads,
            .x_byte_off = try mulSize(row, x_row_bytes),
            .y_byte_off = try mulSize(row, y_row_bytes),
        };
        plan.chunk_count += 1;
        row += take;
    }
    return plan;
}

/// Validates full-batch bounds/aliasing fail-closed, then encodes all planned chunks and barriers.
pub fn encodeBatchedGemv(
    enc: anytype,
    pipes: anytype,
    w: anytype,
    s: anytype,
    sign_in: anytype,
    out_signs: anytype,
    x: anytype,
    x_rot: anytype,
    y: anytype,
    p: anytype,
    plan: *const Plan,
) v2.EncodeError!void {
    if (plan.chunk_count == 0 or plan.chunk_count > max_chunks) return error.BadRows;
    if (plan.total_rows == 0 or plan.total_rows > max_batched_rows) return error.BadRows;
    if (plan.split_k == 0) return error.InvalidSplitK;
    if (plan.n == 0 or plan.k == 0 or (plan.n % v2.tile_dim) != 0 or (plan.k % v2.tile_dim) != 0) return error.BadShape;
    if (plan.rot_in != 1 and plan.rot_in != 128) return error.BadShape;
    if (plan.rot_out != 1 and plan.rot_out != 128) return error.BadShape;
    if ((plan.k % plan.rot_in) != 0 or (plan.n % plan.rot_out) != 0) return error.BadShape;

    const elem_b: usize = if (plan.out_f32 != 0) 4 else 2;
    if (plan.code != v2.plain8_code_id) try checkAlign(w.off, 4);
    try checkAlign(s.off, 4);
    try checkAlign(x.off, 4);
    try checkAlign(y.off, elem_b);
    if (plan.rot_in == 128) {
        try checkAlign(x_rot.off, 4);
        if (plan.has_in_signs != 0) try checkAlign(sign_in.off, 4);
    }
    if (plan.needs_reduce) try checkAlign(p.off, 4);
    if (plan.rot_out == 128 and plan.has_out_signs != 0) try checkAlign(out_signs.off, 4);

    const w_need = std.math.cast(usize, v2.payloadBytes(plan.n, plan.k, plan.code) catch return error.BadCode) orelse return error.Overflow;
    const s_need = try mulSize(plan.n, 4);
    const si_need: usize = if (plan.rot_in == 128 and plan.has_in_signs != 0)
        (std.math.cast(usize, v2.signBytes(plan.k) catch return error.BadShape) orelse return error.Overflow)
    else
        0;
    const so_need: usize = if (plan.rot_out == 128 and plan.has_out_signs != 0)
        (std.math.cast(usize, v2.signBytes(plan.n) catch return error.BadShape) orelse return error.Overflow)
    else
        0;

    try checkRefCapacity(w, w_need);
    try checkRefCapacity(s, s_need);
    try checkRefCapacity(x, plan.x_bytes);
    try checkRefCapacity(y, plan.y_bytes);
    if (plan.rot_in == 128) {
        try checkRefCapacity(x_rot, plan.x_rot_bytes);
        if (si_need > 0) try checkRefCapacity(sign_in, si_need);
    }
    if (plan.needs_reduce) try checkRefCapacity(p, plan.partial_bytes);
    if (so_need > 0) try checkRefCapacity(out_signs, so_need);

    const w_len = refAliasLen(w, w_need);
    const s_len = refAliasLen(s, s_need);
    const x_len = refAliasLen(x, plan.x_bytes);
    const x_rot_len = if (plan.rot_in == 128) refAliasLen(x_rot, plan.x_rot_bytes) else 0;
    const si_len = if (si_need > 0) refAliasLen(sign_in, si_need) else 0;
    const so_len = if (so_need > 0) refAliasLen(out_signs, so_need) else 0;

    if (plan.rot_in == 128) {
        try v2.validateNoAlias(x_rot.buf, x_rot.off, plan.x_rot_bytes, x.buf, x.off, x_len);
        try v2.validateNoAlias(x_rot.buf, x_rot.off, plan.x_rot_bytes, sign_in.buf, sign_in.off, si_len);
        if (so_len > 0) try v2.validateNoAlias(x_rot.buf, x_rot.off, plan.x_rot_bytes, out_signs.buf, out_signs.off, so_len);
        try v2.validateNoAlias(x_rot.buf, x_rot.off, plan.x_rot_bytes, w.buf, w.off, w_len);
        try v2.validateNoAlias(x_rot.buf, x_rot.off, plan.x_rot_bytes, s.buf, s.off, s_len);
    }
    try v2.validateNoAlias(y.buf, y.off, plan.y_bytes, w.buf, w.off, w_len);
    try v2.validateNoAlias(y.buf, y.off, plan.y_bytes, s.buf, s.off, s_len);
    try v2.validateNoAlias(y.buf, y.off, plan.y_bytes, x.buf, x.off, x_len);
    if (plan.rot_in == 128) try v2.validateNoAlias(y.buf, y.off, plan.y_bytes, x_rot.buf, x_rot.off, x_rot_len);
    if (so_len > 0) try v2.validateNoAlias(y.buf, y.off, plan.y_bytes, out_signs.buf, out_signs.off, so_len);
    if (plan.needs_reduce) {
        try v2.validateNoAlias(p.buf, p.off, plan.partial_bytes, w.buf, w.off, w_len);
        try v2.validateNoAlias(p.buf, p.off, plan.partial_bytes, s.buf, s.off, s_len);
        try v2.validateNoAlias(p.buf, p.off, plan.partial_bytes, x.buf, x.off, x_len);
        if (plan.rot_in == 128) try v2.validateNoAlias(p.buf, p.off, plan.partial_bytes, x_rot.buf, x_rot.off, x_rot_len);
        if (so_len > 0) try v2.validateNoAlias(p.buf, p.off, plan.partial_bytes, out_signs.buf, out_signs.off, so_len);
        try v2.validateNoAlias(p.buf, p.off, plan.partial_bytes, y.buf, y.off, plan.y_bytes);
    }

    // Resolve and validate all chunk pipes and offsets before emitting any GPU command.
    var chunk_pipes: [max_chunks]@TypeOf(pipes.reduce) = undefined;
    var row_sum: u32 = 0;
    for (plan.chunks(), 0..) |ch, i| {
        if (ch.row_start != row_sum or ch.rows == 0 or ch.rows > max_chunk_rows) return error.BadRows;
        _ = try v2.gemvGridX(ch.gemv_args, ch.symbol);
        chunk_pipes[i] = try resolveGemvPipe(pipes, ch.symbol);
        _ = try addSize(if (plan.rot_in == 128) x_rot.off else x.off, ch.x_byte_off);
        _ = try addSize(y.off, ch.y_byte_off);
        row_sum += ch.rows;
    }
    if (row_sum != plan.total_rows) return error.BadRows;

    if (plan.rot_in == 128) {
        try v2.encodeRot128In(enc, pipes.rot_in, x, sign_in, x_rot, plan.total_rows, plan.k, plan.has_in_signs);
        enc.barrier();
    }

    const x_src_base = if (plan.rot_in == 128) x_rot else x;
    const x_row_bytes = try mulSize(plan.k, 4);
    const y_row_bytes = try mulSize(plan.n, elem_b);

    for (plan.chunks(), 0..) |ch, i| {
        const x_slice = try sliceRef(x_src_base, ch.x_byte_off, try mulSize(ch.rows, x_row_bytes));
        const y_slice = try sliceRef(y, ch.y_byte_off, try mulSize(ch.rows, y_row_bytes));
        if (plan.needs_reduce and plan.split_k == 1) {
            const p_len = try mulSize(try mulSize(ch.rows, plan.n), 4);
            const p_slice = try sliceRef(p, 0, p_len);
            try v2.encodeGemvG1(enc, chunk_pipes[i], ch.symbol, w, s, x_slice, p_slice, p_slice, ch.gemv_args);
            enc.barrier();
            try v2.encodeReduce(enc, pipes.reduce, pipes.reduce_rot, p_slice, out_signs, y_slice, ch.reduce_args.?);
        } else if (plan.needs_reduce) {
            const p_len = try mulSize(plan.split_k, try mulSize(try mulSize(ch.rows, plan.n), 4));
            const p_slice = try sliceRef(p, 0, p_len);
            try v2.encodeGemvG1(enc, chunk_pipes[i], ch.symbol, w, s, x_slice, y_slice, p_slice, ch.gemv_args);
            enc.barrier();
            try v2.encodeReduce(enc, pipes.reduce, pipes.reduce_rot, p_slice, out_signs, y_slice, ch.reduce_args.?);
        } else {
            try v2.encodeGemvG1(enc, chunk_pipes[i], ch.symbol, w, s, x_slice, y_slice, p, ch.gemv_args);
        }
        if (plan.needs_reduce and i + 1 < plan.chunk_count) enc.barrier();
    }
}
