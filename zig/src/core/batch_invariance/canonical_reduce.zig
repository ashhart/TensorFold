//! Strict IEEE-754 batch-invariant canonical reductions for RMSNorm, RoPE, Softmax, and split-K GEMM.
const std = @import("std");

pub const max_batch: usize = 64;
pub const default_tree_chunk: usize = 16;
pub const default_k_tile: usize = 16;

pub const Error = error{
    InvalidShape,
    InvalidEpsilon,
    InvalidTileConfig,
    InvalidBatchSize,
    BufferSizeMismatch,
    AliasedBuffers,
    DimensionOverflow,
    NonFiniteInput,
    NonFiniteOutput,
    PermutationInvalid,
    StreamCountMismatch,
    OutOfMemory,
};

fn slicesOverlap(a_ptr: usize, a_bytes: usize, b_ptr: usize, b_bytes: usize) bool {
    if (a_bytes == 0 or b_bytes == 0) return false;
    const a_end = std.math.add(usize, a_ptr, a_bytes) catch return true;
    const b_end = std.math.add(usize, b_ptr, b_bytes) catch return true;
    return a_ptr < b_end and b_ptr < a_end;
}

fn checkDisjoint(comptime T: type, a: []const T, b: []const T) Error!void {
    const a_bytes = std.math.mul(usize, a.len, @sizeOf(T)) catch return error.DimensionOverflow;
    const b_bytes = std.math.mul(usize, b.len, @sizeOf(T)) catch return error.DimensionOverflow;
    if (slicesOverlap(@intFromPtr(a.ptr), a_bytes, @intFromPtr(b.ptr), b_bytes)) {
        return error.AliasedBuffers;
    }
}

fn validateFiniteSlice(values: []const f32) Error!void {
    for (values) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }
}

/// Zero-allocation strict fixed-order binary carry stack (exact pairwise tree across chunks).
pub const StrictTreeReducer = struct {
    stack: [64]f32 = @splat(0.0),
    mask: u64 = 0,

    pub fn push(self: *StrictTreeReducer, chunk_sum: f32) Error!void {
        @setFloatMode(.strict);
        if (!std.math.isFinite(chunk_sum)) return error.NonFiniteOutput;
        var acc = chunk_sum;
        var lvl: u6 = 0;
        while (true) {
            const bit = @as(u64, 1) << lvl;
            if ((self.mask & bit) == 0) {
                self.stack[lvl] = acc;
                self.mask |= bit;
                return;
            }
            acc = self.stack[lvl] + acc;
            if (!std.math.isFinite(acc)) return error.NonFiniteOutput;
            self.mask &= ~bit;
            if (lvl == 63) return error.DimensionOverflow;
            lvl += 1;
        }
    }

    pub fn finish(self: *const StrictTreeReducer) Error!f32 {
        @setFloatMode(.strict);
        if (self.mask == 0) return 0.0;
        var has_acc = false;
        var acc: f32 = 0.0;
        for (0..64) |i| {
            const bit = @as(u64, 1) << @intCast(i);
            if ((self.mask & bit) != 0) {
                if (!has_acc) {
                    acc = self.stack[i];
                    has_acc = true;
                } else {
                    acc = self.stack[i] + acc;
                    if (!std.math.isFinite(acc)) return error.NonFiniteOutput;
                }
            }
        }
        return acc;
    }
};

fn reducePairwiseChunkStrict(buf: []f32) Error!f32 {
    @setFloatMode(.strict);
    var n = buf.len;
    while (n > 1) {
        const half = n / 2;
        for (0..half) |i| {
            const s = buf[2 * i] + buf[2 * i + 1];
            if (!std.math.isFinite(s)) return error.NonFiniteOutput;
            buf[i] = s;
        }
        if ((n & 1) != 0) {
            buf[half] = buf[n - 1];
            n = half + 1;
        } else {
            n = half;
        }
    }
    return buf[0];
}

/// Strict batch-invariant pairwise binary-tree sum over `values` using fixed `default_tree_chunk` leaves.
pub fn pairwiseSumStrict(values: []const f32) Error!f32 {
    @setFloatMode(.strict);
    try validateFiniteSlice(values);
    if (values.len == 0) return 0.0;

    var tree: StrictTreeReducer = .{};
    var leaf: [default_tree_chunk]f32 = undefined;
    var i: usize = 0;
    while (i < values.len) : (i += default_tree_chunk) {
        const n = @min(default_tree_chunk, values.len - i);
        @memcpy(leaf[0..n], values[i .. i + n]);
        const cs = try reducePairwiseChunkStrict(leaf[0..n]);
        try tree.push(cs);
    }
    return tree.finish();
}

/// Batch-invariant strict RMSNorm: `out[b, d] = (x[b, d] / sqrt(mean(x[b]^2) + eps)) * weight[d]`.
pub fn rmsnormBatch(
    x: []const f32,
    weight: []const f32,
    out: []f32,
    batch: usize,
    dim: usize,
    eps: f32,
) Error!void {
    @setFloatMode(.strict);
    if (batch == 0 or batch > max_batch) return error.InvalidBatchSize;
    if (dim == 0) return error.InvalidShape;
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidEpsilon;

    const total = std.math.mul(usize, batch, dim) catch return error.DimensionOverflow;
    if (x.len < total or out.len < total or weight.len < dim) return error.BufferSizeMismatch;
    try checkDisjoint(f32, x[0..total], out[0..total]);
    try checkDisjoint(f32, weight[0..dim], out[0..total]);
    try validateFiniteSlice(x[0..total]);
    try validateFiniteSlice(weight[0..dim]);

    const inv_dim: f32 = @floatFromInt(dim);
    var leaf: [default_tree_chunk]f32 = undefined;
    for (0..batch) |b| {
        const row = x[b * dim .. (b + 1) * dim];
        var tree: StrictTreeReducer = .{};
        var i: usize = 0;
        while (i < dim) : (i += default_tree_chunk) {
            const n = @min(default_tree_chunk, dim - i);
            for (0..n) |j| {
                const sq = row[i + j] * row[i + j];
                if (!std.math.isFinite(sq)) return error.NonFiniteOutput;
                leaf[j] = sq;
            }
            const cs = try reducePairwiseChunkStrict(leaf[0..n]);
            try tree.push(cs);
        }
        const sum_sq = try tree.finish();
        const mean_sq = sum_sq / inv_dim;
        const variance = mean_sq + eps;
        const denom = @sqrt(variance);
        if (!std.math.isFinite(mean_sq) or !std.math.isFinite(variance) or !std.math.isFinite(denom) or denom <= 0.0) {
            return error.NonFiniteOutput;
        }
        const inv_rms = 1.0 / denom;
        if (!std.math.isFinite(inv_rms)) return error.NonFiniteOutput;

        const dst = out[b * dim .. (b + 1) * dim];
        for (0..dim) |d| {
            const y = (row[d] * inv_rms) * weight[d];
            if (!std.math.isFinite(y)) return error.NonFiniteOutput;
            dst[d] = y;
        }
    }
}

/// Batch-invariant strict half-split RoPE over `[batch, heads, head_dim]` indexed by `positions[b]`.
pub fn ropeBatch(
    x: []const f32,
    cos_table: []const f32,
    sin_table: []const f32,
    positions: []const usize,
    out: []f32,
    batch: usize,
    heads: usize,
    head_dim: usize,
) Error!void {
    @setFloatMode(.strict);
    if (batch == 0 or batch > max_batch) return error.InvalidBatchSize;
    if (heads == 0 or head_dim == 0 or (head_dim & 1) != 0) return error.InvalidShape;
    if (positions.len < batch) return error.BufferSizeMismatch;

    const half = head_dim / 2;
    const row_elems = std.math.mul(usize, heads, head_dim) catch return error.DimensionOverflow;
    const total = std.math.mul(usize, batch, row_elems) catch return error.DimensionOverflow;
    if (x.len < total or out.len < total) return error.BufferSizeMismatch;
    try checkDisjoint(f32, x[0..total], out[0..total]);
    try checkDisjoint(f32, cos_table, out[0..total]);
    try checkDisjoint(f32, sin_table, out[0..total]);
    try validateFiniteSlice(x[0..total]);

    // Validate every referenced position and table slice before writing any output.
    for (0..batch) |b| {
        const pos = positions[b];
        const base = std.math.mul(usize, pos, half) catch return error.DimensionOverflow;
        const end = std.math.add(usize, base, half) catch return error.DimensionOverflow;
        if (end > cos_table.len or end > sin_table.len) return error.BufferSizeMismatch;
        try validateFiniteSlice(cos_table[base..end]);
        try validateFiniteSlice(sin_table[base..end]);
    }

    for (0..batch) |b| {
        const tbase = positions[b] * half;
        const cos_row = cos_table[tbase .. tbase + half];
        const sin_row = sin_table[tbase .. tbase + half];
        for (0..heads) |h| {
            const off = b * row_elems + h * head_dim;
            for (0..half) |i| {
                const x0 = x[off + i];
                const x1 = x[off + half + i];
                const c = cos_row[i];
                const s = sin_row[i];
                const y0 = (x0 * c) - (x1 * s);
                const y1 = (x0 * s) + (x1 * c);
                if (!std.math.isFinite(y0) or !std.math.isFinite(y1)) return error.NonFiniteOutput;
                out[off + i] = y0;
                out[off + half + i] = y1;
            }
        }
    }
}

/// Batch-invariant strict Softmax over `[batch, dim]` using fixed-chunk pairwise exponent summation.
pub fn softmaxBatch(
    logits: []const f32,
    out: []f32,
    batch: usize,
    dim: usize,
) Error!void {
    @setFloatMode(.strict);
    if (batch == 0 or batch > max_batch) return error.InvalidBatchSize;
    if (dim == 0) return error.InvalidShape;

    const total = std.math.mul(usize, batch, dim) catch return error.DimensionOverflow;
    if (logits.len < total or out.len < total) return error.BufferSizeMismatch;
    try checkDisjoint(f32, logits[0..total], out[0..total]);
    try validateFiniteSlice(logits[0..total]);

    var leaf: [default_tree_chunk]f32 = undefined;
    for (0..batch) |b| {
        const row = logits[b * dim .. (b + 1) * dim];
        const dst = out[b * dim .. (b + 1) * dim];
        var m = row[0];
        for (row[1..]) |v| {
            if (v > m) m = v;
        }
        var tree: StrictTreeReducer = .{};
        var i: usize = 0;
        while (i < dim) : (i += default_tree_chunk) {
            const n = @min(default_tree_chunk, dim - i);
            for (0..n) |j| {
                const e = @exp(row[i + j] - m);
                if (!std.math.isFinite(e)) return error.NonFiniteOutput;
                dst[i + j] = e;
                leaf[j] = e;
            }
            const cs = try reducePairwiseChunkStrict(leaf[0..n]);
            try tree.push(cs);
        }
        const sum_exp = try tree.finish();
        if (!std.math.isFinite(sum_exp) or sum_exp <= 0.0) return error.NonFiniteOutput;
        for (0..dim) |d| {
            const p = dst[d] / sum_exp;
            if (!std.math.isFinite(p)) return error.NonFiniteOutput;
            dst[d] = p;
        }
    }
}

/// Batch-invariant chunked split-K GEMM: `out[b, n] = sum_k a[b, k] * b_t[n, k]` with fixed `k_tile`.
pub fn chunkedSplitKGemmBatch(
    a: []const f32,
    b_t: []const f32,
    out: []f32,
    batch: usize,
    k_dim: usize,
    n_dim: usize,
    k_tile: usize,
) Error!void {
    @setFloatMode(.strict);
    if (batch == 0 or batch > max_batch) return error.InvalidBatchSize;
    if (k_dim == 0 or n_dim == 0) return error.InvalidShape;
    if (k_tile == 0 or k_tile > 64) return error.InvalidTileConfig;

    const a_total = std.math.mul(usize, batch, k_dim) catch return error.DimensionOverflow;
    const b_total = std.math.mul(usize, n_dim, k_dim) catch return error.DimensionOverflow;
    const out_total = std.math.mul(usize, batch, n_dim) catch return error.DimensionOverflow;
    if (a.len < a_total or b_t.len < b_total or out.len < out_total) return error.BufferSizeMismatch;
    try checkDisjoint(f32, a[0..a_total], out[0..out_total]);
    try checkDisjoint(f32, b_t[0..b_total], out[0..out_total]);
    try validateFiniteSlice(a[0..a_total]);
    try validateFiniteSlice(b_t[0..b_total]);

    var tile_prods: [64]f32 = undefined;
    for (0..batch) |row| {
        const a_row = a[row * k_dim .. (row + 1) * k_dim];
        const y_row = out[row * n_dim .. (row + 1) * n_dim];
        for (0..n_dim) |col| {
            const w_row = b_t[col * k_dim .. (col + 1) * k_dim];
            var tree: StrictTreeReducer = .{};
            var k0: usize = 0;
            while (k0 < k_dim) : (k0 += k_tile) {
                const kn = @min(k_tile, k_dim - k0);
                for (0..kn) |j| {
                    const prod = a_row[k0 + j] * w_row[k0 + j];
                    if (!std.math.isFinite(prod)) return error.NonFiniteOutput;
                    tile_prods[j] = prod;
                }
                const tile_sum = try reducePairwiseChunkStrict(tile_prods[0..kn]);
                try tree.push(tile_sum);
            }
            y_row[col] = try tree.finish();
        }
    }
}
