//! Streaming O(cols)-RAM W_E/W_U weight matrix L2-norm and sibling-cosine MAD-z outlier auditor.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const default_max_z: f64 = 6.0;
const mad_scale: f64 = 0.6744897501960817;
const zero_mad_eps: f64 = 1e-12;

pub const MatrixRole = enum { embed, unembed };
pub const RowDType = enum { f32, f16, bf16 };

pub const MatrixSpec = struct {
    file_path: []const u8,
    tensor_name: []const u8,
    role: MatrixRole,
    dtype: RowDType,
    data_offset: u64,
    rows: u64,
    cols: u64,
};

pub const MatrixAudit = struct {
    file: []const u8,
    tensor: []const u8,
    role: MatrixRole,
    dtype: RowDType,
    rows: u64,
    cols: u64,
    non_finite_rows: u64 = 0,
    zero_rows: u64 = 0,
    median_norm: f64 = 0.0,
    mad_norm: f64 = 0.0,
    max_norm_z: f64 = 0.0,
    worst_norm_row: u64 = 0,
    norm_outliers: u64 = 0,
    median_cos: f64 = 0.0,
    mad_cos: f64 = 0.0,
    max_cos_z: f64 = 0.0,
    worst_cos_row: u64 = 0,
    cos_outliers: u64 = 0,
    passed: bool = true,
};

pub const RobustStats = struct {
    median: f64 = 0.0,
    mad: f64 = 0.0,
    max_z: f64 = 0.0,
    worst_idx: u64 = 0,
    outliers: u64 = 0,
};

/// Identifies embedding (W_E) and unembedding (W_U) weight tensors across common checkpoint conventions.
pub fn classifyEmbedRole(name: []const u8) ?MatrixRole {
    if (std.mem.endsWith(u8, name, "embed_tokens.weight") or
        std.mem.endsWith(u8, name, "token_embd.weight") or
        std.mem.endsWith(u8, name, "tok_embeddings.weight") or
        std.mem.endsWith(u8, name, "wte.weight") or
        std.mem.eql(u8, name, "token_embd.weight"))
    {
        return .embed;
    }
    if (std.mem.endsWith(u8, name, "lm_head.weight") or
        std.mem.eql(u8, name, "output.weight") or
        std.mem.endsWith(u8, name, ".output.weight"))
    {
        return .unembed;
    }
    return null;
}

fn decodeRow(dtype: RowDType, raw: []const u8, dst: []f32) struct { norm: f64, non_finite: bool } {
    var sum_sq: f64 = 0.0;
    var non_finite = false;
    switch (dtype) {
        .f32 => for (dst, 0..) |*slot, i| {
            const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            const v: f32 = @bitCast(bits);
            slot.* = v;
            if (!std.math.isFinite(v)) non_finite = true else sum_sq += @as(f64, v) * @as(f64, v);
        },
        .f16 => for (dst, 0..) |*slot, i| {
            const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            const v: f32 = @floatCast(@as(f16, @bitCast(bits)));
            slot.* = v;
            if (!std.math.isFinite(v)) non_finite = true else sum_sq += @as(f64, v) * @as(f64, v);
        },
        .bf16 => for (dst, 0..) |*slot, i| {
            const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            const v: f32 = @bitCast(@as(u32, bits) << 16);
            slot.* = v;
            if (!std.math.isFinite(v)) non_finite = true else sum_sq += @as(f64, v) * @as(f64, v);
        },
    }
    return .{ .norm = @sqrt(sum_sq), .non_finite = non_finite };
}

fn siblingCosine(prev: []const f32, curr: []const f32, prev_norm: f64, curr_norm: f64) f64 {
    if (prev_norm <= 0.0 or curr_norm <= 0.0) return 0.0;
    var dot: f64 = 0.0;
    for (prev, curr) |x, y| dot += @as(f64, x) * @as(f64, y);
    return dot / (prev_norm * curr_norm);
}

fn sortedMedian(vals: []f64) f64 {
    if (vals.len == 0) return 0.0;
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    const mid = vals.len / 2;
    return if (vals.len % 2 == 1) vals[mid] else 0.5 * (vals[mid - 1] + vals[mid]);
}

/// Computes median, MAD, and modified robust z-scores across a 1D metric vector.
pub fn computeMadZ(a: Allocator, values: []const f64, threshold: f64) !RobustStats {
    if (values.len == 0) return .{};
    const scratch = try a.alloc(f64, values.len);
    defer a.free(scratch);
    @memcpy(scratch, values);
    const med = sortedMedian(scratch);
    for (values, 0..) |v, i| scratch[i] = @abs(v - med);
    const mad = sortedMedian(scratch);

    var max_z: f64 = 0.0;
    var worst_idx: u64 = 0;
    var outliers: u64 = 0;
    for (values, 0..) |v, i| {
        const diff = @abs(v - med);
        const z: f64 = if (mad > 0.0)
            mad_scale * diff / mad
        else if (diff > zero_mad_eps)
            9999.0
        else
            0.0;
        if (z > max_z) {
            max_z = z;
            worst_idx = @intCast(i);
        }
        if (z > threshold) outliers += 1;
    }
    return .{ .median = med, .mad = mad, .max_z = max_z, .worst_idx = worst_idx, .outliers = outliers };
}

/// Streams a 2D weight matrix row-by-row using O(cols) scratch RAM with checked extent arithmetic.
pub fn auditMatrixStreaming(a: Allocator, io: std.Io, file: std.Io.File, spec: MatrixSpec, max_z: f64) !MatrixAudit {
    const elem_bytes: u64 = if (spec.dtype == .f32) 4 else 2;
    const row_bytes_u64 = std.math.mul(u64, spec.cols, elem_bytes) catch return error.MatrixExtentOverflow;
    const row_bytes = std.math.cast(usize, row_bytes_u64) orelse return error.MatrixExtentOverflow;
    const cols_n = std.math.cast(usize, spec.cols) orelse return error.MatrixExtentOverflow;
    const row_n = std.math.cast(usize, spec.rows) orelse return error.MatrixExtentOverflow;
    const total_bytes = std.math.mul(u64, spec.rows, row_bytes_u64) catch return error.MatrixExtentOverflow;
    const end_off = std.math.add(u64, spec.data_offset, total_bytes) catch return error.MatrixExtentOverflow;
    const file_size: u64 = (try file.stat(io)).size;
    if (end_off > file_size) return error.UnexpectedEof;

    const raw = try a.alloc(u8, row_bytes);
    defer a.free(raw);
    var prev = try a.alloc(f32, cols_n);
    defer a.free(prev);
    var curr = try a.alloc(f32, cols_n);
    defer a.free(curr);

    const norms = try a.alloc(f64, row_n);
    defer a.free(norms);
    const cosines = try a.alloc(f64, if (row_n > 1) row_n - 1 else 0);
    defer a.free(cosines);

    var non_finite_rows: u64 = 0;
    var zero_rows: u64 = 0;
    var prev_norm: f64 = 0.0;
    for (0..row_n) |r| {
        const row_off = std.math.mul(u64, @as(u64, r), row_bytes_u64) catch return error.MatrixExtentOverflow;
        const off = std.math.add(u64, spec.data_offset, row_off) catch return error.MatrixExtentOverflow;
        if ((try file.readPositionalAll(io, raw, off)) != row_bytes) return error.UnexpectedEof;
        const dec = decodeRow(spec.dtype, raw, curr);
        if (dec.non_finite) non_finite_rows += 1;
        if (dec.norm == 0.0 and !dec.non_finite) zero_rows += 1;
        norms[r] = dec.norm;
        if (r > 0) cosines[r - 1] = siblingCosine(prev, curr, prev_norm, dec.norm);
        prev_norm = dec.norm;
        const swap = prev;
        prev = curr;
        curr = swap;
    }

    const ns = try computeMadZ(a, norms, max_z);
    const cs = try computeMadZ(a, cosines, max_z);
    const passed = non_finite_rows == 0 and zero_rows == 0 and ns.outliers == 0 and cs.outliers == 0;
    const file_dup = try a.dupe(u8, spec.file_path);
    errdefer a.free(file_dup);
    const tensor_dup = try a.dupe(u8, spec.tensor_name);
    return .{
        .file = file_dup,
        .tensor = tensor_dup,
        .role = spec.role,
        .dtype = spec.dtype,
        .rows = spec.rows,
        .cols = spec.cols,
        .non_finite_rows = non_finite_rows,
        .zero_rows = zero_rows,
        .median_norm = ns.median,
        .mad_norm = ns.mad,
        .max_norm_z = ns.max_z,
        .worst_norm_row = ns.worst_idx,
        .norm_outliers = ns.outliers,
        .median_cos = cs.median,
        .mad_cos = cs.mad,
        .max_cos_z = cs.max_z,
        .worst_cos_row = if (row_n > 1) cs.worst_idx + 1 else 0,
        .cos_outliers = cs.outliers,
        .passed = passed,
    };
}
