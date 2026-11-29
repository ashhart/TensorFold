//! Native checkpoint tensor shape checks, rank row views, and borrowed row-kernel weights.
const std = @import("std");
const cp = @import("core").checkpoint_metal;
const cfg = @import("config.zig");
const projection = @import("projection.zig");
const row_gpu = @import("core").row_projection;
const Tensor = cp.Tensor;

/// Rows `[span.from, end)` of `t`: rows are contiguous, so the same buffer at a later offset and a shorter shape.
pub fn rowView(t: Tensor, span: cfg.Span) !Tensor {
    if (span.len == 0) return t;
    if (span.from == 0 and span.len == t.shape[0]) return t;
    if (span.end() > t.shape[0]) return error.BadNativeTensor;
    var row: usize = 1;
    for (t.shape[1..t.rank]) |d| row *= d;
    const elem = t.dtype.size();
    const at = span.from * row * elem;
    if (at % elem != 0) return error.BadNativeTensor;
    var view = t;
    view.offset = t.offset + at;
    view.bytes = row * span.len * elem;
    view.shape[0] = span.len;
    return view;
}

pub fn checked(t: Tensor, dtype: cp.DType, shape: []const usize) !Tensor {
    if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) return error.BadNativeTensor;
    return t;
}

/// A_log as stored: bf16, or f32 (mlx-vlm and mlx_lm conversions); the GDN kernels read either through weight_flags.
pub fn decayLog(t: Tensor, shape: []const usize) !Tensor {
    return checked(t, if (t.dtype == .f32) .f32 else .bf16, shape);
}

/// A borrowed quantized tensor as the row kernels' matrix.
pub fn weightsOf(t: projection.Triple, n: usize, k: usize) row_gpu.Weights {
    return .{ .w = t.weight.buffer, .w_off = t.weight.offset, .scales = t.scales.buffer, .s_off = t.scales.offset, .biases = t.biases.buffer, .b_off = t.biases.offset, .n = n, .k = k, .group = t.group, .bits = t.bits };
}
