//! Native checkpoint tensor shape checks, rank row views, and borrowed row-kernel weights.
const std = @import("std");
const cp = @import("core").checkpoint_metal;
const cfg = @import("config.zig");
const projection = @import("projection.zig");
const mtl = @import("metal");
const lane = @import("core").lane_projection;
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

/// Mixed stacks keep their members in reg order: quantRuns takes them a row a launch on the lane kernels.
pub fn plainOne(p: *projection.Linear) void {
    if (p.runs.len == 0 and p.raw == null and p.bits == 4 and p.group == 64 and p.n % 32 == 0) p.plain = true;
}

/// Tensor-unit projections leave load in lane_projection.reg_layout, the order quant_gpu's reg kernel reads.
pub fn laneOrder(a: std.mem.Allocator, device: mtl.Device, layers: anytype, head: projection.Linear) !void {
    var jobs: std.ArrayList(lane.Order) = .empty;
    defer jobs.deinit(a);
    for (layers) |l| {
        const list = switch (l.mixer) {
            .linear => |g| [_]projection.Linear{ g.qkv, g.zba, g.out, l.gu, l.down },
            .attention => |t| [_]projection.Linear{ t.q, t.kv, t.out, l.gu, l.down },
        };
        for (list) |p| try regJobs(a, &jobs, p);
    }
    try regJobs(a, &jobs, head);
    if (jobs.items.len > 0) try lane.regOrder(device, jobs.items);
}

/// Packed 4/5/6-bit g64 matrices use reg order; byte codes keep their layout; 8-bit was prepared earlier.
pub fn regJobs(a: std.mem.Allocator, jobs: *std.ArrayList(lane.Order), p: projection.Linear) std.mem.Allocator.Error!void {
    for (p.runs) |r| try regJobs(a, jobs, r.linear);
    if (p.tfq3 != null or p.bf16 != null) return;
    const reg_bits = p.bits == 4 or p.bits == 5 or p.bits == 6;
    if (p.runs.len == 0 and !p.bytes and !p.plain and reg_bits and p.group == 64 and p.n % 32 == 0) try jobs.append(a, .{ .w = .{ .buf = p.words.buffer, .off = p.words.offset }, .n = p.n, .k = p.k, .bits = p.bits });
}
