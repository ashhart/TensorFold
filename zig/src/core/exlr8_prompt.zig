//! EXLR8 prompt rows on the tensor units: trellis jobs (tiles decoded once for 32 rows) and dense matrices, bf16 rows.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("frags.zig");
const op = @import("exlr8_projection.zig");
const job = @import("exlr8_job.zig");
const dg = @import("exlr8_dense_gpu.zig");

/// The rows one job takes at most (its member list's length).
pub const job_rows = 32;

pub const M4DenseArgs = extern struct {
    rows: u32,
    outs: u32,
    ins: u32,
    x_stride: u32,
    y_stride: u32,
    y_col: u32,
    y_f32: u32,
    job_idx: u32,
};

pub const Pipelines = struct {
    prompt: mtl.Pipeline,
    dense: mtl.Pipeline,
    dense64: mtl.Pipeline,
    dense_nax: mtl.Pipeline,
    cast_bf16: mtl.Pipeline,
    dequant_bf16: mtl.Pipeline,
    matmul2d_bf16: mtl.Pipeline,
    cast_i8: mtl.Pipeline,
    cast_bf16_i8: mtl.Pipeline,
    dequant_i8: mtl.Pipeline,
    dequant_row_i8: mtl.Pipeline,
    matmul2d_i8: mtl.Pipeline,
    has_nax: bool,

    fn library(gpa: std.mem.Allocator, device: mtl.Device, parts: []const []const u8) !mtl.Library {
        const joined = try std.mem.concat(gpa, u8, parts);
        defer gpa.free(joined);
        const text = try frags.source(device, gpa, joined);
        defer gpa.free(text);
        return mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    }

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lt = try library(gpa, device, &.{ sources.core_exlr8_projection, sources.core_exlr8_prompt });
        defer lt.deinit();
        const ld = try library(gpa, device, &.{ sources.core_exlr8_dense, sources.core_exlr8_dense_prompt });
        defer ld.deinit();
        const p = try mtl.Pipeline.init(device, lt, "tf_exlr8_prompt", false);
        const d = try mtl.Pipeline.init(device, ld, "tf_exlr8_dense_prompt", false);
        const d64 = try mtl.Pipeline.init(device, ld, "tf_exlr8_dense_prompt_64", false);
        const dn = try mtl.Pipeline.init(device, ld, "tf_exlr8_dense_prompt_nax", false);
        const cb = try mtl.Pipeline.init(device, ld, "tf_exlr8_cast_f32_bf16", false);
        const db = try mtl.Pipeline.init(device, ld, "tf_exlr8_dequant_bf16", false);
        const mm = try mtl.Pipeline.init(device, ld, "tf_exlr8_matmul2d_bf16", false);
        const ci8 = try mtl.Pipeline.init(device, ld, "tf_exlr8_cast_f32_i8", false);
        const cbi8 = try mtl.Pipeline.init(device, ld, "tf_exlr8_cast_bf16_i8", false);
        const di8 = try mtl.Pipeline.init(device, ld, "tf_exlr8_dequant_i8", false);
        const dri8 = try mtl.Pipeline.init(device, ld, "tf_exlr8_dequant_row_i8", false);
        const mmi8 = try mtl.Pipeline.init(device, ld, "tf_exlr8_matmul2d_i8", false);
        if (p.simdWidth() != 32 or p.maxThreads() < 256 or d.maxThreads() < 64 or d64.maxThreads() < 128 or dn.maxThreads() < 256) return error.UnsupportedExlr8Pipeline;
        return .{ .prompt = p, .dense = d, .dense64 = d64, .dense_nax = dn, .cast_bf16 = cb, .dequant_bf16 = db, .matmul2d_bf16 = mm, .cast_i8 = ci8, .cast_bf16_i8 = cbi8, .dequant_i8 = di8, .dequant_row_i8 = dri8, .matmul2d_i8 = mmi8, .has_nax = device.tensorUnits() };
    }

    pub fn deinit(p: *Pipelines) void {
        p.prompt.deinit();
        p.dense.deinit();
        p.dense64.deinit();
        p.dense_nax.deinit();
        p.cast_bf16.deinit();
        p.dequant_bf16.deinit();
        p.matmul2d_bf16.deinit();
        p.cast_i8.deinit();
        p.cast_bf16_i8.deinit();
        p.dequant_i8.deinit();
        p.dequant_row_i8.deinit();
        p.matmul2d_i8.deinit();
    }
};

/// Row tiles a window of `rows` takes.
pub fn tiles(rows: usize) usize {
    return (rows + job_rows - 1) / job_rows;
}

fn bind(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool, members: ?op.Ref) void {
    e.setPipeline(p.prompt);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.bases, 0, 2);
    e.setBuffer(t.halves, 0, 3);
    e.setBuffer(t.signs, 0, 4);
    e.setBuffer(t.jobs, t.jobs_off, 5);
    e.setValue(job.Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 6);
    e.setBuffer(y.buf, y.off, 7);
    const m = members orelse op.Ref{ .buf = t.jobs };
    e.setBuffer(m.buf, m.off, 8);
}

/// `t.count` jobs over member rows (32 a job), or over the window's `rows` 32 at a time without members, x into y.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool, members: ?op.Ref) !void {
    if (t.count == 0 or rows == 0 or t.jobs.length() < t.jobs_off + t.count * @sizeOf(job.Job)) return error.InvalidExlr8Jobs;
    bind(p, e, x, t, y, rows, x_stride, y_stride, y_f32, members);
    e.dispatchGroups(.{ .width = t.count, .height = if (members == null) tiles(rows) else 1 }, .{ .width = 256 });
}

/// `encode` over member jobs with the job count read on the GPU (three u32 at `args`).
pub fn encodeIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: op.Tables, y: op.Ref, x_stride: usize, y_stride: usize, y_f32: bool, members: op.Ref, args: op.Ref) void {
    bind(p, e, x, t, y, job_rows, x_stride, y_stride, y_f32, members);
    e.dispatchIndirect(args.buf, args.off, .{ .width = 256 });
}

/// Row-stored matrices (any format but fp32) over the window's `rows` on NAX tensor units.
pub fn encodeDense(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: dg.Tables, y: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool) !void {
    if (rows == 0 or t.count == 0) return error.InvalidExlr8Rows;
    if (t.m4_allowed and p.has_nax and rows > 16 and t.count128 > 0) {
        if (t.groups128) |g128| {
            e.setPipeline(p.dense_nax);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(t.weights, 0, 1);
            e.setBuffer(t.jobs, 0, 2);
            e.setBuffer(g128, t.groups128_off, 3);
            e.setValue(job.Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
            e.setBuffer(y.buf, y.off, 5);
            e.dispatchGroups(.{ .width = t.count128, .height = (rows + 63) / 64 }, .{ .width = 256 });
            return;
        }
    }
    const use64 = t.m4_allowed and rows > job_rows;
    e.setPipeline(if (use64) p.dense64 else p.dense);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(job.Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    if (use64) {
        e.dispatchGroups(.{ .width = t.count, .height = (rows + 63) / 64 }, .{ .width = 128 });
    } else {
        e.dispatchGroups(.{ .width = t.count, .height = tiles(rows) }, .{ .width = 64 });
    }
}

pub fn m4Ready(p: *const Pipelines, t: dg.Tables, x_bf16: op.Ref, w_bf16: op.Ref, rows: usize) bool {
    if (!t.m4_allowed or !p.has_nax or rows < 128 or t.m4_outs == 0 or t.m4_ins == 0 or t.m4_njobs == 0) return false;
    const w_bytes = @as(usize, t.m4_outs) * @as(usize, t.m4_ins) * 2;
    const x_bytes = rows * @as(usize, t.m4_ins) * 2;
    return w_bf16.off + w_bytes <= w_bf16.buf.length() and x_bf16.off + x_bytes <= x_bf16.buf.length();
}

/// Cast X -> bf16 only (when W was already dequanted concurrently with an earlier pass).
pub fn encodeDenseM4CastX(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: dg.Tables, x_bf16: op.Ref, rows: usize, x_stride: usize) void {
    std.debug.assert(t.m4_allowed);
    const args: M4DenseArgs = .{
        .rows = @intCast(rows),
        .outs = t.m4_outs,
        .ins = t.m4_ins,
        .x_stride = @intCast(x_stride),
        .y_stride = 0,
        .y_col = 0,
        .y_f32 = 1,
        .job_idx = t.m4_job,
    };
    e.setPipeline(p.cast_bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.jobs, 0, 1);
    e.setBuffer(x_bf16.buf, x_bf16.off, 2);
    e.setValue(args, 3);
    e.dispatchGroups(.{ .width = (t.m4_ins + 127) / 128, .height = (rows + 7) / 8 }, .{ .width = 256 });
}

/// Phase 1 of Metal 4 dense prefill: cast X -> bf16 (if `cast_x`) and dequantize W (1..4 contiguous jobs) -> bf16.
pub fn encodeDenseM4Prep(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: dg.Tables, x_bf16: op.Ref, w_bf16: op.Ref, rows: usize, x_stride: usize, cast_x: bool) void {
    std.debug.assert(t.m4_allowed);
    if (cast_x) encodeDenseM4CastX(p, e, x, t, x_bf16, rows, x_stride);
    var args: M4DenseArgs = .{
        .rows = @intCast(rows),
        .outs = t.m4_outs,
        .ins = t.m4_ins,
        .x_stride = @intCast(x_stride),
        .y_stride = 0,
        .y_col = 0,
        .y_f32 = 1,
        .job_idx = t.m4_job,
    };
    e.setPipeline(p.dequant_bf16);
    e.setBuffer(t.weights, 0, 0);
    e.setBuffer(t.jobs, 0, 1);
    for (0..t.m4_njobs) |ji| {
        args.job_idx = t.m4_job + @as(u32, @intCast(ji));
        const off = w_bf16.off + @as(usize, t.m4_sub_ycol[ji]) * @as(usize, t.m4_ins) * 2;
        e.setBuffer(w_bf16.buf, off, 2);
        e.setValue(args, 3);
        e.dispatchGroups(.{ .width = (t.m4_ins + 127) / 128, .height = (t.m4_sub_outs[ji] + 7) / 8 }, .{ .width = 256 });
    }
}

/// Phase 2 of Metal 4 dense prefill: 120-TFLOPS matmul2d from pre-cast `x_bf16` and pre-dequanted `w_bf16`.
pub fn encodeDenseM4Run(p: *const Pipelines, e: mtl.ComputeEncoder, t: dg.Tables, x_bf16: op.Ref, w_bf16: op.Ref, y: op.Ref, rows: usize, y_stride: usize, y_f32: bool) void {
    std.debug.assert(t.m4_allowed);
    const args: M4DenseArgs = .{
        .rows = @intCast(rows),
        .outs = t.m4_outs,
        .ins = t.m4_ins,
        .x_stride = 0,
        .y_stride = @intCast(y_stride),
        .y_col = 0,
        .y_f32 = @intFromBool(y_f32),
        .job_idx = t.m4_job,
    };
    e.setPipeline(p.matmul2d_bf16);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(w_bf16.buf, w_bf16.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(args, 3);
    e.dispatchGroups(.{ .width = (t.m4_outs + 127) / 128, .height = (rows + 127) / 128 }, .{ .width = 256 });
}

pub fn m4I8Ready(p: *const Pipelines, t: dg.Tables, x_q: op.Ref, w_q: op.Ref, rows: usize) bool {
    if (!t.m4_allowed or !p.has_nax or !t.m4_i8 or rows < 256 or t.m4_outs == 0 or t.m4_ins == 0 or t.m4_njobs == 0) return false;
    const w_bytes = ((@as(usize, t.m4_outs) * @as(usize, t.m4_ins) + 255) & ~@as(usize, 255)) + @as(usize, t.m4_outs) * 4;
    const x_bytes = ((rows * @as(usize, t.m4_ins) + 255) & ~@as(usize, 255)) + rows * 4;
    return w_q.off + w_bytes <= w_q.buf.length() and x_q.off + x_bytes <= x_q.buf.length();
}

pub fn encodeDenseM4I8CastX(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: dg.Tables, x_q: op.Ref, rows: usize, x_stride: usize, x_is_bf16: bool) void {
    std.debug.assert(t.m4_allowed);
    const args: M4DenseArgs = .{
        .rows = @intCast(rows),
        .outs = t.m4_outs,
        .ins = t.m4_ins,
        .x_stride = @intCast(x_stride),
        .y_stride = 0,
        .y_col = 0,
        .y_f32 = 1,
        .job_idx = t.m4_job,
    };
    e.setPipeline(if (x_is_bf16) p.cast_bf16_i8 else p.cast_i8);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.jobs, 0, 1);
    e.setBuffer(x_q.buf, x_q.off, 2);
    e.setValue(args, 3);
    e.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
}

pub fn encodeDenseM4I8Prep(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: dg.Tables, x_q: op.Ref, w_q: op.Ref, rows: usize, x_stride: usize, cast_x: bool) void {
    std.debug.assert(t.m4_allowed);
    if (cast_x) encodeDenseM4I8CastX(p, e, x, t, x_q, rows, x_stride, false);
    var args: M4DenseArgs = .{
        .rows = @intCast(rows),
        .outs = t.m4_outs,
        .ins = t.m4_ins,
        .x_stride = @intCast(x_stride),
        .y_stride = 0,
        .y_col = 0,
        .y_f32 = 1,
        .job_idx = t.m4_job,
    };
    for (0..t.m4_njobs) |ji| {
        args.job_idx = t.m4_job + @as(u32, @intCast(ji));
        args.y_col = t.m4_sub_ycol[ji];
        if (t.m4_sub_fmt[ji] == 4) {
            e.setPipeline(p.dequant_i8);
            e.setBuffer(t.weights, 0, 0);
            e.setBuffer(t.jobs, 0, 1);
            e.setBuffer(w_q.buf, w_q.off, 2);
            e.setValue(args, 3);
            e.dispatchGroups(.{ .width = (t.m4_ins + 127) / 128, .height = (t.m4_sub_outs[ji] + 7) / 8 }, .{ .width = 256 });
        } else {
            e.setPipeline(p.dequant_row_i8);
            e.setBuffer(t.weights, 0, 0);
            e.setBuffer(t.jobs, 0, 1);
            e.setBuffer(w_q.buf, w_q.off, 2);
            e.setValue(args, 3);
            e.dispatchGroups(.{ .width = 1, .height = t.m4_sub_outs[ji] }, .{ .width = 256 });
        }
    }
}

pub fn encodeDenseM4I8Run(p: *const Pipelines, e: mtl.ComputeEncoder, t: dg.Tables, x_q: op.Ref, w_q: op.Ref, y: op.Ref, rows: usize, y_stride: usize, y_f32: bool) void {
    std.debug.assert(t.m4_allowed);
    const args: M4DenseArgs = .{
        .rows = @intCast(rows),
        .outs = t.m4_outs,
        .ins = t.m4_ins,
        .x_stride = 0,
        .y_stride = @intCast(y_stride),
        .y_col = 0,
        .y_f32 = @intFromBool(y_f32),
        .job_idx = t.m4_job,
    };
    e.setPipeline(p.matmul2d_i8);
    e.setBuffer(x_q.buf, x_q.off, 0);
    e.setBuffer(w_q.buf, w_q.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(args, 3);
    e.dispatchGroups(.{ .width = (t.m4_outs + 127) / 128, .height = (rows + 127) / 128 }, .{ .width = 256 });
}

/// 240-TOPS INT8 (for FP8_BLOCK) or 120-TFLOPS BF16 Metal 4 matmul2d dense prefill.
pub fn encodeDenseM4(p: *const Pipelines, e: mtl.ComputeEncoder, x: op.Ref, t: dg.Tables, y: op.Ref, x_bf16: op.Ref, w_bf16: op.Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool) !void {
    if (rows == 0 or t.count == 0) return error.InvalidExlr8Rows;
    if (m4I8Ready(p, t, x_bf16, w_bf16, rows)) {
        encodeDenseM4I8Prep(p, e, x, t, x_bf16, w_bf16, rows, x_stride, true);
        e.barrier();
        encodeDenseM4I8Run(p, e, t, x_bf16, w_bf16, y, rows, y_stride, y_f32);
        return;
    }
    if (!m4Ready(p, t, x_bf16, w_bf16, rows)) {
        return encodeDense(p, e, x, t, y, rows, x_stride, y_stride, y_f32);
    }
    encodeDenseM4Prep(p, e, x, t, x_bf16, w_bf16, rows, x_stride, true);
    e.barrier();
    encodeDenseM4Run(p, e, t, x_bf16, w_bf16, y, rows, y_stride, y_f32);
}
