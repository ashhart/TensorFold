//! EXLR8 dense matrices stored by row on Metal: 1-16 rows a weight read, each row's sums in one fixed order.

const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

const job = @import("exlr8_job.zig");
pub const DenseJob = job.DenseJob;
pub const capacities = job.capacities;
pub const max_rows = job.max_rows;
const Rows = job.Rows;

/// A buffer view, shared with the trellis kernels so one value binds to either.
pub const Ref = @import("exlr8_projection.zig").Ref;

/// One dispatch's matrices: the weight buffer the jobs' offsets index, the jobs, and their (job, block) groups.
pub const Tables = struct {
    weights: mtl.Buffer,
    jobs: mtl.Buffer,
    groups: mtl.Buffer,
    count: usize,
    /// The first group's byte offset in `groups` (groups index jobs from the start of `jobs`).
    groups_off: usize = 0,
    /// Groups of 8 rows a threadgroup (a row a simdgroup) for 1-4 rows: four times the simdgroups, the same sums.
    narrow: bool = false,
    /// Zero-TG weight-first fast path when every job in the group is FP8_BLOCK, BF16, or FP32.
    fast: bool = false,
    /// Optional 128-output groups for zero-TG NAX prompt path (FP8_BLOCK / BF16 aligned to 32 out, 128 in).
    groups128: ?mtl.Buffer = null,
    count128: usize = 0,
    groups128_off: usize = 0,
    /// Single- or contiguous multi-job metadata for 120-TFLOPS Metal 4 matmul2d path (m4_outs > 0 when eligible).
    m4_allowed: bool = false,
    m4_job: u32 = 0,
    m4_njobs: u32 = 0,
    m4_outs: u32 = 0,
    m4_ins: u32 = 0,
    m4_i8: bool = false,
    m4_sub_outs: [4]u32 = .{ 0, 0, 0, 0 },
    m4_sub_ycol: [4]u32 = .{ 0, 0, 0, 0 },
    m4_sub_fmt: [4]u8 = .{ 0, 0, 0, 0 },
};

/// The rows a narrow dispatch takes at most.
pub const narrow_rows = 16;

pub const Pipelines = struct {
    project: [capacities.len]mtl.Pipeline,
    narrow: [capacities.len]mtl.Pipeline,
    fast: [4]mtl.Pipeline,
    fast_narrow: [4]mtl.Pipeline,
    fast_narrow8: [2]mtl.Pipeline,
    decode: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.core_exlr8_dense, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var project: [capacities.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (project[0..made]) |q| q.deinit();
        for (capacities, &project) |r, *q| {
            var name: [32]u8 = undefined;
            q.* = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&name, "tf_exlr8_dense_{d}", .{r}), false);
            made += 1;
            if (q.simdWidth() != 32 or q.maxThreads() < 256) return error.UnsupportedExlr8Pipeline;
        }
        var narrow: [capacities.len]mtl.Pipeline = undefined;
        for (capacities, &narrow) |r, *q| {
            var name: [40]u8 = undefined;
            q.* = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&name, "tf_exlr8_dense_narrow_{d}", .{r}), false);
        }
        var fast: [4]mtl.Pipeline = undefined;
        var fast_narrow: [4]mtl.Pipeline = undefined;
        for (capacities[0..4], 0..) |r, idx| {
            var name: [40]u8 = undefined;
            fast[idx] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&name, "tf_exlr8_dense_fast_{d}", .{r}), false);
            fast_narrow[idx] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&name, "tf_exlr8_dense_fast_narrow_{d}", .{r}), false);
        }
        const fast_narrow8: [2]mtl.Pipeline = .{
            try mtl.Pipeline.init(device, lib, "tf_exlr8_dense_fast_narrow8_4", false),
            try mtl.Pipeline.init(device, lib, "tf_exlr8_dense_fast_narrow8_8", false),
        };
        const decode = try mtl.Pipeline.init(device, lib, "tf_exlr8_dense_decode", false);
        return .{ .project = project, .narrow = narrow, .fast = fast, .fast_narrow = fast_narrow, .fast_narrow8 = fast_narrow8, .decode = decode };
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.project) |q| q.deinit();
        for (p.narrow) |q| q.deinit();
        for (p.fast) |q| q.deinit();
        for (p.fast_narrow) |q| q.deinit();
        for (p.fast_narrow8) |q| q.deinit();
        p.decode.deinit();
    }
};

fn fits(r: Ref, bytes: usize) !void {
    if (r.off > r.buf.length() or bytes > r.buf.length() - r.off) return error.Exlr8ViewTooSmall;
}

fn dispatchFastSlice(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, t: Tables, y: Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool) void {
    const cap = job.capacity(rows);
    const use_n4 = t.narrow and cap >= 2 and t.count > 64;
    const pipe = if (!t.narrow)
        p.fast[cap]
    else if (use_n4)
        p.fast_narrow[cap]
    else if (cap >= 2)
        p.fast_narrow8[cap - 2]
    else
        p.fast_narrow[cap];
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(.{ .width = t.count }, .{ .width = if (use_n4) 128 else 256 });
}

/// Every job's rows of x (fp32, x_stride apart) through its matrix into y (y_stride apart, f32 or bf16).
pub fn encodeProject(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, t: Tables, y: Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool) !void {
    if (rows == 0 or rows > max_rows) return error.InvalidExlr8Rows;
    if (t.count == 0 or t.groups.length() < t.groups_off + t.count * 8) return error.InvalidExlr8Jobs;
    try fits(x, ((rows - 1) * x_stride + 128) * 4);
    try fits(y, ((rows - 1) * y_stride + 32) * @as(usize, if (y_f32) 4 else 2));
    if (t.narrow and rows > narrow_rows) return error.InvalidExlr8Rows;
    if (t.fast) {
        if (rows <= 8) {
            dispatchFastSlice(p, e, x, t, y, rows, x_stride, y_stride, y_f32);
        } else {
            // Split 9..16 rows into two concurrent zero-TG slices (zero spill, zero barrier!).
            const elem_sz: usize = if (y_f32) 4 else 2;
            dispatchFastSlice(p, e, x, t, y, 8, x_stride, y_stride, y_f32);
            const x2: Ref = .{ .buf = x.buf, .off = x.off + 8 * x_stride * 4 };
            const y2: Ref = .{ .buf = y.buf, .off = y.off + 8 * y_stride * elem_sz };
            dispatchFastSlice(p, e, x2, t, y2, rows - 8, x_stride, y_stride, y_f32);
        }
        return;
    }
    e.setPipeline(if (t.narrow) p.narrow[job.capacity(rows)] else p.project[job.capacity(rows)]);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(.{ .width = t.count }, .{ .width = 256 });
}

/// The first job's weights as fp32 rows (outs x ins), as the kernels decode them, for checks against a reference.
pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, weights: mtl.Buffer, jobs: Ref, j: DenseJob, out: Ref) !void {
    if (j.ins == 0 or j.outs == 0) return error.InvalidExlr8Jobs;
    try fits(out, @as(usize, j.outs) * j.ins * 4);
    e.setPipeline(p.decode);
    e.setBuffer(weights, 0, 0);
    e.setBuffer(jobs.buf, jobs.off, 1);
    e.setBuffer(out.buf, out.off, 2);
    e.dispatchGroups(.{ .width = (j.ins + 127) / 128, .height = j.outs }, .{ .width = 32 });
}

test {
    _ = job;
}
