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
    /// Groups of 16 rows a threadgroup (2 rows a simdgroup) for 1 row: higher memory bandwidth on wide matrices.
    q2: bool = false,
};

const pick = @import("exlr8_decode_pick.zig");

/// The opt-in decode kernels (TF_GLM_DSA_FAST_DECODE=1), compiled only into a library built with `pick.define`.
pub const Fast = struct {
    q2_1: mtl.Pipeline,
    tg2_2: mtl.Pipeline,
    tg2_3: mtl.Pipeline,
    tg2_4: mtl.Pipeline,
    tg2_5: mtl.Pipeline,
    tg2_6: mtl.Pipeline,
    tg2_q2_4: mtl.Pipeline,
    tg2_q2_5: mtl.Pipeline,
    tg2_q2_6: mtl.Pipeline,
    pack_bf16_1: mtl.Pipeline,
    pack_bf16_2: mtl.Pipeline,
    pack_bf16_3: mtl.Pipeline,
    pack_bf16_4: mtl.Pipeline,
    pack_bf16_5: mtl.Pipeline,
    pack_bf16_6: mtl.Pipeline,

    fn load(device: mtl.Device, lib: mtl.Library) !Fast {
        var f: Fast = undefined;
        inline for (@typeInfo(Fast).@"struct".fields) |field| {
            const name = comptime if (std.mem.eql(u8, field.name, "pack_bf16_1")) "tf_exlr8_dense_1_pack_bf16" else "tf_exlr8_dense_" ++ field.name;
            @field(f, field.name) = try mtl.Pipeline.init(device, lib, name, false);
        }
        return f;
    }

    fn deinit(f: *const Fast) void {
        inline for (@typeInfo(Fast).@"struct".fields) |field| @field(f, field.name).deinit();
    }
};

pub const Pipelines = struct {
    project: [capacities.len]mtl.Pipeline,
    /// Main's narrow kernels, a row a simdgroup, for 1, 2 and 4 rows.
    narrow: [3]mtl.Pipeline,
    fast: ?Fast = null,
    decode: mtl.Pipeline,

    /// `fast`: also compile and take the opt-in decode kernels; otherwise the library is main's source alone.
    pub fn load(device: mtl.Device, fast: bool) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const src = if (fast) pick.define ++ sources.core_exlr8_dense else sources.core_exlr8_dense;
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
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
        var narrow: [3]mtl.Pipeline = undefined;
        for (capacities[0..3], &narrow) |r, *q| {
            var name: [40]u8 = undefined;
            q.* = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&name, "tf_exlr8_dense_narrow_{d}", .{r}), false);
        }
        const decode = try mtl.Pipeline.init(device, lib, "tf_exlr8_dense_decode", false);
        return .{ .project = project, .narrow = narrow, .fast = if (fast) try Fast.load(device, lib) else null, .decode = decode };
    }

    /// The rows a narrow table serves: main's 1-4, or 1-6 with the fast decode kernels.
    pub fn narrowRows(p: *const Pipelines) usize {
        return pick.narrowRows(p.fast != null);
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.project) |q| q.deinit();
        for (p.narrow) |q| q.deinit();
        if (p.fast) |*f| f.deinit();
        p.decode.deinit();
    }
};

fn fits(r: Ref, bytes: usize) !void {
    if (r.off > r.buf.length() or bytes > r.buf.length() - r.off) return error.Exlr8ViewTooSmall;
}

/// Every job's rows of x (fp32, x_stride apart) through its matrix into y (y_stride apart, f32 or bf16).
pub fn encodeProject(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, t: Tables, y: Ref, rows: usize, x_stride: usize, y_stride: usize, y_f32: bool) !void {
    if (rows == 0 or rows > max_rows) return error.InvalidExlr8Rows;
    if (t.count == 0 or t.groups.length() < t.groups_off + t.count * 8) return error.InvalidExlr8Jobs;
    try fits(x, ((rows - 1) * x_stride + 128) * 4);
    try fits(y, ((rows - 1) * y_stride + 32) * @as(usize, if (y_f32) 4 else 2));
    if (t.narrow and rows > p.narrowRows()) return error.InvalidExlr8Rows;
    if (t.q2 and p.fast == null) return error.FastDecodeNotCompiled;
    const kind = pick.dense(p.fast != null, t.narrow, t.q2, rows);
    const pipe = switch (kind) {
        .project => p.project[job.capacity(rows)],
        .narrow => p.narrow[job.capacity(rows)],
        .q2_1 => p.fast.?.q2_1,
        .tg2 => switch (rows) {
            2 => p.fast.?.tg2_2,
            3 => p.fast.?.tg2_3,
            4 => p.fast.?.tg2_4,
            5 => p.fast.?.tg2_5,
            else => p.fast.?.tg2_6,
        },
        .tg2_q2 => switch (rows) {
            4 => p.fast.?.tg2_q2_4,
            5 => p.fast.?.tg2_q2_5,
            else => p.fast.?.tg2_q2_6,
        },
    };
    const grid_w: usize = if (kind == .q2_1) t.count * 2 else t.count;
    const th: usize = if (kind == .q2_1) 64 else 256;
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(.{ .width = grid_w }, .{ .width = th });
}

/// R=1..6 FP8_BLOCK projection with direct peer BF16 pack into `send_base` (skips mesh_pack_bf16 + barrier).
pub fn encodeProjectPackBf16(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, t: Tables, y: Ref, rows: usize, x_stride: usize, y_stride: usize, pack_info: [4]u32, send_base: Ref) !void {
    const f = p.fast orelse return error.FastDecodeNotCompiled;
    if (rows == 0 or rows > p.narrowRows()) return error.InvalidExlr8Rows;
    if (t.count == 0 or t.groups.length() < t.groups_off + t.count * 8) return error.InvalidExlr8Jobs;
    try fits(x, ((rows - 1) * x_stride + 128) * 4);
    try fits(y, ((rows - 1) * y_stride + 32) * 4);
    const pipe = switch (rows) {
        1 => f.pack_bf16_1,
        2 => f.pack_bf16_2,
        3 => f.pack_bf16_3,
        4 => f.pack_bf16_4,
        5 => f.pack_bf16_5,
        else => f.pack_bf16_6,
    };
    const grid_w: usize = t.count;
    const th: usize = if (rows == 1) 128 else 256;
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(Rows{ .rows = @intCast(rows), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = 1 }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.setValue(pack_info, 6);
    e.setBuffer(send_base.buf, send_base.off, 7);
    e.dispatchGroups(.{ .width = grid_w }, .{ .width = th });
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
