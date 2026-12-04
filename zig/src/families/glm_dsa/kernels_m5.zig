//! M5 NAX Metal EXL3 routed-expert and dense projection encoders for GLM-5.3.
const std = @import("std");
const mtl = @import("metal");

pub const Ref = @import("../../core/exlr8_projection.zig").Ref;

pub const Exl3GroupArgs = extern struct { pairs: u32, cap: u32, experts: u32, gu_tiles: u32, down_tiles: u32, pad: u32 = 0 };
pub const Exl3RotArgs = extern struct { k: u32, pairs: u32, topk: u32, pad: u32 = 0 };
pub const Exl3MatmulArgs = extern struct { k: u32, n: u32, cap: u32, experts: u32 };
pub const Exl3SwigluArgs = extern struct { inter: u32, pairs: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const Exl3CombineArgs = extern struct { hidden: u32, rows: u32, topk: u32, pad: u32 = 0 };

pub const exl3_meta_active_off: usize = 8 * 4;
pub const exl3_meta_down_arg_off: usize = 4 * 4;

fn bind(e: mtl.ComputeEncoder, i: usize, r: Ref) void {
    e.setBuffer(r.buf, r.off, i);
}

pub fn exl3Group256(p: anytype, e: mtl.ComputeEncoder, ids: Ref, counts: Ref, members: Ref, meta: Ref, a: Exl3GroupArgs) void {
    e.setPipeline(p.exl3_group_256.?);
    inline for (.{ ids, counts, members, meta }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 4);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
}

pub fn exl3GroupPrompt(p: anytype, e: mtl.ComputeEncoder, ids: Ref, counts: Ref, members: Ref, meta: Ref, a: Exl3GroupArgs) void {
    e.setPipeline(p.exl3_group_prompt.?);
    inline for (.{ ids, counts, members, meta }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 4);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
}

pub fn exl3RotateInGu(p: anytype, e: mtl.ComputeEncoder, x: Ref, ids: Ref, desc_g: Ref, desc_u: Ref, rot_g: Ref, rot_u: Ref, a: Exl3RotArgs) void {
    e.setPipeline(p.exl3_rot_gu.?);
    inline for (.{ x, ids, desc_g, desc_u, rot_g, rot_u }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 6);
    e.dispatchGroups(.{ .width = a.k / 128, .height = a.pairs, .depth = 2 }, .{ .width = 32 });
}

fn exl3SkMode(rows: u32) u32 {
    _ = rows;
    if (@import("sys").c.getenv("GLM_EXL3_SK")) |v| {
        return std.fmt.parseInt(u32, std.mem.span(v), 10) catch 8;
    }
    return 8;
}

pub fn exl3MatmulGu2M5(p: anytype, e: mtl.ComputeEncoder, rot_g: Ref, rot_u: Ref, desc_g: Ref, desc_u: Ref, counts: Ref, members: Ref, meta: mtl.Buffer, sums_g: Ref, sums_u: Ref, a: Exl3MatmulArgs, rows: u32) void {
    const sk = exl3SkMode(rows);
    const pipe = if (sk == 1) p.exl3_gu2_m5_sk1.? else if (sk == 4) p.exl3_gu2_m5_sk4.? else p.exl3_gu2_m5.?;
    const threads: usize = if (sk == 1) 32 else if (sk == 4) 128 else 256;
    e.setPipeline(pipe);
    inline for (.{ rot_g, rot_u, desc_g, desc_u, counts, members }, 0..) |r, i| bind(e, i, r);
    e.setBuffer(meta, exl3_meta_active_off, 6);
    bind(e, 7, sums_g);
    bind(e, 8, sums_u);
    e.setValue(a, 9);
    e.dispatchIndirect(meta, 0, .{ .width = threads });
}

pub fn exl3SwigluRot(p: anytype, e: mtl.ComputeEncoder, sums_g: Ref, sums_u: Ref, desc_g: Ref, desc_u: Ref, desc_d: Ref, ids: Ref, rot_d: Ref, a: Exl3SwigluArgs) void {
    e.setPipeline(p.exl3_swiglu_rot.?);
    inline for (.{ sums_g, sums_u, desc_g, desc_u, desc_d, ids, rot_d }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 7);
    e.dispatchGroups(.{ .width = a.inter / 128, .height = a.pairs }, .{ .width = 64 });
}

pub fn exl3MatmulDownM5(p: anytype, e: mtl.ComputeEncoder, rot_d: Ref, desc_d: Ref, counts: Ref, members: Ref, meta: mtl.Buffer, sums_d: Ref, a: Exl3MatmulArgs, rows: u32) void {
    const sk = exl3SkMode(rows);
    const pipe = if (sk == 1) p.exl3_down_m5_sk1.? else if (sk == 4) p.exl3_down_m5_sk4.? else p.exl3_down_m5.?;
    const threads: usize = if (sk == 1) 32 else if (sk == 4) 128 else 256;
    e.setPipeline(pipe);
    inline for (.{ rot_d, desc_d, counts, members }, 0..) |r, i| bind(e, i, r);
    e.setBuffer(meta, exl3_meta_active_off, 4);
    bind(e, 5, sums_d);
    e.setValue(a, 6);
    e.dispatchIndirect(meta, exl3_meta_down_arg_off, .{ .width = threads });
}

pub fn exl3DownCombine(p: anytype, e: mtl.ComputeEncoder, sums_d: Ref, desc_d: Ref, ids: Ref, wts: Ref, shared: Ref, out: Ref, a: Exl3CombineArgs) void {
    e.setPipeline(p.exl3_down_combine.?);
    inline for (.{ sums_d, desc_d, ids, wts, shared, out }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 6);
    e.dispatchGroups(.{ .width = a.hidden / 128, .height = a.rows }, .{ .width = 32 });
}

pub fn denseM5(p: anytype, e: mtl.ComputeEncoder, x: Ref, t: @import("../../core/exlr8_dense_gpu.zig").Tables, y: Ref, rows: u32, x_stride: usize, y_stride: usize, y_f32: bool) void {
    var pipe: mtl.Pipeline = undefined;
    var threads: usize = 256;
    if (rows <= 8 and t.count <= 32 and @import("sys").c.getenv("GLM_DENSE_SK8") == null) {
        pipe = if (rows == 1) p.dense_m5_1_sk16.? else p.dense_m5_8_sk16.?;
        threads = 512;
    } else {
        pipe = if (rows == 1) p.dense_m5_1.? else if (rows <= 8) p.dense_m5_8.? else p.dense_m5_16.?;
        threads = 256;
    }
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(@import("../../core/exlr8_job.zig").Rows{ .rows = rows, .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(.{ .width = t.count }, .{ .width = threads });
}

pub fn exl3MatmulGu2M5Prompt(p: anytype, e: mtl.ComputeEncoder, rot_g: Ref, rot_u: Ref, desc_g: Ref, desc_u: Ref, counts: Ref, members: Ref, meta: mtl.Buffer, sums_g: Ref, sums_u: Ref, a: Exl3MatmulArgs) void {
    e.setPipeline(p.exl3_gu2_m5_prompt.?);
    inline for (.{ rot_g, rot_u, desc_g, desc_u, counts, members }, 0..) |r, i| bind(e, i, r);
    e.setBuffer(meta, exl3_meta_active_off, 6);
    bind(e, 7, sums_g);
    bind(e, 8, sums_u);
    e.setValue(a, 9);
    e.dispatchIndirect(meta, 0, .{ .width = 128 });
}

pub fn exl3MatmulDownM5Prompt(p: anytype, e: mtl.ComputeEncoder, rot_d: Ref, desc_d: Ref, counts: Ref, members: Ref, meta: mtl.Buffer, sums_d: Ref, a: Exl3MatmulArgs) void {
    e.setPipeline(p.exl3_down_m5_prompt.?);
    inline for (.{ rot_d, desc_d, counts, members }, 0..) |r, i| bind(e, i, r);
    e.setBuffer(meta, exl3_meta_active_off, 4);
    bind(e, 5, sums_d);
    e.setValue(a, 6);
    e.dispatchIndirect(meta, exl3_meta_down_arg_off, .{ .width = 128 });
}

pub fn denseM5Prompt(p: anytype, e: mtl.ComputeEncoder, x: Ref, t: @import("../../core/exlr8_dense_gpu.zig").Tables, y: Ref, rows: u32, x_stride: usize, y_stride: usize, y_f32: bool) void {
    e.setPipeline(p.dense_m5_prompt.?);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(@import("../../core/exlr8_job.zig").Rows{ .rows = rows, .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(.{ .width = t.count, .height = (rows + 63) / 64 }, .{ .width = 128 });
}
