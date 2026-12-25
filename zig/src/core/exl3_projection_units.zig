//! EXL3 Metal rotation, indexed units and staged pipeline encoding helpers.
const std = @import("std");
const mtl = @import("metal");
const root = @import("exl3_projection.zig");
const View = root.View;
const Matrix = root.Matrix;
const Rows = root.Rows;
const Experts = root.Experts;
const ExpertDescriptor = root.ExpertDescriptor;
const descriptorsAligned4 = root.descriptorsAligned4;
const Pipelines = root.Pipelines;
const Args = root.Args;
const UnitsArgs = root.UnitsArgs;
const UnitsLaunch = root.UnitsLaunch;
const shape = root.shape;
const rotatedBytes = root.rotatedBytes;
const scratchBytes = root.scratchBytes;
const check = root.check;
const disjoint = root.disjoint;
const readonly = root.readonly;
const rowsArgs = root.rowsArgs;
const bind = root.bind;
const format = root.format;
const units_gu_arg_word = root.units_gu_arg_word;
const units_down_arg_word = root.units_down_arg_word;
const units_gu2_arg_word = root.units_gu2_arg_word;
const units_active_word = root.units_active_word;
const units_meta_words = root.units_meta_words;
const units_w3_gu_arg_word = root.units_w3_gu_arg_word;
const units_w3_down_arg_word = root.units_w3_down_arg_word;
const units_w3_work_word = root.units_w3_work_word;
const units_w3_meta_words = root.units_w3_meta_words;

/// The rotate-in stage alone for experts that all share one input scale.
pub fn encodeRotateShared(p: *const Pipelines, e: mtl.ComputeEncoder, su: View, su_signs: bool, x: View, rotated: View, k: usize, pairs: usize, repeat: usize, x_stride: usize) !void {
    if (k == 0 or k % 128 != 0 or pairs == 0 or repeat == 0 or pairs % repeat != 0 or x_stride < k) return error.InvalidExl3Rows;
    try check(rotated, try rotatedBytes(k, pairs), 2);
    try check(x, ((pairs / repeat - 1) * x_stride + k) * 2, 2);
    try check(su, k * 2 / (if (su_signs) @as(usize, 16) else 1), 2);
    const a = Args{
        .k = @intCast(k),
        .n = @intCast(k),
        .rows = @intCast(pairs),
        .halves = 0,
        .codebook = 0,
        .su_signs = @intFromBool(su_signs),
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 0,
        .expert_id = 0,
        .repeat = @intCast(repeat),
        .x_stride = x_stride,
        .y_stride = k,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    e.setPipeline(p.rotate_in);
    bind(e, x, 0);
    bind(e, su, 1);
    bind(e, rotated, 2);
    e.setValue(a, 3);
    bind(e, rotated, 4);
    bind(e, rotated, 5);
    bind(e, rotated, 6);
    e.dispatchGroups(.{ .width = k / 128, .height = pairs }, .{ .width = 32 });
}

/// Indexed per-expert input rotation into `rotated` without a trailing barrier, for concurrent overlap.
pub fn encodeRotateIndexed(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, ids: View, rotated: View, rows: usize, repeat: usize, x_stride: usize) !void {
    if (rows == 0 or repeat == 0 or experts.count == 0 or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    if (experts.k == 0 or experts.k % 128 != 0 or x_stride < experts.k) return error.InvalidExl3Shape;
    try check(x, (((rows - 1) / repeat) * x_stride + experts.k) * 2, 2);
    try check(ids, rows * 4, 4);
    try check(rotated, rows * experts.k * 2, 16);
    try check(experts.descriptors, try std.math.mul(usize, experts.count, @sizeOf(ExpertDescriptor)), 8);
    const a: Args = .{ .k = @intCast(experts.k), .n = @intCast(experts.n), .rows = @intCast(rows), .halves = 0, .codebook = 0, .su_signs = 0, .sv_signs = 0, .has_bias = 0, .output_f32 = 0, .x_stride = @intCast(x_stride), .y_stride = @intCast(experts.n), .input_ids = 0, .output_ids = 0, .routed = 1, .repeat = @intCast(repeat), .expert_id = 0, .indexed = 1, .experts = @intCast(experts.count), .tile_k_stride = 0, .tile_n_stride = 0 };
    e.setPipeline(p.rotate_in);
    inline for (.{ x, rotated, rotated }, 0..) |v, slot| bind(e, v, slot);
    e.setValue(a, 3);
    inline for (.{ rotated, ids, experts.descriptors }, 4..) |v, slot| bind(e, v, slot);
    e.dispatchGroups(.{ .width = a.k / 128, .height = a.rows }, .{ .width = 32 });
}

/// The tensor-unit grouped matmul for decode-routed rows.
pub fn encodeUnitsIndexed(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, y: View, scratch: View, r: Rows, units: UnitsLaunch) !void {
    if (r.routes == null or experts.count == 0 or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    if (r.grouped and (r.input_ids == null or r.output_ids == null or r.count % 8 != 0))
        return error.InvalidExl3GroupedRows;
    if (units.cap == 0 or units.experts != experts.count) return error.InvalidExl3Experts;
    try shape(experts.k, experts.n);
    try check(experts.descriptors, try std.math.mul(usize, experts.count, @sizeOf(ExpertDescriptor)), 8);
    try check(units.counts, try std.math.mul(usize, experts.count, @sizeOf(u32)), @sizeOf(u32));
    try check(units.members, try std.math.mul(usize, try std.math.mul(usize, experts.count, units.cap), @sizeOf(u32)), @sizeOf(u32));
    if (@as(usize, units.arg_word) * 4 + 12 > units.meta.length()) return error.InvalidExl3View;
    if (!descriptorsAligned4(experts)) return error.Exl3UnitsUnaligned;
    var a = try rowsArgs(experts.k, experts.n, r, x, y, scratch);
    const yrows = if (r.output_ids != null) r.output_rows else r.count;
    const ybytes = ((yrows - 1) * r.y_stride + experts.n) * (if (r.output == .f32) @as(usize, 4) else 2);
    try readonly(experts.descriptors, experts.count * @sizeOf(ExpertDescriptor), y, ybytes, scratch, try scratchBytes(experts.k, experts.n, r.count));
    // The shifted second sums plane extends past the per-projection minimum.
    try check(scratch, (try scratchBytes(experts.k, experts.n, r.count)) + units.sums_shift, 16);
    a.indexed = if (r.grouped) 2 else 1;
    a.experts = @intCast(experts.count);
    stages(p, e, a, scratch, scratch, scratch, scratch, experts.descriptors, x, y, scratch, r, .{ .units = units });
}

pub fn matrixWrites(m: Matrix, storage_bytes: usize, y: View, scratch: View, r: Rows) !void {
    const yrows = if (r.output_ids != null) r.output_rows else r.count;
    const ybytes = ((yrows - 1) * r.y_stride + m.n) * (if (r.output == .f32) @as(usize, 4) else 2);
    const scratch_bytes = try scratchBytes(m.k, m.n, r.count);
    try readonly(m.trellis, storage_bytes, y, ybytes, scratch, scratch_bytes);
    try readonly(m.suh, m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1), y, ybytes, scratch, scratch_bytes);
    try readonly(m.svh, m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1), y, ybytes, scratch, scratch_bytes);
    if (m.bias) |b| try readonly(b, m.n * 2, y, ybytes, scratch, scratch_bytes);
}

/// The fp32 sums' place in a call's scratch, after its rotated rows.
pub fn sumsView(scratch: View, a: Args) View {
    return .{ .buffer = scratch.buffer, .offset = scratch.offset + ((@as(usize, a.rows) * a.k * 2 + 15) & ~@as(usize, 15)) };
}

/// The rows of x times su through the normalized Hadamard into the scratch's fp16 rotated rows.
pub fn rotateIn(p: *const Pipelines, e: mtl.ComputeEncoder, a: Args, x: View, su: View, scratch: View, r: Rows, descriptors: View) void {
    e.setPipeline(p.rotate_in);
    bind(e, x, 0);
    bind(e, su, 1);
    bind(e, scratch, 2);
    e.setValue(a, 3);
    bind(e, r.input_ids orelse scratch, 4);
    bind(e, if (r.routes) |v| v.ids else scratch, 5);
    bind(e, descriptors, 6);
    e.dispatchGroups(.{ .width = a.k / 128, .height = a.rows }, .{ .width = 32 });
}

/// The opt-in Split-K arm: the pipeline to run and whether to dispatch split + reduce.
fn splitArm(p: *const Pipelines, a: Args, one: bool) struct { split: bool, pipe: ?mtl.Pipeline } {
    const split = one and p.split_k > 1 and p.row_split != null and p.row_reduce != null and
        p.split_partials != null and a.n <= p.split_n;
    const pipe: ?mtl.Pipeline = if (split)
        (if (a.codebook == 2 and p.row_split_mul1 != null) p.row_split_mul1.? else p.row_split.?)
    else
        null;
    return .{ .split = split, .pipe = pipe };
}

/// The one-pass walk for this launch, or null when the two-pass split/reduce arm is the safe path.
fn walkPipeline(p: *const Pipelines, a: Args, trellis: View) ?mtl.Pipeline {
    if (p.split_k <= 1 or p.split_k > 32 or a.n % 16 != 0) return null;
    const want = @as(usize, p.split_k) * 32;
    const lean = a.codebook == 2 and (a.halves == 4 or a.halves == 6 or a.halves == 8 or a.halves == 10 or a.halves == 12) and
        trellis.offset % 4 == 0 and a.tile_k_stride % 4 == 0 and a.tile_n_stride % 4 == 0;
    if (lean) if (p.row_walk_mul1) |q| {
        if (want <= q.maxThreads()) return q;
    };
    if (p.row_walk) |q| {
        if (want <= q.maxThreads()) return q;
    }
    return null;
}

/// The walk for 2 to 16 unrouted pre-rotated rows, or null when they keep `rows`, the prefill kernel or `matmul`.
fn rowsWalkPipeline(p: *const Pipelines, a: Args) ?mtl.Pipeline {
    if (a.indexed != 0 or a.routed != 0) return null;
    return root.walk_rows.pipeline(p.rows_walk, p.split_k, a.n, a.rows);
}

/// A walk launch's threadgroups: 16 columns each, and a tile of rows past the first.
fn walkGroups(a: Args) mtl.Size {
    return if (a.rows == 1) .{ .width = a.n / 16 } else root.walk_rows.groups(a.n, a.rows);
}

/// The fused rotate_in walk for this launch, or null when the pre-rotated walk is the safe path.
fn walkRotPipeline(p: *const Pipelines, a: Args, trellis: View) ?mtl.Pipeline {
    if (p.split_k <= 1 or p.split_k > 32 or a.n % 16 != 0 or a.k > 8192 or a.k % 128 != 0) return null;
    const want = @as(usize, p.split_k) * 32;
    const lean = a.codebook == 2 and (a.halves == 4 or a.halves == 6 or a.halves == 8 or a.halves == 10 or a.halves == 12) and
        trellis.offset % 4 == 0 and a.tile_k_stride % 4 == 0 and a.tile_n_stride % 4 == 0;
    if (lean) if (p.row_walk_rot_mul1) |q| {
        if (want <= q.maxThreads()) return q;
    };
    if (p.row_walk_rot) |q| {
        if (want <= q.maxThreads()) return q;
    }
    return null;
}

/// Dispatch the split arm's two passes, or the one-row default, on an already-bound encoder.
fn splitDispatch(p: *const Pipelines, e: anytype, a: Args, split: bool, sums_view: View) void {
    if (!split) {
        e.dispatchGroups(.{ .width = a.n / 32 }, .{ .width = 32 });
        return;
    }
    e.dispatchGroups(.{ .width = a.n / 32, .height = p.split_k }, .{ .width = 32 });
    e.barrier();
    e.setPipeline(p.row_reduce.?);
    bind(e, .{ .buffer = p.split_partials.?, .offset = 0 }, 0);
    bind(e, sums_view, 1);
    var ra = a;
    ra.expert_id = p.split_k;
    e.setValue(ra, 2);
    e.dispatchGroups(.{ .width = a.n / 32 }, .{ .width = 32 });
}

/// Bind the split arm's partials buffer and slice count, or the default sums view and args.
fn splitBind(p: *const Pipelines, e: anytype, a: Args, split: bool, sums_view: View) void {
    if (!split) {
        bind(e, sums_view, 2);
        e.setValue(a, 3);
        return;
    }
    bind(e, .{ .buffer = p.split_partials.?, .offset = 0 }, 2);
    var sa = a;
    sa.expert_id = p.split_k;
    e.setValue(sa, 3);
}

/// The fp32 sums of a call's rotated rows times its trellis: one row, `rows`, the prefill kernel or `matmul`.
pub fn sums(p: *const Pipelines, e: mtl.ComputeEncoder, a: Args, trellis: View, scratch: View, routes: View, descriptors: View) void {
    const shared = p.prefill != null and a.rows >= 32 and a.indexed == 0 and a.routed == 0;
    const one = p.row != null and a.rows == 1 and a.indexed == 0 and a.routed == 0;
    const many = a.indexed == 0 and a.routed == 0 and p.takesRows(a.n, a.rows);
    const arm = splitArm(p, a, one);
    const walk_pipe = if (one) walkPipeline(p, a, trellis) else rowsWalkPipeline(p, a);
    const walk = walk_pipe != null;
    e.setPipeline(if (walk) walk_pipe.? else if (arm.split) arm.pipe.? else if (one) p.row.? else if (many) p.rowsPipeline(a.rows) else if (shared) p.prefill.? else p.matmul);
    bind(e, scratch, 0);
    bind(e, trellis, 1);
    if (walk) {
        bind(e, sumsView(scratch, a), 2);
        var wa = a;
        wa.expert_id = p.split_k;
        e.setValue(wa, 3);
    } else splitBind(p, e, a, arm.split, sumsView(scratch, a));
    bind(e, routes, 4);
    bind(e, descriptors, 5);
    const group_rows: usize = if (shared) 32 else 8;
    if (walk) {
        e.dispatchGroups(walkGroups(a), .{ .width = @as(usize, p.split_k) * 32 });
    } else if (arm.split or one) {
        splitDispatch(p, e, a, arm.split, sumsView(scratch, a));
    } else if (many) {
        e.dispatchGroups(root.groups.group(a.rows).groups(a.n, a.rows), .{ .width = 32 });
    } else e.dispatchGroups(.{ .width = a.n / 16, .height = if (a.indexed == 1) a.rows else (@as(usize, a.rows) + group_rows - 1) / group_rows }, .{ .width = if (shared) @as(usize, 128) else 32 });
}

/// The matmul stage's two dispatch shapes.
pub const Middle = union(enum) { indexed: bool, units: UnitsLaunch };

/// `stagesImpl` whole, or one stage of it with no barrier: a wave issues each stage for all its launches at once.
pub const Part = enum { all, rotate_in, sums, rotate_out };

/// Whether an unrouted launch has a rotate_in stage of its own; null when its sums cannot share a wave.
pub fn waveShape(p: *const Pipelines, a: Args, trellis: View) ?bool {
    if (a.indexed != 0 or a.routed != 0 or a.input_ids != 0) return null;
    const one = p.row != null and a.rows == 1;
    if (one and walkRotPipeline(p, a, trellis) != null) return false;
    const walk = if (one) walkPipeline(p, a, trellis) != null else rowsWalkPipeline(p, a) != null;
    // the split arm's two passes meet in one partials buffer with a barrier between: one launch at a time
    return if (!walk and splitArm(p, a, one).split) null else true;
}

/// One stage of an unrouted launch `waveShape` took, its barriers left to the wave.
pub fn stagePart(p: *const Pipelines, e: anytype, a: Args, trellis: View, su: View, sv: View, bias: View, x: View, y: View, scratch: View, r: Rows, part: Part) void {
    stagesImpl(p, e, a, trellis, su, sv, bias, scratch, x, y, scratch, r, .{ .indexed = false }, false, part);
}

pub fn stages(p: *const Pipelines, e: mtl.ComputeEncoder, a: Args, trellis: View, su: View, sv: View, bias: View, descriptors: View, x: View, y: View, scratch: View, r: Rows, middle: Middle) void {
    stagesOn(p, e, a, trellis, su, sv, bias, descriptors, x, y, scratch, r, middle);
}

pub fn stagesPreRotated(p: *const Pipelines, e: mtl.ComputeEncoder, a: Args, trellis: View, su: View, sv: View, bias: View, descriptors: View, x: View, y: View, scratch: View, r: Rows) void {
    stagesImpl(p, e, a, trellis, su, sv, bias, descriptors, x, y, scratch, r, .{ .indexed = false }, true, .all);
}

pub fn stagesOn(p: *const Pipelines, e: anytype, a: Args, trellis: View, su: View, sv: View, bias: View, descriptors: View, x: View, y: View, scratch: View, r: Rows, middle: Middle) void {
    stagesImpl(p, e, a, trellis, su, sv, bias, descriptors, x, y, scratch, r, middle, false, .all);
}

fn stagesImpl(p: *const Pipelines, e: anytype, a: Args, trellis: View, su: View, sv: View, bias: View, descriptors: View, x: View, y: View, scratch: View, r: Rows, middle: Middle, skip_rotate_in: bool, part: Part) void {
    var sums_view = sumsView(scratch, a);
    if (middle == .units) sums_view.offset += middle.units.sums_shift;
    const routes = if (r.routes) |v| v.ids else scratch;
    const do_rotate_in = !skip_rotate_in and switch (middle) {
        .units => |u| u.rotate_in,
        .indexed => true,
    };
    const indexed_middle = switch (middle) {
        .indexed => true,
        .units => false,
    };
    const rot_pipe = if (do_rotate_in and indexed_middle and p.row != null and a.rows == 1 and a.indexed == 0 and
        a.routed == 0 and a.input_ids == 0) walkRotPipeline(p, a, trellis) else null;
    if (do_rotate_in and rot_pipe == null and (part == .all or part == .rotate_in)) {
        e.setPipeline(p.rotate_in);
        bind(e, x, 0);
        bind(e, su, 1);
        bind(e, scratch, 2);
        e.setValue(a, 3);
        bind(e, r.input_ids orelse scratch, 4);
        bind(e, routes, 5);
        bind(e, descriptors, 6);
        e.dispatchGroups(.{ .width = a.k / 128, .height = a.rows }, .{ .width = 32 });
        if (part == .all) e.barrier();
    }
    if (part == .all or part == .sums) switch (middle) {
        .indexed => |aligned4| {
            if (rot_pipe) |rp| {
                e.setPipeline(rp);
                bind(e, x, 0);
                bind(e, su, 1);
                bind(e, trellis, 2);
                bind(e, sums_view, 3);
                var wa = a;
                wa.expert_id = p.split_k;
                e.setValue(wa, 4);
                e.dispatchGroups(.{ .width = a.n / 16 }, .{ .width = @as(usize, p.split_k) * 32 });
            } else {
                const shared = p.prefill != null and a.rows >= 32 and a.indexed == 0 and a.routed == 0;
                const one = p.row != null and a.rows == 1 and a.indexed == 0 and a.routed == 0;
                const many = a.indexed == 0 and a.routed == 0 and p.takesRows(a.n, a.rows);
                const wide = !shared and !one and !many and a.indexed == 1 and p.route32 != null and aligned4;
                const arm = splitArm(p, a, one);
                const walk_pipe = if (one) walkPipeline(p, a, trellis) else rowsWalkPipeline(p, a);
                const walk = walk_pipe != null;
                e.setPipeline(if (walk) walk_pipe.? else if (arm.split) arm.pipe.? else if (one) p.row.? else if (many) p.rowsPipeline(a.rows) else if (shared) p.prefill.? else if (wide) p.route32.? else p.matmul);
                bind(e, scratch, 0);
                bind(e, trellis, 1);
                if (walk) {
                    bind(e, sums_view, 2);
                    var wa = a;
                    wa.expert_id = p.split_k;
                    e.setValue(wa, 3);
                } else splitBind(p, e, a, arm.split, sums_view);
                bind(e, routes, 4);
                bind(e, descriptors, 5);
                if (wide) bind(e, View{ .buffer = p.lut }, 6);
                const group_rows: usize = if (shared) 32 else 8;
                if (walk) {
                    e.dispatchGroups(walkGroups(a), .{ .width = @as(usize, p.split_k) * 32 });
                } else if (arm.split or one) {
                    splitDispatch(p, e, a, arm.split, sums_view);
                } else if (many) {
                    e.dispatchGroups(root.groups.group(a.rows).groups(a.n, a.rows), .{ .width = 32 });
                } else e.dispatchGroups(.{ .width = if (wide) a.n / 32 else a.n / 16, .height = if (a.indexed == 1) a.rows else (@as(usize, a.rows) + group_rows - 1) / group_rows }, .{ .width = if (shared) @as(usize, 128) else 32 });
            }
        },
        .units => |u| {
            e.setPipeline(u.pipeline);
            bind(e, View{ .buffer = scratch.buffer, .offset = scratch.offset + u.x_shift }, 0);
            bind(e, View{ .buffer = p.lut }, 1);
            bind(e, descriptors, 2);
            bind(e, u.counts, 3);
            bind(e, u.members, 4);
            e.setBuffer(u.meta, @as(usize, u.active_word) * @sizeOf(u32), 5);
            bind(e, sums_view, 6);
            const experts_word: u32 = u.experts | (if (u.x_row_div > 1) (u.x_row_div << 16) else 0);
            e.setValue(UnitsArgs{ .k = a.k, .n = a.n, .cap = u.cap, .experts = experts_word }, 7);
            e.dispatchIndirect(u.meta, @as(usize, u.arg_word) * @sizeOf(u32), .{ .width = u.threads });
        },
    };
    const trail = switch (middle) {
        .units => |u| u.barriers,
        .indexed => true,
    };
    const emit_out = switch (middle) {
        .units => |u| u.rotate_out,
        .indexed => true,
    };
    if (emit_out and (part == .all or part == .rotate_out)) {
        if (part == .all) e.barrier();
        e.setPipeline(p.rotate_out);
        bind(e, sums_view, 0);
        bind(e, sv, 1);
        bind(e, bias, 2);
        bind(e, y, 3);
        e.setValue(a, 4);
        bind(e, r.output_ids orelse scratch, 5);
        bind(e, routes, 6);
        bind(e, descriptors, 7);
        e.dispatchGroups(.{ .width = a.n / 128, .height = a.rows }, .{ .width = 32 });
    }
    if (trail and part == .all) e.barrier();
}
