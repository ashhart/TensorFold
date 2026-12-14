//! Encode entry points for pure Metal 3.2 EXL3 fast dense, narrow, batched, MoE, SGMM, and epilogue kernels.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const dispatch = fast.dispatch;

const Pipelines = fast.Pipelines;
const FastArgs = fast.FastArgs;
const GateUpRoutesArgs = fast.GateUpRoutesArgs;
const RotSwiGLU = fast.RotSwiGLU;
const RotCombine = fast.RotCombine;
const Matrix = x3.Matrix;
const View = x3.View;
const Rows = x3.Rows;
const Experts = x3.Experts;

pub const Options = struct {
    /// Input `x` already holds rotated FP16 `[rows][k]` (skips `tf_exl3_fast_rotate_in`).
    prerotated: bool = false,
    /// Leave raw FP32 `sums` at `scratch + sumsOffset(k, rows)` (skips `rotate_out` for fused MoE epilogues).
    no_epilogue: bool = false,
    /// Override `p.prefer_moe128` for this call (used by tests and contracts to qualify both paths).
    force_moe128: ?bool = null,
    /// Force the indirect-bucketed MoE plan even when `rows < 15` (used by unit tests and contracts).
    force_bucketed: bool = false,
    /// Force 16-col narrow dense kernels even when `n > p.narrow_n`.
    force_narrow: bool = false,
};

fn bind(e: mtl.ComputeEncoder, v: View, index: usize) void {
    e.setBuffer(v.buffer, v.offset, index);
}

fn checkView(v: View, bytes: usize, alignment: usize) !void {
    if (bytes == 0) return;
    if (v.offset % alignment != 0) return error.UnalignedExl3View;
    const end = try std.math.add(usize, v.offset, bytes);
    if (end > v.buffer.length()) return error.ShortExl3Buffer;
}

fn baseArgs(k: usize, n: usize, r: Rows) !FastArgs {
    try x3.shape(k, n);
    if (r.count == 0 or r.count > std.math.maxInt(u32)) return error.InvalidExl3Rows;
    if (r.x_stride < k or r.y_stride < n) return error.InvalidExl3Stride;
    const repeat: usize = if (r.routes) |rt| rt.repeat else 1;
    if (repeat == 0 or repeat > std.math.maxInt(u32)) return error.InvalidExl3Routes;
    return .{
        .k = @intCast(k),
        .n = @intCast(n),
        .rows = @intCast(r.count),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = @intFromBool(r.output == .f32),
        .input_ids = @intFromBool(r.input_ids != null),
        .output_ids = @intFromBool(r.output_ids != null),
        .routed = @intFromBool(r.routes != null),
        .expert_id = if (r.routes) |rt| rt.expert_id else 0,
        .repeat = @intCast(repeat),
        .indexed = 0,
        .experts = 0,
        .splits = 1,
        .x_stride = @intCast(r.x_stride),
        .y_stride = @intCast(r.y_stride),
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
}

fn encodeRotateInRaw(p: *const Pipelines, e: mtl.ComputeEncoder, x: View, su: View, rot: View, a: FastArgs, r: Rows, routes: View, descriptors: View) void {
    e.setPipeline(p.rotate_in);
    bind(e, x, 0);
    bind(e, su, 1);
    bind(e, rot, 2);
    e.setValue(a, 3);
    bind(e, r.input_ids orelse rot, 4);
    bind(e, routes, 5);
    bind(e, descriptors, 6);
    const width: usize = (a.k / 128 + 3) / 4;
    e.dispatchGroups(.{ .width = width, .height = a.rows }, .{ .width = 128 });
}

fn encodeRotateIn(p: *const Pipelines, e: mtl.ComputeEncoder, x: View, su: View, rot: View, a: FastArgs, r: Rows, routes: View, descriptors: View) void {
    encodeRotateInRaw(p, e, x, su, rot, a, r, routes, descriptors);
    e.barrier();
}

fn encodeRotateOutRaw(p: *const Pipelines, e: mtl.ComputeEncoder, sums: View, sv: View, bias: View, y: View, a: FastArgs, r: Rows, routes: View, descriptors: View) void {
    e.setPipeline(p.rotate_out);
    bind(e, sums, 0);
    bind(e, sv, 1);
    bind(e, bias, 2);
    bind(e, y, 3);
    e.setValue(a, 4);
    bind(e, r.output_ids orelse sums, 5);
    bind(e, routes, 6);
    bind(e, descriptors, 7);
    const width: usize = (a.n / 128 + 3) / 4;
    e.dispatchGroups(.{ .width = width, .height = a.rows }, .{ .width = 128 });
}

fn encodeRotateOut(p: *const Pipelines, e: mtl.ComputeEncoder, sums: View, sv: View, bias: View, y: View, a: FastArgs, r: Rows, routes: View, descriptors: View) void {
    encodeRotateOutRaw(p, e, sums, sv, bias, y, a, r, routes, descriptors);
    e.barrier();
}

fn encodeRotateOutReduce(p: *const Pipelines, e: mtl.ComputeEncoder, partials: View, sv: View, bias: View, y: View, a: FastArgs, r: Rows) void {
    e.setPipeline(p.rotate_out_reduce);
    bind(e, partials, 0);
    bind(e, sv, 1);
    bind(e, bias, 2);
    bind(e, y, 3);
    e.setValue(a, 4);
    bind(e, r.output_ids orelse partials, 5);
    const width: usize = (a.n / 128 + 3) / 4;
    e.dispatchGroups(.{ .width = width, .height = a.rows }, .{ .width = 128 });
    e.barrier();
}

/// Fast 4-warp dense rotate_in (`x` bf16 -> `rot` fp16) without a trailing barrier.
pub fn encodeDenseRotateInNoBarrier(p: *const Pipelines, e: mtl.ComputeEncoder, m: Matrix, x: View, rot: View, r: Rows) !void {
    try m.validate();
    var a = try baseArgs(m.k, m.n, r);
    a.su_signs = @intFromBool(m.suh_format == .packed_signs);
    encodeRotateInRaw(p, e, x, m.suh, rot, a, r, rot, rot);
}

/// Fast 4-warp dense rotate_in (`x` bf16 -> `rot` fp16) for external NAX matmul callers.
pub fn encodeDenseRotateIn(p: *const Pipelines, e: mtl.ComputeEncoder, m: Matrix, x: View, rot: View, r: Rows) !void {
    try encodeDenseRotateInNoBarrier(p, e, m, x, rot, r);
    e.barrier();
}

/// Fast 4-warp dense rotate_out (`sums` fp32 -> `y` bf16/fp32) without a trailing barrier.
pub fn encodeDenseRotateOutNoBarrier(p: *const Pipelines, e: mtl.ComputeEncoder, m: Matrix, sums: View, y: View, r: Rows) !void {
    try m.validate();
    var a = try baseArgs(m.k, m.n, r);
    a.sv_signs = @intFromBool(m.svh_format == .packed_signs);
    a.has_bias = @intFromBool(m.bias != null);
    const bias = m.bias orelse m.svh;
    encodeRotateOutRaw(p, e, sums, m.svh, bias, y, a, r, sums, sums);
}

/// Fast 4-warp dense rotate_out (`sums` fp32 -> `y` bf16/fp32) for external NAX matmul callers.
pub fn encodeDenseRotateOut(p: *const Pipelines, e: mtl.ComputeEncoder, m: Matrix, sums: View, y: View, r: Rows) !void {
    try encodeDenseRotateOutNoBarrier(p, e, m, sums, y, r);
    e.barrier();
}

/// Fast 4-warp indexed rotate_in (`x` bf16 -> `rot` fp16) without a trailing barrier.
pub fn encodeIndexedRotateInNoBarrier(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, rot: View, r: Rows) !void {
    if (r.routes == null or experts.count == 0 or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    var a = try baseArgs(experts.k, experts.n, r);
    a.indexed = 1;
    a.experts = @intCast(experts.count);
    encodeRotateInRaw(p, e, x, rot, rot, a, r, r.routes.?.ids, experts.descriptors);
}

/// Fast 4-warp indexed rotate_in (`x` bf16 -> `rot` fp16) for external NAX MoE callers.
pub fn encodeIndexedRotateIn(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, rot: View, r: Rows) !void {
    try encodeIndexedRotateInNoBarrier(p, e, experts, x, rot, r);
    e.barrier();
}

/// Indirect fast 4-warp indexed rotate_in without a trailing barrier (for bucket-chunked 4K NAX MoE prefill).
pub fn encodeIndexedRotateInIndirectNoBarrier(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, rot: View, ind: View, r: Rows) !void {
    if (r.routes == null or experts.count == 0 or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    var a = try baseArgs(experts.k, experts.n, r);
    a.indexed = 1;
    a.experts = @intCast(experts.count);
    e.setPipeline(p.rotate_in);
    bind(e, x, 0);
    bind(e, rot, 1);
    bind(e, rot, 2);
    e.setValue(a, 3);
    bind(e, r.input_ids orelse rot, 4);
    bind(e, r.routes.?.ids, 5);
    bind(e, experts.descriptors, 6);
    e.dispatchIndirect(ind.buffer, ind.offset, .{ .width = 128 });
}

/// Indirect fast 4-warp indexed rotate_out (`sums` fp32 -> scattered `y` bf16) with barrier.
pub fn encodeIndexedRotateOutIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, sums: View, y: View, ind: View, r: Rows) !void {
    if (r.routes == null or experts.count == 0 or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    var a = try baseArgs(experts.k, experts.n, r);
    a.indexed = 1;
    a.experts = @intCast(experts.count);
    e.setPipeline(p.rotate_out);
    bind(e, sums, 0);
    bind(e, sums, 1);
    bind(e, sums, 2);
    bind(e, y, 3);
    e.setValue(a, 4);
    bind(e, r.output_ids orelse sums, 5);
    bind(e, r.routes.?.ids, 6);
    bind(e, experts.descriptors, 7);
    e.dispatchIndirect(ind.buffer, ind.offset, .{ .width = 128 });
    e.barrier();
}

/// Indirect fused MoE epilogue 1 (gate/up rotate_out + SwiGLU + act_quant + down rotate_in) with barrier.
pub fn encodeRotSwiGLUPreRotateIndirect(p: *const Pipelines, e: mtl.ComputeEncoder, sums_gate: View, sums_up: View, weights: View, routes: View, gateup_routes: View, gateup_desc: View, down_desc: View, rotated: View, ind: View, d: RotSwiGLU) void {
    e.setPipeline(p.rot_swiglu_prerotate);
    bind(e, sums_gate, 0);
    bind(e, sums_up, 1);
    bind(e, weights, 2);
    bind(e, routes, 3);
    bind(e, gateup_routes, 4);
    bind(e, gateup_desc, 5);
    bind(e, down_desc, 6);
    bind(e, rotated, 7);
    e.setValue(d, 8);
    e.dispatchIndirect(ind.buffer, ind.offset, .{ .width = 128 });
    e.barrier();
}

/// Direct 16-col W=8 routed MoE matmul (`x_rot` fp16 -> `sums` fp32) without a trailing barrier; ideal for M=1 decode.
pub fn encodeRoutedNarrowNoBarrier(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x_rot: View, routes: View, sums: View, r: Rows) !void {
    if (experts.count == 0 or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    var a = try baseArgs(experts.k, experts.n, r);
    a.indexed = 1;
    a.experts = @intCast(experts.count);
    a.splits = 1;
    e.setPipeline(p.routed_narrow);
    bind(e, x_rot, 0);
    bind(e, experts.descriptors, 1);
    bind(e, routes, 2);
    bind(e, sums, 3);
    e.setValue(a, 4);
    e.setBuffer(p.codebook_table, 0, 5);
    e.dispatchGroups(.{ .width = a.n / 16, .height = a.rows }, .{ .width = 256 });
}

/// Fast dense EXL3 projection: 128-col fused / 16-col narrow Split-K for `rows <= 8`, SGMM 16/32/64 for `rows >= 9`.
pub fn encodeDense(p: *const Pipelines, e: mtl.ComputeEncoder, m: Matrix, x: View, y: View, scratch: View, r: Rows, opts: Options) !void {
    try m.validate();
    if (r.grouped) return error.InvalidExl3GroupedRows;
    var a = try baseArgs(m.k, m.n, r);
    a.halves = m.width.halves;
    a.codebook = @intCast(@backingInt(m.codebook));
    a.su_signs = @intFromBool(m.suh_format == .packed_signs);
    a.sv_signs = @intFromBool(m.svh_format == .packed_signs);
    a.has_bias = @intFromBool(m.bias != null);
    a.tile_k_stride = try m.kStride();
    a.tile_n_stride = m.nStride();

    const sums_off = try fast.sumsOffset(m.k, r.count);
    const partials_off = try fast.partialsOffset(m.k, m.n, r.count);
    try checkView(scratch, partials_off, 16);
    const sums = View{ .buffer = scratch.buffer, .offset = scratch.offset + sums_off };
    const partials = View{ .buffer = scratch.buffer, .offset = scratch.offset + partials_off };
    const bias = m.bias orelse m.svh;
    const routes = if (r.routes) |rt| rt.ids else scratch;

    if (!opts.prerotated) encodeRotateIn(p, e, x, m.suh, scratch, a, r, routes, scratch);
    const rot_in = if (opts.prerotated) x else scratch;

    if (a.routed == 0 and a.rows <= 8) {
        if (dispatch.fastHalvesIdx(a.halves)) |hi| {
            const pick = dispatch.fastRowPick(a.rows);
            const want_narrow = opts.no_epilogue or opts.force_narrow or (a.n <= p.narrow_n);
            if (want_narrow) {
                const want_splits = dispatch.narrowSplits(a.n, a.k, opts.no_epilogue);
                const split_need = @as(usize, want_splits) * r.count * m.n * 4;
                const splits: u32 = if (want_splits > 1 and scratch.buffer.length() >= scratch.offset + partials_off + split_need) want_splits else 1;
                a.splits = splits;
                const out_v = if (splits > 1) partials else sums;
                e.setPipeline(p.narrow[hi][pick.idx]);
                bind(e, rot_in, 0);
                bind(e, m.trellis, 1);
                bind(e, out_v, 2);
                e.setValue(a, 3);
                e.setBuffer(p.codebook_table, 0, 4);
                const h: usize = (@as(usize, a.rows) + pick.r - 1) / pick.r;
                const thr: usize = if (pick.idx <= 1) 512 else 256;
                e.dispatchGroups(.{ .width = a.n / 16, .height = h, .depth = splits }, .{ .width = thr });
                e.barrier();
                if (opts.no_epilogue) return;
                if (splits > 1) {
                    encodeRotateOutReduce(p, e, partials, m.svh, bias, y, a, r);
                } else {
                    encodeRotateOut(p, e, sums, m.svh, bias, y, a, r, routes, scratch);
                }
                return;
            }
            a.splits = 1;
            e.setPipeline(p.dense[hi][pick.idx]);
            bind(e, rot_in, 0);
            bind(e, m.trellis, 1);
            bind(e, m.svh, 2);
            bind(e, bias, 3);
            bind(e, y, 4);
            e.setValue(a, 5);
            bind(e, r.output_ids orelse scratch, 6);
            e.setBuffer(p.codebook_table, 0, 7);
            const h: usize = (@as(usize, a.rows) + pick.r - 1) / pick.r;
            e.dispatchGroups(.{ .width = a.n / 128, .height = h }, .{ .width = 512 });
            e.barrier();
            return;
        }
    }

    if (a.routed == 0 and a.rows <= 24) {
        const want_splits = dispatch.sgmm16Splits(a.n, a.k, opts.no_epilogue);
        const split_need = @as(usize, want_splits) * r.count * m.n * 4;
        const splits: u32 = if (want_splits > 1 and scratch.buffer.length() >= scratch.offset + partials_off + split_need) want_splits else 1;
        a.splits = splits;
        const out_v = if (splits > 1) partials else sums;
        e.setPipeline(p.sgmm_prefill_16);
        bind(e, rot_in, 0);
        bind(e, m.trellis, 1);
        bind(e, out_v, 2);
        e.setValue(a, 3);
        bind(e, routes, 4);
        bind(e, scratch, 5);
        e.setBuffer(p.codebook_table, 0, 6);
        e.dispatchGroups(.{ .width = a.n / 32, .height = (@as(usize, a.rows) + 15) / 16, .depth = splits }, .{ .width = 64 });
        e.barrier();
        if (opts.no_epilogue) return;
        if (splits > 1) {
            encodeRotateOutReduce(p, e, partials, m.svh, bias, y, a, r);
        } else {
            encodeRotateOut(p, e, sums, m.svh, bias, y, a, r, routes, scratch);
        }
        return;
    }

    a.splits = 1;
    const use_32 = a.rows <= 32;
    e.setPipeline(if (use_32) p.sgmm_prefill_32 else p.sgmm_prefill_64);
    bind(e, rot_in, 0);
    bind(e, m.trellis, 1);
    bind(e, sums, 2);
    e.setValue(a, 3);
    bind(e, routes, 4);
    bind(e, scratch, 5);
    e.setBuffer(p.codebook_table, 0, 6);
    const bm: usize = if (use_32) 32 else 64;
    const thr: usize = if (use_32) 128 else 256;
    e.dispatchGroups(.{ .width = a.n / 64, .height = (@as(usize, a.rows) + bm - 1) / bm }, .{ .width = thr });
    e.barrier();
    if (!opts.no_epilogue) encodeRotateOut(p, e, sums, m.svh, bias, y, a, r, routes, scratch);
}

/// Fast indexed routed MoE projection with unique-expert indirect bucketing (`moe128` vs 16-col `W=8`).
pub fn encodeIndexed(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, y: View, scratch: View, r: Rows, opts: Options) !void {
    if (r.routes == null or experts.count == 0 or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    if (r.grouped and (r.input_ids == null or r.output_ids == null or r.count % 64 != 0))
        return error.InvalidExl3GroupedRows;
    try x3.shape(experts.k, experts.n);
    try checkView(experts.descriptors, try std.math.mul(usize, experts.count, @sizeOf(x3.ExpertDescriptor)), 8);

    var a = try baseArgs(experts.k, experts.n, r);
    a.indexed = if (r.grouped) 2 else 1;
    a.experts = @intCast(experts.count);
    const routes = r.routes.?.ids;

    const sums_off = try fast.sumsOffset(experts.k, r.count);
    const partials_off = try fast.partialsOffset(experts.k, experts.n, r.count);
    try checkView(scratch, partials_off, 16);
    const sums = View{ .buffer = scratch.buffer, .offset = scratch.offset + sums_off };
    const partials = View{ .buffer = scratch.buffer, .offset = scratch.offset + partials_off };

    if (!opts.prerotated) encodeRotateIn(p, e, x, scratch, scratch, a, r, routes, experts.descriptors);
    const rot_in = if (opts.prerotated) x else scratch;

    if (r.grouped) {
        a.splits = 1;
        e.setPipeline(p.sgmm_prefill_64);
        bind(e, rot_in, 0);
        bind(e, scratch, 1);
        bind(e, sums, 2);
        e.setValue(a, 3);
        bind(e, routes, 4);
        bind(e, experts.descriptors, 5);
        e.setBuffer(p.codebook_table, 0, 6);
        e.dispatchGroups(.{ .width = a.n / 64, .height = (@as(usize, a.rows) + 63) / 64 }, .{ .width = 256 });
        e.barrier();
    } else {
        const use_moe128 = opts.force_moe128 orelse p.prefer_moe128;
        const can_plan = a.rows <= fast.moe_plan_max_rows and
            (a.rows >= 15 or opts.force_bucketed) and
            scratch.buffer.length() >= scratch.offset + partials_off + fast.moe_plan_bytes;
        if (use_moe128 and can_plan) {
            a.splits = 128;
            e.setPipeline(p.moe_plan);
            bind(e, routes, 0);
            bind(e, experts.descriptors, 1);
            bind(e, partials, 2);
            e.setValue(a, 3);
            e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
            e.barrier();
            inline for (0..6) |bi| {
                e.setPipeline(p.moe128_buckets[bi]);
                bind(e, rot_in, 0);
                bind(e, experts.descriptors, 1);
                bind(e, partials, 2);
                bind(e, sums, 3);
                e.setValue(a, 4);
                e.setBuffer(p.codebook_table, 0, 5);
                e.dispatchIndirect(partials.buffer, partials.offset + bi * 16, .{ .width = 512 });
            }
            e.barrier();
        } else if (!use_moe128 and can_plan) {
            a.splits = 1;
            e.setPipeline(p.moe_plan);
            bind(e, routes, 0);
            bind(e, experts.descriptors, 1);
            bind(e, partials, 2);
            e.setValue(a, 3);
            e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
            e.barrier();
            inline for (0..6) |bi| {
                e.setPipeline(p.moe_buckets[bi]);
                bind(e, rot_in, 0);
                bind(e, experts.descriptors, 1);
                bind(e, partials, 2);
                bind(e, sums, 3);
                e.setValue(a, 4);
                e.setBuffer(p.codebook_table, 0, 5);
                e.dispatchIndirect(partials.buffer, partials.offset + bi * 16, .{ .width = 256 });
            }
            e.barrier();
        } else if (use_moe128) {
            a.splits = 128;
            e.setPipeline(p.moe128_direct);
            bind(e, rot_in, 0);
            bind(e, experts.descriptors, 1);
            bind(e, routes, 2);
            bind(e, sums, 3);
            e.setValue(a, 4);
            e.setBuffer(p.codebook_table, 0, 5);
            e.dispatchGroups(.{ .width = a.n / 128, .height = a.rows }, .{ .width = 512 });
            e.barrier();
        } else {
            a.splits = 1;
            e.setPipeline(p.routed_narrow);
            bind(e, rot_in, 0);
            bind(e, experts.descriptors, 1);
            bind(e, routes, 2);
            bind(e, sums, 3);
            e.setValue(a, 4);
            e.setBuffer(p.codebook_table, 0, 5);
            e.dispatchGroups(.{ .width = a.n / 16, .height = a.rows }, .{ .width = 256 });
            e.barrier();
        }
    }

    if (!opts.no_epilogue) encodeRotateOut(p, e, sums, scratch, scratch, y, a, r, routes, experts.descriptors);
}

/// Multi-row batched-matrix dispatch (`row_step=1` for shared fused gate+up, `row_step=groups` for `wo_a`).
pub fn encodeBatched(p: *const Pipelines, e: mtl.ComputeEncoder, experts: Experts, x: View, y: View, scratch: View, r: Rows, row_step: u32, opts: Options) !void {
    if (r.grouped or experts.count == 0 or r.count % experts.count != 0)
        return encodeIndexed(p, e, experts, x, y, scratch, r, opts);
    const total_r = r.count / experts.count;
    if (total_r < 2) return encodeIndexed(p, e, experts, x, y, scratch, r, opts);
    if (r.routes == null or experts.count > std.math.maxInt(u32)) return error.InvalidExl3Experts;
    try x3.shape(experts.k, experts.n);
    try checkView(experts.descriptors, try std.math.mul(usize, experts.count, @sizeOf(x3.ExpertDescriptor)), 8);

    const pick = dispatch.batchedRowPick(total_r);
    var a = try baseArgs(experts.k, experts.n, r);
    a.indexed = 1;
    a.experts = @intCast(experts.count);
    a.expert_id = row_step;
    const routes = r.routes.?.ids;

    const sums_off = try fast.sumsOffset(experts.k, r.count);
    const partials_off = try fast.partialsOffset(experts.k, experts.n, r.count);
    try checkView(scratch, partials_off, 16);
    const sums = View{ .buffer = scratch.buffer, .offset = scratch.offset + sums_off };

    if (!opts.prerotated) encodeRotateIn(p, e, x, scratch, scratch, a, r, routes, experts.descriptors);
    const rot_in = if (opts.prerotated) x else scratch;

    e.setPipeline(p.batched[pick.idx]);
    bind(e, rot_in, 0);
    bind(e, experts.descriptors, 1);
    bind(e, sums, 2);
    e.setValue(a, 3);
    e.setBuffer(p.codebook_table, 0, 4);
    const depth: usize = (total_r + pick.r - 1) / pick.r;
    e.dispatchGroups(.{ .width = a.n / 16, .height = experts.count, .depth = depth }, .{ .width = 256 });
    e.barrier();

    if (!opts.no_epilogue) encodeRotateOut(p, e, sums, scratch, scratch, y, a, r, routes, experts.descriptors);
}

/// Expands router picks `[rows * picks]` into fused gate+up routes `[2 * rows * picks]` without a trailing barrier.
pub fn encodeGateUpRoutesNoBarrier(p: *const Pipelines, e: mtl.ComputeEncoder, picks: View, fused_ids: View, fused_sources: View, d: GateUpRoutesArgs) void {
    e.setPipeline(p.gateup_routes);
    bind(e, picks, 0);
    bind(e, fused_ids, 1);
    bind(e, fused_sources, 2);
    e.setValue(d, 3);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
}

/// Expands router picks `[rows * picks]` into fused gate+up routes `[2 * rows * picks]` and input row IDs.
pub fn encodeGateUpRoutes(p: *const Pipelines, e: mtl.ComputeEncoder, picks: View, fused_ids: View, fused_sources: View, d: GateUpRoutesArgs) void {
    encodeGateUpRoutesNoBarrier(p, e, picks, fused_ids, fused_sources, d);
    e.barrier();
}

/// Fused MoE epilogue 1 without a trailing barrier (caller batches concurrent dispatches).
pub fn encodeRotSwiGLUPreRotateNoBarrier(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    sums_gate: View,
    sums_up: View,
    weights: View,
    routes: View,
    gateup_routes: View,
    gateup_desc: View,
    down_desc: View,
    rotated: View,
    d: RotSwiGLU,
) void {
    e.setPipeline(p.rot_swiglu_prerotate);
    bind(e, sums_gate, 0);
    bind(e, sums_up, 1);
    bind(e, weights, 2);
    bind(e, routes, 3);
    bind(e, gateup_routes, 4);
    bind(e, gateup_desc, 5);
    bind(e, down_desc, 6);
    bind(e, rotated, 7);
    e.setValue(d, 8);
    const width: usize = (d.k / 128 + 3) / 4;
    e.dispatchGroups(.{ .width = width, .height = d.rows }, .{ .width = 128 });
}

/// Fused MoE epilogue 1: gate/up `rotate_out` + clamped SwiGLU (+ optional E4M3 `act_quant`) + down `rotate_in`.
pub fn encodeRotSwiGLUPreRotate(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    sums_gate: View,
    sums_up: View,
    weights: View,
    routes: View,
    gateup_routes: View,
    gateup_desc: View,
    down_desc: View,
    rotated: View,
    d: RotSwiGLU,
) void {
    encodeRotSwiGLUPreRotateNoBarrier(p, e, sums_gate, sums_up, weights, routes, gateup_routes, gateup_desc, down_desc, rotated, d);
    e.barrier();
}

/// Fused MoE epilogue 2: parallel multi-warp down `rotate_out` + ascending-expert-id combine + shared add.
pub fn encodeRotCombine(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    sums: View,
    shared_down: View,
    route_ids: View,
    down_desc: View,
    y: View,
    d: RotCombine,
) void {
    e.setPipeline(p.rot_combine);
    bind(e, sums, 0);
    bind(e, shared_down, 1);
    bind(e, route_ids, 2);
    bind(e, down_desc, 3);
    bind(e, y, 4);
    e.setValue(d, 5);
    const warps: usize = @max(@as(usize, 1), @min(@as(usize, 8), @as(usize, d.picks)));
    e.dispatchGroups(.{ .width = d.n / 128, .height = d.rows }, .{ .width = warps * 32 });
    e.barrier();
}
