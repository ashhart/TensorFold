//! The shared and routed experts in six overlapped stages: the sequential six barriers, shared beside routed.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const x3_fd = @import("exl3_proj").exl3_fast_decode;
const x3_oz_small = @import("exl3_proj").exl3_ozaki_small;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");

const Ref = glue.Ref;
const Matrix = x3.Matrix;

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

/// The SwiGLU epilogue over two fp32 sums slices `sg` and `su` (also TF_DSV41_EXL3_EXACT's).
pub fn swigluSums(gate_up: *const x3.gate_up.Pipelines, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: x3.View, y: Ref, yq: Ref, sg: x3.View, su: x3.View, rows: u32, limit: f32) !void {
    const r: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n };
    const ag = try x3.matrixArgs(w1, in, view(y), sg, r);
    const au = try x3.matrixArgs(w3, in, view(yq), su, r);
    e.setPipeline(gate_up.swiglu);
    bindView(e, sg, 0);
    bindView(e, su, 1);
    bindView(e, w1.svh, 2);
    bindView(e, w3.svh, 3);
    bindView(e, w1.bias orelse w1.svh, 4);
    bindView(e, w3.bias orelse w3.svh, 5);
    bindView(e, view(y), 6);
    bindView(e, view(yq), 7);
    e.setValue(ag, 8);
    e.setValue(au, 9);
    e.setValue(limit, 10);
    e.dispatchGroups(.{ .width = w1.n / 128, .height = rows }, .{ .width = 32 });
}

fn bindView(e: mtl.ComputeEncoder, v: x3.View, index: usize) void {
    e.setBuffer(v.buffer, v.offset, index);
}

fn encodeSharedRaw(fd: *const x3_fd.Pipelines, oz_small: ?*const x3_oz_small.Pipelines, e: mtl.ComputeEncoder, m: Matrix, in: x3.View, sums: x3.View, rows: u32, slot: usize) !u32 {
    if (oz_small) |os| if (x3_oz_small.eligible(m, rows)) {
        const ep = os.nextEpoch();
        try x3_oz_small.encodeSumsRaw(os, e, m, in, sums, rows, slot, ep);
        return ep;
    };
    try x3_fd.encodeSums(fd, e, m, in, sums, rows);
    return 0;
}

/// Routed pass as the fast encoder dispatches it: 32-column tiles when eligible, else 16, then a barrier.
fn routedPass(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: x3.View, descriptors: x3.View, routes: x3.View, sums: x3.View, a: x3_fast.FastArgs) void {
    const wide = x3_fast.encode.routed32_default and a.n % 32 == 0;
    e.setPipeline(if (wide) fp.routed_narrow32 else fp.routed_narrow);
    bindView(e, rot, 0);
    bindView(e, descriptors, 1);
    bindView(e, routes, 2);
    bindView(e, sums, 3);
    e.setValue(a, 4);
    bindView(e, viewBuf(fp.codebook_table), 5);
    e.dispatchGroups(.{ .width = if (wide) a.n / 32 else a.n / 16, .height = a.rows }, .{ .width = 256 });
    e.barrier();
}

/// Enqueues the coalesced multi-row plan for `routes`; the next rotate_in's barrier closes it.
fn planMulti(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, descriptors: x3.View, routes: x3.View, plan: x3.View, a: x3_fast.FastArgs) void {
    e.setPipeline(fp.moe_multi_plan);
    bindView(e, routes, 0);
    bindView(e, descriptors, 1);
    bindView(e, plan, 2);
    e.setValue(a, 3);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
}

/// The coalesced multi-row routed pass: five indirect buckets and one trailing barrier.
fn routedPassMulti(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: x3.View, descriptors: x3.View, plan: x3.View, sums: x3.View, a: x3_fast.FastArgs) void {
    inline for (0..5) |bi| {
        e.setPipeline(fp.moe_multi_buckets[bi]);
        bindView(e, rot, 0);
        bindView(e, descriptors, 1);
        bindView(e, plan, 2);
        bindView(e, sums, 3);
        e.setValue(a, 4);
        bindView(e, viewBuf(fp.codebook_table), 5);
        e.dispatchIndirect(plan.buffer, plan.offset + bi * 16, .{ .width = 256 });
    }
    e.barrier();
}

/// The routed pass's rotate_in over the expanded gate/up routes, with the trailing barrier encodeRotateIn emits.
fn rotateInRouted(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, x: x3.View, su: x3.View, rot: x3.View, a: x3_fast.FastArgs, r: x3_fast.Rows, routes: x3.View, descriptors: x3.View) void {
    e.setPipeline(fp.rotate_in);
    bindView(e, x, 0);
    bindView(e, su, 1);
    bindView(e, rot, 2);
    e.setValue(a, 3);
    bindView(e, r.input_ids orelse rot, 4);
    bindView(e, routes, 5);
    bindView(e, descriptors, 6);
    const width: usize = (a.k / 128 + 3) / 4;
    e.dispatchGroups(.{ .width = width, .height = a.rows }, .{ .width = 128 });
    e.barrier();
}

fn viewBuf(b: mtl.Buffer) x3.View {
    return .{ .buffer = b, .offset = 0 };
}

/// The shared w1/w3 sum slices at the top of the decode lane's scratch.
pub const SharedViews = struct { sg: x3.View, su: x3.View };

const FastLayout = struct {
    slots: usize,
    gu_slots: usize,
    plan_tail: usize,
    plan_off: usize,
    routes_bytes: usize,
    fast_need: usize,
    gu_stride: usize,
    tail: usize,
    gu_sums_off: usize,
    dn_sums_off: usize,
};

/// The routed tail plus the shared slices above it. Pure arithmetic; no encoder state.
fn fastLayout(w1: Matrix, w2: Matrix, rows: u32, hidden: u32, expert_width: u32, topk: u32, scratch: Ref) !FastLayout {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fast_need = plan_tail + 2 * routes_bytes;
    const gu_stride = x3_fast.align16(@as(usize, rows) * w1.n * 4);
    const gu_scratch = try x3.scratchBytes(hidden, w1.n, rows);
    const shared_need = @max(gu_stride + gu_scratch, x3_fast.align16(@as(usize, rows) * w2.n * 4));
    const len = scratch.buf.length() -| scratch.off;
    if (len < shared_need) return error.ScratchTooSmall;
    const tail = (len - shared_need) & ~@as(usize, 15);
    return .{
        .slots = slots,
        .gu_slots = gu_slots,
        .plan_tail = plan_tail,
        .plan_off = plan_tail - x3_fast.moe_plan_bytes,
        .routes_bytes = routes_bytes,
        .fast_need = fast_need,
        .gu_stride = gu_stride,
        .tail = tail,
        .gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots),
        .dn_sums_off = try x3_fast.sumsOffset(expert_width, slots),
    };
}

/// Whether every fast-decode constraint holds, including the routed tail fitting below the shared slices.
pub fn eligible(w1: Matrix, w3: Matrix, w2: Matrix, rows: u32, hidden: u32, expert_width: u32, topk: u32, scratch: Ref) bool {
    if (rows == 0 or topk == 0 or rows > 8) return false;
    if (!x3_fd.eligible(w1, rows) or !x3_fd.eligible(w3, rows) or !x3_fd.eligible(w2, rows)) return false;
    if (w1.k != hidden or w3.k != hidden or w1.n != expert_width or w3.n != expert_width) return false;
    if (w2.k != expert_width or w2.n != hidden) return false;
    if (w1.n != w3.n or w1.n % 128 != 0 or w2.n % 128 != 0) return false;
    const l = fastLayout(w1, w2, rows, hidden, expert_width, topk, scratch) catch return false;
    return l.fast_need <= l.tail;
}

/// The shared slices `encodeSums` writes for w1 and w3 in the overlapped fast-decode schedule.
pub fn sharedViews(w1: Matrix, w2: Matrix, rows: u32, hidden: u32, expert_width: u32, topk: u32, scratch: Ref) !SharedViews {
    const l = try fastLayout(w1, w2, rows, hidden, expert_width, topk, scratch);
    if (l.fast_need > l.tail) return error.ScratchTooSmall;
    return .{
        .sg = .{ .buffer = scratch.buf, .offset = scratch.off + l.tail },
        .su = .{ .buffer = scratch.buf, .offset = scratch.off + l.tail + l.gu_stride },
    };
}

/// Shared and routed experts overlap in six stages, preserving the sequential path's six barriers.
pub fn moeFastDecode(
    fd: *const x3_fd.Pipelines,
    fp: *const x3_fast.Pipelines,
    proj: *const x3.Pipelines,
    gate_up: *const x3.gate_up.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    w2: Matrix,
    t: xe.Tables,
    in: Ref,
    picks: Ref,
    wts: Ref,
    sact: Ref,
    sactq: Ref,
    sout: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
) !void {
    return moeFastDecodeWith(fd, null, fp, proj, gate_up, e, w1, w3, w2, t, in, picks, wts, sact, sactq, sout, out, scratch, rows, hidden, expert_width, topk, limit);
}

pub fn moeFastDecodeWith(
    fd: *const x3_fd.Pipelines,
    oz_small: ?*const x3_oz_small.Pipelines,
    fp: *const x3_fast.Pipelines,
    proj: *const x3.Pipelines,
    gate_up: *const x3.gate_up.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    w2: Matrix,
    t: xe.Tables,
    in: Ref,
    picks: Ref,
    wts: Ref,
    sact: Ref,
    sactq: Ref,
    sout: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
) !void {
    if (rows == 0 or topk == 0 or rows > 8) return error.UnsupportedExl3FastDecode;
    if (!x3_fd.eligible(w1, rows) or !x3_fd.eligible(w3, rows) or !x3_fd.eligible(w2, rows)) return error.UnsupportedExl3FastDecode;
    if (w1.n % 128 != 0 or w2.n % 128 != 0 or w1.n != w3.n) return error.UnsupportedExl3FastDecode;
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    // the routed side's layout is the sequential path's, so the shared side takes the tail above it
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
    const plan_off = plan_tail - x3_fast.moe_plan_bytes;
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fast_need = plan_tail + 2 * routes_bytes;
    // w1 and w3 each need a projection's scratch: their sums at the tail's start and the second slice above them
    const gu_stride = x3_fast.align16(@as(usize, rows) * w1.n * 4);
    const gu_scratch = try x3.scratchBytes(hidden, w1.n, rows);
    const shared_need = @max(gu_stride + gu_scratch, x3_fast.align16(@as(usize, rows) * w2.n * 4));
    const len = scratch.buf.length() -| scratch.off;
    if (len < shared_need) return error.ScratchTooSmall;
    const tail = (len - shared_need) & ~@as(usize, 15);
    if (fast_need > tail) return error.ScratchTooSmall;

    const base = view(scratch);
    const sg: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + tail };
    const su: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + tail + gu_stride };
    const gate_desc: x3.View = .{ .buffer = t.gate.buf, .offset = t.gate.off };
    const down_desc: x3.View = .{ .buffer = t.down.buf, .offset = t.down.off };
    const fused_ids = view(at(scratch, plan_tail));
    const fused_sources = view(at(scratch, plan_tail + routes_bytes));
    const gu_plan = view(at(scratch, plan_off));
    const dn_plan = view(at(scratch, plan_off + 4096));
    const use_multi = rows >= 2 and gu_slots <= 128 and slots <= 128;
    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const dn_sums_off = try x3_fast.sumsOffset(expert_width, slots);
    const gu_sums_gate: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + gu_sums_off };
    const gu_sums_up: x3.View = .{ .buffer = scratch.buf, .offset = gu_sums_gate.offset + slots * expert_width * 4 };
    const dn_sums: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + dn_sums_off };

    const oz_gu: ?*const x3_oz_small.Pipelines = if (oz_small) |os|
        if (x3_oz_small.eligible(w1, rows) and x3_oz_small.eligible(w3, rows)) os else null
    else
        null;
    // stage 1: the shared w1 and w3 sums beside the routes' expansion, closed by its own trailing barrier
    const ep_w1 = try encodeSharedRaw(fd, oz_gu, e, w1, view(in), sg, rows, 0);
    const ep_w3 = try encodeSharedRaw(fd, oz_gu, e, w3, view(in), su, rows, 1);
    x3_fast.encode.encodeGateUpRoutes(fp, e, view(picks), fused_ids, fused_sources, .{
        .rows = rows,
        .picks = topk,
        .experts = t.count,
    });
    // stage 2: shared SwiGLU (with inline rare-row fixup) beside routed gate/up, zero extra barrier
    if (ep_w1 != 0 and ep_w3 != 0) {
        try x3_oz_small.encodeSwiGLU(oz_small.?, e, w1, w3, view(in), sg, su, view(sact), view(sactq), rows, limit, 0, ep_w1, 1, ep_w3);
    } else {
        try swigluSums(gate_up, e, w1, w3, view(in), sact, sactq, sg, su, rows, limit);
    }
    const a_gu: x3_fast.FastArgs = .{
        .k = @intCast(hidden),
        .n = @intCast(expert_width),
        .rows = @intCast(gu_slots),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 1,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = t.count * 2,
        .splits = 1,
        .x_stride = hidden,
        .y_stride = expert_width,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    const a_dn: x3_fast.FastArgs = .{
        .k = @intCast(expert_width),
        .n = @intCast(hidden),
        .rows = @intCast(slots),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = t.count,
        .splits = 1,
        .x_stride = expert_width,
        .y_stride = hidden,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    if (use_multi) {
        planMulti(fp, e, gate_desc, fused_ids, gu_plan, a_gu);
        planMulti(fp, e, down_desc, view(picks), dn_plan, a_dn);
    }
    rotateInRouted(fp, e, view(in), base, base, a_gu, .{
        .count = gu_slots,
        .x_stride = hidden,
        .y_stride = expert_width,
        .input_ids = fused_sources,
        .input_rows = rows,
        .output_rows = gu_slots,
        .routes = .{ .ids = fused_ids, .repeat = 1 },
    }, fused_ids, gate_desc);

    // stage 3: the shared w2 sums beside the routed gate and up, then one barrier
    const ep_w2 = try encodeSharedRaw(fd, oz_small, e, w2, view(sactq), sg, rows, 0);
    if (use_multi) routedPassMulti(fp, e, base, gate_desc, gu_plan, gu_sums_gate, a_gu) else routedPass(fp, e, base, gate_desc, fused_ids, gu_sums_gate, a_gu);
    x3_fast.encode.encodeRotSwiGLUPreRotate(fp, e, gu_sums_gate, gu_sums_up, view(wts), view(picks), fused_ids, gate_desc, down_desc, base, .{
        .rows = @intCast(slots),
        .k = expert_width,
        .weighted = 1,
        .experts = t.count,
        .gateup_experts = t.count * 2,
        .up_row_off = @intCast(slots),
        .act_quant = 1,
        .limit = limit,
    });

    // stage 4: shared w2 rotate_out (inline rare-row fixup) beside routed SwiGLU/PreRotate, zero extra barrier
    if (ep_w2 != 0) {
        try x3_oz_small.encodeRotOut(oz_small.?, e, w2, view(sactq), sg, view(sout), rows, false, 0, ep_w2);
    } else {
        try x3_fd.rotateOut(proj, e, w2, sg, view(sout), rows, false);
    }

    // stage 5: the routed down, closed by its own trailing barrier
    if (use_multi) routedPassMulti(fp, e, base, down_desc, dn_plan, dn_sums, a_dn) else routedPass(fp, e, base, down_desc, view(picks), dn_sums, a_dn);

    // stage 6: the combine over both halves, closed by its trailing barrier
    x3_fast.encode.encodeRotCombine(fp, e, dn_sums, view(sout), view(picks), down_desc, view(out), .{
        .rows = rows,
        .n = hidden,
        .picks = topk,
        .experts = t.count,
        .shared_stride = hidden,
        .y_stride = hidden,
        .has_shared = 1,
    });
}

/// Fast decode from the shared SwiGLU onward. Wave 1 has published w1, Wave 2 has published w3 and the routes.
pub fn moeFastDecodeRest(
    fd: *const x3_fd.Pipelines,
    fp: *const x3_fast.Pipelines,
    proj: *const x3.Pipelines,
    gate_up: *const x3.gate_up.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    w2: Matrix,
    t: xe.Tables,
    in: Ref,
    picks: Ref,
    wts: Ref,
    sact: Ref,
    sactq: Ref,
    sout: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
) !void {
    return moeFastDecodeRestPost(fd, fp, proj, gate_up, e, w1, w3, w2, t, in, picks, wts, sact, sactq, sout, out, scratch, rows, hidden, expert_width, topk, limit, null);
}

/// moeFastDecodeRest whose combine, given `hc`, also writes the hyper-connection post of its output, one launch.
pub fn moeFastDecodeRestPost(
    fd: *const x3_fd.Pipelines,
    fp: *const x3_fast.Pipelines,
    proj: *const x3.Pipelines,
    gate_up: *const x3.gate_up.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    w2: Matrix,
    t: xe.Tables,
    in: Ref,
    picks: Ref,
    wts: Ref,
    sact: Ref,
    sactq: Ref,
    sout: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    hc: ?x3_fast.encode.HcPost,
) !void {
    return moeFastDecodeRestPostWith(fd, null, fp, proj, gate_up, e, w1, w3, w2, t, in, picks, wts, sact, sactq, sout, out, scratch, rows, hidden, expert_width, topk, limit, hc);
}

pub fn moeFastDecodeRestPostWith(
    fd: *const x3_fd.Pipelines,
    oz_small: ?*const x3_oz_small.Pipelines,
    fp: *const x3_fast.Pipelines,
    proj: *const x3.Pipelines,
    gate_up: *const x3.gate_up.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    w2: Matrix,
    t: xe.Tables,
    in: Ref,
    picks: Ref,
    wts: Ref,
    sact: Ref,
    sactq: Ref,
    sout: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    hc: ?x3_fast.encode.HcPost,
) !void {
    const ep_w1 = if (oz_small) |os| os.takeSharedEpoch(0) else 0;
    const ep_w3 = if (oz_small) |os| os.takeSharedEpoch(1) else 0;
    if (!eligible(w1, w3, w2, rows, hidden, expert_width, topk, scratch)) return error.UnsupportedExl3FastDecode;
    const l = try fastLayout(w1, w2, rows, hidden, expert_width, topk, scratch);
    const base = view(scratch);
    const sg: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + l.tail };
    const su: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + l.tail + l.gu_stride };
    const gate_desc: x3.View = .{ .buffer = t.gate.buf, .offset = t.gate.off };
    const down_desc: x3.View = .{ .buffer = t.down.buf, .offset = t.down.off };
    const fused_ids = view(at(scratch, l.plan_tail));
    const fused_sources = view(at(scratch, l.plan_tail + l.routes_bytes));
    const gu_plan = view(at(scratch, l.plan_off));
    const dn_plan = view(at(scratch, l.plan_off + 4096));
    const use_multi = rows >= 2 and l.gu_slots <= 128 and l.slots <= 128;
    const gu_sums_gate: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + l.gu_sums_off };
    const gu_sums_up: x3.View = .{ .buffer = scratch.buf, .offset = gu_sums_gate.offset + l.slots * expert_width * 4 };
    const dn_sums: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + l.dn_sums_off };
    const a_gu: x3_fast.FastArgs = .{
        .k = @intCast(hidden),
        .n = @intCast(expert_width),
        .rows = @intCast(l.gu_slots),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 1,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = t.count * 2,
        .splits = 1,
        .x_stride = hidden,
        .y_stride = expert_width,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    const a_dn: x3_fast.FastArgs = .{
        .k = @intCast(expert_width),
        .n = @intCast(hidden),
        .rows = @intCast(l.slots),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = t.count,
        .splits = 1,
        .x_stride = expert_width,
        .y_stride = hidden,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };

    // Wave 3: shared SwiGLU (inline rare-row fixup) and route expansion share the barrier after them.
    if (ep_w1 != 0 and ep_w3 != 0) {
        try x3_oz_small.encodeSwiGLU(oz_small.?, e, w1, w3, view(in), sg, su, view(sact), view(sactq), rows, limit, 0, ep_w1, 1, ep_w3);
    } else {
        try swigluSums(gate_up, e, w1, w3, view(in), sact, sactq, sg, su, rows, limit);
    }
    x3_fast.encode.encodeGateUpRoutes(fp, e, view(picks), fused_ids, fused_sources, .{
        .rows = rows,
        .picks = topk,
        .experts = t.count,
    });

    // Wave 4: shared w2 sums beside the routed rotate_in, closed by its trailing barrier.
    const ep_w2 = try encodeSharedRaw(fd, oz_small, e, w2, view(sactq), sg, rows, 0);
    if (use_multi) {
        planMulti(fp, e, gate_desc, fused_ids, gu_plan, a_gu);
        planMulti(fp, e, down_desc, view(picks), dn_plan, a_dn);
    }
    rotateInRouted(fp, e, view(in), base, base, a_gu, .{
        .count = l.gu_slots,
        .x_stride = hidden,
        .y_stride = expert_width,
        .input_ids = fused_sources,
        .input_rows = rows,
        .output_rows = l.gu_slots,
        .routes = .{ .ids = fused_ids, .repeat = 1 },
    }, fused_ids, gate_desc);

    // Wave 5: shared w2 rotate_out (inline rare-row fixup) beside routed gate/up (zero extra barrier).
    if (ep_w2 != 0) {
        try x3_oz_small.encodeRotOut(oz_small.?, e, w2, view(sactq), sg, view(sout), rows, false, 0, ep_w2);
    } else {
        try x3_fd.rotateOut(proj, e, w2, sg, view(sout), rows, false);
    }
    if (use_multi) routedPassMulti(fp, e, base, gate_desc, gu_plan, gu_sums_gate, a_gu) else routedPass(fp, e, base, gate_desc, fused_ids, gu_sums_gate, a_gu);

    // Wave 6: routed SwiGLU/down rotate_in.
    x3_fast.encode.encodeRotSwiGLUPreRotate(fp, e, gu_sums_gate, gu_sums_up, view(wts), view(picks), fused_ids, gate_desc, down_desc, base, .{
        .rows = @intCast(l.slots),
        .k = expert_width,
        .weighted = 1,
        .experts = t.count,
        .gateup_experts = t.count * 2,
        .up_row_off = @intCast(l.slots),
        .act_quant = 1,
        .limit = limit,
    });

    // Wave 7: the routed down, then the combine over both halves.
    if (use_multi) routedPassMulti(fp, e, base, down_desc, dn_plan, dn_sums, a_dn) else routedPass(fp, e, base, down_desc, view(picks), dn_sums, a_dn);
    x3_fast.encode.encodeRotCombineTail(fp, e, dn_sums, view(sout), view(picks), down_desc, view(out), hc, .{
        .rows = rows,
        .n = hidden,
        .picks = topk,
        .experts = t.count,
        .shared_stride = hidden,
        .y_stride = hidden,
        .has_shared = 1,
    });
}
