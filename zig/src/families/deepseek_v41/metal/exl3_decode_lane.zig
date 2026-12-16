//! The shared and routed experts in six overlapped stages: the sequential six barriers, shared beside routed.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const x3_fd = @import("exl3_proj").exl3_fast_decode;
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

fn swigluSums(gate_up: *const x3.gate_up.Pipelines, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: x3.View, y: Ref, yq: Ref, sg: x3.View, su: x3.View, rows: u32, limit: f32) !void {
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

/// The routed pass exactly as the fast encoder dispatches it: 16-column tiles over the slots, then its barrier.
fn routedPass(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: x3.View, descriptors: x3.View, routes: x3.View, sums: x3.View, a: x3_fast.FastArgs) void {
    e.setPipeline(fp.routed_narrow);
    bindView(e, rot, 0);
    bindView(e, descriptors, 1);
    bindView(e, routes, 2);
    bindView(e, sums, 3);
    e.setValue(a, 4);
    bindView(e, viewBuf(fp.codebook_table), 5);
    e.dispatchGroups(.{ .width = a.n / 16, .height = a.rows }, .{ .width = 256 });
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

/// The shared and routed experts in six overlapped stages: the sequential path's six barriers, shared beside routed.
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
    if (rows == 0 or topk == 0 or rows > 8) return error.UnsupportedExl3FastDecode;
    if (!x3_fd.eligible(w1, rows) or !x3_fd.eligible(w3, rows) or !x3_fd.eligible(w2, rows)) return error.UnsupportedExl3FastDecode;
    if (w1.n % 128 != 0 or w2.n % 128 != 0 or w1.n != w3.n) return error.UnsupportedExl3FastDecode;
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    // the routed side's layout is the sequential path's, so the shared side takes the tail above it
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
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
    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const dn_sums_off = try x3_fast.sumsOffset(expert_width, slots);
    const gu_sums_gate: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + gu_sums_off };
    const gu_sums_up: x3.View = .{ .buffer = scratch.buf, .offset = gu_sums_gate.offset + slots * expert_width * 4 };
    const dn_sums: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + dn_sums_off };

    // stage 1: the shared w1 and w3 sums beside the routes' expansion, closed by its own trailing barrier
    try x3_fd.encodeSums(fd, e, w1, view(in), sg, rows);
    try x3_fd.encodeSums(fd, e, w3, view(in), su, rows);
    x3_fast.encode.encodeGateUpRoutes(fp, e, view(picks), fused_ids, fused_sources, .{
        .rows = rows,
        .picks = topk,
        .experts = t.count,
    });

    // stage 2: the shared SwiGLU beside the routed gate/up, closed by the routed pass's own trailing barrier
    try swigluSums(gate_up, e, w1, w3, view(in), sact, sactq, sg, su, rows, limit);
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
    try x3_fd.encodeSums(fd, e, w2, view(sactq), sg, rows);
    routedPass(fp, e, base, gate_desc, fused_ids, gu_sums_gate, a_gu);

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

    // stage 4: the shared w2 rotate_out beside the routed SwiGLU and down rotate_in, closed by its trailing barrier
    try x3_fd.rotateOut(proj, e, w2, sg, view(sout), rows, false);

    // stage 5: the routed down, closed by its own trailing barrier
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
    routedPass(fp, e, base, down_desc, view(picks), dn_sums, a_dn);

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
