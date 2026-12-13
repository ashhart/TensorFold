//! DeepSeek-V4.1 Metal 4 NAX EXL3 helpers: concurrent dense projection waves and direct-L1 bucketed routed MoE.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const x3_nax = @import("exl3_proj").exl3_nax;
const x3_nax_moe = @import("exl3_proj").exl3_nax_moe;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");
const gf = @import("gate_fast.zig");
const fused = @import("fused.zig");

const Ref = glue.Ref;
const Matrix = x3.Matrix;

pub const NaxEntry = struct {
    kind: x3_nax.FastKind,
    buf: mtl.Buffer,
    off: usize,
};

pub const WaveItem = struct {
    m: Matrix,
    in: Ref,
    out: Ref,
    f32_out: bool = false,
};

/// Maximum rows per NAX routed MoE chunk (512 rows x topk<=8 <= 4096 slots).
pub const nax_moe_max_rows: u32 = 512;

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

pub fn trellisKey(m: Matrix) u64 {
    return m.trellis.buffer.gpuAddress() + m.trellis.offset;
}

/// Runs up to 16 dense EXL3 projections concurrently in 3 NAX waves; returns false for sequential fallback.
pub fn tryProjWave(
    fp: *const x3_fast.Pipelines,
    np: *const x3_nax.Pipelines,
    map: *const std.AutoHashMapUnmanaged(u64, NaxEntry),
    e: mtl.ComputeEncoder,
    items: []const WaveItem,
    rows: u32,
    scratch: Ref,
) !bool {
    if (items.len < 2 or items.len > 16 or rows == 0 or rows > 256) return false;
    var entries: [16]NaxEntry = undefined;
    var offs: [16]usize = undefined;
    var sum_offs: [16]usize = undefined;
    const avail = scratch.buf.length() -| scratch.off;
    var cur: usize = 0;

    for (items, 0..) |it, i| {
        entries[i] = map.get(trellisKey(it.m)) orelse return false;
        offs[i] = cur;
        sum_offs[i] = try x3_fast.sumsOffset(it.m.k, rows);
        const need = std.mem.alignForward(usize, try x3_fast.partialsOffset(it.m.k, it.m.n, rows), 256);
        if (cur + need > avail) return false;
        cur += need;
    }

    // Wave 1: all rotate_in dispatches concurrently -> 1 barrier.
    for (items, 0..) |it, i| {
        const rs: x3.Rows = .{ .count = rows, .x_stride = it.m.k, .y_stride = it.m.n, .output = if (it.f32_out) .f32 else .bf16 };
        try x3_fast.encode.encodeDenseRotateInNoBarrier(fp, e, it.m, view(it.in), view(at(scratch, offs[i])), rs);
    }
    e.barrier();

    // Wave 2: all Metal 4 NAX matmuls concurrently -> 1 barrier.
    for (items, 0..) |it, i| {
        const sv = view(at(scratch, offs[i]));
        const sums = view(at(scratch, offs[i] + sum_offs[i]));
        np.encodeMatmulNoBarrier(e, it.m, entries[i].kind, entries[i].buf, entries[i].off, sv, sums, rows);
    }
    e.barrier();

    // Wave 3: all rotate_out dispatches concurrently -> 1 barrier.
    for (items, 0..) |it, i| {
        const rs: x3.Rows = .{ .count = rows, .x_stride = it.m.k, .y_stride = it.m.n, .output = if (it.f32_out) .f32 else .bf16 };
        const sums = view(at(scratch, offs[i] + sum_offs[i]));
        try x3_fast.encode.encodeDenseRotateOutNoBarrier(fp, e, it.m, sums, view(it.out), rs);
    }
    e.barrier();
    return true;
}

/// Scratch bytes needed by `expertsNax` for `slots = rows * topk`.
pub fn naxMoeScratchBytes(hidden: usize, expert_width: usize, slots: usize) !usize {
    if (slots == 0) return error.InvalidExl3Rows;
    const gu_slots = try std.math.mul(usize, slots, 2);
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const tail_off = @max(gu_part, dn_part);
    const routes_bytes = x3_fast.align16(try std.math.mul(usize, gu_slots, 4));
    return std.math.add(usize, tail_off, routes_bytes * 2 + x3_nax_moe.planBytes(slots));
}

/// True when `t` and `(hidden, expert_width, topk, rows)` satisfy Metal 4 NAX routed MoE preconditions.
pub fn canNaxExperts(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32, scratch_bytes: usize) bool {
    if (rows == 0 or rows > nax_moe_max_rows or topk == 0 or topk > 8) return false;
    if (t.count == 0 or t.count > 512 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id) return false;
    const expected_up_off = t.gate.off + @as(usize, t.count) * @sizeOf(x3.ExpertDescriptor);
    if (t.up.off != expected_up_off) return false;
    const slots = @as(usize, rows) * topk;
    const gu_sums_off = x3_fast.sumsOffset(hidden, 2 * slots) catch return false;
    if (slots * expert_width * 2 > gu_sums_off) return false;
    const need = naxMoeScratchBytes(hidden, expert_width, slots) catch return false;
    return need <= scratch_bytes;
}

/// Metal 4 NAX direct-L1 bucketed routed MoE with fused rot_swiglu_prerotate and rot_combine.
pub fn expertsNax(
    fp: *const x3_fast.Pipelines,
    nm: *const x3_nax_moe.Pipelines,
    kind: x3_nax_moe.MoeKind,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
) !void {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const tail_off = @max(gu_part, dn_part);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fused_ids = at(scratch, tail_off);
    const fused_sources = at(scratch, tail_off + routes_bytes);
    const plan = at(scratch, tail_off + routes_bytes * 2);
    const mode = x3_nax_moe.modeFor(rows);

    // Gate+up route expansion and expert bucketing read only `picks` and write disjoint scratch tails.
    x3_fast.encode.encodeGateUpRoutesNoBarrier(fp, e, view(picks), view(fused_ids), view(fused_sources), .{
        .rows = rows,
        .picks = topk,
        .experts = t.count,
    });
    nm.encodeBucketNoBarrier(e, view(picks), view(plan), @intCast(slots), t.count, expert_width, hidden, mode);
    e.barrier();

    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    try x3_fast.encode.encodeIndexedRotateIn(fp, e, .{
        .descriptors = gate_desc,
        .count = @as(usize, t.count) * 2,
        .k = hidden,
        .n = expert_width,
    }, view(in), view(scratch), .{
        .count = gu_slots,
        .x_stride = hidden,
        .y_stride = expert_width,
        .input_ids = view(fused_sources),
        .input_rows = rows,
        .output_rows = gu_slots,
        .routes = .{ .ids = view(fused_ids), .repeat = 1 },
    });

    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const gu_sums_gate = at(scratch, gu_sums_off);
    const gu_sums_up = at(gu_sums_gate, slots * expert_width * 4);
    nm.encodeMatmul(e, kind, view(scratch), gate_desc, view(plan), view(gu_sums_gate), @intCast(slots), hidden, expert_width, t.count, mode, true);

    x3_fast.encode.encodeRotSwiGLUPreRotate(
        fp,
        e,
        view(gu_sums_gate),
        view(gu_sums_up),
        view(wts),
        view(picks),
        view(fused_ids),
        gate_desc,
        down_desc,
        view(scratch),
        .{
            .rows = @intCast(slots),
            .k = expert_width,
            .weighted = 1,
            .experts = t.count,
            .gateup_experts = t.count * 2,
            .up_row_off = @intCast(slots),
            .act_quant = 1,
            .limit = limit,
        },
    );

    const dn_sums_off = try x3_fast.sumsOffset(expert_width, slots);
    const dn_sums = at(scratch, dn_sums_off);
    nm.encodeMatmul(e, kind, view(scratch), down_desc, view(plan), view(dn_sums), @intCast(slots), expert_width, hidden, t.count, mode, false);

    x3_fast.encode.encodeRotCombine(
        fp,
        e,
        view(dn_sums),
        view(shared_down),
        view(picks),
        down_desc,
        view(out),
        .{
            .rows = rows,
            .n = hidden,
            .picks = topk,
            .experts = t.count,
            .shared_stride = hidden,
            .y_stride = hidden,
            .has_shared = @intFromBool(has_shared),
        },
    );
}

pub const HcPost = struct {
    res: Ref,
    post: Ref,
    comb: Ref,
    out: Ref,
};

const WoGroup = extern struct {
    su: u64 = 0,
    sv: u64 = 0,
    bias: u64 = 0,
    rot_off: u64 = 0,
    sum_off: u64 = 0,
    su_signs: u32 = 0,
    sv_signs: u32 = 0,
    has_bias: u32 = 0,
    pad: u32 = 0,
};

const WoArgs = extern struct {
    rows: u32,
    kg: u32,
    ol: u32,
    groups: u32,
    wob_su: u64,
    wob_su_signs: u32,
    pad0: u32 = 0,
    g: [16]WoGroup = @splat(.{}),
};

comptime {
    std.debug.assert(@sizeOf(WoGroup) == 56 and @sizeOf(WoArgs) == 928);
}

/// Fused attention output: actq+wo_a rotate_in -> G wo_a NAX -> wo_a rotate_out+actq+wo_b rotate_in -> wo_b NAX+out.
pub fn tryFusedOutputNax(
    fp: *const x3_fast.Pipelines,
    np: *const x3_nax.Pipelines,
    map: *const std.AutoHashMapUnmanaged(u64, NaxEntry),
    e: mtl.ComputeEncoder,
    o_in: Ref,
    wo_a: []const ?Matrix,
    wo_b: Matrix,
    aout: Ref,
    rows: u32,
    scratch: Ref,
) !bool {
    const G = wo_a.len;
    if (G == 0 or G > 16 or rows == 0 or rows > 256) return false;
    const ne_b = map.get(trellisKey(wo_b)) orelse return false;
    var mats: [16]Matrix = undefined;
    var entries: [16]NaxEntry = undefined;
    const kg = (wo_a[0] orelse return false).k;
    const ol = (wo_a[0] orelse return false).n;
    if (kg % 128 != 0 or ol % 128 != 0 or wo_b.k != G * ol) return false;

    const avail = scratch.buf.length() -| scratch.off;
    var cur: usize = 0;
    var args: WoArgs = .{
        .rows = rows,
        .kg = @intCast(kg),
        .ol = @intCast(ol),
        .groups = @intCast(G),
        .wob_su = wo_b.suh.buffer.gpuAddress() + wo_b.suh.offset,
        .wob_su_signs = @intFromBool(wo_b.suh_format == .packed_signs),
    };
    var offs: [16]usize = undefined;
    var sum_offs: [16]usize = undefined;
    for (wo_a, 0..) |om, gi| {
        const m = om orelse return false;
        if (m.k != kg or m.n != ol) return false;
        entries[gi] = map.get(trellisKey(m)) orelse return false;
        mats[gi] = m;
        offs[gi] = cur;
        sum_offs[gi] = try x3_fast.sumsOffset(m.k, rows);
        const need = std.mem.alignForward(usize, try x3_fast.partialsOffset(m.k, m.n, rows), 256);
        args.g[gi] = .{
            .su = m.suh.buffer.gpuAddress() + m.suh.offset,
            .sv = m.svh.buffer.gpuAddress() + m.svh.offset,
            .bias = if (m.bias) |b| b.buffer.gpuAddress() + b.offset else 0,
            .rot_off = scratch.off + cur,
            .sum_off = scratch.off + cur + sum_offs[gi],
            .su_signs = @intFromBool(m.suh_format == .packed_signs),
            .sv_signs = @intFromBool(m.svh_format == .packed_signs),
            .has_bias = @intFromBool(m.bias != null),
        };
        cur += need;
    }
    const wob_rot_off = cur;
    const wob_sum_rel = try x3_fast.sumsOffset(wo_b.k, rows);
    const wob_need = std.mem.alignForward(usize, try x3_fast.partialsOffset(wo_b.k, wo_b.n, rows), 256);
    if (wob_rot_off + wob_need > avail) return false;

    // Stage 1: fused act_quant + transpose + all-group wo_a rotate_in.
    e.setPipeline(fp.woa_actq_rot_in);
    e.setBuffer(o_in.buf, o_in.off, 0);
    e.setBuffer(scratch.buf, 0, 1);
    e.setValue(args, 2);
    e.dispatchGroups(.{ .width = (kg / 128 + 3) / 4, .height = rows, .depth = G }, .{ .width = 128 });
    e.barrier();

    // Stage 2: all G wo_a Metal 4 NAX matmuls concurrently.
    for (0..G) |gi| {
        const sv = view(at(scratch, offs[gi]));
        const sums = view(at(scratch, offs[gi] + sum_offs[gi]));
        np.encodeMatmulNoBarrier(e, mats[gi], entries[gi].kind, entries[gi].buf, entries[gi].off, sv, sums, rows);
    }
    e.barrier();

    // Stage 3: fused all-group wo_a rotate_out + act_quant + transpose + wo_b rotate_in.
    const wob_rot = at(scratch, wob_rot_off);
    const wob_sums = at(wob_rot, wob_sum_rel);
    e.setPipeline(fp.woa_out_actq_wob_in);
    e.setBuffer(scratch.buf, 0, 0);
    e.setBuffer(wob_rot.buf, wob_rot.off, 1);
    e.setValue(args, 2);
    e.dispatchGroups(.{ .width = (ol / 128 + 3) / 4, .height = rows, .depth = G }, .{ .width = 128 });
    e.barrier();

    // Stage 4: wo_b Metal 4 NAX matmul -> rotate_out -> aout.
    np.encodeMatmul(e, wo_b, ne_b.kind, ne_b.buf, ne_b.off, view(wob_rot), view(wob_sums), rows);
    const rs_b: x3.Rows = .{ .count = rows, .x_stride = wo_b.k, .y_stride = wo_b.n, .output = .bf16 };
    try x3_fast.encode.encodeDenseRotateOutNoBarrier(fp, e, wo_b, view(wob_sums), view(aout), rs_b);
    e.barrier();
    return true;
}

/// Arguments for the 8-wave overlapped EXL3 MoE pass (shared expert + router + routed experts).
pub const OverlappedMoe = struct {
    shared: [3]Matrix,
    experts: xe.Tables,
    kind: x3_nax_moe.MoeKind,
    hn2: Ref,
    hq2: Ref,
    gate_w: Ref,
    logits: Ref,
    sact: Ref,
    sactq: Ref,
    sout: Ref,
    mout: Ref,
    scratch: Ref,
    rt: glue.Route,
    route_pipe: mtl.Pipeline,
    fin: ?fused.Mix,
    hc: ?HcPost = null,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    num_experts: u32,
    topk: u32,
    routed_scale: f32,
    limit: f32,
};

/// Runs router, shared expert, and routed MoE (W=8 at rows=1, NAX at rows>=2) in 8 overlapped waves.
pub fn tryOverlappedMoeNax(
    fp: *const x3_fast.Pipelines,
    np: *const x3_nax.Pipelines,
    nm: *const x3_nax_moe.Pipelines,
    gu_pipe: mtl.Pipeline,
    map: *const std.AutoHashMapUnmanaged(u64, NaxEntry),
    gf_pipes: *const gf.Pipelines,
    f_pipes: *const fused.Pipelines,
    e: mtl.ComputeEncoder,
    o: OverlappedMoe,
) !bool {
    if (o.rows == 0 or o.rows > 16) return false;
    const ne1 = map.get(trellisKey(o.shared[0])) orelse return false;
    const ne2 = map.get(trellisKey(o.shared[1])) orelse return false;
    const ne3 = map.get(trellisKey(o.shared[2])) orelse return false;

    const slots: usize = @as(usize, o.rows) * o.topk;
    const gu_slots: usize = slots * 2;
    const moe_need = std.mem.alignForward(usize, try naxMoeScratchBytes(o.hidden, o.expert_width, slots), 256);
    const sh_gu_half = std.mem.alignForward(usize, try x3.scratchBytes(o.hidden, o.expert_width, o.rows), 256);
    const sh_w2_need = std.mem.alignForward(usize, try x3.scratchBytes(o.expert_width, o.hidden, o.rows), 256);
    const sh_need = @max(sh_gu_half * 2, sh_w2_need);
    const avail = o.scratch.buf.length() -| o.scratch.off;
    if (moe_need + sh_need > avail) return false;
    if (!canNaxExperts(o.experts, o.hidden, o.expert_width, o.topk, o.rows, moe_need)) return false;

    const sh_g = at(o.scratch, moe_need);
    const sh_u = at(sh_g, sh_gu_half);
    const rs_gu: x3.Rows = .{ .count = o.rows, .x_stride = o.hidden, .y_stride = o.expert_width };
    const rs_w2: x3.Rows = .{ .count = o.rows, .x_stride = o.expert_width, .y_stride = o.hidden };
    const ag = try x3.matrixArgs(o.shared[0], view(o.hq2), view(o.sact), view(sh_g), rs_gu);
    const au = try x3.matrixArgs(o.shared[2], view(o.hq2), view(o.sactq), view(sh_u), rs_gu);
    const sh_w2_sums = view(at(sh_g, try x3_fast.sumsOffset(o.expert_width, o.rows)));

    const gu_part = try x3_fast.partialsOffset(o.hidden, o.expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(o.expert_width, o.hidden, slots);
    const tail_off = @max(gu_part, dn_part);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fused_ids = at(o.scratch, tail_off);
    const fused_sources = at(o.scratch, tail_off + routes_bytes);
    const plan = at(o.scratch, tail_off + routes_bytes * 2);
    const gate_desc = x3.View{ .buffer = o.experts.gate.buf, .offset = o.experts.gate.off };
    const down_desc = x3.View{ .buffer = o.experts.down.buf, .offset = o.experts.down.off };
    const gu_sums_off = try x3_fast.sumsOffset(o.hidden, gu_slots);
    const gu_sums_gate = at(o.scratch, gu_sums_off);
    const gu_sums_up = at(gu_sums_gate, slots * o.expert_width * 4);
    const dn_sums_off = try x3_fast.sumsOffset(o.expert_width, slots);
    const dn_sums = at(o.scratch, dn_sums_off);
    const mode = x3_nax_moe.modeFor(o.rows);
    const use_m1_w8 = (o.rows == 1) and (o.kind == .mul1_5 or o.kind == .mul1_6 or o.kind == .mul1_8);

    // Wave 1: router gate_fast + shared w1/w3 rotate_in concurrently.
    gf.encodeNoBarrier(gf_pipes, e, .{ .buf = o.hn2.buf, .off = o.hn2.off }, .{ .buf = o.gate_w.buf, .off = o.gate_w.off }, .{ .buf = o.logits.buf, .off = o.logits.off }, .{
        .rows = o.rows,
        .k = o.hidden,
        .n = o.num_experts,
        .x_stride = o.hidden,
        .bf16_w = 1,
    });
    try x3_fast.encode.encodeDenseRotateInNoBarrier(fp, e, o.shared[0], view(o.hq2), view(sh_g), rs_gu);
    try x3_fast.encode.encodeDenseRotateInNoBarrier(fp, e, o.shared[2], view(o.hq2), view(sh_u), rs_gu);
    e.barrier();

    // Wave 2: route + mixFinish + shared w1/w3 NAX matmul concurrently.
    glue.route(o.route_pipe, e, o.rt, o.rows, o.topk, o.routed_scale);
    if (o.fin) |mx| fused.mixFinish(f_pipes, e, mx, o.rows);
    np.encodeMatmulNoBarrier(e, o.shared[0], ne1.kind, ne1.buf, ne1.off, view(sh_g), x3.sumsView(view(sh_g), ag), o.rows);
    np.encodeMatmulNoBarrier(e, o.shared[2], ne3.kind, ne3.buf, ne3.off, view(sh_u), x3.sumsView(view(sh_u), au), o.rows);
    e.barrier();

    // Wave 3: gateup_routes + optional NAX bucket + shared SwiGLU concurrently.
    x3_fast.encode.encodeGateUpRoutesNoBarrier(fp, e, view(o.rt.picks), view(fused_ids), view(fused_sources), .{
        .rows = o.rows,
        .picks = o.topk,
        .experts = o.experts.count,
    });
    if (!use_m1_w8) {
        nm.encodeBucketNoBarrier(e, view(o.rt.picks), view(plan), @intCast(slots), o.experts.count, o.expert_width, o.hidden, mode);
    }
    e.setPipeline(gu_pipe);
    const sw_views = [_]x3.View{
        x3.sumsView(view(sh_g), ag),             x3.sumsView(view(sh_u), au),
        o.shared[0].svh,                         o.shared[2].svh,
        o.shared[0].bias orelse o.shared[0].svh, o.shared[2].bias orelse o.shared[2].svh,
        view(o.sact),                            view(o.sactq),
    };
    for (sw_views, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
    e.setValue(ag, 8);
    e.setValue(au, 9);
    e.setValue(o.limit, 10);
    e.dispatchGroups(.{ .width = o.expert_width / 128, .height = o.rows }, .{ .width = 32 });
    e.barrier();

    // Wave 4: routed indexed rotate_in + shared w2 rotate_in concurrently.
    try x3_fast.encode.encodeIndexedRotateInNoBarrier(fp, e, .{
        .descriptors = gate_desc,
        .count = @as(usize, o.experts.count) * 2,
        .k = o.hidden,
        .n = o.expert_width,
    }, view(o.hq2), view(o.scratch), .{
        .count = gu_slots,
        .x_stride = o.hidden,
        .y_stride = o.expert_width,
        .input_ids = view(fused_sources),
        .input_rows = o.rows,
        .output_rows = gu_slots,
        .routes = .{ .ids = view(fused_ids), .repeat = 1 },
    });
    try x3_fast.encode.encodeDenseRotateInNoBarrier(fp, e, o.shared[1], view(o.sactq), view(sh_g), rs_w2);
    e.barrier();

    // Wave 5: routed gate+up matmul (W=8 at M=1, NAX at M>=2) + shared w2 NAX matmul concurrently.
    if (use_m1_w8) {
        try x3_fast.encode.encodeRoutedNarrowNoBarrier(fp, e, .{
            .descriptors = gate_desc,
            .count = @as(usize, o.experts.count) * 2,
            .k = o.hidden,
            .n = o.expert_width,
        }, view(o.scratch), view(fused_ids), view(gu_sums_gate), .{
            .count = gu_slots,
            .x_stride = o.hidden,
            .y_stride = o.expert_width,
        });
    } else {
        nm.encodeMatmulNoBarrier(e, o.kind, view(o.scratch), gate_desc, view(plan), view(gu_sums_gate), @intCast(slots), o.hidden, o.expert_width, o.experts.count, mode, true);
    }
    np.encodeMatmulNoBarrier(e, o.shared[1], ne2.kind, ne2.buf, ne2.off, view(sh_g), sh_w2_sums, o.rows);
    e.barrier();

    // Wave 6: routed rot_swiglu_prerotate + shared w2 rotate_out concurrently.
    x3_fast.encode.encodeRotSwiGLUPreRotateNoBarrier(
        fp,
        e,
        view(gu_sums_gate),
        view(gu_sums_up),
        view(o.rt.weights),
        view(o.rt.picks),
        view(fused_ids),
        gate_desc,
        down_desc,
        view(o.scratch),
        .{
            .rows = @intCast(slots),
            .k = o.expert_width,
            .weighted = 1,
            .experts = o.experts.count,
            .gateup_experts = o.experts.count * 2,
            .up_row_off = @intCast(slots),
            .act_quant = 1,
            .limit = o.limit,
        },
    );
    try x3_fast.encode.encodeDenseRotateOutNoBarrier(fp, e, o.shared[1], sh_w2_sums, view(o.sout), rs_w2);
    e.barrier();

    // Wave 7: routed down matmul (W=8 at M=1, NAX at M>=2).
    if (use_m1_w8) {
        try x3_fast.encode.encodeRoutedNarrowNoBarrier(fp, e, .{
            .descriptors = down_desc,
            .count = o.experts.count,
            .k = o.expert_width,
            .n = o.hidden,
        }, view(o.scratch), view(o.rt.picks), view(dn_sums), .{
            .count = slots,
            .x_stride = o.expert_width,
            .y_stride = o.hidden,
        });
        e.barrier();
    } else {
        nm.encodeMatmul(e, o.kind, view(o.scratch), down_desc, view(plan), view(dn_sums), @intCast(slots), o.expert_width, o.hidden, o.experts.count, mode, false);
    }

    // Wave 8: rot_combine (merges routed down + shared down -> mout, and optionally fuses mHC post-mix).
    const rc_args: x3_fast.RotCombine = .{
        .rows = o.rows,
        .n = o.hidden,
        .picks = o.topk,
        .experts = o.experts.count,
        .shared_stride = o.hidden,
        .y_stride = o.hidden,
        .has_shared = 1,
    };
    if (o.hc) |hc| {
        e.setPipeline(fp.rot_combine_hcpost);
        e.setBuffer(dn_sums.buf, dn_sums.off, 0);
        e.setBuffer(o.sout.buf, o.sout.off, 1);
        e.setBuffer(o.rt.picks.buf, o.rt.picks.off, 2);
        e.setBuffer(down_desc.buffer, down_desc.offset, 3);
        e.setBuffer(o.mout.buf, o.mout.off, 4);
        e.setValue(rc_args, 5);
        e.setBuffer(hc.res.buf, hc.res.off, 6);
        e.setBuffer(hc.post.buf, hc.post.off, 7);
        e.setBuffer(hc.comb.buf, hc.comb.off, 8);
        e.setBuffer(hc.out.buf, hc.out.off, 9);
        const warps: usize = @max(@as(usize, 1), @min(@as(usize, 8), @as(usize, o.topk)));
        e.dispatchGroups(.{ .width = o.hidden / 128, .height = o.rows }, .{ .width = warps * 32 });
    } else {
        x3_fast.encode.encodeRotCombine(fp, e, view(dn_sums), view(o.sout), view(o.rt.picks), down_desc, view(o.mout), rc_args);
    }
    return true;
}
