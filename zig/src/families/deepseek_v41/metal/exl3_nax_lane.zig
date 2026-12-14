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

pub const nax_fused = @import("exl3_nax_fused.zig");
pub const PostNorm = nax_fused.PostNorm;
pub const NormqPlan = nax_fused.NormqPlan;
pub const RopeOut = nax_fused.RopeOut;
pub const tryNormqRotInNoBarrier = nax_fused.tryNormqRotInNoBarrier;
pub const finishNormqWqbNax = nax_fused.finishNormqWqbNax;
pub const tryProjRopeNax = nax_fused.tryProjRopeNax;
pub const tryFusedOutputNax = nax_fused.tryFusedOutputNax;

/// Launch chunk for Metal 4 NAX dense projections (needs rotated + sums only, not TwoSum partials).
pub fn naxProjChunkRows(k: usize, n: usize, rows: u32, scratch_bytes: usize) ?u32 {
    if (rows == 0) return null;
    if (x3_fast.partialsOffset(k, n, rows)) |need| {
        if (need <= scratch_bytes) return rows;
    } else |_| {}
    const per_row = k * 2 + n * 4;
    if (per_row == 0 or scratch_bytes <= 512) return null;
    const raw = @min(@as(usize, rows), (scratch_bytes - 512) / per_row);
    if (raw == 0) return null;
    const step_align: usize = if (raw >= 128) 128 else if (raw >= 16) 16 else 1;
    var cap: u32 = @intCast((raw / step_align) * step_align);
    while (cap > 0) : (cap -|= @intCast(step_align)) {
        const need = x3_fast.partialsOffset(k, n, cap) catch continue;
        if (need <= scratch_bytes) return cap;
    }
    return null;
}

/// Larger launch chunk for Metal 4 NAX dense prefill (only needs rotated + sums, not TwoSum partials).
pub fn naxChunkRows(k: usize, n: usize, rows: u32, max_base: u32, scratch_bytes: usize) ?u32 {
    if (rows <= max_base) return null;
    const per_row = k * 2 + n * 4;
    if (per_row == 0 or scratch_bytes <= 512) return null;
    const raw = @min(@as(usize, rows), (scratch_bytes - 512) / per_row);
    var cap: u32 = @intCast(if (raw >= 128) (raw & ~@as(usize, 127)) else raw);
    while (cap > max_base) : (cap -= 128) {
        const need = x3_fast.partialsOffset(k, n, cap) catch continue;
        if (need <= scratch_bytes) return cap;
    }
    return null;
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
    route_exl3_pipe: ?mtl.Pipeline = null,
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
    if (o.rows == 0 or o.rows > 64) return false;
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
    const use_7wave = (o.route_exl3_pipe != null) and (o.hidden > o.expert_width) and (o.experts.count == o.num_experts);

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

    // Wave 2: route (+ fused EXL3 gateup_routes) + mixFinish + shared w1/w3 NAX matmul concurrently.
    if (use_7wave) {
        glue.routeExl3(o.route_exl3_pipe.?, e, o.rt, fused_ids, fused_sources, o.rows, o.topk, o.routed_scale);
    } else {
        glue.route(o.route_pipe, e, o.rt, o.rows, o.topk, o.routed_scale);
    }
    if (o.fin) |mx| fused.mixFinish(f_pipes, e, mx, o.rows);
    np.encodeMatmulNoBarrier(e, o.shared[0], ne1.kind, ne1.buf, ne1.off, view(sh_g), x3.sumsView(view(sh_g), ag), o.rows);
    np.encodeMatmulNoBarrier(e, o.shared[2], ne3.kind, ne3.buf, ne3.off, view(sh_u), x3.sumsView(view(sh_u), au), o.rows);
    e.barrier();

    if (use_7wave) {
        // Merged Wave 3: routed indexed_rotate_in + NAX bucket + shared SwiGLU+w2_rotate_in (7 waves total).
        if (!use_m1_w8) {
            nm.encodeBucketNoBarrier(e, view(o.rt.picks), view(plan), @intCast(slots), o.experts.count, o.expert_width, o.hidden, mode);
        }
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
        const SharedSwigluArgs = extern struct {
            rows: u32,
            n: u32,
            g_sv_signs: u32,
            u_sv_signs: u32,
            g_has_bias: u32,
            u_has_bias: u32,
            w2_su_signs: u32,
            pad0: u32 = 0,
            limit: f32,
            pad1: f32 = 0,
        };
        const sa: SharedSwigluArgs = .{
            .rows = o.rows,
            .n = o.expert_width,
            .g_sv_signs = @intFromBool(o.shared[0].svh_format == .packed_signs),
            .u_sv_signs = @intFromBool(o.shared[2].svh_format == .packed_signs),
            .g_has_bias = @intFromBool(o.shared[0].bias != null),
            .u_has_bias = @intFromBool(o.shared[2].bias != null),
            .w2_su_signs = @intFromBool(o.shared[1].suh_format == .packed_signs),
            .limit = o.limit,
        };
        e.setPipeline(fp.shared_swiglu_prerotate);
        const sw_views = [_]x3.View{
            x3.sumsView(view(sh_g), ag),             x3.sumsView(view(sh_u), au),
            o.shared[0].svh,                         o.shared[2].svh,
            o.shared[0].bias orelse o.shared[0].svh, o.shared[2].bias orelse o.shared[2].svh,
            o.shared[1].suh,                         view(o.sact),
            view(o.sactq),                           view(sh_g),
        };
        for (sw_views, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
        e.setValue(sa, 10);
        e.dispatchGroups(.{ .width = o.expert_width / 128, .height = o.rows }, .{ .width = 32 });
        e.barrier();
    } else {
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
    }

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
