//! Fused Metal 4 NAX EXL3 attention helpers: normq+wq_b rotate_in and wo_a/wo_b+postnorm.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const x3_nax = @import("exl3_proj").exl3_nax;
const glue = @import("glue.zig");
const nax_lane = @import("exl3_nax_lane.zig");

const Ref = glue.Ref;
const Matrix = x3.Matrix;
const NaxEntry = nax_lane.NaxEntry;

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

pub const PostNorm = struct {
    x: Ref,
    pre: Ref,
    w_norm: Ref,
    h: Ref,
    hn: Ref,
    hq: Ref,
    post: Ref,
    comb: Ref,
    x1: Ref,
    eps: f32,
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

const NormqRotArgs = extern struct {
    dim: u32,
    rows: u32,
    su0_signs: u32,
    su1_signs: u32,
    has_second: u32,
    pad0: u32 = 0,
    eps: f32,
    pad1: f32 = 0,
};

const WobPostArgs = extern struct {
    dim: u32,
    rows: u32,
    sv_signs: u32,
    has_bias: u32,
    eps: f32,
    pad0: f32 = 0,
};

const RotRopeArgs = extern struct {
    rows: u32,
    n: u32,
    head_dim: u32,
    positions: u32,
    sv_signs: u32,
    has_bias: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const RopeOut = struct {
    pos: Ref,
    table: Ref,
    head_dim: u32,
    ix_head_dim: u32 = 0,
    positions: u32,
};

comptime {
    std.debug.assert(@sizeOf(WoGroup) == 56 and @sizeOf(WoArgs) == 928);
    std.debug.assert(@sizeOf(NormqRotArgs) == 32 and @sizeOf(WobPostArgs) == 24);
    std.debug.assert(@sizeOf(RotRopeArgs) == 32);
}

/// Prepared state from `tryNormqRotInNoBarrier` consumed by `finishNormqWqbNax` after the caller's barrier.
pub const NormqPlan = struct {
    m0: Matrix,
    ne0: NaxEntry,
    off0: usize,
    sum0: usize,
    m1: ?Matrix = null,
    ne1: ?NaxEntry = null,
    off1: usize = 0,
    sum1: usize = 0,
};

/// Fuses `q_norm` (RMSNorm + act_quant) with `wq_b` (& optional `ix_wq_b`) `rotate_in` into `scratch`; caller barriers.
pub fn tryNormqRotInNoBarrier(
    fp: *const x3_fast.Pipelines,
    map: *const std.AutoHashMapUnmanaged(u64, NaxEntry),
    e: mtl.ComputeEncoder,
    qa: Ref,
    q_norm: Ref,
    qr: Ref,
    qrq: Ref,
    wq_b: Matrix,
    ix_wq_b: ?Matrix,
    rows: u32,
    eps: f32,
    scratch: Ref,
) !?NormqPlan {
    if (rows == 0 or rows > 256 or wq_b.k > 2048 or wq_b.k % 128 != 0) return null;
    const ne0 = map.get(nax_lane.trellisKey(wq_b)) orelse return null;
    const sum0 = try x3_fast.sumsOffset(wq_b.k, rows);
    const need0 = std.mem.alignForward(usize, try x3_fast.partialsOffset(wq_b.k, wq_b.n, rows), 256);
    const avail = scratch.buf.length() -| scratch.off;
    var plan: NormqPlan = .{ .m0 = wq_b, .ne0 = ne0, .off0 = 0, .sum0 = sum0 };
    if (ix_wq_b) |m1| {
        if (m1.k != wq_b.k) return null;
        const ne1 = map.get(nax_lane.trellisKey(m1)) orelse return null;
        const sum1 = try x3_fast.sumsOffset(m1.k, rows);
        const need1 = std.mem.alignForward(usize, try x3_fast.partialsOffset(m1.k, m1.n, rows), 256);
        if (need0 + need1 > avail) return null;
        plan.m1 = m1;
        plan.ne1 = ne1;
        plan.off1 = need0;
        plan.sum1 = sum1;
    } else if (need0 > avail) {
        return null;
    }
    const rot0 = at(scratch, plan.off0);
    const rot1 = if (plan.m1 != null) at(scratch, plan.off1) else rot0;
    const su1 = if (plan.m1) |m1| m1.suh else wq_b.suh;
    const args: NormqRotArgs = .{
        .dim = @intCast(wq_b.k),
        .rows = rows,
        .su0_signs = @intFromBool(wq_b.suh_format == .packed_signs),
        .su1_signs = @intFromBool(if (plan.m1) |m1| m1.suh_format == .packed_signs else false),
        .has_second = @intFromBool(plan.m1 != null),
        .eps = eps,
    };
    e.setPipeline(fp.normq_rot_in);
    e.setBuffer(qa.buf, qa.off, 0);
    e.setBuffer(q_norm.buf, q_norm.off, 1);
    e.setBuffer(qr.buf, qr.off, 2);
    e.setBuffer(qrq.buf, qrq.off, 3);
    e.setBuffer(wq_b.suh.buffer, wq_b.suh.offset, 4);
    e.setBuffer(rot0.buf, rot0.off, 5);
    e.setBuffer(su1.buffer, su1.offset, 6);
    e.setBuffer(rot1.buf, rot1.off, 7);
    e.setValue(args, 8);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    return plan;
}

/// Fused dense `rotate_out` + head-tail 64-dim RoPE (no trailing barrier); bit-equal to `rotate_out` + `g.rope`.
pub fn encodeRotateOutRopeNoBarrier(
    fp: *const x3_fast.Pipelines,
    e: mtl.ComputeEncoder,
    m: Matrix,
    sums: x3.View,
    out: Ref,
    pos: Ref,
    table: Ref,
    rows: u32,
    head_dim: u32,
    positions: u32,
) void {
    const bias = m.bias orelse m.svh;
    const args: RotRopeArgs = .{
        .rows = rows,
        .n = @intCast(m.n),
        .head_dim = head_dim,
        .positions = positions,
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
    };
    e.setPipeline(fp.rotate_out_rope);
    e.setBuffer(sums.buffer, sums.offset, 0);
    e.setBuffer(m.svh.buffer, m.svh.offset, 1);
    e.setBuffer(bias.buffer, bias.offset, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.setBuffer(pos.buf, pos.off, 4);
    e.setBuffer(table.buf, table.off, 5);
    e.setValue(args, 6);
    const width: usize = (m.n / 128 + 3) / 4;
    e.dispatchGroups(.{ .width = width, .height = rows }, .{ .width = 128 });
}

/// Runs NAX dense projection + fused head-tail 64-dim RoPE in scratch-sized chunks; returns false to fall back.
pub fn tryProjRopeNax(
    fp: *const x3_fast.Pipelines,
    np: *const x3_nax.Pipelines,
    map: *const std.AutoHashMapUnmanaged(u64, NaxEntry),
    e: mtl.ComputeEncoder,
    m: Matrix,
    in: Ref,
    out: Ref,
    pos: Ref,
    table: Ref,
    rows: u32,
    head_dim: u32,
    positions: u32,
    scratch: Ref,
) !bool {
    if (rows == 0 or head_dim < 128 or head_dim % 128 != 0 or m.n % head_dim != 0) return false;
    const avail = scratch.buf.length() -| scratch.off;
    if (rows >= 512 and m.k % 128 == 0 and m.n % 128 == 0) {
        if (x3_nax.FastKind.from(m.codebook, m.width.halves)) |kind| {
            const need = std.math.mul(usize, m.n, m.k * 2) catch 0;
            if (need > 0 and need <= avail) {
                try np.encodeDeqNoBarrier(e, m, kind, view(scratch));
                e.barrier();
                np.encodeBfGemmRope(e, m, view(in), view(scratch), view(out), view(pos), view(table), rows, head_dim, positions);
                return true;
            }
        }
    }
    const ne = map.get(nax_lane.trellisKey(m)) orelse return false;
    const per_row = m.k * 2 + m.n * 4;
    if (per_row == 0 or avail <= 512) return false;
    const raw = @min(@as(usize, rows), (avail - 512) / per_row);
    const step: u32 = @intCast(if (raw >= 32) (raw & ~@as(usize, 31)) else raw);
    if (step == 0) return false;
    var r: u32 = 0;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = .bf16 };
        const xv = view(at(in, @as(usize, r) * m.k * 2));
        const yv = at(out, @as(usize, r) * m.n * 2);
        const pv = at(pos, @as(usize, r) * 4);
        const sv = view(scratch);
        const sums = view(at(scratch, try x3_fast.sumsOffset(m.k, n)));
        try x3_fast.encode.encodeDenseRotateIn(fp, e, m, xv, sv, rs);
        np.encodeMatmul(e, m, ne.kind, ne.buf, ne.off, sv, sums, n);
        encodeRotateOutRopeNoBarrier(fp, e, m, sums, yv, pv, table, n, head_dim, positions);
        e.barrier();
    }
    return true;
}

/// Finishes `wq_b` (& optional `ix_wq_b`) NAX + `rotate_out` (or fused RoPE); returns true if RoPE ran.
pub fn finishNormqWqbNax(
    fp: *const x3_fast.Pipelines,
    np: *const x3_nax.Pipelines,
    e: mtl.ComputeEncoder,
    plan: NormqPlan,
    q_out: Ref,
    qrope_out: Ref,
    ixq_out: ?Ref,
    ixqr_out: ?Ref,
    rope: ?RopeOut,
    rows: u32,
    scratch: Ref,
) !bool {
    const sv0 = view(at(scratch, plan.off0));
    const sm0 = view(at(scratch, plan.off0 + plan.sum0));
    np.encodeMatmulNoBarrier(e, plan.m0, plan.ne0.kind, plan.ne0.buf, plan.ne0.off, sv0, sm0, rows);
    if (plan.m1) |m1| {
        const sv1 = view(at(scratch, plan.off1));
        const sm1 = view(at(scratch, plan.off1 + plan.sum1));
        np.encodeMatmulNoBarrier(e, m1, plan.ne1.?.kind, plan.ne1.?.buf, plan.ne1.?.off, sv1, sm1, rows);
    }
    e.barrier();
    if (rope) |ro| {
        const ok0 = ro.head_dim >= 128 and ro.head_dim % 128 == 0 and plan.m0.n % ro.head_dim == 0;
        const ok1 = if (plan.m1) |m1| (ro.ix_head_dim >= 128 and ro.ix_head_dim % 128 == 0 and m1.n % ro.ix_head_dim == 0) else true;
        if (ok0 and ok1) {
            encodeRotateOutRopeNoBarrier(fp, e, plan.m0, sm0, qrope_out, ro.pos, ro.table, rows, ro.head_dim, ro.positions);
            if (plan.m1) |m1| {
                const sm1 = view(at(scratch, plan.off1 + plan.sum1));
                encodeRotateOutRopeNoBarrier(fp, e, m1, sm1, ixqr_out.?, ro.pos, ro.table, rows, ro.ix_head_dim, ro.positions);
            }
            e.barrier();
            return true;
        }
    }
    const rs0: x3.Rows = .{ .count = rows, .x_stride = plan.m0.k, .y_stride = plan.m0.n, .output = .bf16 };
    try x3_fast.encode.encodeDenseRotateOutNoBarrier(fp, e, plan.m0, sm0, view(q_out), rs0);
    if (plan.m1) |m1| {
        const sm1 = view(at(scratch, plan.off1 + plan.sum1));
        const rs1: x3.Rows = .{ .count = rows, .x_stride = m1.k, .y_stride = m1.n, .output = .bf16 };
        try x3_fast.encode.encodeDenseRotateOutNoBarrier(fp, e, m1, sm1, view(ixq_out.?), rs1);
    }
    e.barrier();
    return false;
}

/// Fused attention output: actq+wo_a rotate_in -> wo_a NAX -> wo_a out+wo_b in -> wo_b NAX + optional postnorm.
pub fn tryFusedOutputNax(
    fp: *const x3_fast.Pipelines,
    np: *const x3_nax.Pipelines,
    map: *const std.AutoHashMapUnmanaged(u64, NaxEntry),
    e: mtl.ComputeEncoder,
    o_in: Ref,
    wo_a: []const ?Matrix,
    wo_b: Matrix,
    aout: Ref,
    post: ?PostNorm,
    rows: u32,
    scratch: Ref,
) !struct { ran: bool, post_done: bool } {
    const G = wo_a.len;
    if (G == 0 or G > 16 or rows == 0 or rows > 4096) return .{ .ran = false, .post_done = false };
    const ne_b = map.get(nax_lane.trellisKey(wo_b)) orelse return .{ .ran = false, .post_done = false };
    var mats: [16]Matrix = undefined;
    var entries: [16]NaxEntry = undefined;
    const kg = (wo_a[0] orelse return .{ .ran = false, .post_done = false }).k;
    const ol = (wo_a[0] orelse return .{ .ran = false, .post_done = false }).n;
    if (kg % 128 != 0 or ol % 128 != 0 or wo_b.k != G * ol) return .{ .ran = false, .post_done = false };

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
        const m = om orelse return .{ .ran = false, .post_done = false };
        if (m.k != kg or m.n != ol) return .{ .ran = false, .post_done = false };
        entries[gi] = map.get(nax_lane.trellisKey(m)) orelse return .{ .ran = false, .post_done = false };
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
    if (wob_rot_off + wob_need > avail) return .{ .ran = false, .post_done = false };

    // Stage 1: fused act_quant + transpose + all-group wo_a rotate_in.
    e.setPipeline(fp.woa_actq_rot_in);
    e.setBuffer(o_in.buf, o_in.off, 0);
    e.setBuffer(scratch.buf, 0, 1);
    e.setValue(args, 2);
    e.dispatchGroups(.{ .width = (kg / 128 + 3) / 4, .height = rows, .depth = G }, .{ .width = 128 });
    e.barrier();

    // Stage 2: all G wo_a Metal 4 NAX matmuls in one single batched dispatch when kinds match.
    var same_kind = true;
    for (1..G) |gi| {
        if (entries[gi].kind != entries[0].kind) {
            same_kind = false;
            break;
        }
    }
    if (same_kind) {
        var ba: x3_nax.BatchArgs = .{ .rows = rows, .k = @intCast(kg), .n = @intCast(ol), .groups = @intCast(G) };
        var used_ids: [16]@TypeOf(entries[0].buf.id) = undefined;
        var used_n: usize = 0;
        for (0..G) |gi| {
            const b = entries[gi].buf;
            var seen = false;
            for (used_ids[0..used_n]) |id| if (id == b.id) {
                seen = true;
                break;
            };
            if (!seen) {
                e.useResource(b, 1);
                used_ids[used_n] = b.id;
                used_n += 1;
            }
            ba.trellis[gi] = b.gpuAddress() + entries[gi].off;
            ba.rot_off[gi] = scratch.off + offs[gi];
            ba.sum_off[gi] = scratch.off + offs[gi] + sum_offs[gi];
        }
        np.encodeBatchMatmulNoBarrier(e, entries[0].kind, scratch.buf, ba);
    } else {
        for (0..G) |gi| {
            const sv = view(at(scratch, offs[gi]));
            const sums = view(at(scratch, offs[gi] + sum_offs[gi]));
            np.encodeMatmulNoBarrier(e, mats[gi], entries[gi].kind, entries[gi].buf, entries[gi].off, sv, sums, rows);
        }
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

    // Stage 4: wo_b Metal 4 NAX matmul -> rotate_out (or fused wo_b rotate_out + postnorm).
    np.encodeMatmul(e, wo_b, ne_b.kind, ne_b.buf, ne_b.off, view(wob_rot), view(wob_sums), rows);
    if (post) |pn| {
        if (wo_b.n <= 5120 and wo_b.n % 128 == 0) {
            const bias = wo_b.bias orelse wo_b.svh;
            const pa: WobPostArgs = .{
                .dim = @intCast(wo_b.n),
                .rows = rows,
                .sv_signs = @intFromBool(wo_b.svh_format == .packed_signs),
                .has_bias = @intFromBool(wo_b.bias != null),
                .eps = pn.eps,
            };
            e.setPipeline(fp.wob_out_postnorm);
            e.setBuffer(wob_sums.buf, wob_sums.off, 0);
            e.setBuffer(wo_b.svh.buffer, wo_b.svh.offset, 1);
            e.setBuffer(bias.buffer, bias.offset, 2);
            e.setBuffer(aout.buf, aout.off, 3);
            e.setBuffer(pn.x.buf, pn.x.off, 4);
            e.setBuffer(pn.pre.buf, pn.pre.off, 5);
            e.setBuffer(pn.w_norm.buf, pn.w_norm.off, 6);
            e.setBuffer(pn.h.buf, pn.h.off, 7);
            e.setBuffer(pn.hn.buf, pn.hn.off, 8);
            e.setBuffer(pn.hq.buf, pn.hq.off, 9);
            e.setBuffer(pn.post.buf, pn.post.off, 10);
            e.setBuffer(pn.comb.buf, pn.comb.off, 11);
            e.setBuffer(pn.x1.buf, pn.x1.off, 12);
            e.setValue(pa, 13);
            e.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
            e.barrier();
            return .{ .ran = true, .post_done = true };
        }
    }
    const rs_b: x3.Rows = .{ .count = rows, .x_stride = wo_b.k, .y_stride = wo_b.n, .output = .bf16 };
    try x3_fast.encode.encodeDenseRotateOutNoBarrier(fp, e, wo_b, view(wob_sums), view(aout), rs_b);
    e.barrier();
    return .{ .ran = true, .post_done = false };
}
