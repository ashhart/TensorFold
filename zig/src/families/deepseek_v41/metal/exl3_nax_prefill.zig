//! Bucket-chunked Metal 4 NAX EXL3 routed MoE for 4K prompt chunks: reads each of 384 experts once per chunk.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const x3_nax = @import("exl3_proj").exl3_nax;
const x3_nax_moe = @import("exl3_proj").exl3_nax_moe;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");

const Ref = glue.Ref;
const Matrix = x3.Matrix;

/// Minimum row count where 1-pass Hadamard dequant + native dynamic-K BF16 matmul2d beats on-the-fly NAX.
pub const deq_prefill_min_rows: u32 = 512;

fn useBuf(e: mtl.ComputeEncoder, seen: *[32]@TypeOf(@as(mtl.Buffer, undefined).id), n: *usize, b: mtl.Buffer) void {
    for (seen[0..n.*]) |id| if (id == b.id) return;
    e.useResource(b, 1);
    if (n.* < seen.len) {
        seen[n.*] = b.id;
        n.* += 1;
    }
}

/// Dense EXL3 prefill via 1-pass Hadamard dequant to BF16 W_eff + native dynamic-K matmul2d(64, 128).
pub fn tryProjDeqNax(
    np: *const x3_nax.Pipelines,
    e: mtl.ComputeEncoder,
    m: Matrix,
    in: Ref,
    out: Ref,
    rows: u32,
    f32_out: bool,
    scratch: Ref,
) !bool {
    if (rows < deq_prefill_min_rows or m.k % 128 != 0 or m.n % 128 != 0) return false;
    const kind = x3_nax.FastKind.from(m.codebook, m.width.halves) orelse return false;
    const need = std.math.mul(usize, m.n, m.k * 2) catch return false;
    if (need > (scratch.buf.length() -| scratch.off)) return false;
    try np.encodeDeqProj(e, m, kind, view(in), view(out), view(scratch), rows, f32_out);
    return true;
}

/// Two independent dense EXL3 prefill projections sharing `in`: concurrent dequant -> 1 barrier -> concurrent GEMMs.
pub fn tryProjPairDeqNax(
    np: *const x3_nax.Pipelines,
    e: mtl.ComputeEncoder,
    m0: Matrix,
    out0: Ref,
    m1: Matrix,
    out1: Ref,
    in: Ref,
    rows: u32,
    f32_out: bool,
    scratch: Ref,
) !bool {
    if (rows < deq_prefill_min_rows or m0.k % 128 != 0 or m0.n % 128 != 0 or m1.k % 128 != 0 or m1.n % 128 != 0) return false;
    const k0 = x3_nax.FastKind.from(m0.codebook, m0.width.halves) orelse return false;
    const k1 = x3_nax.FastKind.from(m1.codebook, m1.width.halves) orelse return false;
    const b0 = std.mem.alignForward(usize, std.math.mul(usize, m0.n, m0.k * 2) catch return false, 256);
    const b1 = std.mem.alignForward(usize, std.math.mul(usize, m1.n, m1.k * 2) catch return false, 256);
    if (b0 + b1 > (scratch.buf.length() -| scratch.off)) return false;
    const w0_eff = view(scratch);
    const w1_eff = view(at(scratch, b0));
    try np.encodeDeqNoBarrier(e, m0, k0, w0_eff);
    try np.encodeDeqNoBarrier(e, m1, k1, w1_eff);
    e.barrier();
    np.encodeBfGemmNoBarrier(e, m0, view(in), w0_eff, view(out0), rows, f32_out);
    np.encodeBfGemmNoBarrier(e, m1, view(in), w1_eff, view(out1), rows, f32_out);
    e.barrier();
    return true;
}

/// Shared-expert gate+up EXL3 prefill via Hadamard dequant + concurrent BF16 matmul2d + fused SwiGLU+act_quant.
pub fn tryGateUpDeqNax(
    np: *const x3_nax.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    in: Ref,
    y: Ref,
    yq: Ref,
    rows: u32,
    limit: f32,
    scratch: Ref,
) !bool {
    if (rows < deq_prefill_min_rows or w1.k != w3.k or w1.n != w3.n) return false;
    if (w1.k % 128 != 0 or w1.n % 128 != 0) return false;
    const k1 = x3_nax.FastKind.from(w1.codebook, w1.width.halves) orelse return false;
    const k3 = x3_nax.FastKind.from(w3.codebook, w3.width.halves) orelse return false;
    const mat_bytes = std.mem.alignForward(usize, std.math.mul(usize, w1.n, w1.k * 2) catch return false, 256);
    if (mat_bytes * 2 > (scratch.buf.length() -| scratch.off)) return false;
    const w1_eff = view(scratch);
    const w3_eff = view(at(scratch, mat_bytes));
    try np.encodeDeqNoBarrier(e, w1, k1, w1_eff);
    try np.encodeDeqNoBarrier(e, w3, k3, w3_eff);
    e.barrier();
    np.encodeBfGemmNoBarrier(e, w1, view(in), w1_eff, view(y), rows, false);
    np.encodeBfGemmNoBarrier(e, w3, view(in), w3_eff, view(yq), rows, false);
    e.barrier();
    np.encodeBfSwigluActq(e, view(y), view(yq), rows, @intCast(w1.n), limit);
    return true;
}

/// True when `tryOutputDeqNax` will run for `(wo_a, wo_b, rows, scratch)`.
pub fn canOutputDeqNax(wo_a: []const ?Matrix, wo_b: Matrix, rows: u32, scratch: Ref) bool {
    const G = wo_a.len;
    if (G == 0 or G > 16 or rows < deq_prefill_min_rows) return false;
    if (x3_nax.FastKind.from(wo_b.codebook, wo_b.width.halves) == null) return false;
    const m0 = wo_a[0] orelse return false;
    const kg = m0.k;
    const ol = m0.n;
    if (kg % 128 != 0 or ol % 128 != 0 or wo_b.k != G * ol or wo_b.n % 128 != 0) return false;
    const avail = scratch.buf.length() -| scratch.off;
    const gb = std.math.mul(usize, ol, kg * 2) catch return false;
    const woa_b = std.math.mul(usize, G, gb) catch return false;
    const wob_b = std.math.mul(usize, wo_b.n, wo_b.k * 2) catch return false;
    if (@max(woa_b, wob_b) > avail) return false;
    for (wo_a) |om| {
        const m = om orelse return false;
        if (m.k != kg or m.n != ol or x3_nax.FastKind.from(m.codebook, m.width.halves) == null) return false;
    }
    return true;
}

/// Attention output EXL3 prefill: batched wo_a dequant + GEMM+act_quant -> ob, then wo_b dequant + GEMM -> aout.
pub fn tryOutputDeqNax(
    np: *const x3_nax.Pipelines,
    e: mtl.ComputeEncoder,
    oq: Ref,
    wo_a: []const ?Matrix,
    wo_b: Matrix,
    ob: Ref,
    aout: Ref,
    rows: u32,
    scratch: Ref,
) !bool {
    const G = wo_a.len;
    if (G == 0 or G > 16 or rows < deq_prefill_min_rows) return false;
    const kb = x3_nax.FastKind.from(wo_b.codebook, wo_b.width.halves) orelse return false;
    const m0 = wo_a[0] orelse return false;
    const kg = m0.k;
    const ol = m0.n;
    if (kg % 128 != 0 or ol % 128 != 0 or wo_b.k != G * ol or wo_b.n % 128 != 0) return false;
    const avail = scratch.buf.length() -| scratch.off;
    const group_bytes = std.math.mul(usize, ol, kg * 2) catch return false;
    const woa_bytes = std.math.mul(usize, G, group_bytes) catch return false;
    const wob_bytes = std.math.mul(usize, wo_b.n, wo_b.k * 2) catch return false;
    if (@max(woa_bytes, wob_bytes) > avail) return false;

    var mats: [16]Matrix = undefined;
    var kinds: [16]x3_nax.FastKind = undefined;
    var same_kind = true;
    var woa_args: x3_nax.BfWoaArgs = .{ .rows = rows, .kg = @intCast(kg), .ol = @intCast(ol), .groups = @intCast(G) };
    var deq_args: x3_nax.DeqBatchArgs = .{ .k = @intCast(kg), .n = @intCast(ol), .groups = @intCast(G) };
    var seen: [32]@TypeOf(@as(mtl.Buffer, undefined).id) = undefined;
    var seen_n: usize = 0;

    for (wo_a, 0..) |om, gi| {
        const m = om orelse return false;
        if (m.k != kg or m.n != ol) return false;
        const kd = x3_nax.FastKind.from(m.codebook, m.width.halves) orelse return false;
        if (gi > 0 and kd != kinds[0]) same_kind = false;
        mats[gi] = m;
        kinds[gi] = kd;
        useBuf(e, &seen, &seen_n, m.trellis.buffer);
        useBuf(e, &seen, &seen_n, m.suh.buffer);
        useBuf(e, &seen, &seen_n, m.svh.buffer);
        deq_args.g[gi] = .{
            .trellis = m.trellis.buffer.gpuAddress() + m.trellis.offset,
            .su = m.suh.buffer.gpuAddress() + m.suh.offset,
            .sv = m.svh.buffer.gpuAddress() + m.svh.offset,
            .dst_off = scratch.off + gi * group_bytes,
            .tile_k_stride = try m.kStride(),
            .tile_n_stride = m.nStride(),
            .su_signs = @intFromBool(m.suh_format == .packed_signs),
            .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        };
        if (m.bias) |b| {
            useBuf(e, &seen, &seen_n, b.buffer);
            woa_args.bias[gi] = b.buffer.gpuAddress() + b.offset;
            woa_args.bias_mask |= @as(u32, 1) << @intCast(gi);
        }
    }
    if (same_kind) {
        np.encodeDeqBatchNoBarrier(e, kinds[0], scratch.buf, deq_args);
    } else {
        for (0..G) |gi| try np.encodeDeqNoBarrier(e, mats[gi], kinds[gi], view(at(scratch, gi * group_bytes)));
    }
    e.barrier();
    np.encodeBfWoaActq(e, view(oq), view(scratch), view(ob), woa_args);
    try np.encodeDeqProj(e, wo_b, kb, view(ob), view(aout), view(scratch), rows, false);
    return true;
}

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

const TailLayout = struct {
    all_buckets: usize,
    all_pairs: usize,
    total_buckets: usize,
    slice_buckets: usize,
    local_pairs: usize,
    slice_picks: usize,
    slice_wts: usize,
    slice_rows: usize,
    ind: usize,
    total: usize,
};

fn tailLayout(base: usize, all_slots: usize) TailLayout {
    const cap: usize = x3_nax_moe.slice_cap_slots;
    var cur = std.mem.alignForward(usize, base, 16);
    const take = struct {
        fn next(o: *usize, n: usize) usize {
            const p = std.mem.alignForward(usize, o.*, 16);
            o.* = p + n;
            return p;
        }
    }.next;
    const all_buckets = take(&cur, x3_nax_moe.max_all_buckets * 16);
    const all_pairs = take(&cur, all_slots * 4);
    const total_buckets = take(&cur, 16);
    const slice_buckets = take(&cur, @as(usize, x3_nax_moe.slice_buckets_step) * 16);
    const local_pairs = take(&cur, cap * 4);
    const slice_picks = take(&cur, cap * 4);
    const slice_wts = take(&cur, cap * 4);
    const slice_rows = take(&cur, cap * 4);
    const ind = take(&cur, 4 * 16);
    return .{
        .all_buckets = all_buckets,
        .all_pairs = all_pairs,
        .total_buckets = total_buckets,
        .slice_buckets = slice_buckets,
        .local_pairs = local_pairs,
        .slice_picks = slice_picks,
        .slice_wts = slice_wts,
        .slice_rows = slice_rows,
        .ind = ind,
        .total = cur,
    };
}

fn chunkedDataBytes(hidden: usize, expert_width: usize) !struct { gu_out_off: usize, total: usize } {
    const cap: usize = x3_nax_moe.slice_cap_slots;
    const gu_rot = std.mem.alignForward(usize, try std.math.mul(usize, cap * 2, hidden * 2), 256);
    const gu_out = std.mem.alignForward(usize, try std.math.mul(usize, cap * 2, expert_width * 2), 256);
    return .{ .gu_out_off = gu_rot, .total = try std.math.add(usize, gu_rot, gu_out) };
}

/// Scratch bytes needed by `expertsNaxChunked` for up to `max_all_slots = rows * topk` prompt slots.
pub fn naxMoeChunkedScratchBytes(hidden: usize, expert_width: usize, max_all_slots: usize) !usize {
    const data = try chunkedDataBytes(hidden, expert_width);
    return tailLayout(data.total, max_all_slots).total;
}

/// True when `expertsNaxChunked` can run all `rows` in one expert-grouped pass using `scratch` + `eout`.
pub fn canNaxExpertsChunked(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32, scratch_bytes: usize, eout_bytes: usize) bool {
    if (rows < 512 or rows > 8192 or topk == 0 or topk > 8) return false;
    if (t.count == 0 or t.count > 512 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id) return false;
    const expected_up_off = t.gate.off + @as(usize, t.count) * @sizeOf(x3.ExpertDescriptor);
    if (t.up.off != expected_up_off) return false;
    const all_slots: usize = @as(usize, rows) * topk;
    const max_b = @min(all_slots, @as(usize, t.count) + (all_slots + 31) / 32);
    if (max_b > x3_nax_moe.max_all_buckets) return false;
    if (all_slots * hidden * 2 > eout_bytes) return false;
    const cap: usize = x3_nax_moe.slice_cap_slots;
    const data = chunkedDataBytes(hidden, expert_width) catch return false;
    if (cap * expert_width * 2 > data.gu_out_off) return false;
    const need = tailLayout(data.total, all_slots).total;
    return need <= scratch_bytes;
}

/// Optional fused 4-stream hc_post target for `expertsNaxChunked` (deletes mout DRAM round-trip + hc_post launch).
pub const HcPost = struct { res: Ref, post: Ref, comb: Ref, y_out: Ref };

/// Runs routed MoE across all `rows` (up to 4096) in 128-bucket indirect slices with fused rot_in and p32_rot.
pub fn expertsNaxChunked(
    fp: *const x3_fast.Pipelines,
    nm: *const x3_nax_moe.Pipelines,
    kind: x3_nax_moe.MoeKind,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    eout: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
) !void {
    return expertsNaxChunkedWith(fp, nm, kind, e, in, t, picks, wts, shared_down, eout, out, null, scratch, rows, hidden, expert_width, topk, limit, has_shared);
}

pub fn expertsNaxChunkedWith(
    fp: *const x3_fast.Pipelines,
    nm: *const x3_nax_moe.Pipelines,
    kind: x3_nax_moe.MoeKind,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    eout: Ref,
    out: Ref,
    hc_post: ?HcPost,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
) !void {
    _ = fp;
    const all_slots: usize = @as(usize, rows) * topk;
    const cap: u32 = x3_nax_moe.slice_cap_slots;
    const data = try chunkedDataBytes(hidden, expert_width);
    const tl = tailLayout(data.total, all_slots);

    const all_buckets = view(at(scratch, tl.all_buckets));
    const all_pairs = view(at(scratch, tl.all_pairs));
    const total_buckets = view(at(scratch, tl.total_buckets));
    const slice_buckets = view(at(scratch, tl.slice_buckets));
    const local_pairs = view(at(scratch, tl.local_pairs));
    const slice_picks = view(at(scratch, tl.slice_picks));
    const slice_wts = view(at(scratch, tl.slice_wts));
    const slice_rows = view(at(scratch, tl.slice_rows));
    const ind_base = at(scratch, tl.ind);
    const ind_rot_in = view(ind_base);
    const ind_gu = view(at(ind_base, 16));
    const ind_swiglu = view(at(ind_base, 32));
    const ind_dn = view(at(ind_base, 48));

    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    const x_rot_gate = view(scratch);
    const x_rot_up = view(at(scratch, @as(usize, cap) * hidden * 2));
    const gu_out_gate = view(at(scratch, data.gu_out_off));
    const gu_out_up = view(at(scratch, data.gu_out_off + @as(usize, cap) * expert_width * 2));

    nm.encodeBucketAll(e, view(picks), all_buckets, all_pairs, total_buckets, @intCast(all_slots), t.count);

    const max_b = @min(all_slots, @as(usize, t.count) + (all_slots + 31) / 32);
    const num_slices: u32 = @intCast((max_b + x3_nax_moe.slice_buckets_step - 1) / x3_nax_moe.slice_buckets_step);

    for (0..num_slices) |si| {
        nm.encodeSlicePrep(e, all_buckets, all_pairs, total_buckets, view(wts), slice_buckets, local_pairs, slice_picks, slice_wts, slice_rows, ind_rot_in, .{
            .slice_idx = @intCast(si),
            .b_step = x3_nax_moe.slice_buckets_step,
            .cap_slots = cap,
            .topk = topk,
            .num_experts = t.count,
            .n_gu_tiles = expert_width / 128,
            .n_dn_tiles = hidden / 128,
            .hidden = hidden,
            .expert_width = expert_width,
        });
        nm.encodeRotInGu(e, view(in), gate_desc, slice_rows, slice_picks, x_rot_gate, x_rot_up, ind_rot_in, .{
            .cap_slots = cap,
            .hidden = hidden,
            .num_experts = t.count,
        });
        nm.encodeP32RotSlice(e, kind, x_rot_gate, gate_desc, slice_buckets, local_pairs, gu_out_gate, ind_gu, .{
            .slots = cap,
            .k = hidden,
            .n = expert_width,
            .num_experts = t.count,
            .scatter_out = 0,
        });
        nm.encodeSwigluPrerotBf(e, gu_out_gate, gu_out_up, slice_wts, slice_picks, down_desc, x_rot_gate, ind_swiglu, .{
            .cap_slots = cap,
            .expert_width = expert_width,
            .num_experts = t.count,
            .limit = limit,
        });
        nm.encodeP32RotSlice(e, kind, x_rot_gate, down_desc, slice_buckets, local_pairs, view(eout), ind_dn, .{
            .slots = cap,
            .k = expert_width,
            .n = hidden,
            .num_experts = t.count,
            .scatter_out = 1,
        });
    }

    const cargs = x3_nax_moe.CombineArgs{
        .rows = rows,
        .hidden = hidden,
        .topk = topk,
        .num_experts = t.count,
        .has_shared = @intFromBool(has_shared),
    };
    if (hc_post) |hp| {
        nm.encodeEoutCombineHcpost(e, view(eout), view(shared_down), view(picks), view(hp.res), view(hp.post), view(hp.comb), view(hp.y_out), cargs);
    } else {
        nm.encodeEoutCombine(e, view(eout), view(shared_down), view(picks), view(out), cargs);
    }
}
