//! Bucket-chunked Metal 4 NAX EXL3 routed MoE for 4K prompt chunks: reads each of 384 experts once per chunk.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const x3_nax_moe = @import("exl3_proj").exl3_nax_moe;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");

const Ref = glue.Ref;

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
    slice_bucket_pairs: usize,
    local_pairs: usize,
    slice_picks: usize,
    slice_wts: usize,
    slice_fused_ids: usize,
    slice_fused_sources: usize,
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
    const slice_bucket_pairs = take(&cur, cap * 4);
    const local_pairs = take(&cur, cap * 4);
    const slice_picks = take(&cur, cap * 4);
    const slice_wts = take(&cur, cap * 4);
    const slice_fused_ids = take(&cur, cap * 2 * 4);
    const slice_fused_sources = take(&cur, cap * 2 * 4);
    const ind = take(&cur, 5 * 16);
    return .{
        .all_buckets = all_buckets,
        .all_pairs = all_pairs,
        .total_buckets = total_buckets,
        .slice_buckets = slice_buckets,
        .slice_bucket_pairs = slice_bucket_pairs,
        .local_pairs = local_pairs,
        .slice_picks = slice_picks,
        .slice_wts = slice_wts,
        .slice_fused_ids = slice_fused_ids,
        .slice_fused_sources = slice_fused_sources,
        .ind = ind,
        .total = cur,
    };
}

/// Scratch bytes needed by `expertsNaxChunked` for up to `max_all_slots = rows * topk` prompt slots.
pub fn naxMoeChunkedScratchBytes(hidden: usize, expert_width: usize, max_all_slots: usize) !usize {
    const cap: usize = x3_nax_moe.slice_cap_slots;
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, cap * 2);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, cap);
    const tail_off = @max(gu_part, dn_part);
    return tailLayout(tail_off, max_all_slots).total;
}

/// True when `expertsNaxChunked` can run all `rows` in one expert-grouped pass using `scratch` + `eout`.
pub fn canNaxExpertsChunked(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32, scratch_bytes: usize, eout_bytes: usize) bool {
    if (rows <= 512 or rows > 4096 or topk == 0 or topk > 8) return false;
    if (t.count == 0 or t.count > 512 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id) return false;
    const expected_up_off = t.gate.off + @as(usize, t.count) * @sizeOf(x3.ExpertDescriptor);
    if (t.up.off != expected_up_off) return false;
    const all_slots: usize = @as(usize, rows) * topk;
    const max_b = @min(all_slots, @as(usize, t.count) + (all_slots + 31) / 32);
    if (max_b > x3_nax_moe.max_all_buckets) return false;
    if (all_slots * hidden * 2 > eout_bytes) return false;
    const cap: usize = x3_nax_moe.slice_cap_slots;
    const gu_sums_off = x3_fast.sumsOffset(hidden, cap * 2) catch return false;
    if (cap * expert_width * 2 > gu_sums_off) return false;
    const need = naxMoeChunkedScratchBytes(hidden, expert_width, all_slots) catch return false;
    return need <= scratch_bytes;
}

/// Runs routed MoE across all `rows` (up to 4096) in 96-bucket indirect slices so each expert is read once.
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
    const all_slots: usize = @as(usize, rows) * topk;
    const cap: u32 = x3_nax_moe.slice_cap_slots;
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, @as(usize, cap) * 2);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, cap);
    const tl = tailLayout(@max(gu_part, dn_part), all_slots);

    const all_buckets = view(at(scratch, tl.all_buckets));
    const all_pairs = view(at(scratch, tl.all_pairs));
    const total_buckets = view(at(scratch, tl.total_buckets));
    const slice_buckets = view(at(scratch, tl.slice_buckets));
    const slice_bucket_pairs = view(at(scratch, tl.slice_bucket_pairs));
    const local_pairs = view(at(scratch, tl.local_pairs));
    const slice_picks = view(at(scratch, tl.slice_picks));
    const slice_wts = view(at(scratch, tl.slice_wts));
    const slice_fused_ids = view(at(scratch, tl.slice_fused_ids));
    const slice_fused_ids_up = view(at(scratch, tl.slice_fused_ids + @as(usize, cap) * 4));
    const slice_fused_sources = view(at(scratch, tl.slice_fused_sources));
    const slice_fused_sources_up = view(at(scratch, tl.slice_fused_sources + @as(usize, cap) * 4));
    const ind_base = at(scratch, tl.ind);
    const ind_rot_in = view(ind_base);
    const ind_gu = view(at(ind_base, 16));
    const ind_swiglu = view(at(ind_base, 32));
    const ind_dn = view(at(ind_base, 48));
    const ind_rot_out = view(at(ind_base, 64));

    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    const x_rot_gate = view(scratch);
    const x_rot_up = view(at(scratch, @as(usize, cap) * hidden * 2));
    const gu_sums_off = try x3_fast.sumsOffset(hidden, @as(usize, cap) * 2);
    const gu_sums_gate = view(at(scratch, gu_sums_off));
    const gu_sums_up = view(at(scratch, gu_sums_off + @as(usize, cap) * expert_width * 4));
    const dn_sums_off = try x3_fast.sumsOffset(expert_width, cap);
    const dn_sums = view(at(scratch, dn_sums_off));

    nm.encodeBucketAll(e, view(picks), all_buckets, all_pairs, total_buckets, @intCast(all_slots), t.count);

    const max_b = @min(all_slots, @as(usize, t.count) + (all_slots + 31) / 32);
    const num_slices: u32 = @intCast((max_b + x3_nax_moe.slice_buckets_step - 1) / x3_nax_moe.slice_buckets_step);
    const gu_experts = x3.Experts{ .descriptors = gate_desc, .count = @as(usize, t.count) * 2, .k = hidden, .n = expert_width };
    const dn_experts = x3.Experts{ .descriptors = down_desc, .count = t.count, .k = expert_width, .n = hidden };

    for (0..num_slices) |si| {
        nm.encodeSlicePrep(e, all_buckets, all_pairs, total_buckets, view(wts), slice_buckets, slice_bucket_pairs, local_pairs, slice_picks, slice_wts, slice_fused_ids, slice_fused_sources, ind_rot_in, .{
            .slice_idx = @intCast(si),
            .b_step = x3_nax_moe.slice_buckets_step,
            .cap_slots = cap,
            .topk = topk,
            .num_experts = t.count,
            .n_gu_tiles = expert_width / 32,
            .n_dn_tiles = hidden / 32,
            .hidden = hidden,
            .expert_width = expert_width,
        });
        try x3_fast.encode.encodeIndexedRotateInIndirectNoBarrier(fp, e, gu_experts, view(in), x_rot_gate, ind_rot_in, .{
            .count = cap,
            .x_stride = hidden,
            .y_stride = expert_width,
            .input_ids = slice_fused_sources,
            .input_rows = rows,
            .output_rows = cap,
            .routes = .{ .ids = slice_fused_ids, .repeat = 1 },
        });
        try x3_fast.encode.encodeIndexedRotateInIndirectNoBarrier(fp, e, gu_experts, view(in), x_rot_up, ind_rot_in, .{
            .count = cap,
            .x_stride = hidden,
            .y_stride = expert_width,
            .input_ids = slice_fused_sources_up,
            .input_rows = rows,
            .output_rows = cap,
            .routes = .{ .ids = slice_fused_ids_up, .repeat = 1 },
        });
        e.barrier();
        nm.encodeP32Slice(e, kind, x_rot_gate, gate_desc, slice_buckets, slice_bucket_pairs, gu_sums_gate, ind_gu, cap, hidden, expert_width, t.count);
        x3_fast.encode.encodeRotSwiGLUPreRotateIndirect(fp, e, gu_sums_gate, gu_sums_up, slice_wts, slice_picks, slice_fused_ids, gate_desc, down_desc, x_rot_gate, ind_swiglu, .{
            .rows = cap,
            .k = expert_width,
            .weighted = 1,
            .experts = t.count,
            .gateup_experts = t.count * 2,
            .up_row_off = cap,
            .act_quant = 1,
            .limit = limit,
        });
        nm.encodeP32Slice(e, kind, x_rot_gate, down_desc, slice_buckets, slice_bucket_pairs, dn_sums, ind_dn, cap, expert_width, hidden, t.count);
        try x3_fast.encode.encodeIndexedRotateOutIndirect(fp, e, dn_experts, dn_sums, view(eout), ind_rot_out, .{
            .count = cap,
            .x_stride = expert_width,
            .y_stride = hidden,
            .output_ids = local_pairs,
            .output_rows = all_slots,
            .routes = .{ .ids = slice_picks, .repeat = 1 },
        });
    }

    nm.encodeEoutCombine(e, view(eout), view(shared_down), view(picks), view(out), .{
        .rows = rows,
        .hidden = hidden,
        .topk = topk,
        .num_experts = t.count,
        .has_shared = @intFromBool(has_shared),
    });
}
