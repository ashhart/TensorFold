//! DeepSeek-V4.1 universal exact-rounded MoE lane: B2 radix-2048 prefill + int64/int96 small-row & decode.
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const x3_oz_small = @import("exl3_proj").exl3_ozaki_small;
const x3_oz_moe = @import("exl3_proj").exl3_ozaki_moe;
const x3_oz_moe_small = @import("exl3_proj").exl3_ozaki_moe_small;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");
const x3_dec = @import("exl3_decode_lane.zig");

const Ref = glue.Ref;
const Matrix = x3.Matrix;

/// Row threshold at which prompt MoE switches from exact int64/int96 small-row kernels to B2 radix-2048 NAX.
pub const moe_min_rows: u32 = 64;

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn viewXe(r: xe.Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, off: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + off };
}

fn toSmallHc(hc: ?x3_fast.encode.HcPost) ?x3_oz_moe_small.HcPost {
    const h = hc orelse return null;
    return .{ .res = h.res, .post = h.post, .comb = h.comb, .out = h.out };
}

pub const Kinds = struct { gu: x3_oz_moe_small.WidthKind, dn: x3_oz_moe_small.WidthKind };

/// Single-pass width classification and shape check for routed h5/h6/h8 mul1 experts.
pub fn classify(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32) ?Kinds {
    if (t.count == 0 or t.count > x3_oz_moe.max_experts or topk == 0 or topk > 8) return null;
    if (hidden == 0 or hidden > 5120 or hidden % 128 != 0) return null;
    if (expert_width == 0 or expert_width > 5120 or expert_width % 128 != 0) return null;
    const wg = x3_oz_moe_small.descriptorsWidth(viewXe(t.gate), t.count);
    const wu = x3_oz_moe_small.descriptorsWidth(viewXe(t.up), t.count);
    const wd = x3_oz_moe_small.descriptorsWidth(viewXe(t.down), t.count);
    if (wg == .unsupported or wu == .unsupported or wd == .unsupported) return null;
    return .{ .gu = if (wg == wu) wg else .mixed, .dn = wd };
}

/// True when expert tables are h5/h6/h8 mul1 and supported by universal exact-rounded MoE.
pub fn eligible(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32) bool {
    return classify(t, hidden, expert_width, topk) != null;
}

pub const DecodeLayout = struct {
    tail: usize,
    w1_xq: usize,
    w1_ex: usize,
    w3_xq: usize,
    w3_ex: usize,
    sg: usize,
    su: usize,
    w2_xq: usize,
    w2_ex: usize,
    w2_sums: usize,
};

fn decodeLayout(w1: Matrix, w2: Matrix, rows: u32, hidden: u32, expert_width: u32, topk: u32, scratch: Ref) !DecodeLayout {
    const xq1_b = x3_oz_small.small_pre.align16(@as(usize, rows) * hidden * 4);
    const ex_b = x3_oz_small.small_pre.align16(@as(usize, rows) * 4);
    const sg_b = x3_oz_small.small_pre.align16(@as(usize, rows) * w1.n * 4);
    const xq2_b = x3_oz_small.small_pre.align16(@as(usize, rows) * w2.k * 4);
    const s2_b = x3_oz_small.small_pre.align16(@as(usize, rows) * w2.n * 4);
    const wave1_need = 2 * (xq1_b + ex_b) + 2 * sg_b;
    const wave34_need = xq2_b + ex_b + s2_b;
    const shared_need = @max(wave1_need, wave34_need);
    const len = scratch.buf.length() -| scratch.off;
    if (len < shared_need) return error.ScratchTooSmall;
    const tail = (len - shared_need) & ~@as(usize, 15);
    const lay = x3_oz_moe_small.scratchLayout(rows, hidden, expert_width, topk);
    if (lay.total > tail) return error.ScratchTooSmall;
    return .{
        .tail = tail,
        .w1_xq = tail,
        .w1_ex = tail + xq1_b,
        .w3_xq = tail + xq1_b + ex_b,
        .w3_ex = tail + 2 * xq1_b + ex_b,
        .sg = tail + 2 * (xq1_b + ex_b),
        .su = tail + 2 * (xq1_b + ex_b) + sg_b,
        .w2_xq = tail,
        .w2_ex = tail + xq2_b,
        .w2_sums = tail + xq2_b + ex_b,
    };
}

/// True when shared (ozaki_small) and routed (ozaki_moe_small) decode can overlap inside `scratch`.
pub fn decodeOverlapLayoutOk(w1: Matrix, w3: Matrix, w2: Matrix, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32) bool {
    if (rows == 0 or rows > 8 or topk == 0 or topk > 8) return false;
    if (!x3_oz_small.eligible(w1, rows) or !x3_oz_small.eligible(w3, rows) or !x3_oz_small.eligible(w2, rows)) return false;
    if (w1.k != hidden or w3.k != hidden or w1.n != expert_width or w3.n != expert_width) return false;
    if (w2.k != expert_width or w2.n != hidden) return false;
    _ = decodeLayout(w1, w2, rows, hidden, expert_width, topk, scratch) catch return false;
    return true;
}

pub fn decodeOverlapEligible(
    w1: Matrix,
    w3: Matrix,
    w2: Matrix,
    t: xe.Tables,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
) bool {
    return decodeOverlapLayoutOk(w1, w3, w2, scratch, rows, hidden, expert_width, topk) and
        eligible(t, hidden, expert_width, topk);
}

/// Shared w1/w3 sum slices at the top of `scratch` for the overlapped exact Ozaki decode schedule.
pub fn decodeSharedViews(
    w1: Matrix,
    w2: Matrix,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    scratch: Ref,
) !x3_dec.SharedViews {
    const dl = try decodeLayout(w1, w2, rows, hidden, expert_width, topk, scratch);
    return .{
        .sg = .{ .buffer = scratch.buf, .offset = scratch.off + dl.sg },
        .su = .{ .buffer = scratch.buf, .offset = scratch.off + dl.su },
    };
}

pub const PreWave = struct { ep1: u32, ep3: u32, dl: DecodeLayout };

/// Wave 1a: encode shared w1/w3 rotated int32 inputs in parallel beside router gate matvec.
pub fn decodeSharedRotEnc(
    oz_small: *const x3_oz_small.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    w2: Matrix,
    in: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    scratch: Ref,
) !PreWave {
    const dl = try decodeLayout(w1, w2, rows, hidden, expert_width, topk, scratch);
    const ep1 = oz_small.nextEpoch();
    const ep3 = oz_small.nextEpoch();
    try x3_oz_small.small_pre.encodeRotEnc(oz_small, e, w1, view(in), view(at(scratch, dl.w1_xq)), view(at(scratch, dl.w1_ex)), rows, 0, ep1);
    try x3_oz_small.small_pre.encodeRotEnc(oz_small, e, w3, view(in), view(at(scratch, dl.w3_xq)), view(at(scratch, dl.w3_ex)), rows, 1, ep3);
    return .{ .ep1 = ep1, .ep3 = ep3, .dl = dl };
}

/// Wave 1b: 1x-read pre-encoded shared w1/w3 sums beside route and mixFinish.
pub fn decodeSharedPreSums(
    oz_small: *const x3_oz_small.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    pw: PreWave,
    rows: u32,
    scratch: Ref,
) !void {
    try x3_oz_small.small_pre.encodePreSums(oz_small, e, w1, view(at(scratch, pw.dl.w1_xq)), view(at(scratch, pw.dl.w1_ex)), view(at(scratch, pw.dl.sg)), rows);
    try x3_oz_small.small_pre.encodePreSums(oz_small, e, w3, view(at(scratch, pw.dl.w3_xq)), view(at(scratch, pw.dl.w3_ex)), view(at(scratch, pw.dl.su)), rows);
}

/// Waves 2-6: shared SwiGLU beside routed prep, then shared w2 fully overlapped with routed Gate+Up/SwiGLU/Down.
pub fn decodeRestPrePostKinds(
    oz_small: *const x3_oz_small.Pipelines,
    om_small: *const x3_oz_moe_small.Pipelines,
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
    kinds: Kinds,
    pw: PreWave,
) !void {
    const gate_v = viewXe(t.gate);
    const up_v = viewXe(t.up);
    const down_v = viewXe(t.down);
    const sg_v = view(at(scratch, pw.dl.sg));
    const su_v = view(at(scratch, pw.dl.su));
    // Wave 2: shared SwiGLU beside routed plan + rot_enc (disjoint scratch regions).
    try x3_oz_small.encodeSwiGLU(oz_small, e, w1, w3, view(in), sg_v, su_v, view(sact), view(sactq), rows, limit, 0, pw.ep1, 1, pw.ep3);
    x3_oz_moe_small.encodeStagePrep(om_small, e, view(in), view(picks), gate_v, up_v, down_v, view(scratch), rows, hidden, expert_width, topk, t.count, kinds.gu, kinds.dn);
    e.barrier();
    // Wave 3: shared w2 rot_enc beside contention-free routed Gate+Up.
    const ep_w2 = oz_small.nextEpoch();
    const w2_xq = view(at(scratch, pw.dl.w2_xq));
    const w2_ex = view(at(scratch, pw.dl.w2_ex));
    const w2_sums = view(at(scratch, pw.dl.w2_sums));
    try x3_oz_small.small_pre.encodeRotEnc(oz_small, e, w2, view(sactq), w2_xq, w2_ex, rows, 0, ep_w2);
    x3_oz_moe_small.encodeStageGateUp(om_small, e, view(picks), gate_v, up_v, view(scratch), rows, hidden, expert_width, topk, t.count, kinds.gu);
    e.barrier();
    // Wave 4: 1x-read shared w2 pre-sums beside routed SwiGLU+enc.
    try x3_oz_small.small_pre.encodePreSums(oz_small, e, w2, w2_xq, w2_ex, w2_sums, rows);
    x3_oz_moe_small.encodeStageSwigluEnc(om_small, e, view(picks), view(wts), gate_v, up_v, down_v, view(scratch), rows, hidden, expert_width, topk, t.count, limit);
    e.barrier();
    // Wave 5: shared w2 rotate_out beside routed Down.
    try x3_oz_small.encodeRotOut(oz_small, e, w2, view(sactq), w2_sums, view(sout), rows, false, 0, ep_w2);
    x3_oz_moe_small.encodeStageDown(om_small, e, view(picks), down_v, view(scratch), rows, hidden, expert_width, topk, t.count, kinds.dn);
    e.barrier();
    // Wave 6: exact 8-group binary-tree combine + shared_down + fused uncontracted hc_post.
    x3_oz_moe_small.encodeStageCombine(om_small, e, view(picks), down_v, view(sout), view(out), view(scratch), rows, hidden, expert_width, topk, t.count, true, toSmallHc(hc));
    e.barrier();
    x3_oz_moe.noteSmallHit();
}

/// Wave 2 shared SwiGLU beside route and mixFinish so Wave 3 hides routed rot_enc behind shared w2.
pub fn decodeSharedSwiglu(
    oz_small: *const x3_oz_small.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    in: Ref,
    sg: x3.View,
    su: x3.View,
    sact: Ref,
    sactq: Ref,
    rows: u32,
    limit: f32,
) !void {
    const ep_w1 = oz_small.takeSharedEpoch(0);
    const ep_w3 = oz_small.takeSharedEpoch(1);
    try x3_oz_small.encodeSwiGLU(oz_small, e, w1, w3, view(in), sg, su, view(sact), view(sactq), rows, limit, 0, ep_w1, 1, ep_w3);
}

/// Waves 3-7 of overlapped exact Ozaki decode (hides routed rot_enc behind shared w2; contention-free Gate+Up).
pub fn decodeRestPost(
    oz_small: *const x3_oz_small.Pipelines,
    om_small: *const x3_oz_moe_small.Pipelines,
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
    const kinds = classify(t, hidden, expert_width, topk) orelse return error.UnsupportedExl3OzakiMoeSmall;
    return decodeRestPostKinds(oz_small, om_small, e, w1, w3, w2, t, in, picks, wts, sact, sactq, sout, out, scratch, rows, hidden, expert_width, topk, limit, hc, kinds);
}

/// Waves 3-7 using pre-classified expert widths (avoids repeated 256-expert scans per decode layer).
pub fn decodeRestPostKinds(
    oz_small: *const x3_oz_small.Pipelines,
    om_small: *const x3_oz_moe_small.Pipelines,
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
    kinds: Kinds,
) !void {
    const dl = try decodeLayout(w1, w2, rows, hidden, expert_width, topk, scratch);
    const sg: x3.View = .{ .buffer = scratch.buf, .offset = scratch.off + dl.tail };
    _ = w3;
    _ = sact;
    const gate_v = viewXe(t.gate);
    const up_v = viewXe(t.up);
    const down_v = viewXe(t.down);
    const gu_wk = kinds.gu;
    const dn_wk = kinds.dn;

    // Wave 3: shared w2 sums + routed plan & rot_enc share one barrier (rot_enc hidden behind shared w2).
    const ep_w2 = oz_small.nextEpoch();
    try x3_oz_small.encodeSumsRaw(oz_small, e, w2, view(sactq), sg, rows, 0, ep_w2);
    x3_oz_moe_small.encodeStagePrep(om_small, e, view(in), view(picks), gate_v, up_v, down_v, view(scratch), rows, hidden, expert_width, topk, t.count, gu_wk, dn_wk);
    e.barrier();

    // Wave 4: shared w2 rotate_out hidden beside contention-free routed Gate+Up.
    try x3_oz_small.encodeRotOut(oz_small, e, w2, view(sactq), sg, view(sout), rows, false, 0, ep_w2);
    x3_oz_moe_small.encodeStageGateUp(om_small, e, view(picks), gate_v, up_v, view(scratch), rows, hidden, expert_width, topk, t.count, gu_wk);
    e.barrier();

    // Wave 5: routed SwiGLU + down rot_enc.
    x3_oz_moe_small.encodeStageSwigluEnc(om_small, e, view(picks), view(wts), gate_v, up_v, down_v, view(scratch), rows, hidden, expert_width, topk, t.count, limit);
    e.barrier();

    // Wave 6: routed Down.
    x3_oz_moe_small.encodeStageDown(om_small, e, view(picks), down_v, view(scratch), rows, hidden, expert_width, topk, t.count, dn_wk);
    e.barrier();

    // Wave 7: exact 8-group binary-tree combine + shared_down + fused uncontracted hc_post.
    const hc_v = toSmallHc(hc);
    x3_oz_moe_small.encodeStageCombine(om_small, e, view(picks), down_v, view(sout), view(out), view(scratch), rows, hidden, expert_width, topk, t.count, true, hc_v);
    e.barrier();
    x3_oz_moe.noteSmallHit();
}

/// Non-overlapped exact routed MoE decode (tiled small-row kernels + shared_down + optional hc_post).
pub fn decodeSequentialPost(
    om_small: *const x3_oz_moe_small.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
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
    try x3_oz_moe_small.encodeRouted(
        om_small,
        e,
        view(in),
        view(picks),
        view(wts),
        viewXe(t.gate),
        viewXe(t.up),
        viewXe(t.down),
        view(sout),
        view(out),
        view(scratch),
        rows,
        hidden,
        expert_width,
        topk,
        t.count,
        limit,
        true,
        toSmallHc(hc),
    );
    x3_oz_moe.noteSmallHit();
}

fn encodeB2Chunk(
    om: *const x3_oz_moe.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    ones: Ref,
    yr: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
) !bool {
    const pairs = rows * topk;
    const gate = viewXe(t.gate);
    const up = viewXe(t.up);
    const down = viewXe(t.down);
    if (!try x3_oz_moe.encodePlan(om, e, view(picks), rows, topk, t.count)) return false;
    if (!try x3_oz_moe.encodeRotEnc(om, e, view(in), gate, 0, topk, hidden, hidden)) return false;
    if (!try x3_oz_moe.encodeGemms(om, e, view(in), gate, t.count, pairs, hidden, expert_width, topk, 0, 0, 2 * pairs)) return false;
    if (!try x3_oz_moe.encodeRotEnc(om, e, view(in), up, 0, topk, hidden, hidden)) return false;
    if (!try x3_oz_moe.encodeGemms(om, e, view(in), up, t.count, pairs, hidden, expert_width, topk, 0, pairs, 2 * pairs)) return false;
    if (!try x3_oz_moe.encodeActRotEnc(om, e, gate, up, down, view(picks), view(wts), pairs, expert_width, t.count, limit)) return false;
    if (!try x3_oz_moe.encodeGemms(om, e, null, down, t.count, pairs, expert_width, hidden, 1, 1, 0, pairs)) return false;
    if (!try x3_oz_moe.encodeRotCombine(om, e, down, view(picks), view(ones), view(picks), view(yr), rows, hidden, topk, t.count)) return false;
    return true;
}

/// Exact-rounded prompt MoE into FP32 `yr`: B2 NAX for chunks >= moe_min_rows, int64/int96 small otherwise.
pub fn promptEncode(
    om: *const x3_oz_moe.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    ones: Ref,
    yr: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
) !bool {
    if (rows == 0) return true;
    if (!eligible(t, hidden, expert_width, topk)) return false;
    const gate = viewXe(t.gate);
    const up = viewXe(t.up);
    const down = viewXe(t.down);
    const max_chunk = @min(x3_oz_moe.max_rows, x3_oz_moe.max_slots / topk);
    if (rows >= moe_min_rows and max_chunk >= moe_min_rows) {
        var r0: u32 = 0;
        while (r0 < rows) {
            const rem = rows - r0;
            const take = @min(rem, max_chunk);
            const in_c = at(in, @as(usize, r0) * hidden * 2);
            const pk_c = at(picks, @as(usize, r0) * topk * 4);
            const wt_c = at(wts, @as(usize, r0) * topk * 4);
            const yr_c = at(yr, @as(usize, r0) * hidden * 4);
            if (take >= moe_min_rows and x3_oz_moe.supports(take, topk, t.count, hidden, expert_width, gate, up, down)) {
                if (try encodeB2Chunk(om, e, in_c, t, pk_c, wt_c, ones, yr_c, take, hidden, expert_width, topk, limit)) {
                    x3_oz_moe.noteHit();
                    r0 += take;
                    continue;
                }
                // B2 OOM fallback: zero-extra-VRAM exact int64/int96 path for remaining rows (no plain FMA).
                x3_oz_moe.noteFallback();
                try x3_oz_moe_small.encodeRouted(&om.small_pipes, e, view(in_c), view(pk_c), view(wt_c), gate, up, down, null, view(yr_c), view(scratch), rem, hidden, expert_width, topk, t.count, limit, false, null);
                x3_oz_moe.noteSmallHit();
                return true;
            }
            try x3_oz_moe_small.encodeRouted(&om.small_pipes, e, view(in_c), view(pk_c), view(wt_c), gate, up, down, null, view(yr_c), view(scratch), take, hidden, expert_width, topk, t.count, limit, false, null);
            x3_oz_moe.noteSmallHit();
            r0 += take;
        }
        return true;
    }
    try x3_oz_moe_small.encodeRouted(&om.small_pipes, e, view(in), view(picks), view(wts), gate, up, down, null, view(yr), view(scratch), rows, hidden, expert_width, topk, t.count, limit, false, null);
    x3_oz_moe.noteSmallHit();
    return true;
}
