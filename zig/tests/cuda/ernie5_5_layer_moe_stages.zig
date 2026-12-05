//! `ernie5_5-layer-moe`'s stages, each against float64 from the device's own inputs at `ref.rows` (picks at every row).
const std = @import("std");
const core = @import("core");
const mhc_ = @import("ernie5_5_mhc_cuda");
const moe_ = @import("ernie5_5_moe_cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("ernie5_5_layer_moe_ref.zig");
const l1 = @import("ernie5_5_layer_hca_ref.zig");
const l2 = @import("ernie5_5_layer_dsa_ref.zig");

const mh = mhc_.mhc;
const rt = moe_.route;
const aref = core.act_ref;
const T = ref.T;
const hidden = ref.hidden;
const wide = ref.wide;
const latent = ref.latent;
const inter = ref.inter;
const experts = ref.experts;
const topk = ref.topk;
const n = ref.rows.len;

/// Rows `ref.rows` of a device bf16 [T][width] buffer, as float64.
fn atRows(a: std.mem.Allocator, rig: *rig_.Rig, ptr: u64, width: usize) ![]f64 {
    const b = std.mem.bytesAsSlice(u16, try rig.bytes(ptr, T * width * 2));
    const out = try a.alloc(f64, n * width);
    for (ref.rows, 0..) |r, j| {
        for (out[j * width ..][0..width], b[r * width ..][0..width]) |*o, v| o.* = ref.bf(v);
    }
    return out;
}

/// Every row of a device fp32 [T][width] buffer, copied out.
fn f32All(a: std.mem.Allocator, rig: *rig_.Rig, ptr: u64, width: usize) ![]f32 {
    const out = try a.alloc(f32, T * width);
    @memcpy(std.mem.sliceAsBytes(out), try rig.bytes(ptr, T * width * 4));
    return out;
}

/// An fp32 stage at `ref.rows` against float64: the largest |error| over its row's RMS.
fn stage32(name: []const u8, got: []const f32, want: []const f64, width: usize) void {
    var worst: f64 = 0;
    for (ref.rows, 0..) |r, j| {
        const wr = want[j * width ..][0..width];
        var sq: f64 = 0;
        for (wr) |v| sq += v * v;
        const rr = @sqrt(sq / @as(f64, @floatFromInt(width)));
        for (got[r * width ..][0..width], wr) |g, v| worst = @max(worst, if (rr > 0) @abs(g - v) / rr else @abs(g - v));
    }
    std.debug.print("stage {s} (fp32): |error| / row RMS max {e:.3} over {d} rows\n", .{ name, worst, n });
}

/// The router contract's check of one row's picks: every pick ranks within 2^-20 (|r| + 1) of the best unpicked.
fn nearTie(w: *const ref.Weights, l: []const f32, ids: []const i32) bool {
    var low = std.math.inf(f64);
    var high = -std.math.inf(f64);
    for (0..experts) |e| {
        const v = rt.rank(l, w.bias, e);
        if (std.mem.indexOfScalar(i32, ids, @intCast(e)) != null) low = @min(low, v) else high = @max(high, v);
    }
    return low >= high - 0x1p-20 * (@abs(high) + 1);
}

pub fn run(a: std.mem.Allocator, w: *const ref.Weights, rig: *rig_.Rig, dd: anytype, x: []const u16) !void {
    // mHC pre from the streams: h (bf16), post and comb (fp32)
    const t = try a.alloc(f64, wide);
    const xr = try a.alloc(f64, n * wide);
    const h = try a.alloc(f64, n * hidden);
    const pw = try a.alloc(f64, n * 4);
    const cm = try a.alloc(f64, n * 16);
    const nw = ref.normF64(w);
    var row: mh.Row = undefined;
    for (ref.rows, 0..) |r, j| {
        ref.streamsOf(x, r, xr[j * wide ..][0..wide]);
        mh.pre(xr[j * wide ..][0..wide], w.fnw, &w.scale, &w.base, &nw, ref.params, mh.exact, t[0..wide], &row);
        ref.preH(xr[j * wide ..][0..wide], w, &nw, t[0..wide], h[j * hidden ..][0..hidden]);
        @memcpy(pw[j * 4 ..][0..4], &row.post);
        @memcpy(cm[j * 16 ..][0..16], &row.comb);
    }
    const post = try f32All(a, rig, dd.post, 4);
    const comb = try f32All(a, rig, dd.comb, 16);
    stage32("mHC pre's post", post, pw, 4);
    stage32("mHC pre's comb", comb, cm, 16);
    const hd = try atRows(a, rig, dd.h, hidden);
    l1.stage("mHC pre's h", hd, h, hidden);
    // the router's logits from the device's h, then every row's picks and weights from the device's logits
    const lg = try f32All(a, rig, dd.logits, 2 * experts);
    stage32("router logits", lg, try l2.projBf(a, hd, n, hidden, w.router, 2 * experts, false), 2 * experts);
    const ids = try a.alloc(i32, T * topk);
    @memcpy(std.mem.sliceAsBytes(ids), try rig.bytes(dd.ids, T * topk * 4));
    const wts = try f32All(a, rig, dd.wts, topk);
    var hid: [topk]u32 = undefined;
    var hw: [topk]f64 = undefined;
    var same: usize = 0;
    var ties: usize = 0;
    var w_off: usize = 0;
    for (0..T) |r| {
        const l = lg[r * 2 * experts ..][0 .. 2 * experts];
        const got = ids[r * topk ..][0..topk];
        _ = ref.route(w, l, &hid, &hw);
        var eq = true;
        for (got, hid) |g, e| eq = eq and g == @as(i32, @intCast(e));
        if (eq) same += 1 else if (nearTie(w, l, got)) ties += 1;
        var gid: [topk]u32 = undefined;
        for (&gid, got) |*o, g| o.* = @intCast(g);
        rt.weights(l, w.rscale, &gid, &hw);
        for (wts[r * topk ..][0..topk], hw) |g, v| w_off += @intFromBool(!(@abs(g - v) <= @abs(v) * 0x1p-20 + 1e-30));
    }
    std.debug.print("stage router picks: {d} of {d} rows equal the host's choice from the device's logits, {d} near-ties swapped; {d} weights off\n", .{ same, T, ties, w_off });
    try check.expect(same + ties == T and w_off == 0, "ernie5_5-layer-moe: {d} rows' picks or {d} weights off the device's own logits", .{ T - same - ties, w_off });
    // fc1; each pick's up from the device's fc1 row; the downs' weighted sum from the device's up rows
    l1.stage("fc1", try atRows(a, rig, dd.lat, latent), try ref.proj(a, hd, n, hidden, w.fc1, true), latent);
    const lat = try atRows(a, rig, dd.lat, latent);
    const ub = std.mem.bytesAsSlice(u16, try a.dupe(u8, try rig.bytes(dd.up, ref.pairs * inter * 2)));
    const got_up = try a.alloc(f64, n * topk * inter);
    const want_up = try a.alloc(f64, n * topk * inter);
    const routed = try a.alloc(f64, n * latent);
    @memset(routed, 0);
    var ex = try ref.Expert.init(a);
    for (ref.rows, 0..) |r, j| for (0..topk) |k| {
        const p = r * topk + k;
        const gu = got_up[(j * topk + k) * inter ..][0..inter];
        for (gu, ub[p * inter ..][0..inter]) |*o, v| o.* = ref.bf(v);
        try ex.load(@intCast(ids[p]));
        ex.up(lat[j * latent ..][0..latent], want_up[(j * topk + k) * inter ..][0..inter]);
        ex.down(gu);
        for (routed[j * latent ..][0..latent], ex.y) |*o, y| o.* += wts[p] * y;
    };
    for (routed) |*v| v.* = ref.bfr(v.*);
    l1.stage("experts' up (SiTU)", got_up, want_up, inter);
    const rs = try atRows(a, rig, dd.rsum, latent);
    l1.stage("experts' downs' weighted sum", rs, routed, latent);
    ref.normRows(rs, latent, latent, w.latent_norm);
    const ln = try atRows(a, rig, dd.ln, latent);
    l1.stage("latent norm", ln, rs, latent);
    const f2 = try atRows(a, rig, dd.pair, hidden);
    l1.stage("fc2", f2, try ref.proj(a, ln, n, latent, w.fc2, true), hidden);
    // the shared expert: gate and up from the device's h, SiTU from its gate and up, the down from its SiTU
    const sg = try atRows(a, rig, dd.sg, inter);
    l1.stage("shared gate", sg, try ref.proj(a, hd, n, hidden, w.s_gate, true), inter);
    const su = try atRows(a, rig, dd.su, inter);
    l1.stage("shared up", su, try ref.proj(a, hd, n, hidden, w.s_up, true), inter);
    for (sg, su) |*g, u| g.* = ref.bfr(aref.situ(g.*, u, ref.beta, ref.lin));
    const sa = try atRows(a, rig, dd.sa, inter);
    l1.stage("shared SiTU", sa, sg, inter);
    const sh = try atRows(a, rig, dd.pair + T * hidden * 2, hidden);
    l1.stage("shared down", sh, try ref.proj(a, sa, n, inter, w.s_down, true), hidden);
    // fc2 and the shared expert added, then mHC post from the device's sum, the streams, post and comb
    for (f2, sh) |*f, s| f.* = ref.bfr(f.* + s);
    const sum = try atRows(a, rig, dd.ffn, hidden);
    l1.stage("fc2 + shared", sum, f2, hidden);
    const want = try a.alloc(f64, n * wide);
    for (ref.rows, 0..) |r, j| {
        var p4: [4]f32 = undefined;
        var c16: [16]f32 = undefined;
        @memcpy(&p4, post[r * 4 ..][0..4]);
        @memcpy(&c16, comb[r * 16 ..][0..16]);
        const o = want[j * wide ..][0..wide];
        mh.post(sum[j * hidden ..][0..hidden], xr[j * wide ..][0..wide], &p4, &c16, mh.exact, o);
        for (o) |*v| v.* = ref.bfr(v.*);
    }
    l1.stage("mHC post", try atRows(a, rig, dd.out, wide), want, wide);
}
