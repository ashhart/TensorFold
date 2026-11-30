//! `ernie5_5-layer-dsa`'s stages, each against float64 from the device's own inputs (at `ref.rows` where costly).
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("ernie5_5_layer_dsa_ref.zig");
const l1 = @import("ernie5_5_layer_hca_ref.zig");

const T = ref.T;
const hidden = ref.hidden;
const q_lora = ref.q_lora;
const kv_lora = ref.kv_lora;
const nope = ref.nope;
const vd = ref.vd;
const heads = ref.heads;
const qh = ref.qh;
const row = ref.row;
const ix_heads = ref.ix_heads;
const ix_dim = ref.ix_dim;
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

/// Every row of a device bf16 buffer of `len` elements, as float64.
fn all(a: std.mem.Allocator, rig: *rig_.Rig, ptr: u64, len: usize) ![]f64 {
    return l1.devF64(a, rig, ptr, len);
}

pub fn run(a: std.mem.Allocator, w: *const ref.Weights, rig: *rig_.Rig, dd: anytype, h: []const u16, tok: []const i32, cnt: []const i32) !void {
    const inv = cuda.mla.ropeFreqs(ref.theta);
    const hr = try a.alloc(f64, n * hidden);
    for (ref.rows, 0..) |r, j| {
        for (hr[j * hidden ..][0..hidden], h[r * hidden ..][0..hidden]) |*o, v| o.* = ref.bf(v);
    }
    // q_a and its norm, kv_a and the latent cache row
    const qr = try atRows(a, rig, dd.qr, q_lora);
    l1.stage("q_a", qr, try ref.proj(a, hr, n, hidden, w.q_a, true), q_lora);
    ref.normRows(qr, q_lora, q_lora, w.q_norm);
    const qrn = try atRows(a, rig, dd.qrn, q_lora);
    l1.stage("q_a's norm", qrn, qr, q_lora);
    const kv = try atRows(a, rig, dd.kv, row);
    l1.stage("kv_a", kv, try ref.proj(a, hr, n, hidden, w.kv_a, true), row);
    for (ref.rows, 0..) |r, j| ref.latentRow(kv[j * row ..][0..row], w.kv_norm, &inv, r);
    l1.stage("the cache row", try atRows(a, rig, dd.cache, row), kv, row);
    // q_b, then q absorbed with its rope dims turned
    const q = try atRows(a, rig, dd.q, heads * qh);
    l1.stage("q_b", q, try ref.proj(a, qrn, n, q_lora, w.q_b, true), qh);
    const qa = try a.alloc(f64, n * heads * row);
    var qq: [qh]f64 = undefined;
    for (ref.rows, 0..) |r, j| for (0..heads) |hi| {
        @memcpy(&qq, q[(j * heads + hi) * qh ..][0..qh]);
        ref.gptj(qq[nope..qh], &inv, r);
        for (qq[nope..qh]) |*e| e.* = ref.bfr(e.*);
        ref.absorb(w, hi, &qq, qa[(j * heads + hi) * row ..][0..row]);
    };
    const qad = try atRows(a, rig, dd.qa, heads * row);
    l1.stage("absorb and q's turn", qad, qa, row);
    // the indexer: every row's key, the chosen rows' q and weights
    const kraw = try all(a, rig, dd.ixk_raw, T * ix_dim);
    for (0..T) |t| ref.indexKey(kraw[t * ix_dim ..][0..ix_dim], w.k_w, w.k_b, &inv, t);
    const keys = try all(a, rig, dd.ixk, T * ix_dim);
    l1.stage("indexer keys", keys, kraw, ix_dim);
    const qi = try atRows(a, rig, dd.qi_raw, ix_heads * ix_dim);
    for (ref.rows, 0..) |r, j| for (0..ix_heads) |hi| {
        const x = qi[(j * ix_heads + hi) * ix_dim ..][0..ix_dim];
        ref.neox(x[0..ref.rope], &inv, r);
        for (x) |*e| e.* = ref.bfr(e.*);
    };
    const qid = try atRows(a, rig, dd.qi, ix_heads * ix_dim);
    l1.stage("indexer q", qid, qi, ix_dim);
    const wb = std.mem.bytesAsSlice(f32, try rig.bytes(dd.wts, T * ix_heads * 4));
    const wts = try a.alloc(f64, n * ix_heads);
    for (ref.rows, 0..) |r, j| {
        for (wts[j * ix_heads ..][0..ix_heads], wb[r * ix_heads ..][0..ix_heads]) |*o, v| o.* = v;
    }
    l1.stage("indexer weights (fp32)", wts, try ref.projBf(a, hr, n, hidden, w.ix_w, ix_heads, false), ix_heads);
    // the scores from the device's q, keys and weights; every row's list from the device's scores
    const sb = std.mem.bytesAsSlice(f32, try a.dupe(u8, try rig.bytes(dd.scores, T * T * 4)));
    const sc = try a.alloc(f64, T);
    var worst: f64 = 0;
    for (ref.rows, 0..) |r, j| {
        const m = ref.scoreRow(sc, qid[j * ix_heads * ix_dim ..][0 .. ix_heads * ix_dim], wts[j * ix_heads ..][0..ix_heads], keys, r);
        var top: f64 = 0;
        for (sc[0..m]) |v| top = @max(top, @abs(v));
        for (sc[0..m], sb[r * T ..][0..m]) |v, g| worst = @max(worst, if (top > 0) @abs(g - v) / top else @abs(g - v));
    }
    std.debug.print("stage indexer scores: |error| / the row's largest score, max {e:.3} over {d} rows\n", .{ worst, n });
    const want = try a.alloc(u32, ref.list);
    var same: usize = 0;
    for (0..T) |r| {
        const m = if (r + 1 > ref.window) r + 1 - ref.window else 0;
        for (sc[0..m], sb[r * T ..][0..m]) |*o, v| o.* = v;
        const k = try ref.keysOf(a, r, sc[0..m], want);
        const got = tok[r * ref.list ..][0..@intCast(cnt[r])];
        var eq = got.len == k;
        if (eq) for (got, want[0..k]) |g, e| {
            if (g != e) eq = false;
        };
        same += @intFromBool(eq);
    }
    std.debug.print("stage top-k and window: {d} of {d} rows' lists equal to the host's choice from the device's scores\n", .{ same, T });
    try check.expect(same == T, "ernie5_5-layer-dsa: {d} rows' lists differ from the device's own scores' top-k", .{T - same});
    // attention from the device's absorbed q, cache and lists, then the expand, VHA, gate, out gate and o_proj
    const cache = try all(a, rig, dd.cache, T * row);
    const ol = try a.alloc(f64, n * heads * kv_lora);
    const ks = try a.alloc(u32, ref.list);
    const ssc = try a.alloc(f64, ref.list);
    for (ref.rows, 0..) |r, j| {
        const got = tok[r * ref.list ..][0..@intCast(cnt[r])];
        for (ks[0..got.len], got) |*o, t| o.* = @intCast(t);
        for (0..heads) |hi| ref.attendHead(qad[(j * heads + hi) * row ..][0..row], cache, ks[0..got.len], w.sinks[hi], ssc, ol[(j * heads + hi) * kv_lora ..][0..kv_lora]);
    }
    const old = try atRows(a, rig, dd.ol, heads * kv_lora);
    l1.stage("attention's latent out", old, ol, kv_lora);
    const o = try a.alloc(f64, n * heads * vd);
    for (0..n) |j| for (0..heads) |hi| ref.expand(w, hi, old[(j * heads + hi) * kv_lora ..][0..kv_lora], o[(j * heads + hi) * vd ..][0..vd]);
    const od = try atRows(a, rig, dd.o, heads * vd);
    l1.stage("expand", od, o, vd);
    for (0..n) |j| ref.vhaRow(w, od[j * heads * vd ..][0 .. heads * vd]);
    const ov = try atRows(a, rig, dd.ov, heads * vd);
    l1.stage("VHA", ov, od, vd);
    const g = try atRows(a, rig, dd.g, heads * vd);
    l1.stage("gate", g, try ref.proj(a, qrn, n, q_lora, w.gate, true), vd);
    for (ov, g) |*x, gv| x.* = ref.bfr(x.* * ref.bfr(1 / (1 + @exp(-gv))));
    const y = try atRows(a, rig, dd.y, heads * vd);
    l1.stage("out gate", y, ov, vd);
    l1.stage("o_proj", try atRows(a, rig, dd.out, hidden), try ref.proj(a, y, n, heads * vd, w.o, true), hidden);
}
