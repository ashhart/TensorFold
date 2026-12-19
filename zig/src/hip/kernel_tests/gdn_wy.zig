//! Chunked WY GDN prefill correctness: non-multiple-of-64 tails, 1K/8K/32K vs upstream HIP and FP64 host reference.

const std = @import("std");
const rig = @import("rig.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const gdn_wy = @import("../launches/gdn_wy.zig");
const exl3 = @import("../launches/exl3.zig");

const d: usize = 128;
const eps: f32 = 1e-6;
const inv_sqrt_d: f32 = 0.08838834764831844;

const Shape = struct {
    length: usize,
    key_heads: usize,
    value_heads: usize,
    sigmoid_gate: bool = true,
    use_cst: bool = true,
};

const Fixture = struct {
    qkv: []u16,
    z: []u16,
    a_in: []u16,
    b_in: []u16,
    cw: []f32,
    cst: []f32,
    qw: []f32,
    kw_w: []f32,
    a_log: []f32,
    dt_bias: []f32,
    norm_w: []f32,
    state0: []f32,

    fn make(t: *const Rig, sh: Shape, seed: u64) !Fixture {
        var rng: rig.Rng = .{ .state = seed };
        const kw = sh.key_heads * d;
        const vw = sh.value_heads * d;
        const ch = 2 * kw + vw;
        const f: Fixture = .{
            .qkv = try gpa.alloc(u16, sh.length * ch),
            .z = try gpa.alloc(u16, sh.length * vw),
            .a_in = try gpa.alloc(u16, sh.length * sh.value_heads),
            .b_in = try gpa.alloc(u16, sh.length * sh.value_heads),
            .cw = try gpa.alloc(f32, ch * 4),
            .cst = try gpa.alloc(f32, 3 * ch),
            .qw = try gpa.alloc(f32, d),
            .kw_w = try gpa.alloc(f32, d),
            .a_log = try gpa.alloc(f32, sh.value_heads),
            .dt_bias = try gpa.alloc(f32, sh.value_heads),
            .norm_w = try gpa.alloc(f32, d),
            .state0 = try gpa.alloc(f32, sh.value_heads * d * d),
        };
        for (f.qkv) |*x| x.* = t.bits(@floatCast(rng.unit() * 0.8));
        for (f.z) |*x| x.* = t.bits(@floatCast(rng.unit() * 1.5));
        for (f.a_in) |*x| x.* = t.bits(@floatCast(rng.unit() - 2.0));
        for (f.b_in) |*x| x.* = t.bits(@floatCast(rng.unit() * 1.5));
        for (f.cw) |*x| x.* = rng.unit() * 0.5;
        for (f.cst) |*x| x.* = if (sh.use_cst) rng.unit() * 0.3 else 0.0;
        for (f.qw, f.kw_w, f.norm_w) |*q, *k, *nw| {
            q.* = inv_sqrt_d * inv_sqrt_d;
            k.* = inv_sqrt_d;
            nw.* = 0.8 + 0.4 * rng.unit();
        }
        for (f.a_log, f.dt_bias, 0..) |*al, *dt, h| {
            al.* = @floatCast(-0.7 + 2.7 * @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(sh.value_heads)));
            dt.* = -1.5 + 0.5 * rng.unit();
        }
        for (f.state0) |*x| x.* = rng.unit() * 0.1;
        return f;
    }

    fn free(f: Fixture) void {
        gpa.free(f.qkv);
        gpa.free(f.z);
        gpa.free(f.a_in);
        gpa.free(f.b_in);
        gpa.free(f.cw);
        gpa.free(f.cst);
        gpa.free(f.qw);
        gpa.free(f.kw_w);
        gpa.free(f.a_log);
        gpa.free(f.dt_bias);
        gpa.free(f.norm_w);
        gpa.free(f.state0);
    }
};

fn relL2F32(got: []const f32, want: []const f64) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (got, want) |g, w| {
        if (!std.math.isFinite(g) or !std.math.isFinite(w)) return std.math.inf(f64);
        const diff = @as(f64, g) - w;
        num += diff * diff;
        den += w * w;
    }
    return if (den > 0) @sqrt(num / den) else @sqrt(num);
}

fn relL2F32Pair(got: []const f32, want: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (got, want) |g, w| {
        if (!std.math.isFinite(g) or !std.math.isFinite(w)) return std.math.inf(f64);
        const diff = @as(f64, g) - @as(f64, w);
        num += diff * diff;
        den += @as(f64, w) * @as(f64, w);
    }
    return if (den > 0) @sqrt(num / den) else @sqrt(num);
}

fn relL2Act(t: *const Rig, got: []const u16, want: []const f64) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (got, want) |g, w| {
        const gv = t.value(g);
        if (!std.math.isFinite(gv) or !std.math.isFinite(w)) return std.math.inf(f64);
        const diff = gv - w;
        num += diff * diff;
        den += w * w;
    }
    return if (den > 0) @sqrt(num / den) else @sqrt(num);
}

fn relL2ActPair(t: *const Rig, got: []const u16, want: []const u16) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (got, want) |g, w| {
        const gv = t.value(g);
        const wv = t.value(w);
        if (!std.math.isFinite(gv) or !std.math.isFinite(wv)) return std.math.inf(f64);
        const diff = gv - wv;
        num += diff * diff;
        den += wv * wv;
    }
    return if (den > 0) @sqrt(num / den) else @sqrt(num);
}

/// Independent FP64 host reference for the full GDN layer: conv4 + SiLU + QK-norm + gate/beta + delta scan + gnorm.
fn referenceFp64(t: *const Rig, sh: Shape, f: Fixture, out_ref: []f64, state_ref: []f64, nst_ref: []f64) !void {
    const kw = sh.key_heads * d;
    const vw = sh.value_heads * d;
    const ch = 2 * kw + vw;
    const q = try gpa.alloc(f64, sh.length * kw);
    defer gpa.free(q);
    const k = try gpa.alloc(f64, sh.length * kw);
    defer gpa.free(k);
    const v = try gpa.alloc(f64, sh.length * vw);
    defer gpa.free(v);
    for (0..3) |tap| {
        for (0..ch) |c| {
            const wt = sh.length + tap;
            nst_ref[tap * ch + c] = if (wt < 3)
                (if (sh.use_cst) @as(f64, f.cst[wt * ch + c]) else 0.0)
            else
                t.value(f.qkv[(wt - 3) * ch + c]);
        }
    }
    for (0..sh.length) |r| {
        for (0..2 * sh.key_heads) |hd| {
            var tmp: [d]f64 = undefined;
            var ss: f64 = 0;
            for (0..d) |i| {
                const c = hd * d + i;
                var acc: f64 = 0;
                for (0..4) |tap| {
                    const wt = r + tap;
                    const x = if (wt < 3)
                        (if (sh.use_cst) @as(f64, f.cst[wt * ch + c]) else 0.0)
                    else
                        t.value(f.qkv[(wt - 3) * ch + c]);
                    acc += x * @as(f64, f.cw[c * 4 + tap]);
                }
                const s = acc / (1.0 + @exp(-acc));
                tmp[i] = s;
                ss += s * s;
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, d) + @as(f64, eps));
            const is_q = hd < sh.key_heads;
            const head = if (is_q) hd else hd - sh.key_heads;
            const dst = if (is_q) q[(r * sh.key_heads + head) * d ..][0..d] else k[(r * sh.key_heads + head) * d ..][0..d];
            const nw = if (is_q) f.qw else f.kw_w;
            for (0..d) |i| dst[i] = tmp[i] * inv * @as(f64, nw[i]);
        }
        for (0..vw) |vc| {
            const c = 2 * kw + vc;
            var acc: f64 = 0;
            for (0..4) |tap| {
                const wt = r + tap;
                const x = if (wt < 3)
                    (if (sh.use_cst) @as(f64, f.cst[wt * ch + c]) else 0.0)
                else
                    t.value(f.qkv[(wt - 3) * ch + c]);
                acc += x * @as(f64, f.cw[c * 4 + tap]);
            }
            v[r * vw + vc] = acc / (1.0 + @exp(-acc));
        }
    }
    const s = try gpa.alloc(f64, d * d);
    defer gpa.free(s);
    const group = sh.value_heads / sh.key_heads;
    for (0..sh.value_heads) |h| {
        for (s, f.state0[h * d * d ..][0 .. d * d]) |*a, b| a.* = b;
        const kh = h / group;
        const neg_ea = -@exp(@as(f64, f.a_log[h]));
        const dtb: f64 = f.dt_bias[h];
        for (0..sh.length) |r| {
            const at_gb = r * sh.value_heads + h;
            const xa = t.value(f.a_in[at_gb]) + dtb;
            const sp = if (xa > 20.0) xa else @log(1.0 + @exp(xa));
            const decay = @exp(neg_ea * sp);
            const beta = 1.0 / (1.0 + @exp(-t.value(f.b_in[at_gb])));
            const kr = k[(r * sh.key_heads + kh) * d ..][0..d];
            const qr = q[(r * sh.key_heads + kh) * d ..][0..d];
            const vr = v[at_gb * d ..][0..d];
            var yv: [d]f64 = undefined;
            var ss: f64 = 0;
            for (0..d) |row| {
                const sr = s[row * d ..][0..d];
                var kv: f64 = 0;
                for (sr, kr) |*a, kk| {
                    a.* *= decay;
                    kv += a.* * kk;
                }
                const delta = (vr[row] - kv) * beta;
                var o: f64 = 0;
                for (sr, kr, qr) |*a, kk, qq| {
                    a.* += kk * delta;
                    o += a.* * qq;
                }
                yv[row] = o;
                ss += o * o;
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, d) + @as(f64, eps));
            for (0..d) |i| {
                const zv = t.value(f.z[at_gb * d + i]);
                const g_raw = if (sh.sigmoid_gate) 1.0 / (1.0 + @exp(-zv)) else zv / (1.0 + @exp(-zv));
                out_ref[at_gb * d + i] = yv[i] * inv * @as(f64, f.norm_w[i]) * g_raw;
            }
        }
        @memcpy(state_ref[h * d * d ..][0 .. d * d], s);
    }
}

fn checkShape(t: *Rig, sh: Shape, seed: u64, with_fp64: bool) !void {
    const f = try Fixture.make(t, sh, seed);
    defer f.free();
    const kw = sh.key_heads * d;
    const vw = sh.value_heads * d;
    const ch = 2 * kw + vw;

    var d_qkv = try t.upload(f.qkv);
    defer d_qkv.free();
    var d_z = try t.upload(f.z);
    defer d_z.free();
    var d_a = try t.upload(f.a_in);
    defer d_a.free();
    var d_b = try t.upload(f.b_in);
    defer d_b.free();
    var d_cw = try t.upload(f.cw);
    defer d_cw.free();
    var d_cst = try t.upload(f.cst);
    defer d_cst.free();
    var d_qw = try t.upload(f.qw);
    defer d_qw.free();
    var d_kw = try t.upload(f.kw_w);
    defer d_kw.free();
    var d_alog = try t.upload(f.a_log);
    defer d_alog.free();
    var d_dt = try t.upload(f.dt_bias);
    defer d_dt.free();
    var d_nw = try t.upload(f.norm_w);
    defer d_nw.free();

    var d_st_wy = try t.upload(f.state0);
    defer d_st_wy.free();
    var d_nst_wy = try t.alloc(3 * ch * 4);
    defer d_nst_wy.free();
    var d_out_wy = try t.alloc(sh.length * vw * 2);
    defer d_out_wy.free();
    const ws_bytes = gdn_wy.Workspace.bytesFor(sh.length, gdn_wy.sub_tokens, sh.key_heads, sh.value_heads);
    var d_ws = try t.alloc(ws_bytes);
    defer d_ws.free();

    const pa: gdn_wy.PrefillArgs = .{
        .qkv = at(d_qkv),
        .cw = at(d_cw),
        .cst = if (sh.use_cst) at(d_cst) else 0,
        .nst = at(d_nst_wy),
        .qw = at(d_qw),
        .kw_w = at(d_kw),
        .qk_eps = eps,
        .a_in = at(d_a),
        .b_in = at(d_b),
        .a_log = at(d_alog),
        .dt_bias = at(d_dt),
        .state = at(d_st_wy),
        .norm_w = at(d_nw),
        .z = at(d_z),
        .out = at(d_out_wy),
        .norm_eps = eps,
        .sigmoid_gate = sh.sigmoid_gate,
        .kind = t.kind(),
        .length = sh.length,
        .key_heads = sh.key_heads,
        .value_heads = sh.value_heads,
        .scratch = at(d_ws),
    };
    try gdn_wy.prefill(&t.on, pa, t.stream.handle);
    try t.stream.synchronize();

    const got_out = try rig.download(u16, d_out_wy);
    defer gpa.free(got_out);
    const got_st = try rig.download(f32, d_st_wy);
    defer gpa.free(got_st);
    const got_nst = try rig.download(f32, d_nst_wy);
    defer gpa.free(got_nst);

    // Compare against upstream HIP chain (tf_gdn_prompt_prep + tf_gated_delta + rms + tf_gnorm_silu).
    var d_qf = try t.alloc(sh.length * kw * 4);
    defer d_qf.free();
    var d_kf = try t.alloc(sh.length * kw * 4);
    defer d_kf.free();
    var d_vf = try t.alloc(sh.length * vw * 4);
    defer d_vf.free();
    var d_gf = try t.alloc(sh.length * sh.value_heads * 4);
    defer d_gf.free();
    var d_bf = try t.alloc(sh.length * sh.value_heads * 4);
    defer d_bf.free();
    var d_yf = try t.alloc(sh.length * vw * 4);
    defer d_yf.free();
    var d_yn = try t.alloc(sh.length * vw * 4);
    defer d_yn.free();
    var d_st_ref = try t.upload(f.state0);
    defer d_st_ref.free();
    var d_nst_ref = try t.alloc(3 * ch * 4);
    defer d_nst_ref.free();
    var d_out_ref = try t.alloc(sh.length * vw * 2);
    defer d_out_ref.free();

    try t.on.tf_gdn_prompt_prep(
        @ptrFromInt(at(d_qkv)),
        t.kind(),
        @ptrFromInt(at(d_cw)),
        if (sh.use_cst) @ptrFromInt(at(d_cst)) else null,
        @ptrFromInt(at(d_nst_ref)),
        @ptrFromInt(at(d_qf)),
        @ptrFromInt(at(d_kf)),
        @ptrFromInt(at(d_vf)),
        @ptrFromInt(at(d_qw)),
        @ptrFromInt(at(d_kw)),
        eps,
        @intCast(sh.length),
        @intCast(kw),
        @intCast(vw),
        4,
        @ptrFromInt(at(d_a)),
        @ptrFromInt(at(d_b)),
        @ptrFromInt(at(d_alog)),
        @ptrFromInt(at(d_dt)),
        @ptrFromInt(at(d_gf)),
        @ptrFromInt(at(d_bf)),
        @intCast(sh.value_heads),
        t.stream.handle,
    );
    try t.on.tf_gated_delta(
        @ptrFromInt(at(d_qf)),
        @ptrFromInt(at(d_kf)),
        @ptrFromInt(at(d_vf)),
        @ptrFromInt(at(d_gf)),
        @ptrFromInt(at(d_bf)),
        @ptrFromInt(at(d_st_ref)),
        @ptrFromInt(at(d_yf)),
        1,
        @intCast(sh.length),
        @intCast(sh.key_heads),
        @intCast(sh.value_heads),
        d,
        d,
        t.stream.handle,
        null,
    );
    try t.on.tf_rms(@ptrFromInt(at(d_yf)), @ptrFromInt(at(d_nw)), @ptrFromInt(at(d_yn)), 0, @intCast(sh.length * sh.value_heads), d, eps, t.stream.handle);
    try t.on.tf_gnorm_silu(@ptrFromInt(at(d_yn)), @ptrFromInt(at(d_z)), @ptrFromInt(at(d_out_ref)), t.kind(), @intCast(sh.length * vw), @intFromBool(sh.sigmoid_gate), t.stream.handle);
    try t.stream.synchronize();

    const ref_out = try rig.download(u16, d_out_ref);
    defer gpa.free(ref_out);
    const ref_st = try rig.download(f32, d_st_ref);
    defer gpa.free(ref_st);
    const ref_nst = try rig.download(f32, d_nst_ref);
    defer gpa.free(ref_nst);

    const err_out = relL2ActPair(t, got_out, ref_out);
    const err_st = relL2F32Pair(got_st, ref_st);
    const err_nst = relL2F32Pair(got_nst, ref_nst);
    if (err_out >= 5e-3 or err_st >= 2e-3 or err_nst >= 1e-6) {
        std.debug.print(
            "GDN_WY MISMATCH len={d} hk={d} hv={d} kind={d} sig={} cst={}: hip out={e:.3} st={e:.3} nst={e:.3} | got0=({d:.4},{d:.4}) ref0=({d:.4},{d:.4}) st0=({d:.4},{d:.4})\n",
            .{ sh.length, sh.key_heads, sh.value_heads, t.kind(), sh.sigmoid_gate, sh.use_cst, err_out, err_st, err_nst, t.value(got_out[0]), t.value(got_out[1]), t.value(ref_out[0]), t.value(ref_out[1]), got_st[0], ref_st[0] },
        );
    }
    try std.testing.expect(err_out < 5e-3);
    try std.testing.expect(err_st < 2e-3);
    try std.testing.expect(err_nst < 1e-6);

    if (with_fp64) {
        const ro = try gpa.alloc(f64, sh.length * vw);
        defer gpa.free(ro);
        const rs = try gpa.alloc(f64, sh.value_heads * d * d);
        defer gpa.free(rs);
        const rn = try gpa.alloc(f64, 3 * ch);
        defer gpa.free(rn);
        try referenceFp64(t, sh, f, ro, rs, rn);
        const fp_out = relL2Act(t, got_out, ro);
        const fp_st = relL2F32(got_st, rs);
        const fp_nst = relL2F32(got_nst, rn);
        if (fp_out >= 5e-3 or fp_st >= 2e-3 or fp_nst >= 1e-6) {
            std.debug.print("GDN_WY FP64 MISMATCH len={d}: out={e:.3} st={e:.3} nst={e:.3}\n", .{ sh.length, fp_out, fp_st, fp_nst });
        }
        try std.testing.expect(fp_out < 5e-3);
        try std.testing.expect(fp_st < 2e-3);
        try std.testing.expect(fp_nst < 1e-6);
    }
}

test "gdn wy prefill matches FP64 reference and upstream HIP on tails and non-multiple-of-64 lengths" {
    const t = try Rig.open(64 << 20);
    defer t.close();
    if (!t.on.gdn_wy.wmma12) return error.SkipZigTest;
    for ([_]Shape{
        .{ .length = 1, .key_heads = 2, .value_heads = 4, .sigmoid_gate = true, .use_cst = true },
        .{ .length = 63, .key_heads = 2, .value_heads = 4, .sigmoid_gate = false, .use_cst = false },
        .{ .length = 65, .key_heads = 2, .value_heads = 4, .sigmoid_gate = true, .use_cst = true },
        .{ .length = 199, .key_heads = 2, .value_heads = 6, .sigmoid_gate = true, .use_cst = true },
        .{ .length = 1000, .key_heads = 4, .value_heads = 8, .sigmoid_gate = true, .use_cst = true },
    }) |sh| {
        try checkShape(t, sh, 0x9e3779b97f4a7c15 + sh.length, true);
    }
}

test "gdn wy prefill matches upstream HIP at Qwen4 shapes across 1K, 8K and 32K" {
    const t = try Rig.open(64 << 20);
    defer t.close();
    if (!t.on.gdn_wy.wmma12) return error.SkipZigTest;
    for ([_]usize{ 1024, 8192, 32768 }) |len| {
        try checkShape(t, .{ .length = len, .key_heads = 16, .value_heads = 32 }, 0xC0DE0000 + len, false);
    }
}

const ChunkResult = struct {
    out: []u16,
    st: []f32,
    nst: []f32,

    fn free(self: ChunkResult) void {
        gpa.free(self.out);
        gpa.free(self.st);
        gpa.free(self.nst);
    }
};

fn runChunked(t: *Rig, sh: Shape, f: Fixture, chunks: []const usize, suh: u64) !ChunkResult {
    const kw = sh.key_heads * d;
    const vw = sh.value_heads * d;
    const ch = 2 * kw + vw;

    var d_qkv = try t.upload(f.qkv);
    defer d_qkv.free();
    var d_z = try t.upload(f.z);
    defer d_z.free();
    var d_a = try t.upload(f.a_in);
    defer d_a.free();
    var d_b = try t.upload(f.b_in);
    defer d_b.free();
    var d_cw = try t.upload(f.cw);
    defer d_cw.free();
    var d_cst = try t.upload(f.cst);
    defer d_cst.free();
    var d_qw = try t.upload(f.qw);
    defer d_qw.free();
    var d_kw = try t.upload(f.kw_w);
    defer d_kw.free();
    var d_alog = try t.upload(f.a_log);
    defer d_alog.free();
    var d_dt = try t.upload(f.dt_bias);
    defer d_dt.free();
    var d_nw = try t.upload(f.norm_w);
    defer d_nw.free();

    var d_st = try t.upload(f.state0);
    defer d_st.free();
    var d_nst = [2]@TypeOf(d_st){ try t.alloc(3 * ch * 4), try t.alloc(3 * ch * 4) };
    defer d_nst[0].free();
    defer d_nst[1].free();
    var d_out = try t.alloc(sh.length * vw * 2);
    defer d_out.free();
    var max_c: usize = 1;
    for (chunks) |c| max_c = @max(max_c, c);
    var d_ws = try t.alloc(gdn_wy.Workspace.bytesFor(max_c, gdn_wy.sub_tokens, sh.key_heads, sh.value_heads));
    defer d_ws.free();

    var off: usize = 0;
    var cur_nst: usize = 0;
    for (chunks, 0..) |c, ci| {
        const next_nst = ci & 1;
        const pa: gdn_wy.PrefillArgs = .{
            .qkv = at(d_qkv) + off * ch * 2,
            .cw = at(d_cw),
            .cst = if (ci == 0) (if (sh.use_cst) at(d_cst) else 0) else at(d_nst[cur_nst]),
            .nst = at(d_nst[next_nst]),
            .qw = at(d_qw),
            .kw_w = at(d_kw),
            .qk_eps = eps,
            .a_in = at(d_a) + off * sh.value_heads * 2,
            .b_in = at(d_b) + off * sh.value_heads * 2,
            .a_log = at(d_alog),
            .dt_bias = at(d_dt),
            .state = at(d_st),
            .norm_w = at(d_nw),
            .z = at(d_z) + off * vw * 2,
            .out = at(d_out) + off * vw * 2,
            .suh = suh,
            .norm_eps = eps,
            .sigmoid_gate = sh.sigmoid_gate,
            .kind = t.kind(),
            .length = c,
            .key_heads = sh.key_heads,
            .value_heads = sh.value_heads,
            .scratch = at(d_ws),
        };
        try gdn_wy.prefill(&t.on, pa, t.stream.handle);
        off += c;
        cur_nst = next_nst;
    }
    try std.testing.expectEqual(sh.length, off);
    try t.stream.synchronize();

    return .{
        .out = try rig.download(u16, d_out),
        .st = try rig.download(f32, d_st),
        .nst = try rig.download(f32, d_nst[cur_nst]),
    };
}

test "gdn wy prefill is bit-exact invariant across 64-aligned chunk splits and bounded on unaligned splits" {
    const t = try Rig.open(64 << 20);
    defer t.close();
    if (!t.on.gdn_wy.wmma12) return error.SkipZigTest;

    const sh: Shape = .{ .length = 1000, .key_heads = 4, .value_heads = 8, .sigmoid_gate = true, .use_cst = true };
    const f = try Fixture.make(t, sh, 0x517cc1b727220a95);
    defer f.free();
    const base = try runChunked(t, sh, f, &.{1000}, 0);
    defer base.free();

    const splits = [_][]const usize{ &.{ 256, 744 }, &.{ 768, 232 }, &.{ 64, 192, 64, 64, 128, 256, 192, 40 } };
    for (splits) |chunks| {
        const got = try runChunked(t, sh, f, chunks, 0);
        defer got.free();
        try std.testing.expectEqualSlices(u16, base.out, got.out);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(base.st), std.mem.sliceAsBytes(got.st));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(base.nst), std.mem.sliceAsBytes(got.nst));
    }

    // Fused EXL3 fwht128 rot_in matches standalone gdn_wy + tf_exl3_rot_in bit-for-bit, and stays 64-chunk invariant.
    const vw = sh.value_heads * d;
    const h_suh = try gpa.alloc(u16, vw);
    defer gpa.free(h_suh);
    var rng: rig.Rng = .{ .state = 0x123456789abcdef0 };
    for (h_suh) |*x| x.* = @bitCast(@as(f16, if (rng.unit() >= 0) 1.0 else -1.0));
    var d_suh = try t.upload(h_suh);
    defer d_suh.free();
    var d_base_out = try t.upload(base.out);
    defer d_base_out.free();
    var d_rot_ref = try t.alloc(sh.length * vw * 2);
    defer d_rot_ref.free();
    try exl3.rotIn(&t.on, at(d_base_out), t.kind(), at(d_suh), at(d_rot_ref), sh.length, vw, t.stream.handle);
    try t.stream.synchronize();
    const rot_ref = try rig.download(u16, d_rot_ref);
    defer gpa.free(rot_ref);
    const rot_fused = try runChunked(t, sh, f, &.{ 256, 744 }, at(d_suh));
    defer rot_fused.free();
    try std.testing.expectEqualSlices(u16, rot_ref, rot_fused.out);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(base.st), std.mem.sliceAsBytes(rot_fused.st));

    const sh2: Shape = .{ .length = 300, .key_heads = 4, .value_heads = 8, .sigmoid_gate = true, .use_cst = false };
    const f2 = try Fixture.make(t, sh2, 0x2545f4914f6cdd1d);
    defer f2.free();
    const u_base = try runChunked(t, sh2, f2, &.{300}, 0);
    defer u_base.free();
    const u_split = try runChunked(t, sh2, f2, &.{ 100, 200 }, 0);
    defer u_split.free();
    try std.testing.expect(relL2ActPair(t, u_split.out, u_base.out) < 5e-3);
    try std.testing.expect(relL2F32Pair(u_split.st, u_base.st) < 2e-3);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(u_base.nst), std.mem.sliceAsBytes(u_split.nst));
}
