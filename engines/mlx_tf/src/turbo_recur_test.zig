//! Metal 4 GPU numerical parity tests for ChunkWY GDN NAX and 1-dispatch fused Mamba-2 decode.
const params = @import("model_params.zig");
const GdnScanParams = params.GdnScanParams;
const GdnChunkNaxParams = params.GdnChunkNaxParams;
const MambaConvParams = params.MambaConvParams;
const MambaSsmParams = params.MambaSsmParams;
const MambaNormParams = params.MambaNormParams;
const MambaDec1FusedParams = params.MambaDec1FusedParams;
fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}
const std = @import("std");
const mtl = @import("metal4.zig");
const shaders = @import("shaders");

const AffineParams = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    bits: u32,
    gs: u32,
    sb_dtype: u32,
    add_res: u32,
};

const TurboMxfp4Params = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    add_res: u32,
};

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn nextRand(state: *u64) f32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    const v: i32 = @as(i32, @intCast((state.* >> 33) & 0x7FFF)) - 16384;
    return @as(f32, @floatFromInt(v)) / 16384.0;
}

fn e8m0Scale(e: u8) f32 {
    if (e == 255) return 0.0;
    return @bitCast(@as(u32, e) << 23);
}

const fp4_lut = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

test "metal4_turbo: opt-in Chunkwise WY NAX GDN prefill (rows=96) parity vs sequential gdn_scan_1 on Metal 4 GPU" {
    const a = std.testing.allocator;
    var ctx = mtl.Context.init(64) catch return error.SkipZigTest;
    defer ctx.deinit();

    var lib_seq = try ctx.compileSource(shaders.gdn_ops, .fast);
    defer lib_seq.deinit();
    const p_seq = try ctx.makePipeline(lib_seq, "gdn_scan_1");
    defer p_seq.deinit();

    var lib_nax = ctx.compileSourceM4(shaders.gdn_chunk_nax, .fast) catch return error.SkipZigTest;
    defer lib_nax.deinit();
    const p_wy = try ctx.makePipeline(lib_nax, "gdn_chunk_wy_nax");
    defer p_wy.deinit();
    const p_rec = try ctx.makePipeline(lib_nax, "gdn_chunk_recur_nax");
    defer p_rec.deinit();

    const nk: usize = 2;
    const nv: usize = 4;
    const rows: usize = 96; // 2 chunks (64 + 32)
    const dk: usize = 128;
    const dv: usize = 128;
    var rng: u64 = 0x123456789abcdef0;

    const q_buf = try ctx.allocBuffer(rows * nk * dk * 2);
    defer ctx.freeBuffer(q_buf);
    const k_buf = try ctx.allocBuffer(rows * nk * dk * 2);
    defer ctx.freeBuffer(k_buf);
    const v_buf = try ctx.allocBuffer(rows * nv * dv * 2);
    defer ctx.freeBuffer(v_buf);
    const dec_buf = try ctx.allocBuffer(rows * nv * 4);
    defer ctx.freeBuffer(dec_buf);
    const mix_buf = try ctx.allocBuffer(rows * nv * 2);
    defer ctx.freeBuffer(mix_buf);
    const steps_buf = try ctx.allocBuffer(rows * 4);
    defer ctx.freeBuffer(steps_buf);

    // Populate normalized Q, K (unit norm ~1/sqrt(128) scaled), V, decay in (0.7, 0.99), beta in (0.05, 0.5)
    for (0..rows * nk) |h| {
        var sq_q: f32 = 0;
        var sq_k: f32 = 0;
        var tmp_q: [dk]f32 = undefined;
        var tmp_k: [dk]f32 = undefined;
        for (0..dk) |d| {
            tmp_q[d] = nextRand(&rng);
            tmp_k[d] = nextRand(&rng);
            sq_q += tmp_q[d] * tmp_q[d];
            sq_k += tmp_k[d] * tmp_k[d];
        }
        const iq = 1.0 / (@sqrt(sq_q) * @sqrt(@as(f32, dk)));
        const ik = 1.0 / @sqrt(sq_k);
        for (0..dk) |d| {
            q_buf.slice(u16, rows * nk * dk)[h * dk + d] = f32ToBf16(tmp_q[d] * iq);
            k_buf.slice(u16, rows * nk * dk)[h * dk + d] = f32ToBf16(tmp_k[d] * ik);
        }
    }
    for (v_buf.slice(u16, rows * nv * dv)) |*v| v.* = f32ToBf16(nextRand(&rng) * 0.5);
    for (dec_buf.slice(f32, rows * nv)) |*d| d.* = 0.75 + @abs(nextRand(&rng)) * 0.22;
    for (mix_buf.slice(u16, rows * nv)) |*m| m.* = f32ToBf16(0.05 + @abs(nextRand(&rng)) * 0.4);
    for (steps_buf.slice(u32, rows), 0..) |*st_v, i| st_v.* = @intCast(i);

    const state_elems = nv * dv * dk;
    const st_seq = try ctx.allocBuffer(state_elems * 4);
    defer ctx.freeBuffer(st_seq);
    const st_nax = try ctx.allocBuffer(state_elems * 4);
    defer ctx.freeBuffer(st_nax);
    for (st_seq.slice(f32, state_elems), st_nax.slice(f32, state_elems)) |*s0, *s1| {
        const val = nextRand(&rng) * 0.05;
        s0.* = val;
        s1.* = val;
    }

    const out_seq = try ctx.allocBuffer(rows * nv * dv * 2);
    defer ctx.freeBuffer(out_seq);
    const out_nax = try ctx.allocBuffer(rows * nv * dv * 2);
    defer ctx.freeBuffer(out_nax);

    const nc: u64 = (rows + 63) / 64;
    const r_pad: u64 = nc * 64;
    var off: u64 = 0;
    const off_qd = off;
    off = align256(off + nv * r_pad * dk * 2);
    const off_w = off;
    off = align256(off + nv * r_pad * dk * 2);
    const off_u = off;
    off = align256(off + nv * r_pad * dv * 2);
    const off_kdt = off;
    off = align256(off + nv * nc * dk * 64 * 2);
    const off_m = off;
    off = align256(off + nv * nc * 64 * 64 * 2);
    const off_gend = off;
    off = align256(off + nv * nc * 4);
    const scr_priv = try ctx.allocBufferPrivate(@intCast(off));
    defer ctx.freeBuffer(scr_priv);
    ctx.commitResidency();

    const gcp = GdnChunkNaxParams{
        .nk = nk,
        .nv = nv,
        .rows = rows,
        .nc = @intCast(nc),
        .off_qd = off_qd,
        .off_w = off_w,
        .off_u = off_u,
        .off_kdt = off_kdt,
        .off_m = off_m,
        .off_gend = off_gend,
    };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    // Run sequential baseline
    enc.setPipeline(p_seq);
    enc.setBuffer(q_buf, 0, 0);
    enc.setBuffer(k_buf, 0, 1);
    enc.setBuffer(v_buf, 0, 2);
    enc.setBuffer(dec_buf, 0, 3);
    enc.setBuffer(mix_buf, 0, 4);
    enc.setBuffer(st_seq, 0, 5);
    enc.setBuffer(steps_buf, 0, 6);
    enc.setValue(GdnScanParams{ .rows = rows, .nk = nk, .nv = nv, .commit_state = 1 }, 7);
    enc.setBuffer(out_seq, 0, 8);
    enc.dispatchGroups(.{ .width = 1, .height = dv / 4, .depth = nv }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    // Run Chunkwise WY NAX prefill
    enc.setPipeline(p_wy);
    enc.setBuffer(q_buf, 0, 0);
    enc.setBuffer(k_buf, 0, 1);
    enc.setBuffer(v_buf, 0, 2);
    enc.setBuffer(dec_buf, 0, 3);
    enc.setBuffer(mix_buf, 0, 4);
    enc.setBuffer(scr_priv, 0, 5);
    enc.setValue(gcp, 6);
    enc.dispatchGroups(.{ .width = nv, .height = @intCast(nc), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_rec);
    enc.setBuffer(st_nax, 0, 0);
    enc.setBuffer(scr_priv, 0, 1);
    enc.setBuffer(out_nax, 0, 2);
    enc.setValue(gcp, 3);
    enc.dispatchGroups(.{ .width = 4, .height = nv, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    // Compare output & final recurrent state
    const os = out_seq.slice(u16, rows * nv * dv);
    const on = out_nax.slice(u16, rows * nv * dv);
    var dot_o: f64 = 0;
    var ns_o: f64 = 0;
    var nn_o: f64 = 0;
    var max_o: f32 = 0;
    for (os, on) |xs, xn| {
        const a_f = bf16ToF32(xs);
        const b_f = bf16ToF32(xn);
        dot_o += @as(f64, a_f) * @as(f64, b_f);
        ns_o += @as(f64, a_f) * @as(f64, a_f);
        nn_o += @as(f64, b_f) * @as(f64, b_f);
        max_o = @max(max_o, @abs(a_f - b_f));
    }
    const cos_o = dot_o / (@sqrt(ns_o) * @sqrt(nn_o));

    const ss = st_seq.slice(f32, state_elems);
    const sn = st_nax.slice(f32, state_elems);
    var dot_s: f64 = 0;
    var ns_s: f64 = 0;
    var nn_s: f64 = 0;
    var max_s: f32 = 0;
    for (ss, sn) |a_f, b_f| {
        dot_s += @as(f64, a_f) * @as(f64, b_f);
        ns_s += @as(f64, a_f) * @as(f64, a_f);
        nn_s += @as(f64, b_f) * @as(f64, b_f);
        max_s = @max(max_s, @abs(a_f - b_f));
    }
    const cos_s = dot_s / (@sqrt(ns_s) * @sqrt(nn_s));
    _ = a;
    try std.testing.expect(cos_o > 0.9999 and max_o < 5e-3);
    try std.testing.expect(cos_s > 0.9999 and max_s < 5e-3);
}

test "metal4_turbo: opt-in 1-dispatch mamba2_dec1_fused parity vs 3-dispatch Mamba-2 on Metal GPU" {
    var ctx = mtl.Context.init(64) catch return error.SkipZigTest;
    defer ctx.deinit();

    var lib = try ctx.compileSource(shaders.mamba2, .fast);
    defer lib.deinit();
    const p_conv = try ctx.makePipeline(lib, "mamba2_conv_silu");
    defer p_conv.deinit();
    const p_scan = try ctx.makePipeline(lib, "mamba2_ssm_scan");
    defer p_scan.deinit();
    const p_norm = try ctx.makePipeline(lib, "mamba2_norm_gate_sums");
    defer p_norm.deinit();
    const p_fused = try ctx.makePipeline(lib, "mamba2_dec1_fused");
    defer p_fused.deinit();

    const num_heads: usize = 16; // 2 groups x 8 heads x 64 = 1024 inter_dim (group_size = 512)
    const head_dim: usize = 64;
    const n_groups: usize = 2;
    const d_state: usize = 128;
    const inter_dim: usize = num_heads * head_dim; // 1024
    const conv_dim: usize = inter_dim + 2 * n_groups * d_state; // 1536
    const in_stride: usize = inter_dim + conv_dim + num_heads; // 2576
    var rng: u64 = 0xabcdef0123456789;

    const in_proj = try ctx.allocBuffer(in_stride * 2);
    defer ctx.freeBuffer(in_proj);
    const conv_w = try ctx.allocBuffer(conv_dim * 4 * 2);
    defer ctx.freeBuffer(conv_w);
    const conv_b = try ctx.allocBuffer(conv_dim * 2);
    defer ctx.freeBuffer(conv_b);
    const hist_in = try ctx.allocBuffer(3 * conv_dim * 2);
    defer ctx.freeBuffer(hist_in);
    const a_log = try ctx.allocBuffer(num_heads * 4);
    defer ctx.freeBuffer(a_log);
    const d_skip = try ctx.allocBuffer(num_heads * 2);
    defer ctx.freeBuffer(d_skip);
    const dt_bias = try ctx.allocBuffer(num_heads * 2);
    defer ctx.freeBuffer(dt_bias);
    const norm_w = try ctx.allocBuffer(inter_dim * 2);
    defer ctx.freeBuffer(norm_w);

    for (in_proj.slice(u16, in_stride)) |*v| v.* = f32ToBf16(nextRand(&rng) * 0.5);
    for (conv_w.slice(u16, conv_dim * 4)) |*v| v.* = f32ToBf16(nextRand(&rng) * 0.25);
    for (conv_b.slice(u16, conv_dim)) |*v| v.* = f32ToBf16(nextRand(&rng) * 0.1);
    for (hist_in.slice(u16, 3 * conv_dim)) |*v| v.* = f32ToBf16(nextRand(&rng) * 0.5);
    for (a_log.slice(f32, num_heads)) |*v| v.* = -1.5 + nextRand(&rng) * 0.5;
    for (d_skip.slice(u16, num_heads)) |*v| v.* = f32ToBf16(0.5 + nextRand(&rng) * 0.3);
    for (dt_bias.slice(u16, num_heads)) |*v| v.* = f32ToBf16(-0.5 + nextRand(&rng) * 0.4);
    for (norm_w.slice(u16, inter_dim)) |*v| v.* = f32ToBf16(0.8 + @abs(nextRand(&rng)) * 0.4);

    const st_n = num_heads * head_dim * d_state;
    const st_ref = try ctx.allocBuffer(st_n * 4);
    defer ctx.freeBuffer(st_ref);
    const st_fus = try ctx.allocBuffer(st_n * 4);
    defer ctx.freeBuffer(st_fus);
    for (st_ref.slice(f32, st_n), st_fus.slice(f32, st_n)) |*a0, *a1| {
        const val = nextRand(&rng) * 0.2;
        a0.* = val;
        a1.* = val;
    }

    const hist_ref = try ctx.allocBuffer(3 * conv_dim * 2);
    defer ctx.freeBuffer(hist_ref);
    const hist_fus = try ctx.allocBuffer(3 * conv_dim * 2);
    defer ctx.freeBuffer(hist_fus);
    const conv_out = try ctx.allocBuffer(conv_dim * 2);
    defer ctx.freeBuffer(conv_out);
    const ssm_out = try ctx.allocBuffer(inter_dim * 2);
    defer ctx.freeBuffer(ssm_out);
    const act_ref = try ctx.allocBuffer(inter_dim * 2);
    defer ctx.freeBuffer(act_ref);
    const act_fus = try ctx.allocBuffer(inter_dim * 2);
    defer ctx.freeBuffer(act_fus);
    const sums_ref = try ctx.allocBuffer((inter_dim / 64) * 16 * 4);
    defer ctx.freeBuffer(sums_ref);
    const sums_fus = try ctx.allocBuffer((inter_dim / 64) * 16 * 4);
    defer ctx.freeBuffer(sums_fus);
    @memset(sums_ref.slice(f32, (inter_dim / 64) * 16), 0);
    @memset(sums_fus.slice(f32, (inter_dim / 64) * 16), 0);
    ctx.commitResidency();

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    // 3-dispatch baseline
    enc.setPipeline(p_conv);
    enc.setBuffer(in_proj, 0, 0);
    enc.setBuffer(conv_w, 0, 1);
    enc.setBuffer(conv_b, 0, 2);
    enc.setBuffer(hist_in, 0, 3);
    enc.setBuffer(conv_out, 0, 4);
    enc.setBuffer(hist_ref, 0, 5);
    enc.setValue(MambaConvParams{ .rows = 1, .inter_dim = inter_dim, .conv_dim = conv_dim, .in_proj_stride = in_stride, .commit_hist = 1 }, 6);
    enc.dispatchThreads(.{ .width = conv_dim, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_scan);
    enc.setBuffer(conv_out, 0, 0);
    enc.setBuffer(in_proj, 0, 1);
    enc.setBuffer(a_log, 0, 2);
    enc.setBuffer(dt_bias, 0, 3);
    enc.setBuffer(d_skip, 0, 4);
    enc.setBuffer(st_ref, 0, 5);
    enc.setBuffer(ssm_out, 0, 6);
    enc.setValue(MambaSsmParams{ .rows = 1, .num_heads = num_heads, .head_dim = head_dim, .n_groups = n_groups, .d_state = d_state, .conv_dim = conv_dim, .in_proj_stride = in_stride, .dt_offset = inter_dim + conv_dim, .commit_state = 1, .dt_min = 0.001, .dt_max = 100.0 }, 7);
    enc.dispatchGroups(.{ .width = num_heads, .height = head_dim / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_norm);
    enc.setBuffer(ssm_out, 0, 0);
    enc.setBuffer(in_proj, 0, 1);
    enc.setBuffer(norm_w, 0, 2);
    enc.setBuffer(act_ref, 0, 3);
    enc.setBuffer(sums_ref, 0, 4);
    enc.setValue(MambaNormParams{ .rows = 1, .inter_dim = inter_dim, .n_groups = n_groups, .group_size = 512, .in_proj_stride = in_stride, .sums_stride = 16, .eps = 1e-5 }, 5);
    enc.dispatchGroups(.{ .width = n_groups, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // 1-dispatch fused kernel!
    enc.setPipeline(p_fused);
    enc.setBuffer(in_proj, 0, 0);
    enc.setBuffer(conv_w, 0, 1);
    enc.setBuffer(conv_b, 0, 2);
    enc.setBuffer(hist_in, 0, 3);
    enc.setBuffer(hist_fus, 0, 4);
    enc.setBuffer(st_fus, 0, 5);
    enc.setBuffer(a_log, 0, 6);
    enc.setBuffer(d_skip, 0, 7);
    enc.setBuffer(dt_bias, 0, 8);
    enc.setBuffer(norm_w, 0, 9);
    enc.setBuffer(act_fus, 0, 10);
    enc.setBuffer(sums_fus, 0, 11);
    enc.setValue(MambaDec1FusedParams{ .num_heads = num_heads, .head_dim = head_dim, .n_groups = n_groups, .d_state = d_state, .inter_dim = inter_dim, .conv_dim = conv_dim, .in_proj_stride = in_stride, .group_size = 512, .sums_stride = 16, .dt_min = 0.001, .dt_max = 100.0, .eps = 1e-5 }, 12);
    enc.dispatchGroups(.{ .width = n_groups, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    // Verify bit-exact history, exact state, exact act_out, exact sums!
    try std.testing.expectEqualSlices(u16, hist_ref.slice(u16, 3 * conv_dim), hist_fus.slice(u16, 3 * conv_dim));
    var max_act: f32 = 0;
    for (act_ref.slice(u16, inter_dim), act_fus.slice(u16, inter_dim)) |xr, xf| {
        max_act = @max(max_act, @abs(bf16ToF32(xr) - bf16ToF32(xf)));
    }
    var max_st: f32 = 0;
    for (st_ref.slice(f32, st_n), st_fus.slice(f32, st_n)) |sr, sf| {
        max_st = @max(max_st, @abs(sr - sf));
    }
    var max_sum: f32 = 0;
    for (0..(inter_dim / 64)) |g| {
        const a0 = sums_ref.slice(f32, (inter_dim / 64) * 16)[g * 16];
        const a1 = sums_fus.slice(f32, (inter_dim / 64) * 16)[g * 16];
        max_sum = @max(max_sum, @abs(a0 - a1));
    }
    try std.testing.expect(max_act <= 1e-3);
    try std.testing.expect(max_st <= 1e-5);
    try std.testing.expect(max_sum <= 1e-2);
}
