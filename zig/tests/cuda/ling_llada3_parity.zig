//! Live CUDA kernel parity for LLaDA3: rmsnorm_2560, mask_vocab, read-only BiKDA, and top-20 shortlist.
const std = @import("std");
const cuda = @import("cuda");
const ling = @import("ling_cuda");
const check = @import("check.zig");

const proj = ling.weights.proj;

fn bfToF64(u: u16) f64 {
    return @floatCast(@as(f32, @bitCast(@as(u32, u) << 16)));
}

fn f32ToBf(v: f32) u16 {
    return proj.toBf16(v);
}

fn rbf64(x: f64) f64 {
    return bfToF64(f32ToBf(@floatCast(x)));
}

fn sigmoid64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn refShortlistRow(row: []const u16, want_ids: *[20]u32, want_lp: *[20]f64) void {
    var top_v: [20]f64 = @splat(-std.math.inf(f64));
    var top_id: [20]u32 = @splat(0xFFFF_FFFF);
    var gmax: f64 = -std.math.inf(f64);
    for (row, 0..) |hv, idx| {
        const v = bfToF64(hv);
        const id: u32 = @intCast(idx);
        if (v > gmax) gmax = v;
        if (top_id[19] == 0xFFFF_FFFF or v > top_v[19] or (v == top_v[19] and id < top_id[19])) {
            var pos: usize = 19;
            while (pos > 0 and (top_id[pos - 1] == 0xFFFF_FFFF or v > top_v[pos - 1] or (v == top_v[pos - 1] and id < top_id[pos - 1]))) : (pos -= 1) {
                top_v[pos] = top_v[pos - 1];
                top_id[pos] = top_id[pos - 1];
            }
            top_v[pos] = v;
            top_id[pos] = id;
        }
    }
    var sum_e: f64 = 0;
    for (row) |hv| {
        const v = bfToF64(hv);
        if (std.math.isFinite(v)) sum_e += @exp(v - gmax);
    }
    const lse = gmax + @log(sum_e);
    for (0..20) |k| {
        want_ids[k] = top_id[k];
        want_lp[k] = top_v[k] - lse;
    }
}

fn checkShortlistVocab(gpa: std.mem.Allocator, store: *proj.Store, o: ling.graph.Ops, s: cuda.Stream, vocab: usize, valid_v: usize, mask_tok: u32) !void {
    const sl_rows: usize = 4;
    const hlog = try gpa.alloc(u16, sl_rows * vocab);
    defer gpa.free(hlog);
    var rng = std.Random.DefaultPrng.init(0x11aDA3 ^ vocab);
    // Row 0: same-bucket stride-128 collision (IDs 0, 128, 256 -> logits 10, 9, 8; rest 0).
    @memset(hlog[0..vocab], f32ToBf(0.0));
    hlog[0] = f32ToBf(10.0);
    hlog[128] = f32ToBf(9.0);
    hlog[256] = f32ToBf(8.0);
    // Row 1: all 20 global top-20 tokens inside warp 0 (same lane when vocab >= 5120, else 4/lane).
    @memset(hlog[vocab .. 2 * vocab], f32ToBf(-1.0));
    for (0..20) |i| {
        const id: usize = if (vocab >= 5120) i * 256 else (i / 4) + (i % 4) * 256;
        hlog[vocab + id] = f32ToBf(6.0 + @as(f32, @floatFromInt(i)) * 0.5);
    }
    // Row 2: random full-vocab logits + cross-warp exact ties.
    for (hlog[2 * vocab .. 3 * vocab]) |*v| v.* = f32ToBf((rng.random().float(f32) * 2.0 - 1.0) * 6.0);
    for ([_]usize{ 3, 259, 32, 288, 64, 511 }) |tid| hlog[2 * vocab + tid] = f32ToBf(12.0);
    // Row 3: degenerate all -INFINITY row.
    @memset(hlog[3 * vocab .. 4 * vocab], 0xFF80);
    for (0..3) |r| {
        hlog[r * vocab + mask_tok] = f32ToBf(40.0);
        for (valid_v..vocab) |j| hlog[r * vocab + j] = f32ToBf(35.0);
    }

    const dlog = try store.keep(std.mem.sliceAsBytes(hlog), "sl_log");
    const log_idx = store.buffers.items.len - 1;
    try o.maskVocab(dlog, sl_rows, vocab, valid_v, mask_tok);
    const d_ids = try store.alloc(sl_rows * 20 * 4, "sl_ids");
    const ids_idx = store.buffers.items.len - 1;
    const d_lp = try store.alloc(sl_rows * 20 * 4, "sl_lp");
    const lp_idx = store.buffers.items.len - 1;
    try o.llada3Shortlist(dlog, d_ids, d_lp, sl_rows, vocab);
    try s.synchronize();

    const got_log = try gpa.alloc(u16, hlog.len);
    defer gpa.free(got_log);
    try store.buffers.items[log_idx].download(0, std.mem.sliceAsBytes(got_log));
    for (0..sl_rows) |r| {
        try check.expect(got_log[r * vocab + mask_tok] == 0xFF80, "mask_token suppressed to -inf", .{});
        for (valid_v..vocab) |j| try check.expect(got_log[r * vocab + j] == 0xFF80, "tail token {d} suppressed", .{j});
    }
    var got_ids: [sl_rows * 20]u32 = undefined;
    var got_lp: [sl_rows * 20]f32 = undefined;
    try store.buffers.items[ids_idx].download(0, std.mem.sliceAsBytes(&got_ids));
    try store.buffers.items[lp_idx].download(0, std.mem.sliceAsBytes(&got_lp));
    for (0..sl_rows) |r| {
        var want_ids: [20]u32 = undefined;
        var want_lp: [20]f64 = undefined;
        refShortlistRow(got_log[r * vocab ..][0..vocab], &want_ids, &want_lp);
        for (0..20) |k| {
            const got = got_ids[r * 20 + k];
            try check.expect(got == want_ids[k], "shortlist V={d} row {d} k={d}: got id {d}, want {d}", .{ vocab, r, k, got, want_ids[k] });
            if (r < 3) {
                try check.expect(got < valid_v and got != mask_tok, "shortlist excludes masked id {d}", .{got});
                try check.expect(@abs(@as(f64, got_lp[r * 20 + k]) - want_lp[k]) < 1e-3, "shortlist lp err V={d} row {d} k {d}", .{ vocab, r, k });
            }
        }
    }
}

/// Live GPU verification of LLaDA3 CUDA kernels (called from `tf-cuda-test ling-v33-parity`).
pub fn run(gpu: check.Gpu, m: *const ling.graph.Modules, s: cuda.Stream) !void {
    const gpa = gpu.gpa;
    var store: proj.Store = .{ .gpa = gpa, .d = gpu.d };
    defer store.deinit();
    const o: ling.graph.Ops = .{ .m = m, .s = s, .prompt = false, .part = 0 };
    var rng = std.Random.DefaultPrng.init(0x3a03);

    // 1. tf_ling_rmsnorm_2560 vs FP64 reference across 3 rows.
    const D: usize = 2560;
    const rn_rows: usize = 3;
    const eps: f32 = 1e-6;
    const hx = try gpa.alloc(u16, rn_rows * D);
    defer gpa.free(hx);
    const hw = try gpa.alloc(u16, D);
    defer gpa.free(hw);
    for (hx) |*v| v.* = f32ToBf((rng.random().float(f32) * 2.0 - 1.0) * 1.5);
    for (hw) |*v| v.* = f32ToBf(0.5 + rng.random().float(f32));
    const dx = try store.keep(std.mem.sliceAsBytes(hx), "ln_x");
    const dw = try store.keep(std.mem.sliceAsBytes(hw), "ln_w");
    const dout = try store.alloc(hx.len * 2, "ln_out");
    const out_idx = store.buffers.items.len - 1;
    try o.rmsnorm(dx, D, dw, dout, D, eps, rn_rows, D);
    try s.synchronize();
    const got_rn = try gpa.alloc(u16, hx.len);
    defer gpa.free(got_rn);
    try store.buffers.items[out_idx].download(0, std.mem.sliceAsBytes(got_rn));
    var worst_rn: f64 = 0;
    for (0..rn_rows) |r| {
        var ss: f64 = 0;
        for (0..D) |i| {
            const v = bfToF64(hx[r * D + i]);
            ss += v * v;
        }
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(D)) + eps);
        for (0..D) |i| {
            const want = rbf64(bfToF64(hw[i]) * rbf64(bfToF64(hx[r * D + i]) * inv));
            worst_rn = @max(worst_rn, @abs(bfToF64(got_rn[r * D + i]) - want));
        }
    }
    try check.expect(worst_rn < 0.02, "tf_ling_rmsnorm_2560 max abs err {e:.3} vs f64", .{worst_rn});

    // 2. tf_ling_mask_vocab + tf_ling_llada3_shortlist exact full-vocab top-20 match (V=1024 and V=157184).
    try checkShortlistVocab(gpa, &store, o, s, 1024, 1019, 894);
    try checkShortlistVocab(gpa, &store, o, s, 157184, 157179, 156894);

    // 3. tf_ling_bikda: 2 heads x 4 rows vs FP64 bidirectional reference + read-only state invariance.
    const H: usize = 2;
    const BK_D: usize = 128;
    const W = H * BK_D;
    const C = 3 * W;
    const T: usize = 4;
    const ps = C + 8;
    const hp = try gpa.alloc(u16, T * ps);
    defer gpa.free(hp);
    const ha = try gpa.alloc(u16, T * W);
    defer gpa.free(ha);
    const hg = try gpa.alloc(u16, T * W);
    defer gpa.free(hg);
    const hcs = try gpa.alloc(u16, 3 * C);
    defer gpa.free(hcs);
    const hcwl = try gpa.alloc(f32, C * 4);
    defer gpa.free(hcwl);
    const hcwr = try gpa.alloc(f32, C * 3);
    defer gpa.free(hcwr);
    const hst = try gpa.alloc(f32, H * BK_D * BK_D);
    defer gpa.free(hst);
    const halog = try gpa.alloc(f32, H);
    defer gpa.free(halog);
    const hdt = try gpa.alloc(f32, W);
    defer gpa.free(hdt);
    const hnw = try gpa.alloc(u16, BK_D);
    defer gpa.free(hnw);
    for (hp) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.4);
    for (ha) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.5);
    for (hg) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.5);
    for (hcs) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.3);
    for (hcwl) |*v| v.* = (rng.random().float(f32) * 2 - 1) * 0.3;
    for (hcwr) |*v| v.* = (rng.random().float(f32) * 2 - 1) * 0.3;
    for (hst) |*v| v.* = (rng.random().float(f32) * 2 - 1) * 0.05;
    for (halog) |*v| v.* = -0.3 + rng.random().float(f32) * 0.6;
    for (hdt) |*v| v.* = (rng.random().float(f32) * 2 - 1) * 0.2;
    for (hnw) |*v| v.* = f32ToBf(0.7 + rng.random().float(f32) * 0.6);

    const dp = try store.keep(std.mem.sliceAsBytes(hp), "bk_p");
    const da = try store.keep(std.mem.sliceAsBytes(ha), "bk_a");
    const dg = try store.keep(std.mem.sliceAsBytes(hg), "bk_g");
    const dcs = try store.keep(std.mem.sliceAsBytes(hcs), "bk_cs");
    const cs_idx = store.buffers.items.len - 1;
    const dcwl = try store.keep(std.mem.sliceAsBytes(hcwl), "bk_cwl");
    const dcwr = try store.keep(std.mem.sliceAsBytes(hcwr), "bk_cwr");
    const dst = try store.keep(std.mem.sliceAsBytes(hst), "bk_st");
    const st_idx = store.buffers.items.len - 1;
    const dalog = try store.keep(std.mem.sliceAsBytes(halog), "bk_alog");
    const ddt = try store.keep(std.mem.sliceAsBytes(hdt), "bk_dt");
    const dnw = try store.keep(std.mem.sliceAsBytes(hnw), "bk_nw");
    const dbout = try store.alloc(T * W * 2, "bk_out");
    const bout_idx = store.buffers.items.len - 1;
    try o.bikda(H, dp, ps, C, da, W, dg, W, dcs, dcwl, dcwr, dst, dalog, ddt, dnw, eps, -5.0, T, dbout);
    try s.synchronize();

    // Confirm committed state_in and conv_state were NOT mutated.
    const chk_st = try gpa.alloc(f32, hst.len);
    defer gpa.free(chk_st);
    const chk_cs = try gpa.alloc(u16, hcs.len);
    defer gpa.free(chk_cs);
    try store.buffers.items[st_idx].download(0, std.mem.sliceAsBytes(chk_st));
    try store.buffers.items[cs_idx].download(0, std.mem.sliceAsBytes(chk_cs));
    try check.expect(std.mem.eql(u8, std.mem.sliceAsBytes(chk_st), std.mem.sliceAsBytes(hst)), "tf_ling_bikda state_in read-only", .{});
    try check.expect(std.mem.eql(u16, chk_cs, hcs), "tf_ling_bikda conv_state read-only", .{});

    const got_bk = try gpa.alloc(u16, T * W);
    defer gpa.free(got_bk);
    try store.buffers.items[bout_idx].download(0, std.mem.sliceAsBytes(got_bk));
    var worst_bk: f64 = 0;
    for (0..H) |h| {
        var qn: [T][BK_D]f64 = undefined;
        var kn: [T][BK_D]f64 = undefined;
        var vv: [T][BK_D]f64 = undefined;
        var av: [T][BK_D]f64 = undefined;
        var bv: [T]f64 = undefined;
        const dr = @exp(@as(f64, halog[h]));
        for (0..T) |r| {
            var qsq: f64 = 0;
            var ksq: f64 = 0;
            for (0..BK_D) |d| {
                inline for (.{ 0, 1, 2 }) |p3| {
                    const ch = p3 * W + h * BK_D + d;
                    var al: f64 = 0;
                    for (0..4) |tp| {
                        const sr: isize = @as(isize, @intCast(r)) + @as(isize, @intCast(tp)) - 3;
                        const xv = if (sr < 0) bfToF64(hcs[@as(usize, @intCast(sr + 3)) * C + ch]) else bfToF64(hp[@as(usize, @intCast(sr)) * ps + ch]);
                        al += xv * hcwl[ch * 4 + tp];
                    }
                    var ar: f64 = 0;
                    for (0..3) |tp| {
                        const sr = r + tp + 1;
                        const xv = if (sr < T) bfToF64(hp[sr * ps + ch]) else 0;
                        ar += xv * hcwr[ch * 3 + tp];
                    }
                    const z = al + ar;
                    const act = rbf64(z * sigmoid64(z));
                    if (p3 == 0) {
                        qn[r][d] = act;
                        qsq += act * act;
                    } else if (p3 == 1) {
                        kn[r][d] = act;
                        ksq += act * act;
                    } else vv[r][d] = act;
                }
                const gf = bfToF64(ha[r * W + h * BK_D + d]) + hdt[h * BK_D + d];
                av[r][d] = @exp(-5.0 * sigmoid64(dr * gf));
            }
            const rq = @sqrt(qsq + 1e-6);
            const rk = @sqrt(ksq + 1e-6);
            for (0..BK_D) |d| {
                qn[r][d] = qn[r][d] / rq * (1.0 / @sqrt(@as(f64, BK_D)));
                kn[r][d] = kn[r][d] / rk;
            }
            bv[r] = rbf64(sigmoid64(bfToF64(hp[r * ps + C + h])));
        }
        var sf: [BK_D][BK_D]f64 = undefined;
        var sr_m: [BK_D][BK_D]f64 = @splat(@splat(0));
        for (0..BK_D) |j| for (0..BK_D) |i| {
            sf[j][i] = hst[(h * BK_D + j) * BK_D + i];
        };
        var ofwd: [T][BK_D]f64 = undefined;
        for (0..T) |r| for (0..BK_D) |j| {
            var p: f64 = 0;
            for (0..BK_D) |i| p += sf[j][i] * av[r][i] * kn[r][i];
            const uj = (vv[r][j] - p) * bv[r];
            var oq: f64 = 0;
            for (0..BK_D) |i| {
                sf[j][i] = sf[j][i] * av[r][i] + kn[r][i] * uj;
                oq += sf[j][i] * qn[r][i];
            }
            ofwd[r][j] = oq;
        };
        for (0..T) |step| {
            const r = T - 1 - step;
            var oo: [BK_D]f64 = undefined;
            var ss: f64 = 0;
            for (0..BK_D) |j| {
                var pr: f64 = 0;
                var pk: f64 = 0;
                for (0..BK_D) |i| {
                    pr += sr_m[j][i] * qn[r][i];
                    pk += sr_m[j][i] * av[r][i] * kn[r][i];
                }
                oo[j] = rbf64(ofwd[r][j] + pr);
                ss += oo[j] * oo[j];
                const uj = (vv[r][j] - pk) * bv[r];
                for (0..BK_D) |i| sr_m[j][i] = sr_m[j][i] * av[r][i] + kn[r][i] * uj;
            }
            const rstd = 1.0 / @sqrt(ss / @as(f64, BK_D) + eps);
            for (0..BK_D) |d| {
                const want = rbf64(oo[d] * rstd * bfToF64(hnw[d]) * sigmoid64(bfToF64(hg[r * W + h * BK_D + d])));
                worst_bk = @max(worst_bk, @abs(bfToF64(got_bk[r * W + h * BK_D + d]) - want));
            }
        }
    }
    try check.expect(worst_bk < 0.02, "tf_ling_bikda max abs err {e:.3} vs f64", .{worst_bk});
    std.debug.print("RESULT ling-v33-parity llada3: rmsnorm_2560={e:.2} mask+shortlist=EXACT bikda={e:.2} (read-only verified)\n", .{ worst_rn, worst_bk });
}
