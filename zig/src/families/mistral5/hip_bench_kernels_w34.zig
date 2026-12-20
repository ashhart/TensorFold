//! Wave 32-34 kernel roofline benchmarks split from hip_bench_kernels_ext.zig (<=600 LOC lean budget).
const std = @import("std");
const ext = @import("hip_bench_kernels_ext.zig");
const BenchCtx = ext.BenchCtx;
const BenchBufs = ext.BenchBufs;
const BenchOpts = ext.BenchOpts;
const matchesFilter = ext.matchesFilter;
const printRow = ext.printRow;

fn calcDenseBytes(m: usize, n: usize, k: usize, w_bpe: f64, x_bpe: f64, y_bpe: f64) f64 {
    return @as(f64, @floatFromInt(n * k)) * w_bpe + @as(f64, @floatFromInt(m * k)) * x_bpe + @as(f64, @floatFromInt(m * n)) * y_bpe;
}

pub fn benchW32I8Wmma(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    if (ctx.k.w17.w32_i8w32_gemm_wmma_m32_nt == null) return;
    const Q = struct { b: *const BenchBufs, m: i32, n: i32 };
    for ([_]usize{ 16, 32 }) |m| {
        var sbuf: [32]u8 = undefined;
        if (matchesFilter(opts, "w32_i8w32_gemm_wmma_m32_nt")) {
            for ([_]i32{ 3072, 6144 }) |n_val| {
                const us = try ctx.timeFn(opts.warmup, opts.iters, struct { fn go(c: *BenchCtx, p: Q) !void {
                    var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf;
                    var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pyd: i32 = 1; var pr = p.m; var pn = p.n; var pk: i32 = 3072; var psk: i32 = 1;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pact, &pyd, &pr, &pn, &pk, &psk };
                    try c.hip.launchOn(c.stream, if (p.m <= 16) c.k.w17.w32_i8w32_gemm_wmma_m16_nt else c.k.w17.w32_i8w32_gemm_wmma_m32_nt, .{ @intCast(@divTrunc(p.n + 31, 32)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
                } }.go, Q{ .b = b, .m = @intCast(m), .n = n_val });
                printRow(.{ .name = "w32_i8w32_gemm_wmma_m32_nt", .shape = std.fmt.bufPrint(&sbuf, "M={d} N={d} K=3072", .{ m, n_val }) catch "", .us = us, .bytes = calcDenseBytes(m, @intCast(n_val), 3072, 1.0625, 1.125, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n_val)) * 3072.0 });
            }
        }
        if (matchesFilter(opts, "w32_i8w32_multi4_wmma_m32_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct { fn go(c: *BenchCtx, p: Q) !void {
                var pxq = p.b.x_i8; var pxsc = p.b.x_sc;
                var w0 = p.b.w_i8; var s0 = p.b.w_i8_sc; var y0 = p.b.y_buf; var nb0: i32 = 32;
                var w1 = p.b.w_i8 + 1024 * 3072; var s1 = p.b.w_i8_sc + 1024 * 96 * 2; var y1 = p.b.y_buf; var nb1: i32 = 80;
                var w2 = p.b.w_i8 + 3584 * 3072; var s2 = p.b.w_i8_sc + 3584 * 96 * 2; var y2 = p.b.y_buf; var nb2: i32 = 48;
                var w3 = p.b.w_i8 + 5120 * 3072; var s3 = p.b.w_i8_sc + 5120 * 96 * 2; var y3 = p.b.y_buf; var nb3: i32 = 32;
                var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pr = p.m; var pk: i32 = 3072; var psk: i32 = 1;
                var args = [_]?*anyopaque{ &pxq, &pxsc, &w0, &s0, &y0, &w1, &s1, &y1, &w2, &s2, &y2, &w3, &s3, &y3, &ppart, &pdone, &pact, &nb0, &nb1, &nb2, &nb3, &pr, &pk, &psk };
                try c.hip.launchOn(c.stream, if (p.m <= 16) c.k.w17.w32_i8w32_multi4_wmma_m16_nt else c.k.w17.w32_i8w32_multi4_wmma_m32_nt, .{ 192, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
            } }.go, Q{ .b = b, .m = @intCast(m), .n = 6144 });
            printRow(.{ .name = "w32_i8w32_multi4_wmma_m32_nt", .shape = std.fmt.bufPrint(&sbuf, "M={d} 4-way N=6144 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(m, 6144, 3072, 1.0625, 1.125, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 6144.0 * 3072.0 });
        }
        if (matchesFilter(opts, "w32_lm_head_i8w32_wmma_m32_nt")) {
            for ([_]i32{ 65_536, 131_072 }) |v_val| {
                const us = try ctx.timeFn(opts.warmup, opts.iters, struct { fn go(c: *BenchCtx, p: Q) !void {
                    var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf;
                    var pact: u64 = 0; var pyd: i32 = 2; var pr = p.m; var pn = p.n; var pk: i32 = 3072;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pact, &pyd, &pr, &pn, &pk };
                    try c.hip.launchOn(c.stream, if (p.m <= 16) c.k.w17.w32_lm_head_i8w32_wmma_m16_nt else c.k.w17.w32_lm_head_i8w32_wmma_m32_nt, .{ @intCast(@divTrunc(p.n + 63, 64)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                } }.go, Q{ .b = b, .m = @intCast(m), .n = v_val });
                printRow(.{ .name = "w32_lm_head_i8w32_wmma_m32_nt", .shape = std.fmt.bufPrint(&sbuf, "M={d} V={d} K=3072", .{ m, v_val }) catch "", .us = us, .bytes = calcDenseBytes(m, @intCast(v_val), 3072, 1.0625, 1.125, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(v_val)) * 3072.0 });
            }
        }
    }
}

pub fn benchGdpBatchW33(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    if (!matchesFilter(opts, "gdp_batch_w19") and !matchesFilter(opts, "gdp_batch_w33")) return;
    const B: usize = 8; const M: usize = 4; const rows: usize = B * M; const nh: usize = b.nh_gdp; const dim: usize = 3072;
    const s_slot_b = nh * 128 * 64 * 4; const qst_b = nh * 128 * 3 * 2; const kst_b = nh * 384 * 3 * 2; const vst_b = nh * 192 * 3 * 2;
    const s_pool = try ctx.allocZero(B * s_slot_b); const s_sn_pool = try ctx.allocZero(B * M * s_slot_b);
    const qst_pool = try ctx.allocZero(B * qst_b); const kst_pool = try ctx.allocZero(B * kst_b); const vst_pool = try ctx.allocZero(B * vst_b);
    const qsn_pool = try ctx.allocZero(B * M * qst_b); const ksn_pool = try ctx.allocZero(B * M * kst_b); const vsn_pool = try ctx.allocZero(B * M * vst_b);
    var ptrs_h: [8 * B]u64 = undefined;
    for (0..B) |i| {
        ptrs_h[i] = qst_pool + i * qst_b; ptrs_h[B + i] = kst_pool + i * kst_b; ptrs_h[2 * B + i] = vst_pool + i * vst_b; ptrs_h[3 * B + i] = s_pool + i * s_slot_b;
        ptrs_h[4 * B + i] = qsn_pool + i * M * qst_b; ptrs_h[5 * B + i] = ksn_pool + i * M * kst_b; ptrs_h[6 * B + i] = vsn_pool + i * M * vst_b; ptrs_h[7 * B + i] = s_sn_pool + i * M * s_slot_b;
    }
    const ptrs_d = try ctx.allocZero(@sizeOf(@TypeOf(ptrs_h)));
    try ctx.hip.htod(ptrs_d, std.mem.sliceAsBytes(&ptrs_h));
    const q_in = try ctx.allocZero(rows * nh * 128 * 2); const k_in = try ctx.allocZero(rows * nh * 384 * 2);
    const v_in = try ctx.allocZero(rows * nh * 192 * 2); const gate = try ctx.allocZero(rows * nh * 64 * 2);
    const w_db = try ctx.allocZero(nh * 4 * dim * 2);
    const P = struct { b: *const BenchBufs, ptrs: u64, qi: u64, ki: u64, vi: u64, gate: u64, w_db: u64, use_w33: bool };
    for ([_]struct { name: []const u8, w33: bool, s_writes: f64 }{ .{ .name = "gdp_batch_w19", .w33 = false, .s_writes = 5.0 }, .{ .name = "gdp_batch_w33", .w33 = true, .s_writes = 4.0 } }) |cs| {
        if (!matchesFilter(opts, cs.name)) continue;
        const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
            fn go(c: *BenchCtx, x: P) !void {
                var ps = x.ptrs + 192; var psn = x.ptrs + 448; var qi = x.qi; var qs = x.ptrs; var qsn = x.ptrs + 256; var qw = x.b.gdp_w;
                var ki = x.ki; var ks = x.ptrs + 64; var ksn = x.ptrs + 320; var kw = x.b.gdp_w; var vi = x.vi; var vs = x.ptrs + 128; var vsn = x.ptrs + 384; var vw = x.b.gdp_w;
                var pwd = x.w_db; var pwb = x.w_db + 20 * 3072 * 2; var px = x.b.x_bf16; var pa = x.b.gdp_w; var pb = x.b.gdp_w;
                var pgate = x.gate; var pon = x.b.gdp_w; var pno: u64 = 0; var pqo = x.b.x_i8; var pqsc = x.b.x_sc;
                var pB: i32 = 8; var pM: i32 = 4; var pnh: i32 = 20; var pd: i32 = 3072; var lb: f32 = -10.0; var eps: f32 = 1e-6; var z0: u64 = 0; var z1: u64 = 0;
                if (x.use_w33) {
                    var a33 = [_]?*anyopaque{ &ps, &psn, &qi, &qs, &qsn, &qw, &ki, &ks, &ksn, &kw, &vi, &vs, &vsn, &vw, &pwd, &pwb, &px, &pa, &pb, &pgate, &pon, &pno, &pqo, &pqsc, &pB, &pM, &pnh, &pd, &lb, &eps };
                    try c.hip.launchOn(c.stream, c.k.w17.w33_gdp_conv_recur_norm_batch, .{ 20, 8, 1 }, .{ 256, 1, 1 }, 0, &a33);
                } else {
                    var a19 = [_]?*anyopaque{ &ps, &psn, &qi, &qs, &qsn, &qw, &ki, &ks, &ksn, &kw, &vi, &vs, &vsn, &vw, &pwd, &pwb, &px, &pa, &pb, &pgate, &pon, &pno, &pqo, &pqsc, &pB, &pM, &pnh, &pd, &lb, &eps, &z0, &z1 };
                    try c.hip.launchOn(c.stream, c.k.w17.w19_gdp_conv_recur_norm_batch, .{ 20, 8, 1 }, .{ 256, 1, 1 }, 0, &a19);
                }
            }
        }.go, P{ .b = b, .ptrs = ptrs_d, .qi = q_in, .ki = k_in, .vi = v_in, .gate = gate, .w_db = w_db, .use_w33 = cs.w33 });
        printRow(.{ .name = cs.name, .shape = "B=8 M=4 H=20 D=3072 snap", .us = us, .bytes = @as(f64, @floatFromInt(B * s_slot_b)) * (1.0 + cs.s_writes), .flops = @as(f64, @floatFromInt(rows * nh)) * (14.0 * 128.0 * 64.0 + 8.0 * 3072.0) });
    }
}

pub fn benchW34cPrefill(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    const need_peer = matchesFilter(opts, "w16_peer_add_wres") or matchesFilter(opts, "w31_peer_add_wres");
    const need_rtk = matchesFilter(opts, "router_topk_fast") or matchesFilter(opts, "w31_router_topk_fast");
    if (!need_peer and !need_rtk) return;
    if (need_peer) {
        const rows: usize = 4096; const dim: usize = 3072; const nres: usize = 4;
        const loc = try ctx.allocZero(rows * dim * 2); const peer = try ctx.allocZero(rows * dim + rows * 4 + 256);
        const st = try ctx.allocZero(rows * nres * dim * 4); const wl = try ctx.allocZero(32);
        const nw = try ctx.allocZero(dim * 2); const no = try ctx.allocZero(rows * dim * 2);
        const qo = try ctx.allocZero(rows * dim); const qsc = try ctx.allocZero(rows * 4 + 256);
        const P = struct { loc: u64, peer: u64, st: u64, wl: u64, nw: u64, no: u64, qo: u64, qsc: u64, use_w31: bool };
        const bytes_f: f64 = @floatFromInt(rows * dim * (2 + 1 + nres * 8 + 2 + 1));
        for ([_]bool{ false, true }) |is_w31| {
            const nm = if (is_w31) "w31_peer_add_wres" else "w16_peer_add_wres";
            if (!matchesFilter(opts, nm)) continue;
            if (is_w31 and ctx.k.w17.w31_fp8_peer_add_wres_read_norm_quant == null) continue;
            const us = try ctx.timeFn(opts.warmup, @max(opts.iters / 2, 4), struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pl = p.loc; var pp = p.peer; var ps = p.st; var pwl = p.wl; var prlw = p.wl; var prlr = p.wl; var pnw = p.nw; var pno = p.no;
                    var pq = p.qo; var pqs = p.qsc; var pqm: i32 = 1; var pr: i32 = 4096; var pnres: i32 = 4; var pd: i32 = 3072; var pmf: f32 = 0.5; var peps: f32 = 1e-5;
                    var args = [_]?*anyopaque{ &pl, &pp, &ps, &pwl, &prlw, &prlr, &pnw, &pno, &pq, &pqs, &pqm, &pr, &pnres, &pd, &pmf, &peps };
                    const fn_k = if (p.use_w31) c.k.w17.w31_fp8_peer_add_wres_read_norm_quant else c.k.w15.w16_fp8_peer_add_wres_read_norm_quant;
                    try c.hip.launchOn(c.stream, fn_k, .{ 4096, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, P{ .loc = loc, .peer = peer, .st = st, .wl = wl, .nw = nw, .no = no, .qo = qo, .qsc = qsc, .use_w31 = is_w31 });
            printRow(.{ .name = nm, .shape = "M=4096 D=3072 R=4 q=1", .us = us, .bytes = bytes_f, .flops = @floatFromInt(rows * dim * 16) });
        }
    }
    if (need_rtk) {
        const logits = try ctx.allocZero(4096 * 512 * 4); const biases = try ctx.allocZero(512 * 4);
        const R = struct { b: *const BenchBufs, logits: u64, biases: u64, use_w31: bool };
        for ([_]bool{ false, true }) |is_w31| {
            const nm = if (is_w31) "w31_router_topk_fast" else "router_topk_fast";
            if (!matchesFilter(opts, nm)) continue;
            if (is_w31 and ctx.k.w17.w31_router_topk_fast == null) continue;
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: R) !void {
                    var pl = p.logits; var pb = p.biases; var pids = p.b.top_ids; var pwts = p.b.top_wts;
                    var pr: i32 = 4096; var pe: i32 = 512; var pk: i32 = 10; var psc: f32 = 1.0; var bol: i32 = 0;
                    var args = [_]?*anyopaque{ &pl, &pb, &pids, &pwts, &pr, &pe, &pk, &psc, &bol };
                    if (p.use_w31) try c.hip.launchOn(c.stream, c.k.w17.w31_router_topk_fast, .{ 4096 / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &args)
                    else try c.hip.launchOn(c.stream, c.k.router_topk_fast, .{ 4096, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, R{ .b = b, .logits = logits, .biases = biases, .use_w31 = is_w31 });
            printRow(.{ .name = nm, .shape = "M=4096 E=512 K=10", .us = us, .bytes = 4096.0 * 512.0 * 4.0 + 4096.0 * 10.0 * 8.0, .flops = 4096.0 * 512.0 * 16.0 });
        }
    }
}

pub fn benchI8W34(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    if (ctx.k.w17.w34_i8w32_gemv_m4_nt == null) return;
    const P = struct { b: *const BenchBufs, m: i32 };
    for ([_]usize{ 4, 8 }) |m| {
        if (matchesFilter(opts, "w34_i8w32_gemv_m8_nt") or matchesFilter(opts, "i8w32_gemv_m8_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf;
                    var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pskip: u64 = 0;
                    var pyd: i32 = 1; var pr = p.m; var pn: i32 = 6144; var pk: i32 = 3072; var psk: i32 = 1;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pact, &pskip, &pyd, &pr, &pn, &pk, &psk };
                    const kfn = if (p.m <= 4) c.k.w17.w34_i8w32_gemv_m4_nt else c.k.w17.w34_i8w32_gemv_m8_nt;
                    try c.hip.launchOn(c.stream, kfn, .{ 6144 / 4, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            printRow(.{ .name = "w34_i8w32_gemv_m8_nt", .shape = std.fmt.bufPrint(&sbuf, "M={d} N=6144 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(m, 6144, 3072, 1.0625, 1.125, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 6144.0 * 3072.0 });
        }
        if (matchesFilter(opts, "w34_i8w32_multi4_m8_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pxq = p.b.x_i8; var pxsc = p.b.x_sc;
                    var w0 = p.b.w_i8; var s0 = p.b.w_i8_sc; var y0 = p.b.y_buf; var nb0: i32 = 1024 / 4;
                    var w1 = p.b.w_i8 + 1024 * 3072; var s1 = p.b.w_i8_sc + 1024 * 96 * 2; var y1 = p.b.y_buf; var nb1: i32 = 2560 / 4;
                    var w2 = p.b.w_i8 + 3584 * 3072; var s2 = p.b.w_i8_sc + 3584 * 96 * 2; var y2 = p.b.y_buf; var nb2: i32 = 1536 / 4;
                    var w3 = p.b.w_i8 + 5120 * 3072; var s3 = p.b.w_i8_sc + 5120 * 96 * 2; var y3 = p.b.y_buf; var nb3: i32 = 1024 / 4;
                    var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pskip: u64 = 0; var pr = p.m; var pk: i32 = 3072; var psk: i32 = 1;
                    var args = [_]?*anyopaque{ &pxq, &pxsc, &w0, &s0, &y0, &w1, &s1, &y1, &w2, &s2, &y2, &w3, &s3, &y3, &ppart, &pdone, &pact, &pskip, &nb0, &nb1, &nb2, &nb3, &pr, &pk, &psk };
                    const kfn = if (p.m <= 4) c.k.w17.w34_i8w32_multi4_m4_nt else c.k.w17.w34_i8w32_multi4_m8_nt;
                    try c.hip.launchOn(c.stream, kfn, .{ 6144 / 4, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            printRow(.{ .name = "w34_i8w32_multi4_m8_nt", .shape = std.fmt.bufPrint(&sbuf, "M={d} 4-way N=6144 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(m, 6144, 3072, 1.0625, 1.125, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 6144.0 * 3072.0 });
        }
        if (matchesFilter(opts, "w34_lm_head_i8w32_m8_nt") or matchesFilter(opts, "lm_head_i8w32_m8_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf;
                    var pact: u64 = 0; var pskip: u64 = 0; var pyd: i32 = 2; var pr = p.m; var pn: i32 = 131_072; var pk: i32 = 3072;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pact, &pskip, &pyd, &pr, &pn, &pk };
                    try c.hip.launchOn(c.stream, c.k.w17.w34_lm_head_i8w32_m8_nt, .{ 131_072 / 8, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            printRow(.{ .name = "w34_lm_head_i8w32_m8_nt", .shape = std.fmt.bufPrint(&sbuf, "M={d} V=131072 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(m, 131_072, 3072, 1.0625, 1.125, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 131_072.0 * 3072.0 });
        }
    }
    // Wave 40B head-to-head: relu2_q8_m8 vs w40_relu2_q8_m4_bn1 (M=4) & w26_relu2_q8_m32 (M=24,32) + topk64 (M=4,24)
    if (matchesFilter(opts, "relu2_q8")) {
        const R4 = struct { b: *const BenchBufs, bn1: bool };
        for ([_]bool{ false, true }) |bn1| {
            if (bn1 and ctx.k.w15.w40_i8w32_relu2_q8_m4_bn1_nt == null) continue;
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: R4) !void {
                    var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc;
                    var poq = p.b.y_buf; var posc = p.b.y_buf + 16384; var ppart = p.b.part; var pdone = p.b.done;
                    var pa: u64 = 0; var ps: u64 = 0; var pr: i32 = 4; var pn: i32 = 1536; var pk: i32 = 3072;
                    var psk: i32 = if (p.bn1) 1 else 2; var csc: f32 = 7.0; var ics: f32 = 1.0 / 7.0;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &poq, &posc, &ppart, &pdone, &pa, &ps, &pr, &pn, &pk, &psk, &csc, &ics };
                    if (p.bn1) try c.hip.launchOn(c.stream, c.k.w15.w40_i8w32_relu2_q8_m4_bn1_nt, .{ 1536, 1, 1 }, .{ 32, 1, 1 }, 0, &args)
                    else try c.hip.launchOn(c.stream, c.k.w15.i8w32_gemv_relu2_q8_m8_nt, .{ 1536 / 32, 2, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, R4{ .b = b, .bn1 = bn1 });
            printRow(.{ .name = if (bn1) "w40_relu2_q8_m4_bn1" else "w16_relu2_q8_m8_sk2", .shape = "M=4 N=1536 K=3072", .us = us, .bytes = calcDenseBytes(4, 1536, 3072, 1.0625, 1.125, 1.125), .flops = 2.0 * 4.0 * 1536.0 * 3072.0 });
        }
        for ([_]i32{ 24, 32 }) |m| {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc;
                    var poq = p.b.y_buf; var posc = p.b.y_buf + 65536; var pa: u64 = 0;
                    var pr = p.m; var pn: i32 = 1536; var pk: i32 = 3072; var csc: f32 = 7.0; var ics: f32 = 1.0 / 7.0;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &poq, &posc, &pa, &pr, &pn, &pk, &csc, &ics };
                    try c.hip.launchOn(c.stream, c.k.w15.i8w32_relu2_q8_m32_nt, .{ 1536 / 32, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = m });
            var sbuf: [32]u8 = undefined;
            printRow(.{ .name = "w26_relu2_q8_m32", .shape = std.fmt.bufPrint(&sbuf, "M={d} N=1536 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(@intCast(m), 1536, 3072, 1.0625, 1.125, 1.125), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 1536.0 * 3072.0 });
        }
    }
    if (matchesFilter(opts, "w10_topk64")) {
        for ([_]i32{ 4, 24 }) |m| {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pl = p.b.y_buf; var pv1 = p.b.part; var pi1 = p.b.part + 262144;
                    var pv2 = p.b.top_wts; var pi2 = p.b.top_ids;
                    var pr = p.m; var pv: i32 = 65536; var poff: i32 = 0; var pk: i32 = 64; var pnb: i32 = 4;
                    var a1 = [_]?*anyopaque{ &pl, &pv1, &pi1, &pr, &pv, &poff, &pk, &pnb };
                    try c.hip.launchOn(c.stream, c.k.w10_topk64_stage1, .{ 4, @intCast(p.m), 1 }, .{ 256, 1, 1 }, 0, &a1);
                    var a2 = [_]?*anyopaque{ &pv1, &pi1, &pv2, &pi2, &pr, &pnb, &pk };
                    try c.hip.launchOn(c.stream, c.k.w10_topk64_stage2, .{ @intCast(p.m), 1, 1 }, .{ 256, 1, 1 }, 0, &a2);
                }
            }.go, P{ .b = b, .m = m });
            var sbuf: [32]u8 = undefined;
            printRow(.{ .name = "w10_topk64_s1+s2", .shape = std.fmt.bufPrint(&sbuf, "M={d} V=65536 NB=4", .{m}) catch "", .us = us, .bytes = @as(f64, @floatFromInt(m)) * 65536.0 * 4.0, .flops = 0.0 });
        }
    }
    if (matchesFilter(opts, "router_gemv_topk")) {
        const R512 = struct { b: *const BenchBufs, m: i32, use_w41: bool };
        for ([_]i32{ 4, 24 }) |m| {
            const act_v = [1]i32{m};
            try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
            for ([_]bool{ false, true }) |use_w41| {
                const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                    fn go(c: *BenchCtx, p: R512) !void {
                        var pw = p.b.w_i8; var px = p.b.x_bf16; var pb: u64 = 0; var pl = p.b.y_buf;
                        var pids = p.b.top_ids; var pwts = p.b.top_wts; var pdone = p.b.done; var pact = p.b.act; var pskip: u64 = 0;
                        var pwd = p.b.w_i8 + 512 * 3072 * 2; var pyd = p.b.y_buf + 65536; var pnd: i32 = 768;
                        var pr = p.m; var pe: i32 = 512; var pk: i32 = 3072; var ptk: i32 = 10; var psc: f32 = 1.0; var bol: i32 = 1;
                        var args = [_]?*anyopaque{ &pw, &px, &pb, &pl, &pids, &pwts, &pdone, &pact, &pskip, &pwd, &pyd, &pnd, &pr, &pe, &pk, &ptk, &psc, &bol };
                        const gx: u32 = if (p.use_w41) 640 else 320;
                        const gy: u32 = if (p.use_w41) 1 else @intCast(@divTrunc(p.m + 7, 8));
                        try c.hip.launchOn(c.stream, c.k.w17.w20_router_gemv_topk, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, &args);
                    }
                }.go, R512{ .b = b, .m = m, .use_w41 = use_w41 });
                var sbuf: [32]u8 = undefined;
                printRow(.{ .name = if (use_w41) "w41b_router_e512_d768" else "w38a_router_e512_d768", .shape = std.fmt.bufPrint(&sbuf, "M={d} E=512+768 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(@intCast(m), 1280, 3072, 2.0, 2.0, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 1280.0 * 3072.0 });
            }
        }
    }
}
