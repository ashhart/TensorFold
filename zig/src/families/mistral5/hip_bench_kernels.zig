//! Standalone gfx1201 per-kernel roofline microbench for Mistral 5 Waves 15-18 (HIP event timing, no model load).
const std = @import("std");
const ext = @import("hip_bench_kernels_ext.zig");
const ext_w34 = @import("hip_bench_kernels_w34.zig");
pub const BenchOpts = ext.BenchOpts;
pub const RooflineRow = ext.RooflineRow;
pub const calcDenseBytes = ext.calcDenseBytes;
pub const calcMoeBytes = ext.calcMoeBytes;
pub const calcGdpBytes = ext.calcGdpBytes;
const BenchCtx = ext.BenchCtx;
const BenchBufs = ext.BenchBufs;

pub fn runCli(io: std.Io, a: std.mem.Allocator, raw_args: std.process.Args) !void {
    var opts: BenchOpts = .{};
    var it = try raw_args.iterateAllocator(a);
    defer it.deinit();
    _ = it.next();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--kernels-dir") or std.mem.eql(u8, arg, "--kernels")) {
            opts.kernels_dir = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--filter")) {
            opts.filter = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--iters")) {
            opts.iters = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            opts.warmup = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--seq")) {
            opts.seq_len = try std.fmt.parseInt(i32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--tp")) {
            opts.tp = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArgValue, 10);
        }
    }
    try runBenchSuite(io, a, opts);
}

pub fn runBenchSuite(io: std.Io, a: std.mem.Allocator, opts: BenchOpts) !void {
    var hip = try ext.Hip.open();
    const ndev = try hip.deviceCount();
    try hip.setDevice(0);
    const k = try ext.HipKernels.loadFromDir(io, a, &hip, opts.kernels_dir);
    const stream = try hip.createStream();
    const ev0 = try hip.createTimedEvent();
    const ev1 = try hip.createTimedEvent();
    var ctx: BenchCtx = .{ .hip = hip, .k = k, .stream = stream, .ev0 = ev0, .ev1 = ev1, .a = a };
    defer ctx.deinit();

    const b = try BenchBufs.init(&ctx, a, opts.seq_len);
    std.debug.print(
        "Mistral 5 gfx1201 Roofline Microbench (devices={d}, kernels={s}, seq={d}, iters={d})\n",
        .{ ndev, opts.kernels_dir, b.seq_u, opts.iters },
    );
    ext.printHeader();

    try benchMxfp4Moe(&ctx, &b, opts); try benchI8DenseAndLmHead(&ctx, &b, opts); try ext_w34.benchW32I8Wmma(&ctx, &b, opts); try ext_w34.benchI8W34(&ctx, &b, opts);
    try benchQ2Mtp(&ctx, &b, opts); try benchGdpDsaMqa(&ctx, &b, opts);
    try ext.benchGdpPrefillW22(&ctx, &b, opts); try ext_w34.benchGdpBatchW33(&ctx, &b, opts); try ext_w34.benchW34cPrefill(&ctx, &b, opts); try benchExl3Fp8(&ctx, &b, opts);
    if (opts.tp >= 2 and ndev >= 2 and (ext.matchesFilter(opts, "p2p_ar_wres_m8") or ext.matchesFilter(opts, "p2p_fp8_ar_wres"))) {
        try ext.benchP2pArWres(io, a, &ctx, opts);
    }
}

fn benchMxfp4Moe(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    for ([_]usize{ 1, 4, 8, 24, 32, 64, 4096 }) |m| {
        const iters = if (m >= 4096) @max(opts.iters / 2, 4) else opts.iters;
        const pairs: i32 = @intCast(m * b.topk_e);
        if (m == 1) {
            if (ext.matchesFilter(opts, "w16_mxfp4_moe_w1_r1_nt")) {
                const us = try ctx.timeFn(opts.warmup, iters, struct {
                    fn go(c: *BenchCtx, p: *const BenchBufs) !void {
                        var px = p.x_bf16; var pc = p.w1c_ptrs; var ps = p.w1s_ptrs; var pids = p.top_ids; var po = p.y_buf; var pskip: u64 = 0;
                        var ptk: i32 = 6; var pn: i32 = 1536; var pk: i32 = 1024; var sc: f32 = 7.0; var inv: f32 = 1.0 / 7.0;
                        var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &po, &pskip, &ptk, &pn, &pk, &sc, &inv };
                        try c.hip.launchOn(c.stream, c.k.w15.w16_mxfp4_moe_w1_r1_nt, .{ (1536 + 15) / 16, 6, 1 }, .{ 64, 1, 1 }, 0, &args);
                    }
                }.go, b);
                ext.printRow(.{ .name = "w16_mxfp4_moe_w1_r1_nt", .shape = "M=1 E=6x1536x1024", .us = us, .bytes = calcMoeBytes(1, 6, b.local_e, 1536, 1024, 0.53125, 2, 2), .flops = 2.0 * 6.0 * 1536.0 * 1024.0 });
            }
            if (ext.matchesFilter(opts, "w16_mxfp4_moe_w2_r1_nt")) {
                const us = try ctx.timeFn(opts.warmup, iters, struct {
                    fn go(c: *BenchCtx, p: *const BenchBufs) !void {
                        var px = p.x_bf16; var pc = p.w2c_ptrs; var ps = p.w2s_ptrs; var pids = p.top_ids; var pwts = p.top_wts; var po = p.part;
                        var pout = p.y_buf; var pdone = p.done; var pskip: u64 = 0;
                        var ptk: i32 = 6; var pn: i32 = 1024; var pk: i32 = 1536; var psk: i32 = 2;
                        var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pwts, &po, &pout, &pdone, &pskip, &ptk, &pn, &pk, &psk };
                        try c.hip.launchOn(c.stream, c.k.w15.w16_mxfp4_moe_w2_r1_nt, .{ (1024 + 15) / 16, 6, 2 }, .{ 64, 1, 1 }, 0, &args);
                    }
                }.go, b);
                ext.printRow(.{ .name = "w16_mxfp4_moe_w2_r1_nt", .shape = "M=1 E=6x1024x1536", .us = us, .bytes = calcMoeBytes(1, 6, b.local_e, 1024, 1536, 0.53125, 2, 4), .flops = 2.0 * 6.0 * 1024.0 * 1536.0 });
            }
            continue;
        }
        const P = struct { b: *const BenchBufs, m: i32, gy: u32 };
        try ext.prepareMoeBuckets(ctx, b, b.w1c_ptrs, pairs);
        if (m <= 64) {
            const max_act: u32 = @intCast(@min(pairs, 256));
            const gy_act: u32 = if (m >= 16) @min(max_act, 128) else max_act;
            if (ext.matchesFilter(opts, "mxfp4_moe_w1_small_nt")) {
                const us = try ctx.timeFn(opts.warmup, iters, struct {
                    fn go(c: *BenchCtx, p: P) !void {
                        var px = p.b.x_bf16; var pc = p.b.w1c_ptrs; var ps = p.b.w1s_ptrs;
                        var pact = p.b.active; var pnact = p.b.nact; var poff = p.b.eoff; var pcnt = p.b.ecnt; var psp = p.b.spairs;
                        var po = p.b.y_buf; var pact_r: u64 = 0; var pmax_r = p.m;
                        var ptk: i32 = 6; var pn: i32 = 1536; var pk: i32 = 1024; var sc: f32 = 7.0; var inv: f32 = 1.0 / 7.0;
                        var args = [_]?*anyopaque{ &px, &pc, &ps, &pact, &pnact, &poff, &pcnt, &psp, &po, &pact_r, &pmax_r, &ptk, &pn, &pk, &sc, &inv };
                        const gx: u32 = if (p.m >= 24) 8 else if (p.m >= 16) 12 else if (p.m >= 4) 32 else 48;
                        const smem_b: u32 = if (p.m >= 16) 12288 else 8192;
                        try c.hip.launchOn(c.stream, c.k.w15.mxfp4_moe_w1_small_nt, .{ gx, p.gy, 1 }, .{ 128, 1, 1 }, smem_b, &args);
                    }
                }.go, P{ .b = b, .m = @intCast(m), .gy = gy_act });
                var sbuf: [32]u8 = undefined;
                const sh = std.fmt.bufPrint(&sbuf, "M={d} H=1536 L=1024", .{m}) catch "";
                ext.printRow(.{ .name = "mxfp4_moe_w1_small_nt", .shape = sh, .us = us, .bytes = calcMoeBytes(m, 6, b.local_e, 1536, 1024, 0.53125, 2, 2), .flops = 2.0 * @as(f64, @floatFromInt(m * 6)) * 1536.0 * 1024.0 });
            }
            if (ext.matchesFilter(opts, "mxfp4_moe_w2_small_nt")) {
                const us = try ctx.timeFn(opts.warmup, iters, struct {
                    fn go(c: *BenchCtx, p: P) !void {
                        var psk: i32 = if (p.m <= 2) 2 else 1;
                        var px = p.b.x_bf16; var pc = p.b.w2c_ptrs; var ps = p.b.w2s_ptrs;
                        var pact = p.b.active; var pnact = p.b.nact; var poff = p.b.eoff; var pcnt = p.b.ecnt; var psp = p.b.spairs;
                        var pwts = p.b.top_wts; var ppart = p.b.part; var pids = p.b.top_ids; var pout = p.b.y_buf; var pdone = p.b.done;
                        var pact_r: u64 = 0; var pmax_r = p.m; var ptk: i32 = 6; var pe: i32 = @intCast(p.b.local_e); var pn: i32 = 1024; var pk: i32 = 1536;
                        var args = [_]?*anyopaque{ &px, &pc, &ps, &pact, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pids, &pout, &pdone, &pact_r, &pmax_r, &ptk, &pe, &pn, &pk, &psk };
                        const gx: u32 = if (p.m >= 16) 16 else 32;
                        const smem_b: u32 = if (p.m >= 16) 12288 else 8192;
                        try c.hip.launchOn(c.stream, c.k.w15.mxfp4_moe_w2_small_nt, .{ gx, p.gy, @intCast(psk) }, .{ 128, 1, 1 }, smem_b, &args);
                    }
                }.go, P{ .b = b, .m = @intCast(m), .gy = gy_act });
                var sbuf: [32]u8 = undefined;
                const sh = std.fmt.bufPrint(&sbuf, "M={d} L=1024 H=1536", .{m}) catch "";
                ext.printRow(.{ .name = "mxfp4_moe_w2_small_nt", .shape = sh, .us = us, .bytes = calcMoeBytes(m, 6, b.local_e, 1024, 1536, 0.53125, 2, 4), .flops = 2.0 * @as(f64, @floatFromInt(m * 6)) * 1024.0 * 1536.0 });
            }
            if (m < 64) continue;
        }
        if (ext.matchesFilter(opts, "mxfp4_moe_w1_fp8_wmma")) {
            const gy: u32 = @intCast(@min(@divTrunc(pairs, 64) + 256, 1536));
            const us = try ctx.timeFn(opts.warmup, iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var pc = p.b.w1c_ptrs; var ps = p.b.w1s_ptrs; var ptd = p.b.active + 512 * 4;
                    var pnact = p.b.nact; var poff = p.b.eoff; var pcnt = p.b.ecnt; var psp = p.b.spairs; var poq = p.b.y_buf; var posc = p.b.part;
                    var pn: i32 = 1536; var pk: i32 = 1024; var ptk: i32 = 6; var sc: f32 = 7.0; var inv: f32 = 1.0 / 7.0;
                    var args = [_]?*anyopaque{ &pxq, &pxsc, &pc, &ps, &ptd, &pnact, &poff, &pcnt, &psp, &poq, &posc, &pn, &pk, &ptk, &sc, &inv };
                    try c.hip.launchOn(c.stream, c.k.w15.mxfp4_moe_w1_fp8_wmma, .{ 1536 / 128, p.gy, 1 }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m), .gy = gy });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} H=1536 L=1024", .{m}) catch "";
            ext.printRow(.{ .name = "mxfp4_moe_w1_fp8_wmma", .shape = sh, .us = us, .bytes = calcMoeBytes(m, 6, b.local_e, 1536, 1024, 0.53125, 1.03125, 1.03125), .flops = 2.0 * @as(f64, @floatFromInt(m * 6)) * 1536.0 * 1024.0 });
        }
        if (ext.matchesFilter(opts, "mxfp4_moe_w2_fp8_wmma")) {
            const gy: u32 = @intCast(@min(@divTrunc(pairs, 64) + 256, 1536));
            const us = try ctx.timeFn(opts.warmup, iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var pc = p.b.w2c_ptrs; var ps = p.b.w2s_ptrs; var ptd = p.b.active + 512 * 4;
                    var pnact = p.b.nact; var poff = p.b.eoff; var pcnt = p.b.ecnt; var psp = p.b.spairs; var pwts = p.b.top_wts; var ppart = p.b.part;
                    var pn: i32 = 1024; var pk: i32 = 1536;
                    var args = [_]?*anyopaque{ &pxq, &pxsc, &pc, &ps, &ptd, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pn, &pk };
                    try c.hip.launchOn(c.stream, c.k.w15.mxfp4_moe_w2_fp8_wmma, .{ 1024 / 128, p.gy, 1 }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m), .gy = gy });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} L=1024 H=1536", .{m}) catch "";
            ext.printRow(.{ .name = "mxfp4_moe_w2_fp8_wmma", .shape = sh, .us = us, .bytes = calcMoeBytes(m, 6, b.local_e, 1024, 1536, 0.53125, 1.03125, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m * 6)) * 1024.0 * 1536.0 });
        }
    }
}

fn benchI8DenseAndLmHead(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    const P = struct { b: *const BenchBufs, m: i32 };
    for ([_]usize{ 1, 4, 8, 16, 32, 64, 4096 }) |m| {
        const iters = if (m >= 4096) @max(opts.iters / 2, 4) else opts.iters;
        const kname = if (m <= 8) "i8w32_gemv_m8_nt" else "i8w32_wmma_gemm";
        if (!ext.matchesFilter(opts, kname)) continue;
        const us = try ctx.timeFn(opts.warmup, iters, struct {
            fn go(c: *BenchCtx, p: P) !void {
                var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf;
                var pyd: i32 = 1; var pr = p.m; var pn: i32 = 6144; var pk: i32 = 3072;
                if (p.m <= 4) {
                    var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pskip: u64 = 0; var psk: i32 = 1;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pact, &pskip, &pyd, &pr, &pn, &pk, &psk };
                    try c.hip.launchOn(c.stream, c.k.w15.i8w32_gemv_m4_bn1_nt, .{ 6144, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                } else if (p.m <= 8) {
                    var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pskip: u64 = 0; var psk: i32 = 1;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pact, &pskip, &pyd, &pr, &pn, &pk, &psk };
                    try c.hip.launchOn(c.stream, c.k.w15.i8w32_gemv_m8_lds_nt, .{ 6144 / 16, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
                } else if (p.m >= 256) {
                    var pw_fp8 = p.b.exl3_w_scr;
                    var pw_rsc = p.b.exl3_w_scr + std.mem.alignForward(usize, 6144 * 3072, 256);
                    var d_args = [_]?*anyopaque{ &pw, &pws, &pw_fp8, &pw_rsc, &pn, &pk };
                    try c.hip.launchOn(c.stream, c.k.w15.i8w32_dequant_to_fp8, .{ 6144 / 4, 1, 1 }, .{ 128, 1, 1 }, 0, &d_args);
                    var f_args = [_]?*anyopaque{ &pw_fp8, &pw_rsc, &pxq, &pxsc, &py, &pyd, &pr, &pn, &pk };
                    try c.hip.launchOn(c.stream, c.k.w15.fp8_wmma_gemm, .{ 6144 / 256, @intCast(@divTrunc(p.m + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &f_args);
                } else {
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pyd, &pr, &pn, &pk };
                    const gx: u32 = if (p.m <= 32) 6144 / 64 else 6144 / 128;
                    const gy: u32 = if (p.m <= 32) 1 else @intCast(@divTrunc(p.m + 127, 128));
                    try c.hip.launchOn(c.stream, c.k.w15.i8w32_wmma_gemm, .{ gx, gy, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }
        }.go, P{ .b = b, .m = @intCast(m) });
        var sbuf: [32]u8 = undefined;
        const sh = std.fmt.bufPrint(&sbuf, "M={d} N=6144 K=3072", .{m}) catch "";
        ext.printRow(.{ .name = kname, .shape = sh, .us = us, .bytes = calcDenseBytes(m, 6144, 3072, 1.0625, 1.125, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 6144.0 * 3072.0 });
    }
    for ([_]usize{ 16, 32 }) |m| {
        if (ext.matchesFilter(opts, "w24_i8w32_gemm_m32_nt")) {
            for ([_]i32{ 3072, 6144 }) |n_val| {
                const Q = struct { b: *const BenchBufs, m: i32, n: i32 };
                const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                    fn go(c: *BenchCtx, p: Q) !void {
                        var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf;
                        var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pyd: i32 = 1; var pr = p.m; var pn = p.n; var pk: i32 = 3072; var psk: i32 = 1;
                        var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pact, &pyd, &pr, &pn, &pk, &psk };
                        const kfn = if (p.m <= 16) c.k.w15.i8w32_gemm_m16_nt else c.k.w15.i8w32_gemm_m32_nt;
                        try c.hip.launchOn(c.stream, kfn, .{ @intCast(@divTrunc(p.n + 31, 32)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
                    }
                }.go, Q{ .b = b, .m = @intCast(m), .n = n_val });
                var sbuf: [32]u8 = undefined;
                const sh = std.fmt.bufPrint(&sbuf, "M={d} N={d} K=3072", .{ m, n_val }) catch "";
                ext.printRow(.{ .name = "w24_i8w32_gemm_m32_nt", .shape = sh, .us = us, .bytes = calcDenseBytes(m, @intCast(n_val), 3072, 1.0625, 1.125, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n_val)) * 3072.0 });
            }
        }
        if (ext.matchesFilter(opts, "w24_i8w32_multi4_m32_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pxq = p.b.x_i8; var pxsc = p.b.x_sc;
                    var w0 = p.b.w_i8; var s0 = p.b.w_i8_sc; var y0 = p.b.y_buf; var nb0: i32 = 1024 / 32;
                    var w1 = p.b.w_i8 + 1024 * 3072; var s1 = p.b.w_i8_sc + 1024 * 96 * 2; var y1 = p.b.y_buf; var nb1: i32 = 2560 / 32;
                    var w2 = p.b.w_i8 + 3584 * 3072; var s2 = p.b.w_i8_sc + 3584 * 96 * 2; var y2 = p.b.y_buf; var nb2: i32 = 1536 / 32;
                    var w3 = p.b.w_i8 + 5120 * 3072; var s3 = p.b.w_i8_sc + 5120 * 96 * 2; var y3 = p.b.y_buf; var nb3: i32 = 1024 / 32;
                    var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pr = p.m; var pk: i32 = 3072; var psk: i32 = 1;
                    var args = [_]?*anyopaque{ &pxq, &pxsc, &w0, &s0, &y0, &w1, &s1, &y1, &w2, &s2, &y2, &w3, &s3, &y3, &ppart, &pdone, &pact, &nb0, &nb1, &nb2, &nb3, &pr, &pk, &psk };
                    const kfn = if (p.m <= 16) c.k.w15.i8w32_multi4_m16_nt else c.k.w15.i8w32_multi4_m32_nt;
                    try c.hip.launchOn(c.stream, kfn, .{ 6144 / 32, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} 4-way N=6144 K=3072", .{m}) catch "";
            ext.printRow(.{ .name = "w24_i8w32_multi4_m32_nt", .shape = sh, .us = us, .bytes = calcDenseBytes(m, 6144, 3072, 1.0625, 1.125, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 6144.0 * 3072.0 });
        }
    }
    for ([_]usize{ 1, 4, 8 }) |m| {
        if (!ext.matchesFilter(opts, "lm_head_i8w32_m8_nt")) continue;
        const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
            fn go(c: *BenchCtx, p: P) !void {
                var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf;
                var ppart = p.b.part; var pdone = p.b.done; var pact: u64 = 0; var pskip: u64 = 0; var pyd: i32 = 2; var pr = p.m; var pn: i32 = 131_072; var pk: i32 = 3072; var psk: i32 = 1;
                var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pact, &pskip, &pyd, &pr, &pn, &pk, &psk };
                const kfn = if (p.m <= 4) c.k.w15.i8w32_gemv_m8_nt else c.k.w15.i8w32_gemv_m8_lds_nt;
                try c.hip.launchOn(c.stream, kfn, .{ if (p.m <= 4) @as(u32, 131_072 / 4) else 131_072 / 16, 1, 1 }, .{ if (p.m <= 4) @as(u32, 32) else 128, 1, 1 }, 0, &args);
            }
        }.go, P{ .b = b, .m = @intCast(m) });
        var sbuf: [32]u8 = undefined;
        ext.printRow(.{ .name = "lm_head_i8w32_m8_nt", .shape = std.fmt.bufPrint(&sbuf, "M={d} V=131072 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(m, 131_072, 3072, 1.0625, 1.125, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 131_072.0 * 3072.0 });
    }
    for ([_]usize{ 1, 4, 8, 16, 32 }) |m| {
        const kname = if (m <= 16) "lm_head_i8w32_m16_nt" else "lm_head_i8w32_m32_nt";
        if (!ext.matchesFilter(opts, kname)) continue;
        const act_v = [1]i32{@intCast(m)}; try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
        const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
            fn go(c: *BenchCtx, p: P) !void {
                var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf; var pact = p.b.act; var pskip: u64 = 0; var pyd: i32 = 2; var pr = p.m; var pn: i32 = 131_072; var pk: i32 = 3072;
                var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pact, &pskip, &pyd, &pr, &pn, &pk };
                try c.hip.launchOn(c.stream, if (p.m <= 16) c.k.w16.lm_head_i8w32_m16_nt else c.k.w16.lm_head_i8w32_m32_nt, .{ 131_072 / 16, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
            }
        }.go, P{ .b = b, .m = @intCast(m) });
        var sbuf: [32]u8 = undefined;
        ext.printRow(.{ .name = kname, .shape = std.fmt.bufPrint(&sbuf, "M={d} V=131072 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(m, 131_072, 3072, 1.0625, 1.125, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 131_072.0 * 3072.0 });
    }
    if (ext.matchesFilter(opts, "draft_lm_head_i8_m1")) {
        const act_v = [1]i32{1}; try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
        const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
            fn go(c: *BenchCtx, p: *const BenchBufs) !void {
                var pw = p.w_i8; var pws = p.w_i8_sc; var pxq = p.x_i8; var pxsc = p.x_sc; var py = p.y_buf; var pact = p.act; var pskip: u64 = 0; var pyd: i32 = 2; var pr: i32 = 1; var pn: i32 = 24_576; var pk: i32 = 3072;
                var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pact, &pskip, &pyd, &pr, &pn, &pk };
                try c.hip.launchOn(c.stream, c.k.w16.lm_head_i8w32_m16_nt, .{ 24_576 / 16, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
            }
        }.go, b);
        ext.printRow(.{ .name = "draft_lm_head_i8_m1", .shape = "M=1 V=24576 K=3072", .us = us, .bytes = calcDenseBytes(1, 24_576, 3072, 1.0625, 1.125, 4.0), .flops = 2.0 * 24_576.0 * 3072.0 });
    }
    for ([_]usize{ 4, 8, 16 }) |m| {
        if (!ext.matchesFilter(opts, "lm_head_i8w32_wmma")) continue;
        const act_v = [1]i32{@intCast(m)}; try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
        const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
            fn go(c: *BenchCtx, p: P) !void {
                var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf; var pact = p.b.act; var pyd: i32 = 2; var pr = p.m; var pn: i32 = 131_072; var pk: i32 = 3072;
                var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pact, &pyd, &pr, &pn, &pk };
                try c.hip.launchOn(c.stream, c.k.w16.lm_head_i8w32_wmma, .{ 131_072 / 128, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            }
        }.go, P{ .b = b, .m = @intCast(m) });
        var sbuf: [32]u8 = undefined;
        ext.printRow(.{ .name = "lm_head_i8w32_wmma", .shape = std.fmt.bufPrint(&sbuf, "M={d} V=131072 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(m, 131_072, 3072, 1.0625, 1.125, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 131_072.0 * 3072.0 });
    }
    for ([_]usize{ 16, 32 }) |m| {
        if (!ext.matchesFilter(opts, "w25_lm_head_i8w32_m32_nt")) continue;
        for ([_]i32{ 65_536, 131_072 }) |v_val| {
            const Q = struct { b: *const BenchBufs, m: i32, v: i32 };
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: Q) !void {
                    var pw = p.b.w_i8; var pws = p.b.w_i8_sc; var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var py = p.b.y_buf; var pact: u64 = 0; var pyd: i32 = 2; var pr = p.m; var pn = p.v; var pk: i32 = 3072;
                    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pact, &pyd, &pr, &pn, &pk };
                    const kfn = if (p.m <= 16) c.k.w15.lm_head_i8w32_m16_nt else c.k.w15.lm_head_i8w32_m32_nt;
                    try c.hip.launchOn(c.stream, kfn, .{ @intCast(@divTrunc(p.v + 63, 64)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, Q{ .b = b, .m = @intCast(m), .v = v_val });
            var sbuf: [32]u8 = undefined;
            ext.printRow(.{ .name = "w25_lm_head_i8w32_m32_nt", .shape = std.fmt.bufPrint(&sbuf, "M={d} V={d} K=3072", .{ m, v_val }) catch "", .us = us, .bytes = calcDenseBytes(m, @intCast(v_val), 3072, 1.0625, 1.125, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(v_val)) * 3072.0 });
        }
    }
}

fn benchQ2Mtp(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    const P = struct { b: *const BenchBufs, m: i32 };
    for ([_]usize{ 1, 4, 8, 32 }) |m| {
        if (m <= 8 and ext.matchesFilter(opts, "q4g32_gemv_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var px = p.b.x_bf16; var pc = p.b.w_i8; var ps = p.b.w_i8_sc; var py = p.b.y_buf; var pskip: u64 = 0;
                    var pod: i32 = 0; var pr = p.m; var pn: i32 = 24_576; var pk: i32 = 3072;
                    var args = [_]?*anyopaque{ &px, &pc, &ps, &py, &pskip, &pod, &pr, &pn, &pk };
                    try c.hip.launchOn(c.stream, c.k.w17.w20_q4g32_gemv_nt, .{ 24_576 / 16, @intCast(@divTrunc(p.m + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} V=24576 K=3072", .{m}) catch "";
            ext.printRow(.{ .name = "q4g32_gemv_nt", .shape = sh, .us = us, .bytes = calcDenseBytes(m, 24_576, 3072, 0.5625, 2.0, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 24_576.0 * 3072.0 });
        }
        if (ext.matchesFilter(opts, "router_gemv_topk")) {
            const act_v = [1]i32{@intCast(m)};
            try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pw = p.b.w_i8; var px = p.b.x_bf16; var pb: u64 = 0; var pl = p.b.y_buf;
                    var pids = p.b.top_ids; var pwts = p.b.top_wts; var pdone = p.b.done; var pact = p.b.act; var pskip: u64 = 0;
                    var pwd: u64 = 0; var pyd: u64 = 0; var pnd: i32 = 0;
                    var pr = p.m; var pe: i32 = 128; var pk: i32 = 3072; var ptk: i32 = 6; var psc: f32 = 1.0; var bol: i32 = 1;
                    var args = [_]?*anyopaque{ &pw, &px, &pb, &pl, &pids, &pwts, &pdone, &pact, &pskip, &pwd, &pyd, &pnd, &pr, &pe, &pk, &ptk, &psc, &bol };
                    try c.hip.launchOn(c.stream, c.k.w17.w20_router_gemv_topk, .{ 128 / 4, @intCast(p.m), 1 }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} E=128 K=3072 TK=6", .{m}) catch "";
            ext.printRow(.{ .name = "router_gemv_topk", .shape = sh, .us = us, .bytes = calcDenseBytes(m, 128, 3072, 2.0, 2.0, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 128.0 * 3072.0 });
        }
        if (ext.matchesFilter(opts, "bf16_multi_gemv_nt")) {
            const act_v = [1]i32{@intCast(m)};
            try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var px = p.b.x_bf16; var w0 = p.b.w_i8; var w1 = p.b.w_i8 + 256 * 3072 * 2;
                    var w2 = p.b.w_i8 + 512 * 3072 * 2; var w3 = p.b.w_i8 + 640 * 3072 * 2;
                    var y0 = p.b.y_buf; var y1 = p.b.y_buf + 8192; var y2 = p.b.y_buf + 16384; var y3 = p.b.y_buf + 24576;
                    var n0: i32 = 256; var n1: i32 = 256; var n2: i32 = 128; var n3: i32 = 8;
                    var pact = p.b.act; var pskip: u64 = 0; var fmask: i32 = 8; var pr = p.m; var pk: i32 = 3072;
                    var args = [_]?*anyopaque{ &px, &w0, &y0, &n0, &w1, &y1, &n1, &w2, &y2, &n2, &w3, &y3, &n3, &pact, &pskip, &fmask, &pr, &pk };
                    try c.hip.launchOn(c.stream, c.k.w17.w20_bf16_multi_gemv_nt, .{ 64 + 64 + 32 + 2, @intCast(@divTrunc(p.m + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} N=256+256+128+8", .{m}) catch "";
            ext.printRow(.{ .name = "bf16_multi_gemv_nt", .shape = sh, .us = us, .bytes = calcDenseBytes(m, 648, 3072, 2.0, 2.0, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 648.0 * 3072.0 });
        }
        if (ext.matchesFilter(opts, "bf16_gemv_sk_nt")) {
            const act_v = [1]i32{@intCast(m)};
            try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pw = p.b.w_i8; var px = p.b.x_bf16; var py = p.b.y_buf; var ppart = p.b.part; var pdone = p.b.done;
                    var pact = p.b.act; var pskip: u64 = 0; var pf32: i32 = 0; var pr = p.m; var pn: i32 = 768; var pk: i32 = 3072; var psk: i32 = 1;
                    var args = [_]?*anyopaque{ &pw, &px, &py, &ppart, &pdone, &pact, &pskip, &pf32, &pr, &pn, &pk, &psk };
                    try c.hip.launchOn(c.stream, c.k.w17.w21_bf16_gemv_sk_nt, .{ 768 / 4, 1, @intCast(@divTrunc(p.m + 7, 8)) }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} N=768 K=3072", .{m}) catch "";
            ext.printRow(.{ .name = "bf16_gemv_sk_nt", .shape = sh, .us = us, .bytes = calcDenseBytes(m, 768, 3072, 2.0, 2.0, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 768.0 * 3072.0 });
        }
        if (m <= 8 and ext.matchesFilter(opts, "q2g32_gemv_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var px = p.b.x_bf16; var pc = p.b.w_q2_c; var ps = p.b.w_q2_s; var py = p.b.y_buf; var pskip: u64 = 0;
                    var pod: i32 = 0; var pr = p.m; var pn: i32 = 24_576; var pk: i32 = 3072;
                    var args = [_]?*anyopaque{ &px, &pc, &ps, &py, &pskip, &pod, &pr, &pn, &pk };
                    try c.hip.launchOn(c.stream, c.k.w16.q2g32_gemv_nt, .{ 24_576 / 16, @intCast(@divTrunc(p.m + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} V=24576 K=3072", .{m}) catch "";
            ext.printRow(.{ .name = "q2g32_gemv_nt", .shape = sh, .us = us, .bytes = calcDenseBytes(m, 24_576, 3072, 0.375, 2.0, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 24_576.0 * 3072.0 });
        }
        if (m <= 8 and ext.matchesFilter(opts, "q2g32_moe_w1_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var px = p.b.x_bf16; var pc = p.b.q2_w1c_p; var ps = p.b.q2_w1s_p; var pids = p.b.top_ids; var po = p.b.y_buf; var pskip: u64 = 0;
                    var pr = p.m; var ptk: i32 = 6; var pn: i32 = 1536; var pk: i32 = 1024; var sc: f32 = 7.0; var inv: f32 = 1.0 / 7.0;
                    var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &po, &pskip, &pr, &ptk, &pn, &pk, &sc, &inv };
                    try c.hip.launchOn(c.stream, c.k.w16.q2g32_moe_w1_nt, .{ 1536 / 8, @intCast(p.m * 6), 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} H=1536 L=1024", .{m}) catch "";
            ext.printRow(.{ .name = "q2g32_moe_w1_nt", .shape = sh, .us = us, .bytes = calcMoeBytes(m, 6, b.local_e, 1536, 1024, 0.28125, 2.0, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m * 6)) * 1536.0 * 1024.0 });
        }
        if (m <= 8 and ext.matchesFilter(opts, "q2g32_moe_w2_nt")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var px = p.b.x_bf16; var pc = p.b.q2_w2c_p; var ps = p.b.q2_w2s_p; var pids = p.b.top_ids; var pwts = p.b.top_wts; var ppart = p.b.part; var pskip: u64 = 0;
                    var pr = p.m; var ptk: i32 = 6; var pn: i32 = 1024; var pk: i32 = 1536; var psk: i32 = if (p.m == 1) 4 else if (p.m <= 4) 2 else 1;
                    var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pwts, &ppart, &pskip, &pr, &ptk, &pn, &pk, &psk };
                    try c.hip.launchOn(c.stream, c.k.w16.q2g32_moe_w2_nt, .{ 1024 / 4, @intCast(p.m * 6), @intCast(psk) }, .{ 128, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} L=1024 H=1536", .{m}) catch "";
            ext.printRow(.{ .name = "q2g32_moe_w2_nt", .shape = sh, .us = us, .bytes = calcMoeBytes(m, 6, b.local_e, 1024, 1536, 0.28125, 2.0, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m * 6)) * 1024.0 * 1536.0 });
        }
    }
}

fn benchGdpDsaMqa(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    const P = struct { b: *const BenchBufs, m: i32 };
    for ([_]usize{ 1, 4, 8 }) |m| {
        const act_v = [1]i32{@intCast(m)};
        try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
        if (ext.matchesFilter(opts, "gdp_conv_recur_norm_fused")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var ps = p.b.gdp_s; var psn: u64 = if (p.m > 1) p.b.gdp_snaps else 0; var qi = p.b.x_bf16; var qs = p.b.gdp_st; var qsn: u64 = 0; var qw = p.b.gdp_w;
                    var ki = p.b.x_bf16; var ks = p.b.gdp_st; var ksn: u64 = 0; var kw = p.b.gdp_w; var vi = p.b.x_bf16; var vs = p.b.gdp_st; var vsn: u64 = 0; var vw = p.b.gdp_w;
                    var pwd = p.b.w_i8; var pwb = p.b.w_i8; var px = p.b.x_bf16; var pa = p.b.gdp_w; var pb = p.b.gdp_w;
                    var pgate = p.b.x_bf16; var pon = p.b.gdp_w; var po = p.b.y_buf; var pqo: u64 = 0; var pqsc: u64 = 0; var pact = p.b.act;
                    var pr = p.m; var pnh: i32 = 20; var pd: i32 = 3072; var lb: f32 = -10.0; var peps: f32 = 1e-5; var pdcur: u64 = 0; var prstr: i32 = 0;
                    var args = [_]?*anyopaque{ &ps, &psn, &qi, &qs, &qsn, &qw, &ki, &ks, &ksn, &kw, &vi, &vs, &vsn, &vw, &pwd, &pwb, &px, &pa, &pb, &pgate, &pon, &po, &pqo, &pqsc, &pact, &pr, &pnh, &pd, &lb, &peps, &pdcur, &prstr };
                    try c.hip.launchOn(c.stream, c.k.w17.gdp_conv_recur_norm_fused, .{ 20, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} H=20 128x64", .{m}) catch "";
            ext.printRow(.{ .name = "gdp_conv_recur_norm_fused", .shape = sh, .us = us, .bytes = calcGdpBytes(m, b.nh_gdp, m > 1), .flops = @as(f64, @floatFromInt(m * b.nh_gdp * 128 * 64 * 14)) });
        }
        if (ext.matchesFilter(opts, "dsa_indexer_splitkv")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pq = p.b.x_bf16; var pw = p.b.gdp_g; var pkic = p.b.kic; var pkis = p.b.ks; var pscr = p.b.scores; var phist = p.b.part; var ptk = p.b.tk;
                    var pmeta = p.b.meta; var pact = p.b.act; var pskip: u64 = 0; var spos: i32 = 0; var pr = p.m;
                    var sstr: i32 = @intCast(p.b.seq_u); var pih: i32 = 8; var pid: i32 = 128; var ptop: i32 = 2048;
                    var nsp: i32 = if (p.m <= 2) 32 else if (p.m <= 4) 16 else 8; var ind: i32 = 1;
                    var a1 = [_]?*anyopaque{ &pq, &pw, &pkic, &pkis, &pscr, &phist, &ptk, &pmeta, &pact, &pskip, &spos, &pr, &sstr, &pih, &pid, &ptop, &nsp, &ind };
                    try c.hip.launchOn(c.stream, c.k.w17.w19_dsa_indexer_splitkv_score, .{ @intCast(p.m), @intCast(nsp), 1 }, .{ 256, 1, 1 }, 0, &a1);
                    var a2 = [_]?*anyopaque{ &pscr, &phist, &ptk, &pmeta, &pact, &pskip, &spos, &pr, &sstr, &ptop, &nsp, &ind };
                    try c.hip.launchOn(c.stream, c.k.w17.w19_dsa_indexer_splitkv_topk, .{ @intCast(p.m), 1, 1 }, .{ 256, 1, 1 }, 0, &a2);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} S={d} H=8 D=128", .{ m, b.seq_u }) catch "";
            ext.printRow(.{ .name = "dsa_indexer_splitkv", .shape = sh, .us = us, .bytes = @as(f64, @floatFromInt(b.seq_u * 132 + m * b.seq_u * 4)), .flops = 2.0 * @as(f64, @floatFromInt(m * b.seq_u * 8 * 128)) });
        }
        if (ext.matchesFilter(opts, "sparse_mqa_splitkv")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pq = p.b.x_bf16; var pkc = p.b.kc; var pks = p.b.ks; var pvc = p.b.kc; var pvs = p.b.ks; var ptk = p.b.tk;
                    var nsp: i32 = if (p.m <= 1) 32 else if (p.m <= 4) 8 else 4;
                    var part_o = p.b.part;
                    var part_ml = std.mem.alignForward(u64, part_o + @as(usize, @intCast(p.m)) * 16 * @as(usize, @intCast(nsp)) * 256 * 4, 256);
                    var po = p.b.y_buf; var pmeta = p.b.meta; var pact = p.b.act; var pskip: u64 = 0; var spos: i32 = 0;
                    var pr = p.m; var pnh: i32 = 16; var phd: i32 = 256; var ptop: i32 = 2048; var psc: f32 = 1.0 / 16.0; var ind: i32 = 1;
                    var a1 = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptk, &part_o, &part_ml, &pmeta, &pact, &pskip, &spos, &pr, &pnh, &phd, &ptop, &nsp, &psc, &ind };
                    try c.hip.launchOn(c.stream, c.k.w17.w19_sparse_mqa_splitkv, .{ @intCast(p.m), 2, @intCast(nsp) }, .{ 256, 1, 1 }, 0, &a1);
                    var pqo: u64 = 0; var pqsc: u64 = 0;
                    var a2 = [_]?*anyopaque{ &part_o, &part_ml, &po, &pqo, &pqsc, &pmeta, &pact, &pskip, &pr, &pnh, &nsp, &ind };
                    try c.hip.launchOn(c.stream, c.k.w17.w19_sparse_mqa_reduce, .{ @intCast(p.m), 16, 1 }, .{ 256, 1, 1 }, 0, &a2);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} TK=2048 H=16 D=256", .{m}) catch "";
            ext.printRow(.{ .name = "sparse_mqa_splitkv", .shape = sh, .us = us, .bytes = @as(f64, @floatFromInt(m * 2048 * 520)), .flops = 4.0 * @as(f64, @floatFromInt(m * 16 * 2048 * 256)) });
        }
        if (ext.matchesFilter(opts, "dsa_indexer_topk_exact")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pq = p.b.x_bf16; var pw = p.b.gdp_g; var pkic = p.b.kic; var pkis = p.b.ks; var pscr = p.b.scores; var ptk = p.b.tk;
                    var pmeta = p.b.meta; var pact = p.b.act; var pskip: u64 = 0; var spos: i32 = 0; var pr = p.m;
                    var sstr: i32 = @intCast(p.b.seq_u); var pih: i32 = 8; var pid: i32 = 128; var ptop: i32 = 2048; var ind: i32 = 1;
                    var args = [_]?*anyopaque{ &pq, &pw, &pkic, &pkis, &pscr, &ptk, &pmeta, &pact, &pskip, &spos, &pr, &sstr, &pih, &pid, &ptop, &ind };
                    try c.hip.launchOn(c.stream, c.k.w17.dsa_indexer_topk_exact, .{ @intCast(p.m), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} S={d} H=8 D=128", .{ m, b.seq_u }) catch "";
            ext.printRow(.{ .name = "dsa_indexer_topk_exact", .shape = sh, .us = us, .bytes = @as(f64, @floatFromInt(b.seq_u * 132 + m * b.seq_u * 4)), .flops = 2.0 * @as(f64, @floatFromInt(m * b.seq_u * 8 * 128)) });
        }
        if (ext.matchesFilter(opts, "sparse_mqa_exact")) {
            const us = try ctx.timeFn(opts.warmup, opts.iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pq = p.b.x_bf16; var pkc = p.b.kc; var pks = p.b.ks; var pvc = p.b.kc; var pvs = p.b.ks; var ptk = p.b.tk;
                    var po = p.b.y_buf; var pmeta = p.b.meta; var pact = p.b.act; var pskip: u64 = 0; var spos: i32 = 0;
                    var pr = p.m; var pnh: i32 = 16; var phd: i32 = 256; var ptop: i32 = 2048; var psc: f32 = 1.0 / 16.0; var ind: i32 = 1;
                    var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptk, &po, &pmeta, &pact, &pskip, &spos, &pr, &pnh, &phd, &ptop, &psc, &ind };
                    try c.hip.launchOn(c.stream, c.k.w17.sparse_mqa_exact, .{ @intCast(p.m), 2, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m) });
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} TK=2048 H=16 D=256", .{m}) catch "";
            ext.printRow(.{ .name = "sparse_mqa_exact", .shape = sh, .us = us, .bytes = @as(f64, @floatFromInt(m * 2048 * 520)), .flops = 4.0 * @as(f64, @floatFromInt(m * 16 * 2048 * 256)) });
        }
    }
}

fn benchExl3Fp8(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    const P = struct { b: *const BenchBufs, m: i32, gy: u32 };
    for ([_]usize{ 4, 8, 32, 64, 4096 }) |m| {
        const iters = if (m >= 4096) @max(opts.iters / 2, 4) else opts.iters;
        const pairs: i32 = @intCast(m * b.topk_e);
        if (ext.matchesFilter(opts, "exl3_dense_fp8_wmma")) {
            const act_v = [1]i32{@intCast(@min(m, 32))};
            try ctx.hip.htod(b.act, std.mem.sliceAsBytes(&act_v));
            const us = try ctx.timeFn(opts.warmup, iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var pt = p.b.exl3_dense_t; var psvh = p.b.exl3_svh; var py = p.b.y_buf;
                    var sk: i64 = (6144 / 16) * 48; var snb: i64 = 8 * 48; var pyd: i32 = 1; var pr = p.m; var pn: i32 = 6144; var pk: i32 = 3072;
                    if (p.m <= 32) {
                        var ppart = p.b.part; var pdone = p.b.done; var pact = p.b.act; var psk: i32 = 1;
                        var args = [_]?*anyopaque{ &pxq, &pxsc, &pt, &sk, &snb, &psvh, &py, &ppart, &pdone, &pact, &pyd, &pr, &pn, &pk, &psk };
                        try c.hip.launchOn(c.stream, c.k.w18.exl3_dense_fp8_wmma_r32_k12_sk, .{ 6144 / 128, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                    } else if (p.m >= 256) {
                        var pw = p.b.exl3_w_scr;
                        var args = [_]?*anyopaque{ &pxq, &pxsc, &pw, &psvh, &py, &pyd, &pr, &pn, &pk };
                        try c.hip.launchOn(c.stream, c.k.w18.fp8_wmma_gemm_k12_epi, .{ 6144 / 128, @intCast(@divTrunc(p.m + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &args);
                    } else {
                        var args = [_]?*anyopaque{ &pxq, &pxsc, &pt, &sk, &snb, &psvh, &py, &pyd, &pr, &pn, &pk };
                        try c.hip.launchOn(c.stream, c.k.w18.exl3_dense_fp8_wmma_k12, .{ 6144 / 128, @intCast(@divTrunc(p.m + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &args);
                    }
                }
            }.go, P{ .b = b, .m = @intCast(m), .gy = 0 });
            var sbuf: [32]u8 = undefined;
            ext.printRow(.{ .name = "exl3_dense_fp8_wmma", .shape = std.fmt.bufPrint(&sbuf, "M={d} N=6144 K=3072", .{m}) catch "", .us = us, .bytes = calcDenseBytes(m, 6144, 3072, if (m >= 256) 1.0 else 0.75, 1.0, 2.0), .flops = 2.0 * @as(f64, @floatFromInt(m)) * 6144.0 * 3072.0 });
        }
        try ext.prepareMoeBuckets(ctx, b, b.exl3_w1_p, pairs);
        if (ext.matchesFilter(opts, "exl3_moe_w1_fp8_wmma")) {
            const gy: u32 = if (m <= 32) @intCast(@min(pairs, 256)) else @intCast(@min(@divTrunc(pairs, 128) + 256, 1536));
            const us = try ctx.timeFn(opts.warmup, iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var pptrs = p.b.exl3_w1_p; var psvh = p.b.exl3_svh; var psuh2 = p.b.exl3_svh;
                    var pnact = p.b.nact; var poff = p.b.eoff; var pcnt = p.b.ecnt; var poq = p.b.y_buf; var posc = p.b.part;
                    var pn: i32 = 1536; var pk: i32 = 1024; var sc: f32 = 7.0; var inv: f32 = 1.0 / 7.0;
                    var p4 = if (p.m <= 32) p.b.active else p.b.active + 2560 * 4;
                    var args = [_]?*anyopaque{ &pxq, &pxsc, &pptrs, &psvh, &psuh2, &p4, &pnact, &poff, &pcnt, &poq, &posc, &pn, &pk, &sc, &inv };
                    try c.hip.launchOn(c.stream, if (p.m <= 32) c.k.w18.exl3_moe_w1_fp8_m32_k6 else c.k.w18.exl3_moe_w1_fp8_fused_k6, .{ 1536 / 128, p.gy, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }.go, P{ .b = b, .m = @intCast(m), .gy = gy });
            var sbuf: [32]u8 = undefined;
            ext.printRow(.{ .name = "exl3_moe_w1_fp8_wmma", .shape = std.fmt.bufPrint(&sbuf, "M={d} H=1536 L=1024", .{m}) catch "", .us = us, .bytes = calcMoeBytes(m, 6, b.local_e, 1536, 1024, 0.375, 1.0, 1.03125), .flops = 2.0 * @as(f64, @floatFromInt(m * 6)) * 1536.0 * 1024.0 });
        }
        if (ext.matchesFilter(opts, "exl3_moe_w2_fp8_wmma")) {
            const gy: u32 = if (m <= 32) @intCast(@min(pairs, 256)) else @intCast(@min(@divTrunc(pairs, 64) + 256, 1536));
            const us = try ctx.timeFn(opts.warmup, iters, struct {
                fn go(c: *BenchCtx, p: P) !void {
                    var pxq = p.b.x_i8; var pxsc = p.b.x_sc; var pptrs = p.b.exl3_w2_p; var psvh = p.b.exl3_svh; var pwts = p.b.top_wts;
                    var pnact = p.b.nact; var poff = p.b.eoff; var pcnt = p.b.ecnt; var psp = p.b.spairs; var ppart = p.b.part; var pn: i32 = 1024; var pk: i32 = 1536;
                    if (p.m <= 32) {
                        var pact = p.b.active; var psk: i32 = if (p.m <= 4) 4 else if (p.m <= 8) 2 else 1;
                        var args = [_]?*anyopaque{ &pxq, &pxsc, &pptrs, &psvh, &pwts, &pact, &pnact, &poff, &pcnt, &psp, &ppart, &pn, &pk, &psk };
                        try c.hip.launchOn(c.stream, c.k.w18.exl3_moe_w2_fp8_m32_k7, .{ 1024 / 128, p.gy, @intCast(psk) }, .{ 256, 1, 1 }, 0, &args);
                    } else {
                        var ptd = p.b.active + 512 * 4;
                        var args = [_]?*anyopaque{ &pxq, &pxsc, &pptrs, &psvh, &ptd, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pn, &pk };
                        try c.hip.launchOn(c.stream, c.k.w18.exl3_moe_w2_fp8_blk_k7, .{ 1024 / 128, p.gy, 1 }, .{ 256, 1, 1 }, 0, &args);
                    }
                }
            }.go, P{ .b = b, .m = @intCast(m), .gy = gy });
            var sbuf: [32]u8 = undefined;
            ext.printRow(.{ .name = "exl3_moe_w2_fp8_wmma", .shape = std.fmt.bufPrint(&sbuf, "M={d} L=1024 H=1536", .{m}) catch "", .us = us, .bytes = calcMoeBytes(m, 6, b.local_e, 1024, 1536, 0.4375, 1.03125, 4.0), .flops = 2.0 * @as(f64, @floatFromInt(m * 6)) * 1024.0 * 1536.0 });
        }
    }
}

test "roofline byte/FLOP math matches R9700 (640/1280 GB/s, 768/1536 TFLOPS) ceilings" {
    const lm_row: RooflineRow = .{ .name = "lm_head_i8w32_wmma", .shape = "M=8 V=131072 K=3072", .us = 800.0, .bytes = calcDenseBytes(8, 131_072, 3072, 1.0625, 1.125, 4.0), .flops = 2.0 * 8.0 * 131_072.0 * 3072.0 };
    try std.testing.expect(lm_row.gbsRank() > 530.0 and lm_row.gbsRank() < 550.0 and lm_row.pctBwRank() > 80.0 and lm_row.pctBwTp2() > 80.0);
    const exl3_prefill: RooflineRow = .{ .name = "exl3_dense_fp8_wmma", .shape = "M=4096 N=6144 K=3072", .us = 300.0, .bytes = calcDenseBytes(4096, 6144, 3072, 1.0, 1.0, 2.0), .flops = 2.0 * 4096.0 * 6144.0 * 3072.0 };
    try std.testing.expect(exl3_prefill.tflopsRank() > 510.0 and exl3_prefill.tflopsRank() < 520.0 and exl3_prefill.pctTflopsRank() > 65.0 and exl3_prefill.pctTflopsTp2() > 65.0);
    const gdp_b = calcGdpBytes(4, 20, true);
    const moe_b = calcMoeBytes(4096, 6, 128, 1536, 1024, 0.53125, 1.03125, 1.03125);
    const q2_moe_b = calcMoeBytes(1, 6, 128, 1536, 1024, 0.28125, 2.0, 2.0);
    try std.testing.expect(gdp_b > 4.0e6 and gdp_b < 4.15e6 and moe_b > 150.0e6 and moe_b < 200.0e6 and q2_moe_b > 2.6e6 and q2_moe_b < 2.75e6);
}
