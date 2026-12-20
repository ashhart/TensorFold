//! Shared HIP event timing context, synthetic NemoChonk-Nano buffers, roofline math, and P2P bench helper.
const std = @import("std");
const hip_api = @import("hip_api.zig");
const hip_kernels = @import("hip_kernels.zig");
pub const Hip = hip_api.Hip;
pub const HipStream = hip_api.HipStream;
pub const HipEvent = hip_api.HipEvent;
pub const HipKernels = hip_kernels.HipKernels;

pub const r9700_bw_rank_gbs: f64 = 640.0;
pub const r9700_bw_tp2_gbs: f64 = 1280.0;
pub const r9700_fp8_rank_tflops: f64 = 768.0;
pub const r9700_fp8_tp2_tflops: f64 = 1536.0;

pub const BenchOpts = struct {
    kernels_dir: []const u8 = "zig/kernels/hip/mistral5/build",
    filter: []const u8 = "",
    warmup: usize = 5,
    iters: usize = 20,
    seq_len: i32 = 4096,
    tp: usize = 2,
};

pub const RooflineRow = struct {
    name: []const u8,
    shape: []const u8,
    us: f64,
    bytes: f64,
    flops: f64,
    tp_scale: f64 = 2.0,

    pub fn gbsRank(self: RooflineRow) f64 {
        return if (self.us > 0.0) (self.bytes / (self.us * 1e-6)) / 1e9 else 0.0;
    }
    pub fn tflopsRank(self: RooflineRow) f64 {
        return if (self.us > 0.0) (self.flops / (self.us * 1e-6)) / 1e12 else 0.0;
    }
    pub fn pctBwRank(self: RooflineRow) f64 {
        return (self.gbsRank() / r9700_bw_rank_gbs) * 100.0;
    }
    pub fn pctBwTp2(self: RooflineRow) f64 {
        return ((self.gbsRank() * self.tp_scale) / r9700_bw_tp2_gbs) * 100.0;
    }
    pub fn pctTflopsRank(self: RooflineRow) f64 {
        return (self.tflopsRank() / r9700_fp8_rank_tflops) * 100.0;
    }
    pub fn pctTflopsTp2(self: RooflineRow) f64 {
        return ((self.tflopsRank() * self.tp_scale) / r9700_fp8_tp2_tflops) * 100.0;
    }
};

pub fn calcDenseBytes(m: usize, n: usize, k: usize, w_bpe: f64, x_bpe: f64, y_bpe: f64) f64 {
    return @as(f64, @floatFromInt(n * k)) * w_bpe +
        @as(f64, @floatFromInt(m * k)) * x_bpe +
        @as(f64, @floatFromInt(m * n)) * y_bpe;
}

pub fn calcMoeBytes(m: usize, topk: usize, local_e: usize, n: usize, k: usize, w_bpe: f64, x_bpe: f64, y_bpe: f64) f64 {
    const pairs = m * topk;
    const active_e = @min(pairs, local_e);
    return @as(f64, @floatFromInt(active_e * n * k)) * w_bpe +
        @as(f64, @floatFromInt(pairs * k)) * x_bpe +
        @as(f64, @floatFromInt(pairs * n)) * y_bpe;
}

pub fn calcGdpBytes(m: usize, nh: usize, with_snaps: bool) f64 {
    const s_b: f64 = @floatFromInt(nh * 128 * 64 * 4);
    const mult: f64 = if (with_snaps) (2.0 + @as(f64, @floatFromInt(m))) else 2.0;
    return s_b * mult + @as(f64, @floatFromInt(m * nh * (704 + 128) * 2));
}

pub fn matchesFilter(opts: BenchOpts, name: []const u8) bool {
    return opts.filter.len == 0 or std.mem.indexOf(u8, name, opts.filter) != null;
}

pub fn printHeader() void {
    std.debug.print(
        "\n{s:<32} | {s:<24} | {s:>8} | {s:>26} | {s:>27}\n",
        .{ "kernel_name", "shape", "us", "eff GB/s (%640 / %1280)", "eff TFLOPS (%768 / %1536)" },
    );
    std.debug.print("{s:-<129}\n", .{""});
}

pub fn printRow(r: RooflineRow) void {
    std.debug.print(
        "{s:<32} | {s:<24} | {d:>8.1} | {d:>6.1} ({d:>4.1}% / {d:>4.1}%)   | {d:>6.2} ({d:>4.1}% / {d:>4.1}%)\n",
        .{ r.name, r.shape, r.us, r.gbsRank(), r.pctBwRank(), r.pctBwTp2(), r.tflopsRank(), r.pctTflopsRank(), r.pctTflopsTp2() },
    );
}

pub const BenchCtx = struct {
    hip: Hip,
    k: HipKernels,
    stream: HipStream,
    ev0: HipEvent,
    ev1: HipEvent,
    allocs: std.ArrayList(u64) = .empty,
    a: std.mem.Allocator,

    pub fn allocZero(self: *BenchCtx, bytes: usize) !u64 {
        const p = try self.hip.alloc(bytes);
        try self.allocs.append(self.a, p);
        try self.hip.zero(p, bytes);
        return p;
    }

    pub fn deinit(self: *BenchCtx) void {
        self.hip.setDevice(0) catch {};
        for (self.allocs.items) |p| self.hip.free(p);
        self.allocs.deinit(self.a);
        self.hip.destroyEvent(self.ev1);
        self.hip.destroyEvent(self.ev0);
        self.hip.destroyStream(self.stream);
        self.k.unload(&self.hip);
        self.hip.deinit();
    }

    pub fn timeFn(self: *BenchCtx, warmup: usize, iters: usize, comptime launch_fn: anytype, ctx_arg: anytype) !f64 {
        for (0..warmup) |_| try launch_fn(self, ctx_arg);
        try self.hip.syncStream(self.stream);
        try self.hip.recordEvent(self.ev0, self.stream);
        for (0..iters) |_| try launch_fn(self, ctx_arg);
        try self.hip.recordEvent(self.ev1, self.stream);
        try self.hip.syncStream(self.stream);
        const ms = try self.hip.eventElapsedMs(self.ev0, self.ev1);
        return (@as(f64, ms) * 1000.0) / @as(f64, @floatFromInt(iters));
    }
};

pub const BenchBufs = struct {
    max_m: usize = 4096,
    dim: usize = 3072,
    dense_n: usize = 6144,
    vocab_sh: usize = 131_072,
    draft_v: usize = 24_576,
    hidden_e: usize = 1536,
    latent: usize = 1024,
    topk_e: usize = 6,
    local_e: usize = 128,
    total_e: usize = 256,
    nh_gdp: usize = 20,
    seq_u: usize = 4096,
    x_bf16: u64 = 0,
    x_i8: u64 = 0,
    x_sc: u64 = 0,
    y_buf: u64 = 0,
    w_i8: u64 = 0,
    w_i8_sc: u64 = 0,
    w_q2_c: u64 = 0,
    w_q2_s: u64 = 0,
    part: u64 = 0,
    done: u64 = 0,
    act: u64 = 0,
    meta: u64 = 0,
    w1_mxfp4_c: u64 = 0,
    w1_mxfp4_s: u64 = 0,
    w2_mxfp4_c: u64 = 0,
    w2_mxfp4_s: u64 = 0,
    w1c_ptrs: u64 = 0,
    w1s_ptrs: u64 = 0,
    w2c_ptrs: u64 = 0,
    w2s_ptrs: u64 = 0,
    q2_w1c_p: u64 = 0,
    q2_w1s_p: u64 = 0,
    q2_w2c_p: u64 = 0,
    q2_w2s_p: u64 = 0,
    exl3_dense_t: u64 = 0,
    exl3_w_scr: u64 = 0,
    exl3_svh: u64 = 0,
    exl3_w1_p: u64 = 0,
    exl3_w2_p: u64 = 0,
    emap: u64 = 0,
    top_ids: u64 = 0,
    top_wts: u64 = 0,
    ecnt: u64 = 0,
    eoff: u64 = 0,
    spairs: u64 = 0,
    active: u64 = 0,
    nact: u64 = 0,
    gdp_s: u64 = 0,
    gdp_snaps: u64 = 0,
    gdp_st: u64 = 0,
    gdp_w: u64 = 0,
    gdp_g: u64 = 0,
    kc: u64 = 0,
    ks: u64 = 0,
    kic: u64 = 0,
    scores: u64 = 0,
    tk: u64 = 0,

    pub fn init(ctx: *BenchCtx, a: std.mem.Allocator, seq_len: i32) !BenchBufs {
        var b: BenchBufs = .{ .seq_u = @intCast(@max(seq_len, 256)) };
        const max_pairs = b.max_m * b.topk_e;
        const y_bytes = @max(16 * b.vocab_sh * 4, b.max_m * b.dense_n * 4);
        b.x_bf16 = try ctx.allocZero(b.max_m * b.dense_n * 2);
        b.x_i8 = try ctx.allocZero(max_pairs * b.hidden_e);
        b.x_sc = try ctx.allocZero(max_pairs * (b.hidden_e / 32) * 4);
        b.y_buf = try ctx.allocZero(y_bytes);
        b.w_i8 = try ctx.allocZero(b.vocab_sh * b.dim);
        b.w_i8_sc = try ctx.allocZero(b.vocab_sh * (b.dim / 32) * 2);
        b.w_q2_c = try ctx.allocZero(b.draft_v * (b.dim / 4));
        b.w_q2_s = try ctx.allocZero(b.draft_v * (b.dim / 32) * 4);
        b.part = try ctx.allocZero(max_pairs * b.latent * 4);
        b.done = try ctx.allocZero(1024 * 4);
        b.act = try ctx.allocZero(64);
        b.meta = try ctx.allocZero(64);

        b.w1_mxfp4_c = try ctx.allocZero(b.local_e * b.hidden_e * (b.latent / 2));
        b.w1_mxfp4_s = try ctx.allocZero(b.local_e * b.hidden_e * (b.latent / 32));
        b.w2_mxfp4_c = try ctx.allocZero(b.local_e * b.latent * (b.hidden_e / 2));
        b.w2_mxfp4_s = try ctx.allocZero(b.local_e * b.latent * (b.hidden_e / 32));
        const w1_q2_c = try ctx.allocZero(b.local_e * b.hidden_e * (b.latent / 4));
        const w1_q2_s = try ctx.allocZero(b.local_e * b.hidden_e * (b.latent / 32));
        const w2_q2_c = try ctx.allocZero(b.local_e * b.latent * (b.hidden_e / 4));
        const w2_q2_s = try ctx.allocZero(b.local_e * b.latent * (b.hidden_e / 32));
        b.exl3_dense_t = try ctx.allocZero((b.dense_n / 16) * (b.dim / 16) * 48 * 4);
        b.exl3_w_scr = try ctx.allocZero(b.dense_n * b.dim + 65536);
        b.exl3_svh = try ctx.allocZero(b.total_e * b.hidden_e * 2);
        const exl3_w1_t = try ctx.allocZero(b.local_e * (b.hidden_e / 16) * (b.latent / 16) * 24 * 4);
        const exl3_w2_t = try ctx.allocZero(b.local_e * (b.latent / 16) * (b.hidden_e / 16) * 28 * 4);

        b.w1c_ptrs = try uploadExpertPtrs(ctx, b.total_e, b.local_e, b.w1_mxfp4_c, b.hidden_e * (b.latent / 2));
        b.w1s_ptrs = try uploadExpertPtrs(ctx, b.total_e, b.local_e, b.w1_mxfp4_s, b.hidden_e * (b.latent / 32));
        b.w2c_ptrs = try uploadExpertPtrs(ctx, b.total_e, b.local_e, b.w2_mxfp4_c, b.latent * (b.hidden_e / 2));
        b.w2s_ptrs = try uploadExpertPtrs(ctx, b.total_e, b.local_e, b.w2_mxfp4_s, b.latent * (b.hidden_e / 32));
        b.q2_w1c_p = try uploadExpertPtrs(ctx, b.total_e, b.local_e, w1_q2_c, b.hidden_e * (b.latent / 4));
        b.q2_w1s_p = try uploadExpertPtrs(ctx, b.total_e, b.local_e, w1_q2_s, b.hidden_e * (b.latent / 32));
        b.q2_w2c_p = try uploadExpertPtrs(ctx, b.total_e, b.local_e, w2_q2_c, b.latent * (b.hidden_e / 4));
        b.q2_w2s_p = try uploadExpertPtrs(ctx, b.total_e, b.local_e, w2_q2_s, b.latent * (b.hidden_e / 32));
        b.exl3_w1_p = try uploadExpertPtrs(ctx, b.total_e, b.local_e, exl3_w1_t, (b.hidden_e / 16) * (b.latent / 16) * 24 * 4);
        b.exl3_w2_p = try uploadExpertPtrs(ctx, b.total_e, b.local_e, exl3_w2_t, (b.latent / 16) * (b.hidden_e / 16) * 28 * 4);

        b.emap = try ctx.allocZero(b.total_e * 4);
        var hmap: [256]i32 = undefined;
        for (0..256) |e| hmap[e] = if (e < b.local_e) @intCast(e) else -1;
        try ctx.hip.htod(b.emap, std.mem.sliceAsBytes(&hmap));

        b.top_ids = try ctx.allocZero(max_pairs * 4);
        b.top_wts = try ctx.allocZero(max_pairs * 4);
        b.ecnt = try ctx.allocZero(b.total_e * 4);
        b.eoff = try ctx.allocZero(b.total_e * 4);
        b.spairs = try ctx.allocZero(max_pairs * 4);
        b.active = try ctx.allocZero(8192 * 4);
        b.nact = try ctx.allocZero(16);
        const hids = try a.alloc(i32, max_pairs);
        defer a.free(hids);
        const hwts = try a.alloc(f32, max_pairs);
        defer a.free(hwts);
        for (0..max_pairs) |p| {
            hids[p] = @intCast(p % b.local_e);
            hwts[p] = 1.0 / 6.0;
        }
        try ctx.hip.htod(b.top_ids, std.mem.sliceAsBytes(hids));
        try ctx.hip.htod(b.top_wts, std.mem.sliceAsBytes(hwts));

        b.gdp_s = try ctx.allocZero(b.nh_gdp * 128 * 64 * 4);
        b.gdp_snaps = try ctx.allocZero(8 * b.nh_gdp * 128 * 64 * 4);
        b.gdp_st = try ctx.allocZero(b.nh_gdp * 384 * 3 * 2);
        b.gdp_w = try ctx.allocZero(b.nh_gdp * 384 * 4 * 2);
        b.gdp_g = try ctx.allocZero(8 * b.nh_gdp * 4);
        b.kc = try ctx.allocZero(b.seq_u * 256);
        b.ks = try ctx.allocZero(b.seq_u * 4);
        b.kic = try ctx.allocZero(b.seq_u * 128);
        b.scores = try ctx.allocZero(8 * b.seq_u * 4);
        b.tk = try ctx.allocZero(8 * 2048 * 4);
        var htk: [8 * 2048]i32 = undefined;
        for (0..8) |r| for (0..2048) |j| { htk[r * 2048 + j] = @intCast(j % b.seq_u); };
        try ctx.hip.htod(b.tk, std.mem.sliceAsBytes(&htk));
        const meta = [4]i32{ 0, @intCast(b.seq_u - 8), @intCast(b.seq_u), 0 };
        try ctx.hip.htod(b.meta, std.mem.sliceAsBytes(&meta));
        return b;
    }
};

pub fn uploadExpertPtrs(ctx: *BenchCtx, total_e: usize, local_e: usize, base: u64, stride: usize) !u64 {
    const dev = try ctx.allocZero(total_e * 8);
    const host = try ctx.a.alloc(u64, total_e);
    defer ctx.a.free(host);
    for (0..total_e) |e| host[e] = if (e < local_e) (base + e * stride) else 0;
    try ctx.hip.htod(dev, std.mem.sliceAsBytes(host));
    return dev;
}

pub fn prepareMoeBuckets(ctx: *BenchCtx, b: *const BenchBufs, ptrs: u64, pairs: i32) !void {
    var pids = b.top_ids; var pptrs = ptrs; var pcnt = b.ecnt; var poff = b.eoff;
    var psp = b.spairs; var pact = b.active; var pnact = b.nact; var ptot = pairs; var pe: i32 = @intCast(b.total_e);
    var b_args = [_]?*anyopaque{ &pids, &pptrs, &pcnt, &poff, &psp, &pact, &pnact, &ptot, &pe };
    try ctx.hip.launchOn(ctx.stream, ctx.k.w14.moe_bucket_sort_512, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &b_args);
    var ptd = b.active + 512 * 4; var pmax: i32 = 2048;
    var t_args = [_]?*anyopaque{ &pact, &pcnt, &pnact, &ptd, &pmax };
    try ctx.hip.launchOn(ctx.stream, ctx.k.w14.moe_build_tiles_64, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &t_args);
    try ctx.hip.syncStream(ctx.stream);
}

pub fn benchP2pArWres(io: std.Io, a: std.mem.Allocator, ctx: *BenchCtx, opts: BenchOpts) !void {
    if (!(ctx.hip.tryEnablePeer(0, 1) and ctx.hip.tryEnablePeer(1, 0))) return;
    try ctx.hip.setDevice(1);
    var k1 = try HipKernels.loadFromDir(io, a, &ctx.hip, opts.kernels_dir);
    defer { ctx.hip.setDevice(1) catch {}; k1.unload(&ctx.hip); }
    const s1 = try ctx.hip.createStream();
    defer ctx.hip.destroyStream(s1);
    const sz: usize = 32 * 3072 * 2;
    const st_sz: usize = 32 * 4 * 3072 * 4;
    var b0: [9]u64 = undefined;
    var b1: [9]u64 = undefined;
    try ctx.hip.setDevice(0);
    b0[0] = try ctx.allocZero(sz); b0[1] = try ctx.allocZero(sz); b0[2] = try ctx.allocZero(4096);
    b0[3] = try ctx.allocZero(4096); b0[4] = try ctx.allocZero(st_sz); b0[5] = try ctx.allocZero(3072 * 2); b0[6] = try ctx.allocZero(sz);
    b0[7] = try ctx.allocZero(32 * 3072); b0[8] = try ctx.allocZero(32 * 96 * 4);
    try ctx.hip.setDevice(1);
    b1[0] = try ctx.hip.alloc(sz); b1[1] = try ctx.hip.alloc(sz); b1[2] = try ctx.hip.alloc(4096);
    b1[3] = try ctx.hip.alloc(4096); b1[4] = try ctx.hip.alloc(st_sz); b1[5] = try ctx.hip.alloc(3072 * 2); b1[6] = try ctx.hip.alloc(sz);
    b1[7] = try ctx.hip.alloc(32 * 3072); b1[8] = try ctx.hip.alloc(32 * 96 * 4);
    defer {
        ctx.hip.setDevice(1) catch {};
        for (b1) |p| ctx.hip.free(p);
        ctx.hip.setDevice(0) catch {};
    }
    try ctx.hip.zero(b1[0], sz); try ctx.hip.zero(b1[1], sz); try ctx.hip.zero(b1[2], 4096);
    try ctx.hip.zero(b1[3], 4096); try ctx.hip.zero(b1[4], st_sz); try ctx.hip.zero(b1[5], 3072 * 2); try ctx.hip.zero(b1[6], sz);
    try ctx.hip.zero(b1[7], 32 * 3072); try ctx.hip.zero(b1[8], 32 * 96 * 4);
    try ctx.hip.syncStream(null);
    try ctx.hip.setDevice(0);
    try ctx.hip.syncStream(null);

    if (matchesFilter(opts, "p2p_ar_wres_m8")) {
        for ([_]usize{ 1, 4, 8 }) |m| {
            const launch_pair = struct {
                fn go(h: *const Hip, fn0: hip_api.HipFunction, fn1: hip_api.HipFunction, st0: HipStream, st1: HipStream, r0: [9]u64, r1: [9]u64, rows: i32) !void {
                    var pnull: u64 = 0; var pr = rows; var pnres: i32 = 4; var pd: i32 = 3072; var mf: f32 = 0.0; var eps: f32 = 1e-5;
                    try h.setDevice(0);
                    var a0_b = r0[0]; var a0_rb = r1[1]; var a0_li = r0[1]; var a0_rf = r1[2]; var a0_lf = r0[2]; var a0_sq = r0[3]; var a0_st = r0[4]; var a0_w = r0[5]; var a0_o = r0[6];
                    var a0 = [_]?*anyopaque{ &a0_b, &a0_rb, &a0_li, &a0_rf, &a0_lf, &a0_sq, &a0_st, &a0_w, &a0_w, &a0_w, &a0_w, &a0_o, &pnull, &pr, &pnres, &pd, &mf, &eps };
                    try h.launchOn(st0, fn0, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &a0);
                    try h.setDevice(1);
                    var a1_b = r1[0]; var a1_rb = r0[1]; var a1_li = r1[1]; var a1_rf = r0[2]; var a1_lf = r1[2]; var a1_sq = r1[3]; var a1_st = r1[4]; var a1_w = r1[5]; var a1_o = r1[6];
                    var a1 = [_]?*anyopaque{ &a1_b, &a1_rb, &a1_li, &a1_rf, &a1_lf, &a1_sq, &a1_st, &a1_w, &a1_w, &a1_w, &a1_w, &a1_o, &pnull, &pr, &pnres, &pd, &mf, &eps };
                    try h.launchOn(st1, fn1, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &a1);
                }
            }.go;
            for (0..opts.warmup) |_| try launch_pair(&ctx.hip, ctx.k.w15.p2p_ar_wres_m8, k1.w15.p2p_ar_wres_m8, ctx.stream, s1, b0, b1, @intCast(m));
            try ctx.hip.setDevice(0); try ctx.hip.syncStream(ctx.stream);
            try ctx.hip.setDevice(1); try ctx.hip.syncStream(s1);
            try ctx.hip.setDevice(0); try ctx.hip.recordEvent(ctx.ev0, ctx.stream);
            for (0..opts.iters) |_| try launch_pair(&ctx.hip, ctx.k.w15.p2p_ar_wres_m8, k1.w15.p2p_ar_wres_m8, ctx.stream, s1, b0, b1, @intCast(m));
            try ctx.hip.setDevice(0); try ctx.hip.recordEvent(ctx.ev1, ctx.stream);
            try ctx.hip.syncStream(ctx.stream);
            try ctx.hip.setDevice(1); try ctx.hip.syncStream(s1);
            try ctx.hip.setDevice(0);
            const ms = try ctx.hip.eventElapsedMs(ctx.ev0, ctx.ev1);
            const us = (@as(f64, ms) * 1000.0) / @as(f64, @floatFromInt(opts.iters));
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} D=3072 R=4 TP2", .{m}) catch "";
            const payload: f64 = @floatFromInt(m * 3072 * (2 + 2 + 4 * 8));
            printRow(.{ .name = "p2p_ar_wres_m8", .shape = sh, .us = us, .bytes = payload, .flops = @floatFromInt(m * 3072 * 12) });
        }
    }
    if (matchesFilter(opts, "p2p_fp8_ar_wres_w25")) {
        for ([_]usize{ 1, 4, 8, 16, 32 }) |m| {
            const launch_w25 = struct {
                fn go(h: *const Hip, fn0: hip_api.HipFunction, fn1: hip_api.HipFunction, st0: HipStream, st1: HipStream, r0: [9]u64, r1: [9]u64, rows: i32) !void {
                    var pnull: u64 = 0; var pqm: i32 = 2; var pr = rows; var pnres: i32 = 4; var pd: i32 = 3072; var mf: f32 = 0.0; var eps: f32 = 1e-5;
                    const gx: u32 = @intCast(rows);
                    try h.setDevice(0);
                    var a0_b = r0[0]; var a0_rb = r1[1]; var a0_li = r0[1]; var a0_rf = r1[2]; var a0_lf = r0[2]; var a0_sq = r0[3]; var a0_st = r0[4]; var a0_w = r0[5]; var a0_o = r0[6]; var a0_q = r0[7]; var a0_qs = r0[8];
                    var a0 = [_]?*anyopaque{ &a0_b, &a0_rb, &a0_li, &a0_rf, &a0_lf, &a0_sq, &a0_st, &a0_w, &a0_w, &a0_w, &a0_w, &a0_o, &a0_q, &a0_qs, &pqm, &pnull, &pnull, &pr, &pnres, &pd, &mf, &eps };
                    try h.launchOn(st0, fn0, .{ gx, 1, 1 }, .{ 192, 1, 1 }, 0, &a0);
                    try h.setDevice(1);
                    var a1_b = r1[0]; var a1_rb = r0[1]; var a1_li = r1[1]; var a1_rf = r0[2]; var a1_lf = r1[2]; var a1_sq = r1[3]; var a1_st = r1[4]; var a1_w = r1[5]; var a1_o = r1[6]; var a1_q = r1[7]; var a1_qs = r1[8];
                    var a1 = [_]?*anyopaque{ &a1_b, &a1_rb, &a1_li, &a1_rf, &a1_lf, &a1_sq, &a1_st, &a1_w, &a1_w, &a1_w, &a1_w, &a1_o, &a1_q, &a1_qs, &pqm, &pnull, &pnull, &pr, &pnres, &pd, &mf, &eps };
                    try h.launchOn(st1, fn1, .{ gx, 1, 1 }, .{ 192, 1, 1 }, 0, &a1);
                }
            }.go;
            for (0..opts.warmup) |_| try launch_w25(&ctx.hip, ctx.k.w16.w25_p2p_fp8_ar_wres_quant, k1.w16.w25_p2p_fp8_ar_wres_quant, ctx.stream, s1, b0, b1, @intCast(m));
            try ctx.hip.setDevice(0); try ctx.hip.syncStream(ctx.stream);
            try ctx.hip.setDevice(1); try ctx.hip.syncStream(s1);
            try ctx.hip.setDevice(0); try ctx.hip.recordEvent(ctx.ev0, ctx.stream);
            for (0..opts.iters) |_| try launch_w25(&ctx.hip, ctx.k.w16.w25_p2p_fp8_ar_wres_quant, k1.w16.w25_p2p_fp8_ar_wres_quant, ctx.stream, s1, b0, b1, @intCast(m));
            try ctx.hip.setDevice(0); try ctx.hip.recordEvent(ctx.ev1, ctx.stream);
            try ctx.hip.syncStream(ctx.stream);
            try ctx.hip.setDevice(1); try ctx.hip.syncStream(s1);
            try ctx.hip.setDevice(0);
            const ms = try ctx.hip.eventElapsedMs(ctx.ev0, ctx.ev1);
            const us = (@as(f64, ms) * 1000.0) / @as(f64, @floatFromInt(opts.iters));
            var sbuf: [32]u8 = undefined;
            const sh = std.fmt.bufPrint(&sbuf, "M={d} D=3072 R=4 TP2", .{m}) catch "";
            const payload: f64 = @floatFromInt(m * 3072 * (2 + 1 + 4 * 8 + 1));
            printRow(.{ .name = "p2p_fp8_ar_wres_w25", .shape = sh, .us = us, .bytes = payload, .flops = @floatFromInt(m * 3072 * 16) });
        }
    }
    if (matchesFilter(opts, "p2p_fp8_ar_wres")) {
        const pm: usize = 4096;
        const psz: usize = pm * 3072 * 2;
        const rsz: usize = pm * 3072 + pm * 4 + 256;
        const pst_sz: usize = pm * 4 * 3072 * 4;
        var p0: [4]u64 = undefined; var p1: [4]u64 = undefined;
        try ctx.hip.setDevice(0);
        p0[0] = try ctx.allocZero(psz); p0[1] = try ctx.allocZero(rsz); p0[2] = try ctx.allocZero(pst_sz); p0[3] = try ctx.allocZero(psz);
        try ctx.hip.setDevice(1);
        p1[0] = try ctx.hip.alloc(psz); p1[1] = try ctx.hip.alloc(rsz); p1[2] = try ctx.hip.alloc(pst_sz); p1[3] = try ctx.hip.alloc(psz);
        defer {
            ctx.hip.setDevice(1) catch {};
            for (p1) |q| ctx.hip.free(q);
            ctx.hip.setDevice(0) catch {};
        }
        try ctx.hip.zero(p1[0], psz); try ctx.hip.zero(p1[1], rsz); try ctx.hip.zero(p1[2], pst_sz); try ctx.hip.zero(p1[3], psz);
        try ctx.hip.syncStream(null);
        try ctx.hip.setDevice(0);
        try ctx.hip.syncStream(null);
        const goFp8 = struct {
            fn go(h: *const Hip, f0: hip_api.HipFunction, f1: hip_api.HipFunction, st0: HipStream, st1: HipStream, r0: [9]u64, r1: [9]u64, q0: [4]u64, q1: [4]u64) !void {
                var pr: i32 = 4096; var pnres: i32 = 4; var pd: i32 = 3072; var mf: f32 = 0.0; var eps: f32 = 1e-5;
                try h.setDevice(0);
                var b_0 = q0[0]; var peer_0 = q1[1]; var loc_0 = q0[1]; var rf_0 = r1[2] + 288 * 4; var lf_0 = r0[2] + 288 * 4; var sq_0 = r0[3] + 288 * 4; var st_0 = q0[2]; var w_0 = r0[5]; var o_0 = q0[3];
                var a0 = [_]?*anyopaque{ &b_0, &peer_0, &loc_0, &rf_0, &lf_0, &sq_0, &st_0, &w_0, &w_0, &w_0, &w_0, &o_0, &pr, &pnres, &pd, &mf, &eps };
                try h.launchOn(st0, f0, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, &a0);
                try h.setDevice(1);
                var b_1 = q1[0]; var peer_1 = q0[1]; var loc_1 = q1[1]; var rf_1 = r0[2] + 288 * 4; var lf_1 = r1[2] + 288 * 4; var sq_1 = r1[3] + 288 * 4; var st_1 = q1[2]; var w_1 = r1[5]; var o_1 = q1[3];
                var a1 = [_]?*anyopaque{ &b_1, &peer_1, &loc_1, &rf_1, &lf_1, &sq_1, &st_1, &w_1, &w_1, &w_1, &w_1, &o_1, &pr, &pnres, &pd, &mf, &eps };
                try h.launchOn(st1, f1, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, &a1);
            }
        }.go;
        const piters = @max(opts.iters / 2, 4);
        for (0..opts.warmup) |_| try goFp8(&ctx.hip, ctx.k.w15.p2p_fp8_ar_wres, k1.w15.p2p_fp8_ar_wres, ctx.stream, s1, b0, b1, p0, p1);
        try ctx.hip.setDevice(0); try ctx.hip.syncStream(ctx.stream);
        try ctx.hip.setDevice(1); try ctx.hip.syncStream(s1);
        try ctx.hip.setDevice(0); try ctx.hip.recordEvent(ctx.ev0, ctx.stream);
        for (0..piters) |_| try goFp8(&ctx.hip, ctx.k.w15.p2p_fp8_ar_wres, k1.w15.p2p_fp8_ar_wres, ctx.stream, s1, b0, b1, p0, p1);
        try ctx.hip.setDevice(0); try ctx.hip.recordEvent(ctx.ev1, ctx.stream);
        try ctx.hip.syncStream(ctx.stream);
        try ctx.hip.setDevice(1); try ctx.hip.syncStream(s1);
        try ctx.hip.setDevice(0);
        const ms = try ctx.hip.eventElapsedMs(ctx.ev0, ctx.ev1);
        const us = (@as(f64, ms) * 1000.0) / @as(f64, @floatFromInt(piters));
        printRow(.{ .name = "p2p_fp8_ar_wres", .shape = "M=4096 D=3072 R=4 TP2", .us = us, .bytes = @floatFromInt(pm * 3072 * (2 + 2 + 4 * 8)), .flops = @floatFromInt(pm * 3072 * 12) });
    }
}

pub fn benchGdpPrefillW22(ctx: *BenchCtx, b: *const BenchBufs, opts: BenchOpts) !void {
    if (!matchesFilter(opts, "gdp_prefill_w22") and !matchesFilter(opts, "gdp_prefill_w33")) return;
    const rows: usize = 4096;
    const nh: usize = b.nh_gdp;
    const nc: usize = rows / 16;
    const q_buf = try ctx.allocZero(rows * nh * 128 * 2);
    const k_buf = try ctx.allocZero(rows * nh * 384 * 2);
    const v_buf = try ctx.allocZero(rows * nh * 192 * 2);
    const qc_buf = try ctx.allocZero(rows * nh * 128 * 2);
    const kc_buf = try ctx.allocZero(rows * nh * 384 * 2);
    const vc_buf = try ctx.allocZero(rows * nh * 192 * 2);
    const g_buf = try ctx.allocZero(rows * nh * 4);
    const b_buf = try ctx.allocZero(rows * nh * 3 * 2);
    const o_buf = try ctx.allocZero(rows * nh * 64 * 2);
    const wy_scr = try ctx.allocZero(nc * nh * 36864 * 2 + nc * nh * 64 + 8192);
    const wy_q = wy_scr;
    const wy_k = std.mem.alignForward(u64, wy_q + nc * nh * 16 * 128 * 2, 256);
    const wy_w = std.mem.alignForward(u64, wy_k + nc * nh * 48 * 128 * 2, 256);
    const wy_u = std.mem.alignForward(u64, wy_w + nc * nh * 48 * 128 * 2, 256);
    const wy_oi = std.mem.alignForward(u64, wy_u + nc * nh * 48 * 64 * 2, 256);
    const wy_v = std.mem.alignForward(u64, wy_oi + nc * nh * 16 * 64 * 4, 256);
    const wy_ke = std.mem.alignForward(u64, wy_v + nc * nh * 48 * 64 * 2, 256);
    const wy_g = std.mem.alignForward(u64, wy_ke + nc * nh * 128 * 48 * 2, 256);
    const P = struct {
        b: *const BenchBufs, q: u64, k: u64, v: u64, qc: u64, kc: u64, vc: u64,
        g: u64, bl: u64, o: u64, wy_q: u64, wy_k: u64, wy_w: u64, wy_u: u64, wy_oi: u64, wy_v: u64, wy_ke: u64, wy_g: u64,
    };
    const p: P = .{
        .b = b, .q = q_buf, .k = k_buf, .v = v_buf, .qc = qc_buf, .kc = kc_buf, .vc = vc_buf,
        .g = g_buf, .bl = b_buf, .o = o_buf, .wy_q = wy_q, .wy_k = wy_k, .wy_w = wy_w, .wy_u = wy_u, .wy_oi = wy_oi, .wy_v = wy_v, .wy_ke = wy_ke, .wy_g = wy_g,
    };
    const piters = @max(opts.iters / 2, 4);
    const us_all = try ctx.timeFn(opts.warmup, piters, struct {
        fn go(c: *BenchCtx, x: P) !void {
            var qi = x.q; var qs = x.b.gdp_st; var qw = x.b.gdp_w; var qo = x.qc; var qd: i32 = 2560;
            var ki = x.k; var ks = x.b.gdp_st; var kw = x.b.gdp_w; var ko = x.kc; var kd: i32 = 7680;
            var vi = x.v; var vs = x.b.gdp_st; var vw = x.b.gdp_w; var vo = x.vc; var vd: i32 = 3840;
            var pr: i32 = 4096; var pnh: i32 = 20; var pqk: i32 = 128; var pvd: i32 = 64; var phh: i32 = 3;
            var ac = [_]?*anyopaque{ &qi, &qs, &qw, &qo, &qd, &ki, &ks, &kw, &ko, &kd, &vi, &vs, &vw, &vo, &vd, &pr };
            try c.hip.launchOn(c.stream, c.k.w17.w22_gdp_conv1d_silu_qkv_prefill, .{ 1760 / 32, 4096 / 64, 1 }, .{ 32, 1, 1 }, 0, &ac);
            var pq = x.qc; var pk = x.kc; var pv = x.vc; var pg = x.g; var pbl = x.bl;
            var wq = x.wy_q; var wk = x.wy_k; var ww = x.wy_w; var wu = x.wy_u; var wke = x.wy_ke; var wg = x.wy_g;
            var ap = [_]?*anyopaque{ &pq, &pk, &pv, &pg, &pbl, &wq, &wk, &ww, &wu, &wke, &wg, &pr, &pnh, &pqk, &pvd, &phh };
            try c.hip.launchOn(c.stream, c.k.w17.w22_gdp_wy_prep, .{ 20, 256, 1 }, .{ 128, 1, 1 }, 0, &ap);
            var ps = x.b.gdp_s; var woi = x.wy_oi; var wv = x.wy_v;
            var as = [_]?*anyopaque{ &ps, &wq, &wke, &ww, &wu, &wg, &woi, &wv, &pr, &pnh };
            try c.hip.launchOn(c.stream, c.k.w17.w22_gdp_wy_scan, .{ 20, 4, 1 }, .{ 128, 1, 1 }, 0, &as);
            var po = x.o;
            var ao = [_]?*anyopaque{ &wq, &wk, &woi, &wv, &wg, &po, &pr, &pnh };
            try c.hip.launchOn(c.stream, c.k.w17.w22_gdp_wy_out, .{ 20, 256, 1 }, .{ 128, 1, 1 }, 0, &ao);
        }
    }.go, p);
    const bytes_layer: f64 = @floatFromInt(rows * nh * (704 * 4 + 64 * 2) + nc * nh * 57408 * 2);
    const flops_layer: f64 = 2.0 * @as(f64, @floatFromInt(nc * nh)) * (48.0 * 48.0 * 128.0 + 48.0 * 48.0 * 192.0 + 128.0 * 64.0 * 112.0 + 16.0 * 48.0 * 192.0);
    printRow(.{ .name = "gdp_prefill_w22_wmma", .shape = "M=4096 H=20 128x64 (1L)", .us = us_all, .bytes = bytes_layer, .flops = flops_layer });
    if (ctx.k.w17.w33_gdp_wy_prep != null) {
        const us_w33 = try ctx.timeFn(opts.warmup, piters, struct {
            fn go(c: *BenchCtx, x: P) !void {
                var qi = x.q; var qs = x.b.gdp_st; var qw = x.b.gdp_w; var qo = x.qc; var qd: i32 = 2560;
                var ki = x.k; var ks = x.b.gdp_st; var kw = x.b.gdp_w; var ko = x.kc; var kd: i32 = 7680;
                var vi = x.v; var vs = x.b.gdp_st; var vw = x.b.gdp_w; var vo = x.vc; var vd: i32 = 3840;
                var pr: i32 = 4096; var pnh: i32 = 20; var pqk: i32 = 128; var pvd: i32 = 64; var phh: i32 = 3;
                var ac = [_]?*anyopaque{ &qi, &qs, &qw, &qo, &qd, &ki, &ks, &kw, &ko, &kd, &vi, &vs, &vw, &vo, &vd, &pr };
                try c.hip.launchOn(c.stream, c.k.w17.w22_gdp_conv1d_silu_qkv_prefill, .{ 1760 / 32, 4096 / 64, 1 }, .{ 32, 1, 1 }, 0, &ac);
                var pq = x.qc; var pk = x.kc; var pv = x.vc; var pg = x.g; var pbl = x.bl;
                var wq = x.wy_q; var wm = x.wy_k; var ww = x.wy_w; var wu = x.wy_u; var wke = x.wy_ke; var wg = x.wy_g;
                var ap = [_]?*anyopaque{ &pq, &pk, &pv, &pg, &pbl, &wq, &wm, &ww, &wu, &wke, &wg, &pr, &pnh, &pqk, &pvd, &phh };
                try c.hip.launchOn(c.stream, c.k.w17.w33_gdp_wy_prep, .{ 20, 256, 1 }, .{ 128, 1, 1 }, 0, &ap);
                var ps = x.b.gdp_s; var woi = x.wy_oi; var wv = x.wy_v;
                var as = [_]?*anyopaque{ &ps, &wq, &wke, &ww, &wu, &wg, &woi, &wv, &pr, &pnh };
                try c.hip.launchOn(c.stream, c.k.w17.w33_gdp_wy_scan, .{ 20, 4, 1 }, .{ 128, 1, 1 }, 0, &as);
                var po = x.o;
                var ao = [_]?*anyopaque{ &wm, &woi, &wv, &wg, &po, &pr, &pnh };
                try c.hip.launchOn(c.stream, c.k.w17.w33_gdp_wy_out, .{ 20, 256, 1 }, .{ 128, 1, 1 }, 0, &ao);
            }
        }.go, p);
        printRow(.{ .name = "gdp_prefill_w33_wmma", .shape = "M=4096 H=20 128x64 (1L)", .us = us_w33, .bytes = bytes_layer, .flops = flops_layer });
    }
}

