//! Run-to-run determinism self-tests for NemoChonk CUDA: DSA top-k emission order and the GDP kept-row replay.
const std = @import("std");
const cuda = @import("cuda");
const nc = @import("nemochonk_cuda");
const lanes = @import("lanes");

const Ref = nc.kernels.Ref;

fn bf16(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

pub fn run(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random) !void {
    var failed = false;
    // Stride 4608: every row 16-byte aligned (vector loads). Stride 4607: rows 1-3, 5-7, 9 unaligned (scalar loads).
    for ([_]u32{ 4608, 4607 }) |slot_keys| {
        topkRepeat(gpa, d, stream, k, rng, slot_keys, false) catch |e| if (e == error.SelfTestFailed) {
            failed = true;
        } else return e;
    }
    for ([_]u32{ 4608, 4607, 16384, 16383 }) |slot_keys| {
        topkRepeat(gpa, d, stream, k, rng, slot_keys, true) catch |e| if (e == error.SelfTestFailed) {
            failed = true;
        } else return e;
    }
    gdpReplayRepeat(gpa, d, stream, k, rng) catch |e| if (e == error.SelfTestFailed) {
        failed = true;
    } else return e;
    headScreenParity(gpa, d, stream, k, rng) catch |e| if (e == error.SelfTestFailed) {
        failed = true;
    } else return e;
    if (failed) return error.SelfTestFailed;
}

/// Host oracle: every key above the k-th largest, then the first keys equal to it by index; indices in ascending order.
fn oracleTopk(gpa: std.mem.Allocator, sr: []const f32, topk: usize, out: []u32) !void {
    const keys = try gpa.alloc(u32, sr.len);
    defer gpa.free(keys);
    for (sr, keys) |v, *kk| {
        const fb: u32 = @bitCast(v);
        kk.* = if (fb & 0x80000000 != 0) ~fb else fb ^ 0x80000000;
    }
    const sorted = try gpa.dupe(u32, keys);
    defer gpa.free(sorted);
    std.mem.sort(u32, sorted, {}, std.sort.desc(u32));
    const kth = sorted[topk - 1];
    var greater: usize = 0;
    for (keys) |kk| greater += @intFromBool(kk > kth);
    var quota = topk - greater;
    var n: usize = 0;
    for (keys, 0..) |kk, j| {
        if (kk > kth or (kk == kth and quota > 0)) {
            if (kk == kth) quota -= 1;
            out[n] = @intCast(j);
            n += 1;
        }
    }
}

/// nc_dsa_ix_topk_fast over heavy-tie score rows: 24 launches give the same bytes, equal to the index-ordered oracle.
fn topkRepeat(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random, slot_keys: u32, use_par: bool) !void {
    var c_ends = if (slot_keys >= 16383)
        [_]u32{ 2049, 8192, 8193, 9001, 10240, 12289, 14335, 16383, 16383, 11111 }
    else
        [_]u32{ 2049, 2051, 2303, 2560, 3000, 4097, 4351, 4608, 4608, 3333 };
    for (&c_ends) |*ce| ce.* = @min(ce.*, slot_keys);
    const rows: u32 = c_ends.len;
    const topk: u32 = 2048;
    const scores = try gpa.alloc(f32, rows * slot_keys);
    defer gpa.free(scores);
    for (0..rows) |r| {
        // Few distinct levels put the threshold inside a large group of equal keys (the partial-tie path).
        const levels: u32 = switch (r % 5) {
            0 => 1,
            1 => 3,
            2 => 2,
            3 => 16,
            else => 100000,
        };
        for (0..slot_keys) |j| {
            const q: f32 = @floatFromInt(rng.uintLessThan(u32, levels));
            scores[r * slot_keys + j] = if (levels == 100000) rng.float(f32) - 0.5 else q * 0.25 - 0.5;
        }
    }
    const mr = try gpa.alloc(nc.kernels.DsaRow, rows);
    defer gpa.free(mr);
    for (mr, c_ends) |*m, ce| m.* = .{ .slot = 0, .pos = ce - 1 };
    var d_sc = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(scores));
    defer d_sc.free();
    var d_mr = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(mr));
    defer d_mr.free();
    const poison = try gpa.alloc(u32, rows * topk);
    defer gpa.free(poison);
    @memset(poison, 0xFFFFFFFF);
    var d_out = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(poison));
    defer d_out.free();
    const scr_poison = try gpa.alloc(u8, rows * nc.kernels.dsa_topk_par_row_bytes);
    defer gpa.free(scr_poison);
    @memset(scr_poison, 0xAA);
    var d_scr = try cuda.DeviceBuffer.fromHost(d, scr_poison);
    defer d_scr.free();
    const da = nc.kernels.DsaArgs{ .rows = rows, .slot_keys = slot_keys, .topk = topk, .use_sparse = 1, .splits = 1, .qkv_stride = 4736, .has_ix = 1 };

    const first = try gpa.alloc(u32, rows * topk);
    defer gpa.free(first);
    const got = try gpa.alloc(u32, rows * topk);
    defer gpa.free(got);
    const want = try gpa.alloc(u32, topk);
    defer gpa.free(want);
    // The deterministic reference kernel (index-ordered, lowest-index ties): the fast kernel must equal it bit for bit.
    var d_ref = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(poison));
    defer d_ref.free();
    var ref_args = cuda.Args{};
    ref_args.add(d_sc.ptr);
    ref_args.add(d_mr.ptr);
    ref_args.add(d_ref.ptr);
    ref_args.add(da);
    try cuda.launch.launch(k.dsa_ix_topk, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, stream, &ref_args);
    const ref = try gpa.alloc(u32, rows * topk);
    defer gpa.free(ref);
    try stream.synchronize();
    try d_ref.download(0, std.mem.sliceAsBytes(ref));
    var runs_differ: u32 = 0;
    var runs_off_ref: u32 = 0;
    var rows_off_oracle: u32 = 0;
    for (0..24) |rep| {
        try d_out.upload(0, std.mem.sliceAsBytes(poison));
        if (use_par) {
            try d_scr.upload(0, scr_poison);
            try k.dsaIxTopkPar(stream, Ref.fromBuf(d_sc), Ref.fromBuf(d_mr), Ref.fromBuf(d_out), Ref.fromBuf(d_scr), da);
        } else {
            try k.dsaIxTopk(stream, Ref.fromBuf(d_sc), Ref.fromBuf(d_mr), Ref.fromBuf(d_out), da);
        }
        try stream.synchronize();
        try d_out.download(0, std.mem.sliceAsBytes(got));
        if (rep == 0) {
            @memcpy(first, got);
            for (0..rows) |r| {
                try oracleTopk(gpa, scores[r * slot_keys ..][0..c_ends[r]], topk, want);
                if (!std.mem.eql(u32, got[r * topk ..][0..topk], want)) rows_off_oracle += 1;
            }
        } else if (!std.mem.eql(u32, got, first)) runs_differ += 1;
        if (!std.mem.eql(u32, got, ref)) runs_off_ref += 1;
    }
    std.debug.print("  DSA {s} top-k, heavy ties, row stride {d} keys (10 rows x 24 runs): runs differing from run 0 = {d}, runs off the reference kernel = {d}, rows off the oracle = {d}\n", .{ if (use_par) "par" else "fast", slot_keys, runs_differ, runs_off_ref, rows_off_oracle });
    if (runs_differ != 0 or runs_off_ref != 0 or rows_off_oracle != 0) return error.SelfTestFailed;
}

const Trial = struct {
    gdp: nc.state.State,
    host_s: []u8,
    host_conv: []u8,
    host_lg: []u8,
    host_lk: []u8,
    host_lu: []u8,
    host_lx: []u8,

    fn fillF32(bytes: []u8, rng: *std.Random, lo: f32, hi: f32) void {
        for (std.mem.bytesAsSlice(f32, bytes)) |*v| v.* = lo + (hi - lo) * rng.float(f32);
    }

    fn fillBf16(bytes: []u8, rng: *std.Random, scale: f32) void {
        for (std.mem.bytesAsSlice(u16, bytes)) |*v| v.* = bf16((rng.float(f32) - 0.5) * scale);
    }

    /// Restores the recurrent state and the log of every slot to the same bytes before a launch.
    fn reset(t: *Trial) !void {
        const g = t.gdp.gdp[0];
        try g.S.upload(0, t.host_s);
        try g.conv.upload(0, t.host_conv);
        try g.log_g.upload(0, t.host_lg);
        try g.log_k.upload(0, t.host_lk);
        try g.log_u.upload(0, t.host_lu);
        try g.log_x.upload(0, t.host_lx);
    }

    /// A hash of everything a replay changes: the state, its conv window and the log.
    fn digest(t: *Trial, gpa: std.mem.Allocator, y: cuda.DeviceBuffer) !u64 {
        const g = t.gdp.gdp[0];
        var h = std.hash.Wyhash.init(0);
        for ([_]cuda.DeviceBuffer{ g.S, g.conv, g.log_g, g.log_k, g.log_u, g.log_x, y }) |b| {
            const bytes = try gpa.alloc(u8, b.len);
            defer gpa.free(bytes);
            try b.download(0, bytes);
            h.update(bytes);
        }
        return h.final();
    }
};

/// Kept-row replay while the main loop rewrites the same log rows: the decode kernel (rows <= 16), then rows > 16.
fn gdpReplayRepeat(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random) !void {
    const nseg: u32 = 64;
    const log_rows: u32 = 24;
    const stride: u32 = 18528;
    var c = nc.config.Config{};
    c.num_gdp = 1;
    c.num_dsa = 0;
    var t = Trial{ .gdp = try nc.state.State.init(gpa, d, c, .{ .slots = nseg, .log_rows = log_rows, .max_ctx = 128 }, false), .host_s = &.{}, .host_conv = &.{}, .host_lg = &.{}, .host_lk = &.{}, .host_lu = &.{}, .host_lx = &.{} };
    defer t.gdp.deinit();
    const g = t.gdp.gdp[0];
    const sizes = [_]usize{ g.S.len, g.conv.len, g.log_g.len, g.log_k.len, g.log_u.len, g.log_x.len };
    const bufs = [_]*[]u8{ &t.host_s, &t.host_conv, &t.host_lg, &t.host_lk, &t.host_lu, &t.host_lx };
    for (bufs, sizes) |p, n| p.* = try gpa.alloc(u8, n);
    defer for (bufs) |p| gpa.free(p.*);
    Trial.fillF32(t.host_s, rng, -0.1, 0.1);
    Trial.fillBf16(t.host_conv, rng, 1.0);
    Trial.fillF32(t.host_lg, rng, 0.5, 1.0);
    Trial.fillF32(t.host_lk, rng, -0.1, 0.1);
    Trial.fillF32(t.host_lu, rng, -0.1, 0.1);
    Trial.fillBf16(t.host_lx, rng, 1.0);

    var failed = false;
    const cases = [_]struct { rows: u32, name: []const u8 }{ .{ .rows = 1, .name = "decode kernel, 1 row" }, .{ .rows = 20, .name = "state kernel, 20 rows" } };
    for (cases) |cs| {
        const total = nseg * cs.rows;
        const qkvg = try gpa.alloc(u16, total * stride);
        defer gpa.free(qkvg);
        for (qkvg) |*v| v.* = bf16((rng.float(f32) - 0.5) * 1.0);
        var d_qkvg = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(qkvg));
        defer d_qkvg.free();
        const gb = try gpa.alloc(f32, total * 24 * 4);
        defer gpa.free(gb);
        for (gb) |*v| v.* = 0.5 + 0.5 * rng.float(f32);
        var d_gb = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(gb));
        defer d_gb.free();
        const cw = try gpa.alloc(u16, 9216 * 4);
        defer gpa.free(cw);
        for (cw) |*v| v.* = bf16((rng.float(f32) - 0.5) * 0.5);
        var d_cw = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(cw));
        defer d_cw.free();
        const small = try gpa.alloc(u16, 1536);
        defer gpa.free(small);
        @memset(small, bf16(0.5));
        var d_small = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(small));
        defer d_small.free();
        const gw = nc.kernels.GdpWeights{ .conv_q = d_cw.ptr, .conv_k = d_cw.ptr, .conv_v = d_cw.ptr, .A_log = d_small.ptr, .dt_bias = d_small.ptr, .o_norm = d_small.ptr };
        var d_u = try cuda.DeviceBuffer.alloc(d, total * 1536 * 4);
        defer d_u.free();
        var d_y = try cuda.DeviceBuffer.alloc(d, total * 1536 * 2);
        defer d_y.free();
        // Non-commit segments replay log rows 0 and 1, then rewrite log rows from 0: the shape of a decode window.
        const segs = try gpa.alloc(nc.kernels.GdpSeg, nseg);
        defer gpa.free(segs);
        for (segs, 0..) |*s, i| s.* = .{ .first = @intCast(i * cs.rows), .rows = cs.rows, .kept = 2, .flags = 0, .slot = @intCast(i), .keep_path = 0x10 };
        var d_gseg = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(segs));
        defer d_gseg.free();
        const ga = nc.kernels.GdpArgs{ .log_rows = log_rows, .eps = 1e-5 };

        var first: u64 = 0;
        var differ: u32 = 0;
        const reps: u32 = 40;
        for (0..reps) |rep| {
            try t.reset();
            try d_qkvg.upload(0, std.mem.sliceAsBytes(qkvg)); // the conv kernel rewrites qkvg in place
            if (cs.rows <= 16) {
                try k.gdpDec(stream, Ref.fromBuf(d_qkvg), Ref.fromBuf(d_y), Ref.fromBuf(d_gseg), nseg, t.gdp.gdpState(0, 0), gw, ga);
            } else {
                try k.gdpRound(stream, Ref.fromBuf(d_qkvg), Ref.fromBuf(d_gb), Ref.fromBuf(d_u), Ref.fromBuf(d_small), Ref.fromBuf(d_y), Ref.fromBuf(d_gseg), nseg, total, t.gdp.gdpState(0, 0), gw, ga);
            }
            try stream.synchronize();
            const h = try t.digest(gpa, d_y);
            if (rep == 0) first = h else if (h != first) differ += 1;
        }
        std.debug.print("  GDP kept-row replay, {s} ({d} segments x {d} runs): runs differing from run 0 = {d}\n", .{ cs.name, nseg, reps, differ });
        if (differ != 0) failed = true;
    }
    if (failed) return error.SelfTestFailed;
}

/// Live GPU 0-ULP parity, CUDA-graph capture safety, cap-overflow fallback, min_p seeded sampling,
fn headScreenParity(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random) !void {
    const hs = nc.head_screen;
    const K: u32 = 3072;
    const V: u32 = 4096;
    const lo_n: u32 = 2048;
    const hi_n: u32 = V - lo_n;
    const rows_max: u32 = 16;

    // Generate realistic BF16 weights with sharp peaks, near-ties, and exact ties across lo/hi split.
    const w_bf16 = try gpa.alloc(u16, @as(usize, V) * K);
    defer gpa.free(w_bf16);
    for (w_bf16) |*v| v.* = bf16((rng.float(f32) - 0.5) * 0.25);

    // Inject exact tie pair across lo/hi boundary (rows 77 and 2048+77 identical).
    @memcpy(w_bf16[@as(usize, lo_n + 77) * K ..][0..K], w_bf16[@as(usize, 77) * K ..][0..K]);
    // Inject strong peak rows for sharp logit separation so screening prunes >95% of blocks.
    const x_bf16 = try gpa.alloc(u16, @as(usize, rows_max) * K);
    defer gpa.free(x_bf16);
    for (x_bf16) |*v| v.* = bf16((rng.float(f32) - 0.5) * 0.8);
    // Align a few target vocab rows with x rows so exact peaks appear well above noise.
    const peak_rows = [_]u32{ 77, 1337, 2500, 4095 };
    for (peak_rows, 0..) |vr, pi| {
        const xr = x_bf16[@as(usize, pi % rows_max) * K ..][0..K];
        const dst = w_bf16[@as(usize, vr) * K ..][0..K];
        for (dst, xr) |*dw, xw| {
            const xf: f32 = @bitCast(@as(u32, xw) << 16);
            dw.* = bf16(xf * 0.35);
        }
    }
    // Keep exact tie at (77, lo_n+77) after peak injection!
    @memcpy(w_bf16[@as(usize, lo_n + 77) * K ..][0..K], w_bf16[@as(usize, 77) * K ..][0..K]);

    var d_x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(x_bf16));
    defer d_x.free();
    var d_w_lo = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(w_bf16[0 .. @as(usize, lo_n) * K]));
    defer d_w_lo.free();
    var d_w_hi = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(w_bf16[@as(usize, lo_n) * K ..]));
    defer d_w_hi.free();

    // Pack bit-exact LBF11 halves on GPU.
    var owned = nc.weight_types.Owned{ .gpa = gpa, .d = d };
    defer owned.deinit();
    var ps = try nc.weights_lbf11.PackStage.init(gpa, d, k, stream, @as(usize, @max(lo_n, hi_n)) * (K >> 8));
    defer ps.deinit();
    const lbf_lo = try ps.packFromDevice(&owned, Ref.fromBuf(d_w_lo), lo_n, K);
    const lbf_hi = try ps.packFromDevice(&owned, Ref.fromBuf(d_w_hi), hi_n, K);
    const w_lo_lbf = nc.kernels.DenseWeight{ .lbf11 = lbf_lo };
    const w_hi_lbf = nc.kernels.DenseWeight{ .lbf11 = lbf_hi };
    const w_lo_bf = nc.kernels.DenseWeight{ .bf16 = .{ .w = Ref.fromBuf(d_w_lo), .N = lo_n, .K = K } };
    const w_hi_bf = nc.kernels.DenseWeight{ .bf16 = .{ .w = Ref.fromBuf(d_w_hi), .N = hi_n, .K = K } };

    const proxy_lbf = (try hs.packFromWeights(&k.head_screen, stream, &owned, w_lo_lbf, w_hi_lbf, V, K, 1.0)).?;
    const proxy_bf = (try hs.packFromWeights(&k.head_screen, stream, &owned, w_lo_bf, w_hi_bf, V, K, 1.0)).?;

    const layout = hs.Layout.compute(V, rows_max);
    var d_hs = try cuda.DeviceBuffer.alloc(d, layout.total_bytes);
    defer d_hs.free();
    var d_parts = try cuda.DeviceBuffer.alloc(d, @as(usize, rows_max) * 2048 * 8);
    defer d_parts.free();
    var d_tok_got = try cuda.DeviceBuffer.alloc(d, @as(usize, rows_max) * 4);
    defer d_tok_got.free();
    var d_val_got = try cuda.DeviceBuffer.alloc(d, @as(usize, rows_max) * 4);
    defer d_val_got.free();
    var d_logits = try cuda.DeviceBuffer.alloc(d, @as(usize, rows_max) * V * 4);
    defer d_logits.free();

    // Compute exact full-vocab unscreened reference logits [rows_max, V] via LBF11 GEMV.
    const da_lo = nc.kernels.DenseArgs{ .K = K, .N = lo_n, .rows = rows_max, .x_stride = K, .y_stride = V };
    const da_hi = nc.kernels.DenseArgs{ .K = K, .N = hi_n, .rows = rows_max, .x_stride = K, .y_stride = V };
    try k.dense(stream, Ref.fromBuf(d_x), w_lo_lbf, Ref.fromBuf(d_logits), true, da_lo);
    try k.dense(stream, Ref.fromBuf(d_x), w_hi_lbf, Ref.fromBuf(d_logits).at(@as(usize, lo_n) * 4), true, da_hi);
    try stream.synchronize();

    const ref_logits = try gpa.alloc(f32, @as(usize, rows_max) * V);
    defer gpa.free(ref_logits);
    try d_logits.download(0, std.mem.sliceAsBytes(ref_logits));

    var ref_tok: [rows_max]u32 = undefined;
    var ref_val: [rows_max]f32 = undefined;
    for (0..rows_max) |r| {
        var bv: f32 = -std.math.inf(f32);
        var bi: u32 = 0xFFFFFFFF;
        const row = ref_logits[r * V ..][0..V];
        for (row, 0..) |v, i| {
            const iu: u32 = @intCast(i);
            if (v > bv or (v == bv and iu < bi)) {
                bv = v;
                bi = iu;
            }
        }
        ref_tok[r] = bi;
        ref_val[r] = bv;
    }

    var mismatches: u32 = 0;
    var got_tok: [rows_max]u32 = undefined;
    var got_val: [rows_max]f32 = undefined;

    // 1. Greedy 0-ULP token + winning-logit bit-exact parity across r=1,2,4,8,16 for LBF11, BF16,
    for ([_]u32{ 1, 2, 4, 8, 16 }) |rows| {
        for ([_]struct { name: []const u8, p: hs.Proxy, lo: nc.kernels.DenseWeight, hi: nc.kernels.DenseWeight, cap: ?u32 }{
            .{ .name = "LBF11-screen", .p = proxy_lbf, .lo = w_lo_lbf, .hi = w_hi_lbf, .cap = null },
            .{ .name = "BF16-screen", .p = proxy_bf, .lo = w_lo_bf, .hi = w_hi_bf, .cap = null },
            .{ .name = "LBF11-cap-fallback", .p = proxy_lbf, .lo = w_lo_lbf, .hi = w_hi_lbf, .cap = 1 },
        }) |cfg| {
            try hs.encodeGreedy(&k.head_screen, stream, cfg.p, cfg.lo, cfg.hi, Ref.fromBuf(d_x), K, rows, Ref.fromBuf(d_hs), layout, Ref.fromBuf(d_parts), Ref.fromBuf(d_tok_got), Ref.fromBuf(d_val_got), cfg.cap);
            try stream.synchronize();
            try d_tok_got.download(0, std.mem.sliceAsBytes(got_tok[0..rows]));
            try d_val_got.download(0, std.mem.sliceAsBytes(got_val[0..rows]));
            for (0..rows) |r| {
                const want_bits: u32 = @bitCast(ref_val[r]);
                const got_bits: u32 = @bitCast(got_val[r]);
                if (got_tok[r] != ref_tok[r] or got_bits != want_bits) {
                    std.debug.print("  FAIL head_screen {s} r={d} row={d}: got=({d}, 0x{x}) want=({d}, 0x{x})\n", .{
                        cfg.name, rows, r, got_tok[r], got_bits, ref_tok[r], want_bits,
                    });
                    mismatches += 1;
                }
            }
        }
    }

    // 2. CUDA Graph capture & replay (r=1 and r=8) bit-exact parity.
    for ([_]u32{ 1, 8 }) |rows| {
        try cuda.graph.beginCapture(stream, .thread_local);
        try hs.encodeGreedy(&k.head_screen, stream, proxy_lbf, w_lo_lbf, w_hi_lbf, Ref.fromBuf(d_x), K, rows, Ref.fromBuf(d_hs), layout, Ref.fromBuf(d_parts), Ref.fromBuf(d_tok_got), Ref.fromBuf(d_val_got), null);
        var g = try cuda.graph.endCapture(stream);
        defer g.deinit();
        var exec = try g.instantiate();
        defer exec.deinit();
        for (0..3) |_| {
            try exec.launchOn(stream);
            try stream.synchronize();
            try d_tok_got.download(0, std.mem.sliceAsBytes(got_tok[0..rows]));
            try d_val_got.download(0, std.mem.sliceAsBytes(got_val[0..rows]));
            for (0..rows) |r| {
                if (got_tok[r] != ref_tok[r] or @as(u32, @bitCast(got_val[r])) != @as(u32, @bitCast(ref_val[r]))) mismatches += 1;
            }
        }
    }

    // 3. Certified min_p + top_k + seeded sampling parity against full unscreened logits!
    const sample_cfgs = [_]lanes.Sampling{
        .{ .seed = 42, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.005 },
        .{ .seed = 123, .temperature = 0.7, .top_k = 20, .top_p = 1.0, .min_p = 0.05 },
        .{ .seed = 999, .temperature = 0.8, .top_k = 5, .top_p = 1.0, .min_p = 0.01 },
    };
    const s_rows: u32 = 4;
    var ids_host: [hs.sample_cap]u32 = undefined;
    var vals_host: [hs.sample_cap]f32 = undefined;
    for (sample_cfgs, 0..) |scfg, ci| {
        const rr = lanes.gpu_rule.rule(scfg);
        var inv_ts: [s_rows]f32 = @splat(rr.inv_t);
        var min_logs: [s_rows]f32 = @splat(rr.min_log);
        try d_hs.upload(layout.off_inv_t, std.mem.sliceAsBytes(&inv_ts));
        try d_hs.upload(layout.off_min_log, std.mem.sliceAsBytes(&min_logs));
        try hs.encodeSampleMinP(&k.head_screen, stream, proxy_lbf, w_lo_lbf, w_hi_lbf, Ref.fromBuf(d_x), K, s_rows, Ref.fromBuf(d_hs), layout, null, null);
        try stream.synchronize();
        var fb_any: u32 = 1;
        var cnts: [s_rows]u32 = @splat(0);
        try d_hs.download(layout.off_fb_any, std.mem.asBytes(&fb_any));
        try d_hs.download(layout.off_sample_cnt, std.mem.sliceAsBytes(&cnts));
        if (fb_any != 0) {
            std.debug.print("  FAIL head_screen min_p cfg={d}: unexpected fallback\n", .{ci});
            mismatches += 1;
            continue;
        }
        for (0..s_rows) |r| {
            const cnt = cnts[r];
            const off = r * hs.sample_cap * 4;
            try d_hs.download(layout.off_sample_ids + off, std.mem.sliceAsBytes(ids_host[0..cnt]));
            try d_hs.download(layout.off_sample_vals + off, std.mem.sliceAsBytes(vals_host[0..cnt]));
            for ([_]u32{ 0, 17, 1024 }) |pos| {
                const want = try lanes.gpu_full.sample(gpa, ref_logits[r * V ..][0..V], scfg, pos, null);
                const got = try hs.sampleFromCompacted(gpa, ids_host[0..cnt], vals_host[0..cnt], scfg, pos);
                if (got != want) {
                    std.debug.print("  FAIL head_screen min_p cfg={d} r={d} pos={d}: got={d} want={d}\n", .{ ci, r, pos, got, want });
                    mismatches += 1;
                }
            }
        }
    }

    // 4. Planted-fault control: loosen Cauchy-Schwarz err_norm (bound_scale = 0.0) on an adversarial
    const w_adv = try gpa.dupe(u16, w_bf16);
    defer gpa.free(w_adv);
    // Row 10: exact winner slightly above Row 200, but Row 10 has one large outlier element that coarsens
    const x0 = x_bf16[0..K];
    for (0..K) |j| {
        const xf: f32 = @bitCast(@as(u32, x0[j]) << 16);
        const sgn: f32 = if (xf >= 0) 1.0 else -1.0;
        // Row 200: clean constant-scale match -> exact dot slightly lower than Row 10, proxy very accurate.
        w_adv[@as(usize, 200) * K + j] = bf16(sgn * 0.20);
        // Row 10: slightly higher exact dot (0.205), but element 0 of each 64-group has a huge negative outlier
        w_adv[@as(usize, 10) * K + j] = bf16(sgn * 0.21);
    }
    // Create opposing outlier pairs at x0-zero positions inside Row 10 so exact dot stays higher but 4-bit rounds ...
    const x_adv = try gpa.dupe(u16, x_bf16[0..K]);
    defer gpa.free(x_adv);
    for (0..K / 64) |g| {
        x_adv[g * 64 + 0] = bf16(0.0);
        x_adv[g * 64 + 1] = bf16(0.0);
        w_adv[@as(usize, 10) * K + g * 64 + 0] = bf16(0.0);
        w_adv[@as(usize, 10) * K + g * 64 + 1] = bf16(15.0);
        w_adv[@as(usize, 200) * K + g * 64 + 0] = bf16(0.25);
        w_adv[@as(usize, 200) * K + g * 64 + 1] = bf16(0.25);
        for (2..64) |i| {
            x_adv[g * 64 + i] = bf16(0.5);
            w_adv[@as(usize, 10) * K + g * 64 + i] = bf16(0.45);
            w_adv[@as(usize, 200) * K + g * 64 + i] = bf16(0.25);
        }
    }
    var d_x_adv = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(x_adv));
    defer d_x_adv.free();
    var d_w_adv = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(w_adv));
    defer d_w_adv.free();
    const w_adv_lo = nc.kernels.DenseWeight{ .bf16 = .{ .w = Ref.fromBuf(d_w_adv), .N = V, .K = K } };
    const proxy_good = (try hs.packFromWeights(&k.head_screen, stream, &owned, w_adv_lo, null, V, K, 1.0)).?;
    const proxy_weak = (try hs.packFromWeights(&k.head_screen, stream, &owned, w_adv_lo, null, V, K, 0.0)).?;

    try hs.encodeGreedy(&k.head_screen, stream, proxy_good, w_adv_lo, null, Ref.fromBuf(d_x_adv), K, 1, Ref.fromBuf(d_hs), layout, Ref.fromBuf(d_parts), Ref.fromBuf(d_tok_got), null, null);
    try stream.synchronize();
    var tok_good: u32 = 0;
    try d_tok_got.download(0, std.mem.asBytes(&tok_good));

    try hs.encodeGreedy(&k.head_screen, stream, proxy_weak, w_adv_lo, null, Ref.fromBuf(d_x_adv), K, 1, Ref.fromBuf(d_hs), layout, Ref.fromBuf(d_parts), Ref.fromBuf(d_tok_got), null, null);
    try stream.synchronize();
    var tok_weak: u32 = 0;
    try d_tok_got.download(0, std.mem.asBytes(&tok_weak));

    const control_caught = (tok_good == 10 and tok_weak != 10);
    std.debug.print("  head_screen 0-ULP parity (LBF11+BF16, r=1..16, graph, fallback, min_p+seeded): mismatches={d}; planted-fault control (good={d}, weakened={d})={s}\n", .{
        mismatches, tok_good, tok_weak, if (control_caught) "CAUGHT (RED as planted)" else "MISSED",
    });
    if (mismatches != 0 or !control_caught) return error.SelfTestFailed;
}
