//! Live RTX 5090 / CUDA parity verifier and throughput benchmark for Muse-Glimmer-1.5 packed INT4 + DFlash-2 + cvec.
const std = @import("std");
const cuda = @import("cuda");
const mg = @import("muse_glimmer_cuda");

fn elapsedMs(io: std.Io, t0: std.Io.Timestamp) f64 {
    const t1 = std.Io.Clock.awake.now(io);
    return @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e6;
}

fn dequantQ4Host(packed_b: u8, col_odd: bool, sc_bits: u16, off_bits: u16) f32 {
    const q: f32 = @floatFromInt(if (col_odd) (packed_b >> 4) & 0xF else packed_b & 0xF);
    const sc: f32 = @floatCast(@as(f16, @bitCast(sc_bits)));
    const off: f32 = @floatCast(@as(f16, @bitCast(off_bits)));
    return bf16Round((q + off) * sc);
}

fn bf16Round(v: f32) f32 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = (bits +% 0x7FFF +% lsb) & 0xFFFF_0000;
    return @bitCast(rounded);
}

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(bf16Round(v));
    return @intCast(bits >> 16);
}

fn verifyQ4MmaOracle(a: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, q4_ops: *const mg.q4_kernels.Q4Ops) !void {
    const N: usize = 64;
    const K: usize = 512;
    const M: usize = 64;
    const n_groups: usize = K / 256;

    var prng = std.Random.DefaultPrng.init(0x20261220);
    const rng = prng.random();

    const x_bf16 = try a.alloc(u16, M * K);
    defer a.free(x_bf16);
    for (x_bf16) |*v| v.* = f32ToBf16((rng.float(f32) - 0.5) * 2.0);

    const w_packed = try a.alloc(u8, N * (K / 2));
    defer a.free(w_packed);
    for (w_packed) |*b| b.* = rng.int(u8);

    const w_scale = try a.alloc(u16, N * n_groups);
    defer a.free(w_scale);
    const w_offset = try a.alloc(u16, N * n_groups);
    defer a.free(w_offset);
    for (w_scale) |*v| v.* = @bitCast(@as(f16, @floatCast(0.01 + rng.float(f32) * 0.08)));
    for (w_offset) |*v| v.* = @bitCast(@as(f16, @floatCast(-7.5 + rng.float(f32) * 1.5)));

    var d_x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(x_bf16));
    defer d_x.free();
    var d_pk = try cuda.DeviceBuffer.fromHost(d, w_packed);
    defer d_pk.free();
    var d_sc = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(w_scale));
    defer d_sc.free();
    var d_of = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(w_offset));
    defer d_of.free();

    const n_pad = (N + 7) & ~@as(usize, 7);
    var d_mma = try cuda.DeviceBuffer.alloc(d, (n_pad / 8) * (K / 32) * 32 * 4);
    defer d_mma.free();
    var d_so = try cuda.DeviceBuffer.alloc(d, n_pad * n_groups * 4);
    defer d_so.free();
    var d_y1 = try cuda.DeviceBuffer.alloc(d, N * 4);
    defer d_y1.free();
    var d_y16 = try cuda.DeviceBuffer.alloc(d, 16 * N * 4);
    defer d_y16.free();
    var d_y64 = try cuda.DeviceBuffer.alloc(d, M * N * 4);
    defer d_y64.free();

    try q4_ops.launchRepackMma(s, d_pk.ptr, d_sc.ptr, d_of.ptr, d_mma.ptr, d_so.ptr, 0, N, N, K);
    var d_sk = try cuda.DeviceBuffer.alloc(d, 2 * M * N * 4);
    defer d_sk.free();
    try q4_ops.launchGemmEx(s, d_x.ptr, d_mma.ptr, d_so.ptr, d_y1.ptr, d_sk.ptr, 1, N, K, true, 1);
    try q4_ops.launchGemmEx(s, d_x.ptr, d_mma.ptr, d_so.ptr, d_y16.ptr, d_sk.ptr, 16, N, K, true, 1);
    try q4_ops.launchGemmEx(s, d_x.ptr, d_mma.ptr, d_so.ptr, d_y64.ptr, d_sk.ptr, M, N, K, true, 1);
    try s.synchronize();

    const y1 = try a.alloc(f32, N);
    defer a.free(y1);
    const y16 = try a.alloc(f32, 16 * N);
    defer a.free(y16);
    const y64 = try a.alloc(f32, M * N);
    defer a.free(y64);
    try cuda.memory.download(d, d_y1.ptr, std.mem.sliceAsBytes(y1));
    try cuda.memory.download(d, d_y16.ptr, std.mem.sliceAsBytes(y16));
    try cuda.memory.download(d, d_y64.ptr, std.mem.sliceAsBytes(y64));

    for (0..N) |n| {
        if (@as(u32, @bitCast(y1[n])) != @as(u32, @bitCast(y16[n]))) {
            std.debug.print("M1 vs M16 mismatch at n={d}: {d} vs {d}\n", .{ n, y1[n], y16[n] });
            return error.RowInvarianceFailed;
        }
    }
    for (0..16 * N) |i| {
        if (@as(u32, @bitCast(y16[i])) != @as(u32, @bitCast(y64[i]))) {
            std.debug.print("M16 vs M64 mismatch at i={d}: {d} vs {d}\n", .{ i, y16[i], y64[i] });
            return error.RowInvarianceFailed;
        }
    }

    var max_err: f64 = 0.0;
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f64 = 0.0;
            for (0..K) |k| {
                const xv: f32 = @bitCast(@as(u32, x_bf16[m * K + k]) << 16);
                const grp = k / 256;
                const wv = dequantQ4Host(w_packed[n * (K / 2) + (k / 2)], (k & 1) != 0, w_scale[n * n_groups + grp], w_offset[n * n_groups + grp]);
                acc += @as(f64, xv) * @as(f64, wv);
            }
            const err = @abs(@as(f64, y64[m * N + n]) - acc);
            if (err > max_err) max_err = err;
        }
    }
    std.debug.print("[ORACLE] Q4 MMA repack+GEMM: M=1==M=16==M=64 0-ULP PASS! max_err_vs_fp64={e:.3}\n", .{max_err});
    if (max_err > 1e-3) return error.OracleAccuracyFailed;
}

fn loadPromptFile(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(8 << 20));
    defer a.free(raw);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    var it = std.mem.tokenizeAny(u8, raw, " \t\r\n,");
    while (it.next()) |tok| {
        try out.append(a, try std.fmt.parseInt(u32, tok, 10));
    }
    if (out.items.len == 0) return error.EmptyPrompt;
    return out.toOwnedSlice(a);
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args_it = try init.minimal.args.iterateAllocator(a);
    defer args_it.deinit();
    _ = args_it.next();

    var model_dir: []const u8 = "";
    var draft_dir: []const u8 = "";
    var cvec_path: ?[]const u8 = null;
    var prompt_file: ?[]const u8 = null;
    var max_new: usize = 128;
    var context: usize = 16384;
    var out_mult_override: ?f32 = null;
    var softcap_override: ?f32 = null;
    var skip_serial = false;
    var oracle_only = false;
    var do_profile = false;
    var check_wide_exact = false;

    var pos_idx: usize = 0;
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--prompt-file")) {
            prompt_file = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--out-mult")) {
            out_mult_override = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--softcap")) {
            softcap_override = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--context")) {
            context = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--skip-serial")) {
            skip_serial = true;
        } else if (std.mem.eql(u8, arg, "--oracle-only")) {
            oracle_only = true;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            do_profile = true;
        } else if (std.mem.eql(u8, arg, "--check-wide-exact")) {
            check_wide_exact = true;
        } else {
            switch (pos_idx) {
                0 => model_dir = arg,
                1 => draft_dir = arg,
                2 => cvec_path = arg,
                3 => max_new = try std.fmt.parseInt(usize, arg, 10),
                else => return error.TooManyArgs,
            }
            pos_idx += 1;
        }
    }

    var drv = try cuda.Driver.open();
    defer drv.close();
    var ctx = try cuda.Context.init(&drv, 0);
    defer ctx.deinit();
    if (check_wide_exact) return @import("cuda_wide_exact.zig").run(a, io, &drv, model_dir, draft_dir);
    var stream = try cuda.Stream.init(&drv, false);
    defer stream.deinit();

    var ops = try mg.kernels.Ops.load(&drv);
    defer ops.unload();
    var q4_ops = try mg.q4_kernels.Q4Ops.load(&drv, &ops);
    defer q4_ops.unload();

    try verifyQ4MmaOracle(a, &drv, stream, &q4_ops);
    if (oracle_only) return;
    if (model_dir.len == 0 or draft_dir.len == 0) return error.MissingModelDir;

    const t_load0 = std.Io.Clock.awake.now(io);
    var wts = try mg.weights.loadEx(a, io, &drv, stream, &q4_ops, null, .{}, model_dir, false);
    defer wts.deinit();
    std.debug.print("[LOAD] Target {s}: {d:.2} GiB in {d:.1} ms (quant={s})\n", .{
        model_dir,
        @as(f64, @floatFromInt(wts.device_bytes)) / (1024.0 * 1024.0 * 1024.0),
        elapsedMs(io, t_load0),
        @tagName(wts.config.quant),
    });

    var lin = try mg.linear.LinearRunner.open(a, &drv, wts.config.dtype, mg.layout.default_workspace_bytes);
    defer lin.deinit();

    const chunk_rows: usize = 512;
    var kv = try mg.kv.KvCache.init(a, &drv, stream, &wts.config, context, 1, chunk_rows);
    defer kv.deinit();

    var eng = try mg.forward.Engine.init(a, &drv, stream, &ops, &wts, &kv, &lin, chunk_rows);
    defer eng.deinit();
    try eng.attachTurbo(&q4_ops, true);

    var cvec = mg.cvec.ControlVector.empty(a);
    defer cvec.deinit();
    if (cvec_path) |cp| {
        if (cp.len > 0 and !std.mem.eql(u8, cp, "none")) {
            cvec = try mg.cvec.ControlVector.load(a, io, &drv, wts.config.hidden, wts.config.layers, .{
                .path = cp,
                .scale = 1.0,
                .layer_first = 1,
                .layer_last = wts.config.layers - 1,
            });
            eng.cvec = &cvec;
            std.debug.print("[CVEC] Loaded {s} (scale=1.0, layers=1:{d})\n", .{ cp, wts.config.layers - 1 });
        }
    }

    const t_df0 = std.Io.Clock.awake.now(io);
    const drafter = try mg.dflash2.Drafter.open(a, io, &drv, stream, &ops, &q4_ops, &lin, null, &wts, draft_dir, 1, chunk_rows);
    defer drafter.deinit();
    if (out_mult_override) |om| drafter.out_mult = om;
    if (softcap_override) |sc| drafter.softcap = sc;
    std.debug.print("[LOAD] DFlash-2 {s}: {d:.2} GiB in {d:.1} ms (quant={s}, out_mult={d:.4}, softcap={d:.1})\n", .{
        draft_dir,
        @as(f64, @floatFromInt(drafter.device_bytes)) / (1024.0 * 1024.0 * 1024.0),
        elapsedMs(io, t_df0),
        @tagName(drafter.c.quant),
        drafter.out_mult,
        drafter.softcap,
    });

    if (do_profile) {
        const qw = &wts.q4.?;
        const ly = qw.layers[0];
        const cfg = &wts.config;
        const h: u32 = @intCast(cfg.hidden);
        const q_dim: u32 = @intCast(cfg.heads * cfg.head_dim);
        const kv_dim: u32 = @intCast(cfg.kv_heads * cfg.head_dim);
        const inter: u32 = @intCast(cfg.intermediate);
        const vocab: u32 = @intCast(cfg.vocab);
        const B: u32 = 16;
        const iters: usize = 20;

        try drv.check(drv.api.cuMemsetD8Async(eng.sc.normed, 0, @as(usize, B) * h * 2, stream.handle), "memset");
        try drv.check(drv.api.cuMemsetD8Async(eng.sc.attn_out, 0, @as(usize, B) * q_dim * 2, stream.handle), "memset");
        try drv.check(drv.api.cuMemsetD8Async(eng.sc.mlp_act, 0, @as(usize, B) * inter * 2, stream.handle), "memset");
        try drv.check(drv.api.cuMemsetD8Async(eng.sc.sublayer, 0, @as(usize, B) * h * 2, stream.handle), "memset");
        try drv.check(drv.api.cuMemsetD8Async(eng.sc.residual, 0, @as(usize, B) * h * 4, stream.handle), "memset");
        // Warmup GPU from P8 -> P0 boost clocks (~100ms of real GEMM work)
        for (0..200) |_| {
            try q4_ops.launchGemm(stream, eng.sc.normed, qw.lm_head.mma, qw.lm_head.so, eng.sc.logits, B, vocab, h, true);
        }
        try stream.synchronize();

        var t0 = std.Io.Clock.awake.now(io);
        for (0..iters) |_| try q4_ops.launchQkvgEx(stream, eng.sc.normed, ly.q_proj.mma, ly.q_proj.so, eng.sc.q, q_dim, ly.k_proj.mma, ly.k_proj.so, eng.sc.k, kv_dim, ly.v_proj.mma, ly.v_proj.so, eng.sc.v, kv_dim, ly.gate_proj.mma, ly.gate_proj.so, eng.sc.gate, q_dim, eng.sc.q4_splitk, B, h, 4);
        try stream.synchronize();
        const qkvg_ms = elapsedMs(io, t0) / @as(f64, iters);

        t0 = std.Io.Clock.awake.now(io);
        for (0..iters) |_| try q4_ops.launchGemmEx(stream, eng.sc.attn_out, ly.o_proj.mma, ly.o_proj.so, eng.sc.sublayer, eng.sc.q4_splitk, B, h, q_dim, false, 4);
        try stream.synchronize();
        const o_ms = elapsedMs(io, t0) / @as(f64, iters);

        t0 = std.Io.Clock.awake.now(io);
        for (0..iters) |_| try q4_ops.launchGateUpSwiglu(stream, eng.sc.normed, ly.mlp_gate_proj.mma, ly.mlp_gate_proj.so, ly.mlp_up_proj.mma, ly.mlp_up_proj.so, eng.sc.mlp_act, B, inter, h);
        try stream.synchronize();
        const gu_ms = elapsedMs(io, t0) / @as(f64, iters);

        t0 = std.Io.Clock.awake.now(io);
        for (0..iters) |_| try q4_ops.launchGemmEx(stream, eng.sc.mlp_act, ly.mlp_down_proj.mma, ly.mlp_down_proj.so, eng.sc.sublayer, eng.sc.q4_splitk, B, h, inter, false, 8);
        try stream.synchronize();
        const dn_ms = elapsedMs(io, t0) / @as(f64, iters);

        t0 = std.Io.Clock.awake.now(io);
        for (0..iters) |_| try q4_ops.launchGemm(stream, eng.sc.normed, qw.lm_head.mma, qw.lm_head.so, eng.sc.logits, B, vocab, h, true);
        try stream.synchronize();
        const lm_ms = elapsedMs(io, t0) / @as(f64, iters);

        t0 = std.Io.Clock.awake.now(io);
        for (0..iters) |_| try q4_ops.launchPostNormResidualFused(stream, B, eng.sc.residual, eng.sc.sublayer, ly.post_feedforward_layernorm, 0, 0.0, drafter.taps_buf, 5, 0, ly.input_layernorm, eng.sc.normed, h, 1e-8, 1e-5, true, .bf16);
        try stream.synchronize();
        const norm_ms = elapsedMs(io, t0) / @as(f64, iters);

        // Also time full DFlash-2 draft body and context update!
        try drafter.runDraft(stream, &wts, 0, 100, 64, eng.sc.ids, eng.sc.positions, true);
        try stream.synchronize();
        t0 = std.Io.Clock.awake.now(io);
        for (0..iters) |_| try drafter.runDraft(stream, &wts, 0, 100, 64, eng.sc.ids, eng.sc.positions, true);
        try stream.synchronize();
        const df_ms = elapsedMs(io, t0) / @as(f64, iters);

        t0 = std.Io.Clock.awake.now(io);
        for (0..iters) |_| try drafter.encodeContextUpdate(stream, 0, 6, eng.sc.positions);
        try stream.synchronize();
        const ctx_ms = elapsedMs(io, t0) / @as(f64, iters);

        const b_qkvg: f64 = 58220544.0 * 0.515625;
        const b_o: f64 = 27262976.0 * 0.515625;
        const b_gu: f64 = 265814016.0 * 0.515625;
        const b_dn: f64 = 132907008.0 * 0.515625;
        const b_lm: f64 = 1344831488.0 * 0.515625;
        std.debug.print("[PROFILE M=16 (52L projection)]\n", .{});
        std.debug.print("  qkvg:     {d:.3} ms/L x52 = {d:.2} ms ({d:.0} GB/s)\n", .{ qkvg_ms, qkvg_ms * 52, (b_qkvg / 1e9) / (qkvg_ms / 1e3) });
        std.debug.print("  o_proj:   {d:.3} ms/L x52 = {d:.2} ms ({d:.0} GB/s)\n", .{ o_ms, o_ms * 52, (b_o / 1e9) / (o_ms / 1e3) });
        std.debug.print("  gate_up:  {d:.3} ms/L x52 = {d:.2} ms ({d:.0} GB/s)\n", .{ gu_ms, gu_ms * 52, (b_gu / 1e9) / (gu_ms / 1e3) });
        std.debug.print("  down:     {d:.3} ms/L x52 = {d:.2} ms ({d:.0} GB/s)\n", .{ dn_ms, dn_ms * 52, (b_dn / 1e9) / (dn_ms / 1e3) });
        std.debug.print("  lm_head:  {d:.3} ms x1  = {d:.2} ms ({d:.0} GB/s)\n", .{ lm_ms, lm_ms, (b_lm / 1e9) / (lm_ms / 1e3) });
        std.debug.print("  norms:    {d:.3} ms/L x104= {d:.2} ms\n", .{ norm_ms, norm_ms * 104 });
        std.debug.print("  df_draft: {d:.3} ms/round (Graph)\n", .{df_ms});
        std.debug.print("  df_ctx:   {d:.3} ms/round (6 rows)\n", .{ctx_ms});
        const tot = (qkvg_ms + o_ms + gu_ms + dn_ms) * 52 + lm_ms + norm_ms * 104 + df_ms + ctx_ms;
        std.debug.print("  SUM (excl attn): {d:.2} ms/round\n", .{tot});

        // Measure ACTUAL graphed full target verify (52L + attn + lm_head) vs graphed df_draft vs graphed df_ctx!
        const p_arr = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115 };
        try kv.resetSlot(stream, 0);
        eng.drafter = drafter;
        _ = try eng.prefill(0, 0, &p_arr);
        var drafts_tmp: [15]u32 = undefined;
        var picks_tmp: [16]mg.forward.Pick = undefined;
        // Warmup graphs
        _ = try eng.speculativeRound(0, 16, 100, &drafts_tmp, &picks_tmp);
        try stream.synchronize();

        // Time 30 full speculativeRound calls (host + graph + dtoh + ctx)
        t0 = std.Io.Clock.awake.now(io);
        for (0..30) |r| {
            _ = try eng.speculativeRound(0, 16 + r, 100, &drafts_tmp, &picks_tmp);
        }
        try stream.synchronize();
        const full_round_ms = elapsedMs(io, t0) / 30.0;

        // Time pure GPU combined graph replay (ZERO sync, ZERO dtoh, ZERO ctx!)
        const key_comb = mg.graph.Key{ .slot = 0, .rows = 16, .emit_from = 0, .emit_count = 16, .has_taps = true, .has_cvec = false, .combined_draft = true };
        var comb_ms: f64 = 0;
        for (&eng.graphs.entries) |*en| {
            if (en.valid and std.meta.eql(en.key, key_comb)) {
                t0 = std.Io.Clock.awake.now(io);
                for (0..30) |_| try en.exec.launchOn(stream);
                try stream.synchronize();
                comb_ms = elapsedMs(io, t0) / 30.0;
            }
        }

        // Time 30 target-only M=16 forward graph replays (ZERO drafter!)
        try eng.forwardChains(&.{.{ .slot = 0, .p0 = 16, .tokens = &p_arr }}, 0, 16);
        try stream.synchronize();
        const key_tgt = mg.graph.Key{ .slot = 0, .rows = 16, .emit_from = 0, .emit_count = 16, .has_taps = true, .has_cvec = false, .combined_draft = false };
        var tgt_ms: f64 = 0;
        for (&eng.graphs.entries) |*en| {
            if (en.valid and std.meta.eql(en.key, key_tgt)) {
                t0 = std.Io.Clock.awake.now(io);
                for (0..30) |_| try en.exec.launchOn(stream);
                try stream.synchronize();
                tgt_ms = elapsedMs(io, t0) / 30.0;
            }
        }

        // Time 30 graphed df_draft replays (pure GPU)
        try drafter.runDraft(stream, &wts, 0, 100, 16, eng.sc.ids, eng.sc.positions, true);
        try stream.synchronize();
        const key_df: mg.dflash2.DraftGraphKey = .{ .slot = 0, .verify_ids = eng.sc.ids, .verify_pos = eng.sc.positions, .use_tree = false };
        const df_entry = drafter.draft_graphs.find(key_df).?;
        t0 = std.Io.Clock.awake.now(io);
        for (0..30) |_| try df_entry.exec.launchOn(stream);
        try stream.synchronize();
        const df_pure_ms = elapsedMs(io, t0) / 30.0;

        // Time 30 graphed df_ctx(9 rows) replays (pure GPU)
        try drafter.encodeContextUpdate(stream, 0, 9, eng.sc.positions);
        try stream.synchronize();
        const key_ctx: mg.dflash2.CtxGraphKey = .{ .slot = 0, .row_off = 0, .rows = 9, .pos_dev = eng.sc.positions };
        const ctx_entry = drafter.ctx_graphs.find(key_ctx).?;
        t0 = std.Io.Clock.awake.now(io);
        for (0..30) |_| try ctx_entry.exec.launchOn(stream);
        try stream.synchronize();
        const ctx9_ms = elapsedMs(io, t0) / 30.0;

        // Time 1 chunk of 512-tok prefill: target vs df_ctx(512)
        const p512 = try a.alloc(u32, 512);
        defer a.free(p512);
        @memset(p512, 100);
        try kv.resetSlot(stream, 0);
        t0 = std.Io.Clock.awake.now(io);
        try eng.forwardChains(&.{.{ .slot = 0, .p0 = 0, .tokens = p512 }}, 511, 1);
        try stream.synchronize();
        const pf512_tgt_ms = elapsedMs(io, t0);
        t0 = std.Io.Clock.awake.now(io);
        try drafter.encodeContextUpdate(stream, 0, 512, eng.sc.positions);
        try stream.synchronize();
        const pf512_ctx_ms = elapsedMs(io, t0);

        std.debug.print("[GRAPHED REAL BREAKDOWN (pos=16..46)]\n", .{});
        std.debug.print("  target_52L_graph: {d:.3} ms\n", .{tgt_ms});
        std.debug.print("  df_draft_graph:   {d:.3} ms\n", .{df_pure_ms});
        std.debug.print("  combined_graph:   {d:.3} ms (tgt+df={d:.3} ms)\n", .{ comb_ms, tgt_ms + df_pure_ms });
        std.debug.print("  df_ctx_9_graph:   {d:.3} ms\n", .{ctx9_ms});
        std.debug.print("  full_specRound:   {d:.3} ms (host+sync+dtoh gap = {d:.3} ms!)\n", .{ full_round_ms, full_round_ms - comb_ms - ctx9_ms });
        std.debug.print("[PREFILL 512-TOK BREAKDOWN]\n", .{});
        std.debug.print("  target_52L (512): {d:.1} ms ({d:.0} tok/s)\n", .{ pf512_tgt_ms, 512000.0 / pf512_tgt_ms });
        std.debug.print("  df_ctx     (512): {d:.1} ms\n", .{pf512_ctx_ms});
        std.debug.print("  combined   (512): {d:.1} ms ({d:.0} tok/s)\n", .{ pf512_tgt_ms + pf512_ctx_ms, 512000.0 / (pf512_tgt_ms + pf512_ctx_ms) });
        return;
    }

    const default_prompt = [_]u32{ 200000, 128000, 3923, 374, 220, 2206, 3115, 220, 777, 30 };
    const loaded_prompt: ?[]u32 = if (prompt_file) |pf| try loadPromptFile(a, io, pf) else null;
    defer if (loaded_prompt) |lp| a.free(lp);
    const prompt: []const u32 = loaded_prompt orelse &default_prompt;
    std.debug.print("[PROMPT] len={d} tokens, max_new={d}\n", .{ prompt.len, max_new });

    const serial_toks = try a.alloc(u32, max_new);
    defer a.free(serial_toks);
    if (!skip_serial) {
        try kv.resetSlot(stream, 0);
        eng.drafter = null;
        const t_pf0 = std.Io.Clock.awake.now(io);
        const first_serial = try eng.prefill(0, 0, prompt);
        const pf_ms = elapsedMs(io, t_pf0);
        serial_toks[0] = first_serial.token;
        const t_s0 = std.Io.Clock.awake.now(io);
        var pos: u64 = prompt.len;
        for (1..max_new) |i| {
            const pk = try eng.decodeStep(0, pos, serial_toks[i - 1]);
            serial_toks[i] = pk.token;
            pos += 1;
        }
        const serial_ms = elapsedMs(io, t_s0);
        const pf_tps = @as(f64, @floatFromInt(prompt.len)) / (pf_ms / 1000.0);
        const serial_tps = @as(f64, @floatFromInt(max_new - 1)) / (serial_ms / 1000.0);
        std.debug.print("[SERIAL M=1 Graph] prefill={d} toks in {d:.1}ms ({d:.1} tok/s) | decode={d} toks in {d:.1}ms ({d:.2} tok/s) | captures={d} replays={d}\n", .{
            prompt.len, pf_ms, pf_tps, max_new - 1, serial_ms, serial_tps, eng.graphs.captures, eng.graphs.replays,
        });
    }

    const draft_toks = try a.alloc(u32, max_new + 32);
    defer a.free(draft_toks);
    try kv.resetSlot(stream, 0);
    eng.drafter = drafter;
    const t_dpf0 = std.Io.Clock.awake.now(io);
    const first_df = try eng.prefill(0, 0, prompt);
    const dpf_ms = elapsedMs(io, t_dpf0);
    const dpf_tps = @as(f64, @floatFromInt(prompt.len)) / (dpf_ms / 1000.0);
    if (!skip_serial and first_df.token != serial_toks[0]) {
        std.debug.print("FIRST TOKEN MISMATCH: serial={d} vs draft={d}\n", .{ serial_toks[0], first_df.token });
        return error.ParityMismatch;
    }
    draft_toks[0] = first_df.token;
    var gen: usize = 1;
    var pos: u64 = prompt.len;
    var rounds: usize = 0;
    var drafts_buf: [16]u32 = undefined;
    var picks_buf: [16]mg.forward.Pick = undefined;

    const t_d0 = std.Io.Clock.awake.now(io);
    var t_warm = t_d0;
    var gen_after_warm: usize = 0;
    var rounds_after_warm: usize = 0;
    while (gen < max_new) {
        if (rounds == 2) {
            t_warm = std.Io.Clock.awake.now(io);
            gen_after_warm = gen;
            rounds_after_warm = rounds;
        }
        const acc = try eng.speculativeRound(0, pos, draft_toks[gen - 1], &drafts_buf, &picks_buf);
        for (0..acc) |k| {
            if (gen < max_new) {
                draft_toks[gen] = picks_buf[k].token;
                gen += 1;
            }
        }
        pos += acc;
        rounds += 1;
    }
    try stream.synchronize();
    const total_df_ms = elapsedMs(io, t_d0);
    const steady_ms = if (rounds > 2) elapsedMs(io, t_warm) else total_df_ms;
    const steady_toks = if (rounds > 2) gen - gen_after_warm else gen - 1;
    const steady_rounds = if (rounds > 2) rounds - rounds_after_warm else rounds;

    var diffs: usize = 0;
    if (!skip_serial) {
        for (0..max_new) |i| {
            if (serial_toks[i] != draft_toks[i]) {
                if (diffs < 8) std.debug.print("DIFF at {d}: serial={d} draft={d}\n", .{ i, serial_toks[i], draft_toks[i] });
                diffs += 1;
            }
        }
    }
    const steady_tps = @as(f64, @floatFromInt(steady_toks)) / (steady_ms / 1000.0);
    const ms_per_round = steady_ms / @as(f64, @floatFromInt(@max(steady_rounds, 1)));
    const acc_per_round = @as(f64, @floatFromInt(steady_toks)) / @as(f64, @floatFromInt(@max(steady_rounds, 1)));
    std.debug.print("[DFLASH2 M=16 Graph] prefill={d:.1}ms ({d:.1} tok/s) | diffs={d}/{d} | total={d:.1}ms | steady={d} toks/{d} rounds = {d:.2} tok/s ({d:.2} ms/round, {d:.2} tok/round)\n", .{
        dpf_ms, dpf_tps, diffs, max_new, total_df_ms, steady_toks, steady_rounds, steady_tps, ms_per_round, acc_per_round,
    });
    std.debug.print("TOKENS:", .{});
    for (draft_toks[0..max_new]) |t| std.debug.print(" {d}", .{t});
    std.debug.print("\n", .{});
    if (!skip_serial and diffs != 0) return error.ParityMismatch;
}
