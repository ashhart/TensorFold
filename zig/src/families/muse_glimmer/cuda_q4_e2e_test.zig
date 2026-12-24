//! Whole-engine fractional_q4 exact-byte parity tests across B=1..65, tails, grouped verify, greedy, and sampled draws.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kernels = @import("cuda_kernels.zig");
const q4k = @import("cuda_q4_kernels.zig");
const q4_mod = @import("cuda_q4.zig");
const q4_fwd = @import("cuda_q4_forward.zig");
const wts_mod = @import("cuda_weights.zig");
const kv_mod = @import("cuda_kv.zig");
const lin_mod = @import("cuda_linear.zig");
const fwd = @import("cuda_forward.zig");
const be_mod = @import("cuda_backend.zig");
const ref = @import("cuda_ref.zig");
const fake_mod = @import("cuda_q4_fake_gpu_test.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;

const SynthQ4 = struct {
    const layers = 2;
    const hidden = 2048;
    const heads = 16;
    const kv_heads = 2;
    const head_dim = 128;
    const inter = 2048;
    const vocab = 256;
    const active_cols = 8;

    fn makeConfig() Config {
        var c: Config = .{
            .layers = layers,
            .hidden = hidden,
            .heads = heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
            .intermediate = inter,
            .vocab = vocab,
            .max_position = 512,
            .sliding_window = 24,
            .rms_norm_eps = 1e-5,
            .post_norm_eps = 1e-8,
            .qk_scale_factor = 3.87,
            .output_multiplier = 0.25,
            .final_logit_softcapping = 20.0,
            .dtype = .bf16,
            .quant = .fractional_q4,
        };
        c.layer_kind[0] = .sliding;
        c.layer_kind[1] = .full;
        c.layer_theta[0] = 500000.0;
        c.layer_theta[1] = 0.0;
        return c;
    }

    fn allocNorm(gpa: std.mem.Allocator, d: *const cuda.Driver, bufs: *std.ArrayList(DeviceBuffer), seed: usize, base: f32) !u64 {
        const host = try gpa.alloc(u16, hidden);
        defer gpa.free(host);
        for (host, 0..) |*slot, i| {
            const delta: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + seed * 31) % 19)) - 9)) * 0.02;
            slot.* = ref.store16(base + delta, .bf16);
        }
        var b = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(host));
        errdefer b.free();
        try bufs.append(gpa, b);
        return b.ptr;
    }

    // Plant non-associative FP32 group cancellation (+2.0 in grp 0, ~1e-6 in grp 1, -2.0 in grp 2) across K >= 2048.
    fn allocMat(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        s: cuda.Stream,
        q4_ops: *const q4k.Q4Ops,
        bufs: *std.ArrayList(DeviceBuffer),
        n: usize,
        k: usize,
        seed: usize,
        keep_cols: usize,
    ) !q4_mod.Q4Mat {
        const hk = k / 2;
        const ng = k / 256;
        const pk = try gpa.alloc(u8, n * hk);
        defer gpa.free(pk);
        const sc = try gpa.alloc(u16, n * ng);
        defer gpa.free(sc);
        const of = try gpa.alloc(u16, n * ng);
        defer gpa.free(of);
        @memset(pk, 0);
        @memset(sc, 0);
        @memset(of, 0);

        const cols: usize = @min(n, keep_cols);
        for (0..cols) |r| {
            for (0..ng) |grp| {
                const is_big_pos = (grp == 0);
                const is_big_neg = (grp == 2);
                const scale_f: f32 = if (is_big_pos)
                    0.5
                else if (is_big_neg)
                    -0.5
                else
                    0.000015 + @as(f32, @floatFromInt((r + grp + seed) % 5)) * 0.000004;
                const off_f: f32 = if (is_big_pos or is_big_neg) -7.0 else -6.5;
                sc[r * ng + grp] = @bitCast(@as(f16, @floatCast(scale_f)));
                of[r * ng + grp] = @bitCast(@as(f16, @floatCast(off_f)));
                for (0..128) |bi| {
                    const idx = (grp << 7) + bi;
                    const q0: u8 = if (is_big_pos or is_big_neg) 15 else @intCast((r * 13 + idx * 7 + seed) & 0xF);
                    const q1: u8 = if (is_big_pos or is_big_neg) 15 else @intCast((r * 11 + idx * 5 + seed + 3) & 0xF);
                    pk[r * hk + idx] = q0 | (q1 << 4);
                }
            }
        }

        var d_pk = try DeviceBuffer.fromHost(d, pk);
        defer d_pk.free();
        var d_sc = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sc));
        defer d_sc.free();
        var d_of = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(of));
        defer d_of.free();

        const n_pad = (n + 7) & ~@as(usize, 7);
        var mma_buf = try DeviceBuffer.alloc(d, n_pad * hk);
        errdefer mma_buf.free();
        var so_buf = try DeviceBuffer.alloc(d, n_pad * ng * 4);
        errdefer so_buf.free();
        try q4_ops.launchRepackMma(s, d_pk.ptr, d_sc.ptr, d_of.ptr, mma_buf.ptr, so_buf.ptr, 0, @intCast(n), @intCast(n), @intCast(k));
        try bufs.append(gpa, mma_buf);
        errdefer _ = bufs.pop();
        try bufs.append(gpa, so_buf);
        return .{ .mma = mma_buf.ptr, .so = so_buf.ptr, .n = @intCast(n), .k = @intCast(k) };
    }

    fn buildWeights(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, q4_ops: *const q4k.Q4Ops) !wts_mod.Weights {
        const cfg = makeConfig();
        var qw: q4_mod.Q4Weights = .{ .gpa = gpa };
        errdefer qw.deinit();

        const hk = hidden / 2;
        const ng = hidden / 256;
        const emb_pk = try gpa.alloc(u8, vocab * hk);
        defer gpa.free(emb_pk);
        const emb_sc = try gpa.alloc(u16, vocab * ng);
        defer gpa.free(emb_sc);
        const emb_of = try gpa.alloc(u16, vocab * ng);
        defer gpa.free(emb_of);
        for (0..vocab) |tok| {
            for (0..ng) |g| {
                emb_sc[tok * ng + g] = @bitCast(@as(f16, @floatCast(0.08 + @as(f32, @floatFromInt((tok + g) % 7)) * 0.01)));
                emb_of[tok * ng + g] = @bitCast(@as(f16, @floatCast(-7.5)));
            }
            for (0..hk) |bi| {
                const q0: u8 = @intCast((tok * 17 + bi * 3 + 1) & 0xF);
                const q1: u8 = @intCast((tok * 29 + bi * 7 + 5) & 0xF);
                emb_pk[tok * hk + bi] = q0 | (q1 << 4);
            }
        }
        var b_ep = try DeviceBuffer.fromHost(d, emb_pk);
        errdefer b_ep.free();
        try qw.buffers.append(gpa, b_ep);
        var b_es = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(emb_sc));
        errdefer b_es.free();
        try qw.buffers.append(gpa, b_es);
        var b_eo = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(emb_of));
        errdefer b_eo.free();
        try qw.buffers.append(gpa, b_eo);
        qw.embed = .{ .packed_ptr = b_ep.ptr, .scale_ptr = b_es.ptr, .offset_ptr = b_eo.ptr, .vocab = vocab, .hidden = hidden };
        qw.final_norm = try allocNorm(gpa, d, &qw.buffers, 99, 1.1);
        qw.lm_head = try allocMat(gpa, d, s, q4_ops, &qw.buffers, vocab, hidden, 77, 48);

        qw.layers = try gpa.alloc(q4_mod.Q4LayerWeights, layers);
        @memset(qw.layers, .{});
        const q_dim = heads * head_dim;
        const kv_dim = kv_heads * head_dim;
        for (qw.layers, 0..) |*ly, li| {
            const base = li * 20 + 1;
            ly.input_layernorm = try allocNorm(gpa, d, &qw.buffers, base + 1, 0.0);
            ly.post_attention_layernorm = try allocNorm(gpa, d, &qw.buffers, base + 2, 0.4);
            ly.pre_feedforward_layernorm = try allocNorm(gpa, d, &qw.buffers, base + 3, 0.0);
            ly.post_feedforward_layernorm = try allocNorm(gpa, d, &qw.buffers, base + 4, 0.4);
            ly.q_proj = try allocMat(gpa, d, s, q4_ops, &qw.buffers, q_dim, hidden, base + 5, active_cols);
            ly.k_proj = try allocMat(gpa, d, s, q4_ops, &qw.buffers, kv_dim, hidden, base + 6, active_cols);
            ly.v_proj = try allocMat(gpa, d, s, q4_ops, &qw.buffers, kv_dim, hidden, base + 7, active_cols);
            ly.gate_proj = try allocMat(gpa, d, s, q4_ops, &qw.buffers, q_dim, hidden, base + 8, active_cols);
            ly.o_proj = try allocMat(gpa, d, s, q4_ops, &qw.buffers, hidden, q_dim, base + 9, active_cols);
            ly.mlp_gate_proj = try allocMat(gpa, d, s, q4_ops, &qw.buffers, inter, hidden, base + 10, active_cols);
            ly.mlp_up_proj = try allocMat(gpa, d, s, q4_ops, &qw.buffers, inter, hidden, base + 11, active_cols);
            ly.mlp_down_proj = try allocMat(gpa, d, s, q4_ops, &qw.buffers, hidden, inter, base + 12, active_cols);
        }

        var w: wts_mod.Weights = undefined;
        w = .{ .gpa = gpa, .config = cfg, .q4 = qw };
        return w;
    }

    fn readAllLogitsTiled(eng: *fwd.Engine, total_rows: usize, dst: []f32) !void {
        var off: usize = 0;
        while (off < total_rows) {
            const take: usize = @min(layout.logit_tile_rows, total_rows - off);
            try q4_fwd.projectLogitTileOnly(eng, off, take);
            try eng.readLogits(take, dst[off * vocab ..][0 .. take * vocab]);
            off += take;
        }
    }
};

test "muse_glimmer Q4 whole-engine exact-byte logits and KV across B=1,16,32,64 and tails" {
    const fake_img align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var gpu = try fake_mod.Q4FakeGpu.init(t.allocator);
    defer {
        gpu.expectClean() catch @panic("Q4FakeGpu leaked device or pinned host resources");
        gpu.deinit();
    }
    var ops = try kernels.Ops.loadImages(&gpu.drv, &fake_img, &fake_img);
    defer ops.unload();
    var q4_ops = try q4k.Q4Ops.loadImage(&gpu.drv, &ops, &fake_img);
    defer q4_ops.unload();
    var stream = try cuda.Stream.init(&gpu.drv, false);
    defer stream.deinit();
    var w = try SynthQ4.buildWeights(t.allocator, &gpu.drv, stream, &q4_ops);
    defer w.deinit();

    var dummy_lin: lin_mod.LinearRunner = undefined;
    var kv = try kv_mod.KvCache.init(t.allocator, &gpu.drv, stream, &w.config, 160, 2, 128);
    defer kv.deinit();
    var eng = try fwd.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w, &kv, &dummy_lin, 128);
    defer eng.deinit();
    try eng.attachTurbo(&q4_ops, false);

    var bad_buf: [17 * SynthQ4.vocab]f32 = undefined;
    try t.expectError(error.BadWindow, eng.readLogits(17, &bad_buf));

    // Negative control: unsplit m=32 (req_splits=1) diverges from Split-K=8 on planted cancellation weights.
    const ly0 = w.q4.?.layers[0];
    const x_host = try t.allocator.alloc(u16, 32 * SynthQ4.hidden);
    defer t.allocator.free(x_host);
    for (x_host, 0..) |*slot, i| slot.* = ref.store16(1.0 + @as(f32, @floatFromInt(i % 13)) * 0.03125, .bf16);
    var x_test = try DeviceBuffer.fromHost(&gpu.drv, std.mem.sliceAsBytes(x_host));
    defer x_test.free();
    var out_sp8 = try DeviceBuffer.alloc(&gpu.drv, 32 * SynthQ4.hidden * 4);
    defer out_sp8.free();
    var out_sp1 = try DeviceBuffer.alloc(&gpu.drv, 32 * SynthQ4.hidden * 4);
    defer out_sp1.free();
    try q4_ops.launchGemmExRows(stream, x_test.ptr, ly0.o_proj.mma, ly0.o_proj.so, out_sp8.ptr, eng.sc.q4_splitk, 32, SynthQ4.hidden, SynthQ4.hidden, true, 8, 32);
    try q4_ops.launchGemmExRows(stream, x_test.ptr, ly0.o_proj.mma, ly0.o_proj.so, out_sp1.ptr, eng.sc.q4_splitk, 32, SynthQ4.hidden, SynthQ4.hidden, true, 1, 32);
    const b_sp8 = try t.allocator.alloc(u8, 32 * SynthQ4.hidden * 4);
    defer t.allocator.free(b_sp8);
    const b_sp1 = try t.allocator.alloc(u8, 32 * SynthQ4.hidden * 4);
    defer t.allocator.free(b_sp1);
    try cuda.memory.download(&gpu.drv, out_sp8.ptr, b_sp8);
    try cuda.memory.download(&gpu.drv, out_sp1.ptr, b_sp1);
    try t.expect(!std.mem.eql(u8, b_sp8, b_sp1));

    const prompt = [_]u32{ 3, 17, 41 };
    var seq: [65]u32 = undefined;
    for (&seq, 0..) |*tok, i| tok.* = @intCast((i * 19 + 7) % SynthQ4.vocab);

    // B=1 serial plain decode oracle: capture all 65 rows of exact FP32 logits, argmax picks, and per-B KV snapshots.
    try kv.resetSlot(stream, 0);
    _ = try eng.prefill(0, 0, &prompt);
    const ref_logits = try t.allocator.alloc(f32, 65 * SynthQ4.vocab);
    defer t.allocator.free(ref_logits);
    var ref_picks: [65]fwd.Pick = undefined;
    const widths = [_]usize{ 16, 19, 32, 37, 64, 65 };
    var ref_kvs: [widths.len][]u8 = undefined;
    const kv_len: usize = @intCast(kv.plan.stream_bytes);
    for (&ref_kvs) |*buf| buf.* = try t.allocator.alloc(u8, kv_len);
    defer for (ref_kvs) |buf| t.allocator.free(buf);

    for (0..65) |i| {
        ref_picks[i] = try eng.decodeStep(0, prompt.len + i, seq[i]);
        try eng.readLogits(1, ref_logits[i * SynthQ4.vocab ..][0..SynthQ4.vocab]);
        for (widths, 0..) |bw, wi| {
            if (i + 1 == bw) try cuda.memory.download(&gpu.drv, kv.stream_bufs[0].ptr, ref_kvs[wi]);
        }
    }

    const got_logits = try t.allocator.alloc(f32, 65 * SynthQ4.vocab);
    defer t.allocator.free(got_logits);
    const got_kv = try t.allocator.alloc(u8, kv_len);
    defer t.allocator.free(got_kv);
    var got_picks: [65]fwd.Pick = undefined;

    for (widths, 0..) |bw, wi| {
        try kv.resetSlot(stream, 1);
        _ = try eng.prefill(1, 0, &prompt);
        try eng.forwardChains(&.{.{ .slot = 1, .p0 = prompt.len, .tokens = seq[0..bw] }}, 0, bw);
        try eng.readPicks(got_picks[0..bw]);
        for (0..bw) |r| {
            try t.expectEqual(ref_picks[r].token, got_picks[r].token);
            try t.expectEqual(ref_picks[r].nonfinite, got_picks[r].nonfinite);
        }
        try SynthQ4.readAllLogitsTiled(&eng, bw, got_logits[0 .. bw * SynthQ4.vocab]);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_logits[0 .. bw * SynthQ4.vocab]), std.mem.sliceAsBytes(got_logits[0 .. bw * SynthQ4.vocab]));
        try cuda.memory.download(&gpu.drv, kv.stream_bufs[1].ptr, got_kv);
        try t.expectEqualSlices(u8, ref_kvs[wi], got_kv);
    }
}

test "muse_glimmer Q4 backend verify: plain, B=16..64, tails, grouped windows, greedy and sampled" {
    const fake_img align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var gpu = try fake_mod.Q4FakeGpu.init(t.allocator);
    defer {
        gpu.expectClean() catch @panic("Q4FakeGpu leaked backend resources");
        gpu.deinit();
    }
    var ops = try kernels.Ops.loadImages(&gpu.drv, &fake_img, &fake_img);
    defer ops.unload();
    var q4_ops = try q4k.Q4Ops.loadImage(&gpu.drv, &ops, &fake_img);
    defer q4_ops.unload();
    var stream = try cuda.Stream.init(&gpu.drv, false);
    defer stream.deinit();
    var w = try SynthQ4.buildWeights(t.allocator, &gpu.drv, stream, &q4_ops);
    defer w.deinit();

    var dummy_lin: lin_mod.LinearRunner = undefined;
    var kv = try kv_mod.KvCache.init(t.allocator, &gpu.drv, stream, &w.config, 320, 4, 128);
    defer kv.deinit();
    var eng = try fwd.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w, &kv, &dummy_lin, 128);
    defer eng.deinit();
    try eng.attachTurbo(&q4_ops, false);
    var mg = try be_mod.MuseGlimmer.init(t.allocator, &gpu.drv, &eng);
    defer mg.deinit();
    try t.expect(mg.topk != null);
    try t.expectEqual(@as(usize, 16), mg.topk.?.max_rows);
    const b = mg.backend();

    const prompts = [3][4]u32{
        .{ 2, 11, 23, 37 },
        .{ 5, 19, 43, 61 },
        .{ 9, 29, 53, 71 },
    };
    const samplings = [3]?lanes.Sampling{
        null,
        .{ .temperature = 0.8, .top_k = 8, .top_p = 0.9, .min_p = 0.0, .seed = 77 },
        .{ .temperature = 0.8, .top_k = 0, .top_p = 0.9, .min_p = 0.0, .seed = 77 },
    };
    var feeds: [3][64]u32 = undefined;
    for (0..3) |si| {
        for (0..64) |i| feeds[si][i] = @intCast((i * 23 + si * 41 + 13) % SynthQ4.vocab);
    }

    // Default plain execution (first + 64 sequential queue/read steps) across greedy, TopkSampler, and host drawToken.
    var plain_first: [3]u32 = undefined;
    var plain_draws: [3][64]u32 = undefined;
    const kv_len: usize = @intCast(kv.plan.stream_bytes);
    var plain_kv_64: [3][]u8 = undefined;
    var plain_kv_grp2: [2][]u8 = undefined;
    var plain_kv_grp: [3][]u8 = undefined;
    const grp2_lens = [2]usize{ 19, 21 };
    const grp_lens = [3]usize{ 17, 22, 25 };
    for (0..3) |si| {
        plain_kv_64[si] = try t.allocator.alloc(u8, kv_len);
        plain_kv_grp[si] = try t.allocator.alloc(u8, kv_len);
    }
    for (0..2) |si| plain_kv_grp2[si] = try t.allocator.alloc(u8, kv_len);
    defer {
        for (0..3) |si| {
            t.allocator.free(plain_kv_64[si]);
            t.allocator.free(plain_kv_grp[si]);
        }
        for (0..2) |si| t.allocator.free(plain_kv_grp2[si]);
    }

    for (0..3) |si| {
        for (0..4) |sl| try kv.resetSlot(stream, sl);
        var st = try lanes.Stream.init(t.allocator, .{ .id = "s", .prompt = &prompts[si], .max_new = 128, .sampling = samplings[si] });
        defer st.deinit(t.allocator);
        try b.vtable.prefill(b.ptr, &st);
        const slot = mg.lanes_map.getPtr(&st).?.slot;
        plain_first[si] = try b.vtable.read(b.ptr, try b.vtable.first(b.ptr, &st, prompts[si].len));
        for (0..64) |step| {
            const h = try b.vtable.queue(b.ptr, &st, .{ .value = feeds[si][step] }, prompts[si].len + 1 + step);
            plain_draws[si][step] = try b.vtable.read(b.ptr, h);
            if (si < 2 and step + 1 == grp2_lens[si]) try cuda.memory.download(&gpu.drv, kv.stream_bufs[slot].ptr, plain_kv_grp2[si]);
            if (step + 1 == grp_lens[si]) try cuda.memory.download(&gpu.drv, kv.stream_bufs[slot].ptr, plain_kv_grp[si]);
        }
        try cuda.memory.download(&gpu.drv, kv.stream_bufs[slot].ptr, plain_kv_64[si]);
        b.vtable.release(b.ptr, &st);
    }

    // Single-stream wide verify at B = 16, 32, 37 (tail), and 64 across all three sampling modes.
    const got_kv = try t.allocator.alloc(u8, kv_len);
    defer t.allocator.free(got_kv);
    var pos_buf: [64]u64 = undefined;
    var path_buf: [64]u32 = undefined;
    for (0..64) |i| path_buf[i] = @intCast(i);

    for (0..3) |si| {
        for ([_]usize{ 16, 32, 37, 64 }) |bw| {
            for (0..4) |sl| try kv.resetSlot(stream, sl);
            var st = try lanes.Stream.init(t.allocator, .{ .id = "sw", .prompt = &prompts[si], .max_new = 128, .sampling = samplings[si] });
            defer st.deinit(t.allocator);
            try b.vtable.prefill(b.ptr, &st);
            const slot = mg.lanes_map.getPtr(&st).?.slot;
            const f0 = try b.vtable.read(b.ptr, try b.vtable.first(b.ptr, &st, prompts[si].len));
            try t.expectEqual(plain_first[si], f0);
            for (0..bw) |r| pos_buf[r] = prompts[si].len + 1 + r;
            var sampled_out: [64]u32 = undefined;
            var drafts_out: [63]u32 = undefined;
            var ver = [_]lanes.backend.Verified{.{ .sampled = sampled_out[0..bw], .drafts = drafts_out[0 .. bw - 1] }};
            const win = [_]lanes.backend.Window{.{
                .stream = &st,
                .pending = feeds[si][0],
                .held = 0,
                .tokens = feeds[si][1..bw],
                .parents = null,
                .positions = pos_buf[0..bw],
            }};
            try b.vtable.verify(b.ptr, &win, &ver);
            try t.expectEqualSlices(u32, plain_draws[si][0..bw], sampled_out[0..bw]);
            try t.expectEqualSlices(u32, feeds[si][1..bw], drafts_out[0 .. bw - 1]);
            try b.vtable.keep(b.ptr, &win, &.{path_buf[0..bw]});
            if (bw == 64) {
                try cuda.memory.download(&gpu.drv, kv.stream_bufs[slot].ptr, got_kv);
                try t.expectEqualSlices(u8, plain_kv_64[si], got_kv);
            }
            b.vtable.release(b.ptr, &st);
        }
    }

    // Grouped multi-stream wide verify: [19, 21] (total = 40) and [17, 22, 25] (total = 64) in one batch.
    {
        for (0..4) |sl| try kv.resetSlot(stream, sl);
        var sts2: [2]lanes.Stream = undefined;
        var sts2_n: usize = 0;
        defer for (sts2[0..sts2_n]) |*st_i| st_i.deinit(t.allocator);
        var g2_pos: [2][21]u64 = undefined;
        var g2_samp: [2][21]u32 = undefined;
        var g2_drf: [2][20]u32 = undefined;
        var g2_wins: [2]lanes.backend.Window = undefined;
        var g2_vers: [2]lanes.backend.Verified = undefined;
        var g2_paths: [2][]const u32 = undefined;
        for (0..2) |si| {
            sts2[si] = try lanes.Stream.init(t.allocator, .{ .id = "sg2", .prompt = &prompts[si], .max_new = 128, .sampling = samplings[si] });
            sts2_n += 1;
            try b.vtable.prefill(b.ptr, &sts2[si]);
            _ = try b.vtable.read(b.ptr, try b.vtable.first(b.ptr, &sts2[si], prompts[si].len));
            const n = grp2_lens[si];
            for (0..n) |r| g2_pos[si][r] = prompts[si].len + 1 + r;
            g2_wins[si] = .{ .stream = &sts2[si], .pending = feeds[si][0], .held = 0, .tokens = feeds[si][1..n], .parents = null, .positions = g2_pos[si][0..n] };
            g2_vers[si] = .{ .sampled = g2_samp[si][0..n], .drafts = g2_drf[si][0 .. n - 1] };
            g2_paths[si] = path_buf[0..n];
        }
        try b.vtable.verify(b.ptr, &g2_wins, &g2_vers);
        try b.vtable.keep(b.ptr, &g2_wins, &g2_paths);
        for (0..2) |si| {
            const n = grp2_lens[si];
            const slot = mg.lanes_map.getPtr(&sts2[si]).?.slot;
            try t.expectEqualSlices(u32, plain_draws[si][0..n], g2_samp[si][0..n]);
            try cuda.memory.download(&gpu.drv, kv.stream_bufs[slot].ptr, got_kv);
            try t.expectEqualSlices(u8, plain_kv_grp2[si], got_kv);
            b.vtable.release(b.ptr, &sts2[si]);
        }
    }
    for (0..4) |sl| try kv.resetSlot(stream, sl);
    var sts: [3]lanes.Stream = undefined;
    var sts_n: usize = 0;
    defer for (sts[0..sts_n]) |*st_i| st_i.deinit(t.allocator);
    var g_pos: [3][25]u64 = undefined;
    var g_samp: [3][25]u32 = undefined;
    var g_drf: [3][24]u32 = undefined;
    var g_wins: [3]lanes.backend.Window = undefined;
    var g_vers: [3]lanes.backend.Verified = undefined;
    var g_paths: [3][]const u32 = undefined;
    for (0..3) |si| {
        sts[si] = try lanes.Stream.init(t.allocator, .{ .id = "sg", .prompt = &prompts[si], .max_new = 128, .sampling = samplings[si] });
        sts_n += 1;
        try b.vtable.prefill(b.ptr, &sts[si]);
        _ = try b.vtable.read(b.ptr, try b.vtable.first(b.ptr, &sts[si], prompts[si].len));
        const n = grp_lens[si];
        for (0..n) |r| g_pos[si][r] = prompts[si].len + 1 + r;
        g_wins[si] = .{
            .stream = &sts[si],
            .pending = feeds[si][0],
            .held = 0,
            .tokens = feeds[si][1..n],
            .parents = null,
            .positions = g_pos[si][0..n],
        };
        g_vers[si] = .{ .sampled = g_samp[si][0..n], .drafts = g_drf[si][0 .. n - 1] };
        g_paths[si] = path_buf[0..n];
    }
    try b.vtable.verify(b.ptr, &g_wins, &g_vers);
    try b.vtable.keep(b.ptr, &g_wins, &g_paths);
    for (0..3) |si| {
        const n = grp_lens[si];
        const slot = mg.lanes_map.getPtr(&sts[si]).?.slot;
        try t.expectEqualSlices(u32, plain_draws[si][0..n], g_samp[si][0..n]);
        try cuda.memory.download(&gpu.drv, kv.stream_bufs[slot].ptr, got_kv);
        try t.expectEqualSlices(u8, plain_kv_grp[si], got_kv);
        b.vtable.release(b.ptr, &sts[si]);
    }

    // Masked draws must project each tile even for greedy streams, using the window's absolute mask row.
    const mask_words = SynthQ4.vocab / 32;
    for (samplings, 0..) |sampling, si| {
        for ([_]usize{ 16, 37 }) |width| {
            for (0..4) |slot| try kv.resetSlot(stream, slot);
            var st = try lanes.Stream.init(t.allocator, .{ .id = "masked", .prompt = &prompts[si], .max_new = 128, .sampling = sampling });
            defer st.deinit(t.allocator);
            try b.vtable.prefill(b.ptr, &st);
            var masks: [64 * mask_words]u32 = @splat(0);
            var expected: [64]u32 = undefined;
            for (0..width) |r| {
                pos_buf[r] = prompts[si].len + 1 + r;
                const token = (plain_draws[si][r] + 1) % SynthQ4.vocab;
                expected[r] = token;
                masks[r * mask_words + token / 32] = @as(u32, 1) << @intCast(token % 32);
            }
            var sampled: [64]u32 = undefined;
            var drafts: [63]u32 = undefined;
            const wins = [_]lanes.backend.Window{.{
                .stream = &st,
                .pending = feeds[si][0],
                .held = 0,
                .tokens = feeds[si][1..width],
                .parents = null,
                .positions = pos_buf[0..width],
                .masks = masks[0 .. width * mask_words],
            }};
            var verified = [_]lanes.backend.Verified{.{ .sampled = sampled[0..width], .drafts = drafts[0 .. width - 1] }};
            try b.vtable.verify(b.ptr, &wins, &verified);
            try t.expectEqualSlices(u32, expected[0..width], sampled[0..width]);
            try t.expectEqualSlices(u32, feeds[si][1..width], drafts[0 .. width - 1]);
            b.vtable.release(b.ptr, &st);
        }
    }
}

test "muse_glimmer dense BF16/FP16 keeps full untiled 128-row logits while Q4 caps at 16 rows" {
    var cfg = SynthQ4.makeConfig();
    cfg.vocab = 202048;
    try t.expectEqual(@as(usize, 16), layout.logitBufferRows(&cfg, 1024));
    const q4_128 = try layout.scratchBytes(&cfg, 128);

    cfg.quant = .none;
    cfg.dtype = .bf16;
    try t.expectEqual(@as(usize, 128), layout.logitBufferRows(&cfg, 1024));
    const bf16_128 = try layout.scratchBytes(&cfg, 128);
    try t.expectEqual(@as(u64, (128 - 16) * cfg.vocab * @sizeOf(f32)), bf16_128 - q4_128);

    cfg.dtype = .fp16;
    try t.expectEqual(@as(usize, 128), layout.logitBufferRows(&cfg, 1024));
}
