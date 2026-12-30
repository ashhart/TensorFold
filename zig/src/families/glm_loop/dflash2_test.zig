//! Host refusal, Metal 3.2 vs Metal 4 NAX parity, boundary tap capture, and DFlash2 GPU tests.
const std = @import("std");
const mtl = @import("metal");
const gl = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn fillBf16(buf: mtl.Buffer, count: usize, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const s = buf.slice(u16, count);
    for (s) |*dst| dst.* = f32ToBf16((rng.float(f32) - 0.5) * 2.0 * scale);
}

fn fillConstBf16(buf: mtl.Buffer, count: usize, val: f32) void {
    @memset(buf.slice(u16, count), f32ToBf16(val));
}

test "glm_loop dflash2: host refusal rejects malformed dims, modes, and OOB buffers with zero dispatches" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var p = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer p.deinit();

    const queue = try device.queue();
    defer queue.deinit();
    const tiny = try device.buffer(256, mtl.ResourceOptions.shared);
    defer tiny.deinit();
    const ref = gl.weights.Ref{ .buf = tiny, .off = 0 };

    // TapStore boundary validation refusals.
    try t.expectError(error.UnsupportedGlmLoopDFlash2, gl.dflash2_taps.TapStore.init(device, 106, 64, 16, 1, &.{}));
    try t.expectError(error.UnsupportedGlmLoopDFlash2, gl.dflash2_taps.TapStore.init(device, 106, 64, 16, 1, &.{ 82, 82 }));
    try t.expectError(error.UnsupportedGlmLoopDFlash2, gl.dflash2_taps.TapStore.init(device, 106, 64, 16, 1, &.{ 88, 82 }));
    try t.expectError(error.UnsupportedGlmLoopDFlash2, gl.dflash2_taps.TapStore.init(device, 106, 64, 16, 1, &.{107}));

    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.serial);
    defer enc.end();

    // Rms & Conv refusals.
    try t.expectError(error.InvalidDispatchDims, p.encodeRms(enc, ref, ref, ref, 0, 64, 1e-5));
    try t.expectError(error.InvalidDispatchDims, p.encodeRms(enc, ref, ref, ref, 1, 64, 0.0));
    try t.expectError(error.BufferOutOfBounds, p.encodeRms(enc, ref, ref, ref, 8, 64, 1e-5));
    try t.expectError(error.InvalidDispatchDims, p.encodeConv(enc, ref, ref, ref, ref, .{ .rows = 0, .width = 64, .block = 8, .groups = 4, .side = 0, .taps = 2, .add_res = 0 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeConv(enc, ref, ref, ref, ref, .{ .rows = 8, .width = 64, .block = 8, .groups = 4, .side = 2, .taps = 2, .add_res = 0 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeConv(enc, ref, ref, ref, ref, .{ .rows = 8, .width = 64, .block = 8, .groups = 4, .side = 0, .taps = 5, .add_res = 0 }));
    try t.expectError(error.BufferOutOfBounds, p.encodeConv(enc, ref, ref, ref, ref, .{ .rows = 8, .width = 64, .block = 8, .groups = 4, .side = 0, .taps = 2, .add_res = 0 }));

    // QK-RoPE refusals.
    try t.expectError(error.InvalidDispatchDims, p.encodeQkRopeKv(enc, ref, ref, ref, ref, ref, tiny, tiny, tiny, .{ .rows = 1, .heads = 4, .kv_heads = 2, .head_dim = 96, .pos0 = 0, .ring = 16, .mode = 1, .eps = 1e-5 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeQkRopeKv(enc, ref, ref, ref, ref, ref, tiny, tiny, tiny, .{ .rows = 1, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .ring = 16, .mode = 2, .eps = 1e-5 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeQkRopeKv(enc, ref, ref, ref, ref, ref, tiny, tiny, tiny, .{ .rows = 1, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .ring = 16, .mode = 1, .eps = 0.0 }));
    try t.expectError(error.BufferOutOfBounds, p.encodeQkRopeKv(enc, ref, ref, ref, ref, ref, tiny, tiny, tiny, .{ .rows = 8, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .ring = 16, .mode = 1, .eps = 1e-5 }));

    // Attention refusals.
    try t.expectError(error.InvalidDispatchDims, p.encodeAttn(enc, ref, tiny, tiny, tiny, tiny, tiny, ref, .{ .rows = 8, .heads = 7, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .hi = 8, .window = 16, .ring = 16, .floor = 0, .blocks = 1, .chunk = 256, .first = 0, .scale = 0.125 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeAttn(enc, ref, tiny, tiny, tiny, tiny, tiny, ref, .{ .rows = 8, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .hi = 8, .window = 16, .ring = 16, .floor = 0, .blocks = 1, .chunk = 256, .first = 0, .scale = std.math.nan(f32) }));
    try t.expectError(error.BufferOutOfBounds, p.encodeAttn(enc, ref, tiny, tiny, tiny, tiny, tiny, ref, .{ .rows = 8, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .hi = 8, .window = 16, .ring = 16, .floor = 0, .blocks = 1, .chunk = 256, .first = 0, .scale = 0.125 }));

    // Linear / TopK / Walk refusals.
    try t.expectError(error.InvalidDispatchDims, p.encodeLinear(&k, enc, ref, ref, ref, 0, 64, 64, false));
    try t.expectError(error.BufferOutOfBounds, p.encodeLinear(&k, enc, ref, ref, ref, 8, 64, 64, false));
    try t.expectError(error.BufferOutOfBounds, p.encodeLinearF32(enc, ref, ref, ref, 8, 64, 64, false));
    try t.expectError(error.InvalidDispatchDims, p.encodeTopk(enc, tiny, tiny, tiny, tiny, tiny, .{ .rows = 1, .vocab = 64, .k = 0, .stride = 64, .chunks = 1 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeTopk(enc, tiny, tiny, tiny, tiny, tiny, .{ .rows = 1, .vocab = 64, .k = 16, .stride = 32, .chunks = 1 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeWalk(enc, tiny, tiny, tiny, ref, ref, tiny, tiny, .{ .slots = 7, .rank = 256, .top = 16, .vocab = 64, .anchor_tok = 0, .inv_t = 0.0 }));
    try t.expectError(error.BufferOutOfBounds, p.encodeWalk(enc, tiny, tiny, tiny, ref, ref, tiny, tiny, .{ .slots = 7, .rank = 256, .top = 16, .vocab = 64, .anchor_tok = 0, .inv_t = 1.0 }));
}

test "glm_loop dflash2: Metal 3.2 vs Metal 4 NAX linear parity and fused round vs separate absorb+block" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var p = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer p.deinit();

    // 1) Metal 3.2 vs Metal 4 NAX BF16->BF16 and BF16->FP32 linear parity at block=8 and slots=7.
    const opt = mtl.ResourceOptions.shared;
    const rows: u32 = 8;
    const K: u32 = 256;
    const N: u32 = 192;
    const x = try device.buffer(@as(usize, rows) * K * 2, opt);
    defer x.deinit();
    const w = try device.buffer(@as(usize, N) * K * 2, opt);
    defer w.deinit();
    const y_m3 = try device.buffer(@as(usize, rows) * N * 2, opt);
    defer y_m3.deinit();
    const y_m4 = try device.buffer(@as(usize, rows) * N * 2, opt);
    defer y_m4.deinit();
    const f_m3 = try device.buffer(@as(usize, rows) * N * 4, opt);
    defer f_m3.deinit();
    const f_m4 = try device.buffer(@as(usize, rows) * N * 4, opt);
    defer f_m4.deinit();
    fillBf16(x, @as(usize, rows) * K, 0xDF201, 0.5);
    fillBf16(w, @as(usize, N) * K, 0xDF202, 0.5);

    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try p.encodeLinear(&k, enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = y_m3 }, rows, K, N, false);
        try p.encodeLinear(&k, enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = y_m4 }, rows, K, N, true);
        try p.encodeLinearF32(enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = f_m3 }, rows, K, N, false);
        try p.encodeLinearF32(enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = f_m4 }, rows, K, N, true);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }

    var dot: f64 = 0;
    var n3: f64 = 0;
    var n4: f64 = 0;
    for (f_m3.slice(f32, @as(usize, rows) * N), f_m4.slice(f32, @as(usize, rows) * N)) |a, b| {
        dot += @as(f64, a) * @as(f64, b);
        n3 += @as(f64, a) * @as(f64, a);
        n4 += @as(f64, b) * @as(f64, b);
    }
    const cos = dot / (@sqrt(n3) * @sqrt(n4) + 1e-30);
    try t.expect(cos >= 0.99999);
    for (y_m3.slice(u16, @as(usize, rows) * N), y_m4.slice(u16, @as(usize, rows) * N)) |a, b| {
        try t.expect(@abs(bf16ToF32(a) - bf16ToF32(b)) <= 0.05);
    }

    // 2) Synthetic 2-layer DFlash2 fused encodeRound vs separate absorbRows + encodeBlock bit-parity.
    const c = gl.dflash2_config.Config{
        .layers = 2,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 64,
        .hidden = 128,
        .intermediate = 256,
        .vocab = 512,
        .window = 16,
        .block = 8,
        .mask = 511,
        .rank = 64,
        .topk = 16,
        .group = 16,
        .conv = 2,
        .tap_count = 2,
        .boundaries = .{ 1, 2, 0, 0, 0, 0, 0, 0 },
        .full = .{ false, true, false, false, false, false, false, false },
        .theta = 10000.0,
        .eps = 1e-5,
    };

    const allocBuf = struct {
        fn make(dev: mtl.Device, elems: usize, seed: u64, scale: f32) !mtl.Buffer {
            const b = try dev.buffer(@max(elems * 2, 256), mtl.ResourceOptions.shared);
            fillBf16(b, elems, seed, scale);
            return b;
        }
        fn ones(dev: mtl.Device, elems: usize) !mtl.Buffer {
            const b = try dev.buffer(@max(elems * 2, 256), mtl.ResourceOptions.shared);
            fillConstBf16(b, elems, 1.0);
            return b;
        }
    };

    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(t.allocator);
    }
    const push = struct {
        fn f(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), b: mtl.Buffer) !gl.weights.Ref {
            try list.append(a, b);
            return .{ .buf = b, .off = 0 };
        }
    }.f;

    const embed_ref = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.vocab) * c.hidden, 10, 0.2));
    const lmh_ref = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.vocab) * c.hidden, 11, 0.2));
    var dw: gl.dflash2_weights.Weights = .{
        .fc = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.hidden) * c.tapWidth(), 12, 0.1)),
        .hidden_norm = try push(t.allocator, &owned, try allocBuf.ones(device, c.hidden)),
        .norm = try push(t.allocator, &owned, try allocBuf.ones(device, c.hidden)),
        .hproj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.rank) * c.hidden, 13, 0.1)),
        .pred_cb = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.vocab) * c.rank, 14, 0.1)),
        .succ_cb = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.vocab) * c.rank, 15, 0.1)),
    };
    for (0..c.layers) |li| {
        const s0: u64 = 100 + li * 20;
        dw.layers[li] = .{
            .in_norm = try push(t.allocator, &owned, try allocBuf.ones(device, c.hidden)),
            .post_norm = try push(t.allocator, &owned, try allocBuf.ones(device, c.hidden)),
            .q_norm = try push(t.allocator, &owned, try allocBuf.ones(device, c.head_dim)),
            .k_norm = try push(t.allocator, &owned, try allocBuf.ones(device, c.head_dim)),
            .q_proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.qWidth()) * c.hidden, s0 + 1, 0.1)),
            .k_proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.kvWidth()) * c.hidden, s0 + 2, 0.1)),
            .v_proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.kvWidth()) * c.hidden, s0 + 3, 0.1)),
            .o_proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.hidden) * c.qWidth(), s0 + 4, 0.1)),
            .gate_proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.intermediate) * c.hidden, s0 + 5, 0.1)),
            .up_proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.intermediate) * c.hidden, s0 + 6, 0.1)),
            .down_proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.hidden) * c.intermediate, s0 + 7, 0.1)),
            .attn_conv = .{
                .base = try push(t.allocator, &owned, try allocBuf.make(device, 2 * @as(usize, c.conv) * c.hidden, s0 + 8, 0.2)),
                .proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.dynWidth()) * c.hidden, s0 + 9, 0.1)),
            },
            .mlp_conv = .{
                .base = try push(t.allocator, &owned, try allocBuf.make(device, 2 * @as(usize, c.conv) * c.hidden, s0 + 10, 0.2)),
                .proj = try push(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.dynWidth()) * c.hidden, s0 + 11, 0.1)),
            },
        };
    }

    const inv_freq = try gl.dflash2_weights.buildInvFreqBuf(device, c.head_dim, c.theta);
    defer inv_freq.deinit();
    var sc = try gl.dflash2_forward.Scratch.init(device, &c, 64);
    defer sc.deinit();
    var lane_sep: gl.dflash2_forward.Lane = .{};
    defer lane_sep.deinit();
    try lane_sep.makeRings(device, &c, 64);
    var lane_fused: gl.dflash2_forward.Lane = .{};
    defer lane_fused.deinit();
    try lane_fused.makeRings(device, &c, 64);

    const taps_buf = try device.buffer(@as(usize, 6) * c.tapWidth() * 2, opt);
    defer taps_buf.deinit();
    fillBf16(taps_buf, @as(usize, 6) * c.tapWidth(), 0x7777, 0.3);

    const ctx = gl.dflash2_forward.RunCtx{
        .k = &k,
        .embed = embed_ref,
        .lm_head = lmh_ref,
        .config = &c,
        .weights = &dw,
        .inv_freq = inv_freq,
        .pipes = &p,
        .scratch = &sc,
        .max_ctx = 64,
        .allow_nax = false,
    };

    var seq_sep: [8]u32 = undefined;
    var seq_fused: [8]u32 = undefined;
    {
        const cb1 = queue.commandBufferUnretained();
        const e1 = cb1.compute(.serial);
        try gl.dflash2_forward.absorbRows(ctx, e1, &lane_sep, .{ .buf = taps_buf }, 0, 6);
        e1.end();
        cb1.commit();
        cb1.wait();
        try t.expect(cb1.failure() == null);
        const cb2 = queue.commandBufferUnretained();
        const e2 = cb2.compute(.serial);
        try gl.dflash2_forward.encodeBlock(ctx, e2, &lane_sep, 42, 6, 1.0);
        e2.end();
        cb2.commit();
        cb2.wait();
        try t.expect(cb2.failure() == null);
        @memcpy(&seq_sep, sc.seq.slice(u32, 8));
    }
    {
        const cb = queue.commandBufferUnretained();
        const e = cb.compute(.serial);
        try gl.dflash2_forward.encodeRound(ctx, e, &lane_fused, .{ .taps = .{ .buf = taps_buf }, .start = 0, .rows = 6 }, 42, 6, 1.0);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        @memcpy(&seq_fused, sc.seq.slice(u32, 8));
    }
    try t.expectEqualSlices(u32, &seq_sep, &seq_fused);

    // 3) Coupled Gumbel-max sampling walk produces finite probabilities and valid tokens.
    var s_toks: [7]u32 = undefined;
    var s_probs: [7]f32 = undefined;
    try gl.dflash2_forward.sampleCoupledWalk(&c, &dw, &sc, 42, 7, 7, .{ .temperature = 0.8, .seed = 12345 }, &s_toks, &s_probs);
    for (s_toks, s_probs) |tok, pr| {
        try t.expect(tok < c.vocab);
        try t.expect(std.math.isFinite(pr) and pr >= 0.0 and pr <= 1.0);
    }
}

test "glm_loop dflash2: forward.runWithTaps captures post-enterRegion coda boundary and pre-final-norm residual" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    // Scaled glm_loop geometry: prelude=1, loop=2, cycles=2, coda=1 -> eff=6 (regions at 1, 3, 5; final at 6).
    var c = gl.config.Config{
        .hidden = 64,
        .layers = 4,
        .vocab = 64,
        .eps = 1e-5,
        .dense_layers = 4,
        .dense_inter = 128,
        .experts = 4,
        .shared_experts = 0,
        .topk = 2,
        .moe_inter = 64,
        .heads = 4,
        .nope = 64,
        .rope = 64,
        .v_dim = 64,
        .q_lora = 64,
        .kv_lora = 64,
        .i_heads = 4,
        .i_dim = 64,
        .i_topk = 16,
        .loop_prelude_layers = 1,
        .loop_layers = 2,
        .loop_cycles = 2,
        .loop_coda_layers = 1,
        .loop_swa_window = 16,
        .mtp = 0,
        .quant = .bf16,
        .multimodal = false,
    };
    c.full_indexer.set(0);
    c.full_indexer.set(1);
    c.full_indexer.set(3);

    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(t.allocator);
    }
    const mk = struct {
        fn bf(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.weights.Ref {
            const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
            errdefer b.deinit();
            fillBf16(b, n, seed, scale);
            try list.append(a, b);
            return .{ .buf = b, .off = 0 };
        }
        fn cst(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, v: f32) !gl.weights.Ref {
            const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
            errdefer b.deinit();
            fillConstBf16(b, n, v);
            try list.append(a, b);
            return .{ .buf = b, .off = 0 };
        }
        fn lin(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, out_d: u32, in_d: u32, seed: u64) !gl.weights.LinearW {
            return .{ .w = try bf(a, list, dev, @as(usize, out_d) * in_d, seed, 0.08), .out_dim = out_d, .in_dim = in_d };
        }
    };

    const layers = try t.allocator.alloc(gl.weights.LayerW, c.layers);
    defer t.allocator.free(layers);
    for (0..c.layers) |li| {
        const s0: u64 = 500 + li * 30;
        const ix: ?gl.weights.IndexerW = if (c.full_indexer.isSet(li)) .{
            .wq_b = try mk.lin(t.allocator, &owned, device, c.i_heads * c.i_dim, c.q_lora, s0 + 1),
            .wk = try mk.lin(t.allocator, &owned, device, c.i_dim, c.hidden, s0 + 2),
            .k_norm_w = try mk.cst(t.allocator, &owned, device, c.i_dim, 1.0),
            .k_norm_b = try mk.cst(t.allocator, &owned, device, c.i_dim, 0.0),
            .weights_proj = try mk.bf(t.allocator, &owned, device, @as(usize, c.i_heads) * c.hidden, s0 + 3, 0.08),
        } else null;
        layers[li] = .{
            .in_norm = try mk.cst(t.allocator, &owned, device, c.hidden, 1.0),
            .post_norm = try mk.cst(t.allocator, &owned, device, c.hidden, 1.0),
            .q_a = try mk.lin(t.allocator, &owned, device, c.q_lora, c.hidden, s0 + 4),
            .q_a_norm = try mk.cst(t.allocator, &owned, device, c.q_lora, 1.0),
            .q_b = try mk.lin(t.allocator, &owned, device, c.heads * (c.nope + c.rope), c.q_lora, s0 + 5),
            .kv_a = try mk.lin(t.allocator, &owned, device, c.kv_lora + c.rope, c.hidden, s0 + 6),
            .kv_a_norm = try mk.cst(t.allocator, &owned, device, c.kv_lora, 1.0),
            .kv_b = try mk.lin(t.allocator, &owned, device, c.heads * (c.nope + c.v_dim), c.kv_lora, s0 + 7),
            .o_proj = try mk.lin(t.allocator, &owned, device, c.hidden, c.heads * c.v_dim, s0 + 8),
            .indexer = ix,
            .mlp = .{ .dense = .{
                .gate = try mk.lin(t.allocator, &owned, device, c.dense_inter, c.hidden, s0 + 9),
                .up = try mk.lin(t.allocator, &owned, device, c.dense_inter, c.hidden, s0 + 10),
                .down = try mk.lin(t.allocator, &owned, device, c.hidden, c.dense_inter, s0 + 11),
            } },
        };
    }

    const gate1_bias = try mk.cst(t.allocator, &owned, device, 1, -12.0);
    const inv_buf = try gl.dflash2_weights.buildInvFreqBuf(device, c.rope, c.rope_theta);
    defer inv_buf.deinit();
    const axis_buf = try device.buffer(256, mtl.ResourceOptions.shared);
    defer axis_buf.deinit();
    @memset(axis_buf.slice(u32, c.rope / 2), 0);

    var model = gl.weights.Model{
        .gpa = t.allocator,
        .c = c,
        .arena = undefined,
        .embed = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 700, 0.5),
        .lm_head = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 701, 0.2),
        .norm = try mk.cst(t.allocator, &owned, device, c.hidden, 2.5), // != 1.0 to distinguish pre vs post norm
        .layers = layers,
        .experts = undefined,
        .inv_freq_buf = inv_buf,
        .axis_map_buf = axis_buf,
    };
    model.loop_gates[0] = .{ .weight = try mk.cst(t.allocator, &owned, device, c.hidden, 0.0), .bias = try mk.cst(t.allocator, &owned, device, 1, 0.0) };
    model.loop_gates[1] = .{ .weight = try mk.cst(t.allocator, &owned, device, c.hidden, 0.0), .bias = gate1_bias };

    var state = try gl.state.State.init(t.allocator, device, c, .{ .slots = 1, .max_ctx = 32, .max_rows = 8 });
    defer state.deinit();
    var sc = try gl.round.Scratch.init(t.allocator, device, &c, 8, 32);
    defer sc.deinit();

    const ids = [_]u32{ 3, 11, 29 };
    const metas = [_]gl.kernels.RowMeta{
        .{ .slot = 0, .seq_pos = 0, .pos_t = 0, .pos_h = 0, .pos_w = 0 },
        .{ .slot = 0, .seq_pos = 1, .pos_t = 1, .pos_h = 1, .pos_w = 1 },
        .{ .slot = 0, .seq_pos = 2, .pos_t = 2, .pos_h = 2, .pos_w = 2 },
    };

    // Baseline run without taps.
    try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, &metas, &ids, .all_rows, null, .decode, null);
    const logit_bytes = @as(usize, ids.len) * c.vocab * 4;
    const ref_logits = try t.allocator.dupe(u8, sc.logits.contents()[0..logit_bytes]);
    defer t.allocator.free(ref_logits);
    const ref_res = try t.allocator.dupe(u16, sc.residual.slice(u16, ids.len * c.hidden));
    defer t.allocator.free(ref_res);
    const ref_xnorm = try t.allocator.dupe(u16, sc.x_norm.slice(u16, ids.len * c.hidden));
    defer t.allocator.free(ref_xnorm);

    // Run with boundary taps [1, 3, 5, 6] (loop0 entry, loop1 entry, coda entry, final pre-norm).
    var taps = try gl.dflash2_taps.TapStore.init(device, c.effectiveLayers(), c.hidden, 8, 1, &.{ 1, 3, 5, 6 });
    defer taps.deinit();
    state.reset(0);
    try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, &metas, &ids, .all_rows, null, .decode, taps.capture(k.df2_tap));

    // 1) Bit-exact target logits parity with vs without tap capture.
    try t.expectEqualSlices(u8, ref_logits, sc.logits.contents()[0..logit_bytes]);

    // 2) Boundary 6 (eff) is bit-identical to pre-final-norm sc.residual and differs from post-norm sc.x_norm.
    const row_w: usize = taps.row_bytes / 2;
    const tap_u16 = taps.scratch_buf.slice(u16, ids.len * row_w);
    for (0..ids.len) |r| {
        const b6 = tap_u16[r * row_w + 3 * c.hidden ..][0..c.hidden];
        try t.expectEqualSlices(u16, ref_res[r * c.hidden ..][0..c.hidden], b6);
        try t.expect(!std.mem.eql(u16, ref_xnorm[r * c.hidden ..][0..c.hidden], b6));
    }

    // 3) With gate1_bias=-12 (beta ~ 6e-6), post-enterRegion coda entry (b5) equals cycle_input (b3).
    for (0..ids.len) |r| {
        const b3 = tap_u16[r * row_w + 1 * c.hidden ..][0..c.hidden];
        const b5 = tap_u16[r * row_w + 2 * c.hidden ..][0..c.hidden];
        var max_diff: f32 = 0;
        for (b3, b5) |a, b| max_diff = @max(max_diff, @abs(bf16ToF32(a) - bf16ToF32(b)));
        try t.expect(max_diff < 1e-2);
    }

    // 4) Flipping gate1_bias=+12 (beta ~ 1.0) shifts coda entry b5 away from b3 (post-enterRegion capture).
    fillConstBf16(gate1_bias.buf, 1, 12.0);
    state.reset(0);
    try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, &metas, &ids, .all_rows, null, .decode, taps.capture(k.df2_tap));
    var max_delta: f32 = 0;
    for (0..ids.len) |r| {
        const b3 = tap_u16[r * row_w + 1 * c.hidden ..][0..c.hidden];
        const b5 = tap_u16[r * row_w + 2 * c.hidden ..][0..c.hidden];
        for (b3, b5) |a, b| max_delta = @max(max_delta, @abs(bf16ToF32(a) - bf16ToF32(b)));
    }
    try t.expect(max_delta > 0.1);
}
