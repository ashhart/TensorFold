//! Host & live Metal 4 GPU tests for batched multi-slot DFlash-2 drafting (Q8_g64 + BF16, 0-ULP parity, controls).
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn fillRandomBf16(rng: std.Random, slice: []u16, scale: f32) void {
    for (slice) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn testDfConfig() mg.dflash2.DConfig {
    return .{
        .layers = 2,
        .hidden = 512,
        .intermediate = 512,
        .n_heads = 4,
        .n_kv = 2,
        .head_dim = 128,
        .vocab = 512,
        .sliding_window = 256,
        .rms_norm_eps = 1e-5,
        .rope_theta = 500000,
        .block_size = 16,
        .mask_token_id = 511,
        .conv_k = 2,
        .conv_g = 16,
        .sel_rank = 256,
        .sel_top_k = 16,
        .taps = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
        .ntaps = 2,
        .out_mult = 1.0,
        .softcap = 0.0,
    };
}

// --- Host unit tests (CPU-only) ---

test "dflash2 batch: ScratchSizes sizing, kv_tmp growth, and OOB rejection" {
    const c = testDfConfig();
    const batch = mg.dflash2.batch;

    try std.testing.expectError(error.InvalidSlot, batch.ScratchSizes.compute(c, c.vocab, 0, 0));
    try std.testing.expectError(error.InvalidSlot, batch.ScratchSizes.compute(c, c.vocab, batch.max_batch_slots + 1, 0));

    // When existing k_tmp/v_tmp is large enough (production max_rows=2048), only the 21 draft buffers grow.
    const big_kv: usize = 1024 * @as(usize, c.kvDim()) * 2;
    const sz4 = try batch.ScratchSizes.compute(c, c.vocab, 4, big_kv);
    try std.testing.expect(!sz4.grow_kv_tmp);
    try std.testing.expectEqual(batch.ScratchSizes.base_count, sz4.activeCount());
    try std.testing.expectEqual(@as(usize, 4 * 16 * c.hidden * 2), sz4.bytes[0]);
    try std.testing.expectEqual(@as(usize, 4 * 15 * c.vocab * 4), sz4.bytes[13]);
    try std.testing.expectEqual(@as(usize, 4 * 15 * 4), sz4.bytes[19]);

    // When existing k_tmp/v_tmp is smaller than S * B * KV * 2, k_tmp and v_tmp also grow atomically.
    const small_kv: usize = 32 * @as(usize, c.kvDim()) * 2;
    const sz8 = try batch.ScratchSizes.compute(c, c.vocab, 8, small_kv);
    try std.testing.expect(sz8.grow_kv_tmp);
    try std.testing.expectEqual(batch.ScratchSizes.max_count, sz8.activeCount());
    try std.testing.expectEqual(@as(usize, 8 * 16 * c.kvDim() * 2), sz8.bytes[21]);
    try std.testing.expectEqual(sz8.bytes[21], sz8.bytes[22]);
}

test "dflash2 batch: atomicGrow frees every buffer and preserves state on OOM at any index" {
    const batch = mg.dflash2.batch;
    const c = testDfConfig();
    const sz = try batch.ScratchSizes.compute(c, c.vocab, 4, 0);
    const sizes = sz.bytes[0..sz.activeCount()];

    const TrackBuf = struct {
        id: usize,
        releases: *usize,
        pub fn deinit(self: @This()) void {
            std.debug.assert(self.releases.* == 0);
            self.releases.* += 1;
        }
    };
    const FakeCtx = struct {
        fail_at: ?usize = null,
        allocs: usize = 0,
        committed: bool = false,
        committed_n: usize = 0,
        releases: [batch.ScratchSizes.max_count]usize = @splat(0),

        pub fn allocBuf(self: *@This(), nbytes: usize) !TrackBuf {
            try std.testing.expect(nbytes > 0);
            const idx = self.allocs;
            self.allocs += 1;
            if (self.fail_at) |bad| {
                if (idx == bad) return error.OutOfMemory;
            }
            return .{ .id = idx, .releases = &self.releases[idx] };
        }

        pub fn commit(self: *@This(), bufs: []const TrackBuf) void {
            self.committed = true;
            self.committed_n = bufs.len;
        }
    };

    for (0..sizes.len) |fail_idx| {
        var ctx = FakeCtx{ .fail_at = fail_idx };
        try std.testing.expectError(error.OutOfMemory, batch.atomicGrow(TrackBuf, &ctx, sizes));
        try std.testing.expect(!ctx.committed);
        try std.testing.expectEqual(fail_idx + 1, ctx.allocs);
        for (0..fail_idx) |i| try std.testing.expectEqual(@as(usize, 1), ctx.releases[i]);
        for (fail_idx..sizes.len) |i| try std.testing.expectEqual(@as(usize, 0), ctx.releases[i]);
    }

    var ok = FakeCtx{};
    try batch.atomicGrow(TrackBuf, &ok, sizes);
    try std.testing.expect(ok.committed);
    try std.testing.expectEqual(sizes.len, ok.committed_n);
    for (0..sizes.len) |i| try std.testing.expectEqual(@as(usize, 0), ok.releases[i]);
}

test "dflash2 batch: validateBatchItems rejects duplicate, OOB slots, and OOB tokens" {
    const batch = mg.dflash2.batch;
    const Item = batch.DraftItem;

    // Empty and single-slot pass.
    try batch.validateBatchItems(&.{}, 4, 512);
    try batch.validateBatchItems(&.{.{ .slot = 0, .anchor_tok = 1, .pos0 = 0 }}, 4, 512);

    // Valid multi-slot.
    try batch.validateBatchItems(&.{
        .{ .slot = 3, .anchor_tok = 0, .pos0 = 10 },
        .{ .slot = 1, .anchor_tok = 511, .pos0 = 200 },
    }, 4, 512);

    // Duplicate slot rejected.
    try std.testing.expectError(error.DuplicateDraftSlot, batch.validateBatchItems(&.{
        .{ .slot = 2, .anchor_tok = 5, .pos0 = 10 },
        .{ .slot = 2, .anchor_tok = 6, .pos0 = 20 },
    }, 4, 512));

    // OOB slot rejected.
    try std.testing.expectError(error.InvalidSlot, batch.validateBatchItems(&.{
        .{ .slot = 4, .anchor_tok = 5, .pos0 = 10 },
    }, 4, 512));

    // Too many items rejected.
    var nine: [9]Item = undefined;
    for (&nine, 0..) |*it, i| it.* = .{ .slot = @intCast(i), .anchor_tok = 1, .pos0 = 0 };
    try std.testing.expectError(error.InvalidSlot, batch.validateBatchItems(&nine, 16, 512));

    // OOB anchor token rejected.
    try std.testing.expectError(error.MuseGlimmerTokenOutOfRange, batch.validateBatchItems(&.{
        .{ .slot = 0, .anchor_tok = 512, .pos0 = 10 },
    }, 4, 512));
}

test "dflash2 batch: modelFacts shared_costs and !has_nax fallback tier selection" {
    const m_exl3 = mg.dflash2.modelFacts(16, true, 8, 16, 128);
    try std.testing.expect(!m_exl3.shared_trees);
    try std.testing.expectEqual(@as(u32, 64), m_exl3.batch_rows);
    try std.testing.expectEqual(mg.dflash2.batch.df_shared_costs_exl3.len, m_exl3.shared_costs.len);
    try std.testing.expect(m_exl3.shared_step_ms != null and m_exl3.shared_step_ms.? > 0.0);

    const m_bf16 = mg.dflash2.modelFacts(16, false, 8, 16, 128);
    try std.testing.expect(!m_bf16.shared_trees);
    try std.testing.expectEqual(@as(u32, 128), m_bf16.batch_rows);
    try std.testing.expectEqual(mg.dflash2.batch.df_shared_costs_bf16.len, m_bf16.shared_costs.len);

    const m_plain = mg.dflash2.modelFacts(null, true, 8, 16, 128);
    try std.testing.expectEqual(@as(u32, 64), m_plain.batch_rows);
    try std.testing.expectEqual(@as(usize, 0), m_plain.shared_costs.len);

    // Pre-M5 (!has_nax) always selects 0 / null (clean BF16 fallback, zero NAX dispatch).
    const fp = struct {
        fn mk(tag: usize) mtl.Pipeline {
            return .{ .id = @ptrFromInt(tag) };
        }
    }.mk;
    const d = fp(0x10);
    var p = mg.dflash2.DfPipelines{
        .tap = d,
        .block_embed = d,
        .qk_norm_rope_kv = d,
        .tree_qk_norm_rope_kv = d,
        .conv_prep = d,
        .conv_finish_add = d,
        .attn = d,
        .softcap_topk_p1 = d,
        .topk_p2 = d,
        .walk = d,
        .tree_edges = d,
    };
    for ([_]u32{ 0, 1, 16, 17, 32, 33, 64, 128, 129 }) |r| {
        try std.testing.expectEqual(@as(u32, 0), mg.dflash2.DfPipelines.selectQ8DenseBm(r, false));
        try std.testing.expectEqual(@as(u32, 0), mg.dflash2.DfPipelines.selectQ8GuSwigluBm(r, false));
        try std.testing.expect(p.q8DensePipeForRows(false, r) == null and p.q8DensePipeForRows(true, r) == null);
        try std.testing.expect(p.q8GuSwigluPipeForRows(r) == null);
    }

    // Exercise real dispatch functions directly across all boundaries + M4 -> M2 -> M1 -> null fallback.
    p.q8_nax_bf16 = fp(0x110);
    p.q8_nax_m2_bf16 = fp(0x120);
    p.q8_nax_m4_bf16 = fp(0x140);
    p.q8_nax_f32 = fp(0x210);
    p.q8_nax_m2_f32 = fp(0x220);
    p.q8_nax_m4_f32 = fp(0x240);
    p.q8_nax_gu_swiglu = fp(0x310);
    p.q8_nax_m2_gu_swiglu = fp(0x320);
    for ([_]bool{ false, true }) |f32_out| {
        const btag: usize = if (f32_out) 0x200 else 0x100;
        try std.testing.expect(p.q8DensePipeForRows(f32_out, 0) == null and p.q8DensePipeForRows(f32_out, 129) == null);
        for ([_]struct { r: u32, bm: u32, off: usize }{
            .{ .r = 1, .bm = 16, .off = 0x10 },  .{ .r = 16, .bm = 16, .off = 0x10 },
            .{ .r = 17, .bm = 32, .off = 0x20 }, .{ .r = 32, .bm = 32, .off = 0x20 },
            .{ .r = 33, .bm = 64, .off = 0x40 }, .{ .r = 128, .bm = 64, .off = 0x40 },
        }) |tc| {
            const got = p.q8DensePipeForRows(f32_out, tc.r).?;
            try std.testing.expect(got.bm == tc.bm and got.threads == 256 and got.pipe.id == fp(btag + tc.off).id);
        }
    }
    try std.testing.expect(p.q8GuSwigluPipeForRows(0) == null and p.q8GuSwigluPipeForRows(129) == null);
    try std.testing.expect(p.q8GuSwigluPipeForRows(16).?.bm == 16 and p.q8GuSwigluPipeForRows(16).?.pipe.id == fp(0x310).id);
    try std.testing.expect(p.q8GuSwigluPipeForRows(17).?.bm == 32 and p.q8GuSwigluPipeForRows(128).?.pipe.id == fp(0x320).id);
    // Fallback chains: M4 -> M2 -> M1 -> null (dense bf16 & f32) and M2 -> M1 -> null (gu_swiglu).
    p.q8_nax_m4_bf16 = null;
    try std.testing.expectEqual(fp(0x120).id, p.q8DensePipeForRows(false, 64).?.pipe.id);
    p.q8_nax_m2_bf16 = null;
    try std.testing.expectEqual(fp(0x110).id, p.q8DensePipeForRows(false, 64).?.pipe.id);
    p.q8_nax_bf16 = null;
    try std.testing.expect(p.q8DensePipeForRows(false, 64) == null);
    p.q8_nax_m4_f32 = null;
    try std.testing.expectEqual(fp(0x220).id, p.q8DensePipeForRows(true, 64).?.pipe.id);
    p.q8_nax_m2_f32 = null;
    try std.testing.expectEqual(fp(0x210).id, p.q8DensePipeForRows(true, 64).?.pipe.id);
    p.q8_nax_f32 = null;
    try std.testing.expect(p.q8DensePipeForRows(true, 64) == null);
    p.q8_nax_m2_gu_swiglu = null;
    try std.testing.expectEqual(fp(0x310).id, p.q8GuSwigluPipeForRows(64).?.pipe.id);
    p.q8_nax_gu_swiglu = null;
    try std.testing.expect(p.q8GuSwigluPipeForRows(64) == null);
}

// --- Live Metal GPU parity tests (Q8_g64 + BF16, S = 1, 2, 4, 8 + planted controls) ---

const SynthDrafter = struct {
    dr: mg.dflash2.Drafter,
    embed_buf: mtl.Buffer,
    lmh_bf16_buf: mtl.Buffer,
    w_buf: mtl.Buffer,

    fn init(
        a: std.mem.Allocator,
        dev: mtl.Device,
        queue: mtl.Queue,
        lib: mtl.Library,
        use_q8: bool,
        slots: u32,
        ring_size: u32,
        seed: u64,
    ) !SynthDrafter {
        const c = testDfConfig();
        const H: usize = c.hidden;
        const I: usize = c.intermediate;
        const Q: usize = c.qDim();
        const KV: usize = c.kvDim();
        const V: usize = c.vocab;
        const DYN: usize = c.convDynDim();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        const embed_buf = try dev.buffer(V * H * 2, opts);
        errdefer embed_buf.deinit();
        fillRandomBf16(rng, embed_buf.slice(u16, V * H), 0.25);

        const lmh_bf16_buf = try dev.buffer(V * H * 2, opts);
        errdefer lmh_bf16_buf.deinit();
        fillRandomBf16(rng, lmh_bf16_buf.slice(u16, V * H), 0.15);

        var cur: usize = 0;
        const take = struct {
            fn go(p: *usize, elems: usize) usize {
                const off = std.mem.alignForward(usize, p.*, 128);
                p.* = off + elems;
                return off;
            }
        }.go;

        const fc_off = take(&cur, H * c.ntaps * H);
        const hnorm_off = take(&cur, H);
        const norm_off = take(&cur, H);
        const sel_off = take(&cur, c.sel_rank * H);
        const pred_off = take(&cur, V * c.sel_rank);
        const succ_off = take(&cur, V * c.sel_rank);
        const lsizes = [_]usize{ H, H, c.head_dim, c.head_dim, Q * H, KV * H, KV * H, H * Q, I * H, I * H, H * I, DYN * H, 2 * c.conv_k * H, DYN * H, 2 * c.conv_k * H };
        var loffs: [2][15]usize = undefined;
        for (0..c.layers) |li| for (lsizes, 0..) |n, j| {
            loffs[li][j] = take(&cur, n);
        };

        const w_buf = try dev.buffer(cur * 2, opts);
        errdefer w_buf.deinit();
        const w_u16 = w_buf.slice(u16, cur);
        fillRandomBf16(rng, w_u16, 0.12);
        for (0..H) |d| {
            w_u16[hnorm_off + d] = f32ToBf16(0.9 + 0.2 * rng.float(f32));
            w_u16[norm_off + d] = f32ToBf16(0.9 + 0.2 * rng.float(f32));
        }

        const refAt = struct {
            fn f(b: mtl.Buffer, off: usize) mg.store.Ref {
                return .{ .buf = b, .off = off * 2 };
            }
        }.f;

        const layers = try a.alloc(mg.dflash2.DLayer, c.layers);
        errdefer a.free(layers);
        for (0..c.layers) |li| {
            layers[li] = .{
                .in_norm = refAt(w_buf, loffs[li][0]),
                .post_norm = refAt(w_buf, loffs[li][1]),
                .q_norm = refAt(w_buf, loffs[li][2]),
                .k_norm = refAt(w_buf, loffs[li][3]),
                .q_proj = refAt(w_buf, loffs[li][4]),
                .k_proj = refAt(w_buf, loffs[li][5]),
                .v_proj = refAt(w_buf, loffs[li][6]),
                .o_proj = refAt(w_buf, loffs[li][7]),
                .mlp_gate = refAt(w_buf, loffs[li][8]),
                .mlp_up = refAt(w_buf, loffs[li][9]),
                .mlp_down = refAt(w_buf, loffs[li][10]),
                .aconv_proj = refAt(w_buf, loffs[li][11]),
                .aconv_base = refAt(w_buf, loffs[li][12]),
                .mconv_proj = refAt(w_buf, loffs[li][13]),
                .mconv_base = refAt(w_buf, loffs[li][14]),
            };
        }

        var loaded = mg.dflash2.loader.LoadedWeights{
            .fc = refAt(w_buf, fc_off),
            .hidden_norm = refAt(w_buf, hnorm_off),
            .norm = refAt(w_buf, norm_off),
            .sel_proj = refAt(w_buf, sel_off),
            .pred_cb = refAt(w_buf, pred_off),
            .succ_cb = refAt(w_buf, succ_off),
            .layers = layers,
        };

        var pipes = try mg.dflash2.DfPipelines.init(dev, lib);
        errdefer pipes.deinit();

        const lmh_lin = mg.exl3_weights.Linear{ .bf16 = .{ .buf = lmh_bf16_buf, .off = 0 } };
        var packed_q8 = if (use_q8)
            try mg.dflash2.loader.packQ8(dev, queue, &pipes, c, &loaded, lmh_lin)
        else
            mg.dflash2.loader.Q8Packed{};
        errdefer packed_q8.deinit();

        const kc = try a.alloc(mtl.Buffer, c.layers);
        errdefer a.free(kc);
        const vc = try a.alloc(mtl.Buffer, c.layers);
        errdefer a.free(vc);
        const kv_elems: usize = @as(usize, slots) * ring_size * KV;
        var built: usize = 0;
        errdefer for (0..built) |i| {
            kc[i].deinit();
            vc[i].deinit();
        };
        while (built < c.layers) : (built += 1) {
            kc[built] = try dev.buffer(kv_elems * 2, opts);
            errdefer kc[built].deinit();
            vc[built] = try dev.buffer(kv_elems * 2, opts);
            fillRandomBf16(rng, kc[built].slice(u16, kv_elems), 0.3);
            fillRandomBf16(rng, vc[built].slice(u16, kv_elems), 0.3);
        }

        // Deliberately use small max_rows=16 so growDraftBatch also exercises atomic k_tmp/v_tmp growth!
        var sc = try mg.dflash2.loader.DfScratch.init(dev, c, 16, c.vocab);
        errdefer sc.deinit();

        return .{
            .dr = .{
                .a = a,
                .arena = std.heap.ArenaAllocator.init(a),
                .c = c,
                .slots = slots,
                .allocated_slots = slots,
                .ring_size = ring_size,
                .pipes = pipes,
                .fc = loaded.fc,
                .fc_q8 = packed_q8.fc_q8,
                .hidden_norm = loaded.hidden_norm,
                .norm = loaded.norm,
                .sel_proj = loaded.sel_proj,
                .sel_proj_q8 = packed_q8.sel_proj_q8,
                .pred_cb = loaded.pred_cb,
                .succ_cb = loaded.succ_cb,
                .layers = layers,
                .logits_stride = c.vocab,
                .q8_wp = packed_q8.q8_wp,
                .q8_sp = packed_q8.q8_sp,
                .lmh_wp = packed_q8.lmh_wp,
                .lmh_sp = packed_q8.lmh_sp,
                .kc = kc,
                .vc = vc,
                .sc = sc,
            },
            .embed_buf = embed_buf,
            .lmh_bf16_buf = lmh_bf16_buf,
            .w_buf = w_buf,
        };
    }

    fn deinit(self: *SynthDrafter) void {
        self.dr.sc.deinit();
        for (self.dr.kc) |b| b.deinit();
        for (self.dr.vc) |b| b.deinit();
        self.dr.a.free(self.dr.kc);
        self.dr.a.free(self.dr.vc);
        if (self.dr.lmh_sp) |b| b.deinit();
        if (self.dr.lmh_wp) |b| b.deinit();
        if (self.dr.q8_sp) |b| b.deinit();
        if (self.dr.q8_wp) |b| b.deinit();
        self.dr.pipes.deinit();
        self.dr.a.free(self.dr.layers);
        self.dr.arena.deinit();
        self.w_buf.deinit();
        self.lmh_bf16_buf.deinit();
        self.embed_buf.deinit();
    }
};

fn verifyBatchParity(use_q8: bool) !void {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!dev.tensorUnits()) return error.SkipZigTest;
    const queue = dev.queue4() catch try dev.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    const a = std.testing.allocator;
    var synth = try SynthDrafter.init(a, dev, queue, lib, use_q8, 8, 512, 0xdf2b_a7c4);
    defer synth.deinit();
    const dr = &synth.dr;
    if (use_q8) try std.testing.expect(dr.q8_wp != null and dr.lmh_wp != null);

    const b1: usize = dr.c.block_size - 1;
    const top: usize = mg.dflash2.topk_k;
    const embed_ref = mg.store.Ref{ .buf = synth.embed_buf, .off = 0 };
    const lmh_lin = mg.exl3_weights.Linear{ .bf16 = .{ .buf = synth.lmh_bf16_buf, .off = 0 } };
    const out_mult: f32 = dr.c.out_mult;
    const softcap: f32 = dr.c.softcap;

    // 8 distinct slots/positions covering splits=1 (pos0<=112), Split-K=8 NAX (pos0>128), and ring wrap (pos0=505).
    const all_items = [_]mg.dflash2.DraftItem{
        .{ .slot = 0, .anchor_tok = 7, .pos0 = 12 },
        .{ .slot = 1, .anchor_tok = 113, .pos0 = 150 },
        .{ .slot = 2, .anchor_tok = 299, .pos0 = 37 },
        .{ .slot = 3, .anchor_tok = 401, .pos0 = 505 },
        .{ .slot = 4, .anchor_tok = 19, .pos0 = 88 },
        .{ .slot = 5, .anchor_tok = 251, .pos0 = 260 },
        .{ .slot = 6, .anchor_tok = 387, .pos0 = 499 },
        .{ .slot = 7, .anchor_tok = 444, .pos0 = 130 },
    };

    const kv_bytes = dr.kc[0].length();
    var kc_snap: [2][]u8 = undefined;
    var vc_snap: [2][]u8 = undefined;
    for (0..2) |li| {
        kc_snap[li] = try a.dupe(u8, dr.kc[li].slice(u8, kv_bytes));
        vc_snap[li] = try a.dupe(u8, dr.vc[li].slice(u8, kv_bytes));
    }
    defer for (0..2) |li| {
        a.free(kc_snap[li]);
        a.free(vc_snap[li]);
    };

    var ref_drafts: [8][15]u32 = undefined;
    var ref_ui: [8][15 * 16]u32 = undefined;
    var ref_uv: [8][15 * 16]u32 = undefined;
    var ref_edges: [8][15 * 16 * 16]u32 = undefined;

    for (all_items, 0..) |it, s| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        dr.encodeDraft(&k, null, enc, embed_ref, lmh_lin, out_mult, softcap, it.slot, it.anchor_tok, it.pos0);
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        @memcpy(&ref_drafts[s], dr.sc.out_drafts.slice(u32, b1));
        @memcpy(&ref_ui[s], dr.sc.ui.slice(u32, b1 * top));
        @memcpy(&ref_uv[s], dr.sc.uv.slice(u32, b1 * top));
        @memcpy(&ref_edges[s], dr.sc.edge_probs.slice(u32, b1 * top * top));
    }

    // Verify S = 1 (bypass -> 0 extra growth), S = 2, S = 4, and S = 8 in ONE command buffer!
    for ([_]usize{ 1, 2, 4, 8 }) |batch_n| {
        for (0..2) |li| {
            @memcpy(dr.kc[li].slice(u8, kv_bytes), kc_snap[li]);
            @memcpy(dr.vc[li].slice(u8, kv_bytes), vc_snap[li]);
        }
        try dr.ensureDraftBatch(dev, @intCast(batch_n), null);
        if (batch_n == 1) try std.testing.expectEqual(@as(u32, 1), dr.sc.draft_slots);
        try std.testing.expect(dr.sc.draft_slots >= batch_n);

        @memset(dr.sc.out_drafts.slice(u32, batch_n * b1), 0xdeadbeef);
        @memset(dr.sc.ui.slice(u32, batch_n * b1 * top), 0xdeadbeef);
        @memset(dr.sc.uv.slice(u32, batch_n * b1 * top), 0xdeadbeef);
        @memset(dr.sc.edge_probs.slice(u32, batch_n * b1 * top * top), 0xdeadbeef);
        try submitBatch(dr, &k, queue, embed_ref, lmh_lin, out_mult, softcap, all_items[0..batch_n], true);

        const got_drafts = dr.sc.out_drafts.slice(u32, batch_n * b1);
        const got_ui = dr.sc.ui.slice(u32, batch_n * b1 * top);
        const got_uv = dr.sc.uv.slice(u32, batch_n * b1 * top);
        const got_edges = dr.sc.edge_probs.slice(u32, batch_n * b1 * top * top);

        // Strict 0-ULP for ALL Q8 batches (S=1..8) and BF16 S=1,2 (total_rows<=32); tight agreement for BF16 S>=4.
        const expect_zero_ulp = use_q8 or batch_n <= 2;
        for (0..batch_n) |s| {
            if (expect_zero_ulp) {
                try std.testing.expectEqualSlices(u32, &ref_drafts[s], got_drafts[s * b1 ..][0..b1]);
                try std.testing.expectEqualSlices(u32, &ref_ui[s], got_ui[s * b1 * top ..][0 .. b1 * top]);
                try std.testing.expectEqualSlices(u32, &ref_uv[s], got_uv[s * b1 * top ..][0 .. b1 * top]);
                try std.testing.expectEqualSlices(u32, &ref_edges[s], got_edges[s * b1 * top * top ..][0 .. b1 * top * top]);
            } else {
                for (got_drafts[s * b1 ..][0..b1]) |tok| try std.testing.expect(tok < dr.c.vocab);
                const ref_f32: []const f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&ref_uv[s]));
                const got_f32: []const f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(got_uv[s * b1 * top ..][0 .. b1 * top]));
                var max_diff: f32 = 0.0;
                for (ref_f32, got_f32) |rv, gv| max_diff = @max(max_diff, @abs(rv - gv));
                try std.testing.expect(max_diff < 0.05);
            }
        }
    }

    // Planted negative control: corrupting slot 1's pos0 or anchor_tok MUST fail parity RED as planted!
    if (use_q8) {
        for ([_]struct { dpos: u32, dtok: u32 }{ .{ .dpos = 1, .dtok = 0 }, .{ .dpos = 0, .dtok = 1 } }) |ctl| {
            for (0..2) |li| {
                @memcpy(dr.kc[li].slice(u8, kv_bytes), kc_snap[li]);
                @memcpy(dr.vc[li].slice(u8, kv_bytes), vc_snap[li]);
            }
            var bad = [_]mg.dflash2.DraftItem{ all_items[0], all_items[1] };
            bad[1].pos0 += ctl.dpos;
            bad[1].anchor_tok = (bad[1].anchor_tok + ctl.dtok) % dr.c.vocab;
            try submitBatch(dr, &k, queue, embed_ref, lmh_lin, out_mult, softcap, &bad, false);
            const got_uv = dr.sc.uv.slice(u32, 2 * b1 * top);
            // Slot 0 stays 0-ULP exact, while corrupted slot 1 MUST diverge from serial reference!
            try std.testing.expectEqualSlices(u32, &ref_uv[0], got_uv[0 .. b1 * top]);
            try std.testing.expect(!std.mem.eql(u32, &ref_uv[1], got_uv[b1 * top ..][0 .. b1 * top]));
        }
    }
}

fn submitBatch(
    dr: *const mg.dflash2.Drafter,
    k: *const mg.kernels.Kernels,
    queue: mtl.Queue,
    embed_ref: mg.store.Ref,
    lmh_lin: mg.exl3_weights.Linear,
    out_mult: f32,
    softcap: f32,
    items: []const mg.dflash2.DraftItem,
    need_edges: bool,
) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.concurrent);
    dr.encodeDraftBatch(k, null, enc, embed_ref, lmh_lin, out_mult, softcap, items, need_edges);
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
}

test "DFlash-2 batched multi-slot draft matches serial encodeDraft 0-ULP (Q8_g64 S=1,2,4,8 + planted controls)" {
    try verifyBatchParity(true);
}

test "DFlash-2 batched multi-slot draft matches serial encodeDraft (BF16 S=1,2 0-ULP + S=4,8 parity)" {
    try verifyBatchParity(false);
}
