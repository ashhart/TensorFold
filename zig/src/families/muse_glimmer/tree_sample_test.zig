//! GPU grammar mask + full/top-k sampler parity and DrawPlan tests.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const lanes = mg.backend_tree.lanes_mod;
const gpu_full = mg.lanes_gpu_full;
const metallib_mod = @import("muse_glimmer_metallib");

test "Muse Glimmer GPU grammar mask + full/top-k sampler parity vs lanes.gpu_full (padded stride & sparse masks)" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    const a = std.testing.allocator;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    const Case = struct {
        vocab: u32,
        stride: u32,
        rows: u32,
    };
    // Test exact BF16 vocab == stride AND EXL3 padded stride (including 202048/202112 shape).
    const cases = [_]Case{
        .{ .vocab = 4096, .stride = 4096, .rows = 12 },
        .{ .vocab = 4096, .stride = 4224, .rows = 12 },
        .{ .vocab = 202048, .stride = 202112, .rows = 8 },
    };

    const sp_configs = [_]?lanes.Sampling{
        null, // greedy + grammar mask
        .{ .seed = 1234, .temperature = 0.6, .top_k = 20, .top_p = 0.95, .min_p = 0.0 }, // topk_slices/race
        .{ .seed = 5678, .temperature = 0.6, .top_k = 0, .top_p = 0.95, .min_p = 0.02 }, // full sampler
        .{ .seed = 9012, .temperature = 0.8, .top_k = 40, .top_p = 0.90, .min_p = 0.05 }, // topk + min_p + sparse mask
        .{ .seed = 3456, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 }, // pure Gumbel-Max
        .{ .seed = 7890, .temperature = 0.7, .top_k = 2000, .top_p = 0.95, .min_p = 0.0 }, // large top_k > 1024
        .{ .seed = 4242, .temperature = 0.6, .top_k = 20, .top_p = 0.95, .min_p = 0.0 }, // masked top_k=20
        .{ .seed = 1337, .temperature = 0.6, .top_k = 1, .top_p = 1.0, .min_p = 0.0 }, // top_k=1 edge
    };

    var prng = std.Random.DefaultPrng.init(0x5A11_9E01);
    const rng = prng.random();

    for (cases) |cs| {
        const V: usize = cs.vocab;
        const S: usize = cs.stride;
        const R: usize = cs.rows;
        const words: usize = mg.backend_tree.maskWords(cs.vocab);

        const logits_buf = try dev.buffer(R * S * 4, opts);
        defer logits_buf.deinit();
        const bits_buf = try dev.buffer(R * words * 4, opts);
        defer bits_buf.deinit();
        const toks_buf = try dev.buffer(R * 4, opts);
        defer toks_buf.deinit();
        const ck_buf = try dev.buffer(R * 32 * 64 * 4, opts);
        defer ck_buf.deinit();
        const ci_buf = try dev.buffer(R * 32 * 64 * 4, opts);
        defer ci_buf.deinit();

        const logits_sl = logits_buf.slice(f32, R * S);
        const bits_sl = bits_buf.slice(u32, R * words);
        @memset(bits_sl, std.math.maxInt(u32));

        // Populate synthetic peaked logits (typical softcapped range [-12, +12]) + poison padding columns > V.
        for (0..R) |r| {
            const row = logits_sl[r * S ..][0..S];
            for (0..V) |i| {
                row[i] = (rng.float(f32) * 2.0 - 1.0) * 6.0;
            }
            // Plant 12 distinct high-logit peaks so top-k/top-p/min-p all exercise real competition.
            for (0..12) |p| {
                const idx = rng.uintLessThan(usize, V);
                row[idx] = 8.0 + @as(f32, @floatFromInt(p)) * 0.35;
            }
            // Poison padding columns beyond vocab to prove stride-aware kernels never read >= vocab.
            for (V..S) |i| row[i] = 1e6;
        }

        // Mask row 0 (greedy), 3 (sparse), 6 (half), and 8..10 (all-masked greedy/topk/full).
        const sparse_allowed = [_]usize{ 7, V / 2, V - 3 };
        for ([_]usize{ 0, 3, 6, 8, 9, 10 }) |mr| {
            if (mr >= R) continue;
            const mrow = bits_sl[mr * words ..][0..words];
            if (mr == 3) {
                @memset(mrow, 0);
                for (sparse_allowed) |tok| mrow[tok / 32] |= (@as(u32, 1) << @intCast(tok % 32));
            } else if (mr >= 8) {
                @memset(mrow, 0);
            } else {
                for (mrow, 0..) |*w, wi| w.* = if ((wi & 1) == 0) 0x5555_5555 else 0xAAAA_AAAA;
            }
        }

        // Compute exact CPU reference via lanes.gpu_full.sample / argmax BEFORE GPU mutates logits_buf.
        const cpu_work = try a.alloc(f32, V);
        defer a.free(cpu_work);
        var expected: [16]u32 = @splat(0);
        for (0..R) |r| {
            @memcpy(cpu_work, logits_sl[r * S ..][0..V]);
            const mrow = bits_sl[r * words ..][0..words];
            for (cpu_work, 0..) |*v, i| {
                if (!lanes.grammar.allows(mrow, i)) v.* = -std.math.inf(f32);
            }
            const sp_opt = sp_configs[r % sp_configs.len];
            const pos: u32 = @intCast(100 + r * 7);
            if (sp_opt) |sp| {
                expected[r] = try gpu_full.sample(a, cpu_work, sp, pos, null);
            } else {
                expected[r] = lanes.gpu_rule.argmax(cpu_work);
            }
        }

        // Run GPU grammar mask + argmax + topk_slices/race + sample_full in a single CB.
        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        k.tree.grammarMaskF32(enc, .{ .buf = logits_buf }, .{ .buf = bits_buf }, .{
            .vocab = cs.vocab,
            .stride = cs.stride,
            .words = @intCast(words),
            .rows = cs.rows,
        });
        enc.barrier();

        for (0..R) |r| {
            const sp_opt = sp_configs[r % sp_configs.len];
            const row_l = mg.store.Ref{ .buf = logits_buf, .off = r * S * 4 };
            const row_t = mg.store.Ref{ .buf = toks_buf, .off = r * 4 };
            if (sp_opt) |sp| {
                var launch: lanes.gpu_rule.Launch(8) = .{};
                launch.put(sp, 100 + r * 7);
                const padded = launch.padded();
                if (sp.top_k >= 1 and sp.top_k <= 64 and cs.vocab >= 64) {
                    k.tree.topkSampleF32(
                        enc,
                        row_l,
                        row_t,
                        .{ .buf = ck_buf, .off = r * 32 * 64 * 4 },
                        .{ .buf = ci_buf, .off = r * 32 * 64 * 4 },
                        launch.seeds[0 .. 2 * padded],
                        launch.positions[0..padded],
                        launch.cfgs[0 .. 4 * padded],
                        launch.caps[0..padded],
                        1,
                        cs.vocab,
                        cs.stride,
                    );
                } else {
                    k.tree.sampleFullF32(
                        enc,
                        row_l,
                        row_t,
                        launch.seeds[0 .. 2 * padded],
                        launch.positions[0..padded],
                        launch.cfgs[0 .. 4 * padded],
                        launch.caps[0..padded],
                        1,
                        cs.vocab,
                        cs.stride,
                    );
                }
            } else {
                k.tree.argmaxF32(enc, row_l, row_t, 1, cs.vocab, cs.stride);
            }
        }
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        const got = toks_buf.slice(u32, R);
        for (0..R) |r| {
            try std.testing.expectEqual(expected[r], got[r]);
        }
    }
}

test "backend_tree: stageMaskRow and DrawPlan partition greedy, masked, topk, and full-vocab runs" {
    var dst: [4]u32 = undefined;
    mg.backend_tree.stageMaskRow(&dst, &.{}, 4);
    for (dst) |w| try std.testing.expectEqual(std.math.maxInt(u32), w);
    const short = [_]u32{ 0xA5A5_0001, 0x0000_00F0 };
    mg.backend_tree.stageMaskRow(&dst, &short, 4);
    try std.testing.expectEqualSlices(u32, &.{ 0xA5A5_0001, 0x0000_00F0, 0, 0 }, &dst);

    var s_greedy = try lanes.Stream.init(std.testing.allocator, .{ .id = "g", .prompt = &.{1}, .max_new = 4 });
    defer s_greedy.deinit(std.testing.allocator);
    var s_topk = try lanes.Stream.init(std.testing.allocator, .{
        .id = "k",
        .prompt = &.{1},
        .max_new = 4,
        .sampling = .{ .seed = 7, .temperature = 0.6, .top_k = 20, .top_p = 0.95 },
    });
    defer s_topk.deinit(std.testing.allocator);
    var s_full = try lanes.Stream.init(std.testing.allocator, .{
        .id = "f",
        .prompt = &.{1},
        .max_new = 4,
        .sampling = .{ .seed = 9, .temperature = 0.6, .top_k = 0, .top_p = 0.95, .min_p = 0.02 },
    });
    defer s_full.deinit(std.testing.allocator);

    const pos2 = [_]u64{ 10, 11 };
    const mask_g = [_]u32{ 0x11, 0x22, 0x33, 0x44 };
    const wins = [_]lanes.backend.Window{
        .{ .stream = &s_greedy, .pending = 1, .held = 0, .tokens = &.{2}, .parents = null, .positions = &pos2, .masks = &mask_g },
        .{ .stream = &s_topk, .pending = 3, .held = 0, .tokens = &.{4}, .parents = null, .positions = &pos2 },
        .{ .stream = &s_full, .pending = 5, .held = 0, .tokens = &.{6}, .parents = null, .positions = &pos2 },
    };
    var m_buf: [6 * 2]u32 = @splat(0);
    const plan = mg.backend_tree.DrawPlan.initWindows(&wins, 64, &m_buf);
    try std.testing.expectEqual(@as(u32, 6), plan.rows);
    try std.testing.expect(plan.has_mask and plan.any_work);
    try std.testing.expectEqual(mg.backend_tree.DrawMode.greedy_masked, plan.specs[0].mode);
    try std.testing.expectEqual(mg.backend_tree.DrawMode.greedy_masked, plan.specs[1].mode);
    try std.testing.expectEqual(mg.backend_tree.DrawMode.sampled_topk, plan.specs[2].mode);
    try std.testing.expectEqual(mg.backend_tree.DrawMode.sampled_topk, plan.specs[3].mode);
    try std.testing.expectEqual(mg.backend_tree.DrawMode.sampled_full, plan.specs[4].mode);
    try std.testing.expectEqual(mg.backend_tree.DrawMode.sampled_full, plan.specs[5].mode);
}

test "backend_tree: selectMode and canSingleGpuDraw cover vocab, top_k, and position bounds" {
    const bt = mg.backend_tree;
    const sp_k20: lanes.Sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 20, .top_p = 0.95 };
    const sp_k64: lanes.Sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 64, .top_p = 0.95 };
    const sp_k65: lanes.Sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 65, .top_p = 0.95 };
    const sp_k0: lanes.Sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 0.95, .min_p = 0.05 };
    const sp_k2000: lanes.Sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 2000, .top_p = 0.95 };

    try std.testing.expectEqual(bt.DrawMode.greedy_unmasked, bt.selectMode(null, false, 202048));
    try std.testing.expectEqual(bt.DrawMode.greedy_masked, bt.selectMode(null, true, 202048));
    try std.testing.expectEqual(bt.DrawMode.sampled_topk, bt.selectMode(sp_k20, false, 202048));
    try std.testing.expectEqual(bt.DrawMode.sampled_topk, bt.selectMode(sp_k64, true, 202048));
    try std.testing.expectEqual(bt.DrawMode.sampled_full, bt.selectMode(sp_k65, false, 202048));
    try std.testing.expectEqual(bt.DrawMode.sampled_full, bt.selectMode(sp_k0, false, 202048));
    try std.testing.expectEqual(bt.DrawMode.sampled_full, bt.selectMode(sp_k2000, true, 202048));
    try std.testing.expectEqual(bt.DrawMode.sampled_full, bt.selectMode(sp_k20, false, 32));

    const u32_max: u64 = std.math.maxInt(u32);
    try std.testing.expect(!bt.canSingleGpuDraw(0, sp_k20, 0));
    try std.testing.expect(bt.canSingleGpuDraw(202048, sp_k20, u32_max));
    try std.testing.expect(bt.canSingleGpuDraw(262144, sp_k0, u32_max));
    try std.testing.expect(!bt.canSingleGpuDraw(262145, sp_k0, 0));
    try std.testing.expect(!bt.canSingleGpuDraw(202048, sp_k20, u32_max + 1));
    try std.testing.expect(bt.canSingleGpuDraw(202048, null, u32_max + 1));
}

fn stepUlp(x: f32, dir: i8) f32 {
    if (dir > 0) return std.math.nextAfter(f32, x, std.math.inf(f32));
    if (dir < 0) return std.math.nextAfter(f32, x, -std.math.inf(f32));
    return x;
}

const AdversarialKind = enum { gumbel_tie, topk_tie, topp_tie, minp_tie, greedy_tie };

fn fillAdversarialRow(
    row: []f32,
    vocab: usize,
    sp_opt: ?lanes.Sampling,
    pos: u32,
    kind: AdversarialKind,
    ulp_dir: i8,
) void {
    @memset(row[0..vocab], -40.0);
    if (kind == .greedy_tie) {
        const a: usize = 31; // masked out when cs.masked is true
        const b: usize = @min(vocab - 9, 1021);
        const c: usize = @min(vocab - 5, 2039);
        row[a] = 9.0;
        row[b] = 7.0;
        row[c] = stepUlp(7.0, ulp_dir);
        return;
    }
    const sp = sp_opt.?;
    const inv_t: f32 = @floatCast(1.0 / @max(sp.temperature, 1e-6));
    switch (kind) {
        .greedy_tie => unreachable,
        .gumbel_tie => {
            const a: u32 = 17;
            const b: u32 = @intCast(@min(vocab - 5, 1337));
            const c: u32 = @intCast(@min(vocab - 3, 2713));
            const ga: f32 = -@log(-@log(gpu_full.raceUniform(sp.seed, pos, a)));
            const gb: f32 = -@log(-@log(gpu_full.raceUniform(sp.seed, pos, b)));
            const gc: f32 = -@log(-@log(gpu_full.raceUniform(sp.seed, pos, c)));
            const la: f32 = 5.0;
            const score_a: f32 = la * inv_t + ga;
            row[a] = la;
            row[b] = stepUlp((score_a - gb) / inv_t, ulp_dir);
            row[c] = stepUlp((score_a - gc) / inv_t, -ulp_dir);
        },
        .topk_tie => {
            const k: usize = if (sp.top_k > 0 and sp.top_k * 3 + 20 < vocab) sp.top_k else 20;
            for (0..k - 1) |i| row[10 + i * 3] = 6.0 + @as(f32, @floatFromInt(i)) * 0.01;
            const base: f32 = 4.0;
            row[10 + (k - 1) * 3] = base;
            row[10 + k * 3] = stepUlp(base, ulp_dir);
            row[10 + (k + 1) * 3] = stepUlp(base, -ulp_dir);
            row[10 + (k + 2) * 3] = base;
        },
        .topp_tie => {
            const a: usize = 23;
            const b: usize = @min(vocab - 7, 1029);
            const c: usize = @min(vocab - 4, 2053);
            const top_p: f64 = if (sp.top_p > 0.0 and sp.top_p < 1.0) sp.top_p else 0.9;
            const la: f32 = 10.0;
            const delta: f32 = @floatCast(@log((1.0 - top_p) / top_p));
            const lb: f32 = stepUlp(la + delta / inv_t, ulp_dir);
            row[a] = la;
            row[b] = lb;
            row[c] = stepUlp(lb, -1);
        },
        .minp_tie => {
            const a: usize = 31;
            const b: usize = @min(vocab - 9, 1543);
            const c: usize = @min(vocab - 5, 3079);
            const d: usize = @min(vocab - 2, 3511);
            const min_p: f64 = if (sp.min_p > 0.0) sp.min_p else 0.05;
            const min_log: f32 = @floatCast(@log(min_p));
            const la: f32 = 8.0;
            const thresh: f32 = (la * inv_t + min_log) / inv_t;
            row[a] = la;
            row[b] = stepUlp(thresh, ulp_dir);
            row[c] = stepUlp(thresh, -ulp_dir);
            row[d] = thresh;
        },
    }
}

test "Muse Glimmer adversarial 1-ULP near-tie parity: plain single-row GPU draw == multi-row verify GPU draw" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    const a = std.testing.allocator;
    const bt = mg.backend_tree;
    const Shape = struct { vocab: u32, stride: u32 };
    const shapes = [_]Shape{
        .{ .vocab = 4096, .stride = 4224 },
        .{ .vocab = 202048, .stride = 202112 },
    };

    const RowCase = struct {
        sp: ?lanes.Sampling,
        pos: u32,
        kind: AdversarialKind,
        ulp_dir: i8,
        masked: bool,
    };
    const cases = [_]RowCase{
        .{ .sp = null, .pos = 17, .kind = .greedy_tie, .ulp_dir = 0, .masked = true },
        .{ .sp = null, .pos = 18, .kind = .greedy_tie, .ulp_dir = 1, .masked = true },
        .{ .sp = .{ .seed = 101, .temperature = 0.7, .top_k = 0, .top_p = 0.9, .min_p = 0.05 }, .pos = 19, .kind = .gumbel_tie, .ulp_dir = 0, .masked = false },
        .{ .sp = .{ .seed = 102, .temperature = 0.6, .top_k = 20, .top_p = 0.95, .min_p = 0.02 }, .pos = 23, .kind = .gumbel_tie, .ulp_dir = 1, .masked = false },
        .{ .sp = .{ .seed = 103, .temperature = 0.8, .top_k = 64, .top_p = 0.9, .min_p = 0.05 }, .pos = 29, .kind = .gumbel_tie, .ulp_dir = -1, .masked = true },
        .{ .sp = .{ .seed = 104, .temperature = 0.7, .top_k = 2000, .top_p = 0.95, .min_p = 0.02 }, .pos = 31, .kind = .gumbel_tie, .ulp_dir = 1, .masked = false },
        .{ .sp = .{ .seed = 201, .temperature = 0.6, .top_k = 20, .top_p = 0.95, .min_p = 0.0 }, .pos = 41, .kind = .topk_tie, .ulp_dir = 1, .masked = false },
        .{ .sp = .{ .seed = 202, .temperature = 0.6, .top_k = 64, .top_p = 0.95, .min_p = 0.0 }, .pos = 43, .kind = .topk_tie, .ulp_dir = -1, .masked = true },
        .{ .sp = .{ .seed = 301, .temperature = 1.0, .top_k = 0, .top_p = 0.9, .min_p = 0.0 }, .pos = 53, .kind = .topp_tie, .ulp_dir = 1, .masked = false },
        .{ .sp = .{ .seed = 302, .temperature = 0.7, .top_k = 20, .top_p = 0.75, .min_p = 0.0 }, .pos = 59, .kind = .topp_tie, .ulp_dir = -1, .masked = true },
        .{ .sp = .{ .seed = 303, .temperature = 0.7, .top_k = 64, .top_p = 0.9, .min_p = 0.0 }, .pos = 61, .kind = .topp_tie, .ulp_dir = 0, .masked = false },
        .{ .sp = .{ .seed = 304, .temperature = 0.7, .top_k = 2000, .top_p = 0.9, .min_p = 0.0 }, .pos = 67, .kind = .topp_tie, .ulp_dir = 1, .masked = false },
        .{ .sp = .{ .seed = 401, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 0.05 }, .pos = 71, .kind = .minp_tie, .ulp_dir = 1, .masked = false },
        .{ .sp = .{ .seed = 402, .temperature = 0.8, .top_k = 20, .top_p = 0.95, .min_p = 0.05 }, .pos = 73, .kind = .minp_tie, .ulp_dir = -1, .masked = true },
        .{ .sp = .{ .seed = 403, .temperature = 0.8, .top_k = 64, .top_p = 0.95, .min_p = 0.1 }, .pos = 79, .kind = .minp_tie, .ulp_dir = 0, .masked = false },
        .{ .sp = .{ .seed = 404, .temperature = 0.8, .top_k = 2000, .top_p = 0.95, .min_p = 0.05 }, .pos = 83, .kind = .minp_tie, .ulp_dir = 1, .masked = true },
    };

    const R = cases.len;
    const staging: usize = mg.round.draw_staging_row;
    for (shapes) |sh| {
        const V: usize = sh.vocab;
        const S: usize = sh.stride;
        const words: usize = bt.maskWords(sh.vocab);
        const cfg = mg.config.Config{
            .layers = 2,
            .hidden = 128,
            .intermediate = 128,
            .n_heads = 4,
            .n_kv = 2,
            .head_dim = 128,
            .vocab = sh.vocab,
            .full_count = 1,
            .sliding_count = 1,
        };
        var sc = try mg.round.Scratch.initWithStride(dev, &cfg, 16, sh.stride);
        defer sc.deinit();

        const orig_logits = try a.alloc(f32, R * S);
        defer a.free(orig_logits);
        const orig_masks = try a.alloc(u32, R * words);
        defer a.free(orig_masks);

        var plan = bt.DrawPlan{ .rows = R, .has_mask = true, .any_work = true };
        for (cases, 0..) |cs, r| {
            const lrow = orig_logits[r * S ..][0..S];
            fillAdversarialRow(lrow, V, cs.sp, cs.pos, cs.kind, cs.ulp_dir);
            for (V..S) |i| lrow[i] = 1e6; // poison padding tail
            const mrow = orig_masks[r * words ..][0..words];
            @memset(mrow, std.math.maxInt(u32));
            if (cs.masked) {
                // Mask out token 31 (max in minp_tie) and every 5th token to shift boundaries under grammar masks.
                mrow[31 / 32] &= ~(@as(u32, 1) << @intCast(31 % 32));
                var tok: usize = 0;
                while (tok < V) : (tok += 5) {
                    if (tok != 17 and tok != 23 and tok != 1337) {
                        mrow[tok / 32] &= ~(@as(u32, 1) << @intCast(tok % 32));
                    }
                }
            }
            plan.specs[r] = .{
                .mode = bt.selectMode(cs.sp, cs.masked, sh.vocab),
                .sampling = cs.sp,
                .position = if (cs.sp != null) cs.pos else 0,
            };
        }

        // 1) Multi-row verify path (`encodeGpuDrawBufs`) across all R rows in one CB.
        @memcpy(sc.logits.slice(f32, R * S), orig_logits);
        @memcpy(sc.grammar_bits.slice(u32, R * words), orig_masks);
        {
            const cb = q.commandBuffer();
            const enc = cb.compute(.concurrent);
            bt.encodeGpuDrawBufs(&k.tree, &sc, enc, sh.vocab, &plan);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
        }
        var drafted: [R]u32 = undefined;
        @memcpy(&drafted, sc.tokens.slice(u32, R));

        // 2) Plain single-row GPU draw via disjoint staging row (`round.draw_staging_row`) + aliasing check.
        @memcpy(sc.logits.slice(f32, R * S), orig_logits);
        const toks_front = sc.tokens.slice(u32, R);
        for (0..R) |r| toks_front[r] = 0xDEAD_0000 | @as(u32, @intCast(r));

        const stage_logits = sc.logits.slice(f32, (staging + 1) * S)[staging * S ..][0..S];
        const stage_bits = sc.grammar_bits.slice(u32, (staging + 1) * words)[staging * words ..][0..words];
        for (cases, 0..) |cs, r| {
            @memcpy(stage_logits[0..V], orig_logits[r * S ..][0..V]);
            for (V..S) |i| stage_logits[i] = 1e6;
            if (cs.masked) bt.stageMaskRow(stage_bits, orig_masks[r * words ..][0..words], words);
            const cb = q.commandBuffer();
            const enc = cb.compute(.concurrent);
            bt.encodeRowDraw(&k.tree, &sc, enc, sh.vocab, staging, staging, plan.specs[r], cs.masked);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
            const plain_tok = sc.tokens.slice(u32, staging + 1)[staging];
            try std.testing.expectEqual(drafted[r], plain_tok);
        }

        // Verify disjoint staging never mutated active verify rows 0..R.
        try std.testing.expectEqualSlices(f32, orig_logits, sc.logits.slice(f32, R * S));
        for (0..R) |r| try std.testing.expectEqual(0xDEAD_0000 | @as(u32, @intCast(r)), toks_front[r]);

        // 3) Verify `queueOne` in-CB read-only row 0 -> staging token slot preserves row 0 logits & argmax.
        for (cases, 0..) |cs, r| {
            if (cs.masked or cs.sp == null) continue;
            @memcpy(sc.logits.slice(f32, S)[0..S], orig_logits[r * S ..][0..S]);
            sc.tokens.slice(u32, 1)[0] = 0xCAFE_BABE;
            const cb = q.commandBuffer();
            const enc = cb.compute(.concurrent);
            bt.encodeRowDraw(&k.tree, &sc, enc, sh.vocab, 0, staging, plan.specs[r], false);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
            try std.testing.expectEqual(drafted[r], sc.tokens.slice(u32, staging + 1)[staging]);
            try std.testing.expectEqual(@as(u32, 0xCAFE_BABE), sc.tokens.slice(u32, 1)[0]);
            try std.testing.expectEqualSlices(f32, orig_logits[r * S ..][0..V], sc.logits.slice(f32, S)[0..V]);
        }
    }
}
