//! GPU grammar mask + argmax parity and host DrawPlan unit tests for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const lanes = @import("lanes");
const metallib_mod = @import("muse_glimmer_metallib");

fn refArgmax(values: []const f32) u32 {
    var bv: f32 = -std.math.inf(f32);
    var bi: u32 = std.math.maxInt(u32);
    for (values, 0..) |v, i| {
        const idx: u32 = @intCast(i);
        if (v > bv or (v == bv and idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    return if (bi == std.math.maxInt(u32) or bv == -std.math.inf(f32)) 0 else bi;
}

fn stepUlp(x: f32, dir: i8) f32 {
    if (dir > 0) return std.math.nextAfter(f32, x, std.math.inf(f32));
    if (dir < 0) return std.math.nextAfter(f32, x, -std.math.inf(f32));
    return x;
}

fn clearBit(mask: []u32, tok: usize) void {
    mask[tok / 32] &= ~(@as(u32, 1) << @intCast(tok % 32));
}

fn setBit(mask: []u32, tok: usize) void {
    mask[tok / 32] |= (@as(u32, 1) << @intCast(tok % 32));
}

test "backend_tree: maskWords, stageMaskRow, selectMode, canSingleGpuDraw, and DrawPlan" {
    const bt = mg.backend_tree;
    try std.testing.expectEqual(@as(usize, 0), bt.maskWords(0));
    try std.testing.expectEqual(@as(usize, 1), bt.maskWords(1));
    try std.testing.expectEqual(@as(usize, 1), bt.maskWords(32));
    try std.testing.expectEqual(@as(usize, 2), bt.maskWords(33));
    try std.testing.expectEqual(@as(usize, 128), bt.maskWords(4096));
    try std.testing.expectEqual(@as(usize, 6314), bt.maskWords(202048));

    var dst: [4]u32 = undefined;
    bt.stageMaskRow(&dst, &.{}, 4);
    for (dst) |w| try std.testing.expectEqual(std.math.maxInt(u32), w);
    const short = [_]u32{ 0xA5A5_0001, 0x0000_00F0 };
    bt.stageMaskRow(&dst, &short, 4);
    try std.testing.expectEqualSlices(u32, &.{ 0xA5A5_0001, 0x0000_00F0, 0, 0 }, &dst);

    const sp_zero: lanes.Sampling = .{ .seed = 1, .temperature = 0.0, .top_k = 20, .top_p = 0.95 };
    const sp_hot: lanes.Sampling = .{ .seed = 2, .temperature = 0.8, .top_k = 20, .top_p = 0.95 };
    try std.testing.expectEqual(bt.DrawMode.greedy_unmasked, bt.selectMode(null, false));
    try std.testing.expectEqual(bt.DrawMode.greedy_masked, bt.selectMode(null, true));
    try std.testing.expectEqual(bt.DrawMode.greedy_unmasked, bt.selectMode(sp_zero, false));
    try std.testing.expectEqual(bt.DrawMode.greedy_masked, bt.selectMode(sp_zero, true));
    try std.testing.expectEqual(bt.DrawMode.sampled_host, bt.selectMode(sp_hot, false));
    try std.testing.expectEqual(bt.DrawMode.sampled_host, bt.selectMode(sp_hot, true));

    try std.testing.expect(!bt.canSingleGpuDraw(0, null, true));
    try std.testing.expect(!bt.canSingleGpuDraw(202048, null, false));
    try std.testing.expect(bt.canSingleGpuDraw(202048, null, true));
    try std.testing.expect(bt.canSingleGpuDraw(202048, sp_zero, true));
    try std.testing.expect(!bt.canSingleGpuDraw(202048, sp_hot, false));
    try std.testing.expect(!bt.canSingleGpuDraw(202048, sp_hot, true));

    var s_greedy = try lanes.Stream.init(std.testing.allocator, .{ .id = "g", .prompt = &.{1}, .max_new = 4 });
    defer s_greedy.deinit(std.testing.allocator);
    var s_unmasked = try lanes.Stream.init(std.testing.allocator, .{ .id = "u", .prompt = &.{1}, .max_new = 4 });
    defer s_unmasked.deinit(std.testing.allocator);
    var s_sampled = try lanes.Stream.init(std.testing.allocator, .{
        .id = "s",
        .prompt = &.{1},
        .max_new = 4,
        .sampling = sp_hot,
    });
    defer s_sampled.deinit(std.testing.allocator);

    const pos2 = [_]u64{ 10, 11 };
    const mask_g = [_]u32{ 0x11, 0x22, 0x33, 0x44 };
    const mask_s = [_]u32{ 0x55, 0x66, 0x77, 0x88 };
    const wins = [_]lanes.backend.Window{
        .{ .stream = &s_greedy, .pending = 1, .held = 0, .tokens = &.{2}, .parents = null, .positions = &pos2, .masks = &mask_g },
        .{ .stream = &s_unmasked, .pending = 3, .held = 0, .tokens = &.{4}, .parents = null, .positions = &pos2 },
        .{ .stream = &s_sampled, .pending = 5, .held = 0, .tokens = &.{6}, .parents = null, .positions = &pos2, .masks = &mask_s },
    };
    var m_buf: [6 * 2]u32 = @splat(0);
    const plan = bt.DrawPlan.initWindows(&wins, 64, &m_buf);
    try std.testing.expectEqual(@as(u32, 6), plan.rows);
    try std.testing.expect(plan.has_mask and plan.any_work);
    try std.testing.expectEqual(bt.DrawMode.greedy_masked, plan.modes[0]);
    try std.testing.expectEqual(bt.DrawMode.greedy_masked, plan.modes[1]);
    try std.testing.expectEqual(bt.DrawMode.greedy_unmasked, plan.modes[2]);
    try std.testing.expectEqual(bt.DrawMode.greedy_unmasked, plan.modes[3]);
    try std.testing.expectEqual(bt.DrawMode.sampled_host, plan.modes[4]);
    try std.testing.expectEqual(bt.DrawMode.sampled_host, plan.modes[5]);
    try std.testing.expectEqualSlices(u32, &.{ 0x11, 0x22, 0x33, 0x44 }, m_buf[0..4]);
    for (m_buf[4..12]) |w| try std.testing.expectEqual(std.math.maxInt(u32), w);
}

test "Muse Glimmer GPU grammar mask + argmax parity vs host (ties, 1-ULP, NaN, all-masked, padded stride)" {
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
    const Case = struct { vocab: u32, stride: u32 };
    const cases = [_]Case{
        .{ .vocab = 4096, .stride = 4096 },
        .{ .vocab = 4096, .stride = 4224 },
        .{ .vocab = 202048, .stride = 202112 },
    };

    const R: usize = 11;
    var prng = std.Random.DefaultPrng.init(0x5A11_9E01);
    const rng = prng.random();

    for (cases) |cs| {
        const V: usize = cs.vocab;
        const S: usize = cs.stride;
        const words: usize = mg.backend_tree.maskWords(cs.vocab);

        const logits_buf = try dev.buffer(R * S * 4, opts);
        defer logits_buf.deinit();
        const bits_buf = try dev.buffer(R * words * 4, opts);
        defer bits_buf.deinit();
        const toks_buf = try dev.buffer(R * 4, opts);
        defer toks_buf.deinit();

        const logits_sl = logits_buf.slice(f32, R * S);
        const bits_sl = bits_buf.slice(u32, R * words);
        @memset(bits_sl, std.math.maxInt(u32));

        for (0..R) |r| {
            const row = logits_sl[r * S ..][0..S];
            for (0..V) |i| row[i] = (rng.float(f32) * 2.0 - 1.0) * 6.0;
            for (V..S) |i| row[i] = 1e6; // poison padding tail
        }

        // Row 0: half-masked random peaked logits.
        {
            const row = logits_sl[0..S];
            const mrow = bits_sl[0..words];
            for (0..12) |p| row[rng.uintLessThan(usize, V)] = 8.0 + @as(f32, @floatFromInt(p)) * 0.35;
            for (mrow, 0..) |*w, wi| w.* = if ((wi & 1) == 0) 0x5555_5555 else 0xAAAA_AAAA;
        }
        // Row 1: sparse 3-token mask.
        {
            const mrow = bits_sl[1 * words ..][0..words];
            @memset(mrow, 0);
            setBit(mrow, 7);
            setBit(mrow, V / 2);
            setBit(mrow, V - 3);
        }
        // Row 2: exact equal-logit tie across simdgroups & thread strides -> lowest allowed index wins.
        {
            const row = logits_sl[2 * S ..][0..S];
            const mrow = bits_sl[2 * words ..][0..words];
            @memset(row[0..V], -12.0);
            row[13] = 9.5; // masked out
            row[37] = 7.25; // lowest allowed tie -> must win
            row[1061] = 7.25;
            row[V - 5] = 7.25;
            clearBit(mrow, 13);
        }
        // Row 3: signed-zero tie (-0.0 == +0.0) -> lowest allowed index wins.
        {
            const row = logits_sl[3 * S ..][0..S];
            @memset(row[0..V], -5.0);
            row[19] = -0.0;
            row[1043] = 0.0;
        }
        // Row 4: 1-ULP tie (+1 ULP at higher index beats lower index).
        {
            const row = logits_sl[4 * S ..][0..S];
            const mrow = bits_sl[4 * words ..][0..words];
            @memset(row[0..V], -10.0);
            row[31] = 11.0; // masked out
            row[512] = 7.0;
            row[V - 11] = stepUlp(7.0, 1);
            clearBit(mrow, 31);
        }
        // Row 5: 1-ULP tie (-1 ULP at higher index loses to lower index).
        {
            const row = logits_sl[5 * S ..][0..S];
            const mrow = bits_sl[5 * words ..][0..words];
            @memset(row[0..V], -10.0);
            row[31] = 11.0; // masked out
            row[512] = 7.0;
            row[V - 11] = stepUlp(7.0, -1);
            clearBit(mrow, 31);
        }
        // Row 6: NaN handling (allowed NaN skipped, masked NaN overwritten to -inf, finite peak wins).
        {
            const row = logits_sl[6 * S ..][0..S];
            const mrow = bits_sl[6 * words ..][0..words];
            @memset(row[0..V], -8.0);
            row[0] = std.math.nan(f32);
            row[17] = std.math.nan(f32);
            row[1025] = 3.5;
            row[2049] = 4.25; // masked out
            clearBit(mrow, 17);
            clearBit(mrow, 2049);
        }
        // Row 7: all-NaN row -> returns 0.
        @memset(logits_sl[7 * S ..][0..V], std.math.nan(f32));
        // Row 8: all-masked (-inf) row -> returns 0.
        @memset(bits_sl[8 * words ..][0..words], 0);
        // Row 9: +inf tie -> lowest allowed index wins.
        {
            const row = logits_sl[9 * S ..][0..S];
            const mrow = bits_sl[9 * words ..][0..words];
            row[5] = std.math.inf(f32); // masked out
            row[63] = std.math.inf(f32); // must win
            row[V - 1] = std.math.inf(f32);
            clearBit(mrow, 5);
        }
        // Row 10: mixed NaN/-inf (token 0 allowed & NaN, token 1 masked to -inf, remaining NaN) -> returns 0.
        {
            @memset(logits_sl[10 * S ..][0..V], std.math.nan(f32));
            clearBit(bits_sl[10 * words ..][0..words], 1);
        }

        const cpu_work = try a.alloc(f32, V);
        defer a.free(cpu_work);
        var expected: [R]u32 = undefined;
        for (0..R) |r| {
            @memcpy(cpu_work, logits_sl[r * S ..][0..V]);
            const mrow = bits_sl[r * words ..][0..words];
            for (cpu_work, 0..) |*v, i| {
                if (!lanes.grammar.allows(mrow, i)) v.* = -std.math.inf(f32);
            }
            expected[r] = refArgmax(cpu_work);
        }
        try std.testing.expectEqual(@as(u32, 37), expected[2]);
        try std.testing.expectEqual(@as(u32, 19), expected[3]);
        try std.testing.expectEqual(@as(u32, @intCast(V - 11)), expected[4]);
        try std.testing.expectEqual(@as(u32, 512), expected[5]);
        try std.testing.expectEqual(@as(u32, 1025), expected[6]);
        try std.testing.expectEqual(@as(u32, 0), expected[7]);
        try std.testing.expectEqual(@as(u32, 0), expected[8]);
        try std.testing.expectEqual(@as(u32, 63), expected[9]);
        try std.testing.expectEqual(@as(u32, 0), expected[10]);

        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        k.tree.grammarMaskF32(enc, .{ .buf = logits_buf }, .{ .buf = bits_buf }, .{
            .vocab = cs.vocab,
            .stride = cs.stride,
            .words = @intCast(words),
            .rows = R,
        });
        enc.barrier();
        k.tree.argmaxF32(enc, .{ .buf = logits_buf }, .{ .buf = toks_buf }, R, cs.vocab, cs.stride);
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        const got = toks_buf.slice(u32, R);
        for (0..R) |r| try std.testing.expectEqual(expected[r], got[r]);
    }

    // Vocab 64 (unpadded + padded): token 0 allowed & NaN, token 1 masked (-inf), rest NaN -> 0.
    const small_cases = [_]Case{
        .{ .vocab = 64, .stride = 64 },
        .{ .vocab = 64, .stride = 128 },
    };
    for (small_cases) |cs| {
        const V: usize = cs.vocab;
        const S: usize = cs.stride;
        const words: usize = mg.backend_tree.maskWords(cs.vocab);

        const logits_buf = try dev.buffer(S * 4, opts);
        defer logits_buf.deinit();
        const bits_buf = try dev.buffer(words * 4, opts);
        defer bits_buf.deinit();
        const toks_buf = try dev.buffer(4, opts);
        defer toks_buf.deinit();

        const row = logits_buf.slice(f32, S);
        const mrow = bits_buf.slice(u32, words);
        @memset(row[0..V], std.math.nan(f32));
        for (V..S) |i| row[i] = 1e6;
        @memset(mrow, std.math.maxInt(u32));
        clearBit(mrow, 1);

        var cpu_row: [64]f32 = undefined;
        @memcpy(&cpu_row, row[0..V]);
        for (&cpu_row, 0..) |*v, i| {
            if (!lanes.grammar.allows(mrow, i)) v.* = -std.math.inf(f32);
        }
        try std.testing.expectEqual(@as(u32, 0), refArgmax(&cpu_row));

        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        k.tree.grammarMaskF32(enc, .{ .buf = logits_buf }, .{ .buf = bits_buf }, .{
            .vocab = cs.vocab,
            .stride = cs.stride,
            .words = @intCast(words),
            .rows = 1,
        });
        enc.barrier();
        k.tree.argmaxF32(enc, .{ .buf = logits_buf }, .{ .buf = toks_buf }, 1, cs.vocab, cs.stride);
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
        try std.testing.expectEqual(@as(u32, 0), toks_buf.slice(u32, 1)[0]);
    }
}

test "Muse Glimmer disjoint staging row: plain drawSingleGpu path == multi-row verify with zero aliasing" {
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

    const R: usize = 6;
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

        @memset(orig_logits, -20.0);
        @memset(orig_masks, std.math.maxInt(u32));
        for (0..R) |r| {
            const lrow = orig_logits[r * S ..][0..S];
            const mrow = orig_masks[r * words ..][0..words];
            for (V..S) |i| lrow[i] = 1e6;
            switch (r) {
                0 => {
                    lrow[31] = 9.0;
                    lrow[1021] = 7.0;
                    lrow[2039] = 7.0; // exact tie -> 1021 wins
                    clearBit(mrow, 31);
                },
                1 => {
                    lrow[31] = 9.0;
                    lrow[1021] = 7.0;
                    lrow[2039] = stepUlp(7.0, 1); // +1 ULP -> 2039 wins
                    clearBit(mrow, 31);
                },
                2 => {
                    lrow[31] = 9.0;
                    lrow[1021] = 7.0;
                    lrow[2039] = stepUlp(7.0, -1); // -1 ULP -> 1021 wins
                    clearBit(mrow, 31);
                },
                3 => {
                    lrow[0] = std.math.nan(f32);
                    lrow[777] = 5.5;
                    lrow[1555] = 8.0;
                    clearBit(mrow, 1555);
                },
                4 => @memset(mrow, 0), // all-masked -> 0
                5 => @memset(lrow[0..V], std.math.nan(f32)), // all-NaN -> 0
                else => unreachable,
            }
        }

        var plan = bt.DrawPlan{ .rows = R, .has_mask = true, .any_work = true };
        for (0..R) |r| plan.modes[r] = .greedy_masked;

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

        // 2) Single-row plain path via disjoint `round.draw_staging_row` + aliasing guard.
        @memcpy(sc.logits.slice(f32, R * S), orig_logits);
        const toks_front = sc.tokens.slice(u32, R);
        for (0..R) |r| toks_front[r] = 0xDEAD_0000 | @as(u32, @intCast(r));

        const stage_logits = sc.logits.slice(f32, (staging + 1) * S)[staging * S ..][0..S];
        const stage_bits = sc.grammar_bits.slice(u32, (staging + 1) * words)[staging * words ..][0..words];
        for (0..R) |r| {
            @memcpy(stage_logits[0..V], orig_logits[r * S ..][0..V]);
            for (V..S) |i| stage_logits[i] = 1e6;
            bt.stageMaskRow(stage_bits, orig_masks[r * words ..][0..words], words);
            const cb = q.commandBuffer();
            const enc = cb.compute(.concurrent);
            bt.encodeRowDraw(&k.tree, &sc, enc, sh.vocab, staging, staging);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
            const plain_tok = sc.tokens.slice(u32, staging + 1)[staging];
            try std.testing.expectEqual(drafted[r], plain_tok);
        }

        // Verify disjoint staging never mutated active verify rows 0..R (bitwise to handle NaN cells).
        const orig_u32 = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(orig_logits));
        const live_u32 = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(sc.logits.slice(f32, R * S)));
        try std.testing.expectEqualSlices(u32, orig_u32, live_u32);
        for (0..R) |r| try std.testing.expectEqual(0xDEAD_0000 | @as(u32, @intCast(r)), toks_front[r]);
    }
}

test "unmasked host sampling leaves mask scratch untouched" {
    const a = std.testing.allocator;
    const sampling: lanes.Sampling = .{ .seed = 42, .temperature = 0.8, .top_k = 0, .top_p = 0.95 };
    var s = try lanes.Stream.init(a, .{ .id = "draw", .prompt = &.{1}, .max_new = 1, .sampling = sampling });
    defer s.deinit(a);
    var metal: mg.backend.Metal = undefined;
    metal.a = a;
    var scratch = [_]f32{ -9, -9, -9 };
    metal.values = &scratch;
    const logits = [_]f32{ 1, 2, 3 };
    const expected = try lanes.gpu_full.sample(a, &logits, sampling, 7, null);
    try std.testing.expectEqual(expected, try metal.draw(&s, &logits, null, 7, &.{}));
    try std.testing.expectEqualSlices(f32, &.{ -9, -9, -9 }, &scratch);
    try std.testing.expectEqual(0, try metal.draw(&s, &logits, null, 7, &.{1}));
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3 }, &logits);
}
