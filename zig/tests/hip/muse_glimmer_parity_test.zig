//! Muse Glimmer HIP exact parity: FP32 teacher-forced logits & argmax, sliding-window rollover, and full-128K parity.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const serve = @import("hip_serve");
const family = @import("muse_glimmer");
const platform = @import("sys");
const h = @import("muse_glimmer_parity_helpers.zig");
const c = family.config;
const Engine = family.engine.Engine;
const a = std.testing.allocator;

test "muse_glimmer HIP parity host: exact FP32 tally rejects shifts, near-ties, NaN and argmax flips" {
    var ok: h.Tally = .{};
    const r0 = [_]f32{ -1.5, 4.25, 4.2500005, 0.0 };
    const g0 = [_]f32{ -1.5, 4.25, 4.2500005, 0.0 };
    ok.row(&r0, &g0, 2, 0);
    try ok.checkRef();
    try ok.checkExactBits();

    // Constant shifts above max_ref_mean_abs (0.05) fail even cross-implementation checkRef.
    var shift: h.Tally = .{};
    const g_shift = [_]f32{ r0[0] + 0.0625, r0[1] + 0.0625, r0[2] + 0.0625, r0[3] + 0.0625 };
    shift.row(&r0, &g_shift, 2, 0);
    try std.testing.expectEqual(@as(f64, 0.0), shift.kl_max);
    try std.testing.expectEqual(@as(usize, 0), shift.flips);
    try std.testing.expectEqual(@as(usize, r0.len), shift.bit_diffs);
    try std.testing.expectError(error.TestUnexpectedResult, shift.checkRef());
    try std.testing.expectError(error.TestExpectedEqual, shift.checkExactBits());

    // Even a 1-ULP shift below max_ref_mean_abs fails checkExactBits.
    var tiny: h.Tally = .{};
    const g_tiny = [_]f32{ r0[0] + 0.0078125, r0[1] + 0.0078125, r0[2] + 0.0078125, r0[3] + 0.0078125 };
    tiny.row(&r0, &g_tiny, 2, 0);
    try tiny.checkRef();
    try std.testing.expectError(error.TestExpectedEqual, tiny.checkExactBits());

    // A >= 1-BF16-ULP flip must fail both checkRef and checkExactBits.
    var flip: h.Tally = .{};
    const r_clear = [_]f32{ -1.5, 4.25, 4.29, 0.0 };
    const g_clear = [_]f32{ -1.5, 4.29, 4.25, 0.0 };
    flip.row(&r_clear, &g_clear, 1, 0);
    try std.testing.expectEqual(@as(usize, 1), flip.flips);
    try std.testing.expectEqual(@as(usize, 0), flip.sub_ulp_ties);
    try std.testing.expectEqual(@as(usize, 0), flip.gpu_flips);
    try std.testing.expectError(error.TestExpectedEqual, flip.checkRef());
    try std.testing.expectError(error.TestExpectedEqual, flip.checkExactBits());

    // A sub-BF16-ULP near-tie fails checkExactBits, is bounded in checkRef, and fails once > max_ref_sub_ulp_ties.
    var tie: h.Tally = .{};
    const g_tie = [_]f32{ -1.5, 4.2500005, 4.25, 0.0 };
    tie.row(&r0, &g_tie, 1, 0);
    try std.testing.expectEqual(@as(usize, 0), tie.flips);
    try std.testing.expectEqual(@as(usize, 1), tie.sub_ulp_ties);
    try std.testing.expectEqual(@as(usize, 0), tie.gpu_flips);
    try tie.checkRef();
    try std.testing.expectError(error.TestExpectedEqual, tie.checkExactBits());
    tie.row(&r0, &g_tie, 1, 1);
    try std.testing.expectError(error.TestUnexpectedResult, tie.checkRef());

    // GPU argmax pick disagreeing with host FP32 argmax must fail even when logits match.
    var bad_gpu: h.Tally = .{};
    bad_gpu.row(&r0, &g0, 1, 0);
    try std.testing.expectEqual(@as(usize, 1), bad_gpu.gpu_flips);
    try std.testing.expectError(error.TestExpectedEqual, bad_gpu.checkRef());
    try std.testing.expectError(error.TestExpectedEqual, bad_gpu.checkExactBits());

    // Nonfinite logits fail checkRef, and argmaxF32 preserves lowest-index tie-break and NaN-first order.
    var nf: h.Tally = .{};
    const g_nan = [_]f32{ 0.0, std.math.nan(f32), 4.25, 1.0 };
    nf.row(&r0, &g_nan, 1, 0);
    try std.testing.expectEqual(@as(usize, 1), nf.nonfinite);
    try std.testing.expectError(error.TestExpectedEqual, nf.checkRef());
    try std.testing.expectEqual(@as(u32, 1), h.argmaxF32(&.{ 1.0, 5.0, 5.0, 2.0 }));
    try std.testing.expectEqual(@as(u32, 1), h.argmaxF32(&g_nan));
}

test "muse_glimmer HIP parity host: single-BF16 attention probability matches CUDA 0x0000 witness" {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hip.mg_attention.d)));
    const p0: f32 = @exp(-8.0 * scale);
    const p1: f32 = 1.0;
    const hi0: f32 = core.contract.spec.fromBf16(core.contract.spec.toBf16(p0));
    const hi1: f32 = core.contract.spec.fromBf16(core.contract.spec.toBf16(p1));
    const v0: f32 = 1.0;
    const v1: f32 = -0.4921875;
    const l: f32 = p0 + p1;
    const sig0: f32 = 0.5;
    const single_out = core.contract.spec.toBf16((hi0 * v0 + hi1 * v1) / l * sig0);
    try std.testing.expectEqual(@as(u16, 0x0000), single_out);
    const lo0: f32 = core.contract.spec.fromBf16(core.contract.spec.toBf16(p0 - hi0));
    const two_term_out = core.contract.spec.toBf16((hi0 * v0 + hi1 * v1 + lo0 * v0) / l * sig0);
    try std.testing.expectEqual(@as(u16, 0x399b), two_term_out);
}

test "muse_glimmer HIP parity host: rollover and 128K window plans wrap the sliding ring and size cleanly" {
    const plan_mod = @import("muse_glimmer").kv;
    const rollover_plan = plan_mod.Plan.of(h.rollover_len + 256, 512, family.engine.round_rows, 1, plan_mod.pagesFor(h.rollover_len + 256));
    try std.testing.expect(h.rollover_len > c.sliding_window);
    try std.testing.expect(h.rollover_len / hip.mg_attention.page >= rollover_plan.wrap);

    const p128 = plan_mod.Plan.of(h.context_128k, family.engine.default_chunk, family.engine.round_rows, 1, plan_mod.pagesFor(h.context_128k));
    try std.testing.expectEqual(@as(u32, h.context_128k / hip.mg_attention.page), p128.full);
    try std.testing.expect(p128.wrap < p128.full);
    const tap_reach = serve.draft_config.tap_window;
    try std.testing.expect(h.context_128k > tap_reach and family.draft.ringRows(family.engine.round_rows) > tap_reach);
    // 128K prompt/tail boundary aligns to page 2047 so tail writes never touch ring pages 2015..2046.
    const prompt_len = h.context_128k - h.decode_128k_steps;
    try std.testing.expectEqual(@as(usize, 0), prompt_len % hip.mg_attention.page);
    try std.testing.expect(p128.wrap > (h.context_128k - 1) / hip.mg_attention.page - (prompt_len - c.sliding_window + 1) / hip.mg_attention.page);
}

test "muse_glimmer HIP parity host: short fixture selects 8-wave verify (supers <= 2) and 32-row prompt batches" {
    const attn = hip.mg_attention;
    try std.testing.expectEqual(@as(usize, 0), h.short_prefix_len % attn.page);
    try std.testing.expectEqual(@as(usize, 0), h.short_tail_len % attn.page);
    try std.testing.expectEqual(@as(usize, 32), h.prompt_batch_rows);
    try std.testing.expectEqual(@as(usize, 0), h.short_tail_len % h.prompt_batch_rows);
    try std.testing.expectEqual(@as(usize, 0), h.decode_128k_steps % h.prompt_batch_rows);

    var off: usize = 0;
    var saw_s1 = false;
    var saw_s2 = false;
    for (h.short_verify_sizes) |n| {
        var meta: [16]attn.RowMeta = undefined;
        var groups: [16]attn.Group = undefined;
        for (0..n) |i| meta[i] = .{ .pos = @intCast(h.short_prefix_len + off + i), .seq = 0 };
        const gn = try attn.buildGroups(meta[0..n], &groups);
        const max_g = attn.maxGroupRows(groups[0..gn]);
        const s_ring = attn.verifySupersForGroups(meta[0..n], groups[0..gn], family.kv.windowOf(.ring));
        const s_full = attn.verifySupersForGroups(meta[0..n], groups[0..gn], family.kv.windowOf(.full));
        const s_max = @max(s_ring, s_full);
        try std.testing.expect(max_g <= 8 and s_max <= 2);
        if (s_max == 1) saw_s1 = true;
        if (s_max == 2) saw_s2 = true;
        off += n;
    }
    try std.testing.expectEqual(h.short_tail_len, off);
    try std.testing.expect(saw_s1 and saw_s2);

    var m128: [8]attn.RowMeta = undefined;
    var g128: [8]attn.Group = undefined;
    for (0..8) |i| m128[i] = .{ .pos = @intCast(h.context_128k - h.decode_128k_steps + i), .seq = 0 };
    const gn128 = try attn.buildGroups(&m128, &g128);
    try std.testing.expect(attn.verifySupersForGroups(&m128, g128[0..gn128], family.kv.windowOf(.full)) > 2);
    try std.testing.expect(attn.verifySupersForGroups(&m128, g128[0..gn128], family.kv.windowOf(.ring)) > 2);
}

test "muse_glimmer HIP parity host: tail KV restore and sentinel poisoning catches omitted tail writes" {
    var r = h.mockHipRuntime();
    const stream: hip.Stream = .{ .r = &r, .handle = null };
    const plan: family.kv.Plan = .{ .wrap = 6, .wide = 6, .full = 6, .streams = 1, .pages = 6 };
    var kv = try family.kv.Kv.init(a, &r, plan);
    defer kv.deinit(a);
    try kv.open(0, 384);

    const prompt_len: usize = 192;
    const end: usize = 256;
    const tail_p0 = prompt_len / hip.mg_attention.page;
    const tail_p1 = end / hip.mg_attention.page;
    try h.writeKvPagesPattern(a, &kv, 0, 0, tail_p0, 0x11, null, null);
    const pre_hash = try h.hashLiveKvBytes(a, &kv, 0, prompt_len);

    var retained: family.snap.Retained = .{};
    defer _ = retained.drain(a, stream);
    const pre_tail = try family.snap.save(a, &r, stream, &kv, 0, .{}, @intCast(prompt_len), &retained);
    defer family.snap.drop(a, stream, &retained, pre_tail);

    // Baseline decode arm: poison tail, then write expected tail KV bytes.
    try h.poisonTailKvPages(a, &kv, 0, prompt_len, end, h.sentinel_decode);
    try h.writeKvPagesPattern(a, &kv, 0, tail_p0, tail_p1, 0x42, null, null);
    const kv_plain = try h.hashLiveKvBytes(a, &kv, 0, end);

    // Negative witness: without poisoning, omitting the next arm's tail write would falsely match kv_plain.
    const kv_stale_pass = try h.hashLiveKvBytes(a, &kv, 0, end);
    try std.testing.expectEqualSlices(u8, &kv_plain.digest, &kv_stale_pass.digest);

    // Planted fault 1: restore pre-tail + poison verify tail; omitted write is caught while pre-tail stays intact.
    try family.snap.restore(stream, &kv, 0, .{}, pre_tail);
    try h.poisonTailKvPages(a, &kv, 0, prompt_len, end, h.sentinel_verify);
    try std.testing.expectEqualSlices(u8, &pre_hash.digest, &(try h.hashLiveKvBytes(a, &kv, 0, prompt_len)).digest);
    const kv_omitted = try h.hashLiveKvBytes(a, &kv, 0, end);
    try std.testing.expect(!std.mem.eql(u8, &kv_plain.digest, &kv_omitted.digest));

    // Planted fault 2: omitting even one sliding plane (layer 0 plane 0) or one full layer (layer 3) is caught.
    try h.writeKvPagesPattern(a, &kv, 0, tail_p0, tail_p1, 0x42, 0, 0);
    try std.testing.expect(!std.mem.eql(u8, &kv_plain.digest, &(try h.hashLiveKvBytes(a, &kv, 0, end)).digest));
    try h.poisonTailKvPages(a, &kv, 0, prompt_len, end, h.sentinel_verify);
    try h.writeKvPagesPattern(a, &kv, 0, tail_p0, tail_p1, 0x42, 3, null);
    try std.testing.expect(!std.mem.eql(u8, &kv_plain.digest, &(try h.hashLiveKvBytes(a, &kv, 0, end)).digest));

    // Planted fault 3: restore repairs pre-tail corruption, prompt sentinel differs, and full write matches kv_plain.
    try h.writeKvPagesPattern(a, &kv, 0, 0, 1, 0xEE, null, null);
    try std.testing.expect(!std.mem.eql(u8, &pre_hash.digest, &(try h.hashLiveKvBytes(a, &kv, 0, prompt_len)).digest));
    try family.snap.restore(stream, &kv, 0, .{}, pre_tail);
    try h.poisonTailKvPages(a, &kv, 0, prompt_len, end, h.sentinel_prompt);
    try std.testing.expectEqualSlices(u8, &pre_hash.digest, &(try h.hashLiveKvBytes(a, &kv, 0, prompt_len)).digest);
    const kv_poison_prompt = try h.hashLiveKvBytes(a, &kv, 0, end);
    try std.testing.expect(!std.mem.eql(u8, &kv_plain.digest, &kv_poison_prompt.digest));
    try std.testing.expect(!std.mem.eql(u8, &kv_omitted.digest, &kv_poison_prompt.digest));
    try h.writeKvPagesPattern(a, &kv, 0, tail_p0, tail_p1, 0x42, null, null);
    try std.testing.expectEqualSlices(u8, &kv_plain.digest, &(try h.hashLiveKvBytes(a, &kv, 0, end)).digest);
}

test "muse_glimmer HIP parity host: 128K draft acceptance check rejects zero accepted drafts" {
    const ok: h.GreedyRun = .{ .tokens = &.{}, .drafted = 32, .accepted = 12 };
    try ok.checkDraftAcceptance();
    try std.testing.expectEqual(@as(f64, 12.0 / 32.0), ok.acceptanceRate());

    const zero_accepted: h.GreedyRun = .{ .tokens = &.{}, .drafted = 32, .accepted = 0 };
    try std.testing.expectEqual(@as(f64, 0.0), zero_accepted.acceptanceRate());
    try std.testing.expectError(error.TestUnexpectedResult, zero_accepted.checkDraftAcceptance());

    const zero_drafted: h.GreedyRun = .{ .tokens = &.{}, .drafted = 0, .accepted = 0 };
    try std.testing.expectEqual(@as(f64, 0.0), zero_drafted.acceptanceRate());
    try std.testing.expectError(error.TestUnexpectedResult, zero_drafted.checkDraftAcceptance());

    const over_accepted: h.GreedyRun = .{ .tokens = &.{}, .drafted = 16, .accepted = 17 };
    try std.testing.expectError(error.TestUnexpectedResult, over_accepted.checkDraftAcceptance());
}

test "muse_glimmer HIP parity: teacher-forced FP32 logits match PyTorch and are bit-exact across prompt, verify and decode" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    const ids_path = platform.getenv("TF_MG_IDS") orelse return error.MissingReferenceIds;
    const rows_path = platform.getenv("TF_MG_ROWS") orelse return error.MissingReferenceRows;
    const ids_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, ids_path, a, .limited(4 << 20));
    defer a.free(ids_bytes);
    const parsed = try std.json.parseFromSlice([]u32, a, ids_bytes, .{});
    defer parsed.deinit();
    const ids = parsed.value;
    const rows_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, rows_path, a, .limited(4 << 30));
    defer a.free(rows_bytes);
    const arr = try core.npy.parse(rows_bytes);
    try std.testing.expectEqualStrings("<f4", arr.descr);
    try std.testing.expectEqual(ids.len * c.vocab * 4, arr.data.len);
    const ref = try a.alloc(f32, ids.len * c.vocab);
    defer a.free(ref);
    @memcpy(std.mem.sliceAsBytes(ref), arr.data);
    const window: usize = @max(@as(usize, 4096), ids.len + 256);
    const chunk: usize = @max(256, @min(@as(usize, 4096), std.mem.alignForward(usize, ids.len, 32)));
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    const e = try Engine.load(a, std.testing.io, dev, dir, .{ .window = window, .streams = 1, .chunk = chunk });
    defer e.deinit();
    try e.kv.open(0, window);

    const rounds_buf = try a.alloc(f32, ids.len * c.vocab);
    defer a.free(rounds_buf);
    var rounds: h.Tally = .{};
    var at: usize = 0;
    while (at < ids.len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, ids.len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        const logits = (try e.forwardWithArgmax(&seg, true, n, true)).?;
        try h.compareAndKeep(a, e, logits, n, ref, at, &rounds, rounds_buf[at * c.vocab ..][0 .. n * c.vocab]);
    }
    rounds.report("32-row prompt rounds (FP32 logits + argmax)");

    const verify_buf = try a.alloc(f32, ids.len * c.vocab);
    defer a.free(verify_buf);
    var verified: h.Tally = .{};
    at = 0;
    while (at < ids.len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, ids.len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        const logits = (try e.forwardWithArgmax(&seg, false, n, true)).?;
        try h.compareAndKeep(a, e, logits, n, ref, at, &verified, verify_buf[at * c.vocab ..][0 .. n * c.vocab]);
    }
    verified.report("32-row verify rounds (FP32 logits + argmax)");

    const decode_buf = try a.alloc(f32, ids.len * c.vocab);
    defer a.free(decode_buf);
    var decoded: h.Tally = .{};
    for (0..ids.len) |i| {
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[i..][0..1], .p0 = i }};
        const logits = (try e.forwardWithArgmax(&seg, false, 1, true)).?;
        try h.compareAndKeep(a, e, logits, 1, ref, i, &decoded, decode_buf[i * c.vocab ..][0..c.vocab]);
    }
    decoded.report("one-row decode (FP32 logits + argmax)");

    var verify_vs_decode: h.Tally = .{};
    var prompt_vs_decode: h.Tally = .{};
    for (0..ids.len) |i| {
        verify_vs_decode.row(decode_buf[i * c.vocab ..][0..c.vocab], verify_buf[i * c.vocab ..][0..c.vocab], null, i);
        prompt_vs_decode.row(decode_buf[i * c.vocab ..][0..c.vocab], rounds_buf[i * c.vocab ..][0..c.vocab], null, i);
    }
    verify_vs_decode.report("32-row verify vs one-row decode (all rows, exact FP32 bits)");
    prompt_vs_decode.report("32-row prompt vs one-row decode (all rows, exact FP32 bits)");

    var whole: h.Tally = .{};
    const heads = @min(family.engine.round_rows, ids.len);
    at = 0;
    while (at + chunk < ids.len) : (at += chunk) {
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..chunk], .p0 = at }};
        _ = try e.forward(&seg, true, 0);
    }
    const tail = ids[at..];
    const tail_heads = @min(heads, tail.len);
    const tail_first = ids.len - tail_heads;
    const whole_buf = try a.alloc(f32, tail_heads * c.vocab);
    defer a.free(whole_buf);
    const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = tail, .p0 = at }};
    const logits = (try e.forwardWithArgmax(&seg, true, tail_heads, true)).?;
    try h.compareAndKeep(a, e, logits, tail_heads, ref, tail_first, &whole, whole_buf);
    whole.report("chunked prompt tail (FP32 logits + argmax)");

    var whole_vs_rounds: h.Tally = .{};
    for (0..tail_heads) |i| whole_vs_rounds.row(rounds_buf[(tail_first + i) * c.vocab ..][0..c.vocab], whole_buf[i * c.vocab ..][0..c.vocab], null, tail_first + i);
    whole_vs_rounds.report("chunked prompt tail vs 32-row prompt rounds (exact FP32 bits)");

    try rounds.checkRef();
    try verified.checkRef();
    try decoded.checkRef();
    try whole.checkRef();
    try verify_vs_decode.checkExactBits();
    try prompt_vs_decode.checkExactBits();
    try whole_vs_rounds.checkExactBits();
}

test "muse_glimmer HIP parity: sliding-window rollover is bit-exact across prompt, verify and decode" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    const seed_ids = try h.loadOptionalSeedIds(a);
    defer if (seed_ids) |s| a.free(s);
    const ids = try h.buildSequence(a, h.rollover_len, seed_ids);
    defer a.free(ids);

    const window: usize = h.rollover_len + 256;
    const chunk: usize = 512;
    const tail_start: usize = c.sliding_window;
    const tail_n: usize = h.rollover_len - tail_start;
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    const e = try Engine.load(a, std.testing.io, dev, dir, .{ .window = window, .streams = 1, .chunk = chunk });
    defer e.deinit();
    try e.kv.open(0, window);

    // Baseline: one-row decode across the entire sequence, capturing FP32 logits past the 2048-token rollover.
    const decode_ref = try a.alloc(f32, tail_n * c.vocab);
    defer a.free(decode_ref);
    var one_pick: [1]i32 = undefined;
    for (0..h.rollover_len) |i| {
        const want_head: usize = if (i >= tail_start) 1 else 0;
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[i..][0..1], .p0 = i }};
        const maybe = try e.forwardWithArgmax(&seg, false, want_head, want_head > 0);
        if (maybe) |logits| {
            try h.downloadLogitsAndPicks(e, logits, 1, decode_ref[(i - tail_start) * c.vocab ..][0..c.vocab], &one_pick);
            try std.testing.expectEqual(h.argmaxF32(decode_ref[(i - tail_start) * c.vocab ..][0..c.vocab]), @as(u32, @intCast(one_pick[0])));
        }
    }

    var verify_tally: h.Tally = .{};
    var at: usize = 0;
    while (at < tail_start) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, tail_start - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        _ = try e.forward(&seg, false, 0);
    }
    while (at < h.rollover_len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, h.rollover_len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        const logits = (try e.forwardWithArgmax(&seg, false, n, true)).?;
        try h.compare(a, e, logits, n, decode_ref, at - tail_start, &verify_tally);
    }
    verify_tally.report("sliding-window rollover (verify vs decode, pos >= 2048, exact FP32 bits)");

    var prompt_tally: h.Tally = .{};
    at = 0;
    while (at < tail_start) : (at += chunk) {
        const n = @min(chunk, tail_start - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        _ = try e.forward(&seg, true, 0);
    }
    while (at < h.rollover_len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, h.rollover_len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        const logits = (try e.forwardWithArgmax(&seg, true, n, true)).?;
        try h.compare(a, e, logits, n, decode_ref, at - tail_start, &prompt_tally);
    }
    prompt_tally.report("sliding-window rollover (prompt vs decode, pos >= 2048, exact FP32 bits)");

    try verify_tally.checkExactBits();
    try prompt_tally.checkExactBits();
}

test "muse_glimmer HIP parity: BF16 KV save and restore are byte-identical across rollover" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    const cut: usize = c.sliding_window + 192;
    const resume_steps: usize = 16;
    const ids = try h.buildSequence(a, cut + resume_steps, null);
    defer a.free(ids);

    const window: usize = cut + 256;
    const chunk: usize = 512;
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    const e = try Engine.load(a, std.testing.io, dev, dir, .{ .window = window, .streams = 2, .chunk = chunk, .fixed = true });
    defer e.deinit();
    try e.kv.open(0, window);
    try e.kv.open(1, window);

    var at: usize = 0;
    while (at < cut) : (at += chunk) {
        const n = @min(chunk, cut - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        _ = try e.forward(&seg, true, 0);
    }
    try e.kv.flushWide(e.stream);

    var retained: family.snap.Retained = .{};
    defer _ = retained.drain(a, e.stream);
    const stage = e.scratch.h;
    const stage_bytes: usize = @intCast(e.scratch.logits - e.scratch.h);
    const staged = try family.snap.saveStaged(a, &e.driver, &e.ops, stage, stage_bytes, e.stream, &e.kv, 0, .{}, @intCast(cut), &retained);
    var staged_dropped = false;
    defer if (!staged_dropped) family.snap.drop(a, e.stream, &retained, staged);
    const direct = try family.snap.save(a, &e.driver, e.stream, &e.kv, 0, .{}, @intCast(cut), &retained);
    var direct_dropped = false;
    defer if (!direct_dropped) family.snap.drop(a, e.stream, &retained, direct);
    try family.snap.restoreStaged(&e.ops, stage, stage_bytes, e.stream, &e.kv, 1, .{}, staged);
    try e.stream.synchronize();

    try std.testing.expectEqualSlices(u8, direct.buf.bytes[0..direct.len], staged.buf.bytes[0..staged.len]);
    const slot0_kv = try h.downloadLiveKvBytes(a, &e.kv, 0, cut);
    defer a.free(slot0_kv);
    const slot1_kv = try h.downloadLiveKvBytes(a, &e.kv, 1, cut);
    defer a.free(slot1_kv);
    try std.testing.expectEqualSlices(u8, slot0_kv, slot1_kv);

    const ref_logits = try a.alloc(f32, c.vocab);
    defer a.free(ref_logits);
    var ref_pick: [1]i32 = undefined;
    var resumed_tally: h.Tally = .{};
    for (0..resume_steps) |step| {
        const pos = cut + step;
        const s0 = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[pos..][0..1], .p0 = pos }};
        const l0 = (try e.forwardWithArgmax(&s0, false, 1, true)).?;
        try h.downloadLogitsAndPicks(e, l0, 1, ref_logits, &ref_pick);
        const s1 = [_]family.engine.Segment{.{ .slot = 1, .tokens = ids[pos..][0..1], .p0 = pos }};
        const l1 = (try e.forwardWithArgmax(&s1, false, 1, true)).?;
        try h.compare(a, e, l1, 1, ref_logits, 0, &resumed_tally);
    }
    resumed_tally.report("BF16 KV save/restore resumed decode (exact FP32 bits)");
    std.debug.print("BF16 KV save/restore at pos {d}: {d} bytes byte-identical across slots\n", .{ cut, slot0_kv.len });
    try resumed_tally.checkExactBits();

    family.snap.drop(a, e.stream, &retained, direct);
    direct_dropped = true;
    family.snap.drop(a, e.stream, &retained, staged);
    staged_dropped = true;
    try std.testing.expect(retained.drain(a, e.stream));
    try std.testing.expectEqual(@as(usize, 0), retained.count);
}

test "muse_glimmer HIP parity: short 8-wave verify and explicit 32-row prompt match decode on logits and poisoned KV" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    const seed_ids = try h.loadOptionalSeedIds(a);
    defer if (seed_ids) |s| a.free(s);
    const total_len: usize = h.short_prefix_len + h.short_tail_len;
    const ids = try h.buildSequence(a, total_len, seed_ids);
    defer a.free(ids);

    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    const e = try Engine.load(a, std.testing.io, dev, dir, .{ .window = 1024, .streams = 1, .chunk = 512, .fixed = true });
    defer e.deinit();
    try e.kv.open(0, 1024);

    const pref_seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[0..h.short_prefix_len], .p0 = 0 }};
    _ = try e.forward(&pref_seg, true, 0);
    try h.runTailParityArms(a, e, .{
        .prompt_len = h.short_prefix_len,
        .tail_tokens = ids[h.short_prefix_len..total_len],
        .verify_sizes = &h.short_verify_sizes,
        .require_8w = true,
        .label = "short 8-wave verify / 32-row prompt vs decode (exact FP32 bits)",
    });
}

test "muse_glimmer HIP parity: full 128K exact tokens, FP32 logits, live KV bytes and draft acceptance" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    const drafter_dir = platform.getenv("TF_MG_DRAFTER_DIR") orelse return error.MissingDrafterPath;
    const seed_ids = try h.loadOptionalSeedIds(a);
    defer if (seed_ids) |s| a.free(s);
    const prompt_len: usize = h.context_128k - h.decode_128k_steps;
    const prompt = try h.buildSequence(a, prompt_len, seed_ids);
    defer a.free(prompt);

    // 1. End-to-end 128K serving loop: drafted vs plain greedy tokens and exercised draft acceptance.
    const plain = try h.runGreedy128k(a, dir, null, prompt, h.decode_128k_steps);
    defer a.free(plain.tokens);
    const drafted = try h.runGreedy128k(a, dir, drafter_dir, prompt, h.decode_128k_steps);
    defer a.free(drafted.tokens);
    std.debug.print("128K context (prompt {d}, decode {d}): accepted {d}/{d} ({d:.1}%) drafted tokens; plain==drafted {}\n", .{ prompt.len, plain.tokens.len, drafted.accepted, drafted.drafted, drafted.acceptanceRate() * 100.0, std.mem.eql(u32, plain.tokens, drafted.tokens) });
    try std.testing.expectEqual(@as(usize, h.decode_128k_steps), plain.tokens.len);
    try drafted.checkDraftAcceptance();
    try std.testing.expectEqualSlices(u32, plain.tokens, drafted.tokens);

    // 2. Full 128K exact FP32 logits and exact live BF16 KV bytes across decode, multi-row verify and 32-row prompt.
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    const e = try Engine.load(a, std.testing.io, dev, dir, .{ .window = h.context_128k, .streams = 1, .chunk = family.engine.default_chunk, .fixed = true });
    defer e.deinit();
    try e.kv.open(0, h.context_128k);

    var at: usize = 0;
    while (at < prompt_len) : (at += e.chunk) {
        const n = @min(e.chunk, prompt_len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = prompt[at..][0..n], .p0 = at }};
        const is_last = at + n == prompt_len;
        const maybe = try e.forwardWithArgmax(&seg, true, if (is_last) 1 else 0, is_last);
        if (maybe) |logits| {
            const first_logits = try a.alloc(f32, c.vocab);
            defer a.free(first_logits);
            var pick: [1]i32 = undefined;
            try h.downloadLogitsAndPicks(e, logits, 1, first_logits, &pick);
            try std.testing.expectEqual(plain.tokens[0], @as(u32, @intCast(pick[0])));
            try std.testing.expectEqual(plain.tokens[0], h.argmaxF32(first_logits));
        }
    }
    const verify_sizes = [_]usize{ 16, 16, 8, 8, 16 };
    try h.runTailParityArms(a, e, .{
        .prompt_len = prompt_len,
        .tail_tokens = plain.tokens,
        .verify_sizes = &verify_sizes,
        .check_next_token = true,
        .label = "128K multi-row verify / 32-row prompt vs decode (exact FP32 bits)",
    });
}
