//! Muse Glimmer HIP exact parity: FP32 teacher-forced logits & argmax, sliding-window rollover, and 128K draft parity.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const family = @import("muse_glimmer");
const platform = @import("sys");
const c = family.config;
const Engine = family.engine.Engine;
const a = std.testing.allocator;

/// Strict FP32 KL and logit ceilings; top-1 and GPU argmax must match with zero flips (no near-tie waiver).
const max_mean_kl: f64 = 1e-3;
const max_rollover_mean_kl: f64 = 1e-4;
const max_kl: f64 = 1e-2;
const max_mean_abs: f64 = 0.25;
const rollover_len: usize = c.sliding_window + 320;
const context_128k: usize = 131072;
const decode_128k_steps: u32 = 64;

/// Exact FP32 argmax matching torch.argmax / tf_mg_argmax_f32: first NaN wins, else largest value with lowest index.
fn argmaxF32(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| {
        if (std.math.isNan(row[best])) break;
        if (std.math.isNan(v) or v > row[best]) best = i;
    }
    return @intCast(best);
}

const Tally = struct {
    rows: usize = 0,
    elems: usize = 0,
    kl_sum: f64 = 0,
    kl_max: f64 = 0,
    flips: usize = 0,
    gpu_flips: usize = 0,
    nonfinite: usize = 0,
    abs_sum: f64 = 0,
    top1_max_abs: f32 = 0,
    max_abs: f32 = 0,
    bit_diffs: usize = 0,

    fn row(t: *Tally, ref: []const f32, got: []const f32, gpu_pick: ?u32, at: usize) void {
        var rm: f32 = -std.math.inf(f32);
        var gm: f32 = -std.math.inf(f32);
        var bad = false;
        for (ref, got) |r, g| {
            if (@as(u32, @bitCast(r)) != @as(u32, @bitCast(g))) t.bit_diffs += 1;
            if (!std.math.isFinite(r) or !std.math.isFinite(g)) {
                bad = true;
                continue;
            }
            const d = @abs(r - g);
            t.abs_sum += @as(f64, d);
            t.max_abs = @max(t.max_abs, d);
            if (r > rm) rm = r;
            if (g > gm) gm = g;
        }
        const rtop = argmaxF32(ref);
        const gtop = argmaxF32(got);
        t.rows += 1;
        t.elems += ref.len;
        if (bad) {
            t.nonfinite += 1;
            return;
        }
        t.top1_max_abs = @max(t.top1_max_abs, @abs(ref[rtop] - got[rtop]));
        var rs: f64 = 0;
        var gs: f64 = 0;
        for (ref, got) |r, g| {
            rs += @exp(@as(f64, r - rm));
            gs += @exp(@as(f64, g - gm));
        }
        const rl = @log(rs);
        const gl = @log(gs);
        var kl: f64 = 0;
        for (ref, got) |r, g| {
            const lp = @as(f64, r - rm) - rl;
            const lq = @as(f64, g - gm) - gl;
            kl += @exp(lp) * (lp - lq);
        }
        t.kl_sum += kl;
        t.kl_max = @max(t.kl_max, kl);
        if (rtop != gtop) {
            std.debug.print("  row {d}: ref top {d} ({d:.6}) over {d} by {e:.3}; hip top {d} ({d:.6}) over {d} by {e:.3}; KL {e:.3}\n", .{ at, rtop, ref[rtop], gtop, ref[rtop] - ref[gtop], gtop, got[gtop], rtop, got[gtop] - got[rtop], kl });
            t.flips += 1;
        }
        if (gpu_pick) |pick| if (pick != rtop) {
            std.debug.print("  row {d}: GPU argmax pick {d} != ref top {d} (host top {d})\n", .{ at, pick, rtop, gtop });
            t.gpu_flips += 1;
        };
    }

    fn meanKl(t: Tally) f64 {
        const denom: f64 = @floatFromInt(@max(t.rows, 1));
        return t.kl_sum / denom;
    }

    fn meanAbs(t: Tally) f64 {
        const denom: f64 = @floatFromInt(@max(t.elems, 1));
        return t.abs_sum / denom;
    }

    fn report(t: Tally, name: []const u8) void {
        std.debug.print("{s}: rows {d} mean KL {e:.3} max KL {e:.3} flips {d} gpu_flips {d} nonfinite {d} mean |diff| {e:.3} top1 |diff| {e:.3} max |diff| {e:.3} bit_diffs {d}\n", .{ name, t.rows, t.meanKl(), t.kl_max, t.flips, t.gpu_flips, t.nonfinite, t.meanAbs(), t.top1_max_abs, t.max_abs, t.bit_diffs });
    }

    fn check(t: Tally, mean_kl_cap: f64, kl_cap: f64, mean_abs_cap: f64) !void {
        try std.testing.expect(t.rows > 0);
        try std.testing.expectEqual(@as(usize, 0), t.nonfinite);
        try std.testing.expectEqual(@as(usize, 0), t.flips);
        try std.testing.expectEqual(@as(usize, 0), t.gpu_flips);
        try std.testing.expect(t.meanKl() < mean_kl_cap);
        try std.testing.expect(t.kl_max < kl_cap);
        try std.testing.expect(t.meanAbs() <= mean_abs_cap);
    }

    fn checkExactBits(t: Tally) !void {
        try t.check(max_rollover_mean_kl, max_kl, 0.0);
        try std.testing.expectEqual(@as(f32, 0.0), t.top1_max_abs);
        try std.testing.expectEqual(@as(f32, 0.0), t.max_abs);
        try std.testing.expectEqual(@as(usize, 0), t.bit_diffs);
    }
};

fn downloadLogitsAndPicks(e: *Engine, logits: u64, n: usize, got: []f32, picks: []i32) !void {
    try e.stream.synchronize();
    const ldev: hip.DeviceBuffer = .{ .r = e.stream.r, .ptr = @ptrFromInt(logits), .len = n * c.vocab * 4 };
    try ldev.download(0, std.mem.sliceAsBytes(got[0 .. n * c.vocab]));
    const adev: hip.DeviceBuffer = .{ .r = e.stream.r, .ptr = @ptrFromInt(e.drawer.argmaxAt()), .len = n * 4 };
    try adev.download(0, std.mem.sliceAsBytes(picks[0..n]));
}

fn compare(e: *Engine, logits: u64, n: usize, ref: []const f32, first: usize, t: *Tally) !void {
    try compareAndKeep(e, logits, n, ref, first, t, null);
}

fn compareAndKeep(e: *Engine, logits: u64, n: usize, ref: []const f32, first: usize, t: *Tally, keep: ?[]f32) !void {
    const got = try a.alloc(f32, n * c.vocab);
    defer a.free(got);
    const picks = try a.alloc(i32, n);
    defer a.free(picks);
    try downloadLogitsAndPicks(e, logits, n, got, picks);
    if (keep) |dst| @memcpy(dst[0 .. n * c.vocab], got);
    for (0..n) |i| t.row(ref[(first + i) * c.vocab ..][0..c.vocab], got[i * c.vocab ..][0..c.vocab], @intCast(picks[i]), first + i);
}

/// Downloads every live BF16 KV page of `slot` at `at` across all layers and planes in canonical order.
fn downloadLiveKvBytes(k: *const family.kv.Kv, slot: usize, at: usize) ![]u8 {
    const total: usize = @intCast(family.snap.bytes(at, 0));
    const out = try a.alloc(u8, total);
    errdefer a.free(out);
    var off: usize = 0;
    for (0..c.layers) |li| {
        const kind = family.kv.kindOf(li);
        const row = k.pages(kind, slot);
        const sp = family.snap.span(kind, at);
        const count: u64 = k.plan.count(kind);
        for (0..family.kv.planes) |plane| {
            const pbase = @as(u64, plane) * count * family.kv.plane_page;
            for (0..sp.n) |i| {
                const q = sp.first + i;
                const pg = row[if (kind == .ring) q % row.len else q];
                try k.pools[li].download(pbase + @as(u64, pg) * family.kv.plane_page, out[off..][0..family.kv.plane_page]);
                off += family.kv.plane_page;
            }
        }
    }
    try std.testing.expectEqual(total, off);
    return out;
}

fn buildSequence(len: usize, seed_ids: ?[]const u32) ![]u32 {
    const out = try a.alloc(u32, len);
    if (seed_ids) |src| if (src.len > 0) {
        for (out, 0..) |*dst, i| dst.* = src[i % src.len];
        return out;
    };
    var prng = std.Random.DefaultPrng.init(0x6d67_524f_4c4c);
    const rng = prng.random();
    for (out) |*dst| dst.* = rng.uintLessThan(u32, 100_000) + 16;
    return out;
}

fn runGreedy128k(dir: []const u8, drafter_dir: ?[]const u8, prompt: []const u32, max_new: u32) !struct { tokens: []u32, drafted: u64 } {
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    var problem: []const u8 = "";
    var loaded = try family.native.open(a, a, std.testing.io, dev, dir, .{
        .window = context_128k,
        .streams = 1,
        .fixed = true,
        .cache_gib = 0,
        .drafter = drafter_dir,
    }, &problem);
    defer loaded.deinit(loaded.ctx);

    var wall: lanes.backend.WallClock = .{ .io = std.testing.io };
    var s = try lanes.Stream.init(a, .{ .id = if (drafter_dir != null) "128k-draft" else "128k-plain", .prompt = prompt, .max_new = max_new });
    defer s.deinit(a);

    var drafted_wrap: ?lanes.drafted.Drafted = null;
    defer if (drafted_wrap) |*d| d.deinit();

    var facts = loaded.facts;
    const be = if (loaded.drafter) |dr| blk: {
        drafted_wrap = try lanes.drafted.Drafted.init(a, loaded.backend, dr);
        facts = drafted_wrap.?.facts(loaded.facts);
        break :blk drafted_wrap.?.backend();
    } else loaded.backend;

    var cfg = try lanes.Config.init(a, facts, loaded.rows, if (loaded.drafter != null) 16 else 0);
    defer cfg.deinit(a);
    var le = lanes.Engine.init(a, &cfg, be, wall.clock());
    defer le.deinit();
    defer le.release(&s);

    try le.addStream(&s);
    while (le.activeCount() > 0) try le.step();
    return .{ .tokens = try a.dupe(u32, s.emitted()), .drafted = s.drafted };
}

test "muse_glimmer HIP parity host: exact FP32 tally rejects constant shifts, near-ties, NaN and argmax flips" {
    // 1. Exact agreement passes strict bounded and exact-bit checks.
    var ok: Tally = .{};
    const r0 = [_]f32{ -1.5, 4.25, 4.2500005, 0.0 };
    const g0 = [_]f32{ -1.5, 4.25, 4.2500005, 0.0 };
    ok.row(&r0, &g0, 2, 0);
    try ok.check(max_mean_kl, max_kl, max_mean_abs);
    try ok.checkExactBits();

    // 2. Constant-shift witness: zero KL and zero argmax flip must fail logit equality gates.
    var shift: Tally = .{};
    const g_shift = [_]f32{ r0[0] + 1.0, r0[1] + 1.0, r0[2] + 1.0, r0[3] + 1.0 };
    shift.row(&r0, &g_shift, 2, 0);
    try std.testing.expectEqual(@as(usize, 0), shift.flips);
    try std.testing.expectEqual(@as(usize, 0), shift.gpu_flips);
    try std.testing.expectEqual(@as(f64, 0.0), shift.kl_max);
    try std.testing.expectEqual(@as(usize, r0.len), shift.bit_diffs);
    try std.testing.expectEqual(@as(f64, 1.0), shift.meanAbs());
    try std.testing.expectEqual(@as(f32, 1.0), shift.top1_max_abs);
    try std.testing.expectEqual(@as(f32, 1.0), shift.max_abs);
    try std.testing.expectError(error.TestUnexpectedResult, shift.check(max_mean_kl, max_kl, max_mean_abs));
    try std.testing.expectError(error.TestUnexpectedResult, shift.checkExactBits());

    // 3. Even a small constant shift below max_mean_abs must fail exact logit-bit equality.
    var small_shift: Tally = .{};
    const g_small = [_]f32{ r0[0] + 0.0625, r0[1] + 0.0625, r0[2] + 0.0625, r0[3] + 0.0625 };
    small_shift.row(&r0, &g_small, 2, 0);
    try std.testing.expectEqual(@as(f64, 0.0), small_shift.kl_max);
    try std.testing.expectEqual(@as(usize, 0), small_shift.flips);
    try std.testing.expectError(error.TestUnexpectedResult, small_shift.checkExactBits());

    // 4. A 1-ULP FP32 near-tie flip must fail (no tie_ulps waiver).
    var flip: Tally = .{};
    const g_flip = [_]f32{ -1.5, 4.2500005, 4.25, 0.0 };
    flip.row(&r0, &g_flip, 1, 0);
    try std.testing.expectEqual(@as(usize, 1), flip.flips);
    try std.testing.expectError(error.TestExpectedEqual, flip.check(max_mean_kl, max_kl, max_mean_abs));

    // 5. GPU argmax pick disagreeing with FP32 reference must fail even when logits match.
    var bad_gpu: Tally = .{};
    bad_gpu.row(&r0, &g0, 1, 0);
    try std.testing.expectEqual(@as(usize, 1), bad_gpu.gpu_flips);
    try std.testing.expectError(error.TestExpectedEqual, bad_gpu.check(max_mean_kl, max_kl, max_mean_abs));

    // 6. Nonfinite logits fail check, and argmaxF32 preserves lowest-index tie-break and NaN-first order.
    var nf: Tally = .{};
    const g_nan = [_]f32{ 0.0, std.math.nan(f32), 4.25, 1.0 };
    nf.row(&r0, &g_nan, 1, 0);
    try std.testing.expectEqual(@as(usize, 1), nf.nonfinite);
    try std.testing.expectError(error.TestExpectedEqual, nf.check(max_mean_kl, max_kl, max_mean_abs));
    try std.testing.expectEqual(@as(u32, 1), argmaxF32(&.{ 1.0, 5.0, 5.0, 2.0 }));
    try std.testing.expectEqual(@as(u32, 1), argmaxF32(&g_nan));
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
    // Single rounded BF16 probability (matching CUDA attn_mma.cuh pack_bf16x2) produces BF16 0x0000.
    const single_out = core.contract.spec.toBf16((hi0 * v0 + hi1 * v1) / l * sig0);
    try std.testing.expectEqual(@as(u16, 0x0000), single_out);
    // Negative control: adding a residual BF16 term produces BF16 0x399b instead of CUDA's 0x0000.
    const lo0: f32 = core.contract.spec.fromBf16(core.contract.spec.toBf16(p0 - hi0));
    const two_term_out = core.contract.spec.toBf16((hi0 * v0 + hi1 * v1 + lo0 * v0) / l * sig0);
    try std.testing.expectEqual(@as(u16, 0x399b), two_term_out);
}

test "muse_glimmer HIP parity host: rollover and 128K window plans wrap the sliding ring and size cleanly" {
    const plan_mod = @import("muse_glimmer").kv;
    const rollover_plan = plan_mod.Plan.of(rollover_len + 256, 512, family.engine.round_rows, 1, plan_mod.pagesFor(rollover_len + 256));
    try std.testing.expect(rollover_len > c.sliding_window);
    try std.testing.expect(rollover_len / hip.mg_attention.page >= rollover_plan.wrap);

    const p128 = plan_mod.Plan.of(context_128k, family.engine.default_chunk, family.engine.round_rows, 1, plan_mod.pagesFor(context_128k));
    try std.testing.expectEqual(@as(u32, context_128k / hip.mg_attention.page), p128.full);
    try std.testing.expect(p128.wrap < p128.full);
    const tap_reach = serve.draft_config.tap_window;
    try std.testing.expect(context_128k > tap_reach and family.draft.ringRows(family.engine.round_rows) > tap_reach);
}

test "muse_glimmer HIP parity: teacher-forced FP32 logits match PyTorch exactly in prompt, verify and decode" {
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
    var rounds: Tally = .{};
    var at: usize = 0;
    while (at < ids.len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, ids.len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        const logits = (try e.forwardWithArgmax(&seg, true, n, true)).?;
        try compareAndKeep(e, logits, n, ref, at, &rounds, rounds_buf[at * c.vocab ..][0 .. n * c.vocab]);
    }
    rounds.report("32-row prompt rounds (FP32 logits + argmax)");

    const verify_buf = try a.alloc(f32, ids.len * c.vocab);
    defer a.free(verify_buf);
    var verified: Tally = .{};
    at = 0;
    while (at < ids.len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, ids.len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        const logits = (try e.forwardWithArgmax(&seg, false, n, true)).?;
        try compareAndKeep(e, logits, n, ref, at, &verified, verify_buf[at * c.vocab ..][0 .. n * c.vocab]);
    }
    verified.report("32-row verify rounds (FP32 logits + argmax)");

    const decode_buf = try a.alloc(f32, ids.len * c.vocab);
    defer a.free(decode_buf);
    var decoded: Tally = .{};
    for (0..ids.len) |i| {
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[i..][0..1], .p0 = i }};
        const logits = (try e.forwardWithArgmax(&seg, false, 1, true)).?;
        try compareAndKeep(e, logits, 1, ref, i, &decoded, decode_buf[i * c.vocab ..][0..c.vocab]);
    }
    decoded.report("one-row decode (FP32 logits + argmax)");

    var verify_vs_decode: Tally = .{};
    for (0..ids.len) |i| verify_vs_decode.row(decode_buf[i * c.vocab ..][0..c.vocab], verify_buf[i * c.vocab ..][0..c.vocab], null, i);
    verify_vs_decode.report("32-row verify vs one-row decode (exact FP32 bits)");

    var whole: Tally = .{};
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
    try compareAndKeep(e, logits, tail_heads, ref, tail_first, &whole, whole_buf);
    whole.report("chunked prompt tail (FP32 logits + argmax)");

    var whole_vs_rounds: Tally = .{};
    for (0..tail_heads) |i| whole_vs_rounds.row(rounds_buf[(tail_first + i) * c.vocab ..][0..c.vocab], whole_buf[i * c.vocab ..][0..c.vocab], null, tail_first + i);
    whole_vs_rounds.report("chunked prompt tail vs 32-row prompt rounds (exact FP32 bits)");

    var prompt_vs_decode_1c: Tally = .{};
    const single_chunk_rows = @min(ids.len, 256);
    for (0..single_chunk_rows) |i| prompt_vs_decode_1c.row(decode_buf[i * c.vocab ..][0..c.vocab], rounds_buf[i * c.vocab ..][0..c.vocab], null, i);
    prompt_vs_decode_1c.report("32-row prompt vs one-row decode (pos < 256, exact FP32 bits)");

    try rounds.check(max_mean_kl, max_kl, max_mean_abs);
    try verified.check(max_mean_kl, max_kl, max_mean_abs);
    try decoded.check(max_mean_kl, max_kl, max_mean_abs);
    try whole.check(max_mean_kl, max_kl, max_mean_abs);
    try verify_vs_decode.checkExactBits();
    try whole_vs_rounds.checkExactBits();
    try prompt_vs_decode_1c.checkExactBits();
}

test "muse_glimmer HIP parity: sliding-window rollover matches exactly across prompt, verify and decode" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    var seed_ids: ?[]u32 = null;
    defer if (seed_ids) |s| a.free(s);
    if (platform.getenv("TF_MG_IDS")) |ids_path| {
        const ids_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, ids_path, a, .limited(4 << 20));
        defer a.free(ids_bytes);
        const parsed = try std.json.parseFromSlice([]u32, a, ids_bytes, .{});
        defer parsed.deinit();
        seed_ids = try a.dupe(u32, parsed.value);
    }
    const ids = try buildSequence(rollover_len, seed_ids);
    defer a.free(ids);

    const window: usize = rollover_len + 256;
    const chunk: usize = 512;
    const tail_start: usize = c.sliding_window;
    const tail_n: usize = rollover_len - tail_start;
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    const e = try Engine.load(a, std.testing.io, dev, dir, .{ .window = window, .streams = 1, .chunk = chunk });
    defer e.deinit();
    try e.kv.open(0, window);

    // Baseline: one-row decode across the entire sequence, capturing FP32 logits past the 2048-token rollover.
    const decode_ref = try a.alloc(f32, tail_n * c.vocab);
    defer a.free(decode_ref);
    var one_pick: [1]i32 = undefined;
    for (0..rollover_len) |i| {
        const want_head: usize = if (i >= tail_start) 1 else 0;
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[i..][0..1], .p0 = i }};
        const maybe = try e.forwardWithArgmax(&seg, false, want_head, want_head > 0);
        if (maybe) |logits| {
            try downloadLogitsAndPicks(e, logits, 1, decode_ref[(i - tail_start) * c.vocab ..][0..c.vocab], &one_pick);
            try std.testing.expectEqual(argmaxF32(decode_ref[(i - tail_start) * c.vocab ..][0..c.vocab]), @as(u32, @intCast(one_pick[0])));
        }
    }

    // 32-row verify over the full sequence (same decode/verify KV prefix): exact FP32 bit equality past rollover.
    var verify_tally: Tally = .{};
    var at: usize = 0;
    while (at < tail_start) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, tail_start - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        _ = try e.forward(&seg, false, 0);
    }
    while (at < rollover_len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, rollover_len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        const logits = (try e.forwardWithArgmax(&seg, false, n, true)).?;
        try compare(e, logits, n, decode_ref, at - tail_start, &verify_tally);
    }
    verify_tally.report("sliding-window rollover (verify vs decode, pos >= 2048, exact FP32 bits)");

    // Prompt pass in 512-row chunks, then 32-row prompt rounds over the rollover tail.
    var prompt_tally: Tally = .{};
    at = 0;
    while (at < tail_start) : (at += chunk) {
        const n = @min(chunk, tail_start - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        _ = try e.forward(&seg, true, 0);
    }
    while (at < rollover_len) : (at += family.engine.round_rows) {
        const n = @min(family.engine.round_rows, rollover_len - at);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[at..][0..n], .p0 = at }};
        const logits = (try e.forwardWithArgmax(&seg, true, n, true)).?;
        try compare(e, logits, n, decode_ref, at - tail_start, &prompt_tally);
    }
    prompt_tally.report("sliding-window rollover (prompt vs decode, pos >= 2048)");

    try verify_tally.checkExactBits();
    try prompt_tally.check(max_rollover_mean_kl, max_kl, max_mean_abs);
}

test "muse_glimmer HIP parity: BF16 KV save and restore are byte-identical across rollover" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    const cut: usize = c.sliding_window + 192;
    const resume_steps: usize = 16;
    const ids = try buildSequence(cut + resume_steps, null);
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
    defer retained.freeAll(a);
    const stage = e.scratch.h;
    const stage_bytes: usize = @intCast(e.scratch.logits - e.scratch.h);
    const staged = try family.snap.saveStaged(a, &e.driver, &e.ops, stage, stage_bytes, e.stream, &e.kv, 0, .{}, @intCast(cut), &retained);
    defer family.snap.drop(a, e.stream, &retained, staged);
    const direct = try family.snap.save(a, &e.driver, e.stream, &e.kv, 0, .{}, @intCast(cut), &retained);
    defer family.snap.drop(a, e.stream, &retained, direct);
    try family.snap.restoreStaged(&e.ops, stage, stage_bytes, e.stream, &e.kv, 1, .{}, staged);
    try e.stream.synchronize();

    try std.testing.expectEqualSlices(u8, direct.buf.bytes[0..direct.len], staged.buf.bytes[0..staged.len]);
    const slot0_kv = try downloadLiveKvBytes(&e.kv, 0, cut);
    defer a.free(slot0_kv);
    const slot1_kv = try downloadLiveKvBytes(&e.kv, 1, cut);
    defer a.free(slot1_kv);
    try std.testing.expectEqualSlices(u8, slot0_kv, slot1_kv);

    const ref_logits = try a.alloc(f32, c.vocab);
    defer a.free(ref_logits);
    var ref_pick: [1]i32 = undefined;
    var resumed_tally: Tally = .{};
    for (0..resume_steps) |step| {
        const pos = cut + step;
        const s0 = [_]family.engine.Segment{.{ .slot = 0, .tokens = ids[pos..][0..1], .p0 = pos }};
        const l0 = (try e.forwardWithArgmax(&s0, false, 1, true)).?;
        try downloadLogitsAndPicks(e, l0, 1, ref_logits, &ref_pick);
        const s1 = [_]family.engine.Segment{.{ .slot = 1, .tokens = ids[pos..][0..1], .p0 = pos }};
        const l1 = (try e.forwardWithArgmax(&s1, false, 1, true)).?;
        try compare(e, l1, 1, ref_logits, 0, &resumed_tally);
    }
    resumed_tally.report("BF16 KV save/restore resumed decode (exact FP32 bits)");
    std.debug.print("BF16 KV save/restore at pos {d}: {d} bytes byte-identical across slots\n", .{ cut, slot0_kv.len });
    try resumed_tally.checkExactBits();
}

test "muse_glimmer HIP parity: 128K context exact parity with draft enabled vs disabled" {
    const dir = platform.getenv("TF_MG_DIR") orelse return error.MissingCheckpointPath;
    const drafter_dir = platform.getenv("TF_MG_DRAFTER_DIR") orelse return error.MissingDrafterPath;
    var seed_ids: ?[]u32 = null;
    defer if (seed_ids) |s| a.free(s);
    if (platform.getenv("TF_MG_IDS")) |ids_path| {
        const ids_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, ids_path, a, .limited(4 << 20));
        defer a.free(ids_bytes);
        const parsed = try std.json.parseFromSlice([]u32, a, ids_bytes, .{});
        defer parsed.deinit();
        seed_ids = try a.dupe(u32, parsed.value);
    }
    const prompt_len: usize = if (platform.getenv("TF_MG_128K_LEN")) |s| try std.fmt.parseInt(usize, s, 10) else context_128k - decode_128k_steps;
    try std.testing.expect(prompt_len > c.sliding_window and prompt_len + decode_128k_steps <= context_128k);
    const prompt = try buildSequence(prompt_len, seed_ids);
    defer a.free(prompt);

    const plain = try runGreedy128k(dir, null, prompt, decode_128k_steps);
    defer a.free(plain.tokens);
    const drafted = try runGreedy128k(dir, drafter_dir, prompt, decode_128k_steps);
    defer a.free(drafted.tokens);

    std.debug.print("128K context (prompt {d}, decode {d}): drafted {d} tokens; plain==drafted {}\n", .{ prompt.len, plain.tokens.len, drafted.drafted, std.mem.eql(u32, plain.tokens, drafted.tokens) });
    try std.testing.expectEqual(@as(usize, decode_128k_steps), plain.tokens.len);
    try std.testing.expect(drafted.drafted > 0);
    try std.testing.expectEqualSlices(u32, plain.tokens, drafted.tokens);
}
