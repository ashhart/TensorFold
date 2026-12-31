//! Served BF16 WMMA and shortlist-widening drafter parity on Qwen3.5 (TF_DRAFT_PARITY_*).
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const qwen35 = @import("qwen3_5");

/// No per-thread alternate signal stack: its thread-local leaves HIP's threads too little stack to start.
pub const std_options: std.Options = .{ .signal_stack_size = null };

const t = std.testing;
const gpa = t.allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Engine = qwen35.engine.Engine;
const Draft = qwen35.draft.Draft;
const shortlist = serve.draft.shortlist;
const draw = qwen35.draw;

const prompt_text =
    "<|im_start|>user\nWrite a Python function that returns the n-th Fibonacci number iteratively, " ++
    "with a docstring and two tests.<|im_end|>\n<|im_start|>assistant\n<think>\n";

const widen_lines = [_][]const u8{
    "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。山重水复疑无路，柳暗花明又一村。",
    "こんにちは世界、桜の花が静かに咲き誇る春の朝に新しい旅が始まります。",
    "안녕하세요 여러분, 오늘 맑은 하늘 아래에서 함께 새로운 알고리즘을 구현해 봅시다.",
    "Здравствуйте, сегодня прекрасное утро для проверки точности вычислений и алгоритмов.",
    "مرحبا بالعالم، هذا اختبار دقيق لتوليد الرموز متعددة اللغات والتحقق من التطابق الكامل.",
    "नमस्ते दुनिया, यह बहुभाषी टोकन सत्यापन और सटीक मिलान के लिए एक स्पष्ट परीक्षण है।",
};

fn env(a: std.mem.Allocator, key: []const u8) !?[]u8 {
    return t.environ.getAlloc(a, key) catch |err| switch (err) {
        error.EnvironmentVariableMissing => null,
        else => err,
    };
}

fn acceptRate(accepted: usize, drafted: usize) f64 {
    return if (drafted == 0) 0 else 100.0 * @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted));
}

fn countOutside(spec: shortlist.Spec, ids: []const u32) usize {
    var n: usize = 0;
    for (ids) |id| if (!spec.contains(id)) {
        n += 1;
    };
    return n;
}

fn widenAtStep(spec: shortlist.Spec, ids: []const u32) ?usize {
    var tracker: shortlist.WidenTracker = .{};
    for (ids, 0..) |id, i| {
        tracker.observeFor(spec, id);
        if (tracker.widened) return i + 1;
    }
    return null;
}

fn expectServedBf16Wmma(e: *const Engine, d: *Draft) !usize {
    try t.expect(e.lib.dense.wmma12);
    try t.expect(d.t.ops(&d.arena).draft_bf16);
    // On ModelOpt NVFP4 targets, engine.blas is null so .bf16 weights must run through launches.draft.bf16Gemm.
    if (!e.plain()) try t.expectEqual(@as(?*const hip.blas.Blas, null), d.t.blas);
    const check = struct {
        fn one(l: *const hip.Launcher, p: hip.quant.Projection, m: usize, count: *usize) !void {
            if (p.nvfp4 != null or p.fp8 != null or p.exl3 != null) return;
            const h = p.handle orelse return error.MissingHandle;
            switch (h) {
                .mlx => return,
                .dense => return error.UnexpectedDenseHandle,
                .bf16 => |b| {
                    count.* += 1;
                    try t.expect(hip.launches.draft.bf16GemmFits(l, 0x100, b.weight, 0x200, m, p.n, p.k));
                },
            }
        }
    }.one;
    var n_bf16: usize = 0;
    try check(&e.lib, d.w.fc, d.c.block, &n_bf16);
    try check(&e.lib, d.w.selector, d.c.block - 1, &n_bf16);
    for (d.w.layers) |layer| {
        for ([_]hip.quant.Projection{
            layer.q,        layer.k,  layer.v,    layer.o,
            layer.gate,     layer.up, layer.down, layer.attn_conv,
            layer.mlp_conv,
        }) |p| try check(&e.lib, p, d.c.block, &n_bf16);
    }
    try t.expect(n_bf16 > 0);
    return n_bf16;
}

fn hashLogitRows(
    e: *Engine,
    arena: *hip.Arena,
    host: []u16,
    hasher: *Sha256,
    hidden: hip.ops.Tensor,
    n_rows: usize,
) !void {
    const vocab = e.model().head.n;
    arena.reset();
    var o = e.ops(arena);
    o.window = true;
    const y = try o.project(hidden, e.model().head, n_rows, false);
    try e.stream.synchronize();
    const elems = n_rows * vocab;
    try hip.runtime.check(e.driver.api.hipMemcpyDtoH(@ptrCast(host.ptr), @ptrFromInt(y.ptr), elems * 2));
    hasher.update(std.mem.sliceAsBytes(host[0..elems]));
}

fn runPlain(
    e: *Engine,
    prompt: []const u32,
    tokens: []u32,
    logit_arena: *hip.Arena,
    logit_host: []u16,
    prefix_len: usize,
    prefix_fp: ?*[32]u8,
) ![32]u8 {
    try e.setTaps(&.{});
    var caches = try e.newCaches(prompt.len + tokens.len + 8);
    defer {
        e.drain();
        caches.deinit(gpa);
    }
    var last_h = try hip.DeviceBuffer.alloc(&e.driver, e.model().spec.hidden * 2);
    defer last_h.free();

    var hasher = Sha256.init(.{});
    tokens[0] = try e.prefill(&caches, prompt, 0, last_h, .{ .sampling = null, .position = prompt.len }, null);
    try hashLogitRows(e, logit_arena, logit_host, &hasher, .{ .ptr = last_h.base(), .kind = .bf16 }, 1);
    if (prefix_fp) |pf| if (prefix_len == 1) {
        var snap = hasher;
        pf.* = snap.finalResult();
    };

    for (0..tokens.len - 1) |i| {
        const pos = prompt.len + i;
        const rows = [_]Engine.Rows{.{ .caches = &caches, .pos = pos, .tokens = tokens[i..][0..1] }};
        const reqs = [_]draw.Request{.{ .sampling = null, .position = pos + 1 }};
        var out: [1]u32 = undefined;
        const verified = try e.verify(&rows, &reqs, &out);
        try hashLogitRows(e, logit_arena, logit_host, &hasher, verified.hidden, 1);
        e.keep(0, 1);
        try e.flush();
        tokens[i + 1] = out[0];
        if (prefix_fp) |pf| if (i + 2 == prefix_len) {
            var snap = hasher;
            pf.* = snap.finalResult();
        };
    }
    return hasher.finalResult();
}

fn DraftStats(comptime N: usize) type {
    return struct {
        fp: [N][32]u8 = undefined,
        rounds: usize = 0,
        drafted: [N]usize = @splat(0),
        accepted: [N]usize = @splat(0),
        outside_winners: [N]usize = @splat(0),
        stream_widened: [N]bool = @splat(false),
        mixed_narrow_rounds: usize = 0,
        mixed_wide_rounds: usize = 0,
        narrow_frames: u64 = 0,
        wide_frames: u64 = 0,
        widened_streams: u64 = 0,
    };
}

fn runDrafted(
    comptime N: usize,
    e: *Engine,
    d: *Draft,
    spec: shortlist.Spec,
    prompts: [N][]const u32,
    tokens: [N][]u32,
    logit_arena: *hip.Arena,
    logit_host: []u16,
) !DraftStats(N) {
    var caches: [N]qwen35.state.Caches = undefined;
    var caches_inited: usize = 0;
    defer {
        e.drain();
        for (caches[0..caches_inited]) |*c| c.deinit(gpa);
    }
    for (0..N) |si| {
        caches[si] = try e.newCaches(prompts[si].len + tokens[si].len + d.c.block + 8);
        caches_inited += 1;
    }
    var last_h = try hip.DeviceBuffer.alloc(&e.driver, e.model().spec.hidden * 2);
    defer last_h.free();

    var streams: [N]lanes.Stream = undefined;
    const drafter = d.drafter();
    var streams_open: usize = 0;
    defer for (0..streams_open) |si| drafter.vtable.release(drafter.ptr, &streams[si]);
    for (0..N) |si| {
        streams[si].sampling = null;
        try drafter.vtable.open(drafter.ptr, &streams[si]);
        streams_open += 1;
    }

    const before = d.times;
    const hidden_dim = e.model().spec.hidden;
    const row_bytes: u32 = @intCast(d.c.n_taps * d.c.hidden * 2);
    var hashers: [N]Sha256 = undefined;
    var init_abs: [N]lanes.drafter.Absorb = undefined;
    for (0..N) |si| {
        hashers[si] = Sha256.init(.{});
        tokens[si][0] = try e.prefill(&caches[si], prompts[si], 0, last_h, .{ .sampling = null, .position = prompts[si].len }, null);
        try hashLogitRows(e, logit_arena, logit_host, &hashers[si], .{ .ptr = last_h.base(), .kind = .bf16 }, 1);
        init_abs[si] = .{
            .stream = &streams[si],
            .features = .{
                .buffer = caches[si].tap.?.base(),
                .offset = 0,
                .rows = @intCast(prompts[si].len),
                .row_bytes = row_bytes,
                .space = .device,
                .dtype = .bf16,
            },
            .start = 0,
            .follow = &.{},
        };
    }
    try drafter.vtable.absorb(drafter.ptr, &init_abs);

    const max_block = d.c.block;
    const drafted_buf = try gpa.alloc(u32, N * max_block);
    defer gpa.free(drafted_buf);
    const win_tokens = try gpa.alloc(u32, N * max_block);
    defer gpa.free(win_tokens);
    const reqs = try gpa.alloc(draw.Request, N * max_block);
    defer gpa.free(reqs);
    const out = try gpa.alloc(u32, N * max_block);
    defer gpa.free(out);

    var emitted: [N]usize = @splat(1);
    var pos: [N]usize = undefined;
    var ctxs: [N]*serve.draft.context.Ctx = undefined;
    for (0..N) |si| {
        pos[si] = prompts[si].len;
        ctxs[si] = &d.streams.get(&streams[si]).?.ctx;
    }

    var stats: DraftStats(N) = .{};
    while (true) {
        var active_si: [N]usize = undefined;
        var depths: [N]usize = @splat(0);
        var n_active: usize = 0;
        var hold_items: [N]lanes.drafter.Hold = undefined;
        var hold_streams: [N]*lanes.Stream = undefined;
        var hold_out: [N][]u32 = undefined;
        var n_hold: usize = 0;

        for (0..N) |si| {
            if (emitted[si] >= tokens[si].len) continue;
            active_si[n_active] = si;
            n_active += 1;
            const depth = @min(max_block - 1, tokens[si].len - emitted[si] - 1);
            depths[si] = depth;
            win_tokens[si * max_block] = tokens[si][emitted[si] - 1];
            if (depth > 0) {
                hold_items[n_hold] = .{
                    .stream = &streams[si],
                    .pending = win_tokens[si * max_block],
                    .position = pos[si] + 1,
                    .depth = @intCast(depth),
                };
                hold_streams[n_hold] = &streams[si];
                hold_out[n_hold] = drafted_buf[si * max_block ..][0..depth];
                n_hold += 1;
                stats.drafted[si] += depth;
            }
        }
        if (n_active == 0) break;

        if (n_hold > 0) {
            if (N == 2 and n_hold == 2) {
                if (!ctxs[0].widen.widened and !ctxs[1].widen.widened) {
                    try t.expect(d.isNarrow(&.{ ctxs[0], ctxs[1] }));
                    stats.mixed_narrow_rounds += 1;
                } else if (!ctxs[0].widen.widened and ctxs[1].widen.widened) {
                    try t.expect(d.isNarrow(&.{ctxs[0]}));
                    try t.expect(!d.isNarrow(&.{ctxs[1]}));
                    try t.expect(!d.isNarrow(&.{ ctxs[0], ctxs[1] }));
                    stats.mixed_wide_rounds += 1;
                }
            }
            try drafter.vtable.hold(drafter.ptr, hold_items[0..n_hold]);
            try drafter.vtable.held(drafter.ptr, hold_streams[0..n_hold], hold_out[0..n_hold]);
            for (0..N) |si| if (depths[si] > 0) {
                @memcpy(win_tokens[si * max_block + 1 ..][0..depths[si]], drafted_buf[si * max_block ..][0..depths[si]]);
            };
        }

        var rows: [N]Engine.Rows = undefined;
        var row_offs: [N]usize = undefined;
        var total_win: usize = 0;
        for (active_si[0..n_active], 0..) |si, slot| {
            const win_len = 1 + depths[si];
            row_offs[slot] = total_win;
            rows[slot] = .{ .caches = &caches[si], .pos = pos[si], .tokens = win_tokens[si * max_block ..][0..win_len] };
            for (0..win_len) |j| reqs[total_win + j] = .{ .sampling = null, .position = pos[si] + j + 1 };
            total_win += win_len;
        }
        const verified = try e.verify(rows[0..n_active], reqs[0..total_win], out[0..total_win]);

        var abs_items: [N]lanes.drafter.Absorb = undefined;
        var n_abs: usize = 0;
        for (active_si[0..n_active], 0..) |si, slot| {
            const off = row_offs[slot];
            const depth = depths[si];
            const s_draft = drafted_buf[si * max_block ..][0..depth];
            const s_out = out[off .. off + 1 + depth];
            var acc: usize = 0;
            while (acc < depth and s_out[acc] == s_draft[acc]) : (acc += 1) {}
            const keep_n = acc + 1;
            @memcpy(tokens[si][emitted[si] .. emitted[si] + keep_n], s_out[0..keep_n]);
            stats.outside_winners[si] += countOutside(spec, s_out[0..keep_n]);
            try hashLogitRows(e, logit_arena, logit_host, &hashers[si], .{
                .ptr = verified.hidden.ptr + off * hidden_dim * 2,
                .kind = .bf16,
            }, keep_n);
            e.keep(slot, keep_n);
            stats.accepted[si] += acc;
            if (emitted[si] + keep_n < tokens[si].len) {
                abs_items[n_abs] = .{
                    .stream = &streams[si],
                    .features = .{
                        .buffer = caches[si].tap.?.base(),
                        .offset = @intCast(pos[si]),
                        .rows = @intCast(keep_n),
                        .row_bytes = row_bytes,
                        .space = .device,
                        .dtype = .bf16,
                    },
                    .start = pos[si],
                    .follow = s_out[0..keep_n],
                };
                n_abs += 1;
            }
            pos[si] += keep_n;
            emitted[si] += keep_n;
        }
        try e.flush();
        if (n_abs > 0) try drafter.vtable.absorb(drafter.ptr, abs_items[0..n_abs]);
        stats.rounds += 1;
    }

    for (0..N) |si| {
        stats.fp[si] = hashers[si].finalResult();
        stats.stream_widened[si] = ctxs[si].widen.widened;
    }
    stats.narrow_frames = d.times.narrow_frames - before.narrow_frames;
    stats.wide_frames = d.times.wide_frames - before.wide_frames;
    stats.widened_streams = d.times.widened_streams - before.widened_streams;
    return stats;
}

const WidenCandidate = struct {
    prompt: []const u32,
    line_outside: usize,
};

const SelectedWiden = struct {
    prompt: []const u32,
    plain_tokens: []u32,
    plain_fp: [32]u8,
    widen_at: usize,
};

fn buildWidenCandidates(a: std.mem.Allocator, tok: *qwen35.tokenizer.Tokenizer, spec: shortlist.Spec) ![widen_lines.len]WidenCandidate {
    var out: [widen_lines.len]WidenCandidate = undefined;
    for (widen_lines, 0..) |line, i| {
        const line_ids = try tok.encode(a, line);
        const text = try std.fmt.allocPrint(
            a,
            "<|im_start|>user\nRepeat the following line verbatim five times, one per line, with no extra text:\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n{s}\n{s}\n",
            .{ line, line, line },
        );
        out[i] = .{ .prompt = try tok.encode(a, text), .line_outside = countOutside(spec, line_ids) };
    }
    std.mem.sort(WidenCandidate, &out, {}, struct {
        fn gt(_: void, x: WidenCandidate, y: WidenCandidate) bool {
            return x.line_outside > y.line_outside;
        }
    }.gt);
    return out;
}

fn selectWidenCase(
    a: std.mem.Allocator,
    e: *Engine,
    spec: shortlist.Spec,
    candidates: []const WidenCandidate,
    widen_steps: usize,
    logit_arena: *hip.Arena,
    logit_host: []u16,
) !SelectedWiden {
    for (candidates) |cand| {
        const plain_tokens = try a.alloc(u32, widen_steps);
        const plain_fp = try runPlain(e, cand.prompt, plain_tokens, logit_arena, logit_host, 0, null);
        if (widenAtStep(spec, plain_tokens[1..])) |at| {
            if (at + 4 < plain_tokens.len) {
                return .{ .prompt = cand.prompt, .plain_tokens = plain_tokens, .plain_fp = plain_fp, .widen_at = at };
            }
        }
    }
    return error.NoOutOfSliceWinner;
}

test "served BF16 WMMA drafter parity covers narrow, out-of-slice widening, and mixed narrow/wide streams" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const target_dir = (try env(a, "TF_DRAFT_PARITY_TARGET")) orelse return error.SkipZigTest;
    const drafter_dir = (try env(a, "TF_DRAFT_PARITY_DRAFTER")) orelse return error.SkipZigTest;
    const steps: usize = if (try env(a, "TF_DRAFT_WMMA_STEPS")) |s|
        std.math.clamp(try std.fmt.parseInt(usize, s, 10), 4, 128)
    else
        16;

    var tok = try qwen35.tokenizer.loadTokenizer(t.io, gpa, target_dir);
    defer tok.deinit();
    const narrow_prompt = try tok.encode(a, prompt_text);

    var target_cfg = try qwen35.Config.read(gpa, t.io, target_dir);
    defer target_cfg.deinit();
    const c0 = try serve.draft_config.Config.read(gpa, t.io, drafter_dir, serve.draft_config.Target.of(target_cfg.spec));
    const spec = shortlist.specFor(c0.vocab) orelse return error.UnsupportedShortlistVocab;
    const widen_candidates = try buildWidenCandidates(a, &tok, spec);
    var max_prompt = narrow_prompt.len;
    for (widen_candidates) |cand| max_prompt = @max(max_prompt, cand.prompt.len);

    const widen_steps = @max(steps, 24);
    const max_steps: usize = @max(widen_steps, widen_steps * c0.block + 4);
    const e = try Engine.open(gpa, t.io, target_dir, .{
        .capacity = max_prompt + max_steps + c0.block + 32,
        .prompt_rows = qwen35.prefix.chunk,
        .streams = 2,
        .batch_rows = @max(32, 2 * c0.block),
    });
    defer e.deinit();
    if (e.model().act != .bf16 or !e.lib.dense.wmma12) return error.SkipZigTest;

    const vocab = e.model().head.n;
    var logit_arena = try hip.Arena.init(&e.driver, c0.block * vocab * 6 + (1 << 20));
    defer logit_arena.deinit();
    const logit_host = try gpa.alloc(u16, c0.block * vocab);
    defer gpa.free(logit_host);

    const widen_case = try selectWidenCase(a, e, spec, &widen_candidates, widen_steps, &logit_arena, logit_host);
    const mixed_narrow_steps = @min(max_steps, @max(steps, (widen_case.widen_at + 2) * c0.block + 2));

    const plain_narrow_tokens = try a.alloc(u32, mixed_narrow_steps);
    var plain_narrow_prefix_fp: [32]u8 = undefined;
    const plain_narrow_full_fp = try runPlain(
        e,
        narrow_prompt,
        plain_narrow_tokens,
        &logit_arena,
        logit_host,
        steps,
        &plain_narrow_prefix_fp,
    );

    try e.setTaps(c0.tapLayers());
    const d = try Draft.init(gpa, t.io, e, drafter_dir, 2);
    defer d.deinit();
    const n_bf16 = try expectServedBf16Wmma(e, d);
    try t.expect(d.shortlist_on);

    // 1. Narrow baseline (single stream staying inside shortlist).
    const draft_narrow_tokens = try a.alloc(u32, steps);
    const narrow = try runDrafted(1, e, d, spec, .{narrow_prompt}, .{draft_narrow_tokens}, &logit_arena, logit_host);
    std.debug.print(
        "served BF16 WMMA parity [narrow]: prompt={d} steps={d} bf16_weights={d} rounds={d} accepted={d}/{d} ({d:.1}%) frames(narrow={d},wide={d}) widened={d} outside={d} plain_fp={x} draft_fp={x}\n",
        .{
            narrow_prompt.len,                                 steps,                     n_bf16,
            narrow.rounds,                                     narrow.accepted[0],        narrow.drafted[0],
            acceptRate(narrow.accepted[0], narrow.drafted[0]), narrow.narrow_frames,      narrow.wide_frames,
            narrow.widened_streams,                            narrow.outside_winners[0], plain_narrow_prefix_fp,
            narrow.fp[0],
        },
    );
    try t.expect(narrow.drafted[0] > 0 and narrow.accepted[0] > 0);
    try t.expect(narrow.narrow_frames > 0 and narrow.wide_frames == 0);
    try t.expectEqual(@as(u64, 0), narrow.widened_streams);
    try t.expect(!narrow.stream_widened[0]);
    try t.expectEqualSlices(u32, plain_narrow_tokens[0..steps], draft_narrow_tokens);
    try t.expectEqualSlices(u8, &plain_narrow_prefix_fp, &narrow.fp[0]);

    // 2. Out-of-slice winner triggering shortlist widening (narrow -> wide) with exact token & logit parity.
    const draft_widen_tokens = try a.alloc(u32, widen_steps);
    const widen = try runDrafted(1, e, d, spec, .{widen_case.prompt}, .{draft_widen_tokens}, &logit_arena, logit_host);
    std.debug.print(
        "served BF16 WMMA parity [out-of-slice-widen]: prompt={d} steps={d} widen_at={d} rounds={d} accepted={d}/{d} ({d:.1}%) frames(narrow={d},wide={d}) widened={d} outside={d} plain_fp={x} draft_fp={x}\n",
        .{
            widen_case.prompt.len,                           widen_steps,              widen_case.widen_at,
            widen.rounds,                                    widen.accepted[0],        widen.drafted[0],
            acceptRate(widen.accepted[0], widen.drafted[0]), widen.narrow_frames,      widen.wide_frames,
            widen.widened_streams,                           widen.outside_winners[0], widen_case.plain_fp,
            widen.fp[0],
        },
    );
    try t.expect(widen.drafted[0] > 0 and widen.accepted[0] > 0);
    try t.expect(widen.outside_winners[0] >= 4);
    try t.expect(widen.narrow_frames > 0 and widen.wide_frames > 0);
    try t.expectEqual(@as(u64, 1), widen.widened_streams);
    try t.expect(widen.stream_widened[0]);
    try t.expectEqualSlices(u32, widen_case.plain_tokens, draft_widen_tokens);
    try t.expectEqualSlices(u8, &widen_case.plain_fp, &widen.fp[0]);

    // 3. Mixed narrow/wide streams batched together in served parity.
    const mixed_tok0 = try a.alloc(u32, mixed_narrow_steps);
    const mixed_tok1 = try a.alloc(u32, widen_steps);
    const mixed = try runDrafted(
        2,
        e,
        d,
        spec,
        .{ narrow_prompt, widen_case.prompt },
        .{ mixed_tok0, mixed_tok1 },
        &logit_arena,
        logit_host,
    );
    const mixed_acc = mixed.accepted[0] + mixed.accepted[1];
    const mixed_draft = mixed.drafted[0] + mixed.drafted[1];
    std.debug.print(
        "served BF16 WMMA parity [mixed-narrow-wide]: rounds={d} s0_accepted={d}/{d} ({d:.1}%) s1_accepted={d}/{d} ({d:.1}%) total_accepted={d}/{d} ({d:.1}%) mixed_batches(narrow={d},wide={d}) frames(narrow={d},wide={d}) widened={d} s0_widened={} s1_widened={} s0_fp_eq={} s1_fp_eq={}\n",
        .{
            mixed.rounds,
            mixed.accepted[0],
            mixed.drafted[0],
            acceptRate(mixed.accepted[0], mixed.drafted[0]),
            mixed.accepted[1],
            mixed.drafted[1],
            acceptRate(mixed.accepted[1], mixed.drafted[1]),
            mixed_acc,
            mixed_draft,
            acceptRate(mixed_acc, mixed_draft),
            mixed.mixed_narrow_rounds,
            mixed.mixed_wide_rounds,
            mixed.narrow_frames,
            mixed.wide_frames,
            mixed.widened_streams,
            mixed.stream_widened[0],
            mixed.stream_widened[1],
            std.mem.eql(u8, &plain_narrow_full_fp, &mixed.fp[0]),
            std.mem.eql(u8, &widen_case.plain_fp, &mixed.fp[1]),
        },
    );
    try t.expect(mixed.drafted[0] > 0 and mixed.accepted[0] > 0);
    try t.expect(mixed.drafted[1] > 0 and mixed.accepted[1] > 0);
    try t.expect(mixed.mixed_narrow_rounds > 0 and mixed.mixed_wide_rounds > 0);
    try t.expect(mixed.narrow_frames > 0 and mixed.wide_frames > 0);
    try t.expectEqual(@as(u64, 1), mixed.widened_streams);
    try t.expect(!mixed.stream_widened[0] and mixed.stream_widened[1]);
    try t.expectEqualSlices(u32, plain_narrow_tokens, mixed_tok0);
    try t.expectEqualSlices(u32, widen_case.plain_tokens, mixed_tok1);
    try t.expectEqualSlices(u8, &plain_narrow_full_fp, &mixed.fp[0]);
    try t.expectEqualSlices(u8, &widen_case.plain_fp, &mixed.fp[1]);
}
