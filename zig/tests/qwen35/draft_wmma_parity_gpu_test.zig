//! Served BF16 WMMA drafter parity on Qwen3.5: exact target tokens and logit fingerprints (TF_DRAFT_PARITY_*).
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
const draw = qwen35.draw;

const prompt_text =
    "<|im_start|>user\nWrite a Python function that returns the n-th Fibonacci number iteratively, " ++
    "with a docstring and two tests.<|im_end|>\n<|im_start|>assistant\n<think>\n";

fn env(a: std.mem.Allocator, key: []const u8) !?[]u8 {
    return t.environ.getAlloc(a, key) catch |err| switch (err) {
        error.EnvironmentVariableMissing => null,
        else => err,
    };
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
    }
    return hasher.finalResult();
}

const DraftStats = struct {
    fp: [32]u8,
    bf16_weights: usize,
    rounds: usize,
    drafted: usize,
    accepted: usize,
};

fn runDrafted(
    e: *Engine,
    drafter_dir: []const u8,
    c0: serve.draft_config.Config,
    prompt: []const u32,
    tokens: []u32,
    logit_arena: *hip.Arena,
    logit_host: []u16,
) !DraftStats {
    try e.setTaps(c0.tapLayers());
    const d = try Draft.init(gpa, t.io, e, drafter_dir, 1);
    defer d.deinit();
    const n_bf16 = try expectServedBf16Wmma(e, d);

    var caches = try e.newCaches(prompt.len + tokens.len + d.c.block + 8);
    defer {
        e.drain();
        caches.deinit(gpa);
    }
    var last_h = try hip.DeviceBuffer.alloc(&e.driver, e.model().spec.hidden * 2);
    defer last_h.free();

    var stream: lanes.Stream = undefined;
    stream.sampling = null;
    const drafter = d.drafter();
    try drafter.vtable.open(drafter.ptr, &stream);
    defer drafter.vtable.release(drafter.ptr, &stream);

    const row_bytes: u32 = @intCast(d.c.n_taps * d.c.hidden * 2);
    const tap_base = caches.tap.?.base();
    var hasher = Sha256.init(.{});
    tokens[0] = try e.prefill(&caches, prompt, 0, last_h, .{ .sampling = null, .position = prompt.len }, null);
    try hashLogitRows(e, logit_arena, logit_host, &hasher, .{ .ptr = last_h.base(), .kind = .bf16 }, 1);

    const init_feat: lanes.backend.Features = .{
        .buffer = tap_base,
        .offset = 0,
        .rows = @intCast(prompt.len),
        .row_bytes = row_bytes,
        .space = .device,
        .dtype = .bf16,
    };
    try drafter.vtable.absorb(drafter.ptr, &.{.{ .stream = &stream, .features = init_feat, .start = 0, .follow = &.{} }});

    const max_block = d.c.block;
    const drafted_buf = try gpa.alloc(u32, max_block);
    defer gpa.free(drafted_buf);
    const win_tokens = try gpa.alloc(u32, max_block);
    defer gpa.free(win_tokens);
    const reqs = try gpa.alloc(draw.Request, max_block);
    defer gpa.free(reqs);
    const out = try gpa.alloc(u32, max_block);
    defer gpa.free(out);

    var emitted: usize = 1;
    var pos: usize = prompt.len;
    var stats: DraftStats = .{ .fp = undefined, .bf16_weights = n_bf16, .rounds = 0, .drafted = 0, .accepted = 0 };
    while (emitted < tokens.len) {
        const rem = tokens.len - emitted;
        const depth = @min(max_block - 1, rem - 1);
        win_tokens[0] = tokens[emitted - 1];
        if (depth > 0) {
            const hold_item: lanes.drafter.Hold = .{
                .stream = &stream,
                .pending = win_tokens[0],
                .position = pos + 1,
                .depth = @intCast(depth),
            };
            try drafter.vtable.hold(drafter.ptr, &.{hold_item});
            try drafter.vtable.held(drafter.ptr, &.{&stream}, &.{drafted_buf[0..depth]});
            @memcpy(win_tokens[1 .. 1 + depth], drafted_buf[0..depth]);
            stats.drafted += depth;
        }
        const win_len = 1 + depth;
        for (0..win_len) |j| reqs[j] = .{ .sampling = null, .position = pos + j + 1 };
        const rows = [_]Engine.Rows{.{ .caches = &caches, .pos = pos, .tokens = win_tokens[0..win_len] }};
        const verified = try e.verify(&rows, reqs[0..win_len], out[0..win_len]);

        var acc: usize = 0;
        while (acc < depth and out[acc] == drafted_buf[acc]) : (acc += 1) {}
        const keep_n = acc + 1;
        @memcpy(tokens[emitted .. emitted + keep_n], out[0..keep_n]);
        try hashLogitRows(e, logit_arena, logit_host, &hasher, verified.hidden, keep_n);
        e.keep(0, keep_n);
        try e.flush();

        stats.rounds += 1;
        stats.accepted += acc;
        if (emitted + keep_n < tokens.len) {
            const step_feat: lanes.backend.Features = .{
                .buffer = tap_base,
                .offset = @intCast(pos),
                .rows = @intCast(keep_n),
                .row_bytes = row_bytes,
                .space = .device,
                .dtype = .bf16,
            };
            try drafter.vtable.absorb(drafter.ptr, &.{.{
                .stream = &stream,
                .features = step_feat,
                .start = pos,
                .follow = out[0..keep_n],
            }});
        }
        pos += keep_n;
        emitted += keep_n;
    }
    stats.fp = hasher.finalResult();
    return stats;
}

test "served BF16 WMMA drafter route matches plain target tokens and BF16 logit fingerprints" {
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
    const prompt = try tok.encode(gpa, prompt_text);
    defer gpa.free(prompt);

    var target_cfg = try qwen35.Config.read(gpa, t.io, target_dir);
    defer target_cfg.deinit();
    const c0 = try serve.draft_config.Config.read(gpa, t.io, drafter_dir, serve.draft_config.Target.of(target_cfg.spec));

    const e = try Engine.open(gpa, t.io, target_dir, .{
        .capacity = prompt.len + steps + c0.block + 32,
        .prompt_rows = qwen35.prefix.chunk,
        .streams = 1,
        .batch_rows = @max(16, c0.block),
    });
    defer e.deinit();
    if (e.model().act != .bf16 or !e.lib.dense.wmma12) return error.SkipZigTest;

    const vocab = e.model().head.n;
    var logit_arena = try hip.Arena.init(&e.driver, c0.block * vocab * 6 + (1 << 20));
    defer logit_arena.deinit();
    const logit_host = try gpa.alloc(u16, c0.block * vocab);
    defer gpa.free(logit_host);

    const plain_tokens = try gpa.alloc(u32, steps);
    defer gpa.free(plain_tokens);
    const draft_tokens = try gpa.alloc(u32, steps);
    defer gpa.free(draft_tokens);

    const plain_fp = try runPlain(e, prompt, plain_tokens, &logit_arena, logit_host);
    const stats = try runDrafted(e, drafter_dir, c0, prompt, draft_tokens, &logit_arena, logit_host);

    std.debug.print(
        "served BF16 WMMA parity: prompt={d} steps={d} bf16_weights={d} rounds={d} accepted={d}/{d} plain_fp={x} draft_fp={x}\n",
        .{ prompt.len, steps, stats.bf16_weights, stats.rounds, stats.accepted, stats.drafted, plain_fp, stats.fp },
    );
    try t.expect(stats.drafted > 0);
    try t.expect(stats.accepted > 0);
    try t.expectEqualSlices(u32, plain_tokens, draft_tokens);
    try t.expectEqualSlices(u8, &plain_fp, &stats.fp);
}
