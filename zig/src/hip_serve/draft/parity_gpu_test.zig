//! The HIP drafter's first round vs a reference's (TF_DRAFT_PARITY_TARGET/_DRAFTER/_CASES; skips without them).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const serve = @import("hip_serve");

/// No per-thread alternate signal stack: its thread-local leaves HIP's threads too little stack to start.
pub const std_options: std.Options = .{ .signal_stack_size = null };

const t = std.testing;
const gpa = t.allocator;
const draft = serve.draft;

/// Tap ring rows the check uploads: every case's prompt fits.
const ring_rows = 1024;

fn env(a: std.mem.Allocator, key: []const u8) !?[]u8 {
    return t.environ.getAlloc(a, key) catch |err| switch (err) {
        error.EnvironmentVariableMissing => null,
        else => err,
    };
}

const Case = struct {
    prompt_len: usize,
    anchor: u32,
    draft: []const u32,
    cand: []const []const u32,
    unary: []const []const f64,
};

/// The target's head as stored (ModelOpt NVFP4).
fn projection(up: *const hip.Upload, ck: *core.Checkpoint, key: []const u8) !hip.quant.Projection {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const h = try hip.quant.nvfp4.read(arena.allocator(), ck, key);
    const v = try hip.quant.nvfp4.view(try hip.quant.nvfp4.upload(up.uploader(), h), false);
    return .{ .n = v.n, .k = v.k, .nvfp4 = v.matrix };
}

fn rneBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const rounding: u32 = 0x7fff + ((u >> 16) & 1);
    return @intCast((u +% rounding) >> 16);
}

/// The target's embedding table as BF16 dense rows (dequantizing ModelOpt NVFP4 bit-for-bit on host).
fn embedProjection(up: *const hip.Upload, ck: *core.Checkpoint, key: []const u8) !hip.quant.Projection {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const h = try hip.quant.nvfp4.read(arena.allocator(), ck, key);
    const n = h.weight.shape[0];
    const k = h.weight.shape[1] * 2;
    const groups = k / hip.quant.nvfp4.group;
    const scales = std.mem.bytesAsSlice(u16, h.scale.bytes);
    const global = h.global[0];
    const levels = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    var dev = try hip.DeviceBuffer.alloc(up.r, n * k * 2);
    errdefer dev.free();
    const chunk_rows: usize = 4096;
    const stage = try gpa.alloc(u16, @min(n, chunk_rows) * k);
    defer gpa.free(stage);
    var r0: usize = 0;
    while (r0 < n) : (r0 += chunk_rows) {
        const take = @min(chunk_rows, n - r0);
        for (0..take) |dr| {
            const row = r0 + dr;
            const codes = h.weight.bytes[row * (k / 2) ..][0 .. k / 2];
            const rscales = scales[row * groups ..][0..groups];
            const out = stage[dr * k ..][0..k];
            for (0..groups) |g| {
                const sc: f32 = @bitCast(@as(u32, rscales[g]) << 16);
                for (0..8) |b| {
                    const byte = codes[g * 8 + b];
                    out[g * 16 + b * 2] = rneBf16(levels[byte & 0xF] * sc * global);
                    out[g * 16 + b * 2 + 1] = rneBf16(levels[byte >> 4] * sc * global);
                }
            }
        }
        try dev.upload(r0 * k * 2, std.mem.sliceAsBytes(stage[0 .. take * k]));
    }
    try up.buffers.append(up.gpa, dev);
    return .{ .n = @intCast(n), .k = @intCast(k), .handle = .{ .dense = .{ .weight = dev.base(), .dtype = .bf16 } } };
}

/// Verify every unquantized BF16 drafter projection loaded as `.bf16` (not `.dense`) and fits `bf16Gemm` on gfx12.
fn expectBf16Route(lib: *const hip.Launcher, w: *const serve.draft_weights.Weights, block: usize) !void {
    const check = struct {
        fn one(l: *const hip.Launcher, p: hip.quant.Projection, m: usize, n_bf16: *usize) !void {
            if (p.nvfp4 != null or p.fp8 != null or p.exl3 != null) return;
            const h = p.handle orelse return error.MissingHandle;
            switch (h) {
                .mlx => return,
                .dense => return error.UnexpectedDenseHandle,
                .bf16 => |b| {
                    n_bf16.* += 1;
                    if (l.dense.wmma12) try t.expect(hip.launches.draft.bf16GemmFits(l, 0x100, b.weight, 0x200, m, p.n, p.k));
                },
            }
        }
    }.one;
    var n_bf16: usize = 0;
    try check(lib, w.fc, block, &n_bf16);
    try check(lib, w.selector, block - 1, &n_bf16);
    for (w.layers) |layer| {
        for ([_]hip.quant.Projection{ layer.q, layer.k, layer.v, layer.o, layer.gate, layer.up, layer.down, layer.attn_conv, layer.mlp_conv }) |p|
            try check(lib, p, block, &n_bf16);
    }
    if (w.fc.nvfp4 != null) try t.expect(n_bf16 > 0);
}

test "the drafter's first round matches the reference's candidates and walk" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const target_dir = (try env(a, "TF_DRAFT_PARITY_TARGET")) orelse return error.SkipZigTest;
    const drafter_dir = (try env(a, "TF_DRAFT_PARITY_DRAFTER")) orelse return error.SkipZigTest;
    // <name>.taps: the reference's BF16 tap rows; <name>.json: prompt_len, anchor, draft, cand, unary of round 0
    const cases_dir = (try env(a, "TF_DRAFT_PARITY_CASES")) orelse return error.SkipZigTest;

    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var stream = try hip.Stream.init(&r);
    defer stream.deinit();
    var lib = try hip.Launcher.load(&r, .{ .products = .{ .gfx12 = true } }, hip.kernels.images);
    defer lib.unload();
    if (hip.caps.Caps.of(hip.kernels.arch).?.act != .bf16) return error.SkipZigTest;

    var buffers: std.ArrayList(hip.DeviceBuffer) = .empty;
    defer {
        for (buffers.items) |*b| b.free();
        buffers.deinit(gpa);
    }
    var up = hip.Upload.init(&r, &buffers, gpa);
    defer up.deinit();
    var ck = try core.Checkpoint.openModelPrefixes(gpa, t.io, target_dir, &.{ "lm_head", "model.language_model.embed_tokens" });
    defer ck.close();
    const embed = try embedProjection(&up, &ck, "model.language_model.embed_tokens");
    const head = try projection(&up, &ck, "lm_head");

    const c0 = try serve.draft_config.Config.read(gpa, t.io, drafter_dir, .{ .hidden = embed.k, .layers = 52, .vocab = embed.n });
    var taps: serve.draft_config.Taps = .{ .rows = ring_rows };
    for (c0.tapLayers(), 0..) |l, i| taps.layers[i] = l;
    taps.n = c0.n_taps;
    // On gfx12, keep blas=null so .bf16 weights are forced through launches.draft.bf16Gemm; off gfx12, open rocBLAS.
    var blas: ?hip.blas.Blas = null;
    var blas_ws: ?hip.DeviceBuffer = null;
    defer {
        if (blas) |*b| b.close();
        if (blas_ws) |*ws| ws.free();
    }
    if (!lib.dense.wmma12) {
        var ws = try hip.DeviceBuffer.alloc(&r, hip.blas.workspace_bytes);
        errdefer ws.free();
        var b = try hip.blas.Blas.open(stream);
        errdefer b.close();
        try b.useWorkspace(ws.base(), ws.len);
        blas_ws = ws;
        blas = b;
    }
    const target: draft.Target = .{
        .driver = &r,
        .lib = &lib,
        .stream = stream,
        .blas = if (blas) |*b| b else null,
        .act = .bf16,
        .spec = .{ .hidden = embed.k, .layers = 52, .vocab = embed.n },
        .embed = embed,
        .head = head,
        .taps = &taps,
    };
    const d = try draft.Draft.init(gpa, t.io, target, drafter_dir, 1);
    defer d.deinit();
    try t.expect(d.t.ops(&d.arena).draft_bf16);
    try expectBf16Route(&lib, &d.w, d.c.block);
    const drafter = d.drafter();
    const c = d.c;
    const row_bytes = c.n_taps * c.hidden * 2;
    var ring = try hip.DeviceBuffer.alloc(&r, ring_rows * row_bytes);
    defer ring.free();

    var dir = try std.Io.Dir.cwd().openDir(t.io, cases_dir, .{ .iterate = true });
    defer dir.close(t.io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(t.io)) |e| if (std.mem.endsWith(u8, e.name, ".json")) try names.append(a, try a.dupe(u8, e.name[0 .. e.name.len - 5]));
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    if (names.items.len == 0) return error.NoCases;

    var failed = false;
    var total_match: usize = 0;
    var total_steps: usize = 0;
    for (names.items) |name| {
        const json = try dir.readFileAlloc(t.io, try std.fmt.allocPrint(a, "{s}.json", .{name}), a, .limited(1 << 22));
        const case = try std.json.parseFromSliceLeaky(Case, a, json, .{ .ignore_unknown_fields = true });
        const n = case.prompt_len;
        const tap_bytes = try dir.readFileAlloc(t.io, try std.fmt.allocPrint(a, "{s}.taps", .{name}), a, .limited(ring_rows * row_bytes));
        if (tap_bytes.len != n * row_bytes or n > ring_rows) return error.BadCase;
        try ring.upload(0, tap_bytes);

        var s: lanes.Stream = undefined;
        try drafter.vtable.open(drafter.ptr, &s);
        defer drafter.vtable.release(drafter.ptr, &s);
        const features: lanes.backend.Features = .{ .buffer = ring.base(), .rows = @intCast(n), .row_bytes = @intCast(row_bytes), .space = .device, .dtype = .bf16 };
        try drafter.vtable.absorb(drafter.ptr, &.{.{ .stream = &s, .features = features, .start = 0, .follow = &.{} }});
        const per = c.block - 1;
        // the anchor sits at position n, the context's end; a hold names the position after it
        const hold_item: lanes.drafter.Hold = .{ .stream = &s, .pending = case.anchor, .position = n + 1, .depth = @intCast(per) };
        try drafter.vtable.hold(drafter.ptr, &.{hold_item});
        const held_gpu = try a.alloc(u32, per);
        try drafter.vtable.held(drafter.ptr, &.{&s}, &.{held_gpu});

        // Re-run with GPU chain disabled so top_ids and d.logits populate on host for candidate inspection.
        const prev_chain = d.setChainGpu(false);
        defer _ = d.setChainGpu(prev_chain);
        try drafter.vtable.hold(drafter.ptr, &.{hold_item});
        _ = d.setChainGpu(prev_chain);
        const held = try a.alloc(u32, per);
        try drafter.vtable.held(drafter.ptr, &.{&s}, &.{held});

        const top_ids = std.mem.bytesAsSlice(u32, d.scalars.bytes[d.layout.top_ids..][0 .. 4 * per * c.topk]);
        var top1: usize = 0;
        var overlap: usize = 0;
        var worst: f64 = 0;
        for (0..per) |step| {
            const ids = top_ids[step * c.topk ..][0..c.topk];
            const vals = d.logits[step * c.topk ..][0..c.topk];
            // the device's top-k comes unsorted: compare each side's best logit
            if (ids[std.mem.indexOfMax(f32, vals)] == case.cand[step][std.mem.indexOfMax(f64, case.unary[step])]) top1 += 1;
            for (ids, vals) |id, v| for (case.cand[step], case.unary[step]) |rid, rv| if (id == rid) {
                overlap += 1;
                worst = @max(worst, @abs(@as(f64, v) - rv));
            };
        }
        var walk: usize = 0;
        while (walk < per and held[walk] == case.draft[walk]) walk += 1;
        var matched: usize = 0;
        for (held, case.draft[0..per]) |got_id, ref_id| if (got_id == ref_id) {
            matched += 1;
        };
        total_match += matched;
        total_steps += per;
        const gpu_eq = std.mem.eql(u32, held_gpu, held);
        std.debug.print("parity {s}: n={d} anchor={d} top1={d}/{d} overlap={d}/{d} unary_maxabs={d:.4} walk_prefix={d}/{d} exact={d}/{d} gpu_eq={} held={any} held_gpu={any}\n", .{ name, n, case.anchor, top1, per, overlap, per * c.topk, worst, walk, per, matched, per, gpu_eq, held, held_gpu });
        // GPU and host walks must match identically; a 1-ULP BF16 tie deep in the block can flip a late selector step.
        if (!gpu_eq or walk + 2 < per or overlap * 16 < per * c.topk * 14) failed = true;
    }
    if (total_match * 20 < total_steps * 19) failed = true;
    if (failed) return error.ParityMismatch;
}
