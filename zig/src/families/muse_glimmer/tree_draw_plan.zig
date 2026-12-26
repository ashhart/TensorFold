//! DrawPlan, grammar mask staging, and in-CB Metal GPU single/batch draw helpers for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const forward = @import("forward.zig");
const tree_k = @import("tree_kernels.zig");
const round = @import("round.zig");
const backend_tree = @import("backend_tree.zig");
const Metal = @import("backend.zig").Metal;

pub const DrawMode = enum(u8) {
    greedy_unmasked,
    greedy_masked,
    sampled_topk,
    sampled_full,
};

pub const RowDrawSpec = struct {
    mode: DrawMode = .greedy_unmasked,
    sampling: ?lanes.Sampling = null,
    position: u32 = 0,
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub fn selectMode(sampling: ?lanes.Sampling, masked: bool, vocab: u32) DrawMode {
    if (isGreedySampling(sampling)) return if (masked) .greedy_masked else .greedy_unmasked;
    const sp = sampling.?;
    if (sp.top_k >= 1 and sp.top_k <= tree_k.sample_topk_kmax and vocab >= tree_k.sample_topk_kmax and vocab <= tree_k.sample_topk_max_vocab) {
        return .sampled_topk;
    }
    return .sampled_full;
}

pub fn canSingleGpuDraw(vocab: u32, sampling: ?lanes.Sampling, pos: u64) bool {
    if (vocab == 0 or vocab > tree_k.sample_topk_max_vocab) return false;
    if (!isGreedySampling(sampling) and pos > std.math.maxInt(u32)) return false;
    return true;
}

pub const DrawPlan = struct {
    rows: u32 = 0,
    has_mask: bool = false,
    any_work: bool = false,
    specs: [round.logits_rows_max]RowDrawSpec = @splat(.{}),

    pub fn initWindows(windows: []const be.Window, vocab: u32, mask_dst: []u32) DrawPlan {
        const words = maskWords(vocab);
        var p = DrawPlan{};
        var total: usize = 0;
        for (windows) |w| {
            const n = w.rows();
            const is_greedy = isGreedySampling(w.stream.sampling);
            for (0..n) |r| {
                const masked = w.masks.len >= (r + 1) * words;
                if (masked) p.has_mask = true;
                const mode = selectMode(w.stream.sampling, masked, vocab);
                if (mode != .greedy_unmasked) p.any_work = true;
                p.specs[total] = .{
                    .mode = mode,
                    .sampling = if (!is_greedy) w.stream.sampling else null,
                    .position = if (!is_greedy) @intCast(w.positions[r]) else 0,
                };
                total += 1;
            }
        }
        p.rows = @intCast(total);
        if (p.has_mask) {
            var row_idx: usize = 0;
            for (windows) |w| {
                const n = w.rows();
                for (0..n) |r| {
                    const row_mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                    stageMaskRow(mask_dst[row_idx * words ..][0..words], row_mask, words);
                    row_idx += 1;
                }
            }
        }
        return p;
    }
};

pub fn maskWords(vocab: u32) usize {
    return (@as(usize, vocab) + 31) / 32;
}

pub fn isGreedySampling(s: ?lanes.Sampling) bool {
    return s == null or s.?.temperature <= 0;
}

pub fn stageMaskRow(dst: []u32, mask: []const u32, words: usize) void {
    if (mask.len == 0) {
        @memset(dst[0..words], std.math.maxInt(u32));
        return;
    }
    const copy_n = @min(mask.len, words);
    @memcpy(dst[0..copy_n], mask[0..copy_n]);
    if (copy_n < words) @memset(dst[copy_n..words], 0);
}

/// Applies optional GPU grammar mask and dispatches GPU argmax / top-k / full sampling into `sc.tokens`.
pub fn encodeGpuDrawBufs(
    k: *const tree_k.Pipelines,
    sc: *const round.Scratch,
    e: mtl.ComputeEncoder,
    vocab: u32,
    plan: *const DrawPlan,
) void {
    if (!plan.any_work or plan.rows == 0) return;
    const stride = sc.logits_stride;
    const words: u32 = @intCast(maskWords(vocab));
    if (plan.has_mask) {
        k.grammarMaskF32(e, sc.ref("logits"), sc.ref("grammar_bits"), .{
            .vocab = vocab,
            .stride = stride,
            .words = words,
            .rows = plan.rows,
        });
        sync(e);
    }
    const specs = plan.specs[0..plan.rows];
    const row_logits_bytes: usize = @as(usize, stride) * 4;
    const row_topk_bytes: usize = @as(usize, tree_k.sample_topk_pg) * tree_k.sample_topk_kmax * 4;
    var r: usize = 0;
    while (r < specs.len) {
        const mode = specs[r].mode;
        var count: usize = 1;
        while (r + count < specs.len and specs[r + count].mode == mode) : (count += 1) {}
        const row_logits = sc.ref("logits").at(r * row_logits_bytes);
        const row_tokens = sc.ref("tokens").at(r * 4);
        switch (mode) {
            .greedy_unmasked => {},
            .greedy_masked => k.argmaxF32(e, row_logits, row_tokens, @intCast(count), vocab, stride),
            .sampled_topk => {
                var launch: lanes.gpu_rule.Launch(round.logits_rows_max) = .{};
                for (specs[r .. r + count]) |sp| launch.put(sp.sampling.?, sp.position);
                const padded = launch.padded();
                k.topkSampleF32(
                    e,
                    row_logits,
                    row_tokens,
                    sc.ref("sample_ck").at(r * row_topk_bytes),
                    sc.ref("sample_ci").at(r * row_topk_bytes),
                    launch.seeds[0 .. 2 * padded],
                    launch.positions[0..padded],
                    launch.cfgs[0 .. 4 * padded],
                    launch.caps[0..padded],
                    @intCast(count),
                    vocab,
                    stride,
                );
            },
            .sampled_full => {
                var launch: lanes.gpu_rule.Launch(round.logits_rows_max) = .{};
                for (specs[r .. r + count]) |sp| launch.put(sp.sampling.?, sp.position);
                const padded = launch.padded();
                k.sampleFullF32(
                    e,
                    row_logits,
                    row_tokens,
                    launch.seeds[0 .. 2 * padded],
                    launch.positions[0..padded],
                    launch.cfgs[0 .. 4 * padded],
                    launch.caps[0..padded],
                    @intCast(count),
                    vocab,
                    stride,
                );
            },
        }
        r += count;
    }
}

/// Encodes 1-row Metal grammar-mask + sampler kernel(s) at `row_idx`, writing the token to `tok_row_idx`.
pub fn encodeRowDraw(
    k: *const tree_k.Pipelines,
    sc: *const round.Scratch,
    e: mtl.ComputeEncoder,
    vocab: u32,
    row_idx: usize,
    tok_row_idx: usize,
    spec: RowDrawSpec,
    has_mask: bool,
) void {
    if (spec.mode == .greedy_unmasked and !has_mask) return;
    const stride = sc.logits_stride;
    const words: u32 = @intCast(maskWords(vocab));
    const row_logits_bytes: usize = @as(usize, stride) * 4;
    const row_topk_bytes: usize = @as(usize, tree_k.sample_topk_pg) * tree_k.sample_topk_kmax * 4;
    const row_logits = sc.ref("logits").at(row_idx * row_logits_bytes);
    const row_tokens = sc.ref("tokens").at(tok_row_idx * 4);
    if (has_mask) {
        k.grammarMaskF32(e, row_logits, sc.ref("grammar_bits").at(row_idx * @as(usize, words) * 4), .{
            .vocab = vocab,
            .stride = stride,
            .words = words,
            .rows = 1,
        });
        sync(e);
    }
    switch (spec.mode) {
        .greedy_unmasked => {},
        .greedy_masked => k.argmaxF32(e, row_logits, row_tokens, 1, vocab, stride),
        .sampled_topk => {
            var launch: lanes.gpu_rule.Launch(8) = .{};
            launch.put(spec.sampling.?, spec.position);
            const padded = launch.padded();
            k.topkSampleF32(
                e,
                row_logits,
                row_tokens,
                sc.ref("sample_ck").at(row_idx * row_topk_bytes),
                sc.ref("sample_ci").at(row_idx * row_topk_bytes),
                launch.seeds[0 .. 2 * padded],
                launch.positions[0..padded],
                launch.cfgs[0 .. 4 * padded],
                launch.caps[0..padded],
                1,
                vocab,
                stride,
            );
        },
        .sampled_full => {
            var launch: lanes.gpu_rule.Launch(8) = .{};
            launch.put(spec.sampling.?, spec.position);
            const padded = launch.padded();
            k.sampleFullF32(
                e,
                row_logits,
                row_tokens,
                launch.seeds[0 .. 2 * padded],
                launch.positions[0..padded],
                launch.cfgs[0 .. 4 * padded],
                launch.caps[0..padded],
                1,
                vocab,
                stride,
            );
        },
    }
}

/// Stages `logits_f32` and optional `mask` at `round.draw_staging_row` and runs the Metal GPU sampler.
pub fn drawSingleGpu(
    m: *Metal,
    s: *lanes.Stream,
    logits_f32: []const f32,
    pos: u64,
    mask: []const u32,
) !u32 {
    const vocab = m.model.c.vocab;
    const stride: usize = m.scratch.logits_stride;
    const staging: usize = round.draw_staging_row;
    const dst_logits = m.scratch.logits.slice(f32, (staging + 1) * stride)[staging * stride ..][0..vocab];
    @memcpy(dst_logits, logits_f32[0..vocab]);

    const has_mask = mask.len > 0;
    const words = maskWords(vocab);
    if (has_mask) {
        const dst_bits = m.scratch.grammar_bits.slice(u32, (staging + 1) * words)[staging * words ..][0..words];
        stageMaskRow(dst_bits, mask, words);
    }

    const is_greedy = isGreedySampling(s.sampling);
    const spec = RowDrawSpec{
        .mode = selectMode(s.sampling, has_mask, vocab),
        .sampling = if (!is_greedy) s.sampling else null,
        .position = if (!is_greedy) @intCast(pos) else 0,
    };

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    m.queue.roundBegin("draw1");
    defer m.queue.roundEnd();
    const cb = m.queue.commandBufferUnretained();
    const enc = cb.compute(.concurrent);
    encodeRowDraw(&m.k.tree, &m.scratch, enc, vocab, staging, staging, spec, has_mask);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.MuseGlimmerGpuFailed;
    }
    return m.scratch.tokens.slice(u32, staging + 1)[staging];
}

/// Single-token plain decode (`queueOne`) with in-CB Metal GPU sampling fused onto the forward pass.
pub fn queueOneGpu(m: *Metal, s: *lanes.Stream, slot: u32, token: u32, pos: u64) !u32 {
    const vocab = m.model.c.vocab;
    if (token >= vocab) return error.MuseGlimmerTokenOutOfRange;
    const is_greedy = isGreedySampling(s.sampling);
    if (is_greedy or !canSingleGpuDraw(vocab, s.sampling, pos)) {
        try m.runTarget(&.{.{ .slot = slot, .rows = 1 }}, &.{token}, 1, null);
        m.storeLast(slot, 0);
        m.state.advance(slot, 1);
        return m.draw(s, m.logits(slot), m.slots[slot].last_argmax, pos, &.{});
    }

    const segs = [_]round.Segment{.{ .slot = slot, .rows = 1 }};
    try m.scratch.load(&m.state, &segs, &.{token});
    const spec = RowDrawSpec{
        .mode = selectMode(s.sampling, false, vocab),
        .sampling = s.sampling,
        .position = @intCast(pos),
    };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        m.queue.roundBegin("decode1");
        defer m.queue.roundEnd();
        var seam = forward.Seam.open(m.queue, &m.model.c, m.scratch.rows, m.state.streams, &segs, m.gpu_cores);
        backend_tree.encodePendingCommit(m, seam.enc);
        forward.encode(m.model, m.k, &m.state, &m.scratch, seam.enc, .{
            .logits_rows = 1,
            .drafter = m.drafter,
            .vis = null,
            .exl3_gpu = if (m.exl3_gpu) |*ex| ex else null,
            .seam = &seam,
        });
        sync(seam.enc);
        // Sample read-only from row 0 into the disjoint token slot so row 0 keeps exact unmasked logits & argmax.
        encodeRowDraw(&m.k.tree, &m.scratch, seam.enc, vocab, 0, round.draw_staging_row, spec, false);
        if (!seam.finish()) {
            m.healthy.store(false, .release);
            return error.MuseGlimmerGpuFailed;
        }
    }
    m.storeLast(slot, 0);
    m.state.advance(slot, 1);
    return m.scratch.tokens.slice(u32, round.draw_staging_row + 1)[round.draw_staging_row];
}
