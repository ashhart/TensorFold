//! DrawPlan, grammar mask staging, and in-CB Metal GPU grammar-mask + argmax helpers for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const tree_k = @import("tree_kernels.zig");
const round = @import("round.zig");
const Metal = @import("backend.zig").Metal;

pub const DrawMode = enum(u8) {
    greedy_unmasked,
    greedy_masked,
    sampled_host,
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub fn maskWords(vocab: u32) usize {
    return (@as(usize, vocab) + 31) / 32;
}

pub fn isGreedySampling(s: ?lanes.Sampling) bool {
    return s == null or s.?.temperature <= 0;
}

pub fn selectMode(sampling: ?lanes.Sampling, masked: bool) DrawMode {
    if (!isGreedySampling(sampling)) return .sampled_host;
    return if (masked) .greedy_masked else .greedy_unmasked;
}

pub fn canSingleGpuDraw(vocab: u32, sampling: ?lanes.Sampling, masked: bool) bool {
    return vocab > 0 and isGreedySampling(sampling) and masked;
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

pub const DrawPlan = struct {
    rows: u32 = 0,
    has_mask: bool = false,
    any_work: bool = false,
    modes: [round.logits_rows_max]DrawMode = @splat(.greedy_unmasked),

    pub fn initWindows(windows: []const be.Window, vocab: u32, mask_dst: []u32) DrawPlan {
        const words = maskWords(vocab);
        var p = DrawPlan{};
        var total: usize = 0;
        for (windows) |w| {
            const n = w.rows();
            for (0..n) |r| {
                const masked = w.masks.len >= (r + 1) * words;
                const mode = selectMode(w.stream.sampling, masked);
                if (mode == .greedy_masked) {
                    p.has_mask = true;
                    p.any_work = true;
                }
                p.modes[total] = mode;
                total += 1;
            }
        }
        p.rows = @intCast(total);
        if (p.has_mask) {
            var row_idx: usize = 0;
            for (windows) |w| {
                const n = w.rows();
                for (0..n) |r| {
                    const row_mask: []const u32 = if (p.modes[row_idx] == .greedy_masked)
                        w.masks[r * words ..][0..words]
                    else
                        &.{};
                    stageMaskRow(mask_dst[row_idx * words ..][0..words], row_mask, words);
                    row_idx += 1;
                }
            }
        }
        return p;
    }
};

/// Applies GPU grammar bitmask and dispatches GPU argmax for greedy-masked rows into `sc.tokens`.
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
    const modes = plan.modes[0..plan.rows];
    const row_logits_bytes: usize = @as(usize, stride) * 4;
    var r: usize = 0;
    while (r < modes.len) {
        const mode = modes[r];
        var count: usize = 1;
        while (r + count < modes.len and modes[r + count] == mode) : (count += 1) {}
        if (mode == .greedy_masked) {
            const row_logits = sc.ref("logits").at(r * row_logits_bytes);
            const row_tokens = sc.ref("tokens").at(r * 4);
            k.argmaxF32(e, row_logits, row_tokens, @intCast(count), vocab, stride);
        }
        r += count;
    }
}

/// Encodes 1-row Metal grammar-mask + argmax at `row_idx`, writing the token to `tok_row_idx`.
pub fn encodeRowDraw(
    k: *const tree_k.Pipelines,
    sc: *const round.Scratch,
    e: mtl.ComputeEncoder,
    vocab: u32,
    row_idx: usize,
    tok_row_idx: usize,
) void {
    const stride = sc.logits_stride;
    const words: u32 = @intCast(maskWords(vocab));
    const row_logits_bytes: usize = @as(usize, stride) * 4;
    const row_logits = sc.ref("logits").at(row_idx * row_logits_bytes);
    const row_tokens = sc.ref("tokens").at(tok_row_idx * 4);
    k.grammarMaskF32(e, row_logits, sc.ref("grammar_bits").at(row_idx * @as(usize, words) * 4), .{
        .vocab = vocab,
        .stride = stride,
        .words = words,
        .rows = 1,
    });
    sync(e);
    k.argmaxF32(e, row_logits, row_tokens, 1, vocab, stride);
}

/// Stages `logits_f32` and `mask` at disjoint `round.draw_staging_row` and runs GPU grammar mask + argmax.
pub fn drawSingleGpu(
    m: *Metal,
    logits_f32: []const f32,
    mask: []const u32,
) !u32 {
    const vocab = m.model.c.vocab;
    const stride: usize = m.scratch.logits_stride;
    const staging: usize = round.draw_staging_row;
    const dst_logits = m.scratch.logits.slice(f32, (staging + 1) * stride)[staging * stride ..][0..vocab];
    @memcpy(dst_logits, logits_f32[0..vocab]);

    const words = maskWords(vocab);
    const dst_bits = m.scratch.grammar_bits.slice(u32, (staging + 1) * words)[staging * words ..][0..words];
    stageMaskRow(dst_bits, mask, words);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    m.queue.roundBegin("draw1");
    defer m.queue.roundEnd();
    const cb = m.queue.commandBufferUnretained();
    const enc = cb.compute(.concurrent);
    encodeRowDraw(&m.k.tree, &m.scratch, enc, vocab, staging, staging);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.MuseGlimmerGpuFailed;
    }
    return m.scratch.tokens.slice(u32, staging + 1)[staging];
}
