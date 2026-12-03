//! Causal text tower forward: packed batch embed, concurrent layers, first-EOS pool, projection.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kl = @import("kernels.zig");
const scr = @import("scratch.zig");

pub fn run(queue: mtl.Queue, k: *const kl.Kernels, w: *const wts.Weights, spec: *const cfg.Spec, s: *scr.Scratch, tokens: []const u32, out: []f32) !void {
    const ends = [_]u32{@intCast(tokens.len)};
    return runBatch(queue, k, w, spec, s, tokens, &ends, out);
}

pub fn runBatch(queue: mtl.Queue, k: *const kl.Kernels, w: *const wts.Weights, spec: *const cfg.Spec, s: *scr.Scratch, tokens: []const u32, ends: []const u32, out: []f32) !void {
    if (ends.len == 0 or ends.len > scr.max_proj_rows) return error.InvalidBatch;
    const total: usize = ends[ends.len - 1];
    if (total == 0 or total != tokens.len or out.len != ends.len * spec.projection_dim) return error.InvalidBatch;
    for (tokens) |id| if (id >= spec.text_vocab_size) return error.InvalidBatch;
    try s.ensure(spec, total, 0);
    @memcpy(s.ids.slice(u32, total), tokens);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);

    k.embedRows(e, w.text_embed, s.ids, s.resid, total, spec.text_dim);
    e.barrier();
    for (w.text_layers) |l| {
        scr.runTextBatchLayer(k, e, l, s, ends, spec.text_dim, spec.text_heads, spec.text_norm_eps, spec.text_rope_theta);
    }

    var start: usize = 0;
    for (ends, 0..) |end_u32, b| {
        const end: usize = end_u32;
        const eos_pos = try firstEosPos(tokens, start, end, spec.eos_token_id);
        k.rmsNormTo(
            e,
            s.resid,
            bf16RowByteOffset(eos_pos, spec.text_dim),
            w.text_norm,
            s.norm,
            bf16RowByteOffset(b, spec.text_dim),
            1,
            spec.text_dim,
            spec.text_norm_eps,
        );
        start = end;
    }
    e.barrier();
    k.gemm(e, w.text_proj, s.norm, s.proj, 0, ends.len);

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("mistral_contrastive text forward failed: {s}", .{why});
        return error.GpuFailed;
    }
    try scr.readNormalizedBatch(s.proj, ends.len, spec.projection_dim, out);
}

/// Return absolute index of the first EOS token in `tokens[start..end]`, or `end - 1` if absent.
pub fn firstEosPos(tokens: []const u32, start: usize, end: usize, eos_token_id: u32) error{InvalidBatch}!usize {
    if (end <= start or end > tokens.len) return error.InvalidBatch;
    for (tokens[start..end], start..) |id, idx| {
        if (id == eos_token_id) return idx;
    }
    return end - 1;
}

/// Byte offset of `row` in a tightly packed BF16 `[rows, width]` scratch tensor.
pub fn bf16RowByteOffset(row: usize, width: usize) usize {
    return row * width * @sizeOf(u16);
}

test "text_forward firstEosPos and bf16RowByteOffset match multi-item batch layout" {
    const t = std.testing;
    const toks = [_]u32{ 1, 10, 2, 1, 20, 30, 2, 1, 40, 50 };
    const ends = [_]u32{ 3, 7, 10 };
    const want_eos = [_]usize{ 2, 6, 9 };
    const want_in_off = [_]usize{ 2 * 1792 * 2, 6 * 1792 * 2, 9 * 1792 * 2 };
    const want_out_off = [_]usize{ 0, 1792 * 2, 2 * 1792 * 2 };
    var start: usize = 0;
    for (ends, 0..) |end_u32, b| {
        const end: usize = end_u32;
        const eos_pos = try firstEosPos(&toks, start, end, 2);
        try t.expectEqual(want_eos[b], eos_pos);
        try t.expectEqual(want_in_off[b], bf16RowByteOffset(eos_pos, 1792));
        try t.expectEqual(want_out_off[b], bf16RowByteOffset(b, 1792));
        start = end;
    }
    try t.expectEqual(@as(usize, 4), try firstEosPos(&[_]u32{ 1, 2, 3, 9, 2, 2 }, 3, 6, 2));
    try t.expectError(error.InvalidBatch, firstEosPos(&toks, 5, 5, 2));
    try t.expectError(error.InvalidBatch, firstEosPos(&toks, 8, 11, 2));
}
