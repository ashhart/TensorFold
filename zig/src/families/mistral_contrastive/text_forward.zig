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
        if (end <= start) return error.InvalidBatch;
        var eos_pos: usize = end - 1;
        for (tokens[start..end], start..) |id, idx| {
            if (id == spec.eos_token_id) {
                eos_pos = idx;
                break;
            }
        }
        k.rmsNormTo(e, s.resid, eos_pos * spec.text_dim * 2, w.text_norm, s.norm, b * spec.text_dim * 2, 1, spec.text_dim, spec.text_norm_eps);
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
