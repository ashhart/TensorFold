//! Causal text tower forward: embed, layers, RMSNorm, first-EOS pool, projection, L2 norm.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kl = @import("kernels.zig");
const scr = @import("scratch.zig");

pub fn run(queue: mtl.Queue, k: *const kl.Kernels, w: *const wts.Weights, spec: *const cfg.Spec, s: *scr.Scratch, tokens: []const u32, out: []f32) !void {
    if (tokens.len == 0 or out.len != spec.projection_dim) return error.InvalidBatch;
    for (tokens) |id| if (id >= spec.text_vocab_size) return error.InvalidBatch;
    try s.ensure(spec, tokens.len, 0, 0);

    var eos_pos: usize = tokens.len - 1;
    for (tokens, 0..) |id, i| {
        if (id == spec.eos_token_id) {
            eos_pos = i;
            break;
        }
    }
    @memcpy(s.ids.slice(u32, tokens.len), tokens);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);

    k.embedRows(e, w.text_embed, s.ids, s.resid, tokens.len, spec.text_dim);
    for (w.text_layers) |l| {
        scr.runTransformerLayer(k, e, l, s, tokens.len, spec.text_dim, spec.text_heads, spec.text_norm_eps, spec.text_rope_theta, true, 0);
    }
    k.rmsNorm(e, s.resid, eos_pos * spec.text_dim * 2, w.text_norm, s.norm, 1, spec.text_dim, spec.text_norm_eps);
    k.gemm(e, w.text_proj, s.norm, s.proj, 0, 1);

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("mistral_contrastive text forward failed: {s}", .{why});
        return error.GpuFailed;
    }
    try scr.readNormalized(s.proj, out);
}
