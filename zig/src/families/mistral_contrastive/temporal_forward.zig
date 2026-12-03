//! Spatio-temporal 3D-RoPE video encoder: single-CB batched ViT, 4 temporal blocks, amax, proj.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kl = @import("kernels.zig");
const scr = @import("scratch.zig");
const vis = @import("vision_forward.zig");

pub fn runVideo(
    queue: mtl.Queue,
    k: *const kl.Kernels,
    w: *const wts.Weights,
    spec: *const cfg.Spec,
    s: *scr.Scratch,
    pixels: []const f32,
    frames: u32,
    gh: u32,
    gw: u32,
    out: []f32,
) !void {
    if (frames == 0 or gh == 0 or gw == 0 or gh % spec.spatial_merge_size != 0 or gw % spec.spatial_merge_size != 0)
        return error.InvalidVisionGrid;
    if (out.len != spec.projection_dim) return error.InvalidBatch;
    const total_patches = @as(usize, frames) * gh * gw;
    if (pixels.len != total_patches * spec.patchCols()) return error.InvalidVideoPixels;

    const mh = gh / spec.spatial_merge_size;
    const mw = gw / spec.spatial_merge_size;
    const total_rows = @as(usize, frames) * mh * mw;
    try s.ensure(spec, @max(total_patches, total_rows), total_patches);
    scr.uploadPixelsBf16(s.patches, pixels);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);

    vis.encodePatchesInto(k, e, w, spec, s, frames, gh, gw, s.resid, 0);
    e.barrier();

    for (w.temporal_blocks) |blk| {
        k.layerNorm(e, s.resid, blk.norm1_w, blk.norm1_b, s.norm, total_rows, spec.vision_dim, spec.temporal_norm_eps);
        e.barrier();
        k.gemm(e, blk.q.weight, s.norm, s.q, 0, total_rows);
        k.gemm(e, blk.k.weight, s.norm, s.k, 0, total_rows);
        k.gemm(e, blk.v.weight, s.norm, s.v, 0, total_rows);
        e.barrier();
        k.addBias(e, s.q, blk.q.bias, total_rows, blk.q.weight.n);
        k.addBias(e, s.k, blk.k.bias, total_rows, blk.k.weight.n);
        k.addBias(e, s.v, blk.v.bias, total_rows, blk.v.weight.n);
        e.barrier();
        k.rope3d(e, s.q, total_rows, mh, mw, spec.temporal_heads, spec.temporal_rope_theta);
        k.rope3d(e, s.k, total_rows, mh, mw, spec.temporal_heads, spec.temporal_rope_theta);
        e.barrier();
        k.attn(e, false, s.q, s.k, s.v, s.attn, total_rows, spec.temporal_heads);
        e.barrier();
        k.linearBias(e, blk.o, s.attn, s.norm, total_rows);
        e.barrier();
        k.addResidual(e, s.resid, 0, s.norm, total_rows * spec.vision_dim);
        e.barrier();

        k.layerNorm(e, s.resid, blk.norm2_w, blk.norm2_b, s.norm, total_rows, spec.vision_dim, spec.temporal_norm_eps);
        e.barrier();
        k.linearBias(e, blk.c_fc, s.norm, s.gate, total_rows);
        e.barrier();
        k.geluExact(e, s.gate, total_rows * blk.c_fc.weight.n);
        e.barrier();
        k.linearBias(e, blk.c_proj, s.gate, s.norm, total_rows);
        e.barrier();
        k.addResidual(e, s.resid, 0, s.norm, total_rows * spec.vision_dim);
        e.barrier();
    }

    const pre_norm_out = if (w.temporal_norm_w) |nw| blk: {
        k.layerNorm(e, s.resid, nw, w.temporal_norm_b.?, s.norm, total_rows, spec.vision_dim, spec.temporal_norm_eps);
        e.barrier();
        k.rmsNorm(e, s.norm, 0, w.contrastive_pre_norm, s.resid, total_rows, spec.vision_dim, spec.vision_norm_eps);
        break :blk s.resid;
    } else blk: {
        k.rmsNorm(e, s.resid, 0, w.contrastive_pre_norm, s.norm, total_rows, spec.vision_dim, spec.vision_norm_eps);
        break :blk s.norm;
    };
    e.barrier();
    k.amaxPool(e, pre_norm_out, s.pool, total_rows, spec.vision_dim);
    e.barrier();
    k.gemm(e, w.visual_proj, s.pool, s.proj, 0, 1);

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("mistral_contrastive temporal forward failed: {s}", .{why});
        return error.GpuFailed;
    }
    try scr.readNormalized(s.proj, out);
}
