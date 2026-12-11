//! Spatio-temporal 3D-RoPE video encoder: per-frame ViT, temporal blocks, norm, amax, projection.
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
    if (frames == 0 or out.len != spec.projection_dim) return error.InvalidBatch;
    const patches_per_frame = @as(usize, gh) * gw;
    const frame_pixels = patches_per_frame * spec.patchCols();
    if (pixels.len != @as(usize, frames) * frame_pixels) return error.InvalidVideoPixels;

    const mh = gh / spec.spatial_merge_size;
    const mw = gw / spec.spatial_merge_size;
    const merged_per_frame = @as(usize, mh) * mw;
    const total_rows = @as(usize, frames) * merged_per_frame;
    try s.ensure(spec, @max(patches_per_frame, total_rows), patches_per_frame, total_rows);

    for (0..frames) |t| {
        const slice = pixels[t * frame_pixels ..][0..frame_pixels];
        const dst_off = t * merged_per_frame * spec.vision_dim * 2;
        try vis.encodePatches(queue, k, w, spec, s, slice, gh, gw, s.clip, dst_off);
    }
    // Move packed clip tokens into s.resid for the 4 temporal attention blocks.
    @memcpy(s.resid.slice(u16, total_rows * spec.vision_dim), s.clip.slice(u16, total_rows * spec.vision_dim));

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);

    for (w.temporal_blocks) |blk| {
        k.layerNorm(e, s.resid, blk.norm1_w, blk.norm1_b, s.norm, total_rows, spec.vision_dim, spec.temporal_norm_eps);
        k.linearBias(e, blk.q, s.norm, s.q, total_rows);
        k.linearBias(e, blk.k, s.norm, s.k, total_rows);
        k.linearBias(e, blk.v, s.norm, s.v, total_rows);
        k.rope3d(e, s.q, total_rows, mh, mw, spec.temporal_heads, spec.temporal_rope_theta);
        k.rope3d(e, s.k, total_rows, mh, mw, spec.temporal_heads, spec.temporal_rope_theta);
        k.attn(e, false, s.q, s.k, s.v, s.attn, total_rows, spec.temporal_heads);
        k.linearBias(e, blk.o, s.attn, s.norm, total_rows);
        k.addResidual(e, s.resid, 0, s.norm, total_rows * spec.vision_dim);

        k.layerNorm(e, s.resid, blk.norm2_w, blk.norm2_b, s.norm, total_rows, spec.vision_dim, spec.temporal_norm_eps);
        k.linearBias(e, blk.c_fc, s.norm, s.gate, total_rows);
        k.geluExact(e, s.gate, total_rows * blk.c_fc.weight.n);
        k.linearBias(e, blk.c_proj, s.gate, s.norm, total_rows);
        k.addResidual(e, s.resid, 0, s.norm, total_rows * spec.vision_dim);
    }

    const pre_norm_out = if (w.temporal_norm_w) |nw| blk: {
        k.layerNorm(e, s.resid, nw, w.temporal_norm_b.?, s.norm, total_rows, spec.vision_dim, spec.temporal_norm_eps);
        k.rmsNorm(e, s.norm, 0, w.contrastive_pre_norm, s.resid, total_rows, spec.vision_dim, spec.vision_norm_eps);
        break :blk s.resid;
    } else blk: {
        k.rmsNorm(e, s.resid, 0, w.contrastive_pre_norm, s.norm, total_rows, spec.vision_dim, spec.vision_norm_eps);
        break :blk s.norm;
    };
    k.amaxPool(e, pre_norm_out, s.pool, total_rows, spec.vision_dim);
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
