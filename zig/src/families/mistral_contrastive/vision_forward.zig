//! Bidirectional 2D-RoPE vision tower: batched patch_conv, ln_pre, 24 ViT blocks, 2x2 merge, amax.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kl = @import("kernels.zig");
const scr = @import("scratch.zig");

/// Encode `frames` frames of `[gh, gw]` patches from `s.patches` into `out_buf` inside an open concurrent encoder.
pub fn encodePatchesInto(
    k: *const kl.Kernels,
    e: mtl.ComputeEncoder,
    w: *const wts.Weights,
    spec: *const cfg.Spec,
    s: *const scr.Scratch,
    frames: u32,
    gh: u32,
    gw: u32,
    out_buf: mtl.Buffer,
    out_off: usize,
) void {
    const frame_rows = @as(usize, gh) * gw;
    const rows = @as(usize, frames) * frame_rows;
    if (w.ln_pre) |ln| {
        k.gemm(e, w.patch_conv, s.patches, s.norm, 0, rows);
        e.barrier();
        k.rmsNorm(e, s.norm, 0, ln, s.resid, rows, spec.vision_dim, spec.vision_norm_eps);
    } else {
        k.gemm(e, w.patch_conv, s.patches, s.resid, 0, rows);
    }
    e.barrier();

    for (w.vision_layers) |l| {
        scr.runVisionLayer(k, e, l, s, frame_rows, frames, spec.vision_dim, spec.vision_heads, spec.vision_norm_eps, spec.vision_rope_theta, gw);
    }
    k.rmsNorm(e, s.resid, 0, w.pre_mm_norm, s.norm, rows, spec.vision_dim, spec.vision_norm_eps);
    e.barrier();

    const mh = gh / spec.spatial_merge_size;
    const mw = gw / spec.spatial_merge_size;
    const merged_rows = @as(usize, frames) * mh * mw;
    k.unfold2x2(e, s.norm, s.unfold, frames, mh, mw, spec.vision_dim);
    e.barrier();
    k.gemm(e, w.merging_layer, s.unfold, out_buf, out_off, merged_rows);
}

pub fn runImage(queue: mtl.Queue, k: *const kl.Kernels, w: *const wts.Weights, spec: *const cfg.Spec, s: *scr.Scratch, pixels: []const f32, gh: u32, gw: u32, out: []f32) !void {
    if (gh == 0 or gw == 0 or gh % spec.spatial_merge_size != 0 or gw % spec.spatial_merge_size != 0)
        return error.InvalidVisionGrid;
    if (out.len != spec.projection_dim) return error.InvalidBatch;
    const rows = @as(usize, gh) * gw;
    if (pixels.len != rows * spec.patchCols()) return error.InvalidVisionPixels;
    try s.ensure(spec, rows, rows);
    scr.uploadPixelsBf16(s.patches, pixels);

    const merged_rows = (@as(usize, gh) / spec.spatial_merge_size) * (@as(usize, gw) / spec.spatial_merge_size);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);

    encodePatchesInto(k, e, w, spec, s, 1, gh, gw, s.resid, 0);
    e.barrier();
    k.rmsNorm(e, s.resid, 0, w.contrastive_pre_norm, s.norm, merged_rows, spec.vision_dim, spec.vision_norm_eps);
    e.barrier();
    k.amaxPool(e, s.norm, s.pool, merged_rows, spec.vision_dim);
    e.barrier();
    k.gemm(e, w.visual_proj, s.pool, s.proj, 0, 1);

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("mistral_contrastive image forward failed: {s}", .{why});
        return error.GpuFailed;
    }
    try scr.readNormalized(s.proj, out);
}
