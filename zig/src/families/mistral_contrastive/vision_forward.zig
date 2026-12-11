//! Bidirectional 2D-RoPE vision tower: patch_conv, ln_pre, ViT blocks, 2x2 merge, amax, projection.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kl = @import("kernels.zig");
const scr = @import("scratch.zig");

pub fn encodePatches(
    queue: mtl.Queue,
    k: *const kl.Kernels,
    w: *const wts.Weights,
    spec: *const cfg.Spec,
    s: *scr.Scratch,
    pixels: []const f32,
    gh: u32,
    gw: u32,
    out_buf: mtl.Buffer,
    out_off: usize,
) !void {
    if (gh == 0 or gw == 0 or gh % spec.spatial_merge_size != 0 or gw % spec.spatial_merge_size != 0)
        return error.InvalidVisionGrid;
    const rows = @as(usize, gh) * gw;
    if (pixels.len != rows * spec.patchCols()) return error.InvalidVisionPixels;
    try s.ensure(spec, rows, rows, 0);
    scr.uploadPixelsBf16(s.patches, pixels);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);

    k.gemm(e, w.patch_conv, s.patches, s.resid, 0, rows);
    if (w.ln_pre) |ln| {
        k.rmsNorm(e, s.resid, 0, ln, s.norm, rows, spec.vision_dim, spec.vision_norm_eps);
        // Copy normalized patches back into resid after the command buffer finishes so layer 0 reads s.resid.
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("mistral_contrastive patch conv failed: {s}", .{why});
        return error.GpuFailed;
    }
    if (w.ln_pre != null) {
        @memcpy(s.resid.slice(u16, rows * spec.vision_dim), s.norm.slice(u16, rows * spec.vision_dim));
    }

    const cb2 = queue.commandBuffer();
    const e2 = cb2.compute(.serial);
    for (w.vision_layers) |l| {
        scr.runTransformerLayer(k, e2, l, s, rows, spec.vision_dim, spec.vision_heads, spec.vision_norm_eps, spec.vision_rope_theta, false, gw);
    }
    k.rmsNorm(e2, s.resid, 0, w.pre_mm_norm, s.norm, rows, spec.vision_dim, spec.vision_norm_eps);
    const mh = gh / spec.spatial_merge_size;
    const mw = gw / spec.spatial_merge_size;
    const merged_rows = @as(usize, mh) * mw;
    k.unfold2x2(e2, s.norm, s.unfold, mh, mw, spec.vision_dim);
    k.gemm(e2, w.merging_layer, s.unfold, out_buf, out_off, merged_rows);

    e2.end();
    cb2.commit();
    cb2.wait();
    if (cb2.failure()) |why| {
        std.log.err("mistral_contrastive vision forward failed: {s}", .{why});
        return error.GpuFailed;
    }
}

pub fn runImage(queue: mtl.Queue, k: *const kl.Kernels, w: *const wts.Weights, spec: *const cfg.Spec, s: *scr.Scratch, pixels: []const f32, gh: u32, gw: u32, out: []f32) !void {
    if (out.len != spec.projection_dim) return error.InvalidBatch;
    try encodePatches(queue, k, w, spec, s, pixels, gh, gw, s.resid, 0);
    const merged_rows = (@as(usize, gh) / spec.spatial_merge_size) * (@as(usize, gw) / spec.spatial_merge_size);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    k.rmsNorm(e, s.resid, 0, w.contrastive_pre_norm, s.norm, merged_rows, spec.vision_dim, spec.vision_norm_eps);
    k.amaxPool(e, s.norm, s.pool, merged_rows, spec.vision_dim);
    k.gemm(e, w.visual_proj, s.pool, s.proj, 0, 1);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("mistral_contrastive image head failed: {s}", .{why});
        return error.GpuFailed;
    }
    try scr.readNormalized(s.proj, out);
}
