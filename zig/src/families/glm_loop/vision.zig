//! GLM-5.4 (glm_loop_vision) native Metal vision transformer encoder and Glm5Next image preprocessor.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");

fn ceilDiv(a: u32, b: u32) usize {
    return @intCast((@as(u64, a) + b - 1) / b);
}

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7FFF + lsb)) >> 16);
}

fn encodeVisLinear(
    k: *const kn.Kernels,
    enc: mtl.ComputeEncoder,
    x: mtl.Buffer,
    w: wt.Ref,
    b: ?wt.Ref,
    y: mtl.Buffer,
    rows: u32,
    in_d: u32,
    out_d: u32,
) void {
    enc.setPipeline(k.vis_linear);
    enc.setBuffer(x, 0, 0);
    enc.setBuffer(w.buf, w.off, 1);
    if (b) |br| enc.setBuffer(br.buf, br.off, 2) else enc.setBuffer(x, 0, 2);
    enc.setBuffer(y, 0, 3);
    enc.setValue(kn.VisLinearArgs{ .rows = rows, .K = in_d, .N = out_d, .has_bias = @intFromBool(b != null) }, 4);
    enc.dispatchGroups(.{ .width = ceilDiv(out_d, 8), .height = ceilDiv(rows, 4), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
}

fn encodeVisAdd(k: *const kn.Kernels, enc: mtl.ComputeEncoder, dst: mtl.Buffer, src: mtl.Buffer, count: u32) void {
    enc.setPipeline(k.add_inplace);
    enc.setBuffer(dst, 0, 0);
    enc.setBuffer(src, 0, 1);
    enc.setValue(count, 2);
    enc.dispatchGroups(.{ .width = ceilDiv(count, 256), .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
}

/// Encode one image's patch pixels `[gh * gw, patch_width]` f32 into `[gh/merge * gw/merge, out_hidden]` bf16.
pub fn encodeImage(
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kn.Kernels,
    vw: *const wt.VisionW,
    pixels_f32: []const f32,
    gh: u32,
    gw: u32,
    out_buf: mtl.Buffer,
    out_off: usize,
) !u32 {
    const vc = vw.vc;
    const merge = vc.spatial_merge_size;
    if (gh == 0 or gw == 0 or (gh % merge) != 0 or (gw % merge) != 0) return error.InvalidVisionGrid;
    const patches: u32 = gh * gw;
    const pw: u32 = vc.patchWidth();
    if (pixels_f32.len != @as(usize, patches) * pw) return error.InvalidVisionPixels;

    const merged_tok: u32 = (gh / merge) * (gw / merge);
    const H = vc.hidden_size;
    const I = vc.intermediate_size;
    const OH = vc.out_hidden_size;
    const MI = vc.projection_intermediate_size;
    const hd = vc.headDim();
    const half_d = hd / 2;
    const opt = mtl.ResourceOptions.shared;

    // Upload pixel patches as BF16 and compute 2D vision RoPE cos/sin tables.
    const pix_buf = try device.buffer(@as(usize, patches) * pw * 2, opt);
    defer pix_buf.deinit();
    const pix_bf = pix_buf.slice(u16, @as(usize, patches) * pw);
    for (pixels_f32, 0..) |v, idx| pix_bf[idx] = f32ToBf16(v);

    const cos_buf = try device.buffer(@as(usize, patches) * half_d * 4, opt);
    defer cos_buf.deinit();
    const sin_buf = try device.buffer(@as(usize, patches) * half_d * 4, opt);
    defer sin_buf.deinit();
    const cos_s = cos_buf.slice(f32, @as(usize, patches) * half_d);
    const sin_s = sin_buf.slice(f32, @as(usize, patches) * half_d);

    var inv_freq: [32]f32 = @splat(0);
    const quarter_d = half_d / 2;
    for (0..quarter_d) |i| {
        const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(half_d));
        inv_freq[i] = @floatCast(1.0 / std.math.pow(f64, vc.rope_theta, exp));
    }
    // Patch order matches prepare_encoder_metadata: (gh/m, gw/m, m, m) -> (row, col)
    var p_idx: usize = 0;
    for (0..gh / merge) |bh| {
        for (0..gw / merge) |bw| {
            for (0..merge) |mh| {
                for (0..merge) |mw| {
                    const row_f: f32 = @floatFromInt(bh * merge + mh);
                    const col_f: f32 = @floatFromInt(bw * merge + mw);
                    for (0..quarter_d) |fi| {
                        const a0 = row_f * inv_freq[fi];
                        const a1 = col_f * inv_freq[fi];
                        cos_s[p_idx * half_d + fi] = @cos(a0);
                        sin_s[p_idx * half_d + fi] = @sin(a0);
                        cos_s[p_idx * half_d + quarter_d + fi] = @cos(a1);
                        sin_s[p_idx * half_d + quarter_d + fi] = @sin(a1);
                    }
                    p_idx += 1;
                }
            }
        }
    }

    // Scratch buffers for ViT + merger
    const x_buf = try device.buffer(@as(usize, patches) * H * 2, opt);
    defer x_buf.deinit();
    const xn_buf = try device.buffer(@as(usize, patches) * H * 2, opt);
    defer xn_buf.deinit();
    const qkv_buf = try device.buffer(@as(usize, patches) * 3 * H * 2, opt);
    defer qkv_buf.deinit();
    const q_buf = try device.buffer(@as(usize, patches) * H * 2, opt);
    defer q_buf.deinit();
    const k_buf = try device.buffer(@as(usize, patches) * H * 2, opt);
    defer k_buf.deinit();
    const v_buf = try device.buffer(@as(usize, patches) * H * 2, opt);
    defer v_buf.deinit();
    const ao_buf = try device.buffer(@as(usize, patches) * H * 2, opt);
    defer ao_buf.deinit();
    const g_buf = try device.buffer(@as(usize, patches) * I * 2, opt);
    defer g_buf.deinit();
    const u_buf = try device.buffer(@as(usize, patches) * I * 2, opt);
    defer u_buf.deinit();
    const a_buf = try device.buffer(@as(usize, patches) * I * 2, opt);
    defer a_buf.deinit();
    const re_buf = try device.buffer(@as(usize, patches) * H * 2, opt);
    defer re_buf.deinit();
    const ds_buf = try device.buffer(@as(usize, merged_tok) * OH * 2, opt);
    defer ds_buf.deinit();
    const mp_buf = try device.buffer(@as(usize, merged_tok) * OH * 2, opt);
    defer mp_buf.deinit();
    const mn_buf = try device.buffer(@as(usize, merged_tok) * OH * 2, opt);
    defer mn_buf.deinit();
    const mg_buf = try device.buffer(@as(usize, merged_tok) * MI * 2, opt);
    defer mg_buf.deinit();
    const mu_buf = try device.buffer(@as(usize, merged_tok) * MI * 2, opt);
    defer mu_buf.deinit();
    const ma_buf = try device.buffer(@as(usize, merged_tok) * MI * 2, opt);
    defer ma_buf.deinit();
    const mo_buf = try device.buffer(@as(usize, merged_tok) * OH * 2, opt);
    defer mo_buf.deinit();

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.serial);

    // 1) Patch embed
    encodeVisLinear(k, enc, pix_buf, vw.patch_w, vw.patch_b, x_buf, patches, pw, H);
    enc.barrier();

    // 2) ViT blocks
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    for (vw.blocks) |blk| {
        try k.encodeRms(enc, x_buf, blk.norm1, xn_buf, patches, H, vc.rms_norm_eps);
        enc.barrier();
        encodeVisLinear(k, enc, xn_buf, blk.qkv_w, blk.qkv_b, qkv_buf, patches, H, 3 * H);
        enc.barrier();

        enc.setPipeline(k.vis_qkv);
        enc.setBuffer(qkv_buf, 0, 0);
        enc.setBuffer(blk.q_norm.buf, blk.q_norm.off, 1);
        enc.setBuffer(blk.k_norm.buf, blk.k_norm.off, 2);
        enc.setBuffer(cos_buf, 0, 3);
        enc.setBuffer(sin_buf, 0, 4);
        enc.setBuffer(q_buf, 0, 5);
        enc.setBuffer(k_buf, 0, 6);
        enc.setBuffer(v_buf, 0, 7);
        enc.setValue(kn.VisQkvArgs{ .patches = patches, .heads = vc.num_heads, .head_dim = hd, .eps = vc.rms_norm_eps }, 8);
        enc.dispatchGroups(.{ .width = vc.num_heads, .height = patches, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(k.vis_attn);
        enc.setBuffer(q_buf, 0, 0);
        enc.setBuffer(k_buf, 0, 1);
        enc.setBuffer(v_buf, 0, 2);
        enc.setBuffer(ao_buf, 0, 3);
        enc.setValue(kn.VisAttnArgs{ .patches = patches, .heads = vc.num_heads, .head_dim = hd, .scale = scale }, 4);
        enc.dispatchGroups(.{ .width = vc.num_heads, .height = patches, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
        enc.barrier();

        encodeVisLinear(k, enc, ao_buf, blk.proj_w, blk.proj_b, xn_buf, patches, H, H);
        enc.barrier();
        encodeVisAdd(k, enc, x_buf, xn_buf, patches * H);
        enc.barrier();

        try k.encodeRms(enc, x_buf, blk.norm2, xn_buf, patches, H, vc.rms_norm_eps);
        enc.barrier();
        encodeVisLinear(k, enc, xn_buf, blk.gate_w, blk.gate_b, g_buf, patches, H, I);
        encodeVisLinear(k, enc, xn_buf, blk.up_w, blk.up_b, u_buf, patches, H, I);
        enc.barrier();
        try k.encodeSiluMul(enc, g_buf, u_buf, a_buf, patches, I);
        enc.barrier();
        encodeVisLinear(k, enc, a_buf, blk.down_w, blk.down_b, xn_buf, patches, I, H);
        enc.barrier();
        encodeVisAdd(k, enc, x_buf, xn_buf, patches * H);
        enc.barrier();
    }

    // 3) Post layernorm -> merge reorder -> Conv2d(k=merge, s=merge) downsample -> PatchMerger
    try k.encodeRms(enc, x_buf, vw.post_norm, xn_buf, patches, H, vc.rms_norm_eps);
    enc.barrier();

    const m2 = merge * merge;
    enc.setPipeline(k.vis_reorder);
    enc.setBuffer(xn_buf, 0, 0);
    enc.setBuffer(re_buf, 0, 1);
    enc.setValue([4]u32{ merged_tok, H, m2, 0 }, 2);
    enc.dispatchGroups(.{ .width = ceilDiv(H * m2, 256), .height = merged_tok, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    encodeVisLinear(k, enc, re_buf, vw.down_w, vw.down_b, ds_buf, merged_tok, H * m2, OH);
    enc.barrier();
    encodeVisLinear(k, enc, ds_buf, vw.merger_proj, null, mp_buf, merged_tok, OH, OH);
    enc.barrier();

    enc.setPipeline(k.vis_ln);
    enc.setBuffer(mp_buf, 0, 0);
    enc.setBuffer(vw.merger_norm_w.buf, vw.merger_norm_w.off, 1);
    enc.setBuffer(vw.merger_norm_b.buf, vw.merger_norm_b.off, 2);
    enc.setBuffer(mn_buf, 0, 3);
    enc.setValue(kn.VisNormArgs{ .rows = merged_tok, .D = OH, .eps = vc.rms_norm_eps, .apply_gelu = 1 }, 4);
    enc.dispatchGroups(.{ .width = merged_tok, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    encodeVisLinear(k, enc, mn_buf, vw.merger_gate, null, mg_buf, merged_tok, OH, MI);
    encodeVisLinear(k, enc, mn_buf, vw.merger_up, null, mu_buf, merged_tok, OH, MI);
    enc.barrier();
    try k.encodeSiluMul(enc, mg_buf, mu_buf, ma_buf, merged_tok, MI);
    enc.barrier();
    encodeVisLinear(k, enc, ma_buf, vw.merger_down, null, mo_buf, merged_tok, MI, OH);
    enc.end();

    const blit = cb.blit();
    blit.copy(mo_buf, 0, out_buf, out_off, @as(usize, merged_tok) * OH * 2);
    blit.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GlmLoopVisionGpuFailed;
    return merged_tok;
}

/// Compute target (height, width) divisible by patch * merge keeping tokens within [min_tok, max_tok].
pub fn smartResize(vc: cfg.VisionConfig, h: u32, w: u32, max_tok: u32) ![2]u32 {
    if (h == 0 or w == 0) return error.ImageTooSmall;
    const factor: u32 = vc.patch_size * vc.spatial_merge_size;
    const cap_tok: u32 = @min(max_tok, vc.max_image_tokens);
    if (cap_tok == 0) return error.ImageTokensExceeded;
    const min_px: f64 = @as(f64, @floatFromInt(vc.min_image_tokens)) * @as(f64, @floatFromInt(factor * factor));
    const max_px: f64 = @as(f64, @floatFromInt(cap_tok)) * @as(f64, @floatFromInt(factor * factor));

    var th: u32 = @max(factor, ((h + factor / 2) / factor) * factor);
    var tw: u32 = @max(factor, ((w + factor / 2) / factor) * factor);
    const cur_px: f64 = @as(f64, @floatFromInt(th)) * @as(f64, @floatFromInt(tw));
    if (cur_px > max_px) {
        const beta = @sqrt(@as(f64, @floatFromInt(h)) * @as(f64, @floatFromInt(w)) / max_px);
        th = @max(factor, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(h)) / beta / @as(f64, @floatFromInt(factor))))) * factor);
        tw = @max(factor, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(w)) / beta / @as(f64, @floatFromInt(factor))))) * factor);
    } else if (cur_px < min_px) {
        const beta = @sqrt(min_px / (@as(f64, @floatFromInt(h)) * @as(f64, @floatFromInt(w))));
        th = @max(factor, @as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(h)) * beta / @as(f64, @floatFromInt(factor))))) * factor);
        tw = @max(factor, @as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(w)) * beta / @as(f64, @floatFromInt(factor))))) * factor);
    }
    while ((th / factor) * (tw / factor) > cap_tok) {
        if (th >= tw and th > factor) th -= factor else if (tw > factor) tw -= factor else return error.ImageTokensExceeded;
    }
    return .{ th, tw };
}
