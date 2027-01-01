//! CUDA NADiffusionDecoder (3D Neighborhood Attention DiffVAE) for LTX-2.5.
const std = @import("std");
const cuda = @import("cuda");
const bf16 = @import("core").bf16_round;
const ckpt = @import("checkpoint.zig");
const rope = @import("rope.zig");
const sampler = @import("sampler.zig");
const ck = @import("cuda_kernels.zig");
const vae = @import("cuda_vae.zig");

const NaRopeDev = struct {
    ct: cuda.DeviceBuffer,
    st: cuda.DeviceBuffer,
    ch: cuda.DeviceBuffer,
    sh: cuda.DeviceBuffer,
    cw: cuda.DeviceBuffer,
    sw: cuda.DeviceBuffer,

    fn buildAxis(gpa: std.mem.Allocator, d: *const cuda.Driver, extent: usize, axis_dim: usize) !struct { c: cuda.DeviceBuffer, s: cuda.DeviceBuffer } {
        const pairs = axis_dim / 2;
        const c_host = try gpa.alloc(f32, extent * pairs);
        defer gpa.free(c_host);
        const s_host = try gpa.alloc(f32, extent * pairs);
        defer gpa.free(s_host);
        for (0..pairs) |p| {
            const exp_v = @as(f64, @floatFromInt(p * 2)) / @as(f64, @floatFromInt(axis_dim));
            const inv: f32 = @floatCast(1.0 / std.math.pow(f64, 10000.0, exp_v));
            for (0..extent) |pos| {
                const ang = @as(f32, @floatFromInt(pos)) * inv;
                c_host[pos * pairs + p] = @cos(ang);
                s_host[pos * pairs + p] = @sin(ang);
            }
        }
        var cb = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(c_host));
        errdefer cb.free();
        const sb = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(s_host));
        return .{ .c = cb, .s = sb };
    }

    fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, f: usize, h: usize, w: usize) !NaRopeDev {
        var rt = try buildAxis(gpa, d, f, 16);
        errdefer {
            rt.c.free();
            rt.s.free();
        }
        var rh = try buildAxis(gpa, d, h, 24);
        errdefer {
            rh.c.free();
            rh.s.free();
        }
        const rw = try buildAxis(gpa, d, w, 24);
        return .{ .ct = rt.c, .st = rt.s, .ch = rh.c, .sh = rh.s, .cw = rw.c, .sw = rw.s };
    }

    fn free(self: *NaRopeDev) void {
        self.sw.free();
        self.cw.free();
        self.sh.free();
        self.ch.free();
        self.st.free();
        self.ct.free();
    }
};

fn runNaAttnMlp(
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    pfx: []const u8,
    x: u64,
    y_norm: u64,
    rp: *const NaRopeDev,
    mod_p: ?u64,
    tbl_p: ?u64,
    f: usize,
    h: usize,
    w: usize,
    c: usize,
    kern: [3]usize,
) !void {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    const n_pix = f * h * w;
    const heads = c / 64;

    {
        var n1 = try vae.uploadBf16(d, tf, vae.fmtName(&b0, "{s}.norm1.weight", .{pfx}), &.{c});
        defer n1.free();
        if (mod_p) |mp| {
            const tp = tbl_p.?;
            try k.vaeRmsModBf16(stream, x, n1.ptr, mp, mp + c * 2, tp, tp + c * 2, y_norm, n_pix, c, 1e-6);
        } else {
            try k.g4RmsNorm(stream, x, n1.ptr, y_norm, n_pix, c, 1e-6);
        }
        var qkv_w = try vae.uploadBf16(d, tf, vae.fmtName(&b0, "{s}.attn.qkv.weight", .{pfx}), &.{ c * 3, c });
        defer qkv_w.free();
        var qkv_b = try vae.uploadBf16(d, tf, vae.fmtName(&b1, "{s}.attn.qkv.bias", .{pfx}), &.{c * 3});
        defer qkv_b.free();
        var qn = try vae.uploadBf16(d, tf, vae.fmtName(&b0, "{s}.attn.q_norm.weight", .{pfx}), &.{64});
        defer qn.free();
        var kn = try vae.uploadBf16(d, tf, vae.fmtName(&b1, "{s}.attn.k_norm.weight", .{pfx}), &.{64});
        defer kn.free();
        var pw = try vae.uploadBf16(d, tf, vae.fmtName(&b0, "{s}.attn.proj.weight", .{pfx}), &.{ c, c });
        defer pw.free();
        var pb = try vae.uploadBf16(d, tf, vae.fmtName(&b1, "{s}.attn.proj.bias", .{pfx}), &.{c});
        defer pb.free();

        var qkv = try cuda.DeviceBuffer.alloc(d, n_pix * c * 3 * 2);
        defer qkv.free();
        var qo = try cuda.DeviceBuffer.alloc(d, n_pix * c * 2);
        defer qo.free();
        var ko = try cuda.DeviceBuffer.alloc(d, n_pix * c * 2);
        defer ko.free();
        var vo = try cuda.DeviceBuffer.alloc(d, n_pix * c * 2);
        defer vo.free();
        var ao = try cuda.DeviceBuffer.alloc(d, n_pix * c * 2);
        defer ao.free();

        try k.linearBf16(stream, y_norm, qkv_w.ptr, qkv_b.ptr, qkv.ptr, n_pix, c * 3, c);
        try k.na3dQkvRope(stream, qkv.ptr, qkv.ptr + c * 2, qkv.ptr + c * 4, qn.ptr, kn.ptr, rp.ct.ptr, rp.st.ptr, rp.ch.ptr, rp.sh.ptr, rp.cw.ptr, rp.sw.ptr, qo.ptr, ko.ptr, vo.ptr, f, h, w, heads, c * 3, 1e-6);
        try k.na3dAttn(stream, qo.ptr, ko.ptr, vo.ptr, ao.ptr, f, h, w, heads, kern[0], kern[1], kern[2], false, 0.125);
        try k.linearBf16(stream, ao.ptr, pw.ptr, pb.ptr, y_norm, n_pix, c, c);
        try k.addBf16(stream, x, y_norm, x, n_pix * c);
        try stream.synchronize();
    }

    {
        var n2 = try vae.uploadBf16(d, tf, vae.fmtName(&b0, "{s}.norm2.weight", .{pfx}), &.{c});
        defer n2.free();
        if (mod_p) |mp| {
            const tp = tbl_p.?;
            try k.vaeRmsModBf16(stream, x, n2.ptr, mp + 3 * c * 2, mp + 4 * c * 2, tp + 3 * c * 2, tp + 4 * c * 2, y_norm, n_pix, c, 1e-6);
        } else {
            try k.g4RmsNorm(stream, x, n2.ptr, y_norm, n_pix, c, 1e-6);
        }
        const mlp_h = c * 4;
        var wg = try vae.uploadBf16(d, tf, vae.fmtName(&b0, "{s}.mlp.w_gate.weight", .{pfx}), &.{ mlp_h, c });
        defer wg.free();
        var wu = try vae.uploadBf16(d, tf, vae.fmtName(&b1, "{s}.mlp.w_up.weight", .{pfx}), &.{ mlp_h, c });
        defer wu.free();
        var wd = try vae.uploadBf16(d, tf, vae.fmtName(&b0, "{s}.mlp.w_down.weight", .{pfx}), &.{ c, mlp_h });
        defer wd.free();
        var gb = try cuda.DeviceBuffer.alloc(d, n_pix * mlp_h * 2);
        defer gb.free();
        var ub = try cuda.DeviceBuffer.alloc(d, n_pix * mlp_h * 2);
        defer ub.free();
        try k.linearBf16(stream, y_norm, wg.ptr, null, gb.ptr, n_pix, mlp_h, c);
        try k.linearBf16(stream, y_norm, wu.ptr, null, ub.ptr, n_pix, mlp_h, c);
        try k.swigluBf16(stream, gb.ptr, ub.ptr, gb.ptr, n_pix, mlp_h, mlp_h);
        try k.linearBf16(stream, gb.ptr, wd.ptr, null, y_norm, n_pix, c, mlp_h);
        try k.addBf16(stream, x, y_norm, x, n_pix * c);
        try stream.synchronize();
    }
}

/// Pads `[f_lat, h_lat, w_lat, 128]` to min NA tile `(3, 7, 7)` plus 2 trailing NATTEN border frames.
fn padLatentForDiffVae(gpa: std.mem.Allocator, z: []const f32, f_lat: usize, h_lat: usize, w_lat: usize) !struct {
    buf: []f32,
    pad_f: usize,
    work_h: usize,
    work_w: usize,
    h_before: usize,
    w_before: usize,
} {
    const work_f = @max(f_lat, 3);
    const work_h = @max(h_lat, 7);
    const work_w = @max(w_lat, 7);
    const h_before = (work_h - h_lat) / 2;
    const w_before = (work_w - w_lat) / 2;
    const pad_f = work_f + 2;
    const out = try gpa.alloc(f32, pad_f * work_h * work_w * 128);
    for (0..pad_f) |pf| {
        const sf = @min(pf, f_lat - 1);
        for (0..work_h) |ph| {
            const sh = if (ph < h_before) 0 else @min(ph - h_before, h_lat - 1);
            for (0..work_w) |pw| {
                const sw = if (pw < w_before) 0 else @min(pw - w_before, w_lat - 1);
                const src_off = ((sf * h_lat + sh) * w_lat + sw) * 128;
                const dst_off = ((pf * work_h + ph) * work_w + pw) * 128;
                @memcpy(out[dst_off..][0..128], z[src_off..][0..128]);
            }
        }
    }
    return .{ .buf = out, .pad_f = pad_f, .work_h = work_h, .work_w = work_w, .h_before = h_before, .w_before = w_before };
}

/// Generates planar `(1, 3, f, h*4, w*4)` N(0,1) noise matching PyTorch and patchifies to `[f, h, w, 48]` BF16.
fn buildSeededPatchNoise(gpa: std.mem.Allocator, seed: u64, f: usize, h: usize, w: usize) ![]u16 {
    const h_px = h * 4;
    const w_px = w * 4;
    const raw = try gpa.alloc(f32, 3 * f * h_px * w_px);
    defer gpa.free(raw);
    sampler.fillNormal(seed, raw);
    const pat = try gpa.alloc(u16, f * h * w * 48);
    const ch_stride = f * h_px * w_px;
    for (0..f) |fi| {
        for (0..h) |hi| {
            for (0..w) |wi| {
                const dst = ((fi * h + hi) * w + wi) * 48;
                for (0..3) |ci| {
                    const c_off = ci * ch_stride + fi * h_px * w_px;
                    for (0..4) |r_w| {
                        const xi = wi * 4 + r_w;
                        for (0..4) |q_h| {
                            const yi = hi * 4 + q_h;
                            pat[dst + (ci * 4 + r_w) * 4 + q_h] = bf16.bits(raw[c_off + yi * w_px + xi]);
                        }
                    }
                }
            }
        }
    }
    return pat;
}

/// Decodes video latent `[f_lat, h_lat, w_lat, 128]` F32 with NADiffusionDecoder (`ltx-2.5-video-vae-bf16`).
pub fn decodeDiffVideo(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    vae_path: []const u8,
    z_f32: []const f32,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    vae_seed: ?u64,
    capture_f32: bool,
) !vae.DecodedVideo {
    var tf = try ckpt.TensorFile.open(gpa, io, vae_path);
    defer tf.close(io);
    var mean = try vae.uploadStatsF32(gpa, d, &tf, "per_channel_statistics.mean-of-means", 128);
    defer mean.free();
    var std_d = try vae.uploadStatsF32(gpa, d, &tf, "per_channel_statistics.std-of-means", 128);
    defer std_d.free();

    const padded = try padLatentForDiffVae(gpa, z_f32, f_lat, h_lat, w_lat);
    defer gpa.free(padded.buf);
    const content_f = (f_lat - 1) * 8 + 1;

    var f = padded.pad_f;
    var h = padded.work_h;
    var w = padded.work_w;
    var c: usize = 2048;
    var x = try cuda.DeviceBuffer.alloc(d, f * h * w * c * 2);
    defer x.free();
    {
        var z_in = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(padded.buf));
        defer z_in.free();
        var z_bf = try cuda.DeviceBuffer.alloc(d, f * h * w * 128 * 2);
        defer z_bf.free();
        var w_in = try vae.uploadBf16(d, &tf, "decoder.conv_in.weight", &.{ 2048, 128 });
        defer w_in.free();
        var b_in = try vae.uploadBf16(d, &tf, "decoder.conv_in.bias", &.{2048});
        defer b_in.free();
        try k.unnorm5dF32ToBf16(stream, z_in.ptr, mean.ptr, std_d.ptr, z_bf.ptr, f * h * w, 128);
        try k.linearBf16(stream, z_bf.ptr, w_in.ptr, b_in.ptr, x.ptr, f * h * w, 2048, 128);
        try stream.synchronize();
    }

    const DetStage = struct { ch: usize, depth: usize, kern: [3]usize, up_out: usize, p1: usize, p2: usize, p3: usize, drop0: usize, next_ch: usize };
    const dets = [_]DetStage{
        .{ .ch = 2048, .depth = 4, .kern = .{ 3, 7, 7 }, .up_out = 4096, .p1 = 1, .p2 = 2, .p3 = 2, .drop0 = 0, .next_ch = 1024 },
        .{ .ch = 1024, .depth = 6, .kern = .{ 3, 7, 7 }, .up_out = 1024, .p1 = 2, .p2 = 1, .p3 = 1, .drop0 = 1, .next_ch = 512 },
        .{ .ch = 512, .depth = 4, .kern = .{ 3, 5, 5 }, .up_out = 4096, .p1 = 2, .p2 = 2, .p3 = 2, .drop0 = 1, .next_ch = 512 },
        .{ .ch = 512, .depth = 2, .kern = .{ 3, 5, 5 }, .up_out = 2048, .p1 = 2, .p2 = 2, .p3 = 2, .drop0 = 1, .next_ch = 256 },
    };

    var nb: [96]u8 = undefined;
    var nb2: [96]u8 = undefined;
    for (dets, 0..) |st, si| {
        {
            var rp = try NaRopeDev.init(gpa, d, f, h, w);
            defer rp.free();
            var y_norm = try cuda.DeviceBuffer.alloc(d, f * h * w * c * 2);
            defer y_norm.free();
            for (0..st.depth) |bi| {
                try runNaAttnMlp(d, stream, k, &tf, vae.fmtName(&nb, "decoder.det_stages.{d}.{d}", .{ si, bi }), x.ptr, y_norm.ptr, &rp, null, null, f, h, w, c, st.kern);
            }
        }
        const nf = f * st.p1 - st.drop0;
        const nh = h * st.p2;
        const nw = w * st.p3;
        var uw = try vae.uploadBf16(d, &tf, vae.fmtName(&nb, "decoder.upsamples.{d}.proj.weight", .{si}), &.{ st.up_out, c });
        defer uw.free();
        var ub = try vae.uploadBf16(d, &tf, vae.fmtName(&nb2, "decoder.upsamples.{d}.proj.bias", .{si}), &.{st.up_out});
        defer ub.free();
        var up_raw = try cuda.DeviceBuffer.alloc(d, f * h * w * st.up_out * 2);
        defer up_raw.free();
        try k.linearBf16(stream, x.ptr, uw.ptr, ub.ptr, up_raw.ptr, f * h * w, st.up_out, c);
        x.free();
        x = try cuda.DeviceBuffer.alloc(d, nf * nh * nw * st.next_ch * 2);
        try k.d2s3d(stream, up_raw.ptr, x.ptr, f, h, w, st.next_ch, st.p1, st.p2, st.p3, st.drop0);
        try stream.synchronize();
        f = nf;
        h = nh;
        w = nw;
        c = st.next_ch;
    }

    // Crop trailing 16-frame NATTEN ghost appendix before Stage 5, preserving at least stage5_kernel_t=11.
    const content_t = if (f > 16) f - 16 else 1;
    f = @min(f, @max(content_t, 11));

    const n_pix = f * h * w;
    var diff_x = try cuda.DeviceBuffer.alloc(d, n_pix * 256 * 2);
    defer diff_x.free();
    {
        var w_xt = try vae.uploadBf16(d, &tf, "decoder.conv_in_x_t.weight", &.{ 256, 48 });
        defer w_xt.free();
        var b_xt = try vae.uploadBf16(d, &tf, "decoder.conv_in_x_t.bias", &.{256});
        defer b_xt.free();
        if (vae_seed) |seed| {
            const pat = try buildSeededPatchNoise(gpa, seed, f, h, w);
            defer gpa.free(pat);
            var pat_dev = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(pat));
            defer pat_dev.free();
            try k.linearBf16(stream, pat_dev.ptr, w_xt.ptr, b_xt.ptr, diff_x.ptr, n_pix, 256, 48);
        } else {
            try diff_x.fill8(0, stream.handle);
            try k.addBiasBf16(stream, diff_x.ptr, b_xt.ptr, n_pix, 256);
        }
        try stream.synchronize();
    }

    var mod_dev = try cuda.DeviceBuffer.alloc(d, 7 * 256 * 2);
    defer mod_dev.free();
    {
        var sin_t: [256]u16 = undefined;
        rope.sinusoidalTimestep(1000.0, &sin_t);
        var s_dev = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&sin_t));
        defer s_dev.free();
        var h384 = try cuda.DeviceBuffer.alloc(d, 384 * 2);
        defer h384.free();
        var h384_b = try cuda.DeviceBuffer.alloc(d, 384 * 2);
        defer h384_b.free();
        var w0 = try vae.uploadBf16(d, &tf, "decoder.t_embedder.mlp.0.weight", &.{ 384, 256 });
        defer w0.free();
        var b0 = try vae.uploadBf16(d, &tf, "decoder.t_embedder.mlp.0.bias", &.{384});
        defer b0.free();
        var w2 = try vae.uploadBf16(d, &tf, "decoder.t_embedder.mlp.2.weight", &.{ 384, 384 });
        defer w2.free();
        var b2 = try vae.uploadBf16(d, &tf, "decoder.t_embedder.mlp.2.bias", &.{384});
        defer b2.free();
        var wa = try vae.uploadBf16(d, &tf, "decoder.shared_adaln.proj.weight", &.{ 1792, 384 });
        defer wa.free();
        var ba = try vae.uploadBf16(d, &tf, "decoder.shared_adaln.proj.bias", &.{1792});
        defer ba.free();
        try k.linearBf16(stream, s_dev.ptr, w0.ptr, b0.ptr, h384.ptr, 1, 384, 256);
        try k.ditSilu(stream, h384.ptr, 384);
        try k.linearBf16(stream, h384.ptr, w2.ptr, b2.ptr, h384_b.ptr, 1, 384, 384);
        try k.ditSilu(stream, h384_b.ptr, 384);
        try k.linearBf16(stream, h384_b.ptr, wa.ptr, ba.ptr, mod_dev.ptr, 1, 1792, 384);
        try stream.synchronize();
    }

    var rp5 = try NaRopeDev.init(gpa, d, f, h, w);
    defer rp5.free();
    var y5 = try cuda.DeviceBuffer.alloc(d, n_pix * 256 * 2);
    defer y5.free();
    for (0..8) |bi| {
        const pfx = vae.fmtName(&nb, "decoder.diff_blocks.{d}", .{bi});
        var cw = try vae.uploadBf16(d, &tf, vae.fmtName(&nb2, "{s}.context_proj.weight", .{pfx}), &.{ 256, 256 });
        defer cw.free();
        var cb = try vae.uploadBf16(d, &tf, vae.fmtName(&nb2, "{s}.context_proj.bias", .{pfx}), &.{256});
        defer cb.free();
        var tbl = try vae.uploadBf16(d, &tf, vae.fmtName(&nb2, "{s}.scale_shift_table", .{pfx}), &.{ 7, 256 });
        defer tbl.free();
        try k.linearBf16(stream, x.ptr, cw.ptr, cb.ptr, y5.ptr, n_pix, 256, 256);
        try k.addBf16(stream, diff_x.ptr, y5.ptr, diff_x.ptr, n_pix * 256);
        try runNaAttnMlp(d, stream, k, &tf, pfx, diff_x.ptr, y5.ptr, &rp5, mod_dev.ptr, tbl.ptr, f, h, w, 256, .{ 11, 11, 11 });
    }

    var no_w = try vae.uploadBf16(d, &tf, "decoder.norm_out.weight", &.{256});
    defer no_w.free();
    var co_w = try vae.uploadBf16(d, &tf, "decoder.conv_out.weight", &.{ 48, 256 });
    defer co_w.free();
    var co_b = try vae.uploadBf16(d, &tf, "decoder.conv_out.bias", &.{48});
    defer co_b.free();
    var patches = try cuda.DeviceBuffer.alloc(d, n_pix * 48 * 2);
    defer patches.free();
    try k.g4RmsNorm(stream, diff_x.ptr, no_w.ptr, y5.ptr, n_pix, 256, 1e-6);
    try k.linearBf16(stream, y5.ptr, co_w.ptr, co_b.ptr, patches.ptr, n_pix, 48, 256);
    try stream.synchronize();

    const ch_p = h_lat * 8;
    const cw_p = w_lat * 8;
    if (h == ch_p and w == cw_p) {
        return vae.finishUnpatchify(gpa, d, stream, k, patches.ptr, content_f, ch_p, cw_p, capture_f32);
    }
    const full_p = try gpa.alloc(u16, content_f * h * w * 48);
    defer gpa.free(full_p);
    try patches.download(0, std.mem.sliceAsBytes(full_p));
    const cropped = try gpa.alloc(u16, content_f * ch_p * cw_p * 48);
    defer gpa.free(cropped);
    const h0 = padded.h_before * 8;
    const w0 = padded.w_before * 8;
    for (0..content_f) |fi| {
        for (0..ch_p) |hi| {
            const src_off = ((fi * h + (h0 + hi)) * w + w0) * 48;
            const dst_off = (fi * ch_p + hi) * cw_p * 48;
            @memcpy(cropped[dst_off..][0 .. cw_p * 48], full_p[src_off..][0 .. cw_p * 48]);
        }
    }
    var crop_dev = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(cropped));
    defer crop_dev.free();
    return vae.finishUnpatchify(gpa, d, stream, k, crop_dev.ptr, content_f, ch_p, cw_p, capture_f32);
}
