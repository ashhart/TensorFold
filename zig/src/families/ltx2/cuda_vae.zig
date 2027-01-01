//! CUDA SpatialUpsampler and ConvVideoDecoder for LTX-2.5 (re-exports DiffVAE from cuda_vae_diff.zig).
const std = @import("std");
const cuda = @import("cuda");
const bf16 = @import("core").bf16_round;
const cfg = @import("config.zig");
const ckpt = @import("checkpoint.zig");
const ck = @import("cuda_kernels.zig");

pub const decodeDiffVideo = @import("cuda_vae_diff.zig").decodeDiffVideo;

pub const VideoVaeMode = enum {
    auto,
    conv,
    diff,

    pub fn parse(raw: []const u8) !VideoVaeMode {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "conv")) return .conv;
        if (std.mem.eql(u8, raw, "diff")) return .diff;
        return error.InvalidVaeMode;
    }
};

/// Decoded RGB24 video frames (`[frames, height, width, 3]`) plus optional FP32 RGB for golden checks.
pub const DecodedVideo = struct {
    frames: usize,
    height: usize,
    width: usize,
    rgb_u8: []u8,
    rgb_f32: ?[]f32 = null,

    pub fn deinit(self: *DecodedVideo, a: std.mem.Allocator) void {
        a.free(self.rgb_u8);
        if (self.rgb_f32) |f| a.free(f);
        self.* = undefined;
    }
};

const col_cap_bytes: usize = 256 * (1 << 20);

pub fn fmtName(buf: []u8, comptime s: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, s, args) catch unreachable;
}

pub fn uploadBf16(d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, shape: []const usize) !cuda.DeviceBuffer {
    return cuda.DeviceBuffer.fromHost(d, (try tf.requireTensor(name, .bf16, shape)).bytes);
}

pub fn uploadStatsF32(gpa: std.mem.Allocator, d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, n: usize) !cuda.DeviceBuffer {
    const tv = try tf.requireTensor(name, .bf16, &.{n});
    const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, tv.bytes);
    const tmp = try gpa.alloc(f32, n);
    defer gpa.free(tmp);
    for (src, tmp) |bits, *o| o.* = bf16.value(bits);
    return cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(tmp));
}

/// Transposes BF16 Conv3d weight `[c_out, c_in, 3, 3, 3]` into GEMM layout `[c_out, 27 * c_in]`.
fn uploadConv3dW(gpa: std.mem.Allocator, d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, c_out: usize, c_in: usize) !cuda.DeviceBuffer {
    const tv = try tf.requireTensor(name, .bf16, &.{ c_out, c_in, 3, 3, 3 });
    const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, tv.bytes);
    const dst = try gpa.alloc(u16, c_out * 27 * c_in);
    defer gpa.free(dst);
    for (0..c_out) |co| {
        const dst_row = dst[co * 27 * c_in ..][0 .. 27 * c_in];
        for (0..c_in) |ci| {
            const sbase = (co * c_in + ci) * 27;
            for (0..27) |k_idx| dst_row[k_idx * c_in + ci] = src[sbase + k_idx];
        }
    }
    return cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(dst));
}

/// Transposes BF16 Conv2d weight `[c_out, c_in, 3, 3]` into GEMM layout `[c_out, 9 * c_in]`.
fn uploadConv2dW(gpa: std.mem.Allocator, d: *const cuda.Driver, tf: *const ckpt.TensorFile, name: []const u8, c_out: usize, c_in: usize) !cuda.DeviceBuffer {
    const tv = try tf.requireTensor(name, .bf16, &.{ c_out, c_in, 3, 3 });
    const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, tv.bytes);
    const dst = try gpa.alloc(u16, c_out * 9 * c_in);
    defer gpa.free(dst);
    for (0..c_out) |co| {
        const dst_row = dst[co * 9 * c_in ..][0 .. 9 * c_in];
        for (0..c_in) |ci| {
            const sbase = (co * c_in + ci) * 9;
            for (0..9) |k_idx| dst_row[k_idx * c_in + ci] = src[sbase + k_idx];
        }
    }
    return cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(dst));
}

fn runConv3dStriped(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    w_name: []const u8,
    b_name: []const u8,
    x: u64,
    y: u64,
    f: usize,
    h: usize,
    w_dim: usize,
    c_in: usize,
    c_out: usize,
    pad_mode: usize,
    col_buf: *cuda.DeviceBuffer,
) !void {
    var weight = try uploadConv3dW(gpa, d, tf, w_name, c_out, c_in);
    defer weight.free();
    var bias = try uploadBf16(d, tf, b_name, &.{c_out});
    defer bias.free();

    const frame_col = h * w_dim * 27 * c_in * 2;
    const f_strip = @max(@as(usize, 1), @min(f, col_cap_bytes / @max(frame_col, 1)));
    const need_col = f_strip * frame_col;
    if (col_buf.len < need_col) {
        col_buf.free();
        col_buf.* = try cuda.DeviceBuffer.alloc(d, need_col);
    }

    var f0: usize = 0;
    while (f0 < f) : (f0 += f_strip) {
        const fs = @min(f_strip, f - f0);
        try k.im2col3d(stream, x, col_buf.ptr, f, h, w_dim, c_in, f0, fs, pad_mode);
        const y_off = f0 * h * w_dim * c_out * 2;
        try k.linearBf16(stream, col_buf.ptr, weight.ptr, bias.ptr, y + y_off, fs * h * w_dim, c_out, 27 * c_in);
    }
    try stream.synchronize();
}

fn runUpsamplerResBlock(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    prefix: []const u8,
    x: u64,
    tmp_a: u64,
    tmp_b: u64,
    f: usize,
    h: usize,
    w_dim: usize,
    c: usize,
    col_buf: *cuda.DeviceBuffer,
) !void {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    const spatial = f * h * w_dim;
    try runConv3dStriped(gpa, d, stream, k, tf, fmtName(&b0, "{s}.conv1.weight", .{prefix}), fmtName(&b1, "{s}.conv1.bias", .{prefix}), x, tmp_a, f, h, w_dim, c, c, 0, col_buf);
    {
        var nw = try uploadBf16(d, tf, fmtName(&b0, "{s}.norm1.weight", .{prefix}), &.{c});
        defer nw.free();
        var nb = try uploadBf16(d, tf, fmtName(&b1, "{s}.norm1.bias", .{prefix}), &.{c});
        defer nb.free();
        try k.groupNormSilu(stream, tmp_a, nw.ptr, nb.ptr, tmp_b, 1, spatial, c, 32, 1e-5, true);
        try stream.synchronize();
    }
    try runConv3dStriped(gpa, d, stream, k, tf, fmtName(&b0, "{s}.conv2.weight", .{prefix}), fmtName(&b1, "{s}.conv2.bias", .{prefix}), tmp_b, tmp_a, f, h, w_dim, c, c, 0, col_buf);
    {
        var nw = try uploadBf16(d, tf, fmtName(&b0, "{s}.norm2.weight", .{prefix}), &.{c});
        defer nw.free();
        var nb = try uploadBf16(d, tf, fmtName(&b1, "{s}.norm2.bias", .{prefix}), &.{c});
        defer nb.free();
        try k.groupNormSilu(stream, tmp_a, nw.ptr, nb.ptr, tmp_b, 1, spatial, c, 32, 1e-5, false);
        try k.addSiluBf16(stream, tmp_b, x, x, spatial * c);
        try stream.synchronize();
    }
}

/// Runs the 2x Spatial Latent Upsampler (Phase 3): `[F, H, W, 128]` F32 -> `[F, 2H, 2W, 128]` F32.
pub fn upsampleSpatialLatent(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    upscaler_path: []const u8,
    vae_stats_path: []const u8,
    z_f32: []const f32,
    f: usize,
    h: usize,
    w_dim: usize,
) ![]f32 {
    var tf_stats = try ckpt.TensorFile.openPrefixes(gpa, io, vae_stats_path, &.{"per_channel_statistics."});
    defer tf_stats.close(io);
    var mean = try uploadStatsF32(gpa, d, &tf_stats, "per_channel_statistics.mean-of-means", 128);
    defer mean.free();
    var std_d = try uploadStatsF32(gpa, d, &tf_stats, "per_channel_statistics.std-of-means", 128);
    defer std_d.free();

    var tf = try ckpt.TensorFile.open(gpa, io, upscaler_path);
    defer tf.close(io);

    const n1 = f * h * w_dim;
    const h2 = h * 2;
    const w2 = w_dim * 2;
    const n2 = f * h2 * w2;
    const mid_c: usize = 1024;

    var col_buf = try cuda.DeviceBuffer.alloc(d, 0);
    defer col_buf.free();
    var x2 = try cuda.DeviceBuffer.alloc(d, n2 * mid_c * 2);
    defer x2.free();

    {
        var z_in = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(z_f32));
        defer z_in.free();
        var z_bf = try cuda.DeviceBuffer.alloc(d, n1 * 128 * 2);
        defer z_bf.free();
        try k.unnorm5dF32ToBf16(stream, z_in.ptr, mean.ptr, std_d.ptr, z_bf.ptr, n1, 128);

        var x1 = try cuda.DeviceBuffer.alloc(d, n1 * mid_c * 2);
        defer x1.free();
        var t_a = try cuda.DeviceBuffer.alloc(d, n1 * mid_c * 2);
        defer t_a.free();
        var t_b = try cuda.DeviceBuffer.alloc(d, n1 * mid_c * 2);
        defer t_b.free();

        try runConv3dStriped(gpa, d, stream, k, &tf, "initial_conv.weight", "initial_conv.bias", z_bf.ptr, t_a.ptr, f, h, w_dim, 128, mid_c, 0, &col_buf);
        {
            var nw = try uploadBf16(d, &tf, "initial_norm.weight", &.{mid_c});
            defer nw.free();
            var nb = try uploadBf16(d, &tf, "initial_norm.bias", &.{mid_c});
            defer nb.free();
            try k.groupNormSilu(stream, t_a.ptr, nw.ptr, nb.ptr, x1.ptr, 1, n1, mid_c, 32, 1e-5, true);
            try stream.synchronize();
        }
        var nb: [64]u8 = undefined;
        for (0..4) |bi| {
            try runUpsamplerResBlock(gpa, d, stream, k, &tf, fmtName(&nb, "res_blocks.{d}", .{bi}), x1.ptr, t_a.ptr, t_b.ptr, f, h, w_dim, mid_c, &col_buf);
        }

        // 2D spatial upsample conv (1024 -> 4096) + 2x pixel shuffle -> [F, 2H, 2W, 1024].
        var uw = try uploadConv2dW(gpa, d, &tf, "upsampler.0.weight", mid_c * 4, mid_c);
        defer uw.free();
        var ub = try uploadBf16(d, &tf, "upsampler.0.bias", &.{mid_c * 4});
        defer ub.free();
        const col2_bytes = n1 * 9 * mid_c * 2;
        if (col_buf.len < col2_bytes) {
            col_buf.free();
            col_buf = try cuda.DeviceBuffer.alloc(d, col2_bytes);
        }
        var up_raw = try cuda.DeviceBuffer.alloc(d, n1 * mid_c * 4 * 2);
        defer up_raw.free();
        try k.im2col2d(stream, x1.ptr, col_buf.ptr, f, h, w_dim, mid_c);
        try k.linearBf16(stream, col_buf.ptr, uw.ptr, ub.ptr, up_raw.ptr, n1, mid_c * 4, 9 * mid_c);
        try k.pixelShuffle2d(stream, up_raw.ptr, x2.ptr, f, h, w_dim, mid_c);
        try stream.synchronize();
    }

    var t2_a = try cuda.DeviceBuffer.alloc(d, n2 * mid_c * 2);
    defer t2_a.free();
    var t2_b = try cuda.DeviceBuffer.alloc(d, n2 * mid_c * 2);
    defer t2_b.free();
    var nb2: [64]u8 = undefined;
    for (0..4) |bi| {
        try runUpsamplerResBlock(gpa, d, stream, k, &tf, fmtName(&nb2, "post_upsample_res_blocks.{d}", .{bi}), x2.ptr, t2_a.ptr, t2_b.ptr, f, h2, w2, mid_c, &col_buf);
    }

    var out_bf = try cuda.DeviceBuffer.alloc(d, n2 * 128 * 2);
    defer out_bf.free();
    try runConv3dStriped(gpa, d, stream, k, &tf, "final_conv.weight", "final_conv.bias", x2.ptr, out_bf.ptr, f, h2, w2, mid_c, 128, 0, &col_buf);
    try k.norm5d(stream, out_bf.ptr, mean.ptr, std_d.ptr, out_bf.ptr, n2, 128);
    try stream.synchronize();

    const bf_host = try gpa.alloc(u16, n2 * 128);
    defer gpa.free(bf_host);
    try out_bf.download(0, std.mem.sliceAsBytes(bf_host));
    const out_f32 = try gpa.alloc(f32, n2 * 128);
    for (bf_host, out_f32) |bits, *o| o.* = bf16.value(bits);
    return out_f32;
}

fn runConvResBlock(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *ck.Kernels,
    tf: *const ckpt.TensorFile,
    up_idx: usize,
    res_idx: usize,
    x: u64,
    tmp_a: u64,
    tmp_b: u64,
    f: usize,
    h: usize,
    w_dim: usize,
    c: usize,
    col_buf: *cuda.DeviceBuffer,
) !void {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    const n_pix = f * h * w_dim;
    try k.pixelNormSilu(stream, x, tmp_a, n_pix, c, cfg.video_vae.conv_eps, true);
    try runConv3dStriped(gpa, d, stream, k, tf, fmtName(&b0, "decoder.up_blocks.{d}.res_blocks.{d}.conv1.conv.weight", .{ up_idx, res_idx }), fmtName(&b1, "decoder.up_blocks.{d}.res_blocks.{d}.conv1.conv.bias", .{ up_idx, res_idx }), tmp_a, tmp_b, f, h, w_dim, c, c, 1, col_buf);
    try k.pixelNormSilu(stream, tmp_b, tmp_a, n_pix, c, cfg.video_vae.conv_eps, true);
    try runConv3dStriped(gpa, d, stream, k, tf, fmtName(&b0, "decoder.up_blocks.{d}.res_blocks.{d}.conv2.conv.weight", .{ up_idx, res_idx }), fmtName(&b1, "decoder.up_blocks.{d}.res_blocks.{d}.conv2.conv.bias", .{ up_idx, res_idx }), tmp_a, tmp_b, f, h, w_dim, c, c, 1, col_buf);
    try k.addBf16(stream, x, tmp_b, x, n_pix * c);
    try stream.synchronize();
}

/// Decodes video latent `[f_lat, h_lat, w_lat, 128]` F32 with ConvVideoDecoder (`ltx-2.5-video-vae-conv-bf16`).
pub fn decodeConvVideo(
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
    capture_f32: bool,
) !DecodedVideo {
    var tf = try ckpt.TensorFile.open(gpa, io, vae_path);
    defer tf.close(io);
    var mean = try uploadStatsF32(gpa, d, &tf, "per_channel_statistics.mean-of-means", 128);
    defer mean.free();
    var std_d = try uploadStatsF32(gpa, d, &tf, "per_channel_statistics.std-of-means", 128);
    defer std_d.free();

    var col_buf = try cuda.DeviceBuffer.alloc(d, 0);
    defer col_buf.free();

    var f = f_lat;
    var h = h_lat;
    var w = w_lat;
    var c: usize = 1024;
    var x = try cuda.DeviceBuffer.alloc(d, f * h * w * c * 2);
    defer x.free();
    {
        var z_in = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(z_f32));
        defer z_in.free();
        var z_bf = try cuda.DeviceBuffer.alloc(d, f * h * w * 128 * 2);
        defer z_bf.free();
        try k.unnorm5dF32ToBf16(stream, z_in.ptr, mean.ptr, std_d.ptr, z_bf.ptr, f * h * w, 128);
        try runConv3dStriped(gpa, d, stream, k, &tf, "decoder.conv_in.conv.weight", "decoder.conv_in.conv.bias", z_bf.ptr, x.ptr, f, h, w, 128, c, 1, &col_buf);
    }

    const Stage = struct { up_res: usize, n_res: usize, up_d2s: ?usize, c_conv_out: usize, p1: usize, p2: usize, p3: usize, drop0: usize, next_c: usize };
    const stages = [_]Stage{
        .{ .up_res = 0, .n_res = 2, .up_d2s = 1, .c_conv_out = 4096, .p1 = 2, .p2 = 2, .p3 = 2, .drop0 = 1, .next_c = 512 },
        .{ .up_res = 2, .n_res = 2, .up_d2s = 3, .c_conv_out = 4096, .p1 = 2, .p2 = 2, .p3 = 2, .drop0 = 1, .next_c = 512 },
        .{ .up_res = 4, .n_res = 4, .up_d2s = 5, .c_conv_out = 512, .p1 = 2, .p2 = 1, .p3 = 1, .drop0 = 1, .next_c = 256 },
        .{ .up_res = 6, .n_res = 6, .up_d2s = 7, .c_conv_out = 512, .p1 = 1, .p2 = 2, .p3 = 2, .drop0 = 0, .next_c = 128 },
        .{ .up_res = 8, .n_res = 4, .up_d2s = null, .c_conv_out = 0, .p1 = 1, .p2 = 1, .p3 = 1, .drop0 = 0, .next_c = 128 },
    };

    var b0: [96]u8 = undefined;
    var b1: [96]u8 = undefined;
    for (stages) |st| {
        {
            var t_a = try cuda.DeviceBuffer.alloc(d, f * h * w * c * 2);
            defer t_a.free();
            var t_b = try cuda.DeviceBuffer.alloc(d, f * h * w * c * 2);
            defer t_b.free();
            for (0..st.n_res) |ri| {
                try runConvResBlock(gpa, d, stream, k, &tf, st.up_res, ri, x.ptr, t_a.ptr, t_b.ptr, f, h, w, c, &col_buf);
            }
        }
        if (st.up_d2s) |ui| {
            const nf = f * st.p1 - st.drop0;
            const nh = h * st.p2;
            const nw = w * st.p3;
            var conv_out = try cuda.DeviceBuffer.alloc(d, f * h * w * st.c_conv_out * 2);
            defer conv_out.free();
            try runConv3dStriped(gpa, d, stream, k, &tf, fmtName(&b0, "decoder.up_blocks.{d}.conv.conv.weight", .{ui}), fmtName(&b1, "decoder.up_blocks.{d}.conv.conv.bias", .{ui}), x.ptr, conv_out.ptr, f, h, w, c, st.c_conv_out, 1, &col_buf);
            x.free();
            x = try cuda.DeviceBuffer.alloc(d, nf * nh * nw * st.next_c * 2);
            try k.d2s3d(stream, conv_out.ptr, x.ptr, f, h, w, st.next_c, st.p1, st.p2, st.p3, st.drop0);
            try stream.synchronize();
            f = nf;
            h = nh;
            w = nw;
            c = st.next_c;
        }
    }

    const n_pix = f * h * w;
    var norm_out = try cuda.DeviceBuffer.alloc(d, n_pix * c * 2);
    defer norm_out.free();
    var patches = try cuda.DeviceBuffer.alloc(d, n_pix * 48 * 2);
    defer patches.free();
    try k.pixelNormSilu(stream, x.ptr, norm_out.ptr, n_pix, c, cfg.video_vae.conv_eps, true);
    try runConv3dStriped(gpa, d, stream, k, &tf, "decoder.conv_out.conv.weight", "decoder.conv_out.conv.bias", norm_out.ptr, patches.ptr, f, h, w, c, 48, 1, &col_buf);
    return finishUnpatchify(gpa, d, stream, k, patches.ptr, f, h, w, capture_f32);
}

pub fn finishUnpatchify(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *ck.Kernels, patches: u64, f: usize, h: usize, w: usize, capture_f32: bool) !DecodedVideo {
    const out_h = h * 4;
    const out_w = w * 4;
    const rgb_len = f * out_h * out_w * 3;
    var u8_dev = try cuda.DeviceBuffer.alloc(d, rgb_len);
    defer u8_dev.free();
    var f32_dev: ?cuda.DeviceBuffer = if (capture_f32) try cuda.DeviceBuffer.alloc(d, rgb_len * 4) else null;
    defer if (f32_dev) |*b| b.free();
    try k.unpatchifyRgb(stream, patches, u8_dev.ptr, if (f32_dev) |b| b.ptr else 0, f, h, w);
    try stream.synchronize();

    const rgb_u8 = try gpa.alloc(u8, rgb_len);
    errdefer gpa.free(rgb_u8);
    try u8_dev.download(0, rgb_u8);
    var rgb_f32: ?[]f32 = null;
    if (f32_dev) |b| {
        const out_f = try gpa.alloc(f32, rgb_len);
        errdefer gpa.free(out_f);
        try b.download(0, std.mem.sliceAsBytes(out_f));
        rgb_f32 = out_f;
    }
    return .{ .frames = f, .height = out_h, .width = out_w, .rgb_u8 = rgb_u8, .rgb_f32 = rgb_f32 };
}
