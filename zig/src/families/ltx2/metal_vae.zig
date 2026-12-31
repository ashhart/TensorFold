//! Metal SpatialUpsampler (x2) and ConvVideoDecoder for LTX-2.5 (channels-last [F, H, W, C]).
const std = @import("std");
const mtl = @import("metal");
const bf16 = @import("core").bf16_round;
const cfg = @import("config.zig");
const ckpt = @import("checkpoint.zig");
const mk = @import("metal_kernels.zig");
const Ref = mk.Ref;

pub const DecodedVideo = struct {
    frames: usize,
    height: usize,
    width: usize,
    rgb8: []u8,
    rgb_f32: ?[]f32,

    pub fn deinit(self: *DecodedVideo, a: std.mem.Allocator) void {
        a.free(self.rgb8);
        if (self.rgb_f32) |p| a.free(p);
        self.* = undefined;
    }
};

pub const PerChannelStats = struct {
    mean: mtl.Buffer,
    std_dev: mtl.Buffer,

    pub fn load(dev: mtl.Device, tf: *const ckpt.TensorFile, prefix: []const u8, count: usize) !PerChannelStats {
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        const m_name = std.fmt.bufPrint(&b0, "{s}per_channel_statistics.mean-of-means", .{prefix}) catch unreachable;
        const s_name = std.fmt.bufPrint(&b1, "{s}per_channel_statistics.std-of-means", .{prefix}) catch unreachable;
        const mv = try tf.requireTensor(m_name, .bf16, &.{count});
        const sv = try tf.requireTensor(s_name, .bf16, &.{count});
        const mb = try mk.allocBuf(dev, count * 4);
        errdefer mb.deinit();
        const sb = try mk.allocBuf(dev, count * 4);
        errdefer sb.deinit();
        const ms = (Ref{ .buf = mb }).slice(f32, count);
        const ss = (Ref{ .buf = sb }).slice(f32, count);
        const m_src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, mv.bytes));
        const s_src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, sv.bytes));
        for (0..count) |i| {
            ms[i] = bf16.value(m_src[i]);
            ss[i] = bf16.value(s_src[i]);
        }
        return .{ .mean = mb, .std_dev = sb };
    }

    pub fn deinit(self: *PerChannelStats) void {
        self.mean.deinit();
        self.std_dev.deinit();
        self.* = undefined;
    }
};

pub const ConvWeights = struct {
    w: mtl.Buffer,
    b: mtl.Buffer,
    c_out: usize,
    c_in: usize,
    k_total: usize,

    pub fn deinit(self: *ConvWeights) void {
        self.w.deinit();
        self.b.deinit();
        self.* = undefined;
    }
};

fn uploadBf16(dev: mtl.Device, raw: []const u8) !mtl.Buffer {
    const buf = try mk.allocBuf(dev, raw.len);
    @memcpy(buf.contents()[0..raw.len], raw);
    return buf;
}

/// Transposes PyTorch Conv3d/Conv2d `[C_out, C_in, K...]` BF16 weight to `[C_out, K_total * C_in]`.
pub fn loadTransposedConv(
    dev: mtl.Device,
    tf: *const ckpt.TensorFile,
    w_name: []const u8,
    b_name: []const u8,
    c_out: usize,
    c_in: usize,
    dims: []const usize,
) !ConvWeights {
    const wv = try tf.requireTensor(w_name, .bf16, dims);
    const bv = try tf.requireTensor(b_name, .bf16, &.{c_out});
    var k_total: usize = 1;
    for (dims[2..]) |d| k_total *= d;
    const w_buf = try mk.allocBuf(dev, c_out * k_total * c_in * 2);
    errdefer w_buf.deinit();
    const b_buf = try uploadBf16(dev, bv.bytes);
    errdefer b_buf.deinit();

    const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, wv.bytes));
    const dst = (Ref{ .buf = w_buf }).slice(u16, c_out * k_total * c_in);
    for (0..c_out) |co| {
        const d_row = dst[co * k_total * c_in ..][0 .. k_total * c_in];
        const s_co = src[co * c_in * k_total ..][0 .. c_in * k_total];
        for (0..c_in) |ci| {
            const s_ci = s_co[ci * k_total ..][0..k_total];
            for (0..k_total) |ki| {
                d_row[ki * c_in + ci] = s_ci[ki];
            }
        }
    }
    return .{ .w = w_buf, .b = b_buf, .c_out = c_out, .c_in = c_in, .k_total = k_total };
}

fn fmt(buf: []u8, comptime s: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, s, args) catch unreachable;
}

fn runConv3d(
    k: *const mk.Kernels,
    e: mtl.ComputeEncoder,
    src: Ref,
    col: Ref,
    col_elems: usize,
    dst: Ref,
    cw: *const ConvWeights,
    f: usize,
    h: usize,
    w: usize,
    pad_mode: u32,
) void {
    const P = extern struct { f_total: u32, f_start: u32, f_slice: u32, h: u32, w: u32, c_in: u32, pad_mode: u32 };
    const col_w = 27 * cw.c_in;
    const per_frame = h * w * col_w;
    const f_step = @min(f, @max(@as(usize, 1), col_elems / per_frame));
    var f0: usize = 0;
    while (f0 < f) {
        const fs = @min(f_step, f - f0);
        mk.Kernels.bind(e, k.vae("ltx2_im2col_3d"), &.{ src, col }, P{
            .f_total = @intCast(f),
            .f_start = @intCast(f0),
            .f_slice = @intCast(fs),
            .h = @intCast(h),
            .w = @intCast(w),
            .c_in = @intCast(cw.c_in),
            .pad_mode = pad_mode,
        });
        e.dispatchThreads(mtl.Size.of(col_w, w, fs * h), mtl.Size.of(@min(col_w, 256), 1, 1));
        const rows = fs * h * w;
        k.gemmBf16(
            e,
            col,
            .{ .buf = cw.w },
            .{ .buf = cw.b },
            dst.at(f0 * h * w * cw.c_out * 2),
            rows,
            cw.c_out,
            col_w,
        );
        f0 += fs;
    }
}

fn runConv2d(k: *const mk.Kernels, e: mtl.ComputeEncoder, src: Ref, col: Ref, dst: Ref, cw: *const ConvWeights, n: usize, h: usize, w: usize) void {
    const P = extern struct { n: u32, h: u32, w: u32, c_in: u32 };
    const col_w = 9 * cw.c_in;
    mk.Kernels.bind(e, k.vae("ltx2_im2col_2d"), &.{ src, col }, P{
        .n = @intCast(n),
        .h = @intCast(h),
        .w = @intCast(w),
        .c_in = @intCast(cw.c_in),
    });
    e.dispatchThreads(mtl.Size.of(col_w, w, n * h), mtl.Size.of(@min(col_w, 256), 1, 1));
    k.gemmBf16(e, col, .{ .buf = cw.w }, .{ .buf = cw.b }, dst, n * h * w, cw.c_out, col_w);
}

fn runGroupNorm(k: *const mk.Kernels, e: mtl.ComputeEncoder, x: Ref, w: mtl.Buffer, b: mtl.Buffer, y: Ref, spatial: usize, ch: usize, silu: bool) void {
    const P = extern struct { batch: u32, spatial: u32, channels: u32, groups: u32, eps: f32, apply_silu: u32 };
    mk.Kernels.bind(e, k.vae("ltx2_group_norm_silu"), &.{ x, .{ .buf = w }, .{ .buf = b }, y }, P{
        .batch = 1,
        .spatial = @intCast(spatial),
        .channels = @intCast(ch),
        .groups = 32,
        .eps = 1e-5,
        .apply_silu = @intFromBool(silu),
    });
    e.dispatchGroups(mtl.Size.of(32, 1, 1), mtl.Size.of(256, 1, 1));
}

fn runPixelNorm(k: *const mk.Kernels, e: mtl.ComputeEncoder, x: Ref, y: Ref, rows: usize, ch: usize, eps: f32, silu: bool) void {
    const P = extern struct { rows: u32, channels: u32, eps: f32, apply_silu: u32 };
    mk.Kernels.bind(e, k.vae("ltx2_pixel_norm_silu"), &.{ x, y }, P{
        .rows = @intCast(rows),
        .channels = @intCast(ch),
        .eps = eps,
        .apply_silu = @intFromBool(silu),
    });
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const UpResBlock = struct {
    conv1: ConvWeights,
    norm1_w: mtl.Buffer,
    norm1_b: mtl.Buffer,
    conv2: ConvWeights,
    norm2_w: mtl.Buffer,
    norm2_b: mtl.Buffer,

    fn deinit(self: *UpResBlock) void {
        self.conv1.deinit();
        self.norm1_w.deinit();
        self.norm1_b.deinit();
        self.conv2.deinit();
        self.norm2_w.deinit();
        self.norm2_b.deinit();
    }
};

/// 2x spatial latent upsampler matching LTX-2.5 `LatentUpsampler`.
pub const SpatialUpsampler = struct {
    stats: PerChannelStats,
    init_conv: ConvWeights,
    init_norm_w: mtl.Buffer,
    init_norm_b: mtl.Buffer,
    pre: [4]UpResBlock,
    up_conv: ConvWeights,
    post: [4]UpResBlock,
    final_conv: ConvWeights,

    pub fn load(a: std.mem.Allocator, io: std.Io, dev: mtl.Device, upsampler_path: []const u8, video_vae_path: []const u8) !SpatialUpsampler {
        var vtf = try ckpt.TensorFile.openPrefixes(a, io, video_vae_path, &.{"per_channel_statistics."});
        defer vtf.close(io);
        var stats = try PerChannelStats.load(dev, &vtf, "", 128);
        errdefer stats.deinit();

        var tf = try ckpt.TensorFile.open(a, io, upsampler_path);
        defer tf.close(io);
        var out: SpatialUpsampler = undefined;
        out.stats = stats;
        out.init_conv = try loadTransposedConv(dev, &tf, "initial_conv.weight", "initial_conv.bias", 1024, 128, &.{ 1024, 128, 3, 3, 3 });
        out.init_norm_w = try uploadBf16(dev, (try tf.requireTensor("initial_norm.weight", .bf16, &.{1024})).bytes);
        out.init_norm_b = try uploadBf16(dev, (try tf.requireTensor("initial_norm.bias", .bf16, &.{1024})).bytes);
        for (0..4) |i| out.pre[i] = try loadUpRes(dev, &tf, "res_blocks", i);
        out.up_conv = try loadTransposedConv(dev, &tf, "upsampler.0.weight", "upsampler.0.bias", 4096, 1024, &.{ 4096, 1024, 3, 3 });
        for (0..4) |i| out.post[i] = try loadUpRes(dev, &tf, "post_upsample_res_blocks", i);
        out.final_conv = try loadTransposedConv(dev, &tf, "final_conv.weight", "final_conv.bias", 128, 1024, &.{ 128, 1024, 3, 3, 3 });
        return out;
    }

    pub fn deinit(self: *SpatialUpsampler) void {
        self.stats.deinit();
        self.init_conv.deinit();
        self.init_norm_w.deinit();
        self.init_norm_b.deinit();
        for (&self.pre) |*r| r.deinit();
        self.up_conv.deinit();
        for (&self.post) |*r| r.deinit();
        self.final_conv.deinit();
        self.* = undefined;
    }

    /// Upsamples `[F, H, W, 128]` (F32 if `input_f32`, else BF16) -> BF16 `[F, 2H, 2W, 128]`.
    pub fn run(self: *const SpatialUpsampler, dev: mtl.Device, q: mtl.Queue, k: *const mk.Kernels, src: Ref, f: usize, h: usize, w: usize, input_f32: bool) !mtl.Buffer {
        const h2 = h * 2;
        const w2 = w * 2;
        const spatial2 = f * h2 * w2;
        const unnorm = try mk.allocBuf(dev, f * h * w * 128 * 2);
        defer unnorm.deinit();
        const a_buf = try mk.allocBuf(dev, spatial2 * 1024 * 2);
        defer a_buf.deinit();
        const b_buf = try mk.allocBuf(dev, spatial2 * 1024 * 2);
        defer b_buf.deinit();
        const c_buf = try mk.allocBuf(dev, spatial2 * 1024 * 2);
        defer c_buf.deinit();
        const up_raw = try mk.allocBuf(dev, f * h * w * 4096 * 2);
        defer up_raw.deinit();
        const col_elems = @max(h2 * w2 * 27 * 1024, f * h * w * 9 * 1024);
        const col = try mk.allocBuf(dev, col_elems * 2);
        defer col.deinit();
        const out_buf = try mk.allocBuf(dev, spatial2 * 128 * 2);
        errdefer out_buf.deinit();

        const cb = q.commandBuffer();
        const e = cb.compute(.serial);
        const NP = extern struct { spatial: u32, channels: u32 };
        const unnorm_p = if (input_f32) k.vae("ltx2_unnorm_5d_f32_to_bf16") else k.vae("ltx2_unnorm_5d");
        mk.Kernels.bind(e, unnorm_p, &.{ src, .{ .buf = self.stats.mean }, .{ .buf = self.stats.std_dev }, .{ .buf = unnorm } }, NP{ .spatial = @intCast(f * h * w), .channels = 128 });
        e.dispatchThreads(mtl.Size.of(128, f * h * w, 1), mtl.Size.of(128, 1, 1));

        runConv3d(k, e, .{ .buf = unnorm }, .{ .buf = col }, col_elems, .{ .buf = a_buf }, &self.init_conv, f, h, w, 0);
        runGroupNorm(k, e, .{ .buf = a_buf }, self.init_norm_w, self.init_norm_b, .{ .buf = a_buf }, f * h * w, 1024, true);
        for (&self.pre) |*rb| runUpResBlock(k, e, rb, .{ .buf = a_buf }, .{ .buf = b_buf }, .{ .buf = c_buf }, .{ .buf = col }, col_elems, f, h, w);

        runConv2d(k, e, .{ .buf = a_buf }, .{ .buf = col }, .{ .buf = up_raw }, &self.up_conv, f, h, w);
        const PS = extern struct { f: u32, h_in: u32, w_in: u32, c_out: u32 };
        mk.Kernels.bind(e, k.vae("ltx2_pixel_shuffle_2d"), &.{ .{ .buf = up_raw }, .{ .buf = a_buf } }, PS{ .f = @intCast(f), .h_in = @intCast(h), .w_in = @intCast(w), .c_out = 1024 });
        e.dispatchThreads(mtl.Size.of(1024, w2, f * h2), mtl.Size.of(256, 1, 1));

        for (&self.post) |*rb| runUpResBlock(k, e, rb, .{ .buf = a_buf }, .{ .buf = b_buf }, .{ .buf = c_buf }, .{ .buf = col }, col_elems, f, h2, w2);
        runConv3d(k, e, .{ .buf = a_buf }, .{ .buf = col }, col_elems, .{ .buf = b_buf }, &self.final_conv, f, h2, w2, 0);
        mk.Kernels.bind(e, k.vae("ltx2_norm_5d"), &.{ .{ .buf = b_buf }, .{ .buf = self.stats.mean }, .{ .buf = self.stats.std_dev }, .{ .buf = out_buf } }, NP{ .spatial = @intCast(spatial2), .channels = 128 });
        e.dispatchThreads(mtl.Size.of(128, spatial2, 1), mtl.Size.of(128, 1, 1));
        e.end();
        try mk.commitAndWait(cb);
        return out_buf;
    }
};

fn loadUpRes(dev: mtl.Device, tf: *const ckpt.TensorFile, pfx: []const u8, i: usize) !UpResBlock {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    const c1 = try loadTransposedConv(dev, tf, fmt(&b0, "{s}.{d}.conv1.weight", .{ pfx, i }), fmt(&b1, "{s}.{d}.conv1.bias", .{ pfx, i }), 1024, 1024, &.{ 1024, 1024, 3, 3, 3 });
    const n1w = try uploadBf16(dev, (try tf.requireTensor(fmt(&b0, "{s}.{d}.norm1.weight", .{ pfx, i }), .bf16, &.{1024})).bytes);
    const n1b = try uploadBf16(dev, (try tf.requireTensor(fmt(&b0, "{s}.{d}.norm1.bias", .{ pfx, i }), .bf16, &.{1024})).bytes);
    const c2 = try loadTransposedConv(dev, tf, fmt(&b0, "{s}.{d}.conv2.weight", .{ pfx, i }), fmt(&b1, "{s}.{d}.conv2.bias", .{ pfx, i }), 1024, 1024, &.{ 1024, 1024, 3, 3, 3 });
    const n2w = try uploadBf16(dev, (try tf.requireTensor(fmt(&b0, "{s}.{d}.norm2.weight", .{ pfx, i }), .bf16, &.{1024})).bytes);
    const n2b = try uploadBf16(dev, (try tf.requireTensor(fmt(&b0, "{s}.{d}.norm2.bias", .{ pfx, i }), .bf16, &.{1024})).bytes);
    return .{ .conv1 = c1, .norm1_w = n1w, .norm1_b = n1b, .conv2 = c2, .norm2_w = n2w, .norm2_b = n2b };
}

fn runUpResBlock(k: *const mk.Kernels, e: mtl.ComputeEncoder, rb: *const UpResBlock, x: Ref, t0: Ref, t1: Ref, col: Ref, col_elems: usize, f: usize, h: usize, w: usize) void {
    const sp = f * h * w;
    runConv3d(k, e, x, col, col_elems, t0, &rb.conv1, f, h, w, 0);
    runGroupNorm(k, e, t0, rb.norm1_w, rb.norm1_b, t0, sp, 1024, true);
    runConv3d(k, e, t0, col, col_elems, t1, &rb.conv2, f, h, w, 0);
    runGroupNorm(k, e, t1, rb.norm2_w, rb.norm2_b, t1, sp, 1024, false);
    k.addSiluBf16(e, t1, x, x, sp * 1024);
}

const ConvResBlock = struct {
    conv1: ConvWeights,
    conv2: ConvWeights,

    fn deinit(self: *ConvResBlock) void {
        self.conv1.deinit();
        self.conv2.deinit();
    }
};

const UpStageSpec = struct {
    up_idx: usize,
    c: usize,
    n_res: usize,
    d2s_idx: ?usize,
    d2s_out_conv: usize,
    p1: u32,
    p2: u32,
    p3: u32,
};

const conv_specs = [_]UpStageSpec{
    .{ .up_idx = 0, .c = 1024, .n_res = 2, .d2s_idx = 1, .d2s_out_conv = 4096, .p1 = 2, .p2 = 2, .p3 = 2 },
    .{ .up_idx = 2, .c = 512, .n_res = 2, .d2s_idx = 3, .d2s_out_conv = 4096, .p1 = 2, .p2 = 2, .p3 = 2 },
    .{ .up_idx = 4, .c = 512, .n_res = 4, .d2s_idx = 5, .d2s_out_conv = 512, .p1 = 2, .p2 = 1, .p3 = 1 },
    .{ .up_idx = 6, .c = 256, .n_res = 6, .d2s_idx = 7, .d2s_out_conv = 512, .p1 = 1, .p2 = 2, .p3 = 2 },
    .{ .up_idx = 8, .c = 128, .n_res = 4, .d2s_idx = null, .d2s_out_conv = 0, .p1 = 1, .p2 = 1, .p3 = 1 },
};

/// Convolutional 3D video VAE decoder (`ltx-2.5-video-vae-conv-bf16.safetensors`).
pub const ConvVideoDecoder = struct {
    stats: PerChannelStats,
    conv_in: ConvWeights,
    res_blocks: [18]ConvResBlock,
    d2s_convs: [4]ConvWeights,
    conv_out: ConvWeights,

    pub fn load(a: std.mem.Allocator, io: std.Io, dev: mtl.Device, path: []const u8) !ConvVideoDecoder {
        var tf = try ckpt.TensorFile.open(a, io, path);
        defer tf.close(io);
        var out: ConvVideoDecoder = undefined;
        out.stats = try PerChannelStats.load(dev, &tf, "", 128);
        out.conv_in = try loadTransposedConv(dev, &tf, "decoder.conv_in.conv.weight", "decoder.conv_in.conv.bias", 1024, 128, &.{ 1024, 128, 3, 3, 3 });
        var rb_i: usize = 0;
        var d2s_i: usize = 0;
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        for (conv_specs) |sp| {
            for (0..sp.n_res) |r| {
                out.res_blocks[rb_i] = .{
                    .conv1 = try loadTransposedConv(dev, &tf, fmt(&b0, "decoder.up_blocks.{d}.res_blocks.{d}.conv1.conv.weight", .{ sp.up_idx, r }), fmt(&b1, "decoder.up_blocks.{d}.res_blocks.{d}.conv1.conv.bias", .{ sp.up_idx, r }), sp.c, sp.c, &.{ sp.c, sp.c, 3, 3, 3 }),
                    .conv2 = try loadTransposedConv(dev, &tf, fmt(&b0, "decoder.up_blocks.{d}.res_blocks.{d}.conv2.conv.weight", .{ sp.up_idx, r }), fmt(&b1, "decoder.up_blocks.{d}.res_blocks.{d}.conv2.conv.bias", .{ sp.up_idx, r }), sp.c, sp.c, &.{ sp.c, sp.c, 3, 3, 3 }),
                };
                rb_i += 1;
            }
            if (sp.d2s_idx) |di| {
                out.d2s_convs[d2s_i] = try loadTransposedConv(dev, &tf, fmt(&b0, "decoder.up_blocks.{d}.conv.conv.weight", .{di}), fmt(&b1, "decoder.up_blocks.{d}.conv.conv.bias", .{di}), sp.d2s_out_conv, sp.c, &.{ sp.d2s_out_conv, sp.c, 3, 3, 3 });
                d2s_i += 1;
            }
        }
        out.conv_out = try loadTransposedConv(dev, &tf, "decoder.conv_out.conv.weight", "decoder.conv_out.conv.bias", 48, 128, &.{ 48, 128, 3, 3, 3 });
        return out;
    }

    pub fn deinit(self: *ConvVideoDecoder) void {
        self.stats.deinit();
        self.conv_in.deinit();
        for (&self.res_blocks) |*rb| rb.deinit();
        for (&self.d2s_convs) |*c| c.deinit();
        self.conv_out.deinit();
        self.* = undefined;
    }

    /// Decodes `[f_lat, h_lat, w_lat, 128]` latent into RGB8 (and optional F32 `[-1, 1]`).
    pub fn decode(
        self: *const ConvVideoDecoder,
        a: std.mem.Allocator,
        dev: mtl.Device,
        q: mtl.Queue,
        k: *const mk.Kernels,
        latent: Ref,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        input_f32: bool,
        want_f32: bool,
    ) !DecodedVideo {
        const f_out = (f_lat - 1) * 8 + 1;
        const h_patch = h_lat * 8;
        const w_patch = w_lat * 8;
        const h_px = h_patch * 4;
        const w_px = w_patch * 4;

        var max_act: usize = f_lat * h_lat * w_lat * 1024;
        var max_col: usize = h_lat * w_lat * 27 * 1024;
        {
            var tf = f_lat;
            var th = h_lat;
            var tw = w_lat;
            for (conv_specs) |sp| {
                max_act = @max(max_act, tf * th * tw * sp.c);
                max_col = @max(max_col, th * tw * 27 * sp.c);
                if (sp.d2s_idx != null) {
                    max_act = @max(max_act, tf * th * tw * sp.d2s_out_conv);
                    tf = tf * sp.p1 - @as(usize, if (sp.p1 == 2) 1 else 0);
                    th *= sp.p2;
                    tw *= sp.p3;
                }
            }
        }
        const act_a = try mk.allocBuf(dev, max_act * 2);
        defer act_a.deinit();
        const act_b = try mk.allocBuf(dev, max_act * 2);
        defer act_b.deinit();
        const act_c = try mk.allocBuf(dev, max_act * 2);
        defer act_c.deinit();
        const col_elems = max_col;
        const col = try mk.allocBuf(dev, col_elems * 2);
        defer col.deinit();
        const unnorm = try mk.allocBuf(dev, f_lat * h_lat * w_lat * 128 * 2);
        defer unnorm.deinit();
        const px_count = f_out * h_px * w_px * 3;
        const rgb8_buf = try mk.allocBuf(dev, px_count);
        defer rgb8_buf.deinit();
        const f32_buf = if (want_f32) try mk.allocBuf(dev, px_count * 4) else null;
        defer if (f32_buf) |b| b.deinit();

        const cb = q.commandBuffer();
        const e = cb.compute(.serial);
        const NP = extern struct { spatial: u32, channels: u32 };
        const unnorm_p = if (input_f32) k.vae("ltx2_unnorm_5d_f32_to_bf16") else k.vae("ltx2_unnorm_5d");
        mk.Kernels.bind(e, unnorm_p, &.{ latent, .{ .buf = self.stats.mean }, .{ .buf = self.stats.std_dev }, .{ .buf = unnorm } }, NP{ .spatial = @intCast(f_lat * h_lat * w_lat), .channels = 128 });
        e.dispatchThreads(mtl.Size.of(128, f_lat * h_lat * w_lat, 1), mtl.Size.of(128, 1, 1));
        runConv3d(k, e, .{ .buf = unnorm }, .{ .buf = col }, col_elems, .{ .buf = act_a }, &self.conv_in, f_lat, h_lat, w_lat, 1);

        var cur_f = f_lat;
        var cur_h = h_lat;
        var cur_w = w_lat;
        var rb_i: usize = 0;
        var d2s_i: usize = 0;
        for (conv_specs) |sp| {
            const rows = cur_f * cur_h * cur_w;
            for (0..sp.n_res) |_| {
                const rb = &self.res_blocks[rb_i];
                rb_i += 1;
                runPixelNorm(k, e, .{ .buf = act_a }, .{ .buf = act_b }, rows, sp.c, cfg.video_vae.conv_eps, true);
                runConv3d(k, e, .{ .buf = act_b }, .{ .buf = col }, col_elems, .{ .buf = act_c }, &rb.conv1, cur_f, cur_h, cur_w, 1);
                runPixelNorm(k, e, .{ .buf = act_c }, .{ .buf = act_c }, rows, sp.c, cfg.video_vae.conv_eps, true);
                runConv3d(k, e, .{ .buf = act_c }, .{ .buf = col }, col_elems, .{ .buf = act_b }, &rb.conv2, cur_f, cur_h, cur_w, 1);
                k.addBf16(e, .{ .buf = act_a }, .{ .buf = act_b }, .{ .buf = act_a }, rows * sp.c);
            }
            if (sp.d2s_idx != null) {
                const cw = &self.d2s_convs[d2s_i];
                d2s_i += 1;
                runConv3d(k, e, .{ .buf = act_a }, .{ .buf = col }, col_elems, .{ .buf = act_b }, cw, cur_f, cur_h, cur_w, 1);
                const c_out = sp.d2s_out_conv / (sp.p1 * sp.p2 * sp.p3);
                const drop0: u32 = if (sp.p1 == 2) 1 else 0;
                const next_f = cur_f * sp.p1 - drop0;
                const next_h = cur_h * sp.p2;
                const next_w = cur_w * sp.p3;
                const D2S = extern struct { f_in: u32, h_in: u32, w_in: u32, c_out: u32, p1: u32, p2: u32, p3: u32, drop0: u32 };
                mk.Kernels.bind(e, k.vae("ltx2_d2s_3d"), &.{ .{ .buf = act_b }, .{ .buf = act_a } }, D2S{
                    .f_in = @intCast(cur_f),
                    .h_in = @intCast(cur_h),
                    .w_in = @intCast(cur_w),
                    .c_out = @intCast(c_out),
                    .p1 = sp.p1,
                    .p2 = sp.p2,
                    .p3 = sp.p3,
                    .drop0 = drop0,
                });
                e.dispatchThreads(mtl.Size.of(c_out, next_w, next_f * next_h), mtl.Size.of(@min(c_out, 256), 1, 1));
                cur_f = next_f;
                cur_h = next_h;
                cur_w = next_w;
            }
        }

        const out_rows = cur_f * cur_h * cur_w;
        runPixelNorm(k, e, .{ .buf = act_a }, .{ .buf = act_a }, out_rows, 128, cfg.video_vae.conv_eps, true);
        runConv3d(k, e, .{ .buf = act_a }, .{ .buf = col }, col_elems, .{ .buf = act_b }, &self.conv_out, cur_f, cur_h, cur_w, 1);
        const UP = extern struct { f: u32, h_in: u32, w_in: u32, write_f32: u32 };
        mk.Kernels.bind(e, k.vae("ltx2_unpatchify_rgb"), &.{
            .{ .buf = act_b },
            .{ .buf = rgb8_buf },
            if (f32_buf) |b| Ref{ .buf = b } else k.dummyRef(),
        }, UP{ .f = @intCast(cur_f), .h_in = @intCast(cur_h), .w_in = @intCast(cur_w), .write_f32 = @intFromBool(want_f32) });
        e.dispatchThreads(mtl.Size.of(3, w_px, f_out * h_px), mtl.Size.of(3, @min(w_px, 64), 1));
        e.end();
        try mk.commitAndWait(cb);

        const rgb8 = try a.alloc(u8, px_count);
        errdefer a.free(rgb8);
        @memcpy(rgb8, rgb8_buf.contents()[0..px_count]);
        var rgb_f32: ?[]f32 = null;
        if (f32_buf) |b| {
            const out_f = try a.alloc(f32, px_count);
            @memcpy(out_f, (Ref{ .buf = b }).constSlice(f32, px_count));
            rgb_f32 = out_f;
        }
        return .{ .frames = f_out, .height = h_px, .width = w_px, .rgb8 = rgb8, .rgb_f32 = rgb_f32 };
    }
};
