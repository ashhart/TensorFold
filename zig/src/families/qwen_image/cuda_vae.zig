//! Native CUDA Wan2.2 64ch RGBA VAE Decoder for Qwen-Image-2.1 (NHWC BF16 + striped conv3x3).
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");
const core = @import("core");

pub const latents_mean = [64]f32{
    0.5126,  0.7721,  -0.0631, 1.3506,  -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873,  -1.7177, -0.6510, 0.2732,  0.7562,  -0.6163, -1.0277, 3.8363,
    2.0210,  0.0472,  0.9320,  2.0087,  2.4954,  -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826,  3.7046,  -1.3035, 2.7286,  -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555,  0.0746,  -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809,  -0.4433, 0.3764,  0.5729,
    -2.0595, 1.0960,  -1.3260, -2.0211, -5.0179, 0.5275,  4.0162,  1.8505,
    0.3026,  1.9373,  1.4937,  0.2632,  0.5547,  -1.7121, -0.1562, 0.0304,
};

pub const latents_std = [64]f32{
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
};

const Kernels = struct {
    mod: cuda.Module,
    unscale: cuda.Function,
    rms_norm_silu: cuda.Function,
    im2col_3x3: cuda.Function,
    im2col_3x3_vec8: cuda.Function,
    add_bias_res: cuda.Function,
    upsample2x: cuda.Function,
    dup_up_add: cuda.Function,
    split_qkv: cuda.Function,
    softmax_rows: cuda.Function,
    rgba_to_rgb: cuda.Function,

    fn load(d: *const cuda.Driver) !Kernels {
        if (!diff.images.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, diff.images.qwen_image_vae);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .unscale = try mod.function("tf_vae_unscale_latents"),
            .rms_norm_silu = try mod.function("tf_vae_rms_norm_silu"),
            .im2col_3x3 = try mod.function("tf_vae_im2col_3x3"),
            .im2col_3x3_vec8 = try mod.function("tf_vae_im2col_3x3_vec8"),
            .add_bias_res = try mod.function("tf_vae_add_bias_res"),
            .upsample2x = try mod.function("tf_vae_upsample2x_nearest"),
            .dup_up_add = try mod.function("tf_vae_dup_up_add"),
            .split_qkv = try mod.function("tf_vae_split_qkv"),
            .softmax_rows = try mod.function("tf_vae_softmax_rows"),
            .rgba_to_rgb = try mod.function("tf_vae_rgba_to_rgb_u8"),
        };
    }

    fn unload(k: *Kernels) void {
        k.mod.unload();
    }
};

const ConvWeight = struct {
    w: u64,
    b: u64,
    c_out: usize,
    c_in: usize,
};

const ResBlock = struct {
    gamma0: u64,
    conv0: ConvWeight,
    gamma1: u64,
    conv1: ConvWeight,
    shortcut: ?ConvWeight,
};

const UpStage = struct {
    c_in: usize,
    c_out: usize,
    factor_t: usize,
    up_flag: bool,
    blocks: [3]ResBlock,
    resample_conv: ?ConvWeight,
};

pub const Vae = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: Kernels,
    gemms: cuda.vit.Gemms,
    ck: core.Checkpoint,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,

    mean_dev: u64 = 0,
    std_dev: u64 = 0,
    conv2: ConvWeight = undefined,
    dec_conv1: ConvWeight = undefined,
    mid0: ResBlock = undefined,
    mid1_norm: u64 = 0,
    mid1_qkv: ConvWeight = undefined,
    mid1_proj: ConvWeight = undefined,
    mid2: ResBlock = undefined,
    upsamples: [5]UpStage = undefined,
    head_gamma: u64 = 0,
    head_conv: ConvWeight = undefined,

    col_buf: cuda.DeviceBuffer,
    max_lat_pix: usize = 0,
    max_work_bytes: usize = 0,
    buf_a: cuda.DeviceBuffer,
    buf_b: cuda.DeviceBuffer,
    buf_c: cuda.DeviceBuffer,
    buf_res: cuda.DeviceBuffer,
    buf_norm: cuda.DeviceBuffer,
    buf_up: cuda.DeviceBuffer,
    attn_qkv: cuda.DeviceBuffer,
    attn_q: cuda.DeviceBuffer,
    attn_k: cuda.DeviceBuffer,
    attn_vt: cuda.DeviceBuffer,
    attn_scores: cuda.DeviceBuffer,
    attn_probs: cuda.DeviceBuffer,
    rgb_dev: cuda.DeviceBuffer,

    const col_buf_bytes: usize = 256 << 20;

    fn takeRaw(v: *Vae, name: []const u8) !u64 {
        const t = try v.ck.get(name);
        if (t.dtype != .bf16) return error.UnexpectedTensor;
        const b = try cuda.DeviceBuffer.fromHost(v.d, t.bytes);
        errdefer {
            var o = b;
            o.free();
        }
        try v.buffers.append(v.gpa, b);
        v.bytes += b.len;
        return b.ptr;
    }

    fn takeConv3x3(v: *Vae, w_name: []const u8, b_name: []const u8, c_out: usize, c_in: usize) !ConvWeight {
        const tw = try v.ck.get(w_name);
        const tb = try v.ck.get(b_name);
        const expected = c_out * c_in * 9;
        if (tw.dtype != .bf16 or tb.dtype != .bf16 or tw.bytes.len != expected * 2 or tb.bytes.len != c_out * 2) {
            std.log.err("vae conv3x3 {s} shape mismatch", .{w_name});
            return error.UnexpectedTensor;
        }
        const src: []align(1) const u16 = @alignCast(std.mem.bytesAsSlice(u16, tw.bytes));
        const tmp = try v.gpa.alloc(u16, expected);
        defer v.gpa.free(tmp);
        for (0..c_out) |co| {
            for (0..c_in) |ci| {
                for (0..9) |tap| {
                    tmp[(co * 9 + tap) * c_in + ci] = src[(co * c_in + ci) * 9 + tap];
                }
            }
        }
        const bw = try cuda.DeviceBuffer.fromHost(v.d, std.mem.sliceAsBytes(tmp));
        errdefer {
            var o = bw;
            o.free();
        }
        try v.buffers.append(v.gpa, bw);
        v.bytes += bw.len;
        const bb = try v.takeRaw(b_name);
        return .{ .w = bw.ptr, .b = bb, .c_out = c_out, .c_in = c_in };
    }

    fn takeConv1x1(v: *Vae, w_name: []const u8, b_name: []const u8, c_out: usize, c_in: usize) !ConvWeight {
        const tw = try v.ck.get(w_name);
        const tb = try v.ck.get(b_name);
        if (tw.dtype != .bf16 or tb.dtype != .bf16 or tw.bytes.len != c_out * c_in * 2 or tb.bytes.len != c_out * 2) {
            std.log.err("vae conv1x1 {s} shape mismatch", .{w_name});
            return error.UnexpectedTensor;
        }
        return .{ .w = try v.takeRaw(w_name), .b = try v.takeRaw(b_name), .c_out = c_out, .c_in = c_in };
    }

    fn loadResBlock(v: *Vae, prefix: []const u8, c_in: usize, c_out: usize, has_shortcut: bool) !ResBlock {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .gamma0 = try v.takeRaw(try std.fmt.bufPrint(&b0, "{s}.residual.0.gamma", .{prefix})),
            .conv0 = try v.takeConv3x3(
                try std.fmt.bufPrint(&b0, "{s}.residual.2.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.residual.2.bias", .{prefix}),
                c_out,
                c_in,
            ),
            .gamma1 = try v.takeRaw(try std.fmt.bufPrint(&b0, "{s}.residual.3.gamma", .{prefix})),
            .conv1 = try v.takeConv3x3(
                try std.fmt.bufPrint(&b0, "{s}.residual.6.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.residual.6.bias", .{prefix}),
                c_out,
                c_out,
            ),
            .shortcut = if (has_shortcut) try v.takeConv1x1(
                try std.fmt.bufPrint(&b0, "{s}.shortcut.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.shortcut.bias", .{prefix}),
                c_out,
                c_in,
            ) else null,
        };
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, vae_path: []const u8) !*Vae {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var k = try Kernels.load(d);
        errdefer k.unload();
        var gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer gemms.deinit();

        const v = try gpa.create(Vae);
        errdefer gpa.destroy(v);
        v.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .gemms = gemms,
            .ck = .{ .gpa = gpa, .io = io },
            .col_buf = try cuda.DeviceBuffer.alloc(d, col_buf_bytes),
            .buf_a = .{ .d = d, .ptr = 0, .len = 0 },
            .buf_b = .{ .d = d, .ptr = 0, .len = 0 },
            .buf_c = .{ .d = d, .ptr = 0, .len = 0 },
            .buf_res = .{ .d = d, .ptr = 0, .len = 0 },
            .buf_norm = .{ .d = d, .ptr = 0, .len = 0 },
            .buf_up = .{ .d = d, .ptr = 0, .len = 0 },
            .attn_qkv = .{ .d = d, .ptr = 0, .len = 0 },
            .attn_q = .{ .d = d, .ptr = 0, .len = 0 },
            .attn_k = .{ .d = d, .ptr = 0, .len = 0 },
            .attn_vt = .{ .d = d, .ptr = 0, .len = 0 },
            .attn_scores = .{ .d = d, .ptr = 0, .len = 0 },
            .attn_probs = .{ .d = d, .ptr = 0, .len = 0 },
            .rgb_dev = .{ .d = d, .ptr = 0, .len = 0 },
        };
        errdefer {
            v.rgb_dev.free();
            v.attn_probs.free();
            v.attn_scores.free();
            v.attn_vt.free();
            v.attn_k.free();
            v.attn_q.free();
            v.attn_qkv.free();
            v.buf_up.free();
            v.buf_norm.free();
            v.buf_res.free();
            v.buf_c.free();
            v.buf_b.free();
            v.buf_a.free();
            v.col_buf.free();
            for (v.buffers.items) |*b| b.free();
            v.buffers.deinit(gpa);
            v.ck.close();
        }

        const dir = std.fs.path.dirname(vae_path) orelse ".";
        const base = std.fs.path.basename(vae_path);
        try v.ck.add(dir, base);

        const bm = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&latents_mean));
        try v.buffers.append(gpa, bm);
        v.mean_dev = bm.ptr;
        const bs = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&latents_std));
        try v.buffers.append(gpa, bs);
        v.std_dev = bs.ptr;

        v.conv2 = try v.takeConv1x1("conv2.weight", "conv2.bias", 64, 64);
        v.dec_conv1 = try v.takeConv3x3("decoder.conv1.weight", "decoder.conv1.bias", 1152, 64);
        v.mid0 = try v.loadResBlock("decoder.middle.0", 1152, 1152, false);
        v.mid1_norm = try v.takeRaw("decoder.middle.1.norm.gamma");
        v.mid1_qkv = try v.takeConv1x1("decoder.middle.1.to_qkv.weight", "decoder.middle.1.to_qkv.bias", 3456, 1152);
        v.mid1_proj = try v.takeConv1x1("decoder.middle.1.proj.weight", "decoder.middle.1.proj.bias", 1152, 1152);
        v.mid2 = try v.loadResBlock("decoder.middle.2", 1152, 1152, false);

        const specs = [5]struct { ci: usize, co: usize, ft: usize, up: bool }{
            .{ .ci = 1152, .co = 1152, .ft = 2, .up = true },
            .{ .ci = 1152, .co = 1152, .ft = 2, .up = true },
            .{ .ci = 1152, .co = 576, .ft = 2, .up = true },
            .{ .ci = 576, .co = 288, .ft = 1, .up = true },
            .{ .ci = 288, .co = 144, .ft = 1, .up = false },
        };
        var p0: [128]u8 = undefined;
        var p1: [128]u8 = undefined;
        for (specs, 0..) |sp, s_idx| {
            v.upsamples[s_idx] = .{
                .c_in = sp.ci,
                .c_out = sp.co,
                .factor_t = sp.ft,
                .up_flag = sp.up,
                .blocks = .{
                    try v.loadResBlock(try std.fmt.bufPrint(&p0, "decoder.upsamples.{d}.upsamples.0", .{s_idx}), sp.ci, sp.co, sp.ci != sp.co),
                    try v.loadResBlock(try std.fmt.bufPrint(&p0, "decoder.upsamples.{d}.upsamples.1", .{s_idx}), sp.co, sp.co, false),
                    try v.loadResBlock(try std.fmt.bufPrint(&p0, "decoder.upsamples.{d}.upsamples.2", .{s_idx}), sp.co, sp.co, false),
                },
                .resample_conv = if (sp.up) try v.takeConv3x3(
                    try std.fmt.bufPrint(&p0, "decoder.upsamples.{d}.upsamples.3.resample.1.weight", .{s_idx}),
                    try std.fmt.bufPrint(&p1, "decoder.upsamples.{d}.upsamples.3.resample.1.bias", .{s_idx}),
                    sp.co,
                    sp.co,
                ) else null,
            };
        }
        v.head_gamma = try v.takeRaw("decoder.head.0.gamma");
        v.head_conv = try v.takeConv3x3("decoder.head.2.weight", "decoder.head.2.bias", 4, 144);
        try v.stream.synchronize();
        try v.ensureScratch(64, 64);
        return v;
    }

    pub fn deinit(v: *Vae) void {
        for ([_]*cuda.DeviceBuffer{
            &v.rgb_dev, &v.attn_probs, &v.attn_scores, &v.attn_vt, &v.attn_k, &v.attn_q, &v.attn_qkv,
            &v.buf_up,  &v.buf_norm,   &v.buf_res,     &v.buf_c,   &v.buf_b,  &v.buf_a,  &v.col_buf,
        }) |b| diff.scratch.freeAndReset(b);
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(v.gpa);
        v.ck.close();
        v.gemms.deinit();
        v.k.unload();
        v.stream.deinit();
        v.gpa.destroy(v);
    }

    fn ensureScratch(v: *Vae, lh: usize, lw: usize) !void {
        const lat_pix = try diff.scratch.checkedMul(lh, lw);
        const work_bytes = try diff.scratch.checkedMul(lat_pix, 256 * 288 * 2);
        const rgb_bytes = try diff.scratch.checkedMul(lat_pix, 256 * 3);
        const pix2 = try diff.scratch.checkedMul(lat_pix, lat_pix);
        var tx: diff.scratch.Tx(cuda.DeviceBuffer, 13) = .{};
        errdefer tx.rollback(diff.scratch.freeAndReset);
        if (work_bytes > v.max_work_bytes) {
            for ([_]*cuda.DeviceBuffer{ &v.buf_a, &v.buf_b, &v.buf_c, &v.buf_res, &v.buf_norm, &v.buf_up }) |b| {
                try diff.scratch.stageGrow(13, &tx, v.d, b, work_bytes);
            }
            try diff.scratch.stageGrow(13, &tx, v.d, &v.rgb_dev, rgb_bytes);
        }
        if (lat_pix > v.max_lat_pix) {
            try diff.scratch.stageGrow(13, &tx, v.d, &v.attn_qkv, try diff.scratch.checkedMul(lat_pix, 3456 * 2));
            try diff.scratch.stageGrow(13, &tx, v.d, &v.attn_q, try diff.scratch.checkedMul(lat_pix, 1152 * 2));
            try diff.scratch.stageGrow(13, &tx, v.d, &v.attn_k, try diff.scratch.checkedMul(lat_pix, 1152 * 2));
            try diff.scratch.stageGrow(13, &tx, v.d, &v.attn_vt, try diff.scratch.checkedMul(lat_pix, 1152 * 2));
            try diff.scratch.stageGrow(13, &tx, v.d, &v.attn_scores, try diff.scratch.checkedMul(pix2, 4));
            try diff.scratch.stageGrow(13, &tx, v.d, &v.attn_probs, try diff.scratch.checkedMul(pix2, 2));
        }
        if (tx.count > 0) try v.stream.synchronize();
        tx.commit(diff.scratch.freeAndReset);
        if (work_bytes > v.max_work_bytes) v.max_work_bytes = work_bytes;
        if (lat_pix > v.max_lat_pix) v.max_lat_pix = lat_pix;
    }

    fn rmsNorm(v: *Vae, x: u64, gamma: u64, y: u64, n_pix: usize, c: usize, do_silu: bool) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, gamma, y }) |p| a.add(p);
        a.add(@as(c_int, @intCast(c)));
        a.add(@as(f32, @floatCast(@sqrt(@as(f64, @floatFromInt(c))))));
        a.add(@as(c_int, @intFromBool(do_silu)));
        try cuda.launch.launch(v.k.rms_norm_silu, .{ .grid = .{ .x = @intCast(n_pix) }, .block = .{ .x = 256 } }, v.stream, &a);
    }

    fn addBiasRes(v: *Vae, out: u64, bias: u64, res: ?u64, n_pix: usize, c: usize) !void {
        const total = n_pix * c;
        var a: cuda.Args = .{};
        a.add(out);
        a.add(bias);
        a.add(res orelse @as(u64, 0));
        a.add(@as(c_int, @intCast(n_pix)));
        a.add(@as(c_int, @intCast(c)));
        a.add(@as(c_int, @intFromBool(res != null)));
        try cuda.launch.launch(v.k.add_bias_res, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a);
    }

    fn conv1x1(v: *Vae, x: u64, cw: ConvWeight, out: u64, res: ?u64, n_pix: usize) !void {
        try v.gemms.run(v.stream, x, cw.w, out, n_pix, cw.c_out, cw.c_in, .bf16);
        try v.addBiasRes(out, cw.b, res, n_pix, cw.c_out);
    }

    fn conv3x3(v: *Vae, x: u64, cw: ConvWeight, out: u64, res: ?u64, h: usize, w: usize) !void {
        const k_dim = 9 * cw.c_in;
        const row_bytes = w * k_dim * 2;
        const strip_h = @max(@as(usize, 1), @min(h, col_buf_bytes / row_bytes));
        const vec8 = (cw.c_in % 8) == 0;
        const gy: u32 = if (vec8) @intCast((9 * (cw.c_in / 8) + 255) / 256) else @intCast((k_dim + 255) / 256);
        const im_fn = if (vec8) v.k.im2col_3x3_vec8 else v.k.im2col_3x3;

        var y0: usize = 0;
        while (y0 < h) {
            const sh = @min(strip_h, h - y0);
            const spix = sh * w;
            var a: cuda.Args = .{};
            a.add(x);
            a.add(v.col_buf.ptr);
            for ([_]usize{ h, w, cw.c_in, y0, sh }) |val| a.add(@as(c_int, @intCast(val)));
            try cuda.launch.launch(im_fn, .{ .grid = .{ .x = @intCast(spix), .y = gy }, .block = .{ .x = 256 } }, v.stream, &a);

            const out_off = out + y0 * w * cw.c_out * 2;
            const res_off: ?u64 = if (res) |rp| rp + y0 * w * cw.c_out * 2 else null;
            try v.gemms.run(v.stream, v.col_buf.ptr, cw.w, out_off, spix, cw.c_out, k_dim, .bf16);
            try v.addBiasRes(out_off, cw.b, res_off, spix, cw.c_out);
            y0 += sh;
        }
    }

    fn runResBlock(v: *Vae, x: u64, rb: ResBlock, out: u64, h: usize, w: usize) !void {
        const n_pix = h * w;
        const c_in = rb.conv0.c_in;
        const c_out = rb.conv0.c_out;
        if (rb.shortcut) |sc| {
            try v.conv1x1(x, sc, v.buf_res.ptr, null, n_pix);
        }
        const skip_ptr = if (rb.shortcut != null) v.buf_res.ptr else x;
        try v.rmsNorm(x, rb.gamma0, v.buf_norm.ptr, n_pix, c_in, true);
        try v.conv3x3(v.buf_norm.ptr, rb.conv0, v.buf_b.ptr, null, h, w);
        try v.rmsNorm(v.buf_b.ptr, rb.gamma1, v.buf_norm.ptr, n_pix, c_out, true);
        try v.conv3x3(v.buf_norm.ptr, rb.conv1, out, skip_ptr, h, w);
    }

    fn runAttention(v: *Vae, x: u64, h: usize, w: usize) !void {
        const n_pix = h * w;
        const c: usize = 1152;
        try v.rmsNorm(x, v.mid1_norm, v.buf_norm.ptr, n_pix, c, false);
        try v.conv1x1(v.buf_norm.ptr, v.mid1_qkv, v.attn_qkv.ptr, null, n_pix);

        var a_split: cuda.Args = .{};
        for ([_]u64{ v.attn_qkv.ptr, v.attn_q.ptr, v.attn_k.ptr, v.attn_vt.ptr }) |p| a_split.add(p);
        a_split.add(@as(c_int, @intCast(n_pix)));
        a_split.add(@as(c_int, @intCast(c)));
        try cuda.launch.launch(v.k.split_qkv, .{ .grid = .{ .x = @intCast((n_pix * c + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a_split);

        try v.gemms.run(v.stream, v.attn_q.ptr, v.attn_k.ptr, v.attn_scores.ptr, n_pix, n_pix, c, .f32);
        var a_sm: cuda.Args = .{};
        a_sm.add(v.attn_scores.ptr);
        a_sm.add(v.attn_probs.ptr);
        a_sm.add(@as(c_int, @intCast(n_pix)));
        a_sm.add(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c))))));
        try cuda.launch.launch(v.k.softmax_rows, .{ .grid = .{ .x = @intCast(n_pix) }, .block = .{ .x = 256 } }, v.stream, &a_sm);

        try v.gemms.run(v.stream, v.attn_probs.ptr, v.attn_vt.ptr, v.buf_norm.ptr, n_pix, c, n_pix, .bf16);
        try v.conv1x1(v.buf_norm.ptr, v.mid1_proj, v.buf_b.ptr, x, n_pix);
        try v.d.check(v.d.api.cuMemcpyDtoDAsync_v2(x, v.buf_b.ptr, n_pix * c * 2, v.stream.handle), "vae attn copy");
    }

    pub fn decodeRgb(v: *Vae, a: std.mem.Allocator, x_lat_dev: u64, lh: usize, lw: usize) ![]u8 {
        try v.ensureScratch(lh, lw);
        var cur_h = lh;
        var cur_w = lw;

        {
            const tot = cur_h * cur_w * 64;
            var args: cuda.Args = .{};
            for ([_]u64{ x_lat_dev, v.mean_dev, v.std_dev, v.buf_b.ptr }) |p| args.add(p);
            args.add(@as(c_int, @intCast(cur_h * cur_w)));
            try cuda.launch.launch(v.k.unscale, .{ .grid = .{ .x = @intCast((tot + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &args);
        }

        try v.conv1x1(v.buf_b.ptr, v.conv2, v.buf_norm.ptr, null, cur_h * cur_w);
        try v.conv3x3(v.buf_norm.ptr, v.dec_conv1, v.buf_a.ptr, null, cur_h, cur_w);

        try v.runResBlock(v.buf_a.ptr, v.mid0, v.buf_up.ptr, cur_h, cur_w);
        try v.runAttention(v.buf_up.ptr, cur_h, cur_w);
        try v.runResBlock(v.buf_up.ptr, v.mid2, v.buf_a.ptr, cur_h, cur_w);

        // stage_in starts in buf_a
        for (v.upsamples) |stage| {
            try v.runResBlock(v.buf_a.ptr, stage.blocks[0], v.buf_c.ptr, cur_h, cur_w);
            try v.runResBlock(v.buf_c.ptr, stage.blocks[1], v.buf_up.ptr, cur_h, cur_w);
            try v.runResBlock(v.buf_up.ptr, stage.blocks[2], v.buf_c.ptr, cur_h, cur_w);

            if (stage.up_flag) {
                const up_tot = (cur_h * 2) * (cur_w * 2) * stage.c_out;
                var a_up: cuda.Args = .{};
                a_up.add(v.buf_c.ptr);
                a_up.add(v.buf_up.ptr);
                for ([_]usize{ cur_h, cur_w, stage.c_out }) |val| a_up.add(@as(c_int, @intCast(val)));
                try cuda.launch.launch(v.k.upsample2x, .{ .grid = .{ .x = @intCast((up_tot + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a_up);

                try v.conv3x3(v.buf_up.ptr, stage.resample_conv.?, v.buf_c.ptr, null, cur_h * 2, cur_w * 2);

                const repeats = (stage.c_out * stage.factor_t * 4) / stage.c_in;
                var a_dup: cuda.Args = .{};
                a_dup.add(v.buf_a.ptr);
                a_dup.add(v.buf_c.ptr);
                for ([_]usize{ cur_h, cur_w, stage.c_out, stage.factor_t, repeats }) |val| a_dup.add(@as(c_int, @intCast(val)));
                try cuda.launch.launch(v.k.dup_up_add, .{ .grid = .{ .x = @intCast((up_tot + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a_dup);

                cur_h *= 2;
                cur_w *= 2;
            }
            try v.d.check(v.d.api.cuMemcpyDtoDAsync_v2(v.buf_a.ptr, v.buf_c.ptr, cur_h * cur_w * stage.c_out * 2, v.stream.handle), "vae stage copy");
        }

        const out_pix = cur_h * cur_w;
        try v.rmsNorm(v.buf_a.ptr, v.head_gamma, v.buf_norm.ptr, out_pix, 144, true);
        try v.conv3x3(v.buf_norm.ptr, v.head_conv, v.buf_c.ptr, null, cur_h, cur_w);

        var a_rgb: cuda.Args = .{};
        a_rgb.add(v.buf_c.ptr);
        a_rgb.add(v.rgb_dev.ptr);
        a_rgb.add(@as(c_int, @intCast(out_pix)));
        try cuda.launch.launch(v.k.rgba_to_rgb, .{ .grid = .{ .x = @intCast((out_pix + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a_rgb);
        try v.stream.synchronize();

        const out = try a.alloc(u8, out_pix * 3);
        try cuda.memory.download(v.d, v.rgb_dev.ptr, out);
        return out;
    }
};
