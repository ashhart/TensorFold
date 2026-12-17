//! Native CUDA AutoencoderKLFlux2 2D VAE Decoder & Encoder for Ideogram 4.6 dev (NHWC BF16 + tiled Mid-Attn).
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");
const core = @import("core");

const vtypes = @import("cuda_vae_types.zig");
const vencode = @import("cuda_vae_encode.zig");
pub const latent_shift = vtypes.latent_shift;
pub const latent_scale = vtypes.latent_scale;
const Kernels = vtypes.Kernels;
const ConvWeight = vtypes.ConvWeight;

const NormWeight = struct {
    w: u64,
    b: u64,
};

const ResBlock = struct {
    norm1: NormWeight,
    conv1: ConvWeight,
    norm2: NormWeight,
    conv2: ConvWeight,
    shortcut: ?ConvWeight,
};

const AttnBlock = struct {
    norm: NormWeight,
    to_q: ConvWeight,
    to_k: ConvWeight,
    to_v: ConvWeight,
    to_out: ConvWeight,
};

const UpBlock = struct {
    resnets: [3]ResBlock,
    upsample: ?ConvWeight,
};

const DownBlock = struct {
    resnets: [2]ResBlock,
    downsample: ?ConvWeight,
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

    shift_dev: u64 = 0,
    scale_dev: u64 = 0,

    post_quant_conv: ConvWeight = undefined,
    dec_conv_in: ConvWeight = undefined,
    dec_mid_res0: ResBlock = undefined,
    dec_mid_attn: AttnBlock = undefined,
    dec_mid_res1: ResBlock = undefined,
    dec_up: [4]UpBlock = undefined,
    dec_norm_out: NormWeight = undefined,
    dec_conv_out: ConvWeight = undefined,

    quant_conv: ConvWeight = undefined,
    enc_conv_in: ConvWeight = undefined,
    enc_down: [4]DownBlock = undefined,
    enc_mid_res0: ResBlock = undefined,
    enc_mid_attn: AttnBlock = undefined,
    enc_mid_res1: ResBlock = undefined,
    enc_norm_out: NormWeight = undefined,
    enc_conv_out: ConvWeight = undefined,

    col_buf: cuda.DeviceBuffer,
    stats_buf: cuda.DeviceBuffer,
    max_work_bytes: usize = 0,
    max_pix_cap: usize = 0,
    buf_a: cuda.DeviceBuffer,
    buf_b: cuda.DeviceBuffer,
    buf_norm: cuda.DeviceBuffer,
    buf_res: cuda.DeviceBuffer,
    io_u8_dev: cuda.DeviceBuffer,
    lat_f32_dev: cuda.DeviceBuffer,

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

    fn takeNorm(v: *Vae, prefix: []const u8) !NormWeight {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .w = try v.takeRaw(try std.fmt.bufPrint(&b0, "{s}.weight", .{prefix})),
            .b = try v.takeRaw(try std.fmt.bufPrint(&b1, "{s}.bias", .{prefix})),
        };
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

    fn loadResBlock(v: *Vae, prefix: []const u8, c_in: usize, c_out: usize) !ResBlock {
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .norm1 = try v.takeNorm(try std.fmt.bufPrint(&p, "{s}.norm1", .{prefix})),
            .conv1 = try v.takeConv3x3(
                try std.fmt.bufPrint(&b0, "{s}.conv1.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.conv1.bias", .{prefix}),
                c_out,
                c_in,
            ),
            .norm2 = try v.takeNorm(try std.fmt.bufPrint(&p, "{s}.norm2", .{prefix})),
            .conv2 = try v.takeConv3x3(
                try std.fmt.bufPrint(&b0, "{s}.conv2.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.conv2.bias", .{prefix}),
                c_out,
                c_out,
            ),
            .shortcut = if (c_in != c_out) try v.takeConv1x1(
                try std.fmt.bufPrint(&b0, "{s}.conv_shortcut.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.conv_shortcut.bias", .{prefix}),
                c_out,
                c_in,
            ) else null,
        };
    }

    fn loadAttnBlock(v: *Vae, prefix: []const u8, c: usize) !AttnBlock {
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .norm = try v.takeNorm(try std.fmt.bufPrint(&p, "{s}.group_norm", .{prefix})),
            .to_q = try v.takeConv1x1(try std.fmt.bufPrint(&b0, "{s}.to_q.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_q.bias", .{prefix}), c, c),
            .to_k = try v.takeConv1x1(try std.fmt.bufPrint(&b0, "{s}.to_k.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_k.bias", .{prefix}), c, c),
            .to_v = try v.takeConv1x1(try std.fmt.bufPrint(&b0, "{s}.to_v.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_v.bias", .{prefix}), c, c),
            .to_out = try v.takeConv1x1(try std.fmt.bufPrint(&b0, "{s}.to_out.0.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_out.0.bias", .{prefix}), c, c),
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
        const empty = diff.scratch.empty(d);
        v.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .gemms = gemms,
            .ck = .{ .gpa = gpa, .io = io },
            .col_buf = empty,
            .stats_buf = empty,
            .buf_a = empty,
            .buf_b = empty,
            .buf_norm = empty,
            .buf_res = empty,
            .io_u8_dev = empty,
            .lat_f32_dev = empty,
        };
        errdefer {
            for ([_]*cuda.DeviceBuffer{ &v.lat_f32_dev, &v.io_u8_dev, &v.buf_res, &v.buf_norm, &v.buf_b, &v.buf_a, &v.stats_buf, &v.col_buf }) |b| diff.scratch.freeAndReset(b);
            for (v.buffers.items) |*b| b.free();
            v.buffers.deinit(gpa);
            v.ck.close();
        }
        v.col_buf = try cuda.DeviceBuffer.alloc(d, col_buf_bytes);
        v.stats_buf = try cuda.DeviceBuffer.alloc(d, 64 * 8);

        const dir = std.fs.path.dirname(vae_path) orelse ".";
        const base = std.fs.path.basename(vae_path);
        try v.ck.add(dir, base);

        const bs = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&latent_shift));
        try v.buffers.append(gpa, bs);
        v.shift_dev = bs.ptr;
        const bsc = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&latent_scale));
        try v.buffers.append(gpa, bsc);
        v.scale_dev = bsc.ptr;

        // Decoder weights
        v.post_quant_conv = try v.takeConv1x1("post_quant_conv.weight", "post_quant_conv.bias", 32, 32);
        v.dec_conv_in = try v.takeConv3x3("decoder.conv_in.weight", "decoder.conv_in.bias", 512, 32);
        v.dec_mid_res0 = try v.loadResBlock("decoder.mid_block.resnets.0", 512, 512);
        v.dec_mid_attn = try v.loadAttnBlock("decoder.mid_block.attentions.0", 512);
        v.dec_mid_res1 = try v.loadResBlock("decoder.mid_block.resnets.1", 512, 512);

        const up_specs = [4]struct { ci: usize, co: usize, has_up: bool }{
            .{ .ci = 512, .co = 512, .has_up = true },
            .{ .ci = 512, .co = 512, .has_up = true },
            .{ .ci = 512, .co = 256, .has_up = true },
            .{ .ci = 256, .co = 128, .has_up = false },
        };
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        for (up_specs, 0..) |sp, idx| {
            v.dec_up[idx] = .{
                .resnets = .{
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.0", .{idx}), sp.ci, sp.co),
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.1", .{idx}), sp.co, sp.co),
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.2", .{idx}), sp.co, sp.co),
                },
                .upsample = if (sp.has_up) try v.takeConv3x3(
                    try std.fmt.bufPrint(&b0, "decoder.up_blocks.{d}.upsamplers.0.conv.weight", .{idx}),
                    try std.fmt.bufPrint(&b1, "decoder.up_blocks.{d}.upsamplers.0.conv.bias", .{idx}),
                    sp.co,
                    sp.co,
                ) else null,
            };
        }
        v.dec_norm_out = try v.takeNorm("decoder.conv_norm_out");
        v.dec_conv_out = try v.takeConv3x3("decoder.conv_out.weight", "decoder.conv_out.bias", 3, 128);

        // Encoder weights
        v.quant_conv = try v.takeConv1x1("quant_conv.weight", "quant_conv.bias", 64, 64);
        v.enc_conv_in = try v.takeConv3x3("encoder.conv_in.weight", "encoder.conv_in.bias", 128, 3);
        const down_specs = [4]struct { ci: usize, co: usize, has_down: bool }{
            .{ .ci = 128, .co = 128, .has_down = true },
            .{ .ci = 128, .co = 256, .has_down = true },
            .{ .ci = 256, .co = 512, .has_down = true },
            .{ .ci = 512, .co = 512, .has_down = false },
        };
        for (down_specs, 0..) |sp, idx| {
            v.enc_down[idx] = .{
                .resnets = .{
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "encoder.down_blocks.{d}.resnets.0", .{idx}), sp.ci, sp.co),
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "encoder.down_blocks.{d}.resnets.1", .{idx}), sp.co, sp.co),
                },
                .downsample = if (sp.has_down) try v.takeConv3x3(
                    try std.fmt.bufPrint(&b0, "encoder.down_blocks.{d}.downsamplers.0.conv.weight", .{idx}),
                    try std.fmt.bufPrint(&b1, "encoder.down_blocks.{d}.downsamplers.0.conv.bias", .{idx}),
                    sp.co,
                    sp.co,
                ) else null,
            };
        }
        v.enc_mid_res0 = try v.loadResBlock("encoder.mid_block.resnets.0", 512, 512);
        v.enc_mid_attn = try v.loadAttnBlock("encoder.mid_block.attentions.0", 512);
        v.enc_mid_res1 = try v.loadResBlock("encoder.mid_block.resnets.1", 512, 512);
        v.enc_norm_out = try v.takeNorm("encoder.conv_norm_out");
        v.enc_conv_out = try v.takeConv3x3("encoder.conv_out.weight", "encoder.conv_out.bias", 64, 512);

        try v.stream.synchronize();
        try v.ensureScratch(1024, 1024);
        return v;
    }

    pub fn deinit(v: *Vae) void {
        for ([_]*cuda.DeviceBuffer{ &v.lat_f32_dev, &v.io_u8_dev, &v.buf_res, &v.buf_norm, &v.buf_b, &v.buf_a, &v.stats_buf, &v.col_buf }) |b| diff.scratch.freeAndReset(b);
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(v.gpa);
        v.ck.close();
        v.gemms.deinit();
        v.k.unload();
        v.stream.deinit();
        v.gpa.destroy(v);
    }

    pub fn ensureScratch(v: *Vae, out_h: usize, out_w: usize) !void {
        const out_pix = try diff.scratch.checkedMul(out_h, out_w);
        const work_bytes = try diff.scratch.checkedMul(out_pix, 256 * 2);
        const res_bytes = try diff.scratch.checkedMul(out_pix, 128 * 2);
        const io_bytes = try diff.scratch.checkedMul(out_pix, 4);
        const lat_bytes = try diff.scratch.checkedMul(@max(out_pix / 256, 1), 512 * 4);
        var tx: diff.scratch.Tx(cuda.DeviceBuffer, 6) = .{};
        errdefer tx.rollback(diff.scratch.freeAndReset);
        if (work_bytes > v.max_work_bytes) {
            try diff.scratch.stageGrow(6, &tx, v.d, &v.buf_a, work_bytes);
            try diff.scratch.stageGrow(6, &tx, v.d, &v.buf_b, work_bytes);
            try diff.scratch.stageGrow(6, &tx, v.d, &v.buf_norm, work_bytes);
            try diff.scratch.stageGrow(6, &tx, v.d, &v.buf_res, res_bytes);
        }
        if (out_pix > v.max_pix_cap) {
            try diff.scratch.stageGrow(6, &tx, v.d, &v.io_u8_dev, io_bytes);
            try diff.scratch.stageGrow(6, &tx, v.d, &v.lat_f32_dev, lat_bytes);
        }
        if (tx.count > 0) try v.stream.synchronize();
        tx.commit(diff.scratch.freeAndReset);
        if (work_bytes > v.max_work_bytes) v.max_work_bytes = work_bytes;
        if (out_pix > v.max_pix_cap) v.max_pix_cap = out_pix;
    }

    pub fn groupNorm(v: *Vae, x: u64, nw: NormWeight, y: u64, n_pix: usize, c: usize, do_swish: bool) !void {
        try v.d.check(v.d.api.cuMemsetD32Async(v.stats_buf.ptr, 0, 128, v.stream.handle), "zero gn stats");
        const n_vec = (n_pix * c) >> 3;
        const stat_blocks: u32 = @intCast(@min(@as(usize, 1024), (n_vec + 255) / 256));
        var a_stat: cuda.Args = .{};
        a_stat.add(x);
        a_stat.add(v.stats_buf.ptr);
        a_stat.add(@as(c_int, @intCast(n_pix)));
        a_stat.add(@as(c_int, @intCast(c)));
        try cuda.launch.launch(v.k.gn_stats_vec8, .{ .grid = .{ .x = @max(stat_blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &a_stat);

        const apply_blocks: u32 = @intCast(@min(@as(usize, 4096), (n_vec + 255) / 256));
        var a_app: cuda.Args = .{};
        for ([_]u64{ x, v.stats_buf.ptr, nw.w, nw.b, y }) |p| a_app.add(p);
        a_app.add(@as(c_int, @intCast(n_pix)));
        a_app.add(@as(c_int, @intCast(c)));
        a_app.add(@as(f32, 1e-6));
        a_app.add(@as(c_int, @intFromBool(do_swish)));
        try cuda.launch.launch(v.k.gn_apply_f64, .{ .grid = .{ .x = @max(apply_blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &a_app);
    }

    fn addBiasRes(v: *Vae, out: u64, bias: u64, res: ?u64, n_pix: usize, c: usize) !void {
        var a: cuda.Args = .{};
        a.add(out);
        a.add(bias);
        a.add(res orelse @as(u64, 0));
        a.add(@as(c_int, @intCast(n_pix)));
        a.add(@as(c_int, @intCast(c)));
        a.add(@as(c_int, @intFromBool(res != null)));
        if ((c % 8) == 0 and c <= 512) {
            const n_vec = (n_pix * c) >> 3;
            const blocks: u32 = @intCast(@min(@as(usize, 4096), (n_vec + 255) / 256));
            try cuda.launch.launch(v.k.add_bias_res_vec8, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &a);
        } else {
            const total = n_pix * c;
            const blocks: u32 = @intCast(@min(@as(usize, 4096), (total + 255) / 256));
            try cuda.launch.launch(v.k.add_bias_res, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &a);
        }
    }

    pub fn conv1x1(v: *Vae, x: u64, cw: ConvWeight, out: u64, res: ?u64, n_pix: usize) !void {
        try v.gemms.run(v.stream, x, cw.w, out, n_pix, cw.c_out, cw.c_in, .bf16);
        try v.addBiasRes(out, cw.b, res, n_pix, cw.c_out);
    }

    pub fn conv3x3(v: *Vae, x: u64, cw: ConvWeight, out: u64, res: ?u64, h: usize, w: usize) !void {
        const k_dim = 9 * cw.c_in;
        const row_bytes = w * k_dim * 2;
        const strip_h = @max(@as(usize, 1), @min(h, col_buf_bytes / row_bytes));
        const vec8 = (cw.c_in % 8) == 0;
        const gy: u32 = if (vec8) @intCast((9 * (cw.c_in >> 3) + 255) / 256) else @intCast((k_dim + 255) / 256);
        const im_fn = if (vec8) v.k.im2col_s1_vec8 else v.k.im2col_s1;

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

    pub fn conv3x3Down2Asym(v: *Vae, x: u64, cw: ConvWeight, out: u64, h_in: usize, w_in: usize) !void {
        const h_out = h_in / 2;
        const w_out = w_in / 2;
        const k_dim = 9 * cw.c_in;
        const row_bytes = w_out * k_dim * 2;
        const strip_h = @max(@as(usize, 1), @min(h_out, col_buf_bytes / row_bytes));
        const gy: u32 = @intCast((9 * (cw.c_in >> 3) + 255) / 256);

        var y0: usize = 0;
        while (y0 < h_out) {
            const sh = @min(strip_h, h_out - y0);
            const spix = sh * w_out;
            var a: cuda.Args = .{};
            a.add(x);
            a.add(v.col_buf.ptr);
            for ([_]usize{ h_in, w_in, h_out, w_out, cw.c_in, y0, sh }) |val| a.add(@as(c_int, @intCast(val)));
            try cuda.launch.launch(v.k.im2col_s2_asym_vec8, .{ .grid = .{ .x = @intCast(spix), .y = gy }, .block = .{ .x = 256 } }, v.stream, &a);

            const out_off = out + y0 * w_out * cw.c_out * 2;
            try v.gemms.run(v.stream, v.col_buf.ptr, cw.w, out_off, spix, cw.c_out, k_dim, .bf16);
            try v.addBiasRes(out_off, cw.b, null, spix, cw.c_out);
            y0 += sh;
        }
    }

    pub fn runResBlock(v: *Vae, cur: u64, rb: ResBlock, out: u64, h: usize, w: usize) !void {
        const n_pix = h * w;
        const c_in = rb.conv1.c_in;
        const c_out = rb.conv1.c_out;
        if (rb.shortcut) |sc| {
            try v.conv1x1(cur, sc, v.buf_res.ptr, null, n_pix);
        }
        const skip_ptr = if (rb.shortcut != null) v.buf_res.ptr else cur;
        try v.groupNorm(cur, rb.norm1, v.buf_norm.ptr, n_pix, c_in, true);
        try v.conv3x3(v.buf_norm.ptr, rb.conv1, out, null, h, w);
        try v.groupNorm(out, rb.norm2, v.buf_norm.ptr, n_pix, c_out, true);
        try v.conv3x3(v.buf_norm.ptr, rb.conv2, out, skip_ptr, h, w);
    }

    pub fn runMidAttn(v: *Vae, cur: u64, ab: AttnBlock, out: u64, h: usize, w: usize) !void {
        const n_pix = h * w;
        const c: usize = 512;
        const kv_bytes = n_pix * c * 2;
        // cur holds x; v.buf_norm holds GN(x); Q->out, K->v.buf_res, V->col_buf[0..kv], V_T->col_buf[kv..2*kv]
        try v.groupNorm(cur, ab.norm, v.buf_norm.ptr, n_pix, c, false);
        try v.conv1x1(v.buf_norm.ptr, ab.to_q, out, null, n_pix);
        try v.conv1x1(v.buf_norm.ptr, ab.to_k, v.buf_res.ptr, null, n_pix);
        const v_ptr = v.col_buf.ptr;
        const vt_ptr = v.col_buf.ptr + kv_bytes;
        try v.conv1x1(v.buf_norm.ptr, ab.to_v, v_ptr, null, n_pix);

        var a_tr: cuda.Args = .{};
        a_tr.add(v_ptr);
        a_tr.add(vt_ptr);
        a_tr.add(@as(c_int, @intCast(n_pix)));
        a_tr.add(@as(c_int, @intCast(c)));
        try cuda.launch.launch(
            v.k.transpose_bf16,
            .{ .grid = .{ .x = @intCast((c + 31) / 32), .y = @intCast((n_pix + 31) / 32) }, .block = .{ .x = 256 } },
            v.stream,
            &a_tr,
        );

        // Tile Q in chunks of b_q rows across remaining col_buf space (`col_buf_bytes - 2*kv_bytes`)
        const rem = col_buf_bytes - 2 * kv_bytes;
        const b_q = @max(@as(usize, 64), @min(n_pix, @min(@as(usize, 512), rem / (n_pix * 6))));
        const scores_ptr = vt_ptr + kv_bytes;
        const probs_ptr = scores_ptr + b_q * n_pix * 4;
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c))));

        var q0: usize = 0;
        while (q0 < n_pix) {
            const bh = @min(b_q, n_pix - q0);
            try v.gemms.run(v.stream, out + q0 * c * 2, v.buf_res.ptr, scores_ptr, bh, n_pix, c, .f32);
            var a_sm: cuda.Args = .{};
            a_sm.add(scores_ptr);
            a_sm.add(probs_ptr);
            a_sm.add(@as(c_int, @intCast(bh)));
            a_sm.add(@as(c_int, @intCast(n_pix)));
            a_sm.add(scale);
            try cuda.launch.launch(v.k.softmax_rows, .{ .grid = .{ .x = @intCast(bh) }, .block = .{ .x = 256 } }, v.stream, &a_sm);
            try v.gemms.run(v.stream, probs_ptr, vt_ptr, v.buf_norm.ptr + q0 * c * 2, bh, c, n_pix, .bf16);
            q0 += bh;
        }

        try v.conv1x1(v.buf_norm.ptr, ab.to_out, out, cur, n_pix);
    }

    pub fn decodeRgb(v: *Vae, a: std.mem.Allocator, z_f32_host: []align(1) const f32, grid_h: usize, grid_w: usize) ![]u8 {
        const out_h = grid_h * 16;
        const out_w = grid_w * 16;
        try v.ensureScratch(out_h, out_w);
        const lh = grid_h * 2;
        const lw = grid_w * 2;
        const n_tok = grid_h * grid_w;

        try v.lat_f32_dev.uploadAsync(0, std.mem.sliceAsBytes(z_f32_host), v.stream.handle);

        var a_unp: cuda.Args = .{};
        for ([_]u64{ v.lat_f32_dev.ptr, v.scale_dev, v.shift_dev, v.buf_a.ptr }) |p| a_unp.add(p);
        a_unp.add(@as(c_int, @intCast(grid_h)));
        a_unp.add(@as(c_int, @intCast(grid_w)));
        try cuda.launch.launch(v.k.unpatchify, .{ .grid = .{ .x = @intCast(n_tok) }, .block = .{ .x = 128 } }, v.stream, &a_unp);

        var cur = v.buf_a.ptr;
        var alt = v.buf_b.ptr;
        const swap = struct {
            fn go(p: *u64, q: *u64) void {
                const tmp = p.*;
                p.* = q.*;
                q.* = tmp;
            }
        }.go;

        var h = lh;
        var w = lw;
        try v.conv1x1(cur, v.post_quant_conv, alt, null, h * w);
        swap(&cur, &alt);
        try v.conv3x3(cur, v.dec_conv_in, alt, null, h, w);
        swap(&cur, &alt);

        try v.runResBlock(cur, v.dec_mid_res0, alt, h, w);
        swap(&cur, &alt);
        try v.runMidAttn(cur, v.dec_mid_attn, alt, h, w);
        swap(&cur, &alt);
        try v.runResBlock(cur, v.dec_mid_res1, alt, h, w);
        swap(&cur, &alt);

        for (v.dec_up) |ub| {
            for (ub.resnets) |rb| {
                try v.runResBlock(cur, rb, alt, h, w);
                swap(&cur, &alt);
            }
            if (ub.upsample) |up| {
                const c = up.c_in;
                const tot_vec = (h * 2) * (w * 2) * (c >> 3);
                const blocks: u32 = @intCast(@min(@as(usize, 4096), (tot_vec + 255) / 256));
                var au: cuda.Args = .{};
                au.add(cur);
                au.add(alt);
                au.add(@as(c_int, @intCast(h)));
                au.add(@as(c_int, @intCast(w)));
                au.add(@as(c_int, @intCast(c)));
                try cuda.launch.launch(v.k.upsample2x, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &au);
                h *= 2;
                w *= 2;
                swap(&cur, &alt);
                try v.conv3x3(cur, up, alt, null, h, w);
                swap(&cur, &alt);
            }
        }

        try v.groupNorm(cur, v.dec_norm_out, v.buf_norm.ptr, h * w, 128, true);
        try v.conv3x3(v.buf_norm.ptr, v.dec_conv_out, alt, null, h, w);

        const total_rgb = h * w * 3;
        var a_u8: cuda.Args = .{};
        a_u8.add(alt);
        a_u8.add(v.io_u8_dev.ptr);
        a_u8.add(@as(c_int, @intCast(total_rgb)));
        try cuda.launch.launch(v.k.nhwc_to_u8, .{ .grid = .{ .x = @intCast((total_rgb + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a_u8);

        try v.stream.synchronize();
        const rgb = try a.alloc(u8, total_rgb);
        errdefer a.free(rgb);
        try cuda.memory.download(v.d, v.io_u8_dev.ptr, rgb);
        return rgb;
    }

    pub fn encodeReference(v: *Vae, a: std.mem.Allocator, pix_bytes: []const u8, in_w: usize, in_h: usize, in_channels: usize) ![]f32 {
        return vencode.encodeReference(v, a, pix_bytes, in_w, in_h, in_channels);
    }
};
