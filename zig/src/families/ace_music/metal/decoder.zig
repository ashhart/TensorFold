//! Metal FP32 EAR-VAE2 spectral audio decoder (split-BF16 NAX GEMM + phase-decomposed ConvTranspose2d + 4096-pt iSTFT).
const std = @import("std");
const st = @import("core").safetensors;
const Gpu = @import("gpu.zig").Gpu;
const k = @import("kernels.zig");
const ql = @import("qwen_layer.zig");
const rel = @import("../release.zig");
const istft = @import("../istft.zig");

pub const latent_dim: usize = rel.latent_channels;
pub const num_stream_blocks: usize = 7;
pub const im2col_cap_f32: usize = 40_000_000;
pub const phase_cap_f32: usize = 16_000_000;

const BlockSpec = struct {
    in_c: usize,
    out_c: usize,
    st: usize,
    sf: usize,
    kt: usize,
    kf: usize,
};

const pre_split_spec: BlockSpec = .{ .in_c = 1024, .out_c = 2048, .st = 1, .sf = 1, .kt = 3, .kf = 3 };
const stream_specs = [num_stream_blocks]BlockSpec{
    .{ .in_c = 1024, .out_c = 1024, .st = 2, .sf = 2, .kt = 4, .kf = 4 },
    .{ .in_c = 1024, .out_c = 512, .st = 2, .sf = 2, .kt = 4, .kf = 4 },
    .{ .in_c = 512, .out_c = 512, .st = 1, .sf = 2, .kt = 3, .kf = 4 },
    .{ .in_c = 512, .out_c = 512, .st = 1, .sf = 2, .kt = 3, .kf = 4 },
    .{ .in_c = 512, .out_c = 256, .st = 1, .sf = 4, .kt = 3, .kf = 8 },
    .{ .in_c = 256, .out_c = 256, .st = 1, .sf = 2, .kt = 3, .kf = 4 },
    .{ .in_c = 256, .out_c = 128, .st = 1, .sf = 2, .kt = 3, .kf = 4 },
};

const PhaseWeight = struct {
    w: u64,
    rt: usize,
    rf: usize,
    nt: usize,
    nf: usize,
    shift_t: i32,
    shift_f: i32,
};

const DecoderBlockWeights = struct {
    spec: BlockSpec,
    act_alpha: u64,
    act_inv_beta: u64,
    proj_w: u64,
    proj_b: u64,
    conv1_w: u64,
    conv1_b: u64,
    tconv_b: u64,
    n_phases: usize,
    phases: [4]PhaseWeight,
};

pub const AudioDecoder = struct {
    gpa: std.mem.Allocator,
    g: *Gpu,
    chunk_frames: usize,
    chunk_overlap: usize,
    samples_per_latent: usize,
    bn_act1_a: u64,
    bn_act1_b: u64,
    bn_conv1_w: u64,
    bn_conv1_b: u64,
    bn_act2_a: u64,
    bn_act2_b: u64,
    bn_conv2_w: u64,
    bn_conv2_b: u64,
    bn_sc_w: u64,
    bn_sc_b: u64,
    pre_split: DecoderBlockWeights,
    stream: [num_stream_blocks]DecoderBlockWeights,
    out_conv_w: u64,
    out_conv_b: u64,
    lat_buf: u64,
    bn_mid_buf: u64,
    bn_out_buf: u64,
    pre_out_buf: u64,
    buf_a: u64,
    buf_b: u64,
    shortcut_buf: u64,
    im2col_buf: u64,
    phase_buf: u64,
    spec_buf: u64,
    istft_plan: istft.Plan,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, g: *Gpu, dir: []const u8, meta: *const rel.Release) !*AudioDecoder {
        const self = try gpa.create(AudioDecoder);
        errdefer gpa.destroy(self);
        const prev = g.own(self);
        defer _ = g.own(prev);
        errdefer g.release(self);

        const path = try std.fs.path.join(gpa, &.{ dir, "decoder", "weights.safetensors" });
        defer gpa.free(path);
        var file = try st.File.open(gpa, io, path);
        defer file.close(io);

        self.gpa = gpa;
        self.g = g;
        self.chunk_frames = meta.decoder.chunk_frames;
        self.chunk_overlap = meta.decoder.chunk_overlap;
        self.samples_per_latent = meta.decoder.samples_per_latent;

        self.bn_act1_a = try ql.uploadTensor(g, &file, "bottleneck_block.act.alpha", .f32);
        self.bn_act1_b = try ql.uploadTensor(g, &file, "bottleneck_block.act.inverse_beta", .f32);
        self.bn_conv1_w = try ql.uploadTensor(g, &file, "bottleneck_block.conv1.weight", .f32);
        self.bn_conv1_b = try ql.uploadTensor(g, &file, "bottleneck_block.conv1.bias", .f32);
        self.bn_act2_a = try ql.uploadTensor(g, &file, "bottleneck_block.act2.alpha", .f32);
        self.bn_act2_b = try ql.uploadTensor(g, &file, "bottleneck_block.act2.inverse_beta", .f32);
        self.bn_conv2_w = try ql.uploadTensor(g, &file, "bottleneck_block.conv2.weight", .f32);
        self.bn_conv2_b = try ql.uploadTensor(g, &file, "bottleneck_block.conv2.bias", .f32);
        self.bn_sc_w = try ql.uploadTensor(g, &file, "bottleneck_block.shortcut.weight", .f32);
        self.bn_sc_b = try ql.uploadTensor(g, &file, "bottleneck_block.shortcut.bias", .f32);

        self.pre_split = try loadBlock(gpa, g, &file, "pre_split_block", pre_split_spec);
        var buf: [64]u8 = undefined;
        for (0..num_stream_blocks) |i| {
            const name = try std.fmt.bufPrint(&buf, "decoder_stream.{d}", .{i});
            self.stream[i] = try loadBlock(gpa, g, &file, name, stream_specs[i]);
        }

        self.out_conv_w = try ql.uploadTensor(g, &file, "output_conv.weight", .f32);
        self.out_conv_b = try ql.uploadTensor(g, &file, "output_conv.bias", .f32);

        const max_t = self.chunk_frames;
        const max_spec_t = max_t * 4;
        self.lat_buf = try g.alloc(max_t * latent_dim * 4);
        self.bn_mid_buf = try g.alloc(max_t * 8192 * 4);
        self.bn_out_buf = try g.alloc(max_t * 8192 * 4);
        self.pre_out_buf = try g.alloc(max_t * 8 * 2048 * 4);
        self.buf_a = try g.alloc(max_spec_t * 2048 * 128 * 4);
        self.buf_b = try g.alloc(max_spec_t * 1024 * 128 * 4);
        self.shortcut_buf = try g.alloc(max_spec_t * 1024 * 128 * 4);
        self.im2col_buf = try g.alloc(im2col_cap_f32 * 4);
        self.phase_buf = try g.alloc(phase_cap_f32 * 4);
        self.spec_buf = try g.alloc(max_spec_t * 2048 * 2 * 4);
        self.istft_plan = istft.Plan.init();
        return self;
    }

    pub fn deinit(self: *AudioDecoder) void {
        self.g.release(self);
        self.gpa.destroy(self);
    }

    /// Decodes `[frames, 128]` audio latents into interleaved stereo 48 kHz FP32 PCM (`[samples * 2]`).
    pub fn decode(self: *AudioDecoder, a: std.mem.Allocator, latent: []const f32, start_sample: usize) ![]f32 {
        const total = latent.len / latent_dim;
        if (latent.len != total * latent_dim) return error.InvalidLatentShape;
        const spl = self.samples_per_latent;
        const total_samples = total * spl;
        if (start_sample > total_samples) return error.InvalidStartSample;
        if (start_sample == total_samples) return try a.alloc(f32, 0);

        const out_samples = total_samples - start_sample;
        const out = try a.alloc(f32, out_samples * 2);
        errdefer a.free(out);

        const hop = self.chunk_frames - self.chunk_overlap;
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(a);
        var s: usize = 0;
        while (s + self.chunk_frames <= total) : (s += hop) {
            try starts.append(a, s);
        }
        if (starts.items.len == 0 or starts.items[starts.items.len - 1] + self.chunk_frames != total) {
            try starts.append(a, if (total > self.chunk_frames) total - self.chunk_frames else 0);
        }

        const margin = (self.overlapHalf()) * spl;
        var pos = start_sample;
        var out_cursor: usize = 0;

        for (starts.items, 0..) |chunk_start, idx| {
            const chunk_len = @min(self.chunk_frames, total - chunk_start);
            const is_last = (idx + 1 == starts.items.len);
            const chunk_samples = chunk_len * spl;
            const end_in_chunk = chunk_samples - (if (is_last) 0 else margin);
            const abs_end = chunk_start * spl + end_in_chunk;
            if (abs_end <= pos) continue;

            const chunk_pcm = try self.decodeChunk(a, latent[chunk_start * latent_dim ..][0 .. chunk_len * latent_dim], chunk_len);
            defer a.free(chunk_pcm);

            const from_in_chunk = pos - chunk_start * spl;
            const take = end_in_chunk - from_in_chunk;
            @memcpy(out[out_cursor * 2 ..][0 .. take * 2], chunk_pcm[from_in_chunk * 2 ..][0 .. take * 2]);
            out_cursor += take;
            pos = abs_end;
        }
        return out;
    }

    fn overlapHalf(self: *const AudioDecoder) usize {
        return self.chunk_overlap / 2;
    }

    /// Decodes one chunk of `frames <= chunk_frames` latents into interleaved stereo `[frames * spl * 2]` FP32 PCM.
    pub fn decodeChunk(self: *AudioDecoder, a: std.mem.Allocator, latent: []const f32, frames: usize) ![]f32 {
        if (frames == 0 or frames > self.chunk_frames) return error.InvalidChunkFrames;
        const g = self.g;
        try g.put(self.lat_buf, std.mem.sliceAsBytes(latent));

        k.snake1d(g, self.lat_buf, self.bn_act1_a, self.bn_act1_b, self.buf_a, frames, latent_dim);
        k.gemmF32(g, self.buf_a, self.bn_conv1_w, self.bn_conv1_b, self.bn_mid_buf, frames, 8192, latent_dim, latent_dim, latent_dim, 8192, false);
        k.snake1d(g, self.bn_mid_buf, self.bn_act2_a, self.bn_act2_b, self.bn_mid_buf, frames, 8192);
        k.gemmF32(g, self.lat_buf, self.bn_sc_w, self.bn_sc_b, self.bn_out_buf, frames, 8192, latent_dim, latent_dim, latent_dim, 8192, false);
        k.gemmF32(g, self.bn_mid_buf, self.bn_conv2_w, self.bn_conv2_b, self.bn_out_buf, frames, 8192, 8192, 8192, 8192, 8192, true);

        k.bottleneckTo2d(g, self.bn_out_buf, self.buf_a, frames, 1024, 8);
        self.runBlock(&self.pre_split, frames, 8);
        g.copy(self.pre_out_buf, self.buf_a, frames * 8 * 2048 * 4);

        const n_samples = frames * self.samples_per_latent;
        const spec_t = frames * 4;
        const spec_len = spec_t * 2048 * 2;
        const stereo = try a.alloc(f32, n_samples * 2);
        errdefer a.free(stereo);

        for ([_]u32{ 0, 1 }) |side| {
            k.splitStereo(g, self.pre_out_buf, self.buf_a, frames, 8, 1024, side);
            var cur_t = frames;
            var cur_f: usize = 8;
            for (&self.stream) |*blk| {
                self.runBlock(blk, cur_t, cur_f);
                cur_t *= blk.spec.st;
                cur_f *= blk.spec.sf;
            }
            k.outputConv7x7(g, self.buf_a, self.out_conv_w, self.out_conv_b, self.spec_buf, cur_t, cur_f, 128);
            try g.flush();
            const spec_host = g.hostTyped(f32, self.spec_buf, spec_len);
            try self.istft_plan.runChannel(a, spec_host, spec_t, n_samples, stereo[side..], 2);
        }
        return stereo;
    }

    fn runBlock(self: *AudioDecoder, blk: *const DecoderBlockWeights, t: usize, f: usize) void {
        const g = self.g;
        const sp = blk.spec;
        k.gemmF32(g, self.buf_a, blk.proj_w, blk.proj_b, self.shortcut_buf, t * f, sp.out_c, sp.in_c, sp.in_c, sp.in_c, sp.out_c, false);
        k.snake2d(g, self.buf_a, blk.act_alpha, blk.act_inv_beta, self.buf_a, t, f, sp.in_c);

        const k_conv1 = 9 * sp.in_c;
        const t_tile1 = @max(1, @min(t, im2col_cap_f32 / (f * k_conv1)));
        var t0: usize = 0;
        while (t0 < t) : (t0 += t_tile1) {
            const cnt = @min(t_tile1, t - t0);
            k.im2col2d(g, self.buf_a, self.im2col_buf, t, f, sp.in_c, 3, 3, 1, 1, t0, cnt);
            const dst = self.buf_b + t0 * f * sp.out_c * 4;
            k.gemmF32(g, self.im2col_buf, blk.conv1_w, blk.conv1_b, dst, cnt * f, sp.out_c, k_conv1, k_conv1, k_conv1, sp.out_c, false);
        }

        k.snake2d(g, self.buf_b, blk.act_alpha, blk.act_inv_beta, self.buf_b, t, f, sp.out_c);

        for (blk.phases[0..blk.n_phases]) |ph| {
            const k_ph = ph.nt * ph.nf * sp.out_c;
            const tile_col = @max(1, im2col_cap_f32 / (f * k_ph));
            const tile_out = @max(1, phase_cap_f32 / (f * sp.out_c));
            const t_tile = @min(t, @min(tile_col, tile_out));
            var pt0: usize = 0;
            while (pt0 < t) : (pt0 += t_tile) {
                const cnt = @min(t_tile, t - pt0);
                k.im2colPhase(g, self.buf_b, self.im2col_buf, t, f, sp.out_c, ph.nt, ph.nf, pt0, cnt, ph.shift_t, ph.shift_f);
                k.gemmF32(g, self.im2col_buf, ph.w, null, self.phase_buf, cnt * f, sp.out_c, k_ph, k_ph, k_ph, sp.out_c, false);
                k.scatterPhase(g, self.phase_buf, self.shortcut_buf, blk.tconv_b, self.buf_a, t, f, sp.out_c, sp.st, sp.sf, ph.rt, ph.rf, pt0, cnt);
            }
        }
    }
};

fn loadBlock(gpa: std.mem.Allocator, g: *Gpu, file: *const st.File, prefix: []const u8, sp: BlockSpec) !DecoderBlockWeights {
    var buf: [128]u8 = undefined;
    var out: DecoderBlockWeights = .{
        .spec = sp,
        .act_alpha = try ql.uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}.act.alpha", .{prefix}), .f32),
        .act_inv_beta = try ql.uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}.act.inverse_beta", .{prefix}), .f32),
        .proj_w = try ql.uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}.projection.weight", .{prefix}), .f32),
        .proj_b = try ql.uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}.projection.bias", .{prefix}), .f32),
        .conv1_w = try ql.uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}.conv1.weight", .{prefix}), .f32),
        .conv1_b = try ql.uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}.conv1.bias", .{prefix}), .f32),
        .tconv_b = try ql.uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}.transposed_conv.bias", .{prefix}), .f32),
        .n_phases = sp.st * sp.sf,
        .phases = undefined,
    };

    const tconv_t = file.get(try std.fmt.bufPrint(&buf, "{s}.transposed_conv.weight", .{prefix})) orelse return error.MissingTensor;
    if (tconv_t.dtype != .f32) return error.BadTensorDType;
    const orig = @as([*]const f32, @ptrCast(@alignCast(tconv_t.bytes.ptr)))[0 .. sp.out_c * sp.kt * sp.kf * sp.out_c];
    const pad_t = (sp.kt - sp.st) / 2;
    const pad_f = (sp.kf - sp.sf) / 2;
    const nt = sp.kt / sp.st;
    const nf = sp.kf / sp.sf;
    const k_ph = nt * nf * sp.out_c;
    const tmp = try gpa.alloc(f32, sp.out_c * k_ph);
    defer gpa.free(tmp);

    var pi: usize = 0;
    for (0..sp.st) |rt| {
        const shift_t: i32 = @intCast((rt + pad_t) / sp.st);
        const first_t = (rt + pad_t) % sp.st;
        for (0..sp.sf) |rf| {
            const shift_f: i32 = @intCast((rf + pad_f) / sp.sf);
            const first_f = (rf + pad_f) % sp.sf;
            for (0..sp.out_c) |co| {
                for (0..nt) |mt| {
                    const kt = first_t + mt * sp.st;
                    for (0..nf) |mf| {
                        const kf = first_f + mf * sp.sf;
                        const src_off = ((co * sp.kt + kt) * sp.kf + kf) * sp.out_c;
                        const dst_off = co * k_ph + (mt * nf + mf) * sp.out_c;
                        @memcpy(tmp[dst_off..][0..sp.out_c], orig[src_off..][0..sp.out_c]);
                    }
                }
            }
            out.phases[pi] = .{
                .w = try g.upload(std.mem.sliceAsBytes(tmp)),
                .rt = rt,
                .rf = rf,
                .nt = nt,
                .nf = nf,
                .shift_t = shift_t,
                .shift_f = shift_f,
            };
            pi += 1;
        }
    }
    return out;
}
