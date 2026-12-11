//! Streaming Metal SpectroStream 48 kHz stereo codec: causal STFT/Conv2D encoder, RVQ, and Conv2DTranspose decoder.
const std = @import("std");
const cfg = @import("../config.zig");
const stft_mod = @import("../stft.zig");
const gpu = @import("gpu.zig");
const k = @import("kernels.zig");
const wts = @import("weights.zig");

const Gpu = gpu.Gpu;

const EncBlock = struct {
    t_in: usize,
    t_out: usize,
    f_in: usize,
    f_out: usize,
    c_in: usize,
    c_out: usize,
    kt: usize,
    kf: usize,
    st: usize,
    sf: usize,
    w_idx: usize, // index into weights.enc for conv2d_3x3; +1 is resample conv; +2 is shortcut if has_sc
    has_sc: bool,
};

// Matches names.ss_encoder_specs indices 1..18 (encoder_0..5 run per stereo group; encoder_6 runs recombined).
const enc_blocks = [7]EncBlock{
    .{ .t_in = 4, .t_out = 4, .f_in = 480, .f_out = 240, .c_in = 32, .c_out = 64, .kt = 3, .kf = 4, .st = 1, .sf = 2, .w_idx = 1, .has_sc = true },
    .{ .t_in = 4, .t_out = 4, .f_in = 240, .f_out = 120, .c_in = 64, .c_out = 64, .kt = 3, .kf = 4, .st = 1, .sf = 2, .w_idx = 4, .has_sc = false },
    .{ .t_in = 4, .t_out = 4, .f_in = 120, .f_out = 40, .c_in = 64, .c_out = 128, .kt = 3, .kf = 6, .st = 1, .sf = 3, .w_idx = 6, .has_sc = true },
    .{ .t_in = 4, .t_out = 4, .f_in = 40, .f_out = 20, .c_in = 128, .c_out = 128, .kt = 3, .kf = 4, .st = 1, .sf = 2, .w_idx = 9, .has_sc = false },
    .{ .t_in = 4, .t_out = 4, .f_in = 20, .f_out = 10, .c_in = 128, .c_out = 128, .kt = 3, .kf = 4, .st = 1, .sf = 2, .w_idx = 11, .has_sc = false },
    .{ .t_in = 4, .t_out = 2, .f_in = 10, .f_out = 5, .c_in = 128, .c_out = 256, .kt = 4, .kf = 4, .st = 2, .sf = 2, .w_idx = 13, .has_sc = true },
    .{ .t_in = 2, .t_out = 1, .f_in = 5, .f_out = 5, .c_in = 512, .c_out = 256, .kt = 4, .kf = 3, .st = 2, .sf = 1, .w_idx = 16, .has_sc = true },
};

const DecBlock = struct {
    t_in: usize,
    t_out: usize,
    f_in: usize,
    f_out: usize,
    c_in: usize,
    c_out: usize,
    kt: usize,
    kf: usize,
    st: usize,
    sf: usize,
    w_idx: usize, // index into weights.dec for conv2dtranspose; +1 is conv2d_3x3; +2 is shortcut if has_sc
    has_sc: bool,
};

// Matches names.ss_decoder_specs indices 5..22 (decoder_0 runs ungrouped; decoder_1..6 run per stereo group).
const dec_blocks = [7]DecBlock{
    .{ .t_in = 1, .t_out = 2, .f_in = 5, .f_out = 5, .c_in = 512, .c_out = 1024, .kt = 4, .kf = 3, .st = 2, .sf = 1, .w_idx = 5, .has_sc = true },
    .{ .t_in = 2, .t_out = 4, .f_in = 5, .f_out = 10, .c_in = 512, .c_out = 256, .kt = 4, .kf = 4, .st = 2, .sf = 2, .w_idx = 8, .has_sc = true },
    .{ .t_in = 4, .t_out = 4, .f_in = 10, .f_out = 20, .c_in = 256, .c_out = 256, .kt = 3, .kf = 4, .st = 1, .sf = 2, .w_idx = 11, .has_sc = false },
    .{ .t_in = 4, .t_out = 4, .f_in = 20, .f_out = 40, .c_in = 256, .c_out = 256, .kt = 3, .kf = 4, .st = 1, .sf = 2, .w_idx = 13, .has_sc = false },
    .{ .t_in = 4, .t_out = 4, .f_in = 40, .f_out = 120, .c_in = 256, .c_out = 128, .kt = 3, .kf = 6, .st = 1, .sf = 3, .w_idx = 15, .has_sc = true },
    .{ .t_in = 4, .t_out = 4, .f_in = 120, .f_out = 240, .c_in = 128, .c_out = 128, .kt = 3, .kf = 4, .st = 1, .sf = 2, .w_idx = 18, .has_sc = false },
    .{ .t_in = 4, .t_out = 4, .f_in = 240, .f_out = 480, .c_in = 128, .c_out = 64, .kt = 3, .kf = 4, .st = 1, .sf = 2, .w_idx = 20, .has_sc = true },
};

fn padF(kf: usize, sf: usize) usize {
    const p = if (kf > sf) kf - sf else 0;
    return p / 2;
}

pub const SpectroStream = struct {
    g: *Gpu,
    w: *const wts.SpectroStreamWeights,
    stft: stft_mod.StreamStft,
    istft: stft_mod.StreamIstft,
    buf_a: u64,
    buf_b: u64,
    buf_c: u64,
    grp_in: [2]u64,
    grp_out: [2]u64,
    spec_buf: u64,
    codes_in: u64,
    codes_out: u64,
    latent: u64,
    enc_base_hist: [2]u64,
    enc_h3: [2][6]u64,
    enc_hr: [2][6]u64,
    enc6_h3: u64,
    enc6_hr: u64,
    btn_h1: u64,
    btn_h2: u64,
    dec_in_h1: u64,
    dec_in_h2: u64,
    dec0_ht: u64,
    dec0_h3: u64,
    dec_ht: [2][6]u64,
    dec_h3: [2][6]u64,
    dec_out_hist: [2]u64,

    pub fn init(g: *Gpu, w: *const wts.SpectroStreamWeights) !SpectroStream {
        const scratch_bytes = 4 * 480 * 128 * 4;
        var s = SpectroStream{
            .g = g,
            .w = w,
            .stft = stft_mod.StreamStft.init(true),
            .istft = stft_mod.StreamIstft.init(true),
            .buf_a = try g.alloc(scratch_bytes),
            .buf_b = try g.alloc(scratch_bytes),
            .buf_c = try g.alloc(scratch_bytes),
            .grp_in = .{ try g.alloc(4 * 480 * 2 * 4), try g.alloc(4 * 480 * 2 * 4) },
            .grp_out = .{ try g.alloc(2 * 5 * 512 * 4), try g.alloc(2 * 5 * 512 * 4) },
            .spec_buf = try g.alloc(4 * 480 * 4 * 4),
            .codes_in = try g.alloc(cfg.num_output_rvq_levels * 4),
            .codes_out = try g.alloc(cfg.num_input_rvq_levels * 4),
            .latent = try g.alloc(cfg.quantizer_dim * 4),
            .enc_base_hist = undefined,
            .enc_h3 = undefined,
            .enc_hr = undefined,
            .enc6_h3 = try g.alloc(2 * 5 * 512 * 4),
            .enc6_hr = try g.alloc(2 * 5 * 512 * 4),
            .btn_h1 = try g.alloc(2 * 5 * 256 * 4),
            .btn_h2 = try g.alloc(2 * 5 * 256 * 4),
            .dec_in_h1 = try g.alloc(2 * 5 * 512 * 4),
            .dec_in_h2 = try g.alloc(2 * 5 * 512 * 4),
            .dec0_ht = try g.alloc(3 * 5 * 512 * 4),
            .dec0_h3 = try g.alloc(2 * 5 * 1024 * 4),
            .dec_ht = undefined,
            .dec_h3 = undefined,
            .dec_out_hist = undefined,
        };
        for (0..2) |grp| {
            s.enc_base_hist[grp] = try g.alloc(6 * 480 * 2 * 4);
            s.dec_out_hist[grp] = try g.alloc(6 * 480 * 64 * 4);
            for (0..6) |i| {
                const eb = enc_blocks[i];
                s.enc_h3[grp][i] = try g.alloc(2 * eb.f_in * eb.c_in * 4);
                s.enc_hr[grp][i] = try g.alloc((eb.kt - eb.st) * eb.f_in * eb.c_in * 4);
                const db = dec_blocks[i + 1];
                s.dec_ht[grp][i] = try g.alloc((db.kt - 1) * db.f_in * db.c_in * 4);
                s.dec_h3[grp][i] = try g.alloc(2 * db.f_out * db.c_out * 4);
            }
        }
        return s;
    }

    fn zeroBuf(self: *SpectroStream, addr: u64, bytes: usize) void {
        @memset(self.g.host(addr, bytes), 0);
    }

    pub fn reset(self: *SpectroStream) !void {
        try self.g.flush();
        self.stft.reset();
        self.istft.reset();
        self.zeroBuf(self.enc6_h3, 2 * 5 * 512 * 4);
        self.zeroBuf(self.enc6_hr, 2 * 5 * 512 * 4);
        self.zeroBuf(self.btn_h1, 2 * 5 * 256 * 4);
        self.zeroBuf(self.btn_h2, 2 * 5 * 256 * 4);
        self.zeroBuf(self.dec_in_h1, 2 * 5 * 512 * 4);
        self.zeroBuf(self.dec_in_h2, 2 * 5 * 512 * 4);
        self.zeroBuf(self.dec0_ht, 3 * 5 * 512 * 4);
        self.zeroBuf(self.dec0_h3, 2 * 5 * 1024 * 4);
        for (0..2) |grp| {
            self.zeroBuf(self.enc_base_hist[grp], 6 * 480 * 2 * 4);
            self.zeroBuf(self.dec_out_hist[grp], 6 * 480 * 64 * 4);
            for (0..6) |i| {
                const eb = enc_blocks[i];
                self.zeroBuf(self.enc_h3[grp][i], 2 * eb.f_in * eb.c_in * 4);
                self.zeroBuf(self.enc_hr[grp][i], (eb.kt - eb.st) * eb.f_in * eb.c_in * 4);
                const db = dec_blocks[i + 1];
                self.zeroBuf(self.dec_ht[grp][i], (db.kt - 1) * db.f_in * db.c_in * 4);
                self.zeroBuf(self.dec_h3[grp][i], 2 * db.f_out * db.c_out * 4);
            }
        }
    }

    fn runConv(self: *SpectroStream, x: u64, hist: u64, pair: wts.ConvPair, y: u64, sp: k.Conv2dSpec) void {
        k.conv2dCausal(self.g, x, hist, pair.w, pair.b, y, sp);
        k.shiftHist(self.g, hist, x, sp.hist_len, sp.t_in, sp.f_in * sp.c_in);
    }

    fn runConvT(self: *SpectroStream, x: u64, hist: u64, pair: wts.ConvPair, y: u64, sp: k.Conv2dSpec) void {
        k.conv2dTranspose(self.g, x, hist, pair.w, pair.b, y, sp);
        k.shiftHist(self.g, hist, x, sp.hist_len, sp.t_in, sp.f_in * sp.c_in);
    }

    /// Encode one 40 ms stereo frame (1920 samples @ 48 kHz) into 8 RVQ tokens [0..1023] in 1 command buffer.
    pub fn encodeFrame(self: *SpectroStream, pcm: *const [cfg.samples_per_frame][2]f32) ![cfg.num_input_rvq_levels]u32 {
        var spec: [4][stft_mod.num_bins][4]f32 = undefined;
        self.stft.stepFrame(pcm, &spec);
        for (0..2) |grp| {
            const dst = self.g.hostTyped(f32, self.grp_in[grp], 4 * 480 * 2);
            for (0..4) |t| for (0..480) |f| {
                dst[(t * 480 + f) * 2 + 0] = spec[t][f][grp * 2 + 0];
                dst[(t * 480 + f) * 2 + 1] = spec[t][f][grp * 2 + 1];
            };
        }
        // Run both stereo channel groups sequentially in 1 GPU command buffer -> grp_out[0..1], then concat on GPU.
        for (0..2) |grp| {
            self.runConv(self.grp_in[grp], self.enc_base_hist[grp], self.w.enc[0], self.buf_b, .{
                .t_in = 4,
                .t_out = 4,
                .f_in = 480,
                .f_out = 480,
                .c_in = 2,
                .c_out = 32,
                .kt = 7,
                .kf = 7,
                .st = 1,
                .sf = 1,
                .pad_f = 3,
                .hist_len = 6,
            });
            var cur = self.buf_b;
            var alt = self.buf_a;
            for (0..6) |i| {
                const b = enc_blocks[i];
                const out_dst = if (i == 5) self.grp_out[grp] else alt;
                self.runConv(cur, self.enc_h3[grp][i], self.w.enc[b.w_idx], self.buf_c, .{
                    .t_in = b.t_in,
                    .t_out = b.t_in,
                    .f_in = b.f_in,
                    .f_out = b.f_in,
                    .c_in = b.c_in,
                    .c_out = b.c_in,
                    .kt = 3,
                    .kf = 3,
                    .st = 1,
                    .sf = 1,
                    .pad_f = 1,
                    .hist_len = 2,
                    .pre_elu = true,
                });
                self.runConv(self.buf_c, self.enc_hr[grp][i], self.w.enc[b.w_idx + 1], out_dst, .{
                    .t_in = b.t_in,
                    .t_out = b.t_out,
                    .f_in = b.f_in,
                    .f_out = b.f_out,
                    .c_in = b.c_in,
                    .c_out = b.c_out,
                    .kt = b.kt,
                    .kf = b.kf,
                    .st = b.st,
                    .sf = b.sf,
                    .pad_f = padF(b.kf, b.sf),
                    .hist_len = b.kt - b.st,
                    .pre_elu = true,
                });
                const sc_w: ?u64 = if (b.has_sc) self.w.enc[b.w_idx + 2].w else null;
                const sc_b: ?u64 = if (b.has_sc) self.w.enc[b.w_idx + 2].b else null;
                k.shortcutDown(self.g, cur, sc_w, sc_b, out_dst, b.t_in, b.t_out, b.f_in, b.f_out, b.c_in, b.c_out, b.st, b.sf);
                const tmp = cur;
                cur = alt;
                alt = tmp;
            }
        }
        k.stereoConcat(self.g, self.grp_out[0], self.grp_out[1], self.buf_a, 2 * 5, 256);
        // encoder_6 -> bottleneck -> output_convs -> 8-level RVQ encode.
        const b6 = enc_blocks[6];
        self.runConv(self.buf_a, self.enc6_h3, self.w.enc[b6.w_idx], self.buf_c, .{
            .t_in = 2,
            .t_out = 2,
            .f_in = 5,
            .f_out = 5,
            .c_in = 512,
            .c_out = 512,
            .kt = 3,
            .kf = 3,
            .st = 1,
            .sf = 1,
            .pad_f = 1,
            .hist_len = 2,
            .pre_elu = true,
        });
        self.runConv(self.buf_c, self.enc6_hr, self.w.enc[b6.w_idx + 1], self.buf_b, .{
            .t_in = 2,
            .t_out = 1,
            .f_in = 5,
            .f_out = 5,
            .c_in = 512,
            .c_out = 256,
            .kt = 4,
            .kf = 3,
            .st = 2,
            .sf = 1,
            .pad_f = 1,
            .hist_len = 2,
            .pre_elu = true,
        });
        k.shortcutDown(self.g, self.buf_a, self.w.enc[b6.w_idx + 2].w, self.w.enc[b6.w_idx + 2].b, self.buf_b, 2, 1, 5, 5, 512, 256, 2, 1);
        // bottleneck (indices 19, 20).
        self.runConv(self.buf_b, self.btn_h1, self.w.enc[19], self.buf_c, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 5,
            .f_out = 5,
            .c_in = 256,
            .c_out = 256,
            .kt = 3,
            .kf = 3,
            .st = 1,
            .sf = 1,
            .pad_f = 1,
            .hist_len = 2,
            .pre_elu = true,
        });
        self.runConv(self.buf_c, self.btn_h2, self.w.enc[20], self.buf_a, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 5,
            .f_out = 5,
            .c_in = 256,
            .c_out = 256,
            .kt = 3,
            .kf = 3,
            .st = 1,
            .sf = 1,
            .pad_f = 1,
            .hist_len = 2,
            .pre_elu = true,
        });
        k.shortcutDown(self.g, self.buf_b, null, null, self.buf_a, 1, 1, 5, 5, 256, 256, 1, 1);
        // output_convs (indices 21=last, 22=b1, 23=b2) over flattened [1, 1, 1280].
        k.conv2dCausal(self.g, self.buf_a, self.buf_a, self.w.enc[21].w, self.w.enc[21].b, self.latent, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 1,
            .f_out = 1,
            .c_in = 1280,
            .c_out = 256,
            .kt = 1,
            .kf = 1,
            .st = 1,
            .sf = 1,
            .pad_f = 0,
            .hist_len = 0,
        });
        k.conv2dCausal(self.g, self.buf_a, self.buf_a, self.w.enc[22].w, self.w.enc[22].b, self.buf_c, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 1,
            .f_out = 1,
            .c_in = 1280,
            .c_out = 1280,
            .kt = 1,
            .kf = 1,
            .st = 1,
            .sf = 1,
            .pad_f = 0,
            .hist_len = 0,
            .pre_elu = true,
        });
        k.conv2dCausal(self.g, self.buf_c, self.buf_c, self.w.enc[23].w, self.w.enc[23].b, self.latent, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 1,
            .f_out = 1,
            .c_in = 1280,
            .c_out = 256,
            .kt = 1,
            .kf = 1,
            .st = 1,
            .sf = 1,
            .pad_f = 0,
            .hist_len = 0,
            .pre_elu = true,
            .add_res = true,
        });
        k.rvqEncode(self.g, self.latent, self.w.quantizer, self.codes_out, cfg.num_input_rvq_levels, cfg.codebook_size, cfg.quantizer_dim);
        try self.g.flush();
        var out: [cfg.num_input_rvq_levels]u32 = undefined;
        @memcpy(&out, self.g.hostTyped(u32, self.codes_out, cfg.num_input_rvq_levels));
        return out;
    }

    /// Decode 12 RVQ tokens [0..1023] into one 40 ms stereo audio frame (1920 samples @ 48 kHz).
    pub fn decodeFrame(self: *SpectroStream, codes: *const [cfg.num_output_rvq_levels]u32, out_pcm: *[cfg.samples_per_frame][2]f32) !void {
        @memcpy(self.g.hostTyped(u32, self.codes_in, cfg.num_output_rvq_levels), codes);
        k.rvqDecode(self.g, self.codes_in, self.w.quantizer, self.latent, cfg.num_output_rvq_levels, cfg.codebook_size, cfg.quantizer_dim);
        // input_layer (indices 0=first, 1=b1, 2=b2): [1, 1, 256] -> [1, 5, 512].
        k.conv2dCausal(self.g, self.latent, self.latent, self.w.dec[0].w, self.w.dec[0].b, self.buf_a, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 1,
            .f_out = 1,
            .c_in = 256,
            .c_out = 2560,
            .kt = 1,
            .kf = 1,
            .st = 1,
            .sf = 1,
            .pad_f = 0,
            .hist_len = 0,
        });
        k.conv2dCausal(self.g, self.latent, self.latent, self.w.dec[1].w, self.w.dec[1].b, self.buf_c, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 1,
            .f_out = 1,
            .c_in = 256,
            .c_out = 2560,
            .kt = 1,
            .kf = 1,
            .st = 1,
            .sf = 1,
            .pad_f = 0,
            .hist_len = 0,
        });
        k.conv2dCausal(self.g, self.buf_c, self.buf_c, self.w.dec[2].w, self.w.dec[2].b, self.buf_a, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 1,
            .f_out = 1,
            .c_in = 2560,
            .c_out = 2560,
            .kt = 1,
            .kf = 1,
            .st = 1,
            .sf = 1,
            .pad_f = 0,
            .hist_len = 0,
            .pre_elu = true,
            .add_res = true,
        });
        // input_layers_residual_unit (indices 3=3x3, 4=3x3_a; transposed unit runs 3x3_a then 3x3).
        self.runConv(self.buf_a, self.dec_in_h1, self.w.dec[4], self.buf_c, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 5,
            .f_out = 5,
            .c_in = 512,
            .c_out = 512,
            .kt = 3,
            .kf = 3,
            .st = 1,
            .sf = 1,
            .pad_f = 1,
            .hist_len = 2,
            .pre_elu = true,
        });
        self.runConv(self.buf_c, self.dec_in_h2, self.w.dec[3], self.buf_b, .{
            .t_in = 1,
            .t_out = 1,
            .f_in = 5,
            .f_out = 5,
            .c_in = 512,
            .c_out = 512,
            .kt = 3,
            .kf = 3,
            .st = 1,
            .sf = 1,
            .pad_f = 1,
            .hist_len = 2,
            .pre_elu = true,
        });
        k.shortcutUp(self.g, self.buf_a, null, null, self.buf_b, 1, 1, 5, 5, 512, 512, 1, 1);
        // decoder_0 (ungrouped): [1, 5, 512] -> [2, 5, 1024].
        const d0 = dec_blocks[0];
        self.runConvT(self.buf_b, self.dec0_ht, self.w.dec[d0.w_idx], self.buf_c, .{
            .t_in = 1,
            .t_out = 2,
            .f_in = 5,
            .f_out = 5,
            .c_in = 512,
            .c_out = 1024,
            .kt = 4,
            .kf = 3,
            .st = 2,
            .sf = 1,
            .pad_f = 1,
            .hist_len = 3,
            .pre_elu = true,
        });
        self.runConv(self.buf_c, self.dec0_h3, self.w.dec[d0.w_idx + 1], self.buf_a, .{
            .t_in = 2,
            .t_out = 2,
            .f_in = 5,
            .f_out = 5,
            .c_in = 1024,
            .c_out = 1024,
            .kt = 3,
            .kf = 3,
            .st = 1,
            .sf = 1,
            .pad_f = 1,
            .hist_len = 2,
            .pre_elu = true,
        });
        k.shortcutUp(self.g, self.buf_b, self.w.dec[d0.w_idx + 2].w, self.w.dec[d0.w_idx + 2].b, self.buf_a, 1, 2, 5, 5, 512, 1024, 2, 1);
        // Split [2, 5, 1024] -> 2 x [2, 5, 512] on GPU and run decoder_1..6 + output_layer in 1 command buffer.
        k.stereoSplit(self.g, self.buf_a, self.grp_out[0], self.grp_out[1], 2 * 5, 512);
        for (0..2) |grp| {
            var cur = self.grp_out[grp];
            var alt = self.buf_a;
            var next_alt = self.buf_b;
            for (0..6) |i| {
                const db = dec_blocks[i + 1];
                self.runConvT(cur, self.dec_ht[grp][i], self.w.dec[db.w_idx], self.buf_c, .{
                    .t_in = db.t_in,
                    .t_out = db.t_out,
                    .f_in = db.f_in,
                    .f_out = db.f_out,
                    .c_in = db.c_in,
                    .c_out = db.c_out,
                    .kt = db.kt,
                    .kf = db.kf,
                    .st = db.st,
                    .sf = db.sf,
                    .pad_f = padF(db.kf, db.sf),
                    .hist_len = db.kt - 1,
                    .pre_elu = true,
                });
                self.runConv(self.buf_c, self.dec_h3[grp][i], self.w.dec[db.w_idx + 1], alt, .{
                    .t_in = db.t_out,
                    .t_out = db.t_out,
                    .f_in = db.f_out,
                    .f_out = db.f_out,
                    .c_in = db.c_out,
                    .c_out = db.c_out,
                    .kt = 3,
                    .kf = 3,
                    .st = 1,
                    .sf = 1,
                    .pad_f = 1,
                    .hist_len = 2,
                    .pre_elu = true,
                });
                const sc_w: ?u64 = if (db.has_sc) self.w.dec[db.w_idx + 2].w else null;
                const sc_b: ?u64 = if (db.has_sc) self.w.dec[db.w_idx + 2].b else null;
                k.shortcutUp(self.g, cur, sc_w, sc_b, alt, db.t_in, db.t_out, db.f_in, db.f_out, db.c_in, db.c_out, db.st, db.sf);
                cur = alt;
                alt = next_alt;
                next_alt = cur;
            }
            // output_layer/base_conv_last (index 23): pre-ELU + 7x7 [4, 480, 64] -> grp_in[grp] [4, 480, 2].
            self.runConv(cur, self.dec_out_hist[grp], self.w.dec[23], self.grp_in[grp], .{
                .t_in = 4,
                .t_out = 4,
                .f_in = 480,
                .f_out = 480,
                .c_in = 64,
                .c_out = 2,
                .kt = 7,
                .kf = 7,
                .st = 1,
                .sf = 1,
                .pad_f = 3,
                .hist_len = 6,
                .pre_elu = true,
            });
        }
        k.stereoConcat(self.g, self.grp_in[0], self.grp_in[1], self.spec_buf, 4 * 480, 2);
        try self.g.flush();
        const spec_flat: *const [4][stft_mod.num_bins][4]f32 = @ptrCast(self.g.hostTyped(f32, self.spec_buf, 4 * 480 * 4).ptr);
        self.istft.stepFrame(spec_flat, out_pcm);
    }
};
