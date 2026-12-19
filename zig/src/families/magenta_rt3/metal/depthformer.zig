//! Streaming Metal Depthformer runner: encodes one 40 ms MRT3 step (encoder + temporal + 12 depth steps) in 1 CB.
const std = @import("std");
const cfg = @import("../config.zig");
const gpu = @import("gpu.zig");
const k = @import("kernels.zig");
const wts = @import("weights.zig");

const Gpu = gpu.Gpu;

pub const KvPair = struct { k: u64, v: u64 };

pub const Depthformer = struct {
    gpa: std.mem.Allocator,
    g: *Gpu,
    w: *const wts.DepthformerWeights,
    c: cfg.Config,
    enc_kv: []KvPair,
    tmp_self_kv: []KvPair,
    tmp_cross_kv: []KvPair,
    dep_kv: []KvPair,
    mulan_ids_buf: u64,
    reg_ids_buf: u64,
    prev_ids_buf: u64,
    out_codes_buf: u64,
    out_ids_buf: u64,
    mulan_sum: u64,
    mulan_proj: u64,
    reg_mean: u64,
    enc_h: u64,
    enc_out: u64,
    tmp_h: u64,
    dep_h: u64,
    dep_embed: u64,
    norm_buf: u64,
    q_buf: u64,
    q_rot: u64,
    k_buf: u64,
    v_buf: u64,
    attn_out: u64,
    sub_out: u64,
    ffn_mid: u64,
    logits_buf: u64,
    step_idx: usize = 0,

    pub fn init(gpa: std.mem.Allocator, g: *Gpu, w: *const wts.DepthformerWeights) !Depthformer {
        const c = w.c;
        const enc_kv = try gpa.alloc(KvPair, c.encoder_layers);
        errdefer gpa.free(enc_kv);
        const tmp_self_kv = try gpa.alloc(KvPair, c.temporal_layers);
        errdefer gpa.free(tmp_self_kv);
        const tmp_cross_kv = try gpa.alloc(KvPair, c.temporal_layers);
        errdefer gpa.free(tmp_cross_kv);
        const dep_kv = try gpa.alloc(KvPair, c.depth_layers);
        errdefer gpa.free(dep_kv);

        const kv_bytes = c.window * c.model_dim * 2;
        const dep_kv_bytes = c.output_codebooks * c.depth_dim * 2;
        for (enc_kv) |*p| p.* = .{ .k = try g.alloc(kv_bytes), .v = try g.alloc(kv_bytes) };
        for (tmp_self_kv) |*p| p.* = .{ .k = try g.alloc(kv_bytes), .v = try g.alloc(kv_bytes) };
        for (tmp_cross_kv) |*p| p.* = .{ .k = try g.alloc(kv_bytes), .v = try g.alloc(kv_bytes) };
        for (dep_kv) |*p| p.* = .{ .k = try g.alloc(dep_kv_bytes), .v = try g.alloc(dep_kv_bytes) };

        const max_d = @max(c.model_dim, c.depth_dim);
        const max_ffn = @max(c.ffn_dim, c.depth_ffn_dim);
        var self = Depthformer{
            .gpa = gpa,
            .g = g,
            .w = w,
            .c = c,
            .enc_kv = enc_kv,
            .tmp_self_kv = tmp_self_kv,
            .tmp_cross_kv = tmp_cross_kv,
            .dep_kv = dep_kv,
            .mulan_ids_buf = try g.alloc(c.mulan_channels * 4),
            .reg_ids_buf = try g.alloc(c.regular_channels * 4),
            .prev_ids_buf = try g.alloc(c.output_codebooks * 4),
            .out_codes_buf = try g.alloc(c.output_codebooks * 4),
            .out_ids_buf = try g.alloc(c.output_codebooks * 4),
            .mulan_sum = try g.alloc(c.mulan_dim * 2),
            .mulan_proj = try g.alloc(c.model_dim * 2),
            .reg_mean = try g.alloc(c.model_dim * 2),
            .enc_h = try g.alloc(c.model_dim * 2),
            .enc_out = try g.alloc(c.model_dim * 2),
            .tmp_h = try g.alloc(c.model_dim * 2),
            .dep_h = try g.alloc(c.depth_dim * 2),
            .dep_embed = try g.alloc(c.model_dim * 2),
            .norm_buf = try g.alloc(max_d * 2),
            .q_buf = try g.alloc(max_d * 2),
            .q_rot = try g.alloc(max_d * 2),
            .k_buf = try g.alloc(max_d * 2),
            .v_buf = try g.alloc(max_d * 2),
            .attn_out = try g.alloc(max_d * 2),
            .sub_out = try g.alloc(max_d * 2),
            .ffn_mid = try g.alloc(max_ffn * 2),
            .logits_buf = try g.alloc(c.codebook_size * 4),
        };
        try self.reset();
        return self;
    }

    pub fn deinit(self: *Depthformer) void {
        self.gpa.free(self.enc_kv);
        self.gpa.free(self.tmp_self_kv);
        self.gpa.free(self.tmp_cross_kv);
        self.gpa.free(self.dep_kv);
    }

    /// Reset streaming KV ring buffers and previous-frame SOS tokens to initial state.
    pub fn reset(self: *Depthformer) !void {
        try self.g.flush();
        self.step_idx = 0;
        const prev = self.g.hostTyped(u32, self.prev_ids_buf, self.c.output_codebooks);
        @memset(prev, @intCast(cfg.sos_id));
    }

    fn runSelfAttn(
        self: *Depthformer,
        h_buf: u64,
        aw: wts.AttnWeights,
        kv: KvPair,
        dim: usize,
        heads: usize,
        hd: usize,
        window: usize,
        pos: usize,
        dad_rate: f32,
        dad_alpha: f32,
    ) void {
        const g = self.g;
        k.rmsNorm(g, h_buf, aw.pre_norm, self.norm_buf, dim, self.c.norm_eps);
        k.gemv(g, aw.q_proj, self.norm_buf, 0, self.q_buf, dim, dim, 0, .{});
        k.gemv(g, aw.k_proj, self.norm_buf, 0, self.k_buf, dim, dim, 0, .{});
        k.gemv(g, aw.v_proj, self.norm_buf, 0, self.v_buf, dim, dim, 0, .{});
        k.ropeKvWrite(g, self.q_buf, self.k_buf, self.v_buf, self.q_rot, kv.k, kv.v, heads, hd, window, pos, .self_qkv, self.c.rope_theta);
        k.localAttn(g, self.q_rot, kv.k, kv.v, aw.sinks, self.attn_out, heads, hd, window, pos, dad_rate, dad_alpha);
        k.gemv(g, aw.o_proj, self.attn_out, 0, self.sub_out, dim, dim, 0, .{});
        k.postNormAdd(g, h_buf, self.sub_out, aw.post_norm, dim, self.c.norm_eps);
    }

    fn runCrossAttn(self: *Depthformer, h_buf: u64, src_buf: u64, aw: wts.AttnWeights, kv: KvPair, pos: usize) void {
        const g = self.g;
        const d = self.c.model_dim;
        k.rmsNorm(g, h_buf, aw.pre_norm, self.norm_buf, d, self.c.norm_eps);
        k.gemv(g, aw.q_proj, self.norm_buf, 0, self.q_buf, d, d, 0, .{});
        k.gemv(g, aw.k_proj, src_buf, 0, self.k_buf, d, d, 0, .{});
        k.gemv(g, aw.v_proj, src_buf, 0, self.v_buf, d, d, 0, .{});
        k.ropeKvWrite(g, self.q_buf, self.k_buf, self.v_buf, self.q_rot, kv.k, kv.v, self.c.num_heads, self.c.head_dim, self.c.window, pos, .self_qkv, self.c.rope_theta);
        k.localAttn(g, self.q_rot, kv.k, kv.v, aw.sinks, self.attn_out, self.c.num_heads, self.c.head_dim, self.c.window, pos, 0.0, 1.0);
        k.gemv(g, aw.o_proj, self.attn_out, 0, self.sub_out, d, d, 0, .{});
        k.postNormAdd(g, h_buf, self.sub_out, aw.post_norm, d, self.c.norm_eps);
    }

    fn runFfn(self: *Depthformer, h_buf: u64, fw: wts.FfnWeights, dim: usize, ffn_dim: usize) void {
        const g = self.g;
        k.rmsNorm(g, h_buf, fw.pre_norm, self.norm_buf, dim, self.c.norm_eps);
        k.gemv(g, fw.w1, self.norm_buf, fw.b1, self.ffn_mid, dim, ffn_dim, 0, .{ .bias = true, .gelu = true });
        k.gemv(g, fw.w2, self.ffn_mid, fw.b2, self.sub_out, ffn_dim, dim, 0, .{ .bias = true });
        k.postNormAdd(g, h_buf, self.sub_out, fw.post_norm, dim, self.c.norm_eps);
    }

    /// Run one full 25 Hz streaming frame inside a single Metal command buffer and return sampled RVQ codes.
    pub fn step(
        self: *Depthformer,
        mulan_ids: []const u32,
        regular_ids: []const u32,
        sampling: cfg.Sampling,
        forced_codes: ?[]const i32,
        out_codes: []u32,
    ) !void {
        const c = self.c;
        const g = self.g;
        const pos = self.step_idx;
        @memcpy(g.hostTyped(u32, self.mulan_ids_buf, c.mulan_channels), mulan_ids[0..c.mulan_channels]);
        @memcpy(g.hostTyped(u32, self.reg_ids_buf, c.regular_channels), regular_ids[0..c.regular_channels]);

        // 1. Branched encoder embedding: 0.5 * (adapter(sum(mulan)) + mean(regular)).
        k.embedReduce(g, self.mulan_ids_buf, self.w.mulan_embed, self.mulan_sum, c.mulan_dim, c.mulan_channels, 1.0);
        k.gemv(g, self.w.mulan_adapter, self.mulan_sum, 0, self.mulan_proj, c.mulan_dim, c.model_dim, 0, .{});
        k.embedReduce(g, self.reg_ids_buf, self.w.regular_embed, self.reg_mean, c.model_dim, c.regular_channels, 1.0 / @as(f32, @floatFromInt(c.regular_channels)));
        k.branchMean(g, self.mulan_proj, self.reg_mean, self.enc_h, c.model_dim);

        // 2. Streaming encoder (10 layers, W=50, sink_scalars) + FP32 encoder_ln.
        for (self.w.encoder, 0..) |layer, l| {
            self.runSelfAttn(self.enc_h, layer.self_attn, self.enc_kv[l], c.model_dim, c.num_heads, c.head_dim, c.window, pos, 0.0, 1.0);
            self.runFfn(self.enc_h, layer.ffn, c.model_dim, c.ffn_dim);
        }
        k.layerNormF32(g, self.enc_h, self.w.encoder_ln_scale, self.w.encoder_ln_bias, self.enc_out, c.model_dim, c.norm_eps);

        // 3. Temporal decoder (10 layers, W=50, self-attn with DAD + cross-attn over enc_out, no final norm).
        const dec_scale = c.embedScale();
        k.embedReduce(g, self.prev_ids_buf, self.w.decoder_embed, self.tmp_h, c.model_dim, c.output_codebooks, dec_scale / @as(f32, @floatFromInt(c.output_codebooks)));
        for (self.w.temporal, 0..) |layer, l| {
            self.runSelfAttn(self.tmp_h, layer.self_attn, self.tmp_self_kv[l], c.model_dim, c.num_heads, c.head_dim, c.window, pos, c.dad_rate, sampling.dropout_alpha);
            self.runCrossAttn(self.tmp_h, self.enc_out, layer.cross_attn.?, self.tmp_cross_kv[l], pos);
            self.runFfn(self.tmp_h, layer.ffn, c.model_dim, c.ffn_dim);
        }

        // 4. Depth decoder: 12 AR micro-steps in one command buffer (zero CPU syncs between RVQ levels).
        const frame_seed = sampling.seed ^ (@as(u64, pos) * 0x9E3779B97F4A7C15);
        for (0..c.output_codebooks) |r| {
            const src_vec = if (r == 0) self.tmp_h else blk: {
                k.embedOne(g, self.out_ids_buf, self.w.decoder_embed, self.dep_embed, c.model_dim, r - 1, dec_scale);
                break :blk self.dep_embed;
            };
            k.gemv(g, self.w.depth_adapter, src_vec, 0, self.dep_h, c.model_dim, c.depth_dim, 0, .{});
            for (self.w.depth, 0..) |layer, l| {
                self.runSelfAttn(self.dep_h, layer.self_attn, self.dep_kv[l], c.depth_dim, c.depth_heads, c.depth_head_dim, c.output_codebooks, r, 0.0, 1.0);
                self.runFfn(self.dep_h, layer.ffn, c.depth_dim, c.depth_ffn_dim);
            }
            k.layerNormF32(g, self.dep_h, self.w.depth_ln_scale, self.w.depth_ln_bias, self.norm_buf, c.depth_dim, c.norm_eps);
            const row_off = c.reserved_tokens + r * c.codebook_size;
            k.gemv(g, self.w.to_logits_w, self.norm_buf, self.w.to_logits_b, self.logits_buf, c.depth_dim, c.codebook_size, row_off, .{ .bias = true, .f32out = true });
            const forced = if (forced_codes) |fc| fc[r] else cfg.forced_use_sample;
            k.sampleRvq(g, self.logits_buf, self.out_codes_buf, self.out_ids_buf, c.codebook_size, r, c.reserved_tokens, sampling.top_k, sampling.temperature, c.softcap, forced, frame_seed);
        }
        k.copyU32(g, self.out_ids_buf, self.prev_ids_buf, c.output_codebooks);
        try g.flush();
        @memcpy(out_codes[0..c.output_codebooks], g.hostTyped(u32, self.out_codes_buf, c.output_codebooks));
        self.step_idx += 1;
    }
};
