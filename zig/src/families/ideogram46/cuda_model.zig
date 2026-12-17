//! Ideogram 4.6 dev 34-layer Single-Stream Flow-Matching DiT on CUDA (sm_121): BF16 + 1-pass NVFP4 + D=256 MXFP8 FA2.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const wts = @import("cuda_weights.zig");
const ks = @import("cuda_kernels.zig");
const fp4 = @import("cuda_nvfp4.zig");

const H = cfg.hidden;
const F = cfg.mlp_width;
const D = cfg.head_dim;
const heads = cfg.heads;
const A = cfg.adaln_dim;

pub fn seconds() f64 {
    const c = @import("sys").c;
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: ks.Kernels,
    qk: fp4.QuantKernels,
    gemms: cuda.vit.Gemms,
    fp4_gemms: fp4.Fp4Gemms,
    w: *wts.Weights,

    max_l: usize = 0,
    max_cond: usize = 0,
    step_has_delayed_amax: bool = false,
    amax_ping: usize = 0,
    delayed_amax_buf: cuda.DeviceBuffer, // 2 * 136 u32 (4 slots/layer: qkv, out, w13, w2)

    inv_freq_buf: cuda.DeviceBuffer, // [128] f32
    t_emb_in: cuda.DeviceBuffer, // [H] bf16
    t_mlp_1: cuda.DeviceBuffer, // [H] bf16
    t_mlp_2: cuda.DeviceBuffer, // [H] bf16
    adaln_in: cuda.DeviceBuffer, // [A] bf16
    adaln_silu: cuda.DeviceBuffer, // [A] bf16
    mod_buf: cuda.DeviceBuffer, // [4*H] bf16
    final_scale: cuda.DeviceBuffer, // [H] bf16

    amax_u32_buf: cuda.DeviceBuffer,
    t_act_buf: cuda.DeviceBuffer,
    alpha_buf: cuda.DeviceBuffer,
    fp4_q_buf: cuda.DeviceBuffer,
    fp4_s_buf: cuda.DeviceBuffer,

    llm_feat_dev: cuda.DeviceBuffer,
    llm_norm_dev: cuda.DeviceBuffer,
    llm_proj_dev: cuda.DeviceBuffer,
    ind_dev: cuda.DeviceBuffer,
    pos_ids_dev: cuda.DeviceBuffer,
    cos_dev: cuda.DeviceBuffer,
    sin_dev: cuda.DeviceBuffer,
    ref_lat_f32_dev: cuda.DeviceBuffer,
    ref_lat_bf16_dev: cuda.DeviceBuffer,
    ref_proj_dev: cuda.DeviceBuffer,
    cond_bias_dev: cuda.DeviceBuffer,

    z_f32_dev: cuda.DeviceBuffer,
    x_lat_dev: cuda.DeviceBuffer,
    x_proj_dev: cuda.DeviceBuffer,
    h_buf: cuda.DeviceBuffer,
    xn_buf: cuda.DeviceBuffer,
    qkv_buf: cuda.DeviceBuffer,
    q_buf: cuda.DeviceBuffer,
    k_buf: cuda.DeviceBuffer,
    v_buf: cuda.DeviceBuffer,
    k_fp8_buf: cuda.DeviceBuffer,
    k_sc_buf: cuda.DeviceBuffer,
    v_fp8_buf: cuda.DeviceBuffer,
    v_sc_buf: cuda.DeviceBuffer,
    attn_out: cuda.DeviceBuffer,
    proj_buf: cuda.DeviceBuffer,
    w13_out_buf: cuda.DeviceBuffer,
    act_buf: cuda.DeviceBuffer,
    final_norm_out: cuda.DeviceBuffer,
    final_out: cuda.DeviceBuffer,
    v_f32_dev: cuda.DeviceBuffer,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dit_dir: []const u8, precision: fp4.Precision) !*Model {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var k = try ks.Kernels.load(d);
        errdefer k.unload();
        var qk = try fp4.QuantKernels.load(d);
        errdefer qk.unload();
        var gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer gemms.deinit();
        var fp4_gemms = try fp4.Fp4Gemms.init(gpa, d, &gemms.lt);
        errdefer fp4_gemms.deinit();

        const weights = try wts.load(gpa, io, d, stream, dit_dir, precision, &qk);
        errdefer weights.deinit();

        var inv_freq: [cfg.rope_half]f32 = undefined;
        for (0..cfg.rope_half) |j| {
            const p = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(D));
            inv_freq[j] = @floatCast(1.0 / std.math.pow(f64, cfg.rope_theta, p));
        }
        const inv_buf = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&inv_freq));
        errdefer {
            var b = inv_buf;
            b.free();
        }

        const empty = cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        const m = try gpa.create(Model);
        m.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .qk = qk,
            .gemms = gemms,
            .fp4_gemms = fp4_gemms,
            .w = weights,
            .delayed_amax_buf = try cuda.DeviceBuffer.alloc(d, 2 * cfg.layers * 4 * 4),
            .inv_freq_buf = inv_buf,
            .t_emb_in = try cuda.DeviceBuffer.alloc(d, H * 2),
            .t_mlp_1 = try cuda.DeviceBuffer.alloc(d, H * 2),
            .t_mlp_2 = try cuda.DeviceBuffer.alloc(d, H * 2),
            .adaln_in = try cuda.DeviceBuffer.alloc(d, A * 2),
            .adaln_silu = try cuda.DeviceBuffer.alloc(d, A * 2),
            .mod_buf = try cuda.DeviceBuffer.alloc(d, cfg.layers * 4 * H * 2),
            .final_scale = try cuda.DeviceBuffer.alloc(d, H * 2),
            .amax_u32_buf = try cuda.DeviceBuffer.alloc(d, 4),
            .t_act_buf = try cuda.DeviceBuffer.alloc(d, 4),
            .alpha_buf = try cuda.DeviceBuffer.alloc(d, 4),
            .fp4_q_buf = empty,
            .fp4_s_buf = empty,
            .llm_feat_dev = empty,
            .llm_norm_dev = empty,
            .llm_proj_dev = empty,
            .ind_dev = empty,
            .pos_ids_dev = empty,
            .cos_dev = empty,
            .sin_dev = empty,
            .ref_lat_f32_dev = empty,
            .ref_lat_bf16_dev = empty,
            .ref_proj_dev = empty,
            .cond_bias_dev = empty,
            .z_f32_dev = empty,
            .x_lat_dev = empty,
            .x_proj_dev = empty,
            .h_buf = empty,
            .xn_buf = empty,
            .qkv_buf = empty,
            .q_buf = empty,
            .k_buf = empty,
            .v_buf = empty,
            .k_fp8_buf = empty,
            .k_sc_buf = empty,
            .v_fp8_buf = empty,
            .v_sc_buf = empty,
            .attn_out = empty,
            .proj_buf = empty,
            .w13_out_buf = empty,
            .act_buf = empty,
            .final_norm_out = empty,
            .final_out = empty,
            .v_f32_dev = empty,
        };
        m.fp4_gemms.lt = &m.gemms.lt;
        return m;
    }

    pub fn deinit(m: *Model) void {
        m.freeScratch();
        for ([_]*cuda.DeviceBuffer{
            &m.delayed_amax_buf, &m.inv_freq_buf, &m.t_emb_in, &m.t_mlp_1,     &m.t_mlp_2,
            &m.adaln_in,         &m.adaln_silu,   &m.mod_buf,  &m.final_scale, &m.amax_u32_buf,
            &m.t_act_buf,        &m.alpha_buf,
        }) |b| b.free();
        m.w.deinit();
        m.fp4_gemms.deinit();
        m.gemms.deinit();
        m.qk.unload();
        m.k.unload();
        m.stream.deinit();
        m.gpa.destroy(m);
    }

    fn freeScratch(m: *Model) void {
        for ([_]*cuda.DeviceBuffer{
            &m.fp4_q_buf,    &m.fp4_s_buf,
            &m.llm_feat_dev, &m.llm_norm_dev,
            &m.llm_proj_dev, &m.ind_dev,
            &m.pos_ids_dev,  &m.cos_dev,
            &m.sin_dev,      &m.cond_bias_dev,
            &m.z_f32_dev,    &m.x_lat_dev,
            &m.x_proj_dev,   &m.h_buf,
            &m.xn_buf,       &m.qkv_buf,
            &m.q_buf,        &m.k_buf,
            &m.v_buf,        &m.k_fp8_buf,
            &m.k_sc_buf,     &m.v_fp8_buf,
            &m.v_sc_buf,     &m.attn_out,
            &m.proj_buf,     &m.w13_out_buf,
            &m.act_buf,      &m.final_norm_out,
            &m.final_out,    &m.v_f32_dev,
        }) |b| b.free();
    }

    pub fn ensureScratch(m: *Model, cond_len: usize, l_total: usize) !void {
        if (l_total <= m.max_l and cond_len <= m.max_cond) return;
        m.freeScratch();
        const d = m.d;
        const l_pad = fp4.pad128(l_total);
        const tiles = (l_total + 63) / 64;
        const n_tok = l_total - cond_len;

        if (m.w.precision != .bf16) {
            m.fp4_q_buf = try cuda.DeviceBuffer.alloc(d, l_pad * (F / 2));
            m.fp4_s_buf = try cuda.DeviceBuffer.alloc(d, fp4.scaleBytes(l_pad, F));
            m.k_fp8_buf = try cuda.DeviceBuffer.alloc(d, heads * tiles * 64 * D);
            m.k_sc_buf = try cuda.DeviceBuffer.alloc(d, heads * tiles * 512);
            m.v_fp8_buf = try cuda.DeviceBuffer.alloc(d, heads * tiles * 64 * D);
            m.v_sc_buf = try cuda.DeviceBuffer.alloc(d, heads * tiles * 512);
        }
        m.llm_feat_dev = try cuda.DeviceBuffer.alloc(d, cond_len * cfg.llm_features_dim * 2);
        m.llm_norm_dev = try cuda.DeviceBuffer.alloc(d, cond_len * cfg.llm_features_dim * 2);
        m.llm_proj_dev = try cuda.DeviceBuffer.alloc(d, cond_len * H * 2);
        m.ref_lat_f32_dev = try cuda.DeviceBuffer.alloc(d, cond_len * cfg.ref_in_channels * 4);
        m.ref_lat_bf16_dev = try cuda.DeviceBuffer.alloc(d, cond_len * cfg.ref_in_channels * 2);
        m.ref_proj_dev = try cuda.DeviceBuffer.alloc(d, cond_len * H * 2);
        m.ind_dev = try cuda.DeviceBuffer.alloc(d, l_total * 4);
        m.pos_ids_dev = try cuda.DeviceBuffer.alloc(d, l_total * 3 * 4);
        m.cos_dev = try cuda.DeviceBuffer.alloc(d, l_total * cfg.rope_half * 4);
        m.sin_dev = try cuda.DeviceBuffer.alloc(d, l_total * cfg.rope_half * 4);
        m.cond_bias_dev = try cuda.DeviceBuffer.alloc(d, l_total * H * 2);

        m.z_f32_dev = try cuda.DeviceBuffer.alloc(d, n_tok * cfg.in_channels * 4);
        m.x_lat_dev = try cuda.DeviceBuffer.alloc(d, l_total * cfg.in_channels * 2);
        m.x_proj_dev = try cuda.DeviceBuffer.alloc(d, l_total * H * 2);
        m.h_buf = try cuda.DeviceBuffer.alloc(d, l_pad * H * 2);
        m.xn_buf = try cuda.DeviceBuffer.alloc(d, l_pad * H * 2);
        m.qkv_buf = try cuda.DeviceBuffer.alloc(d, l_pad * 3 * H * 2);
        m.q_buf = try cuda.DeviceBuffer.alloc(d, l_total * H * 2);
        m.k_buf = try cuda.DeviceBuffer.alloc(d, l_total * H * 2);
        m.v_buf = try cuda.DeviceBuffer.alloc(d, l_total * H * 2);
        m.attn_out = try cuda.DeviceBuffer.alloc(d, l_pad * H * 2);
        m.proj_buf = try cuda.DeviceBuffer.alloc(d, l_pad * H * 2);
        m.w13_out_buf = try cuda.DeviceBuffer.alloc(d, l_pad * 2 * F * 2);
        m.act_buf = try cuda.DeviceBuffer.alloc(d, l_pad * F * 2);
        m.final_norm_out = try cuda.DeviceBuffer.alloc(d, l_total * H * 2);
        m.final_out = try cuda.DeviceBuffer.alloc(d, l_total * cfg.in_channels * 2);
        m.v_f32_dev = try cuda.DeviceBuffer.alloc(d, n_tok * cfg.in_channels * 4);

        m.max_l = l_total;
        m.max_cond = cond_len;
    }

    pub fn prepareStatic(
        m: *Model,
        llm_features_dev_or_null: u64,
        llm_features_host_opt: ?[]const u8,
        text_len: usize,
        ref_latents_host_opt: ?[]align(1) const f32,
        ref_start: usize,
        indicator_host: []align(1) const i32,
        pos_ids_host: []align(1) const i32,
        cond_len: usize,
        l_total: usize,
    ) !void {
        try m.ensureScratch(cond_len, l_total);
        m.step_has_delayed_amax = false;
        m.amax_ping = 0;

        if (llm_features_host_opt) |host_bytes| {
            try m.llm_feat_dev.uploadAsync(0, host_bytes[0 .. text_len * cfg.llm_features_dim * 2], m.stream.handle);
        } else if (llm_features_dev_or_null != m.llm_feat_dev.ptr) {
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(m.llm_feat_dev.ptr, llm_features_dev_or_null, text_len * cfg.llm_features_dim * 2, m.stream.handle), "copy llm feat");
        }
        try m.ind_dev.uploadAsync(0, std.mem.sliceAsBytes(indicator_host), m.stream.handle);
        try m.pos_ids_dev.uploadAsync(0, std.mem.sliceAsBytes(pos_ids_host), m.stream.handle);

        try ks.buildMrope(&m.k, m.stream, m.pos_ids_dev.ptr, m.inv_freq_buf.ptr, m.cos_dev.ptr, m.sin_dev.ptr, l_total);
        try ks.rmsnorm(&m.k, m.stream, m.llm_feat_dev.ptr, m.w.llm_cond_norm, m.llm_norm_dev.ptr, text_len, cfg.llm_features_dim, cfg.cond_norm_eps);
        try m.gemms.run(m.stream, m.llm_norm_dev.ptr, m.w.llm_cond_proj_w, m.llm_proj_dev.ptr, text_len, H, cfg.llm_features_dim, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.llm_cond_proj_b, m.llm_proj_dev.ptr, text_len, H);

        var ref_proj_ptr: u64 = 0;
        if (ref_latents_host_opt) |rl| {
            const num_ref = cond_len - ref_start;
            if (num_ref > 0) {
                try m.ref_lat_f32_dev.uploadAsync(0, std.mem.sliceAsBytes(rl[0 .. num_ref * cfg.ref_in_channels]), m.stream.handle);
                try ks.f32ToBf16(&m.k, m.stream, m.ref_lat_f32_dev.ptr, m.ref_lat_bf16_dev.ptr, num_ref * cfg.ref_in_channels);
                const dst_off = m.ref_proj_dev.ptr + ref_start * H * 2;
                try m.gemms.run(m.stream, m.ref_lat_bf16_dev.ptr, m.w.ref_latent_proj_w, dst_off, num_ref, H, cfg.ref_in_channels, .bf16);
                try ks.addBias(&m.k, m.stream, m.w.ref_latent_proj_b, dst_off, num_ref, H);
                ref_proj_ptr = m.ref_proj_dev.ptr;
            }
        }

        try ks.prepareCondBias(&m.k, m.stream, m.llm_proj_dev.ptr, ref_proj_ptr, m.w.img_ind_emb, m.w.ref_ind_emb, m.ind_dev.ptr, m.cond_bias_dev.ptr, cond_len, l_total);
        try m.stream.synchronize();
    }

    fn runLinearFp4Quantized(m: *Model, x_bf16: u64, fp4_w: fp4.Fp4Weight, y_out: u64, m_rows: usize) !void {
        const m_pad = fp4.pad128(m_rows);
        try m.qk.runAbsmax(m.d, m.stream, x_bf16, m.amax_u32_buf.ptr, m_rows * fp4_w.k);
        try m.qk.runQuant(m.stream, x_bf16, m.amax_u32_buf.ptr, fp4_w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.t_act_buf.ptr, m.alpha_buf.ptr, 0, m_rows, fp4_w.k, m_pad);
        try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, fp4_w, m.alpha_buf.ptr, y_out, m_pad);
    }

    pub fn forwardStep(
        m: *Model,
        t_val: f32,
        cond_len: usize,
        l_total: usize,
        layer0_dump_host: ?[]f32,
    ) !void {
        const l_pad = fp4.pad128(l_total);
        const attn_scale = @as(f32, @floatCast(1.0 / @sqrt(@as(f64, D))));
        const prev_base: u64 = m.delayed_amax_buf.ptr + m.amax_ping * cfg.layers * 4 * 4;
        const next_base: u64 = m.delayed_amax_buf.ptr + (1 - m.amax_ping) * cfg.layers * 4 * 4;
        if (m.w.precision != .bf16) {
            try m.d.check(m.d.api.cuMemsetD32Async(next_base, 0, cfg.layers * 4, m.stream.handle), "zero next amax");
        }
        const use_delayed = (m.w.precision != .bf16) and m.step_has_delayed_amax;

        // 1. x_proj = input_proj(packed_z) + bias, h = cond_bias + mask * x_proj
        try ks.packZBf16(&m.k, m.stream, m.z_f32_dev.ptr, m.x_lat_dev.ptr, cond_len, l_total);
        try m.gemms.run(m.stream, m.x_lat_dev.ptr, m.w.input_proj_w, m.x_proj_dev.ptr, l_total, H, cfg.in_channels, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.input_proj_b, m.x_proj_dev.ptr, l_total, H);
        try ks.combineStepInput(&m.k, m.stream, m.x_proj_dev.ptr, m.cond_bias_dev.ptr, m.h_buf.ptr, cond_len, l_total);

        // 2. t_embedding + adaln_proj -> adaln_input [A]
        try ks.tSinusoidal(&m.k, m.stream, t_val, m.t_emb_in.ptr);
        try m.gemms.run(m.stream, m.t_emb_in.ptr, m.w.t_mlp_in_w, m.t_mlp_1.ptr, 1, H, H, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.t_mlp_in_b, m.t_mlp_1.ptr, 1, H);
        try ks.silu(&m.k, m.stream, m.t_mlp_1.ptr, m.t_mlp_1.ptr, H);
        try m.gemms.run(m.stream, m.t_mlp_1.ptr, m.w.t_mlp_out_w, m.t_mlp_2.ptr, 1, H, H, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.t_mlp_out_b, m.t_mlp_2.ptr, 1, H);
        try m.gemms.run(m.stream, m.t_mlp_2.ptr, m.w.adaln_proj_w, m.adaln_in.ptr, 1, A, H, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.adaln_proj_b, m.adaln_in.ptr, 1, A);
        try ks.silu(&m.k, m.stream, m.adaln_in.ptr, m.adaln_in.ptr, A);

        // Precompute all 34 adaln_mod vectors [layers, 4*H] + tanh gates
        for (0..cfg.layers) |i| {
            const b = m.w.blocks[i];
            const dst = m.mod_buf.ptr + i * 4 * H * 2;
            try m.gemms.run(m.stream, m.adaln_in.ptr, b.adaln_w, dst, 1, 4 * H, A, .bf16);
            try ks.addBias(&m.k, m.stream, b.adaln_b, dst, 1, 4 * H);
            try ks.modTanh(&m.k, m.stream, dst);
        }

        // 3. 34 Single-Stream Blocks (post-MLP i fused with pre-Attn i+1)
        for (0..cfg.layers) |i| {
            const b = m.w.blocks[i];
            const mod_i = m.mod_buf.ptr + i * 4 * H * 2;
            const s_msa = mod_i;
            const g_msa = mod_i + H * 2;
            const s_mlp = mod_i + 2 * H * 2;
            const g_mlp = mod_i + 3 * H * 2;

            // Pre-Attention: layer 0 runs standalone; layers 1..33 already fused into layer i-1 post-MLP!
            if (b.qkv_fp4) |qw| {
                const slot: usize = i * 4 + 0;
                const next_p = next_base + slot * 4;
                if (i == 0) {
                    if (use_delayed) {
                        try m.qk.runModRmsnormNvfp4(m.stream, m.h_buf.ptr, b.norm_1, s_msa, prev_base + slot * 4, qw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, next_p, l_total, l_pad, cfg.norm_eps);
                    } else {
                        try ks.modRmsnorm(&m.k, m.stream, m.h_buf.ptr, b.norm_1, s_msa, m.xn_buf.ptr, l_total, cfg.norm_eps);
                        try m.qk.runAbsmax(m.d, m.stream, m.xn_buf.ptr, next_p, l_total * H);
                        try m.qk.runQuant(m.stream, m.xn_buf.ptr, next_p, qw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.t_act_buf.ptr, m.alpha_buf.ptr, 0, l_total, H, l_pad);
                    }
                } else if (!use_delayed) {
                    try m.qk.runAbsmax(m.d, m.stream, m.xn_buf.ptr, next_p, l_total * H);
                    try m.qk.runQuant(m.stream, m.xn_buf.ptr, next_p, qw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.t_act_buf.ptr, m.alpha_buf.ptr, 0, l_total, H, l_pad);
                }
                try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, qw, m.alpha_buf.ptr, m.qkv_buf.ptr, l_pad);
            } else {
                if (i == 0) {
                    try ks.modRmsnorm(&m.k, m.stream, m.h_buf.ptr, b.norm_1, s_msa, m.xn_buf.ptr, l_total, cfg.norm_eps);
                }
                try m.gemms.run(m.stream, m.xn_buf.ptr, b.qkv, m.qkv_buf.ptr, l_total, 3 * H, H, .bf16);
            }

            // Q/K RMSNorm + 3D MRoPE + D=256 Attention + O proj
            if (m.w.precision != .bf16) {
                try m.qk.runQkMropePackMxfp8(m.stream, m.qkv_buf.ptr, b.norm_q, b.norm_k, m.cos_dev.ptr, m.sin_dev.ptr, m.q_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, l_total, heads, cfg.norm_eps);
                if (b.to_out_fp4) |ow| {
                    const slot: usize = i * 4 + 1;
                    const next_p = next_base + slot * 4;
                    if (use_delayed) {
                        try m.qk.runFa2Mxfp8Nvfp4(m.stream, m.q_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, prev_base + slot * 4, ow.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, next_p, l_total, heads, attn_scale);
                    } else {
                        try m.qk.runFa2Mxfp8Only(m.stream, m.q_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, m.attn_out.ptr, l_total, heads, attn_scale);
                        try m.qk.runAbsmax(m.d, m.stream, m.attn_out.ptr, next_p, l_total * H);
                        try m.qk.runQuant(m.stream, m.attn_out.ptr, next_p, ow.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.t_act_buf.ptr, m.alpha_buf.ptr, 0, l_total, H, l_pad);
                    }
                    try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, ow, m.alpha_buf.ptr, m.proj_buf.ptr, l_pad);
                } else {
                    try m.qk.runFa2Mxfp8Only(m.stream, m.q_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, m.attn_out.ptr, l_total, heads, attn_scale);
                    try m.gemms.run(m.stream, m.attn_out.ptr, b.to_out, m.proj_buf.ptr, l_total, H, H, .bf16);
                }
            } else {
                try ks.qkMropeD256(&m.k, m.stream, m.qkv_buf.ptr, b.norm_q, b.norm_k, m.cos_dev.ptr, m.sin_dev.ptr, m.q_buf.ptr, m.k_buf.ptr, m.v_buf.ptr, l_total, heads, cfg.norm_eps);
                try ks.fa2Bf16D256(&m.k, m.stream, m.q_buf.ptr, m.k_buf.ptr, m.v_buf.ptr, m.attn_out.ptr, l_total, heads, attn_scale);
                try m.gemms.run(m.stream, m.attn_out.ptr, b.to_out, m.proj_buf.ptr, l_total, H, H, .bf16);
            }

            // Sandwich Post-Attn + Pre-MLP fused: h += tanh(g_msa) * norm_2(proj_buf) then ffn_norm_1.
            if (b.w13_fp4) |mw| {
                const slot: usize = i * 4 + 2;
                const next_p = next_base + slot * 4;
                if (use_delayed) {
                    try m.qk.runSandwichAddModRmsnormNvfp4(m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.norm_2, g_msa, b.ffn_norm_1, s_mlp, prev_base + slot * 4, mw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, next_p, l_total, l_pad, cfg.norm_eps);
                    try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, mw, m.alpha_buf.ptr, m.w13_out_buf.ptr, l_pad);
                } else {
                    try ks.sandwichAddModRmsnorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.norm_2, g_msa, b.ffn_norm_1, s_mlp, m.xn_buf.ptr, l_total, cfg.norm_eps);
                    try m.qk.runAbsmax(m.d, m.stream, m.xn_buf.ptr, next_p, l_total * H);
                    try m.qk.runQuant(m.stream, m.xn_buf.ptr, next_p, mw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.t_act_buf.ptr, m.alpha_buf.ptr, 0, l_total, H, l_pad);
                    try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, mw, m.alpha_buf.ptr, m.w13_out_buf.ptr, l_pad);
                }
            } else {
                try ks.sandwichAddModRmsnorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.norm_2, g_msa, b.ffn_norm_1, s_mlp, m.xn_buf.ptr, l_total, cfg.norm_eps);
                try m.gemms.run(m.stream, m.xn_buf.ptr, b.w13, m.w13_out_buf.ptr, l_total, 2 * F, H, .bf16);
            }

            // SwiGLU + W2
            if (b.w2_fp4) |w2w| {
                const slot: usize = i * 4 + 3;
                const next_p = next_base + slot * 4;
                if (use_delayed) {
                    try m.qk.runSwigluNvfp4(m.stream, m.w13_out_buf.ptr, prev_base + slot * 4, w2w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, next_p, l_total, l_pad, F);
                    try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, w2w, m.alpha_buf.ptr, m.proj_buf.ptr, l_pad);
                } else {
                    try ks.swiglu(&m.k, m.stream, m.w13_out_buf.ptr, m.act_buf.ptr, l_total, F);
                    try m.qk.runAbsmax(m.d, m.stream, m.act_buf.ptr, next_p, l_total * F);
                    try m.qk.runQuant(m.stream, m.act_buf.ptr, next_p, w2w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.t_act_buf.ptr, m.alpha_buf.ptr, 0, l_total, F, l_pad);
                    try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, w2w, m.alpha_buf.ptr, m.proj_buf.ptr, l_pad);
                }
            } else {
                try ks.swiglu(&m.k, m.stream, m.w13_out_buf.ptr, m.act_buf.ptr, l_total, F);
                try m.gemms.run(m.stream, m.act_buf.ptr, b.w2, m.proj_buf.ptr, l_total, H, F, .bf16);
            }

            // Sandwich Post-MLP: h += tanh(g_mlp) * ffn_norm_2(proj_buf) fused with layer i+1 Pre-Attn!
            if (i + 1 < cfg.layers) {
                const nb = m.w.blocks[i + 1];
                const s_msa_next = m.mod_buf.ptr + (i + 1) * 4 * H * 2;
                if (use_delayed) {
                    if (nb.qkv_fp4) |nqw| {
                        const nslot: usize = (i + 1) * 4 + 0;
                        try m.qk.runSandwichAddModRmsnormNvfp4(m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.ffn_norm_2, g_mlp, nb.norm_1, s_msa_next, prev_base + nslot * 4, nqw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, next_base + nslot * 4, l_total, l_pad, cfg.norm_eps);
                    } else {
                        try ks.sandwichAddModRmsnorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.ffn_norm_2, g_mlp, nb.norm_1, s_msa_next, m.xn_buf.ptr, l_total, cfg.norm_eps);
                    }
                } else {
                    try ks.sandwichAddModRmsnorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.ffn_norm_2, g_mlp, nb.norm_1, s_msa_next, m.xn_buf.ptr, l_total, cfg.norm_eps);
                }
            } else {
                try ks.sandwichAddModRmsnorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.ffn_norm_2, g_mlp, 0, 0, 0, l_total, cfg.norm_eps);
            }

            if (i == 0 and layer0_dump_host != null) {
                const dst = layer0_dump_host.?;
                const tmp = try m.gpa.alloc(u16, l_total * H);
                defer m.gpa.free(tmp);
                try m.stream.synchronize();
                try cuda.memory.download(m.d, m.h_buf.ptr, std.mem.sliceAsBytes(tmp));
                for (tmp, dst) |bv, *f| f.* = @bitCast(@as(u32, bv) << 16);
            }
        }

        if (m.w.precision != .bf16) {
            m.amax_ping = 1 - m.amax_ping;
            m.step_has_delayed_amax = true;
        }

        // 4. Final layer: norm_final(h) * (1 + mod(silu(adaln_in))), linear -> final_out
        try ks.silu(&m.k, m.stream, m.adaln_in.ptr, m.adaln_silu.ptr, A);
        try m.gemms.run(m.stream, m.adaln_silu.ptr, m.w.final_norm_mod_w, m.final_scale.ptr, 1, H, A, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.final_norm_mod_b, m.final_scale.ptr, 1, H);
        try ks.finalNormMod(&m.k, m.stream, m.h_buf.ptr, m.final_scale.ptr, m.final_norm_out.ptr, l_total, cfg.final_norm_eps);
        try m.gemms.run(m.stream, m.final_norm_out.ptr, m.w.final_lin_w, m.final_out.ptr, l_total, cfg.in_channels, H, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.final_lin_b, m.final_out.ptr, l_total, cfg.in_channels);
    }

    pub fn runDiffusion(
        m: *Model,
        z0_f32: []align(1) const f32,
        t_pairs: []const [2]f32,
        cond_len: usize,
        l_total: usize,
        v0_out_host: ?[]f32,
        z_final_out_host: []f32,
        layer0_dump_host: ?[]f32,
    ) !void {
        const n_tok = l_total - cond_len;
        m.step_has_delayed_amax = false;
        m.amax_ping = 0;
        try m.z_f32_dev.uploadAsync(0, std.mem.sliceAsBytes(z0_f32), m.stream.handle);

        for (t_pairs, 0..) |pair, step_idx| {
            const t_val = pair[0];
            const s_val = pair[1];
            const delta = s_val - t_val;
            try m.forwardStep(t_val, cond_len, l_total, if (step_idx == 0) layer0_dump_host else null);
            try ks.sliceVEulerF32(
                &m.k,
                m.stream,
                m.final_out.ptr,
                if (step_idx == 0 and v0_out_host != null) m.v_f32_dev.ptr else 0,
                m.z_f32_dev.ptr,
                cond_len,
                n_tok,
                delta,
            );
            if (step_idx == 0 and v0_out_host != null) {
                try m.stream.synchronize();
                try cuda.memory.download(m.d, m.v_f32_dev.ptr, std.mem.sliceAsBytes(v0_out_host.?));
            }
        }
        try m.stream.synchronize();
        try cuda.memory.download(m.d, m.z_f32_dev.ptr, std.mem.sliceAsBytes(z_final_out_host));
    }
};
