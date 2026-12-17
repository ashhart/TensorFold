//! Qwen-Image-2.1 DiT forward pass on CUDA (sm_121): BF16 + Blackwell NVFP4 W4A4 + prefix KV cache + B=2 CFG.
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
const half = D / 2;

const helpers = @import("cuda_model_helpers.zig");
pub const seconds = helpers.seconds;
const makeTimestepEmb = helpers.makeTimestepEmb;
const fillRopeTable = helpers.fillRopeTable;
pub const simpleFluxSigmas = helpers.simpleFluxSigmas;

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: ks.Kernels,
    qk: fp4.QuantKernels,
    gemms: cuda.vit.Gemms,
    fp4_gemms: fp4.Fp4Gemms,
    att: cuda.vit.Attention,
    w: *wts.Weights,
    owns_gemms: bool = true,

    max_img_tok: usize = 0,
    max_txt_tok: usize = 0,
    max_kv_seq: usize = 0,
    step_has_delayed_amax: bool = false,
    amax_ping: usize = 0,
    delayed_amax_buf: cuda.DeviceBuffer,

    t_in_buf: cuda.DeviceBuffer,
    temb_buf: cuda.DeviceBuffer,
    mod_buf: cuda.DeviceBuffer,
    norm_out_scale: cuda.DeviceBuffer,
    silu_tmp: cuda.DeviceBuffer,

    // FP4 scratch
    amax_u32_buf: cuda.DeviceBuffer,
    t_act_buf: cuda.DeviceBuffer,
    alpha_buf: cuda.DeviceBuffer,
    fp4_q_buf: cuda.DeviceBuffer, // [pad128(rows), F/2] uint8
    fp4_s_buf: cuda.DeviceBuffer, // scaleBytes(pad128(rows), F) uint8

    h_buf: cuda.DeviceBuffer,
    xn_buf: cuda.DeviceBuffer,
    qkv_buf: cuda.DeviceBuffer,
    q_buf: cuda.DeviceBuffer,
    attn_out: cuda.DeviceBuffer,
    proj_buf: cuda.DeviceBuffer,
    gu_buf: cuda.DeviceBuffer,
    act_buf: cuda.DeviceBuffer,
    lat_work: cuda.DeviceBuffer,
    v_step_out: cuda.DeviceBuffer,
    rope_tgt: cuda.DeviceBuffer,

    txt_in_dev: cuda.DeviceBuffer,
    rope_pref: cuda.DeviceBuffer,
    k_cache_c: cuda.DeviceBuffer,
    v_cache_c: cuda.DeviceBuffer,
    k_cache_u: cuda.DeviceBuffer,
    v_cache_u: cuda.DeviceBuffer,
    fa2_k_fp8: cuda.DeviceBuffer,
    fa2_v_fp8: cuda.DeviceBuffer,
    fa2_k_sc: cuda.DeviceBuffer,
    fa2_v_sc: cuda.DeviceBuffer,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dit_dir: []const u8, precision: fp4.Precision, lora_path: ?[]const u8, lora_scale: f32) !*Model {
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
        var att = try cuda.vit.Attention.load(d);
        errdefer att.unload();

        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .qk = qk,
            .gemms = gemms,
            .fp4_gemms = fp4_gemms,
            .att = att,
            .w = undefined,
            .t_in_buf = try cuda.DeviceBuffer.alloc(d, 2 * cfg.time_dim * 2),
            .temb_buf = try cuda.DeviceBuffer.alloc(d, 2 * H * 2),
            .mod_buf = try cuda.DeviceBuffer.alloc(d, 2 * 4 * H * 2),
            .norm_out_scale = try cuda.DeviceBuffer.alloc(d, 2 * H * 2),
            .silu_tmp = try cuda.DeviceBuffer.alloc(d, 2 * H * 2),
            .delayed_amax_buf = try cuda.DeviceBuffer.alloc(d, 2 * cfg.layers * 3 * 4),
            .amax_u32_buf = try cuda.DeviceBuffer.alloc(d, 4),
            .t_act_buf = try cuda.DeviceBuffer.alloc(d, 4),
            .alpha_buf = try cuda.DeviceBuffer.alloc(d, 4),
            .fp4_q_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .fp4_s_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .h_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .xn_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .qkv_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .q_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .attn_out = .{ .d = d, .ptr = 0, .len = 0 },
            .proj_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .gu_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .act_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .lat_work = .{ .d = d, .ptr = 0, .len = 0 },
            .v_step_out = .{ .d = d, .ptr = 0, .len = 0 },
            .rope_tgt = .{ .d = d, .ptr = 0, .len = 0 },
            .txt_in_dev = .{ .d = d, .ptr = 0, .len = 0 },
            .rope_pref = .{ .d = d, .ptr = 0, .len = 0 },
            .k_cache_c = .{ .d = d, .ptr = 0, .len = 0 },
            .v_cache_c = .{ .d = d, .ptr = 0, .len = 0 },
            .k_cache_u = .{ .d = d, .ptr = 0, .len = 0 },
            .v_cache_u = .{ .d = d, .ptr = 0, .len = 0 },
            .fa2_k_fp8 = .{ .d = d, .ptr = 0, .len = 0 },
            .fa2_v_fp8 = .{ .d = d, .ptr = 0, .len = 0 },
            .fa2_k_sc = .{ .d = d, .ptr = 0, .len = 0 },
            .fa2_v_sc = .{ .d = d, .ptr = 0, .len = 0 },
        };
        m.fp4_gemms.lt = &m.gemms.lt;
        m.w = try wts.load(gpa, io, d, m.stream, &m.k, &m.qk, &m.gemms, dit_dir, precision, lora_path, lora_scale);
        errdefer m.w.deinit();
        try m.ensureScratch(4608, 512);
        return m;
    }

    pub fn deinit(m: *Model) void {
        m.fa2_k_fp8.free();
        m.fa2_v_fp8.free();
        m.fa2_k_sc.free();
        m.fa2_v_sc.free();
        m.k_cache_c.free();
        m.v_cache_c.free();
        m.k_cache_u.free();
        m.v_cache_u.free();
        m.txt_in_dev.free();
        m.rope_pref.free();
        m.rope_tgt.free();
        m.v_step_out.free();
        m.lat_work.free();
        m.act_buf.free();
        m.gu_buf.free();
        m.proj_buf.free();
        m.attn_out.free();
        m.q_buf.free();
        m.qkv_buf.free();
        m.xn_buf.free();
        m.h_buf.free();
        m.fp4_s_buf.free();
        m.fp4_q_buf.free();
        m.alpha_buf.free();
        m.t_act_buf.free();
        m.delayed_amax_buf.free();
        m.amax_u32_buf.free();
        m.silu_tmp.free();
        m.norm_out_scale.free();
        m.mod_buf.free();
        m.temb_buf.free();
        m.t_in_buf.free();
        m.w.deinit();
        m.att.unload();
        m.fp4_gemms.deinit();
        if (m.owns_gemms) m.gemms.deinit();
        m.qk.unload();
        m.k.unload();
        m.stream.deinit();
        m.gpa.destroy(m);
    }

    pub fn ensureScratch(m: *Model, img_tok: usize, txt_tok: usize) !void {
        const kv_seq = img_tok + txt_tok;
        if (img_tok > m.max_img_tok) {
            const rows2_pad = fp4.pad128(2 * img_tok);
            m.fp4_q_buf.free();
            m.fp4_s_buf.free();
            m.h_buf.free();
            m.xn_buf.free();
            m.qkv_buf.free();
            m.q_buf.free();
            m.attn_out.free();
            m.proj_buf.free();
            m.gu_buf.free();
            m.act_buf.free();
            m.lat_work.free();
            m.v_step_out.free();
            m.rope_tgt.free();

            m.fp4_q_buf = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * F / 2);
            m.fp4_s_buf = try cuda.DeviceBuffer.alloc(m.d, fp4.scaleBytes(rows2_pad, F));
            m.h_buf = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * H * 2);
            m.xn_buf = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * H * 2);
            m.qkv_buf = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * 3 * H * 2);
            m.q_buf = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * H * 2);
            m.attn_out = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * H * 2);
            m.proj_buf = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * H * 2);
            m.gu_buf = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * 2 * F * 2);
            m.act_buf = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * F * 2);
            m.lat_work = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * cfg.channels * 2);
            m.v_step_out = try cuda.DeviceBuffer.alloc(m.d, rows2_pad * cfg.channels * 2);
            m.rope_tgt = try cuda.DeviceBuffer.alloc(m.d, 4 * img_tok * half * 4);
            m.max_img_tok = img_tok;
        }
        if (txt_tok > m.max_txt_tok) {
            m.txt_in_dev.free();
            m.rope_pref.free();
            m.txt_in_dev = try cuda.DeviceBuffer.alloc(m.d, txt_tok * H * 2);
            m.rope_pref = try cuda.DeviceBuffer.alloc(m.d, 2 * txt_tok * half * 4);
            m.max_txt_tok = txt_tok;
        }
        if (kv_seq > m.max_kv_seq) {
            m.k_cache_c.free();
            m.v_cache_c.free();
            m.k_cache_u.free();
            m.v_cache_u.free();
            const kv_bytes = cfg.layers * kv_seq * H * 2;
            m.k_cache_c = try cuda.DeviceBuffer.alloc(m.d, kv_bytes);
            m.v_cache_c = try cuda.DeviceBuffer.alloc(m.d, kv_bytes);
            m.k_cache_u = try cuda.DeviceBuffer.alloc(m.d, kv_bytes);
            m.v_cache_u = try cuda.DeviceBuffer.alloc(m.d, kv_bytes);
            const max_kv_tiles = (kv_seq + 63) / 64;
            m.fa2_k_fp8.free();
            m.fa2_v_fp8.free();
            m.fa2_k_sc.free();
            m.fa2_v_sc.free();
            m.fa2_k_fp8 = try cuda.DeviceBuffer.alloc(m.d, heads * max_kv_tiles * 8192);
            m.fa2_v_fp8 = try cuda.DeviceBuffer.alloc(m.d, heads * max_kv_tiles * 8192);
            m.fa2_k_sc = try cuda.DeviceBuffer.alloc(m.d, heads * max_kv_tiles * 256);
            m.fa2_v_sc = try cuda.DeviceBuffer.alloc(m.d, heads * max_kv_tiles * 256);
            m.max_kv_seq = kv_seq;
        }
    }

    inline fn delayedAmaxPtr(m: *const Model, ping: usize, layer: usize, op: usize) u64 {
        return m.delayed_amax_buf.ptr + ((ping * cfg.layers + layer) * 3 + op) * 4;
    }

    fn fp4MatmulQuantized(m: *Model, x_bf16: u64, fw: fp4.Fp4Weight, y_bf16: u64, rows: usize, need_absmax: bool, amax_ptr: u64) !void {
        if (need_absmax) try m.qk.runAbsmax(m.d, m.stream, x_bf16, amax_ptr, rows * fw.k);
        const m_pad = fp4.pad128(rows);
        try m.qk.runQuant(m.stream, x_bf16, amax_ptr, fw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.t_act_buf.ptr, m.alpha_buf.ptr, 0, rows, fw.k, m_pad);
        try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, fw, m.alpha_buf.ptr, y_bf16, m_pad);
    }

    fn computeModulation(m: *Model, ts: []const f32) !void {
        const b = ts.len;
        var host_t: [2 * cfg.time_dim]u16 = undefined;
        for (ts, 0..) |t, bi| makeTimestepEmb(t, host_t[bi * cfg.time_dim ..][0..cfg.time_dim]);
        try m.t_in_buf.uploadAsync(0, std.mem.sliceAsBytes(host_t[0 .. b * cfg.time_dim]), m.stream.handle);

        try m.gemms.run(m.stream, m.t_in_buf.ptr, m.w.t_lin1, m.silu_tmp.ptr, b, H, cfg.time_dim, .bf16);
        try ks.silu(&m.k, m.stream, m.silu_tmp.ptr, m.silu_tmp.ptr, b * H);
        try m.gemms.run(m.stream, m.silu_tmp.ptr, m.w.t_lin2, m.temb_buf.ptr, b, H, H, .bf16);

        try ks.silu(&m.k, m.stream, m.temb_buf.ptr, m.silu_tmp.ptr, b * H);
        try m.gemms.run(m.stream, m.silu_tmp.ptr, m.w.modulation, m.mod_buf.ptr, b, 4 * H, H, .bf16);
        try ks.modTanh(&m.k, m.stream, m.mod_buf.ptr, H, b);
    }

    fn runBlock(m: *Model, layer: usize, rows: usize, batch_rows: usize, mod_stride: usize, cos_ptr: u64, sin_ptr: u64, kc0: u64, vc0: u64, kc1: u64, vc1: u64, p0_0: usize, p0_1: usize, is_causal_prefix: bool, use_delayed: bool, record_step0: bool, prev_ping: usize, cur_ping: usize) !void {
        const b = m.w.blocks[layer];
        const mod_s1 = m.mod_buf.ptr;
        const mod_g1 = m.mod_buf.ptr + H * 2;
        const mod_s2 = m.mod_buf.ptr + 2 * H * 2;
        const mod_g2 = m.mod_buf.ptr + 3 * H * 2;
        const scale = @as(f32, @floatCast(1.0 / @sqrt(@as(f64, D))));
        const m_pad = fp4.pad128(rows);

        if (b.qkv_fp4) |qkv_w| {
            if (use_delayed) {
                try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, qkv_w, m.alpha_buf.ptr, m.qkv_buf.ptr, m_pad);
            } else {
                const ax = if (record_step0) m.delayedAmaxPtr(0, layer, 0) else m.amax_u32_buf.ptr;
                try m.fp4MatmulQuantized(m.xn_buf.ptr, qkv_w, m.qkv_buf.ptr, rows, false, ax);
            }
        } else {
            try m.gemms.run(m.stream, m.xn_buf.ptr, b.qkv, m.qkv_buf.ptr, rows, 3 * H, H, .bf16);
        }

        try ks.qkRope(&m.k, m.stream, m.qkv_buf.ptr, b.norm_q, b.norm_k, cos_ptr, sin_ptr, m.q_buf.ptr, kc0, vc0, kc1, vc1, rows, batch_rows, heads, p0_0, p0_1, cfg.eps);

        const need_out_amax = (!is_causal_prefix) and (b.to_out_fp4 != null);
        if (is_causal_prefix) {
            try m.att.pattnCausal(m.stream, m.q_buf.ptr, kc0, vc0, m.attn_out.ptr, 0, rows, heads, heads, scale);
        } else {
            if (need_out_amax) try m.d.check(m.d.api.cuMemsetD32Async(m.amax_u32_buf.ptr, 0, 1, m.stream.handle), "zero amax");
            const amax_ptr: u64 = if (need_out_amax) m.amax_u32_buf.ptr else 0;
            const n = if (batch_rows > 0) batch_rows else rows;
            if (m.w.precision == .bf16) {
                try m.qk.runFa2Rect(m.stream, m.q_buf.ptr, kc0, vc0, m.attn_out.ptr, amax_ptr, p0_0, n, heads, scale, true);
                if (batch_rows > 0 and rows == 2 * batch_rows) {
                    try m.qk.runFa2Rect(m.stream, m.q_buf.ptr + n * H * 2, kc1, vc1, m.attn_out.ptr + n * H * 2, amax_ptr, p0_1, n, heads, scale, true);
                }
            } else {
                try m.qk.runFa2Mxfp8(m.stream, m.q_buf.ptr, kc0, vc0, m.fa2_k_fp8.ptr, m.fa2_k_sc.ptr, m.fa2_v_fp8.ptr, m.fa2_v_sc.ptr, m.attn_out.ptr, amax_ptr, p0_0, n, heads, scale);
                if (batch_rows > 0 and rows == 2 * batch_rows) {
                    try m.qk.runFa2Mxfp8(m.stream, m.q_buf.ptr + n * H * 2, kc1, vc1, m.fa2_k_fp8.ptr, m.fa2_k_sc.ptr, m.fa2_v_fp8.ptr, m.fa2_v_sc.ptr, m.attn_out.ptr + n * H * 2, amax_ptr, p0_1, n, heads, scale);
                }
            }
        }

        if (b.to_out_fp4) |out_w| {
            try m.fp4MatmulQuantized(m.attn_out.ptr, out_w, m.proj_buf.ptr, rows, !need_out_amax, m.amax_u32_buf.ptr);
        } else {
            try m.gemms.run(m.stream, m.attn_out.ptr, b.to_out, m.proj_buf.ptr, rows, H, H, .bf16);
        }

        if (b.gate_up_fp4) |gu_w| {
            if (use_delayed) {
                try m.qk.runGateAddModNormNvfp4(m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g1, mod_s2, m.delayedAmaxPtr(prev_ping, layer, 1), gu_w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, m.delayedAmaxPtr(cur_ping, layer, 1), rows, m_pad, H, batch_rows, mod_stride, cfg.eps);
                try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, gu_w, m.alpha_buf.ptr, m.gu_buf.ptr, m_pad);
            } else {
                const ax = if (record_step0) m.delayedAmaxPtr(0, layer, 1) else m.amax_u32_buf.ptr;
                try m.qk.runGateAddModNormAbsmax(m.d, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g1, mod_s2, m.xn_buf.ptr, ax, rows, H, batch_rows, mod_stride, cfg.eps);
                try m.fp4MatmulQuantized(m.xn_buf.ptr, gu_w, m.gu_buf.ptr, rows, false, ax);
            }
        } else {
            try ks.gateAddModNorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g1, mod_s2, m.xn_buf.ptr, rows, H, batch_rows, mod_stride, cfg.eps);
            try m.gemms.run(m.stream, m.xn_buf.ptr, b.gate_up, m.gu_buf.ptr, rows, 2 * F, H, .bf16);
        }

        if (b.mlp_out_fp4) |mo_w| {
            if (use_delayed) {
                try m.qk.runSwigluNvfp4(m.stream, m.gu_buf.ptr, m.delayedAmaxPtr(prev_ping, layer, 2), mo_w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, m.delayedAmaxPtr(cur_ping, layer, 2), rows, m_pad, F);
                try m.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, mo_w, m.alpha_buf.ptr, m.proj_buf.ptr, m_pad);
            } else {
                const ax = if (record_step0) m.delayedAmaxPtr(0, layer, 2) else m.amax_u32_buf.ptr;
                try m.qk.runSwigluAbsmax(m.d, m.stream, m.gu_buf.ptr, m.act_buf.ptr, ax, rows, F);
                try m.fp4MatmulQuantized(m.act_buf.ptr, mo_w, m.proj_buf.ptr, rows, false, ax);
            }
        } else {
            try ks.swiglu(&m.k, m.stream, m.gu_buf.ptr, m.act_buf.ptr, rows, F);
            try m.gemms.run(m.stream, m.act_buf.ptr, b.mlp_out, m.proj_buf.ptr, rows, H, F, .bf16);
        }

        if (layer + 1 < cfg.layers) {
            if (m.w.blocks[layer + 1].qkv_fp4) |next_qkv_w| {
                if (use_delayed) {
                    try m.qk.runGateAddModNormNvfp4(m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g2, mod_s1, m.delayedAmaxPtr(prev_ping, layer + 1, 0), next_qkv_w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, m.delayedAmaxPtr(cur_ping, layer + 1, 0), rows, m_pad, H, batch_rows, mod_stride, cfg.eps);
                } else {
                    const ax = if (record_step0) m.delayedAmaxPtr(0, layer + 1, 0) else m.amax_u32_buf.ptr;
                    try m.qk.runGateAddModNormAbsmax(m.d, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g2, mod_s1, m.xn_buf.ptr, ax, rows, H, batch_rows, mod_stride, cfg.eps);
                }
            } else {
                try ks.gateAddModNorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g2, mod_s1, m.xn_buf.ptr, rows, H, batch_rows, mod_stride, cfg.eps);
            }
        } else {
            try ks.gateAdd(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g2, rows, H, batch_rows, mod_stride);
        }
    }

    pub fn computePrefixKv(m: *Model, emb_bf16: []align(1) const u16, is_cond: bool, img_lh: usize, img_lw: usize) !usize {
        const l = emb_bf16.len / H;
        try m.ensureScratch(img_lh * img_lw, l);

        const p = try m.gpa.alloc(f32, l);
        defer m.gpa.free(p);
        for (0..l) |i| p[i] = @floatFromInt(i);
        const rope_host = try m.gpa.alloc(f32, 2 * l * half);
        defer m.gpa.free(rope_host);
        fillRopeTable(p, p, p, rope_host[0 .. l * half], rope_host[l * half .. 2 * l * half]);
        try m.rope_pref.uploadAsync(0, std.mem.sliceAsBytes(rope_host), m.stream.handle);

        try m.txt_in_dev.uploadAsync(0, std.mem.sliceAsBytes(emb_bf16), m.stream.handle);
        try ks.textNorm(&m.k, m.stream, m.txt_in_dev.ptr, m.w.text_norm, m.xn_buf.ptr, l, H, cfg.eps);
        try m.gemms.run(m.stream, m.xn_buf.ptr, m.w.txt_in_1, m.proj_buf.ptr, l, H, H, .bf16);
        try ks.geluTanh(&m.k, m.stream, m.proj_buf.ptr, m.proj_buf.ptr, l * H);
        try m.gemms.run(m.stream, m.proj_buf.ptr, m.w.txt_in_2, m.h_buf.ptr, l, H, H, .bf16);

        try m.computeModulation(&.{0.0});
        const kc_base = if (is_cond) m.k_cache_c.ptr else m.k_cache_u.ptr;
        const vc_base = if (is_cond) m.v_cache_c.ptr else m.v_cache_u.ptr;
        const layer_stride_bytes = m.max_kv_seq * H * 2;
        const cos_ptr = m.rope_pref.ptr;
        const sin_ptr = m.rope_pref.ptr + l * half * 4;

        if (m.w.blocks[0].qkv_fp4 != null) {
            try m.qk.runModNormAbsmax(m.d, m.stream, m.h_buf.ptr, m.mod_buf.ptr, m.xn_buf.ptr, m.amax_u32_buf.ptr, l, H, 0, 0, cfg.eps);
        } else {
            try ks.modNorm(&m.k, m.stream, m.h_buf.ptr, m.mod_buf.ptr, m.xn_buf.ptr, l, H, 0, 0, cfg.eps);
        }
        for (0..cfg.layers) |layer| {
            const kc_l = kc_base + layer * layer_stride_bytes;
            const vc_l = vc_base + layer * layer_stride_bytes;
            try m.runBlock(layer, l, 0, 0, cos_ptr, sin_ptr, kc_l, vc_l, kc_l, vc_l, 0, 0, true, false, false, 0, 0);
        }
        return l;
    }

    pub fn prepareTargetRope(m: *Model, img_lh: usize, img_lw: usize, pos_c: usize, pos_u: ?usize) !void {
        const n = img_lh * img_lw;
        const batches: usize = if (pos_u != null) 2 else 1;
        const total_rows = batches * n;
        try m.ensureScratch(n, @max(m.max_txt_tok, @max(pos_c, pos_u orelse 0)));
        m.step_has_delayed_amax = false;
        m.amax_ping = 0;
        const pt = try m.gpa.alloc(f32, total_rows);
        defer m.gpa.free(pt);
        const ph = try m.gpa.alloc(f32, total_rows);
        defer m.gpa.free(ph);
        const pw = try m.gpa.alloc(f32, total_rows);
        defer m.gpa.free(pw);

        const h_off: f32 = @floatFromInt(img_lh - img_lh / 2);
        const w_off: f32 = @floatFromInt(img_lw - img_lw / 2);
        const positions = [2]f32{ @floatFromInt(pos_c), @floatFromInt(pos_u orelse pos_c) };
        for (0..batches) |bi| {
            for (0..img_lh) |yi| {
                const yval: f32 = @as(f32, @floatFromInt(yi)) - h_off;
                for (0..img_lw) |xi| {
                    const idx = bi * n + yi * img_lw + xi;
                    pt[idx] = positions[bi];
                    ph[idx] = yval;
                    pw[idx] = @as(f32, @floatFromInt(xi)) - w_off;
                }
            }
        }
        const rope_host = try m.gpa.alloc(f32, 2 * total_rows * half);
        defer m.gpa.free(rope_host);
        fillRopeTable(pt, ph, pw, rope_host[0 .. total_rows * half], rope_host[total_rows * half .. 2 * total_rows * half]);
        try m.rope_tgt.uploadAsync(0, std.mem.sliceAsBytes(rope_host), m.stream.handle);
    }

    pub fn forwardStep(m: *Model, x_lat_dev: u64, t_val: f32, img_lh: usize, img_lw: usize, len_c: usize, len_u: usize) !void {
        const n = img_lh * img_lw;
        const do_cfg = len_u > 0;
        const batches: usize = if (do_cfg) 2 else 1;
        const rows = batches * n;

        try ks.imgTranspose(&m.k, m.stream, x_lat_dev, m.lat_work.ptr, n, 1, 0);
        if (do_cfg) {
            const one_bytes = n * cfg.channels * 2;
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(m.lat_work.ptr + one_bytes, m.lat_work.ptr, one_bytes, m.stream.handle), "cuMemcpyDtoDAsync");
        }
        try m.gemms.run(m.stream, m.lat_work.ptr, m.w.img_in, m.h_buf.ptr, rows, H, cfg.channels, .bf16);

        try m.computeModulation(&.{t_val});
        const layer_stride_bytes = m.max_kv_seq * H * 2;
        const cos_ptr = m.rope_tgt.ptr;
        const sin_ptr = m.rope_tgt.ptr + batches * n * half * 4;

        const has_any_fp4 = m.w.blocks[0].qkv_fp4 != null;
        const use_delayed = has_any_fp4 and m.step_has_delayed_amax;
        const record_step0 = has_any_fp4 and !m.step_has_delayed_amax;
        const prev_ping = m.amax_ping;
        const cur_ping = if (use_delayed) (1 - prev_ping) else 0;
        if (use_delayed) {
            try m.d.check(m.d.api.cuMemsetD32Async(m.delayedAmaxPtr(cur_ping, 0, 0), 0, cfg.layers * 3, m.stream.handle), "zero cur delayed amax");
        }
        if (m.w.blocks[0].qkv_fp4) |qkv0| {
            if (use_delayed) {
                try m.qk.runModNormNvfp4(m.stream, m.h_buf.ptr, m.mod_buf.ptr, m.delayedAmaxPtr(prev_ping, 0, 0), qkv0.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, m.alpha_buf.ptr, m.delayedAmaxPtr(cur_ping, 0, 0), rows, fp4.pad128(rows), H, n, 0, cfg.eps);
            } else {
                try m.qk.runModNormAbsmax(m.d, m.stream, m.h_buf.ptr, m.mod_buf.ptr, m.xn_buf.ptr, m.delayedAmaxPtr(0, 0, 0), rows, H, n, 0, cfg.eps);
            }
        } else {
            try ks.modNorm(&m.k, m.stream, m.h_buf.ptr, m.mod_buf.ptr, m.xn_buf.ptr, rows, H, n, 0, cfg.eps);
        }
        for (0..cfg.layers) |layer| {
            const kc_c = m.k_cache_c.ptr + layer * layer_stride_bytes;
            const vc_c = m.v_cache_c.ptr + layer * layer_stride_bytes;
            const kc_u = m.k_cache_u.ptr + layer * layer_stride_bytes;
            const vc_u = m.v_cache_u.ptr + layer * layer_stride_bytes;
            try m.runBlock(layer, rows, n, 0, cos_ptr, sin_ptr, kc_c, vc_c, kc_u, vc_u, len_c, len_u, false, use_delayed, record_step0, prev_ping, cur_ping);
        }
        if (record_step0) {
            m.step_has_delayed_amax = true;
            m.amax_ping = 0;
        } else if (use_delayed) {
            m.amax_ping = cur_ping;
        }

        try ks.silu(&m.k, m.stream, m.temb_buf.ptr, m.silu_tmp.ptr, H);
        try m.gemms.run(m.stream, m.silu_tmp.ptr, m.w.norm_out_lin, m.norm_out_scale.ptr, 1, H, H, .bf16);
        try ks.modNorm(&m.k, m.stream, m.h_buf.ptr, m.norm_out_scale.ptr, m.xn_buf.ptr, rows, H, n, 0, cfg.eps);
        try m.gemms.run(m.stream, m.xn_buf.ptr, m.w.proj_out, m.lat_work.ptr, rows, cfg.channels, H, .bf16);
        try ks.imgTranspose(&m.k, m.stream, m.lat_work.ptr, m.v_step_out.ptr, n, batches, 1);
    }

    pub fn profileStep(m: *Model, img_lh: usize, img_lw: usize, precision: fp4.Precision) !void {
        return helpers.profileStep(m, img_lh, img_lw, precision);
    }

    pub fn eulerStep(m: *Model, x_lat_dev: u64, n_tok: usize, cfg_scale: f32, dt: f32, has_uncond: bool) !void {
        const count = n_tok * cfg.channels;
        const vc = m.v_step_out.ptr;
        const vu = if (has_uncond) m.v_step_out.ptr + count * 2 else vc;
        try ks.eulerStep(&m.k, m.stream, x_lat_dev, vc, vu, count, cfg_scale, dt, has_uncond);
    }
};
