//! Ideogram 4.6 dev 34-layer Single-Stream Flow-Matching DiT on CUDA: BF16 + optional Blackwell NVFP4/MXFP8.
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");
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

pub const QuantState = struct {
    qk: fp4.QuantKernels,
    fp4_gemms: fp4.Fp4Gemms,
    delayed_amax_buf: cuda.DeviceBuffer,
    amax_u32_buf: cuda.DeviceBuffer,
    t_act_buf: cuda.DeviceBuffer,
    alpha_buf: cuda.DeviceBuffer,

    fn init(gpa: std.mem.Allocator, ctx: *const cuda.Context, lt: *const cuda.cublaslt.Library) !QuantState {
        const d = ctx.d;
        var qk = try fp4.QuantKernels.load(ctx);
        errdefer qk.unload();
        var fg = try fp4.Fp4Gemms.init(gpa, d, lt);
        errdefer fg.deinit();
        var delayed = try cuda.DeviceBuffer.alloc(d, 2 * cfg.layers * 4 * 4);
        errdefer diff.scratch.freeAndReset(&delayed);
        var amax = try cuda.DeviceBuffer.alloc(d, 4);
        errdefer diff.scratch.freeAndReset(&amax);
        var t_act = try cuda.DeviceBuffer.alloc(d, 4);
        errdefer diff.scratch.freeAndReset(&t_act);
        const alpha = try cuda.DeviceBuffer.alloc(d, 4);
        return .{ .qk = qk, .fp4_gemms = fg, .delayed_amax_buf = delayed, .amax_u32_buf = amax, .t_act_buf = t_act, .alpha_buf = alpha };
    }

    fn deinit(q: *QuantState) void {
        diff.scratch.freeAndReset(&q.alpha_buf);
        diff.scratch.freeAndReset(&q.t_act_buf);
        diff.scratch.freeAndReset(&q.amax_u32_buf);
        diff.scratch.freeAndReset(&q.delayed_amax_buf);
        q.fp4_gemms.deinit();
        q.qk.unload();
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: ks.Kernels,
    gemms: cuda.vit.Gemms,
    quant: ?QuantState = null,
    w: *wts.Weights,

    max_l: usize = 0,
    max_cond: usize = 0,
    max_n_tok: usize = 0,
    prepared_cond: usize = 0,
    prepared_l: usize = 0,
    step_has_delayed_amax: bool = false,
    amax_ping: usize = 0,

    inv_freq_buf: cuda.DeviceBuffer,
    t_emb_in: cuda.DeviceBuffer,
    t_mlp_1: cuda.DeviceBuffer,
    t_mlp_2: cuda.DeviceBuffer,
    adaln_in: cuda.DeviceBuffer,
    adaln_silu: cuda.DeviceBuffer,
    mod_buf: cuda.DeviceBuffer,
    final_scale: cuda.DeviceBuffer,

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

    /// Allocate `Model` at its final heap address before any `&m.gemms.lt` reference is taken.
    pub fn initHeapShell(gpa: std.mem.Allocator, d: *const cuda.Driver) !*Model {
        const empty = diff.scratch.empty(d);
        const m = try gpa.create(Model);
        m.* = undefined;
        m.gpa = gpa;
        m.d = d;
        m.quant = null;
        m.max_l = 0;
        m.max_cond = 0;
        m.max_n_tok = 0;
        m.prepared_cond = 0;
        m.prepared_l = 0;
        m.step_has_delayed_amax = false;
        m.amax_ping = 0;
        const info = @typeInfo(Model).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (T == cuda.DeviceBuffer) @field(m.*, name) = empty;
        }
        return m;
    }

    /// Rebind every cached cuBLASLt and NVFP4 owner pointer to `m.gemms.lt`.
    pub fn rebindOwnerPointers(m: *Model) void {
        var git = m.gemms.plans.valueIterator();
        while (git.next()) |plan| plan.lt = &m.gemms.lt;
        if (m.quant) |*q| {
            q.fp4_gemms.lt = &m.gemms.lt;
            var fit = q.fp4_gemms.plans.valueIterator();
            while (fit.next()) |plan| plan.lt = &m.gemms.lt;
        }
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dit_dir: []const u8, precision: fp4.Precision) !*Model {
        const d = ctx.d;
        const m = try initHeapShell(gpa, d);
        errdefer gpa.destroy(m);

        m.stream = try cuda.Stream.init(d, true);
        errdefer m.stream.deinit();
        m.k = try ks.Kernels.load(d);
        errdefer m.k.unload();
        m.gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer m.gemms.deinit();
        m.quant = if (precision != .bf16) try QuantState.init(gpa, ctx, &m.gemms.lt) else null;
        errdefer if (m.quant) |*q| q.deinit();

        const qk_ptr: ?*const fp4.QuantKernels = if (m.quant) |*q| &q.qk else null;
        m.w = try wts.load(gpa, io, d, m.stream, dit_dir, precision, qk_ptr);
        errdefer m.w.deinit();
        rebindOwnerPointers(m);
        errdefer m.freeFixedBuffers();

        var inv_freq: [cfg.rope_half]f32 = undefined;
        for (0..cfg.rope_half) |j| {
            const p = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(D));
            inv_freq[j] = @floatCast(1.0 / std.math.pow(f64, cfg.rope_theta, p));
        }

        m.inv_freq_buf = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&inv_freq));
        m.t_emb_in = try cuda.DeviceBuffer.alloc(d, H * 2);
        m.t_mlp_1 = try cuda.DeviceBuffer.alloc(d, H * 2);
        m.t_mlp_2 = try cuda.DeviceBuffer.alloc(d, H * 2);
        m.adaln_in = try cuda.DeviceBuffer.alloc(d, A * 2);
        m.adaln_silu = try cuda.DeviceBuffer.alloc(d, A * 2);
        m.mod_buf = try cuda.DeviceBuffer.alloc(d, cfg.layers * 4 * H * 2);
        m.final_scale = try cuda.DeviceBuffer.alloc(d, H * 2);
        return m;
    }

    fn freeFixedBuffers(m: *Model) void {
        for ([_]*cuda.DeviceBuffer{
            &m.inv_freq_buf, &m.t_emb_in,   &m.t_mlp_1, &m.t_mlp_2,
            &m.adaln_in,     &m.adaln_silu, &m.mod_buf, &m.final_scale,
        }) |b| diff.scratch.freeAndReset(b);
    }

    pub fn deinit(m: *Model) void {
        m.freeScratch();
        m.freeFixedBuffers();
        m.w.deinit();
        if (m.quant) |*q| q.deinit();
        m.gemms.deinit();
        m.k.unload();
        m.stream.deinit();
        m.gpa.destroy(m);
    }

    fn freeScratch(m: *Model) void {
        for ([_]*cuda.DeviceBuffer{
            &m.fp4_q_buf,       &m.fp4_s_buf,        &m.llm_feat_dev,  &m.llm_norm_dev, &m.llm_proj_dev,
            &m.ref_lat_f32_dev, &m.ref_lat_bf16_dev, &m.ref_proj_dev,  &m.ind_dev,      &m.pos_ids_dev,
            &m.cos_dev,         &m.sin_dev,          &m.cond_bias_dev, &m.z_f32_dev,    &m.x_lat_dev,
            &m.x_proj_dev,      &m.h_buf,            &m.xn_buf,        &m.qkv_buf,      &m.q_buf,
            &m.k_buf,           &m.v_buf,            &m.k_fp8_buf,     &m.k_sc_buf,     &m.v_fp8_buf,
            &m.v_sc_buf,        &m.attn_out,         &m.proj_buf,      &m.w13_out_buf,  &m.act_buf,
            &m.final_norm_out,  &m.final_out,        &m.v_f32_dev,
        }) |b| diff.scratch.freeAndReset(b);
        m.max_l = 0;
        m.max_cond = 0;
        m.max_n_tok = 0;
        m.prepared_cond = 0;
        m.prepared_l = 0;
        m.step_has_delayed_amax = false;
        m.amax_ping = 0;
    }

    pub fn ensureScratch(m: *Model, cond_len: usize, l_total: usize) !void {
        if (cond_len == 0 or cond_len >= l_total) return error.InvalidShape;
        const n_tok = l_total - cond_len;
        if (l_total <= m.max_l and cond_len <= m.max_cond and n_tok <= m.max_n_tok) return;

        const new_l = @max(l_total, m.max_l);
        const new_cond = @max(cond_len, m.max_cond);
        const new_n_tok = @max(n_tok, m.max_n_tok);
        const l_pad = fp4.pad128(new_l);
        const tiles = (new_l + 63) / 64;
        const d = m.d;

        var tx: diff.scratch.Tx(cuda.DeviceBuffer, 34) = .{};
        errdefer tx.rollback(diff.scratch.freeAndReset);

        if (m.w.precision != .bf16) {
            try diff.scratch.stageGrow(34, &tx, d, &m.fp4_q_buf, try diff.scratch.checkedMul(l_pad, F / 2));
            try diff.scratch.stageGrow(34, &tx, d, &m.fp4_s_buf, fp4.scaleBytes(l_pad, F));
            const kv_fp8_bytes = try diff.scratch.checkedMul(heads * tiles, 64 * D);
            const kv_sc_bytes = try diff.scratch.checkedMul(heads * tiles, 512);
            try diff.scratch.stageGrow(34, &tx, d, &m.k_fp8_buf, kv_fp8_bytes);
            try diff.scratch.stageGrow(34, &tx, d, &m.k_sc_buf, kv_sc_bytes);
            try diff.scratch.stageGrow(34, &tx, d, &m.v_fp8_buf, kv_fp8_bytes);
            try diff.scratch.stageGrow(34, &tx, d, &m.v_sc_buf, kv_sc_bytes);
        }

        try diff.scratch.stageGrow(34, &tx, d, &m.llm_feat_dev, try diff.scratch.checkedMul(new_cond, cfg.llm_features_dim * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.llm_norm_dev, try diff.scratch.checkedMul(new_cond, cfg.llm_features_dim * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.llm_proj_dev, try diff.scratch.checkedMul(new_cond, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.ref_lat_f32_dev, try diff.scratch.checkedMul(new_cond, cfg.ref_in_channels * 4));
        try diff.scratch.stageGrow(34, &tx, d, &m.ref_lat_bf16_dev, try diff.scratch.checkedMul(new_cond, cfg.ref_in_channels * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.ref_proj_dev, try diff.scratch.checkedMul(new_cond, H * 2));

        try diff.scratch.stageGrow(34, &tx, d, &m.ind_dev, try diff.scratch.checkedMul(new_l, 4));
        try diff.scratch.stageGrow(34, &tx, d, &m.pos_ids_dev, try diff.scratch.checkedMul(new_l, 3 * 4));
        try diff.scratch.stageGrow(34, &tx, d, &m.cos_dev, try diff.scratch.checkedMul(new_l, cfg.rope_half * 4));
        try diff.scratch.stageGrow(34, &tx, d, &m.sin_dev, try diff.scratch.checkedMul(new_l, cfg.rope_half * 4));
        try diff.scratch.stageGrow(34, &tx, d, &m.cond_bias_dev, try diff.scratch.checkedMul(new_l, H * 2));

        try diff.scratch.stageGrow(34, &tx, d, &m.z_f32_dev, try diff.scratch.checkedMul(new_n_tok, cfg.in_channels * 4));
        try diff.scratch.stageGrow(34, &tx, d, &m.v_f32_dev, try diff.scratch.checkedMul(new_n_tok, cfg.in_channels * 4));

        try diff.scratch.stageGrow(34, &tx, d, &m.x_lat_dev, try diff.scratch.checkedMul(new_l, cfg.in_channels * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.x_proj_dev, try diff.scratch.checkedMul(new_l, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.h_buf, try diff.scratch.checkedMul(l_pad, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.xn_buf, try diff.scratch.checkedMul(l_pad, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.qkv_buf, try diff.scratch.checkedMul(l_pad, 3 * H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.q_buf, try diff.scratch.checkedMul(new_l, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.k_buf, try diff.scratch.checkedMul(new_l, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.v_buf, try diff.scratch.checkedMul(new_l, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.attn_out, try diff.scratch.checkedMul(l_pad, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.proj_buf, try diff.scratch.checkedMul(l_pad, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.w13_out_buf, try diff.scratch.checkedMul(l_pad, 2 * F * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.act_buf, try diff.scratch.checkedMul(l_pad, F * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.final_norm_out, try diff.scratch.checkedMul(new_l, H * 2));
        try diff.scratch.stageGrow(34, &tx, d, &m.final_out, try diff.scratch.checkedMul(new_l, cfg.in_channels * 2));

        if (tx.count > 0) try m.stream.synchronize();
        tx.commit(diff.scratch.freeAndReset);
        m.max_l = new_l;
        m.max_cond = new_cond;
        m.max_n_tok = new_n_tok;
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
        if (text_len == 0 or text_len > cond_len or ref_start > cond_len or cond_len >= l_total) return error.InvalidShape;
        if (indicator_host.len != l_total or pos_ids_host.len != try diff.scratch.checkedMul(l_total, 3)) return error.InvalidShape;
        const text_bytes = try diff.scratch.checkedMul(text_len, cfg.llm_features_dim * 2);
        if (llm_features_host_opt) |host_bytes| {
            if (host_bytes.len < text_bytes) return error.InvalidShape;
        } else if (llm_features_dev_or_null == 0) return error.InvalidShape;
        const num_ref = cond_len - ref_start;
        if (ref_latents_host_opt) |rl| {
            if (rl.len < try diff.scratch.checkedMul(num_ref, cfg.ref_in_channels)) return error.InvalidShape;
        }

        try m.ensureScratch(cond_len, l_total);
        m.prepared_cond = 0;
        m.prepared_l = 0;
        m.step_has_delayed_amax = false;
        m.amax_ping = 0;

        if (llm_features_host_opt) |host_bytes| {
            try m.llm_feat_dev.uploadAsync(0, host_bytes[0..text_bytes], m.stream.handle);
        } else if (llm_features_dev_or_null != m.llm_feat_dev.ptr) {
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(m.llm_feat_dev.ptr, llm_features_dev_or_null, text_bytes, m.stream.handle), "copy llm feat");
        }
        try m.ind_dev.uploadAsync(0, std.mem.sliceAsBytes(indicator_host), m.stream.handle);
        try m.pos_ids_dev.uploadAsync(0, std.mem.sliceAsBytes(pos_ids_host), m.stream.handle);

        try ks.buildMrope(&m.k, m.stream, m.pos_ids_dev.ptr, m.inv_freq_buf.ptr, m.cos_dev.ptr, m.sin_dev.ptr, l_total);
        try ks.rmsnorm(&m.k, m.stream, m.llm_feat_dev.ptr, m.w.llm_cond_norm, m.llm_norm_dev.ptr, text_len, cfg.llm_features_dim, cfg.cond_norm_eps);
        try m.gemms.run(m.stream, m.llm_norm_dev.ptr, m.w.llm_cond_proj_w, m.llm_proj_dev.ptr, text_len, H, cfg.llm_features_dim, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.llm_cond_proj_b, m.llm_proj_dev.ptr, text_len, H);

        var ref_proj_ptr: u64 = 0;
        if (ref_latents_host_opt) |rl| {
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
        m.prepared_cond = cond_len;
        m.prepared_l = l_total;
    }

    pub fn forwardStep(m: *Model, t_val: f32, cond_len: usize, l_total: usize, layer0_dump_host: ?[]f32) !void {
        if (cond_len != m.prepared_cond or l_total != m.prepared_l) return error.InvalidShape;
        const l_pad = fp4.pad128(l_total);
        const attn_scale = @as(f32, @floatCast(1.0 / @sqrt(@as(f64, D))));
        const qs: ?*QuantState = if (m.quant) |*q| q else null;
        const prev_base: u64 = if (qs) |q| q.delayed_amax_buf.ptr + m.amax_ping * cfg.layers * 4 * 4 else 0;
        const next_base: u64 = if (qs) |q| q.delayed_amax_buf.ptr + (1 - m.amax_ping) * cfg.layers * 4 * 4 else 0;
        if (qs != null) {
            try m.d.check(m.d.api.cuMemsetD32Async(next_base, 0, cfg.layers * 4, m.stream.handle), "zero next amax");
        }
        const use_delayed = (qs != null) and m.step_has_delayed_amax;

        try ks.packZBf16(&m.k, m.stream, m.z_f32_dev.ptr, m.x_lat_dev.ptr, cond_len, l_total);
        try m.gemms.run(m.stream, m.x_lat_dev.ptr, m.w.input_proj_w, m.x_proj_dev.ptr, l_total, H, cfg.in_channels, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.input_proj_b, m.x_proj_dev.ptr, l_total, H);
        try ks.combineStepInput(&m.k, m.stream, m.x_proj_dev.ptr, m.cond_bias_dev.ptr, m.h_buf.ptr, cond_len, l_total);

        try ks.tSinusoidal(&m.k, m.stream, t_val, m.t_emb_in.ptr);
        try m.gemms.run(m.stream, m.t_emb_in.ptr, m.w.t_mlp_in_w, m.t_mlp_1.ptr, 1, H, H, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.t_mlp_in_b, m.t_mlp_1.ptr, 1, H);
        try ks.silu(&m.k, m.stream, m.t_mlp_1.ptr, m.t_mlp_1.ptr, H);
        try m.gemms.run(m.stream, m.t_mlp_1.ptr, m.w.t_mlp_out_w, m.t_mlp_2.ptr, 1, H, H, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.t_mlp_out_b, m.t_mlp_2.ptr, 1, H);
        try m.gemms.run(m.stream, m.t_mlp_2.ptr, m.w.adaln_proj_w, m.adaln_in.ptr, 1, A, H, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.adaln_proj_b, m.adaln_in.ptr, 1, A);
        try ks.silu(&m.k, m.stream, m.adaln_in.ptr, m.adaln_in.ptr, A);

        for (0..cfg.layers) |i| {
            const b = m.w.blocks[i];
            const dst = m.mod_buf.ptr + i * 4 * H * 2;
            try m.gemms.run(m.stream, m.adaln_in.ptr, b.adaln_w, dst, 1, 4 * H, A, .bf16);
            try ks.addBias(&m.k, m.stream, b.adaln_b, dst, 1, 4 * H);
            try ks.modTanh(&m.k, m.stream, dst);
        }

        for (0..cfg.layers) |i| {
            const b = m.w.blocks[i];
            const mod_i = m.mod_buf.ptr + i * 4 * H * 2;
            const s_msa = mod_i;
            const g_msa = mod_i + H * 2;
            const s_mlp = mod_i + 2 * H * 2;
            const g_mlp = mod_i + 3 * H * 2;

            if (b.qkv_fp4) |qw| {
                const q = qs.?;
                const slot: usize = i * 4 + 0;
                const next_p = next_base + slot * 4;
                if (i == 0) {
                    if (use_delayed) {
                        try q.qk.runModRmsnormNvfp4(m.stream, m.h_buf.ptr, b.norm_1, s_msa, prev_base + slot * 4, qw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, next_p, l_total, l_pad, cfg.norm_eps);
                    } else {
                        try ks.modRmsnorm(&m.k, m.stream, m.h_buf.ptr, b.norm_1, s_msa, m.xn_buf.ptr, l_total, cfg.norm_eps);
                        try q.qk.runAbsmax(m.d, m.stream, m.xn_buf.ptr, next_p, l_total * H);
                        try q.qk.runQuant(m.stream, m.xn_buf.ptr, next_p, qw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.t_act_buf.ptr, q.alpha_buf.ptr, 0, l_total, H, l_pad);
                    }
                } else if (!use_delayed) {
                    try q.qk.runAbsmax(m.d, m.stream, m.xn_buf.ptr, next_p, l_total * H);
                    try q.qk.runQuant(m.stream, m.xn_buf.ptr, next_p, qw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.t_act_buf.ptr, q.alpha_buf.ptr, 0, l_total, H, l_pad);
                }
                try q.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, qw, q.alpha_buf.ptr, m.qkv_buf.ptr, l_pad);
            } else {
                if (i == 0) try ks.modRmsnorm(&m.k, m.stream, m.h_buf.ptr, b.norm_1, s_msa, m.xn_buf.ptr, l_total, cfg.norm_eps);
                try m.gemms.run(m.stream, m.xn_buf.ptr, b.qkv, m.qkv_buf.ptr, l_total, 3 * H, H, .bf16);
            }

            if (qs) |q| {
                try q.qk.runQkMropePackMxfp8(m.stream, m.qkv_buf.ptr, b.norm_q, b.norm_k, m.cos_dev.ptr, m.sin_dev.ptr, m.q_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, l_total, heads, cfg.norm_eps);
                if (b.to_out_fp4) |ow| {
                    const slot: usize = i * 4 + 1;
                    const next_p = next_base + slot * 4;
                    if (use_delayed) {
                        try q.qk.runFa2Mxfp8Nvfp4(m.stream, m.q_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, prev_base + slot * 4, ow.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, next_p, l_total, heads, attn_scale);
                    } else {
                        try q.qk.runFa2Mxfp8Only(m.stream, m.q_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, m.attn_out.ptr, l_total, heads, attn_scale);
                        try q.qk.runAbsmax(m.d, m.stream, m.attn_out.ptr, next_p, l_total * H);
                        try q.qk.runQuant(m.stream, m.attn_out.ptr, next_p, ow.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.t_act_buf.ptr, q.alpha_buf.ptr, 0, l_total, H, l_pad);
                    }
                    try q.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, ow, q.alpha_buf.ptr, m.proj_buf.ptr, l_pad);
                } else {
                    try q.qk.runFa2Mxfp8Only(m.stream, m.q_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, m.attn_out.ptr, l_total, heads, attn_scale);
                    try m.gemms.run(m.stream, m.attn_out.ptr, b.to_out, m.proj_buf.ptr, l_total, H, H, .bf16);
                }
            } else {
                try ks.qkMropeD256(&m.k, m.stream, m.qkv_buf.ptr, b.norm_q, b.norm_k, m.cos_dev.ptr, m.sin_dev.ptr, m.q_buf.ptr, m.k_buf.ptr, m.v_buf.ptr, l_total, heads, cfg.norm_eps);
                try ks.fa2Bf16D256(&m.k, m.stream, m.q_buf.ptr, m.k_buf.ptr, m.v_buf.ptr, m.attn_out.ptr, l_total, heads, attn_scale);
                try m.gemms.run(m.stream, m.attn_out.ptr, b.to_out, m.proj_buf.ptr, l_total, H, H, .bf16);
            }

            if (b.w13_fp4) |mw| {
                const q = qs.?;
                const slot: usize = i * 4 + 2;
                const next_p = next_base + slot * 4;
                if (use_delayed) {
                    try q.qk.runSandwichAddModRmsnormNvfp4(m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.norm_2, g_msa, b.ffn_norm_1, s_mlp, prev_base + slot * 4, mw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, next_p, l_total, l_pad, cfg.norm_eps);
                } else {
                    try ks.sandwichAddModRmsnorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.norm_2, g_msa, b.ffn_norm_1, s_mlp, m.xn_buf.ptr, l_total, cfg.norm_eps);
                    try q.qk.runAbsmax(m.d, m.stream, m.xn_buf.ptr, next_p, l_total * H);
                    try q.qk.runQuant(m.stream, m.xn_buf.ptr, next_p, mw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.t_act_buf.ptr, q.alpha_buf.ptr, 0, l_total, H, l_pad);
                }
                try q.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, mw, q.alpha_buf.ptr, m.w13_out_buf.ptr, l_pad);
            } else {
                try ks.sandwichAddModRmsnorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.norm_2, g_msa, b.ffn_norm_1, s_mlp, m.xn_buf.ptr, l_total, cfg.norm_eps);
                try m.gemms.run(m.stream, m.xn_buf.ptr, b.w13, m.w13_out_buf.ptr, l_total, 2 * F, H, .bf16);
            }

            if (b.w2_fp4) |w2w| {
                const q = qs.?;
                const slot: usize = i * 4 + 3;
                const next_p = next_base + slot * 4;
                if (use_delayed) {
                    try q.qk.runSwigluNvfp4(m.stream, m.w13_out_buf.ptr, prev_base + slot * 4, w2w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, next_p, l_total, l_pad, F);
                } else {
                    try ks.swiglu(&m.k, m.stream, m.w13_out_buf.ptr, m.act_buf.ptr, l_total, F);
                    try q.qk.runAbsmax(m.d, m.stream, m.act_buf.ptr, next_p, l_total * F);
                    try q.qk.runQuant(m.stream, m.act_buf.ptr, next_p, w2w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.t_act_buf.ptr, q.alpha_buf.ptr, 0, l_total, F, l_pad);
                }
                try q.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, w2w, q.alpha_buf.ptr, m.proj_buf.ptr, l_pad);
            } else {
                try ks.swiglu(&m.k, m.stream, m.w13_out_buf.ptr, m.act_buf.ptr, l_total, F);
                try m.gemms.run(m.stream, m.act_buf.ptr, b.w2, m.proj_buf.ptr, l_total, H, F, .bf16);
            }

            if (i + 1 < cfg.layers) {
                const nb = m.w.blocks[i + 1];
                const s_msa_next = m.mod_buf.ptr + (i + 1) * 4 * H * 2;
                if (use_delayed) {
                    if (nb.qkv_fp4) |nqw| {
                        const q = qs.?;
                        const nslot: usize = (i + 1) * 4 + 0;
                        try q.qk.runSandwichAddModRmsnormNvfp4(m.stream, m.h_buf.ptr, m.proj_buf.ptr, b.ffn_norm_2, g_mlp, nb.norm_1, s_msa_next, prev_base + nslot * 4, nqw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, next_base + nslot * 4, l_total, l_pad, cfg.norm_eps);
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
                if (dst.len != l_total * H) return error.InvalidShape;
                const tmp = try m.gpa.alloc(u16, l_total * H);
                defer m.gpa.free(tmp);
                try m.stream.synchronize();
                try cuda.memory.download(m.d, m.h_buf.ptr, std.mem.sliceAsBytes(tmp));
                for (tmp, dst) |bv, *f| f.* = @bitCast(@as(u32, bv) << 16);
            }
        }

        if (qs != null) {
            m.amax_ping = 1 - m.amax_ping;
            m.step_has_delayed_amax = true;
        }

        try ks.silu(&m.k, m.stream, m.adaln_in.ptr, m.adaln_silu.ptr, A);
        try m.gemms.run(m.stream, m.adaln_silu.ptr, m.w.final_norm_mod_w, m.final_scale.ptr, 1, H, A, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.final_norm_mod_b, m.final_scale.ptr, 1, H);
        try ks.finalNormMod(&m.k, m.stream, m.h_buf.ptr, m.final_scale.ptr, m.final_norm_out.ptr, l_total, cfg.final_norm_eps);
        try m.gemms.run(m.stream, m.final_norm_out.ptr, m.w.final_lin_w, m.final_out.ptr, l_total, cfg.in_channels, H, .bf16);
        try ks.addBias(&m.k, m.stream, m.w.final_lin_b, m.final_out.ptr, l_total, cfg.in_channels);
    }

    pub const CancelCheck = struct {
        ctx: *anyopaque,
        cancelled: *const fn (*anyopaque) bool,

        pub fn isCancelled(cc: ?CancelCheck) bool {
            return if (cc) |c| c.cancelled(c.ctx) else false;
        }
    };

    pub fn runStepLoop(steps: usize, cancel_check: ?CancelCheck, step: anytype) !void {
        for (0..steps) |step_idx| {
            if (CancelCheck.isCancelled(cancel_check)) return error.Cancelled;
            try step.run(step_idx);
        }
    }

    pub fn runDiffusion(m: *Model, z0_f32: []align(1) const f32, t_pairs: []const [2]f32, cond_len: usize, l_total: usize, v0_out_host: ?[]f32, z_final_out_host: []f32, layer0_dump_host: ?[]f32) !void {
        return m.runDiffusionCancelable(z0_f32, t_pairs, cond_len, l_total, v0_out_host, z_final_out_host, layer0_dump_host, null);
    }

    pub fn runDiffusionCancelable(m: *Model, z0_f32: []align(1) const f32, t_pairs: []const [2]f32, cond_len: usize, l_total: usize, v0_out_host: ?[]f32, z_final_out_host: []f32, layer0_dump_host: ?[]f32, cancel_check: ?CancelCheck) !void {
        if (cond_len == 0 or cond_len >= l_total or t_pairs.len == 0) return error.InvalidShape;
        if (cond_len != m.prepared_cond or l_total != m.prepared_l) return error.InvalidShape;
        const n_tok = l_total - cond_len;
        const need = try diff.scratch.checkedMul(n_tok, cfg.in_channels);
        if (z0_f32.len != need or z_final_out_host.len != need) return error.InvalidShape;
        if (v0_out_host) |v0| if (v0.len != need) return error.InvalidShape;
        if (CancelCheck.isCancelled(cancel_check)) return error.Cancelled;

        m.step_has_delayed_amax = false;
        m.amax_ping = 0;
        try m.z_f32_dev.uploadAsync(0, std.mem.sliceAsBytes(z0_f32), m.stream.handle);
        defer m.stream.synchronize() catch {};

        const Stepper = struct {
            m: *Model,
            t_pairs: []const [2]f32,
            cond_len: usize,
            l_total: usize,
            n_tok: usize,
            v0_out_host: ?[]f32,
            layer0_dump_host: ?[]f32,
            fn run(st: @This(), step_idx: usize) !void {
                const pair = st.t_pairs[step_idx];
                try st.m.forwardStep(pair[0], st.cond_len, st.l_total, if (step_idx == 0) st.layer0_dump_host else null);
                try ks.sliceVEulerF32(&st.m.k, st.m.stream, st.m.final_out.ptr, if (step_idx == 0 and st.v0_out_host != null) st.m.v_f32_dev.ptr else 0, st.m.z_f32_dev.ptr, st.cond_len, st.n_tok, pair[1] - pair[0]);
                if (step_idx == 0 and st.v0_out_host != null) {
                    try st.m.stream.synchronize();
                    try cuda.memory.download(st.m.d, st.m.v_f32_dev.ptr, std.mem.sliceAsBytes(st.v0_out_host.?));
                }
            }
        };
        try runStepLoop(t_pairs.len, cancel_check, Stepper{ .m = m, .t_pairs = t_pairs, .cond_len = cond_len, .l_total = l_total, .n_tok = n_tok, .v0_out_host = v0_out_host, .layer0_dump_host = layer0_dump_host });
        try m.stream.synchronize();
        if (CancelCheck.isCancelled(cancel_check)) return error.Cancelled;
        try cuda.memory.download(m.d, m.z_f32_dev.ptr, std.mem.sliceAsBytes(z_final_out_host));
    }
};
