//! Qwen-Image-2.1 DiT forward pass on CUDA: BF16 + optional Blackwell NVFP4/MXFP8 + prefix KV cache + B=2 CFG.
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
const half = D / 2;

const helpers = @import("cuda_model_helpers.zig");
pub const seconds = helpers.seconds;
const makeTimestepEmb = helpers.makeTimestepEmb;
const fillRopeTable = helpers.fillRopeTable;
pub const simpleFluxSigmas = helpers.simpleFluxSigmas;

pub const PrefixLengths = struct {
    cond: usize,
    uncond: usize,
};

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
        var delayed = try cuda.DeviceBuffer.alloc(d, 2 * cfg.layers * 3 * 4);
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
    owns_gemms: bool = true,

    max_img_tok: usize = 0,
    max_txt_tok: usize = 0,
    max_kv_seq: usize = 0,
    max_work_rows: usize = 0,
    step_has_delayed_amax: bool = false,
    amax_ping: usize = 0,

    t_in_buf: cuda.DeviceBuffer,
    temb_buf: cuda.DeviceBuffer,
    mod_buf: cuda.DeviceBuffer,
    norm_out_scale: cuda.DeviceBuffer,
    silu_tmp: cuda.DeviceBuffer,

    fp4_q_buf: cuda.DeviceBuffer,
    fp4_s_buf: cuda.DeviceBuffer,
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

    /// Allocate `Model` at its final heap address before any `&m.gemms.lt` reference is taken.
    pub fn initHeapShell(gpa: std.mem.Allocator, d: *const cuda.Driver) !*Model {
        const empty = diff.scratch.empty(d);
        const m = try gpa.create(Model);
        m.* = .{
            .gpa = gpa,
            .d = d,
            .stream = undefined,
            .k = undefined,
            .gemms = undefined,
            .quant = null,
            .w = undefined,
            .t_in_buf = empty,
            .temb_buf = empty,
            .mod_buf = empty,
            .norm_out_scale = empty,
            .silu_tmp = empty,
            .fp4_q_buf = empty,
            .fp4_s_buf = empty,
            .h_buf = empty,
            .xn_buf = empty,
            .qkv_buf = empty,
            .q_buf = empty,
            .attn_out = empty,
            .proj_buf = empty,
            .gu_buf = empty,
            .act_buf = empty,
            .lat_work = empty,
            .v_step_out = empty,
            .rope_tgt = empty,
            .txt_in_dev = empty,
            .rope_pref = empty,
            .k_cache_c = empty,
            .v_cache_c = empty,
            .k_cache_u = empty,
            .v_cache_u = empty,
            .fa2_k_fp8 = empty,
            .fa2_v_fp8 = empty,
            .fa2_k_sc = empty,
            .fa2_v_sc = empty,
        };
        return m;
    }

    /// Rebind every cached cuBLASLt plan to `gemms`'s live `lt` handle address.
    pub fn rebindGemmPlanOwners(gemms: *cuda.vit.Gemms) void {
        var it = gemms.plans.valueIterator();
        while (it.next()) |plan| plan.lt = &gemms.lt;
    }

    /// Rebind every cached cuBLASLt and NVFP4 owner pointer to `m.gemms.lt`.
    pub fn rebindOwnerPointers(m: *Model) void {
        rebindGemmPlanOwners(&m.gemms);
        if (m.quant) |*q| {
            q.fp4_gemms.lt = &m.gemms.lt;
            var fit = q.fp4_gemms.plans.valueIterator();
            while (fit.next()) |plan| plan.lt = &m.gemms.lt;
        }
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dit_dir: []const u8, precision: fp4.Precision, lora_path: ?[]const u8, lora_scale: f32) !*Model {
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
        m.w = try wts.load(gpa, io, d, m.stream, &m.k, qk_ptr, &m.gemms, dit_dir, precision, lora_path, lora_scale);
        errdefer m.w.deinit();
        rebindOwnerPointers(m);
        errdefer {
            m.freeScratch();
            m.freeFixedBuffers();
        }

        m.t_in_buf = try cuda.DeviceBuffer.alloc(d, 2 * cfg.time_dim * 2);
        m.temb_buf = try cuda.DeviceBuffer.alloc(d, 2 * H * 2);
        m.mod_buf = try cuda.DeviceBuffer.alloc(d, 2 * 4 * H * 2);
        m.norm_out_scale = try cuda.DeviceBuffer.alloc(d, 2 * H * 2);
        m.silu_tmp = try cuda.DeviceBuffer.alloc(d, 2 * H * 2);
        try m.ensureScratch(4608, 512);
        return m;
    }

    fn freeFixedBuffers(m: *Model) void {
        for ([_]*cuda.DeviceBuffer{ &m.t_in_buf, &m.temb_buf, &m.mod_buf, &m.norm_out_scale, &m.silu_tmp }) |b| diff.scratch.freeAndReset(b);
    }

    fn freeScratch(m: *Model) void {
        for ([_]*cuda.DeviceBuffer{
            &m.fa2_v_sc,  &m.fa2_k_sc,   &m.fa2_v_fp8, &m.fa2_k_fp8,
            &m.v_cache_u, &m.k_cache_u,  &m.v_cache_c, &m.k_cache_c,
            &m.rope_pref, &m.txt_in_dev, &m.rope_tgt,  &m.v_step_out,
            &m.lat_work,  &m.act_buf,    &m.gu_buf,    &m.proj_buf,
            &m.attn_out,  &m.q_buf,      &m.qkv_buf,   &m.xn_buf,
            &m.h_buf,     &m.fp4_s_buf,  &m.fp4_q_buf,
        }) |b| diff.scratch.freeAndReset(b);
        m.max_img_tok = 0;
        m.max_txt_tok = 0;
        m.max_kv_seq = 0;
        m.max_work_rows = 0;
        m.step_has_delayed_amax = false;
        m.amax_ping = 0;
    }

    pub fn deinit(m: *Model) void {
        m.freeScratch();
        m.freeFixedBuffers();
        m.w.deinit();
        if (m.quant) |*q| q.deinit();
        if (m.owns_gemms) m.gemms.deinit();
        m.k.unload();
        m.stream.deinit();
        m.gpa.destroy(m);
    }

    pub fn ensureScratch(m: *Model, img_tok: usize, txt_tok: usize) !void {
        if (img_tok == 0 or txt_tok == 0) return error.InvalidShape;
        const need_kv = try diff.scratch.checkedAdd(img_tok, txt_tok);
        const need_work = fp4.pad128(@max(try diff.scratch.checkedMul(2, img_tok), txt_tok));
        if (img_tok <= m.max_img_tok and txt_tok <= m.max_txt_tok and need_kv <= m.max_kv_seq and need_work <= m.max_work_rows) return;

        const new_img = @max(img_tok, m.max_img_tok);
        const new_txt = @max(txt_tok, m.max_txt_tok);
        const new_kv = @max(need_kv, m.max_kv_seq);
        const new_work = @max(need_work, m.max_work_rows);
        const d = m.d;

        var tx: diff.scratch.Tx(cuda.DeviceBuffer, 24) = .{};
        errdefer tx.rollback(diff.scratch.freeAndReset);

        if (m.w.precision != .bf16) {
            try diff.scratch.stageGrow(24, &tx, d, &m.fp4_q_buf, try diff.scratch.checkedMul(new_work, F / 2));
            try diff.scratch.stageGrow(24, &tx, d, &m.fp4_s_buf, fp4.scaleBytes(new_work, F));
            const max_kv_tiles = (new_kv + 63) / 64;
            const fp8_bytes = try diff.scratch.checkedMul(heads * max_kv_tiles, 8192);
            const sc_bytes = try diff.scratch.checkedMul(heads * max_kv_tiles, 256);
            try diff.scratch.stageGrow(24, &tx, d, &m.fa2_k_fp8, fp8_bytes);
            try diff.scratch.stageGrow(24, &tx, d, &m.fa2_v_fp8, fp8_bytes);
            try diff.scratch.stageGrow(24, &tx, d, &m.fa2_k_sc, sc_bytes);
            try diff.scratch.stageGrow(24, &tx, d, &m.fa2_v_sc, sc_bytes);
        }

        try diff.scratch.stageGrow(24, &tx, d, &m.h_buf, try diff.scratch.checkedMul(new_work, H * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.xn_buf, try diff.scratch.checkedMul(new_work, H * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.qkv_buf, try diff.scratch.checkedMul(new_work, 3 * H * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.q_buf, try diff.scratch.checkedMul(new_work, H * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.attn_out, try diff.scratch.checkedMul(new_work, H * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.proj_buf, try diff.scratch.checkedMul(new_work, H * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.gu_buf, try diff.scratch.checkedMul(new_work, 2 * F * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.act_buf, try diff.scratch.checkedMul(new_work, F * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.lat_work, try diff.scratch.checkedMul(new_work, cfg.channels * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.v_step_out, try diff.scratch.checkedMul(new_work, cfg.channels * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.rope_tgt, try diff.scratch.checkedMul(new_img, 4 * half * 4));

        try diff.scratch.stageGrow(24, &tx, d, &m.txt_in_dev, try diff.scratch.checkedMul(new_txt, H * 2));
        try diff.scratch.stageGrow(24, &tx, d, &m.rope_pref, try diff.scratch.checkedMul(new_txt, 2 * half * 4));

        const kv_bytes = try diff.scratch.checkedMul(cfg.layers * new_kv, H * 2);
        try diff.scratch.stageGrow(24, &tx, d, &m.k_cache_c, kv_bytes);
        try diff.scratch.stageGrow(24, &tx, d, &m.v_cache_c, kv_bytes);
        try diff.scratch.stageGrow(24, &tx, d, &m.k_cache_u, kv_bytes);
        try diff.scratch.stageGrow(24, &tx, d, &m.v_cache_u, kv_bytes);

        if (tx.count > 0) try m.stream.synchronize();
        tx.commit(diff.scratch.freeAndReset);
        m.max_img_tok = new_img;
        m.max_txt_tok = new_txt;
        m.max_kv_seq = new_kv;
        m.max_work_rows = new_work;
    }

    inline fn delayedAmaxPtr(q: *const QuantState, ping: usize, layer: usize, op: usize) u64 {
        return q.delayed_amax_buf.ptr + ((ping * cfg.layers + layer) * 3 + op) * 4;
    }

    pub fn fp4MatmulQuantized(m: *Model, x_bf16: u64, fw: fp4.Fp4Weight, y_bf16: u64, rows: usize, need_absmax: bool, amax_ptr: u64) !void {
        const q = &(m.quant.?);
        if (need_absmax) try q.qk.runAbsmax(m.d, m.stream, x_bf16, amax_ptr, rows * fw.k);
        const m_pad = fp4.pad128(rows);
        try q.qk.runQuant(m.stream, x_bf16, amax_ptr, fw.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.t_act_buf.ptr, q.alpha_buf.ptr, 0, rows, fw.k, m_pad);
        try q.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, fw, q.alpha_buf.ptr, y_bf16, m_pad);
    }

    pub fn computeModulation(m: *Model, ts: []const f32) !void {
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

    pub fn runBlock(m: *Model, layer: usize, rows: usize, batch_rows: usize, mod_stride: usize, cos_ptr: u64, sin_ptr: u64, kc0: u64, vc0: u64, kc1: u64, vc1: u64, p0_0: usize, p0_1: usize, is_causal_prefix: bool, use_delayed: bool, record_step0: bool, prev_ping: usize, cur_ping: usize) !void {
        const b = m.w.blocks[layer];
        const qs: ?*QuantState = if (m.quant) |*q| q else null;
        const mod_s1 = m.mod_buf.ptr;
        const mod_g1 = m.mod_buf.ptr + H * 2;
        const mod_s2 = m.mod_buf.ptr + 2 * H * 2;
        const mod_g2 = m.mod_buf.ptr + 3 * H * 2;
        const scale = @as(f32, @floatCast(1.0 / @sqrt(@as(f64, D))));
        const m_pad = fp4.pad128(rows);

        if (b.qkv_fp4) |qkv_w| {
            const q = qs.?;
            if (use_delayed) {
                try q.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, qkv_w, q.alpha_buf.ptr, m.qkv_buf.ptr, m_pad);
            } else {
                const ax = if (record_step0) delayedAmaxPtr(q, 0, layer, 0) else q.amax_u32_buf.ptr;
                try m.fp4MatmulQuantized(m.xn_buf.ptr, qkv_w, m.qkv_buf.ptr, rows, false, ax);
            }
        } else {
            try m.gemms.run(m.stream, m.xn_buf.ptr, b.qkv, m.qkv_buf.ptr, rows, 3 * H, H, .bf16);
        }

        try ks.qkRope(&m.k, m.stream, m.qkv_buf.ptr, b.norm_q, b.norm_k, cos_ptr, sin_ptr, m.q_buf.ptr, kc0, vc0, kc1, vc1, rows, batch_rows, heads, p0_0, p0_1, cfg.eps);

        const need_out_amax = (!is_causal_prefix) and (b.to_out_fp4 != null);
        if (is_causal_prefix) {
            try ks.runPattnCausal(&m.k, m.stream, m.q_buf.ptr, kc0, vc0, m.attn_out.ptr, 0, rows, heads, scale);
        } else {
            const amax_ptr: u64 = if (need_out_amax) blk: {
                const q = qs.?;
                try m.d.check(m.d.api.cuMemsetD32Async(q.amax_u32_buf.ptr, 0, 1, m.stream.handle), "zero amax");
                break :blk q.amax_u32_buf.ptr;
            } else 0;
            const n = if (batch_rows > 0) batch_rows else rows;
            if (qs) |q| {
                try q.qk.runFa2Mxfp8(m.stream, m.q_buf.ptr, kc0, vc0, m.fa2_k_fp8.ptr, m.fa2_k_sc.ptr, m.fa2_v_fp8.ptr, m.fa2_v_sc.ptr, m.attn_out.ptr, amax_ptr, p0_0, n, heads, scale);
                if (batch_rows > 0 and rows == 2 * batch_rows) {
                    try q.qk.runFa2Mxfp8(m.stream, m.q_buf.ptr + n * H * 2, kc1, vc1, m.fa2_k_fp8.ptr, m.fa2_k_sc.ptr, m.fa2_v_fp8.ptr, m.fa2_v_sc.ptr, m.attn_out.ptr + n * H * 2, amax_ptr, p0_1, n, heads, scale);
                }
            } else {
                try ks.runFa2Rect(&m.k, m.stream, m.q_buf.ptr, kc0, vc0, m.attn_out.ptr, amax_ptr, p0_0, n, heads, scale, true);
                if (batch_rows > 0 and rows == 2 * batch_rows) {
                    try ks.runFa2Rect(&m.k, m.stream, m.q_buf.ptr + n * H * 2, kc1, vc1, m.attn_out.ptr + n * H * 2, amax_ptr, p0_1, n, heads, scale, true);
                }
            }
        }

        if (b.to_out_fp4) |out_w| {
            try m.fp4MatmulQuantized(m.attn_out.ptr, out_w, m.proj_buf.ptr, rows, !need_out_amax, qs.?.amax_u32_buf.ptr);
        } else {
            try m.gemms.run(m.stream, m.attn_out.ptr, b.to_out, m.proj_buf.ptr, rows, H, H, .bf16);
        }

        if (b.gate_up_fp4) |gu_w| {
            const q = qs.?;
            if (use_delayed) {
                try q.qk.runGateAddModNormNvfp4(m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g1, mod_s2, delayedAmaxPtr(q, prev_ping, layer, 1), gu_w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, delayedAmaxPtr(q, cur_ping, layer, 1), rows, m_pad, H, batch_rows, mod_stride, cfg.eps);
                try q.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, gu_w, q.alpha_buf.ptr, m.gu_buf.ptr, m_pad);
            } else {
                const ax = if (record_step0) delayedAmaxPtr(q, 0, layer, 1) else q.amax_u32_buf.ptr;
                try q.qk.runGateAddModNormAbsmax(m.d, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g1, mod_s2, m.xn_buf.ptr, ax, rows, H, batch_rows, mod_stride, cfg.eps);
                try m.fp4MatmulQuantized(m.xn_buf.ptr, gu_w, m.gu_buf.ptr, rows, false, ax);
            }
        } else {
            try ks.gateAddModNorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g1, mod_s2, m.xn_buf.ptr, rows, H, batch_rows, mod_stride, cfg.eps);
            try m.gemms.run(m.stream, m.xn_buf.ptr, b.gate_up, m.gu_buf.ptr, rows, 2 * F, H, .bf16);
        }

        if (b.mlp_out_fp4) |mo_w| {
            const q = qs.?;
            if (use_delayed) {
                try q.qk.runSwigluNvfp4(m.stream, m.gu_buf.ptr, delayedAmaxPtr(q, prev_ping, layer, 2), mo_w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, delayedAmaxPtr(q, cur_ping, layer, 2), rows, m_pad, F);
                try q.fp4_gemms.run(m.stream, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, mo_w, q.alpha_buf.ptr, m.proj_buf.ptr, m_pad);
            } else {
                const ax = if (record_step0) delayedAmaxPtr(q, 0, layer, 2) else q.amax_u32_buf.ptr;
                try q.qk.runSwigluAbsmax(m.d, m.stream, m.gu_buf.ptr, m.act_buf.ptr, ax, rows, F);
                try m.fp4MatmulQuantized(m.act_buf.ptr, mo_w, m.proj_buf.ptr, rows, false, ax);
            }
        } else {
            try ks.swiglu(&m.k, m.stream, m.gu_buf.ptr, m.act_buf.ptr, rows, F);
            try m.gemms.run(m.stream, m.act_buf.ptr, b.mlp_out, m.proj_buf.ptr, rows, H, F, .bf16);
        }

        if (layer + 1 < cfg.layers) {
            if (m.w.blocks[layer + 1].qkv_fp4) |next_qkv_w| {
                const q = qs.?;
                if (use_delayed) {
                    try q.qk.runGateAddModNormNvfp4(m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g2, mod_s1, delayedAmaxPtr(q, prev_ping, layer + 1, 0), next_qkv_w.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, delayedAmaxPtr(q, cur_ping, layer + 1, 0), rows, m_pad, H, batch_rows, mod_stride, cfg.eps);
                } else {
                    const ax = if (record_step0) delayedAmaxPtr(q, 0, layer + 1, 0) else q.amax_u32_buf.ptr;
                    try q.qk.runGateAddModNormAbsmax(m.d, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g2, mod_s1, m.xn_buf.ptr, ax, rows, H, batch_rows, mod_stride, cfg.eps);
                }
            } else {
                try ks.gateAddModNorm(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g2, mod_s1, m.xn_buf.ptr, rows, H, batch_rows, mod_stride, cfg.eps);
            }
        } else {
            try ks.gateAdd(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g2, rows, H, batch_rows, mod_stride);
        }
    }

    /// Reserve all scratch for both CFG prefixes once, compute prefix KV caches, and upload target RoPE.
    pub fn preparePrefixes(m: *Model, emb_c: []align(1) const u16, emb_u: ?[]align(1) const u16, img_lh: usize, img_lw: usize) !PrefixLengths {
        if (img_lh == 0 or img_lw == 0 or emb_c.len == 0 or emb_c.len % H != 0) return error.InvalidShape;
        const len_c = emb_c.len / H;
        var len_u: usize = 0;
        if (emb_u) |u| {
            if (u.len == 0 or u.len % H != 0) return error.InvalidShape;
            len_u = u.len / H;
        }
        const n = try diff.scratch.checkedMul(img_lh, img_lw);
        try m.ensureScratch(n, @max(len_c, len_u));
        m.step_has_delayed_amax = false;
        m.amax_ping = 0;

        _ = try m.computePrefixKv(emb_c, true, img_lh, img_lw);
        if (emb_u) |u| _ = try m.computePrefixKv(u, false, img_lh, img_lw);
        try m.prepareTargetRope(img_lh, img_lw, len_c, if (len_u > 0) len_u else null);
        return .{ .cond = len_c, .uncond = len_u };
    }

    pub fn computePrefixKv(m: *Model, emb_bf16: []align(1) const u16, is_cond: bool, img_lh: usize, img_lw: usize) !usize {
        if (emb_bf16.len == 0 or emb_bf16.len % H != 0) return error.InvalidShape;
        const l = emb_bf16.len / H;
        const n = try diff.scratch.checkedMul(img_lh, img_lw);
        if (l > m.max_txt_tok or n > m.max_img_tok or try diff.scratch.checkedAdd(n, l) > m.max_kv_seq or fp4.pad128(l) > m.max_work_rows) {
            return error.ScratchTooSmall;
        }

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
            const q = &(m.quant.?);
            try q.qk.runModNormAbsmax(m.d, m.stream, m.h_buf.ptr, m.mod_buf.ptr, m.xn_buf.ptr, q.amax_u32_buf.ptr, l, H, 0, 0, cfg.eps);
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
        const n = try diff.scratch.checkedMul(img_lh, img_lw);
        if (n == 0 or n > m.max_img_tok) return error.ScratchTooSmall;
        const batches: usize = if (pos_u != null) 2 else 1;
        const total_rows = batches * n;
        const pt = try m.gpa.alloc(f32, total_rows);
        defer m.gpa.free(pt);
        const ph = try m.gpa.alloc(f32, total_rows);
        defer m.gpa.free(ph);
        const pw = try m.gpa.alloc(f32, total_rows);
        defer m.gpa.free(pw);

        const h_off: f32 = @as(f32, @floatFromInt(img_lh)) * 0.5;
        const w_off: f32 = @as(f32, @floatFromInt(img_lw)) * 0.5;
        const positions = [2]f32{ @floatFromInt(pos_c), @floatFromInt(pos_u orelse pos_c) };
        for (0..batches) |bi| {
            for (0..img_lh) |yi| {
                const yval = @as(f32, @floatFromInt(yi)) - h_off;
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
        const n = try diff.scratch.checkedMul(img_lh, img_lw);
        if (n == 0 or len_c == 0 or n > m.max_img_tok or n + @max(len_c, len_u) > m.max_kv_seq) return error.ScratchTooSmall;
        const do_cfg = len_u > 0;
        const batches: usize = if (do_cfg) 2 else 1;
        const rows = batches * n;
        if (fp4.pad128(rows) > m.max_work_rows) return error.ScratchTooSmall;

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
            const q = &(m.quant.?);
            try m.d.check(m.d.api.cuMemsetD32Async(delayedAmaxPtr(q, cur_ping, 0, 0), 0, cfg.layers * 3, m.stream.handle), "zero cur delayed amax");
        }
        if (m.w.blocks[0].qkv_fp4) |qkv0| {
            const q = &(m.quant.?);
            if (use_delayed) {
                try q.qk.runModNormNvfp4(m.stream, m.h_buf.ptr, m.mod_buf.ptr, delayedAmaxPtr(q, prev_ping, 0, 0), qkv0.t, m.fp4_q_buf.ptr, m.fp4_s_buf.ptr, q.alpha_buf.ptr, delayedAmaxPtr(q, cur_ping, 0, 0), rows, fp4.pad128(rows), H, n, 0, cfg.eps);
            } else {
                try q.qk.runModNormAbsmax(m.d, m.stream, m.h_buf.ptr, m.mod_buf.ptr, m.xn_buf.ptr, delayedAmaxPtr(q, 0, 0, 0), rows, H, n, 0, cfg.eps);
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
