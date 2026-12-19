//! Day-0 Universal Vulkan checkpoint loader: safetensors admission, BF16/FP16/MLX weights, RoPE tables, and tuner.
const std = @import("std");
const admit = @import("day0_admit.zig");
const cg = @import("day0_codegen.zig");
const cache_mod = @import("day0_cache.zig");
const helpers = @import("day0_model_helpers.zig");
const tuner_mod = @import("day0_tuner.zig");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const st = @import("safetensors.zig");
const Allocator = std.mem.Allocator;

pub const NormLayout = enum(u8) {
    pre_norm = 0,
    sandwich = 1,
    post_only = 2,
};

pub const QuantWeight = struct {
    w: gpu.BufferRef,
    scales: gpu.BufferRef,
    biases: gpu.BufferRef,
    format: admit.QuantFormat = .mlx_affine,
    bits: u8 = 4,
    group: u16 = 64,
};

pub const LinearWeight = union(enum) {
    dense: gpu.BufferRef,
    quant: QuantWeight,
};

pub const LinearAttnWeights = struct {
    in_proj_qkv: LinearWeight,
    in_proj_z: LinearWeight,
    in_proj_a: LinearWeight,
    in_proj_b: LinearWeight,
    out_proj: LinearWeight,
    conv_w: gpu.BufferRef,
    conv_b: ?gpu.BufferRef = null,
    a_log: gpu.BufferRef,
    dt_bias: gpu.BufferRef,
    norm_w: gpu.BufferRef,
};

pub const LayerWeights = struct {
    kind: admit.LayerKind = .full_attention,
    kv_slot: u32 = 0,
    linear_slot: u32 = 0,
    no_rope: bool = false,
    in_norm: ?gpu.BufferRef = null,
    in_norm_b: ?gpu.BufferRef = null,
    post_norm: gpu.BufferRef = .{},
    post_norm_b: ?gpu.BufferRef = null,
    pre_ffn_norm: ?gpu.BufferRef = null,
    pre_ffn_norm_b: ?gpu.BufferRef = null,
    post_ffn_norm: ?gpu.BufferRef = null,
    post_ffn_norm_b: ?gpu.BufferRef = null,
    q_norm: ?gpu.BufferRef = null,
    k_norm: ?gpu.BufferRef = null,
    q_w: ?LinearWeight = null,
    k_w: ?LinearWeight = null,
    v_w: ?LinearWeight = null,
    o_w: ?LinearWeight = null,
    attn_gate_w: ?LinearWeight = null,
    attn_gate_b: ?gpu.BufferRef = null,
    attn_gate_per_head: bool = false,
    q_b: ?gpu.BufferRef = null,
    k_b: ?gpu.BufferRef = null,
    v_b: ?gpu.BufferRef = null,
    o_b: ?gpu.BufferRef = null,
    linear_attn: ?LinearAttnWeights = null,
    gate_w: ?LinearWeight = null,
    up_w: ?LinearWeight = null,
    down_w: ?LinearWeight = null,
    gate_b: ?gpu.BufferRef = null,
    up_b: ?gpu.BufferRef = null,
    down_b: ?gpu.BufferRef = null,
};

pub const Day0Config = struct {
    hidden: u32,
    intermediate: u32,
    moe_intermediate: u32 = 0,
    shared_intermediate: u32 = 0,
    layers: u32,
    attn_layers: u32 = 0,
    linear_layers: u32 = 0,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rot_dim: u32 = 0,
    vocab: u32,
    max_pos: u32,
    eps: f32,
    post_norm_eps: f32 = 0.0,
    act: admit.Act = .silu,
    dtype: cg.FloatDType = .bf16,
    kv_dtype: cg.FloatDType = .bf16,
    rope_theta: f32,
    rope_mscale: f32 = 1.0,
    has_local_rope: bool = false,
    tie_embeddings: bool = true,
    has_qk_norm: bool = false,
    q_norm_full: bool = false,
    norm_layout: NormLayout = .pre_norm,
    norm_add_one: bool = false,
    final_norm_plain: bool = false,
    embed_rms_norm: bool = false,
    weightless_qk_norm: bool = false,
    is_layernorm: bool = false,
    scale_embeddings: f32 = 1.0,
    residual_scale: f32 = 1.0,
    attn_scale: f32 = 0.0,
    qk_scale_factor: f32 = 1.0,
    output_multiplier: f32 = 1.0,
    attn_logit_softcapping: f32 = 0.0,
    final_logit_softcapping: f32 = 0.0,
    logits_scaling: f32 = 1.0,
    sliding_window: u32 = 0,
    attn_output_gate: bool = false,
    has_separate_attn_gate: bool = false,
    linear_attn: ?admit.LinearAttn = null,
    quant_format: admit.QuantFormat = .none,
    quant_bits: u8 = 16,
    quant_group: u16 = 64,
    eos_ids: [8]u32 = @splat(0),
    eos_count: usize = 0,
    model_type: [64]u8 = @splat(0),
    model_type_len: usize = 0,

    pub fn effectiveAttnScale(c: Day0Config) f32 {
        if (c.attn_scale > 0.0) return c.attn_scale;
        if (c.weightless_qk_norm) return 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        return c.qk_scale_factor / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    }

    pub fn effectiveLogitScale(c: Day0Config) f32 {
        return c.output_multiplier / c.logits_scaling;
    }

    pub fn modelTypeSlice(c: *const Day0Config) []const u8 {
        return c.model_type[0..c.model_type_len];
    }

    pub fn isEos(c: *const Day0Config, tok: u32) bool {
        for (c.eos_ids[0..c.eos_count]) |e| if (e == tok) return true;
        return false;
    }
};

pub const max_linear_specs: usize = 32;

pub const LinearSpec = struct {
    is_quant: bool = false,
    format: admit.QuantFormat = .none,
    bits: u8 = 0,
    group: u16 = 0,
    k: u32 = 0,
    n: u32 = 0,
    target_idx: usize = 0,
};

pub const Day0Pipelines = struct {
    embed: gpu.Pipeline = .{},
    act_mul: gpu.Pipeline = .{},
    rope_kv: gpu.Pipeline = .{},
    logit_post: gpu.Pipeline = .{},
    argmax: gpu.Pipeline = .{},
    gemv_scalar_fallback: gpu.Pipeline = .{},
    final_norm_plain: ?gpu.Pipeline = null,
    gdn_conv: ?gpu.Pipeline = null,
    gdn_step: ?gpu.Pipeline = null,
    gdn_norm_gate: ?gpu.Pipeline = null,
    linear_specs: [max_linear_specs]LinearSpec = @splat(.{}),
    linear_count: usize = 0,
    t_add_norm: ?usize = null,
    t_attn: ?usize = null,
    t_prefill: ?usize = null,

    pub fn findDenseTarget(self: *const Day0Pipelines, k: u32, n: u32) ?usize {
        for (self.linear_specs[0..self.linear_count]) |sp| {
            if (!sp.is_quant and sp.k == k and sp.n == n) return sp.target_idx;
        }
        return null;
    }

    pub fn findQuantTarget(self: *const Day0Pipelines, fmt: admit.QuantFormat, bits: u8, group: u16, k: u32, n: u32) ?usize {
        for (self.linear_specs[0..self.linear_count]) |sp| {
            if (sp.is_quant and sp.format == fmt and sp.bits == bits and sp.group == group and sp.k == k and sp.n == n) {
                return sp.target_idx;
            }
        }
        return null;
    }

    pub fn deinit(self: *Day0Pipelines, ctx: *gpu.Context) void {
        ctx.destroyPipeline(self.embed);
        ctx.destroyPipeline(self.act_mul);
        ctx.destroyPipeline(self.rope_kv);
        ctx.destroyPipeline(self.logit_post);
        ctx.destroyPipeline(self.argmax);
        ctx.destroyPipeline(self.gemv_scalar_fallback);
        if (self.final_norm_plain) |p| ctx.destroyPipeline(p);
        if (self.gdn_conv) |p| ctx.destroyPipeline(p);
        if (self.gdn_step) |p| ctx.destroyPipeline(p);
        if (self.gdn_norm_gate) |p| ctx.destroyPipeline(p);
    }
};

/// Exact 16-bit BF16/FP16 KV cache and optional GatedDeltaNet state buffers (zero lossy KV).
pub const Day0KvCache = struct {
    k_buf: gpu.Buffer = .{},
    v_buf: gpu.Buffer = .{},
    conv_states: ?gpu.Buffer = null,
    delta_states: ?gpu.Buffer = null,
    layer_stride_bytes: usize = 0,
    conv_stride_bytes: usize = 0,
    delta_stride_bytes: usize = 0,
    capacity: u32 = 0,
    pos: u32 = 0,

    pub fn init(ctx: *gpu.Context, cfg: Day0Config, capacity: u32) !Day0KvCache {
        const heads_cap = std.math.mul(usize, cfg.kv_heads, capacity) catch return error.OutOfDeviceMemory;
        const elems = std.math.mul(usize, heads_cap, cfg.head_dim) catch return error.OutOfDeviceMemory;
        const layer_bytes = std.math.mul(usize, elems, cfg.kv_dtype.elemBytes()) catch return error.OutOfDeviceMemory;
        const raw_total = std.math.mul(usize, layer_bytes, @max(cfg.attn_layers, 1)) catch return error.OutOfDeviceMemory;
        const total_kv = @max(@as(usize, 64), raw_total);
        const both_kv = std.math.mul(usize, total_kv, 2) catch return error.OutOfDeviceMemory;
        const heap = gpu.deviceLocalHeapBytes(&ctx.mem_props);
        if (heap > 0 and ctx.device_bytes_allocated +| both_kv > heap) return error.OutOfDeviceMemory;
        const kb = try ctx.allocDeviceBuffer(total_kv);
        errdefer ctx.freeBuffer(kb);
        const vb = try ctx.allocDeviceBuffer(total_kv);
        errdefer ctx.freeBuffer(vb);

        var conv_buf: ?gpu.Buffer = null;
        var delta_buf: ?gpu.Buffer = null;
        var conv_stride: usize = 0;
        var delta_stride: usize = 0;
        if (cfg.linear_layers > 0) {
            const la = cfg.linear_attn.?;
            const conv_dim: usize = 2 * @as(usize, la.key_heads) * la.key_dim + @as(usize, la.val_heads) * la.val_dim;
            conv_stride = @as(usize, la.conv_kernel - 1) * conv_dim * cfg.dtype.elemBytes();
            delta_stride = @as(usize, la.val_heads) * la.val_dim * la.key_dim * 4;
            conv_buf = try ctx.allocHostBuffer(conv_stride * cfg.linear_layers);
            errdefer if (conv_buf) |b| ctx.freeBuffer(b);
            @memset(conv_buf.?.ptr.?[0 .. conv_stride * cfg.linear_layers], 0);
            ctx.flushMapped(conv_buf.?, 0, conv_stride * cfg.linear_layers);
            delta_buf = try ctx.allocHostBuffer(delta_stride * cfg.linear_layers);
            errdefer if (delta_buf) |b| ctx.freeBuffer(b);
            @memset(delta_buf.?.ptr.?[0 .. delta_stride * cfg.linear_layers], 0);
            ctx.flushMapped(delta_buf.?, 0, delta_stride * cfg.linear_layers);
        }

        return .{
            .k_buf = kb,
            .v_buf = vb,
            .conv_states = conv_buf,
            .delta_states = delta_buf,
            .layer_stride_bytes = layer_bytes,
            .conv_stride_bytes = conv_stride,
            .delta_stride_bytes = delta_stride,
            .capacity = capacity,
            .pos = 0,
        };
    }

    pub fn deinit(self: *Day0KvCache, ctx: *gpu.Context) void {
        if (self.delta_states) |b| ctx.freeBuffer(b);
        if (self.conv_states) |b| ctx.freeBuffer(b);
        ctx.freeBuffer(self.v_buf);
        ctx.freeBuffer(self.k_buf);
    }

    pub fn reset(self: *Day0KvCache, ctx: *gpu.Context) void {
        self.pos = 0;
        if (self.conv_states) |b| if (b.ptr) |p| {
            @memset(p[0..b.len], 0);
            ctx.flushMapped(b, 0, b.len);
        };
        if (self.delta_states) |b| if (b.ptr) |p| {
            @memset(p[0..b.len], 0);
            ctx.flushMapped(b, 0, b.len);
        };
    }
};

pub const ScratchBufs = struct {
    hidden: gpu.Buffer = .{},
    residual: gpu.Buffer = .{},
    norm_out: gpu.Buffer = .{},
    q_buf: gpu.Buffer = .{},
    k_buf: gpu.Buffer = .{},
    v_buf: gpu.Buffer = .{},
    attn_out: gpu.Buffer = .{},
    attn_gate: gpu.Buffer = .{},
    mlp_gate: gpu.Buffer = .{},
    mlp_up: gpu.Buffer = .{},
    mlp_act: gpu.Buffer = .{},
    gdn_qkv: gpu.Buffer = .{},
    gdn_qkv_act: gpu.Buffer = .{},
    gdn_z: gpu.Buffer = .{},
    gdn_a: gpu.Buffer = .{},
    gdn_b: gpu.Buffer = .{},
    gdn_rec: gpu.Buffer = .{},
    gdn_out: gpu.Buffer = .{},
    logits: gpu.Buffer = .{},
    argmax_out: gpu.Buffer = .{},
    zero_buf: gpu.Buffer = .{},

    pub fn init(ctx: *gpu.Context, cfg: Day0Config) !ScratchBufs {
        const eb = cfg.dtype.elemBytes();
        const h_b = @max(@as(usize, 64), @as(usize, cfg.hidden) * eb);
        const q_b = @max(@as(usize, 64), @as(usize, cfg.heads) * cfg.head_dim * eb);
        const kv_b = @max(@as(usize, 64), @as(usize, cfg.kv_heads) * cfg.head_dim * eb);
        const m_dim = @max(@max(cfg.intermediate, cfg.moe_intermediate), cfg.shared_intermediate);
        const m_b = @max(@as(usize, 64), @as(usize, m_dim) * eb);
        const l_b = @max(@as(usize, 64), @as(usize, cfg.vocab) * eb);
        var s = ScratchBufs{};
        errdefer s.deinit(ctx);
        s.hidden = try ctx.allocDeviceBuffer(h_b);
        s.residual = try ctx.allocDeviceBuffer(h_b);
        s.norm_out = try ctx.allocDeviceBuffer(h_b);
        s.q_buf = try ctx.allocDeviceBuffer(q_b);
        s.k_buf = try ctx.allocDeviceBuffer(kv_b);
        s.v_buf = try ctx.allocDeviceBuffer(kv_b);
        s.attn_out = try ctx.allocDeviceBuffer(q_b);
        s.attn_gate = try ctx.allocDeviceBuffer(q_b);
        s.mlp_gate = try ctx.allocDeviceBuffer(m_b);
        s.mlp_up = try ctx.allocDeviceBuffer(m_b);
        s.mlp_act = try ctx.allocDeviceBuffer(m_b);
        if (cfg.linear_layers > 0) {
            const la = cfg.linear_attn.?;
            const qkv_b = @max(@as(usize, 64), (2 * @as(usize, la.key_heads) * la.key_dim + @as(usize, la.val_heads) * la.val_dim) * eb);
            const dv_b = @max(@as(usize, 64), @as(usize, la.val_heads) * la.val_dim * eb);
            const vh_b = @max(@as(usize, 64), @as(usize, la.val_heads) * eb);
            s.gdn_qkv = try ctx.allocDeviceBuffer(qkv_b);
            s.gdn_qkv_act = try ctx.allocDeviceBuffer(qkv_b);
            s.gdn_z = try ctx.allocDeviceBuffer(dv_b);
            s.gdn_a = try ctx.allocDeviceBuffer(vh_b);
            s.gdn_b = try ctx.allocDeviceBuffer(vh_b);
            s.gdn_rec = try ctx.allocDeviceBuffer(dv_b);
            s.gdn_out = try ctx.allocDeviceBuffer(dv_b);
        }
        s.logits = try ctx.allocHostBuffer(l_b);
        s.argmax_out = try ctx.allocHostBuffer(64);
        s.zero_buf = try ctx.allocHostBuffer(64);
        @memset(s.zero_buf.ptr.?[0..64], 0);
        return s;
    }

    pub fn deinit(self: *ScratchBufs, ctx: *gpu.Context) void {
        inline for (.{
            self.zero_buf, self.argmax_out, self.logits,   self.gdn_out,     self.gdn_rec,
            self.gdn_b,    self.gdn_a,      self.gdn_z,    self.gdn_qkv_act, self.gdn_qkv,
            self.mlp_act,  self.mlp_up,     self.mlp_gate, self.attn_gate,   self.attn_out,
            self.v_buf,    self.k_buf,      self.q_buf,    self.norm_out,    self.residual,
            self.hidden,
        }) |buf| {
            if (buf.handle != 0) ctx.freeBuffer(buf);
        }
    }
};

const UploadedTensor = helpers.UploadedTensor;

pub const Day0Model = struct {
    a: Allocator,
    ctx: *gpu.Context,
    cfg: Day0Config,
    max_context: u32,
    tuner: tuner_mod.Day0Tuner,
    pipes: Day0Pipelines,
    kv: Day0KvCache,
    scratch: ScratchBufs,
    weight_bufs: std.ArrayList(gpu.Buffer) = .empty,
    rope_inv_freq: gpu.Buffer = .{},
    rope_local_inv_freq: ?gpu.Buffer = null,
    embed: LinearWeight = .{ .dense = .{} },
    final_norm: gpu.BufferRef = .{},
    final_norm_b: ?gpu.BufferRef = null,
    lm_head: LinearWeight = .{ .dense = .{} },
    layers: []LayerWeights = &.{},
    weight_bytes: u64 = 0,
    last_infer_ns: u64 = 0,

    pub fn deinit(self: *Day0Model) void {
        self.tuner.deinit(self.a, self.ctx);
        self.pipes.deinit(self.ctx);
        self.kv.deinit(self.ctx);
        self.scratch.deinit(self.ctx);
        if (self.rope_local_inv_freq) |b| self.ctx.freeBuffer(b);
        if (self.rope_inv_freq.handle != 0) self.ctx.freeBuffer(self.rope_inv_freq);
        for (self.weight_bufs.items) |b| self.ctx.freeBuffer(b);
        self.weight_bufs.deinit(self.a);
        if (self.layers.len > 0) self.a.free(self.layers);
        self.a.destroy(self);
    }

    pub fn reset(self: *Day0Model) void {
        self.kv.reset(self.ctx);
    }

    /// Reads and validates `dir/config.json` through Day-0 Universal Admission.
    pub fn admitted(a: Allocator, dir: []const u8, why: *[]const u8) !?admit.Config {
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const raw = os.readFileAlloc(a, path) catch {
            why.* = "Day-0 cannot read config.json";
            return null;
        };
        defer a.free(raw);
        return admit.config(a, raw, why);
    }

    /// Loads safetensors weights into VRAM, verifies headers, compiles per-shape SPIR-V, and warms cache.
    pub fn load(a: Allocator, ctx: *gpu.Context, dir: []const u8, ac: admit.Config, max_context: u32, why: *[]const u8) !*Day0Model {
        if (!helpers.checkRuntimeSupport(ac, why)) return error.UnsupportedDay0Model;
        var cfg = helpers.configFromAdmit(ac);
        const cap = @min(@max(max_context, 64), cfg.max_pos);

        var ckpt = try st.Checkpoint.openDir(a, dir);
        defer ckpt.close();

        var saw_f16 = false;
        var saw_bf16 = false;
        var scan_it = ckpt.tensors.iterator();
        while (scan_it.next()) |e| {
            const raw_name = e.key_ptr.*;
            const ten = e.value_ptr.*;
            if (try admit.tensor(a, ac, raw_name, admit.dtypeOf(ten.dtype), ten.shape[0..ten.rank])) |no| {
                why.* = no;
                return error.UnsupportedDay0Model;
            }
            if (!admit.isIgnoredTensor(raw_name)) {
                if (ten.dtype == .f16) saw_f16 = true;
                if (ten.dtype == .bf16) saw_bf16 = true;
            }
        }
        cfg.dtype = helpers.detectCheckpointFloatDType(ac.dtype, saw_f16, saw_bf16);
        cfg.kv_dtype = cfg.dtype;

        var bufs: std.ArrayList(gpu.Buffer) = .empty;
        errdefer {
            for (bufs.items) |b| ctx.freeBuffer(b);
            bufs.deinit(a);
        }
        var refs: std.StringHashMapUnmanaged(UploadedTensor) = .empty;
        defer {
            var rit = refs.keyIterator();
            while (rit.next()) |k| a.free(k.*);
            refs.deinit(a);
        }

        var total_bytes: u64 = 0;
        var it = ckpt.tensors.iterator();
        while (it.next()) |e| {
            const raw_name = e.key_ptr.*;
            const ten = e.value_ptr.*;
            if (admit.isIgnoredTensor(raw_name)) continue;
            const canon = admit.canonicalName(raw_name);
            const keep_f32 = helpers.wantsF32(canon);
            const dst_len = helpers.convertedBytes(ten, keep_f32);
            const buf = try ctx.allocBuffer(@max(dst_len, 16));
            errdefer ctx.freeBuffer(buf);
            try helpers.uploadTensor(a, ctx, buf, ten, dst_len, keep_f32, cfg.dtype);
            try bufs.append(a, buf);
            total_bytes += dst_len;

            const kcopy = try a.dupe(u8, canon);
            errdefer a.free(kcopy);
            const stored_dt: st.DType = if (ten.dtype == .u32) .u32 else if (keep_f32) .f32 else if (cfg.dtype == .f16) .f16 else .bf16;
            try refs.put(a, kcopy, .{ .ref = buf.view(0), .dtype = stored_dt, .rank = ten.rank, .shape = ten.shape });
        }

        const embed = helpers.resolveLinear(&refs, "embed_tokens", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
        if (embed == .quant) {
            why.* = "Day-0 Vulkan runtime requires dense BF16/FP16 embed_tokens";
            return error.UnsupportedDay0Model;
        }
        const final_norm = (refs.get("norm.weight") orelse return error.MissingDay0Weight).ref;
        const final_norm_b: ?gpu.BufferRef = if (refs.get("norm.bias")) |ti| ti.ref else null;
        const lm_head = helpers.resolveLinear(&refs, "lm_head", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse
            (if (cfg.tie_embeddings) embed else return error.MissingDay0Weight);

        cfg.norm_layout = helpers.detectNormLayout(
            helpers.hasLayerKey(&refs, 0, "input_layernorm.weight"),
            helpers.hasLayerKey(&refs, 0, "pre_feedforward_layernorm.weight"),
            helpers.hasLayerKey(&refs, 0, "post_feedforward_layernorm.weight"),
        );
        if (helpers.hasLayerKey(&refs, 0, "input_layernorm.bias") or helpers.hasLayerKey(&refs, 0, "post_attention_layernorm.bias") or final_norm_b != null) {
            cfg.is_layernorm = true;
        }

        const layers = try helpers.wireLayers(a, ac, &cfg, &refs, why);
        errdefer a.free(layers);

        const half_rot: usize = @max(1, cfg.rot_dim / 2);
        const rope_main = try ctx.allocHostBuffer(@max(64, half_rot * 4));
        errdefer ctx.freeBuffer(rope_main);
        cfg.rope_mscale = helpers.computeRopeInvFreq(ac, cfg.rot_dim, rope_main.slice(f32, half_rot));
        ctx.flushMapped(rope_main, 0, half_rot * 4);

        var rope_local: ?gpu.Buffer = null;
        if (ac.rope.local_rope_theta > 0.0) {
            const lb = try ctx.allocHostBuffer(@max(64, half_rot * 4));
            errdefer ctx.freeBuffer(lb);
            helpers.computeSimpleInvFreq(ac.rope.local_rope_theta, cfg.rot_dim, lb.slice(f32, half_rot));
            ctx.flushMapped(lb, 0, half_rot * 4);
            rope_local = lb;
            cfg.has_local_rope = true;
        }

        const sg_caps = cg.SubgroupCaps.fromDeviceCaps(ctx.caps, ctx.has_full_subgroups);
        const cache_dir = os.getCacheDir(a) catch null;
        defer if (cache_dir) |d| a.free(d);
        const cpath = if (cache_dir) |d| cache_mod.hardwareCachePath(a, d, sg_caps.vendor_id, sg_caps.device_id) catch null else null;
        defer if (cpath) |p| a.free(p);
        var tuner = tuner_mod.Day0Tuner.init(a, sg_caps, cpath);
        errdefer tuner.deinit(a, ctx);

        var pipes = try helpers.compileBasePipelines(a, ctx, cfg, layers, lm_head, sg_caps, &tuner);
        errdefer pipes.deinit(ctx);
        var kv = try Day0KvCache.init(ctx, cfg, cap);
        errdefer kv.deinit(ctx);
        var scratch = try ScratchBufs.init(ctx, cfg);
        errdefer scratch.deinit(ctx);

        const m = try a.create(Day0Model);
        m.* = .{
            .a = a,
            .ctx = ctx,
            .cfg = cfg,
            .max_context = cap,
            .tuner = tuner,
            .pipes = pipes,
            .kv = kv,
            .scratch = scratch,
            .weight_bufs = bufs,
            .rope_inv_freq = rope_main,
            .rope_local_inv_freq = rope_local,
            .embed = embed,
            .final_norm = final_norm,
            .final_norm_b = final_norm_b,
            .lm_head = lm_head,
            .layers = layers,
            .weight_bytes = total_bytes,
        };
        return m;
    }
};

pub const detectNormLayout = helpers.detectNormLayout;
pub const detectQkNormFull = helpers.detectQkNormFull;
pub const detectCheckpointFloatDType = helpers.detectCheckpointFloatDType;
pub const checkRuntimeSupport = helpers.checkRuntimeSupport;
pub const computeRopeInvFreq = helpers.computeRopeInvFreq;
pub const computeSimpleInvFreq = helpers.computeSimpleInvFreq;
