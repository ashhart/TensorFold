//! Muse-Glimmer-1.5-30B CUDA safetensors validator and GPU loader (BF16/FP16, fractional_q4, NVFP4, EXL3).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const q4k = @import("cuda_q4_kernels.zig");
const q4_mod = @import("cuda_q4.zig");
const nv = @import("cuda_nvfp4.zig");
const exl3_mod = @import("cuda_exl3.zig");
const sioq_mod = @import("cuda_sioq.zig");

const Config = cfg_mod.Config;
const Dtype = cfg_mod.Dtype;
const DeviceBuffer = cuda.DeviceBuffer;

const vision_prefixes = [_][]const u8{
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.multi_modal_projector.",
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
    "multi_modal_projector.",
};

/// Device pointers for one dense Muse-Glimmer transformer layer in verbatim BF16 or FP16.
pub const LayerWeights = struct {
    input_layernorm: u64 = 0,
    post_attention_layernorm: u64 = 0,
    pre_feedforward_layernorm: u64 = 0,
    post_feedforward_layernorm: u64 = 0,
    q_proj: u64 = 0,
    k_proj: u64 = 0,
    v_proj: u64 = 0,
    gate_proj: u64 = 0,
    o_proj: u64 = 0,
    mlp_gate_proj: u64 = 0,
    mlp_up_proj: u64 = 0,
    mlp_down_proj: u64 = 0,
    sioq_q: ?sioq_mod.DeviceTensor = null,
    sioq_k: ?sioq_mod.DeviceTensor = null,
    sioq_v: ?sioq_mod.DeviceTensor = null,
    sioq_gate: ?sioq_mod.DeviceTensor = null,
    sioq_o: ?sioq_mod.DeviceTensor = null,
    sioq_mlp_gate: ?sioq_mod.DeviceTensor = null,
    sioq_mlp_up: ?sioq_mod.DeviceTensor = null,
    sioq_mlp_down: ?sioq_mod.DeviceTensor = null,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: Config,
    embed_tokens: u64 = 0,
    final_norm: u64 = 0,
    lm_head: u64 = 0,
    sioq_lm_head: ?sioq_mod.DeviceTensor = null,
    layers: []LayerWeights = &.{},
    q4: ?q4_mod.Q4Weights = null,
    nvfp4: ?nv.Nvfp4Weights = null,
    exl3: ?exl3_mod.Exl3Weights = null,
    sioq_pack: ?sioq_mod.StagedPack = null,
    has_sioq: bool = false,
    sioq_max_k: u32 = 0,
    sioq_max_n: u32 = 0,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    device_bytes: u64 = 0,
    ignored_vision_tensors: usize = 0,

    pub fn deinit(w: *Weights) void {
        if (w.sioq_pack) |*sp| sp.deinit();
        if (w.q4) |*qw| qw.deinit();
        if (w.nvfp4) |*nw| nw.deinit();
        if (w.exl3) |*ew| ew.deinit();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(d, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.device_bytes += bytes.len;
        return b.ptr;
    }
};

pub fn safetensorsDtype(d: Dtype) core.checkpoint.DType {
    return switch (d) {
        .bf16 => .bf16,
        .fp16 => .f16,
    };
}

pub fn fromSafetensorsDtype(d: core.checkpoint.DType) !Dtype {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .fp16,
        else => error.UnsupportedDtype,
    };
}

/// Inspect all shards in `ck` and fail closed on missing, extra, mis-typed, or mis-shaped tensors.
pub fn validateCheckpoint(
    gpa: std.mem.Allocator,
    cfg: *const Config,
    ck: *const core.Checkpoint,
    vision: bool,
) !layout.ManifestSummary {
    if (vision) return error.VisionNotEnabled;
    if (cfg.quant == .modelopt_nvfp4) return .{
        .text_tensors = 3 * (2 + 8 * cfg.layers) + (1 + 4 * cfg.layers),
        .ignored_vision_tensors = try nv.validate(cfg, ck),
        .text_bytes = try layout.textWeightBytes(cfg),
    };
    if (cfg.quant == .fractional_q4) {
        const ignored = try q4_mod.validateQ4Checkpoint(cfg, ck);
        return .{
            .text_tensors = 3 * (2 + 8 * cfg.layers) + (1 + 4 * cfg.layers),
            .ignored_vision_tensors = ignored,
            .text_bytes = try layout.textWeightBytes(cfg),
        };
    }
    if (cfg.quant == .exl3) {
        return exl3_mod.validateExl3Checkpoint(cfg, ck);
    }
    var entries: std.ArrayList(layout.TensorEntry) = .empty;
    defer entries.deinit(gpa);
    for (ck.files.items) |*f| {
        const keys = f.names.keys();
        const vals = f.names.values();
        for (keys, vals) |name, meta| {
            if (layout.isVisionTensor(name)) {
                try entries.append(gpa, .{ .name = name, .dtype = cfg.dtype, .ndim = 0 });
                continue;
            }
            const dt = try fromSafetensorsDtype(meta.dtype);
            if (meta.rank != 1 and meta.rank != 2) return error.InvalidShape;
            try entries.append(gpa, .{
                .name = name,
                .dtype = dt,
                .ndim = meta.rank,
                .shape = .{ meta.shape[0], if (meta.rank == 2) meta.shape[1] else 0 },
            });
        }
    }
    return layout.validateManifest(gpa, cfg, entries.items, vision);
}

/// Validate config + safetensors (or SiOQ v0.9.8) headers and return exact text weight bytes without GPU allocation.
pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    if (sioq_mod.dirHasSioq(io, gpa, dir)) {
        _ = try Config.readSioq(gpa, io, dir);
        return sioq_mod.textWeightBytes(dir, layout.isVisionTensor);
    }
    const cfg = try Config.read(gpa, io, dir);
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const summary = try validateCheckpoint(gpa, &cfg, &ck, false);
    return summary.text_bytes;
}

fn requireSioqNative(sp: *const sioq_mod.StagedPack, name: []const u8, want_n: u32, want_k: u32) !u64 {
    const t = sp.lookup(name) orelse return error.MissingTensor;
    if (t.kind != .native_bf16 or t.rows != want_n or t.cols != want_k) return error.InvalidShape;
    return t.data_ptr;
}

fn requireSioqLin(sp: *const sioq_mod.StagedPack, name: []const u8, want_n: u32, want_k: u32) !struct { dense: u64, sioq: ?sioq_mod.DeviceTensor } {
    const t = sp.lookup(name) orelse return error.MissingTensor;
    if (t.rows != want_n or t.cols != want_k) return error.InvalidShape;
    return if (t.kind == .native_bf16) .{ .dense = t.data_ptr, .sioq = null } else .{ .dense = 0, .sioq = t };
}

fn loadSioq(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8) !Weights {
    const cfg = try Config.readSioq(gpa, io, dir);
    var sp = try sioq_mod.StagedPack.loadFiltered(gpa, d, dir, layout.isVisionTensor);
    errdefer sp.deinit();
    const pfx = cfg.tensorPrefix();
    const h: u32 = @intCast(cfg.hidden);
    const q_dim: u32 = @intCast(cfg.heads * cfg.head_dim);
    const kv_dim: u32 = @intCast(cfg.kv_heads * cfg.head_dim);
    const inter: u32 = @intCast(cfg.intermediate);
    const lmh = try requireSioqLin(&sp, "lm_head.weight", @intCast(cfg.vocab), h);
    var nb: [256]u8 = undefined;
    var w: Weights = .{
        .gpa = gpa,
        .config = cfg,
        .embed_tokens = try requireSioqNative(&sp, try std.fmt.bufPrint(&nb, "{s}embed_tokens.weight", .{pfx}), @intCast(cfg.vocab), h),
        .final_norm = try requireSioqNative(&sp, try std.fmt.bufPrint(&nb, "{s}norm.weight", .{pfx}), h, 1),
        .lm_head = lmh.dense,
        .sioq_lm_head = lmh.sioq,
        .device_bytes = sp.device_bytes,
        .sioq_max_k = sp.max_k,
        .sioq_max_n = sp.max_n,
    };
    w.layers = try gpa.alloc(LayerWeights, cfg.layers);
    errdefer gpa.free(w.layers);
    @memset(w.layers, .{});
    var has_sioq = (w.sioq_lm_head != null);
    for (w.layers, 0..) |*ly, i| {
        ly.input_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.input_layernorm.weight", .{ pfx, i }), h, 1);
        ly.post_attention_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, i }), h, 1);
        ly.pre_feedforward_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ pfx, i }), h, 1);
        ly.post_feedforward_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ pfx, i }), h, 1);
        const qp = try requireSioqLin(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_proj.weight", .{ pfx, i }), q_dim, h);
        const kp = try requireSioqLin(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.k_proj.weight", .{ pfx, i }), kv_dim, h);
        const vp = try requireSioqLin(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.v_proj.weight", .{ pfx, i }), kv_dim, h);
        const gp = try requireSioqLin(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.gate_proj.weight", .{ pfx, i }), q_dim, h);
        const op = try requireSioqLin(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.o_proj.weight", .{ pfx, i }), h, q_dim);
        const mg = try requireSioqLin(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.gate_proj.weight", .{ pfx, i }), inter, h);
        const mu = try requireSioqLin(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.up_proj.weight", .{ pfx, i }), inter, h);
        const md = try requireSioqLin(&sp, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.down_proj.weight", .{ pfx, i }), h, inter);
        ly.q_proj = qp.dense;
        ly.sioq_q = qp.sioq;
        ly.k_proj = kp.dense;
        ly.sioq_k = kp.sioq;
        ly.v_proj = vp.dense;
        ly.sioq_v = vp.sioq;
        ly.gate_proj = gp.dense;
        ly.sioq_gate = gp.sioq;
        ly.o_proj = op.dense;
        ly.sioq_o = op.sioq;
        ly.mlp_gate_proj = mg.dense;
        ly.sioq_mlp_gate = mg.sioq;
        ly.mlp_up_proj = mu.dense;
        ly.sioq_mlp_up = mu.sioq;
        ly.mlp_down_proj = md.dense;
        ly.sioq_mlp_down = md.sioq;
        if (qp.sioq != null or kp.sioq != null or vp.sioq != null or gp.sioq != null or
            op.sioq != null or mg.sioq != null or mu.sioq != null or md.sioq != null)
        {
            has_sioq = true;
        }
    }
    if (!has_sioq) return error.MissingSioqWeights;
    w.has_sioq = true;
    w.sioq_pack = sp;
    return w;
}

/// Load verbatim BF16/FP16 text weights (keeps original 5-arg API for existing tests).
pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    dir: []const u8,
    vision: bool,
) !Weights {
    return loadEx(gpa, io, d, null, null, null, dir, vision);
}

/// Load verbatim BF16/FP16, Meta fractional_q4, ModelOpt NVFP4, or EXL3 text weights.
pub fn loadEx(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s_opt: ?cuda.Stream,
    q4_ops_opt: ?*const q4k.Q4Ops,
    nv_ops_opt: ?*const nv.Ops,
    dir: []const u8,
    vision: bool,
) !Weights {
    if (vision) return error.VisionNotEnabled;
    if (sioq_mod.dirHasSioq(io, gpa, dir)) return loadSioq(gpa, io, d, dir);
    const cfg = try Config.read(gpa, io, dir);
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const summary = try validateCheckpoint(gpa, &cfg, &ck, false);
    for (vision_prefixes) |pfx| try ck.skip(pfx);
    var w: Weights = .{
        .gpa = gpa,
        .config = cfg,
        .ignored_vision_tensors = summary.ignored_vision_tensors,
    };
    errdefer w.deinit();

    if (cfg.quant == .modelopt_nvfp4) {
        const s = s_opt orelse return error.BuiltWithoutKernels;
        const ops = nv_ops_opt orelse return error.BuiltWithoutKernels;
        try nv.checkRecipes(gpa, io, dir, &cfg);
        w.nvfp4 = try nv.load(gpa, d, s, ops, &cfg, &ck);
        w.device_bytes = w.nvfp4.?.device_bytes;
        w.final_norm = w.nvfp4.?.final_norm;
        if (ck.unused() != 0) return error.UnexpectedTensor;
        if (w.device_bytes != summary.text_bytes) return error.InvalidShape;
        ck.release();
        return w;
    }
    if (cfg.quant == .fractional_q4) {
        const s = s_opt orelse return error.BuiltWithoutKernels;
        const q4_ops = q4_ops_opt orelse return error.BuiltWithoutKernels;
        const qw = try q4_mod.load(gpa, d, s, q4_ops, &cfg, &ck);
        w.q4 = qw;
        w.device_bytes = qw.device_bytes;
        w.final_norm = qw.final_norm;
        if (ck.unused() != 0) return error.UnexpectedTensor;
        ck.release();
        return w;
    }
    if (cfg.quant == .exl3) {
        const ew = try exl3_mod.load(gpa, d, &cfg, &ck);
        w.exl3 = ew;
        w.device_bytes = ew.device_bytes;
        w.embed_tokens = ew.embed_tokens;
        w.final_norm = ew.final_norm;
        w.lm_head = switch (ew.lm_head) {
            .bf16 => |ptr| ptr,
            .exl3 => 0,
        };
        if (ck.unused() != 0) return error.UnexpectedTensor;
        ck.release();
        return w;
    }

    const st_dt = safetensorsDtype(cfg.dtype);
    const pfx = cfg.tensorPrefix();
    const h = cfg.hidden;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const inter = cfg.intermediate;
    var name_buf: [256]u8 = undefined;
    w.embed_tokens = try uploadTensor(&w, d, &ck, try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{pfx}), st_dt, &.{ cfg.vocab, h });
    w.final_norm = try uploadTensor(&w, d, &ck, try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{pfx}), st_dt, &.{h});
    w.lm_head = try uploadTensor(&w, d, &ck, "lm_head.weight", st_dt, &.{ cfg.vocab, h });
    w.layers = try gpa.alloc(LayerWeights, cfg.layers);
    @memset(w.layers, .{});
    for (w.layers, 0..) |*ly, i| {
        ly.input_layernorm = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "input_layernorm.weight", st_dt, &.{h});
        ly.post_attention_layernorm = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "post_attention_layernorm.weight", st_dt, &.{h});
        ly.pre_feedforward_layernorm = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "pre_feedforward_layernorm.weight", st_dt, &.{h});
        ly.post_feedforward_layernorm = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "post_feedforward_layernorm.weight", st_dt, &.{h});
        ly.q_proj = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.q_proj.weight", st_dt, &.{ q_dim, h });
        ly.k_proj = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.k_proj.weight", st_dt, &.{ kv_dim, h });
        ly.v_proj = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.v_proj.weight", st_dt, &.{ kv_dim, h });
        ly.gate_proj = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.gate_proj.weight", st_dt, &.{ q_dim, h });
        ly.o_proj = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.o_proj.weight", st_dt, &.{ h, q_dim });
        ly.mlp_gate_proj = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "mlp.gate_proj.weight", st_dt, &.{ inter, h });
        ly.mlp_up_proj = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "mlp.up_proj.weight", st_dt, &.{ inter, h });
        ly.mlp_down_proj = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "mlp.down_proj.weight", st_dt, &.{ h, inter });
    }
    if (ck.unused() != 0) return error.UnexpectedTensor;
    if (w.device_bytes != summary.text_bytes) return error.InvalidShape;
    ck.release();
    return w;
}

fn uploadLayer(
    w: *Weights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    buf: *[256]u8,
    pfx: []const u8,
    layer: usize,
    suffix: []const u8,
    dt: core.checkpoint.DType,
    shape: []const usize,
) !u64 {
    const name = try std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ pfx, layer, suffix });
    return uploadTensor(w, d, ck, name, dt, shape);
}

fn uploadTensor(
    w: *Weights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    name: []const u8,
    dt: core.checkpoint.DType,
    shape: []const usize,
) !u64 {
    const t = try ck.expect(name, dt, shape);
    return w.upload(d, t.bytes);
}
