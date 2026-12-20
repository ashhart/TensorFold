//! Muse-Glimmer-1.5-30B CUDA safetensors validator and GPU weight loader (BF16/FP16 and Meta fractional_q4).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const q4k = @import("cuda_q4_kernels.zig");
const q4_mod = @import("cuda_q4.zig");
const vis_cfg_mod = @import("vision_config.zig");
const vis_wts_mod = @import("cuda_vision_weights.zig");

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
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: Config,
    embed_tokens: u64 = 0,
    final_norm: u64 = 0,
    lm_head: u64 = 0,
    layers: []LayerWeights = &.{},
    q4: ?q4_mod.Q4Weights = null,
    vision: ?vis_wts_mod.VisionWeights = null,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    device_bytes: u64 = 0,
    ignored_vision_tensors: usize = 0,

    pub fn deinit(w: *Weights) void {
        if (w.q4) |*qw| qw.deinit();
        if (w.vision) |*vw| vw.deinit();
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
    return validateCheckpointWithVision(gpa, cfg, null, ck, vision);
}

fn validateVisionEntries(cfg: *const Config, vis_cfg: *const vis_cfg_mod.VisionConfig, ck: *const core.Checkpoint) !struct { count: usize, bytes: u64 } {
    var vis_count: usize = 0;
    var vis_bytes: u64 = 0;
    for (ck.files.items) |*f| {
        const keys = f.names.keys();
        const vals = f.names.values();
        for (keys, vals) |name, meta| {
            if (!layout.isVisionTensor(name)) continue;
            const want = vis_wts_mod.expectedVisionTensorShape(vis_cfg, name) orelse return error.UnexpectedTensor;
            const dt = try fromSafetensorsDtype(meta.dtype);
            if (dt != cfg.dtype) return error.UnsupportedDtype;
            if (meta.rank != want.ndim or meta.shape[0] != want.shape[0] or (want.ndim == 2 and meta.shape[1] != want.shape[1])) {
                return error.InvalidShape;
            }
            vis_count += 1;
            const elems: u64 = if (want.ndim == 2) @as(u64, want.shape[0]) * @as(u64, want.shape[1]) else @as(u64, want.shape[0]);
            vis_bytes += elems * cfg.dtype.byteSize();
        }
    }
    if (vis_count != vis_wts_mod.expectedVisionTensorCount(vis_cfg)) return error.MissingTensor;
    return .{ .count = vis_count, .bytes = vis_bytes };
}

pub fn validateCheckpointWithVision(
    gpa: std.mem.Allocator,
    cfg: *const Config,
    vis_cfg: ?*const vis_cfg_mod.VisionConfig,
    ck: *const core.Checkpoint,
    vision: bool,
) !layout.ManifestSummary {
    if (vision and vis_cfg == null) return error.VisionNotEnabled;
    if (cfg.quant == .fractional_q4) {
        const ignored = try q4_mod.validateQ4Checkpoint(cfg, ck);
        var summary: layout.ManifestSummary = .{
            .text_tensors = 3 * (2 + 8 * cfg.layers) + (1 + 4 * cfg.layers),
            .ignored_vision_tensors = ignored,
            .text_bytes = try layout.textWeightBytes(cfg),
        };
        if (vision) {
            const v = try validateVisionEntries(cfg, vis_cfg.?, ck);
            summary.ignored_vision_tensors = 0;
            summary.vision_tensors = v.count;
            summary.vision_bytes = v.bytes;
        }
        return summary;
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
    var summary = try layout.validateManifest(gpa, cfg, entries.items, false);
    if (vision) {
        const v = try validateVisionEntries(cfg, vis_cfg.?, ck);
        summary.ignored_vision_tensors = 0;
        summary.vision_tensors = v.count;
        summary.vision_bytes = v.bytes;
    }
    return summary;
}

/// Validate config + safetensors headers and return exact text weight bytes without GPU allocation.
pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const cfg = try Config.read(gpa, io, dir);
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const summary = try validateCheckpoint(gpa, &cfg, &ck, false);
    return summary.text_bytes;
}

/// Validate config + vision safetensors headers and return exact vision bytes (0 if no vision tower).
pub fn visionWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const cfg = try Config.read(gpa, io, dir);
    const vis_cfg = (try vis_cfg_mod.VisionConfig.loadFromDir(gpa, io, dir)) orelse return 0;
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const summary = try validateCheckpointWithVision(gpa, &cfg, &vis_cfg, &ck, true);
    return summary.vision_bytes;
}

/// Load verbatim BF16/FP16 (or optional vision) weights (keeps original 5-arg API for existing tests).
pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    dir: []const u8,
    vision: bool,
) !Weights {
    return loadEx(gpa, io, d, null, null, dir, vision);
}

/// Load either verbatim BF16/FP16 or native Meta fractional_q4 (streaming GPU MMA repack).
pub fn loadEx(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s_opt: ?cuda.Stream,
    q4_ops_opt: ?*const q4k.Q4Ops,
    dir: []const u8,
    vision: bool,
) !Weights {
    const cfg = try Config.read(gpa, io, dir);
    const vis_cfg_opt = if (vision) (try vis_cfg_mod.VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.VisionNotEnabled else null;
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const summary = try validateCheckpointWithVision(gpa, &cfg, if (vis_cfg_opt) |*vc| vc else null, &ck, vision);
    if (!vision) {
        for (vision_prefixes) |pfx| try ck.skip(pfx);
    }
    var w: Weights = .{
        .gpa = gpa,
        .config = cfg,
        .ignored_vision_tensors = summary.ignored_vision_tensors,
    };
    errdefer w.deinit();

    if (cfg.quant == .fractional_q4) {
        const s = s_opt orelse return error.BuiltWithoutKernels;
        const q4_ops = q4_ops_opt orelse return error.BuiltWithoutKernels;
        const qw = try q4_mod.load(gpa, d, s, q4_ops, &cfg, &ck);
        w.q4 = qw;
        w.device_bytes = qw.device_bytes;
        w.final_norm = qw.final_norm;
        if (vis_cfg_opt) |vc| {
            w.vision = try vis_wts_mod.loadFromCheckpoint(gpa, d, &ck, vc, cfg.dtype);
            w.device_bytes += w.vision.?.device_bytes;
        }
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
    if (vis_cfg_opt) |vc| {
        w.vision = try vis_wts_mod.loadFromCheckpoint(gpa, d, &ck, vc, cfg.dtype);
        w.device_bytes += w.vision.?.device_bytes;
    }
    if (ck.unused() != 0) return error.UnexpectedTensor;
    if (w.device_bytes != summary.text_bytes + summary.vision_bytes) return error.InvalidShape;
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
