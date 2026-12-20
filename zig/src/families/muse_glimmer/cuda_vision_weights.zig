//! Verbatim BF16/FP16 Muse-Glimmer-1.5-30B vision tower & projector weight validation and CUDA upload.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg_mod = @import("cuda_config.zig");
const vis_cfg_mod = @import("vision_config.zig");
const layout = @import("cuda_layout.zig");

pub const Dtype = cfg_mod.Dtype;
pub const VisionConfig = vis_cfg_mod.VisionConfig;
pub const ShapeSpec = layout.ShapeSpec;

pub const VisionLayerWeights = struct {
    norm1_w: u64 = 0,
    norm1_b: u64 = 0,
    q_w: u64 = 0,
    q_b: u64 = 0,
    k_w: u64 = 0,
    k_b: u64 = 0,
    v_w: u64 = 0,
    v_b: u64 = 0,
    proj_w: u64 = 0,
    proj_b: u64 = 0,
    norm2_w: u64 = 0,
    norm2_b: u64 = 0,
    fc1_w: u64 = 0,
    fc1_b: u64 = 0,
    fc2_w: u64 = 0,
    fc2_b: u64 = 0,
};

pub const VisionWeights = struct {
    gpa: std.mem.Allocator,
    config: VisionConfig,
    dtype: Dtype,
    patch_w: u64 = 0,
    pos_emb: u64 = 0,
    ln_pre_w: u64 = 0,
    ln_pre_b: u64 = 0,
    ln_post_w: u64 = 0,
    ln_post_b: u64 = 0,
    adapter_fc1_w: u64 = 0,
    adapter_fc2_w: u64 = 0,
    proj_w: u64 = 0,
    layers: []VisionLayerWeights = &.{},
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    device_bytes: u64 = 0,

    pub fn deinit(w: *VisionWeights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    pub fn upload(w: *VisionWeights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        var buf = try cuda.DeviceBuffer.alloc(d, bytes.len);
        errdefer buf.free();
        try buf.upload(0, bytes);
        try w.buffers.append(w.gpa, buf);
        w.device_bytes += bytes.len;
        return buf.ptr;
    }
};

/// Exact count of required vision tensors: 9 top-level + 16 per ViT layer (809 for 50-layer ViT-G/14).
pub fn expectedVisionTensorCount(cfg: *const VisionConfig) usize {
    return 9 + 16 * @as(usize, cfg.num_hidden_layers);
}

/// Exact verbatim BF16/FP16 parameter bytes for the vision tower, adapter, and text projector.
pub fn visionWeightBytes(cfg: *const VisionConfig, dtype: Dtype) !u64 {
    const elem: u64 = dtype.byteSize();
    const d: u64 = cfg.hidden_size;
    const f: u64 = cfg.intermediate_size;
    const k_patch: u64 = cfg.patchInputDim();
    const n_pos = try std.math.mul(u64, cfg.pos_emb_height, cfg.pos_emb_width);
    const out_h: u64 = cfg.out_hidden_size;
    const proj_h: u64 = cfg.projector_hidden_size;
    const txt_h: u64 = cfg.text_hidden_size;

    var top: u64 = 0;
    top = try std.math.add(u64, top, try std.math.mul(u64, d, k_patch));
    top = try std.math.add(u64, top, try std.math.mul(u64, n_pos, d));
    top = try std.math.add(u64, top, try std.math.mul(u64, d, 4));
    top = try std.math.add(u64, top, try std.math.mul(u64, proj_h, out_h));
    top = try std.math.add(u64, top, try std.math.mul(u64, proj_h, proj_h));
    top = try std.math.add(u64, top, try std.math.mul(u64, txt_h, proj_h));

    const dd = try std.math.mul(u64, d, d);
    const df = try std.math.mul(u64, f, d);
    var per_layer: u64 = 0;
    per_layer = try std.math.add(u64, per_layer, try std.math.mul(u64, dd, 4));
    per_layer = try std.math.add(u64, per_layer, try std.math.mul(u64, df, 2));
    per_layer = try std.math.add(u64, per_layer, try std.math.mul(u64, d, 9));
    per_layer = try std.math.add(u64, per_layer, f);

    const all_layers = try std.math.mul(u64, per_layer, cfg.num_hidden_layers);
    const total_params = try std.math.add(u64, top, all_layers);
    return std.math.mul(u64, total_params, elem);
}

/// Expected tensor shape for every verbatim Muse-Glimmer-1.5 vision checkpoint tensor.
pub fn expectedVisionTensorShape(cfg: *const VisionConfig, name: []const u8) ?ShapeSpec {
    const d: usize = cfg.hidden_size;
    const f: usize = cfg.intermediate_size;
    const k_patch: usize = cfg.patchInputDim();
    const n_pos: usize = @as(usize, cfg.pos_emb_height) * @as(usize, cfg.pos_emb_width);
    if (std.mem.eql(u8, name, "model.vision_tower.patch_embedder.patch_embedding.weight")) {
        return .{ .ndim = 2, .shape = .{ d, k_patch } };
    }
    if (std.mem.eql(u8, name, "model.vision_tower.patch_embedder.position_embedding_table.weight")) {
        return .{ .ndim = 2, .shape = .{ n_pos, d } };
    }
    if (std.mem.eql(u8, name, "model.vision_tower.ln_pre.weight") or
        std.mem.eql(u8, name, "model.vision_tower.ln_pre.bias") or
        std.mem.eql(u8, name, "model.vision_tower.ln_post.weight") or
        std.mem.eql(u8, name, "model.vision_tower.ln_post.bias"))
    {
        return .{ .ndim = 1, .shape = .{ d, 0 } };
    }
    if (std.mem.eql(u8, name, "model.vision_adapter.fc1.weight")) {
        return .{ .ndim = 2, .shape = .{ cfg.projector_hidden_size, cfg.out_hidden_size } };
    }
    if (std.mem.eql(u8, name, "model.vision_adapter.fc2.weight")) {
        return .{ .ndim = 2, .shape = .{ cfg.projector_hidden_size, cfg.projector_hidden_size } };
    }
    if (std.mem.eql(u8, name, "model.vision_projection.weight")) {
        return .{ .ndim = 2, .shape = .{ cfg.text_hidden_size, cfg.projector_hidden_size } };
    }
    const pfx = "model.vision_tower.layers.";
    if (!std.mem.startsWith(u8, name, pfx)) return null;
    const rest = name[pfx.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
    if (idx >= cfg.num_hidden_layers) return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "norm1.weight") or std.mem.eql(u8, tail, "norm1.bias") or
        std.mem.eql(u8, tail, "norm2.weight") or std.mem.eql(u8, tail, "norm2.bias") or
        std.mem.eql(u8, tail, "attn.q_proj.bias") or std.mem.eql(u8, tail, "attn.k_proj.bias") or
        std.mem.eql(u8, tail, "attn.v_proj.bias") or std.mem.eql(u8, tail, "attn.proj.bias") or
        std.mem.eql(u8, tail, "mlp.fc2.bias"))
    {
        return .{ .ndim = 1, .shape = .{ d, 0 } };
    }
    if (std.mem.eql(u8, tail, "mlp.fc1.bias")) return .{ .ndim = 1, .shape = .{ f, 0 } };
    if (std.mem.eql(u8, tail, "attn.q_proj.weight") or std.mem.eql(u8, tail, "attn.k_proj.weight") or
        std.mem.eql(u8, tail, "attn.v_proj.weight") or std.mem.eql(u8, tail, "attn.proj.weight"))
    {
        return .{ .ndim = 2, .shape = .{ d, d } };
    }
    if (std.mem.eql(u8, tail, "mlp.fc1.weight")) return .{ .ndim = 2, .shape = .{ f, d } };
    if (std.mem.eql(u8, tail, "mlp.fc2.weight")) return .{ .ndim = 2, .shape = .{ d, f } };
    return null;
}

fn safetensorsDtype(dt: Dtype) core.checkpoint.DType {
    return switch (dt) {
        .bf16 => .bf16,
        .fp16 => .f16,
    };
}

/// Upload all verbatim BF16/FP16 vision tensors from an open checkpoint into CUDA device memory.
pub fn loadFromCheckpoint(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    cfg: VisionConfig,
    dtype: Dtype,
) !VisionWeights {
    const st_dt = safetensorsDtype(dtype);
    const D: usize = cfg.hidden_size;
    const F: usize = cfg.intermediate_size;
    const k_patch: usize = cfg.patchInputDim();
    const n_pos: usize = @as(usize, cfg.pos_emb_height) * @as(usize, cfg.pos_emb_width);

    var w: VisionWeights = .{ .gpa = gpa, .config = cfg, .dtype = dtype };
    errdefer w.deinit();

    w.patch_w = try uploadTensor(&w, d, ck, "model.vision_tower.patch_embedder.patch_embedding.weight", st_dt, &.{ D, k_patch });
    w.pos_emb = try uploadTensor(&w, d, ck, "model.vision_tower.patch_embedder.position_embedding_table.weight", st_dt, &.{ n_pos, D });
    w.ln_pre_w = try uploadTensor(&w, d, ck, "model.vision_tower.ln_pre.weight", st_dt, &.{D});
    w.ln_pre_b = try uploadTensor(&w, d, ck, "model.vision_tower.ln_pre.bias", st_dt, &.{D});
    w.ln_post_w = try uploadTensor(&w, d, ck, "model.vision_tower.ln_post.weight", st_dt, &.{D});
    w.ln_post_b = try uploadTensor(&w, d, ck, "model.vision_tower.ln_post.bias", st_dt, &.{D});
    w.adapter_fc1_w = try uploadTensor(&w, d, ck, "model.vision_adapter.fc1.weight", st_dt, &.{ cfg.projector_hidden_size, cfg.out_hidden_size });
    w.adapter_fc2_w = try uploadTensor(&w, d, ck, "model.vision_adapter.fc2.weight", st_dt, &.{ cfg.projector_hidden_size, cfg.projector_hidden_size });
    w.proj_w = try uploadTensor(&w, d, ck, "model.vision_projection.weight", st_dt, &.{ cfg.text_hidden_size, cfg.projector_hidden_size });

    w.layers = try gpa.alloc(VisionLayerWeights, cfg.num_hidden_layers);
    @memset(w.layers, .{});
    var buf: [160]u8 = undefined;
    for (w.layers, 0..) |*ly, i| {
        ly.norm1_w = try uploadLayer(&w, d, ck, &buf, i, "norm1.weight", st_dt, &.{D});
        ly.norm1_b = try uploadLayer(&w, d, ck, &buf, i, "norm1.bias", st_dt, &.{D});
        ly.q_w = try uploadLayer(&w, d, ck, &buf, i, "attn.q_proj.weight", st_dt, &.{ D, D });
        ly.q_b = try uploadLayer(&w, d, ck, &buf, i, "attn.q_proj.bias", st_dt, &.{D});
        ly.k_w = try uploadLayer(&w, d, ck, &buf, i, "attn.k_proj.weight", st_dt, &.{ D, D });
        ly.k_b = try uploadLayer(&w, d, ck, &buf, i, "attn.k_proj.bias", st_dt, &.{D});
        ly.v_w = try uploadLayer(&w, d, ck, &buf, i, "attn.v_proj.weight", st_dt, &.{ D, D });
        ly.v_b = try uploadLayer(&w, d, ck, &buf, i, "attn.v_proj.bias", st_dt, &.{D});
        ly.proj_w = try uploadLayer(&w, d, ck, &buf, i, "attn.proj.weight", st_dt, &.{ D, D });
        ly.proj_b = try uploadLayer(&w, d, ck, &buf, i, "attn.proj.bias", st_dt, &.{D});
        ly.norm2_w = try uploadLayer(&w, d, ck, &buf, i, "norm2.weight", st_dt, &.{D});
        ly.norm2_b = try uploadLayer(&w, d, ck, &buf, i, "norm2.bias", st_dt, &.{D});
        ly.fc1_w = try uploadLayer(&w, d, ck, &buf, i, "mlp.fc1.weight", st_dt, &.{ F, D });
        ly.fc1_b = try uploadLayer(&w, d, ck, &buf, i, "mlp.fc1.bias", st_dt, &.{F});
        ly.fc2_w = try uploadLayer(&w, d, ck, &buf, i, "mlp.fc2.weight", st_dt, &.{ D, F });
        ly.fc2_b = try uploadLayer(&w, d, ck, &buf, i, "mlp.fc2.bias", st_dt, &.{D});
    }
    const want_bytes = try visionWeightBytes(&cfg, dtype);
    if (w.device_bytes != want_bytes) return error.InvalidShape;
    return w;
}

fn uploadLayer(
    w: *VisionWeights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    buf: *[160]u8,
    layer: usize,
    suffix: []const u8,
    dt: core.checkpoint.DType,
    shape: []const usize,
) !u64 {
    const name = try std.fmt.bufPrint(buf, "model.vision_tower.layers.{d}.{s}", .{ layer, suffix });
    return uploadTensor(w, d, ck, name, dt, shape);
}

fn uploadTensor(
    w: *VisionWeights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    name: []const u8,
    dt: core.checkpoint.DType,
    shape: []const usize,
) !u64 {
    const t = try ck.expect(name, dt, shape);
    return w.upload(d, t.bytes);
}
