//! Safetensors loader for mistral_contrastive BF16 weights on Metal unified storage.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../core/checkpoint_metal.zig");
const shards = if (@hasDecl(@import("core"), "checkpoint_host")) @import("core").checkpoint_host else @import("core").checkpoint;
const cfg = @import("config.zig");

pub const Dense = struct { buf: mtl.Buffer, off: usize, n: usize, k: usize };
pub const LinearBias = struct { weight: Dense, bias: ck.Tensor };

pub const Layer = struct {
    input_norm: ck.Tensor,
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    post_norm: ck.Tensor,
    gate: Dense,
    up: Dense,
    down: Dense,
};

pub const TemporalBlock = struct {
    norm1_w: ck.Tensor,
    norm1_b: ck.Tensor,
    q: LinearBias,
    k: LinearBias,
    v: LinearBias,
    o: LinearBias,
    norm2_w: ck.Tensor,
    norm2_b: ck.Tensor,
    c_fc: LinearBias,
    c_proj: LinearBias,
};

pub const Weights = struct {
    checkpoint: ck.Checkpoint,
    text_embed: ck.Tensor,
    text_layers: []Layer,
    text_norm: ck.Tensor,
    text_proj: Dense,
    patch_conv: Dense,
    ln_pre: ?ck.Tensor,
    vision_layers: []Layer,
    pre_mm_norm: ck.Tensor,
    merging_layer: Dense,
    contrastive_pre_norm: ck.Tensor,
    visual_proj: Dense,
    temporal_blocks: []TemporalBlock,
    temporal_norm_w: ?ck.Tensor,
    temporal_norm_b: ?ck.Tensor,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, s: *const cfg.Spec) !Weights {
        var cp = ck.Checkpoint.init(gpa);
        errdefer cp.deinit();
        const files = try shards.shardFiles(gpa, io, dir);
        defer shards.freeShardFiles(gpa, files);
        for (files) |path| try cp.addFile(device, path, "");

        const text_layers = try loadTransformerLayers(gpa, &cp, "text_model.layers", s.text_layers, s.text_dim, s.text_intermediate);
        errdefer gpa.free(text_layers);
        const vision_layers = try loadTransformerLayers(gpa, &cp, "vision_model.layers", s.vision_layers, s.vision_dim, s.vision_intermediate);
        errdefer gpa.free(vision_layers);
        const temporal_blocks = try loadTemporalBlocks(gpa, &cp, s.temporal_layers, s.vision_dim, s.temporalIntermediate());
        errdefer gpa.free(temporal_blocks);

        return .{
            .checkpoint = cp,
            .text_embed = try denseTensor(&cp, "text_model.embed_tokens.weight", s.text_vocab_size, s.text_dim),
            .text_layers = text_layers,
            .text_norm = try vec(&cp, "text_model.norm.weight", s.text_dim),
            .text_proj = try dense(&cp, "text_model.text_projection.weight", s.projection_dim, s.text_dim),
            .patch_conv = try conv4d(&cp, "vision_model.patch_conv.weight", s.vision_dim, s.num_channels, s.patch_size),
            .ln_pre = if (s.ln_pre) try vec(&cp, "vision_model.ln_pre.weight", s.vision_dim) else null,
            .vision_layers = vision_layers,
            .pre_mm_norm = try vec(&cp, "vision_model.pre_mm_projector_norm.weight", s.vision_dim),
            .merging_layer = try dense(&cp, "vision_model.patch_merger.merging_layer.weight", s.vision_dim, s.mergeCols()),
            .contrastive_pre_norm = try vec(&cp, "vision_model.contrastive_pre_norm.weight", s.vision_dim),
            .visual_proj = try dense(&cp, "vision_model.visual_projection.weight", s.projection_dim, s.vision_dim),
            .temporal_blocks = temporal_blocks,
            .temporal_norm_w = if (s.temporal_layers > 0) try vec(&cp, "temporal_encoder.norm.weight", s.vision_dim) else null,
            .temporal_norm_b = if (s.temporal_layers > 0) try vec(&cp, "temporal_encoder.norm.bias", s.vision_dim) else null,
        };
    }

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        gpa.free(w.temporal_blocks);
        gpa.free(w.vision_layers);
        gpa.free(w.text_layers);
        w.checkpoint.deinit();
    }
};

fn vec(cp: *const ck.Checkpoint, name: []const u8, len: usize) !ck.Tensor {
    const t = try cp.get(name);
    if (t.dtype != .bf16 or t.rank != 1 or t.shape[0] != len) return error.UnexpectedTensor;
    return t;
}

fn denseTensor(cp: *const ck.Checkpoint, name: []const u8, n: usize, k: usize) !ck.Tensor {
    const t = try cp.get(name);
    if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != n or t.shape[1] != k) return error.UnexpectedTensor;
    return t;
}

fn dense(cp: *const ck.Checkpoint, name: []const u8, n: usize, k: usize) !Dense {
    const t = try denseTensor(cp, name, n, k);
    return .{ .buf = t.buffer, .off = t.offset, .n = n, .k = k };
}

fn denseFmt(cp: *const ck.Checkpoint, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, suffix });
    return dense(cp, name, n, k);
}

fn vecFmt(cp: *const ck.Checkpoint, prefix: []const u8, suffix: []const u8, len: usize) !ck.Tensor {
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, suffix });
    return vec(cp, name, len);
}

fn linearBiasFmt(cp: *const ck.Checkpoint, prefix: []const u8, proj: []const u8, n: usize, k: usize) !LinearBias {
    var wbuf: [160]u8 = undefined;
    var bbuf: [160]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wbuf, "{s}.{s}.weight", .{ prefix, proj });
    const bn = try std.fmt.bufPrint(&bbuf, "{s}.{s}.bias", .{ prefix, proj });
    return .{ .weight = try dense(cp, wn, n, k), .bias = try vec(cp, bn, n) };
}

fn conv4d(cp: *const ck.Checkpoint, name: []const u8, out_c: usize, in_c: usize, k: usize) !Dense {
    const t = try cp.get(name);
    if (t.dtype != .bf16 or t.rank != 4 or t.shape[0] != out_c or t.shape[1] != in_c or t.shape[2] != k or t.shape[3] != k)
        return error.UnexpectedTensor;
    return .{ .buf = t.buffer, .off = t.offset, .n = out_c, .k = in_c * k * k };
}

fn loadTransformerLayers(gpa: std.mem.Allocator, cp: *const ck.Checkpoint, base: []const u8, count: usize, dim: usize, inter: usize) ![]Layer {
    const out = try gpa.alloc(Layer, count);
    errdefer gpa.free(out);
    for (out, 0..) |*l, i| {
        var pb: [96]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "{s}.{d}", .{ base, i });
        l.* = .{
            .input_norm = try vecFmt(cp, p, "input_layernorm.weight", dim),
            .q = try denseFmt(cp, p, "self_attn.q_proj.weight", dim, dim),
            .k = try denseFmt(cp, p, "self_attn.k_proj.weight", dim, dim),
            .v = try denseFmt(cp, p, "self_attn.v_proj.weight", dim, dim),
            .o = try denseFmt(cp, p, "self_attn.o_proj.weight", dim, dim),
            .post_norm = try vecFmt(cp, p, "post_attention_layernorm.weight", dim),
            .gate = try denseFmt(cp, p, "mlp.gate_proj.weight", inter, dim),
            .up = try denseFmt(cp, p, "mlp.up_proj.weight", inter, dim),
            .down = try denseFmt(cp, p, "mlp.down_proj.weight", dim, inter),
        };
    }
    return out;
}

fn loadTemporalBlocks(gpa: std.mem.Allocator, cp: *const ck.Checkpoint, count: usize, dim: usize, inter: usize) ![]TemporalBlock {
    const out = try gpa.alloc(TemporalBlock, count);
    errdefer gpa.free(out);
    for (out, 0..) |*blk, i| {
        var pb: [96]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "temporal_encoder.blocks.{d}", .{i});
        blk.* = .{
            .norm1_w = try vecFmt(cp, p, "norm1.weight", dim),
            .norm1_b = try vecFmt(cp, p, "norm1.bias", dim),
            .q = try linearBiasFmt(cp, p, "q_proj", dim, dim),
            .k = try linearBiasFmt(cp, p, "k_proj", dim, dim),
            .v = try linearBiasFmt(cp, p, "v_proj", dim, dim),
            .o = try linearBiasFmt(cp, p, "out_proj", dim, dim),
            .norm2_w = try vecFmt(cp, p, "norm2.weight", dim),
            .norm2_b = try vecFmt(cp, p, "norm2.bias", dim),
            .c_fc = try linearBiasFmt(cp, p, "mlp.c_fc", inter, dim),
            .c_proj = try linearBiasFmt(cp, p, "mlp.c_proj", dim, inter),
        };
    }
    return out;
}
