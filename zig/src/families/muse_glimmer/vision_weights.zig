//! Vision tower kernel args, weight tables, and Metal pipelines for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const VisionConfig = @import("vision_config.zig").VisionConfig;

pub const Ref = store.Ref;

pub const VisPatchArgs = extern struct {
    N: u32,
    K: u32,
    D: u32,
    gh: u32,
    gw: u32,
    pos_h: u32,
    pos_w: u32,
    use_ij: u32,
};

pub const VisNormArgs = extern struct {
    rows: u32,
    D: u32,
    eps: f32,
};

pub const VisElemArgs = extern struct {
    rows: u32,
    D: u32,
};

pub const VisRopeArgs = extern struct {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    half_dim: u32,
};

pub const VisAttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    full_attn: u32,
    sm_scale: f32,
};

pub const VisGridArgs = extern struct {
    gh: u32,
    gw: u32,
    D: u32,
};

pub const OverrideArgs = extern struct {
    count: u32,
    D: u32,
    src_row: u32,
    dst_row: u32,
};

pub const VisionLayerWeights = struct {
    norm1_w: Ref,
    norm1_b: Ref,
    q_w: Ref,
    q_b: Ref,
    k_w: Ref,
    k_b: Ref,
    v_w: Ref,
    v_b: Ref,
    proj_w: Ref,
    proj_b: Ref,
    norm2_w: Ref,
    norm2_b: Ref,
    fc1_w: Ref,
    fc1_b: Ref,
    fc2_w: Ref,
    fc2_b: Ref,
};

pub const VisionWeights = struct {
    patch_w: Ref,
    pos_emb: Ref,
    ln_pre_w: Ref,
    ln_pre_b: Ref,
    ln_post_w: Ref,
    ln_post_b: Ref,
    layers: []VisionLayerWeights,
    adapter_fc1_w: Ref,
    adapter_fc2_w: Ref,
    proj_w: Ref,

    fn req(src: store.Source, name: []const u8, shape: []const u32) !Ref {
        const t = try src.get(name, .bf16, shape);
        return t.ref;
    }

    pub fn load(a: std.mem.Allocator, src: store.Source, cfg: VisionConfig) !VisionWeights {
        const D = cfg.hidden_size;
        const F = cfg.intermediate_size;
        const K_patch = cfg.patchInputDim();
        const n_pos = cfg.pos_emb_height * cfg.pos_emb_width;

        const layers = try a.alloc(VisionLayerWeights, cfg.num_hidden_layers);
        errdefer a.free(layers);

        var buf: [160]u8 = undefined;
        for (layers, 0..) |*l, i| {
            const p = std.fmt.bufPrint(&buf, "model.vision_tower.layers.{d}", .{i}) catch unreachable;
            var nb: [192]u8 = undefined;
            l.* = .{
                .norm1_w = try req(src, std.fmt.bufPrint(&nb, "{s}.norm1.weight", .{p}) catch unreachable, &.{D}),
                .norm1_b = try req(src, std.fmt.bufPrint(&nb, "{s}.norm1.bias", .{p}) catch unreachable, &.{D}),
                .q_w = try req(src, std.fmt.bufPrint(&nb, "{s}.attn.q_proj.weight", .{p}) catch unreachable, &.{ D, D }),
                .q_b = try req(src, std.fmt.bufPrint(&nb, "{s}.attn.q_proj.bias", .{p}) catch unreachable, &.{D}),
                .k_w = try req(src, std.fmt.bufPrint(&nb, "{s}.attn.k_proj.weight", .{p}) catch unreachable, &.{ D, D }),
                .k_b = try req(src, std.fmt.bufPrint(&nb, "{s}.attn.k_proj.bias", .{p}) catch unreachable, &.{D}),
                .v_w = try req(src, std.fmt.bufPrint(&nb, "{s}.attn.v_proj.weight", .{p}) catch unreachable, &.{ D, D }),
                .v_b = try req(src, std.fmt.bufPrint(&nb, "{s}.attn.v_proj.bias", .{p}) catch unreachable, &.{D}),
                .proj_w = try req(src, std.fmt.bufPrint(&nb, "{s}.attn.proj.weight", .{p}) catch unreachable, &.{ D, D }),
                .proj_b = try req(src, std.fmt.bufPrint(&nb, "{s}.attn.proj.bias", .{p}) catch unreachable, &.{D}),
                .norm2_w = try req(src, std.fmt.bufPrint(&nb, "{s}.norm2.weight", .{p}) catch unreachable, &.{D}),
                .norm2_b = try req(src, std.fmt.bufPrint(&nb, "{s}.norm2.bias", .{p}) catch unreachable, &.{D}),
                .fc1_w = try req(src, std.fmt.bufPrint(&nb, "{s}.mlp.fc1.weight", .{p}) catch unreachable, &.{ F, D }),
                .fc1_b = try req(src, std.fmt.bufPrint(&nb, "{s}.mlp.fc1.bias", .{p}) catch unreachable, &.{F}),
                .fc2_w = try req(src, std.fmt.bufPrint(&nb, "{s}.mlp.fc2.weight", .{p}) catch unreachable, &.{ D, F }),
                .fc2_b = try req(src, std.fmt.bufPrint(&nb, "{s}.mlp.fc2.bias", .{p}) catch unreachable, &.{D}),
            };
        }

        return .{
            .patch_w = try req(src, "model.vision_tower.patch_embedder.patch_embedding.weight", &.{ D, K_patch }),
            .pos_emb = try req(src, "model.vision_tower.patch_embedder.position_embedding_table.weight", &.{ n_pos, D }),
            .ln_pre_w = try req(src, "model.vision_tower.ln_pre.weight", &.{D}),
            .ln_pre_b = try req(src, "model.vision_tower.ln_pre.bias", &.{D}),
            .ln_post_w = try req(src, "model.vision_tower.ln_post.weight", &.{D}),
            .ln_post_b = try req(src, "model.vision_tower.ln_post.bias", &.{D}),
            .layers = layers,
            .adapter_fc1_w = try req(src, "model.vision_adapter.fc1.weight", &.{ cfg.projector_hidden_size, cfg.out_hidden_size }),
            .adapter_fc2_w = try req(src, "model.vision_adapter.fc2.weight", &.{ cfg.projector_hidden_size, cfg.projector_hidden_size }),
            .proj_w = try req(src, "model.vision_projection.weight", &.{ cfg.text_hidden_size, cfg.projector_hidden_size }),
        };
    }

    pub fn deinit(self: *VisionWeights, a: std.mem.Allocator) void {
        a.free(self.layers);
    }
};

pub const VisionPipelines = struct {
    patch_embed: mtl.Pipeline,
    layer_norm: mtl.Pipeline,
    rms_norm_weightless: mtl.Pipeline,
    add_bias: mtl.Pipeline,
    bias_gelu: mtl.Pipeline,
    gelu: mtl.Pipeline,
    bias_res_add: mtl.Pipeline,
    permute: mtl.Pipeline,
    rope2d: mtl.Pipeline,
    attn: mtl.Pipeline,
    video_pool: mtl.Pipeline,
    pixel_shuffle: mtl.Pipeline,
    embed_override: mtl.Pipeline,

    pub fn init(dev: mtl.Device, lib: mtl.Library) !VisionPipelines {
        return .{
            .patch_embed = try mtl.Pipeline.init(dev, lib, "mg_vis_patch_embed", false),
            .layer_norm = try mtl.Pipeline.init(dev, lib, "mg_vis_layer_norm", false),
            .rms_norm_weightless = try mtl.Pipeline.init(dev, lib, "mg_vis_rms_norm_weightless", false),
            .add_bias = try mtl.Pipeline.init(dev, lib, "mg_vis_add_bias", false),
            .bias_gelu = try mtl.Pipeline.init(dev, lib, "mg_vis_bias_gelu", false),
            .gelu = try mtl.Pipeline.init(dev, lib, "mg_vis_gelu", false),
            .bias_res_add = try mtl.Pipeline.init(dev, lib, "mg_vis_bias_res_add", false),
            .permute = try mtl.Pipeline.init(dev, lib, "mg_vis_permute", false),
            .rope2d = try mtl.Pipeline.init(dev, lib, "mg_vis_rope2d", false),
            .attn = try mtl.Pipeline.init(dev, lib, "mg_vis_attn", false),
            .video_pool = try mtl.Pipeline.init(dev, lib, "mg_vis_video_pool", false),
            .pixel_shuffle = try mtl.Pipeline.init(dev, lib, "mg_vis_pixel_shuffle", false),
            .embed_override = try mtl.Pipeline.init(dev, lib, "mg_embed_override", false),
        };
    }

    pub fn deinit(self: *VisionPipelines) void {
        self.patch_embed.deinit();
        self.layer_norm.deinit();
        self.rms_norm_weightless.deinit();
        self.add_bias.deinit();
        self.bias_gelu.deinit();
        self.gelu.deinit();
        self.bias_res_add.deinit();
        self.permute.deinit();
        self.rope2d.deinit();
        self.attn.deinit();
        self.video_pool.deinit();
        self.pixel_shuffle.deinit();
        self.embed_override.deinit();
    }

    pub fn embedOverride(self: *const VisionPipelines, e: mtl.ComputeEncoder, src: Ref, dst: Ref, a: OverrideArgs) void {
        e.setPipeline(self.embed_override);
        e.setBuffer(src.buf, src.off, 0);
        e.setBuffer(dst.buf, dst.off, 1);
        e.setValue(a, 2);
        e.dispatchThreads(mtl.Size.of(a.D / 4, a.count, 1), mtl.Size.of(64, 4, 1));
    }
};
