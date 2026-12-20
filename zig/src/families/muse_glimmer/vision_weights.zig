//! Vision tower kernel args, weight tables, and Metal pipelines for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const exl3_w = @import("exl3_weights.zig");
const VisionConfig = @import("vision_config.zig").VisionConfig;

pub const Ref = store.Ref;
pub const Linear = exl3_w.Linear;
pub const Exl3Mat = exl3_w.Exl3Mat;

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
    q_w: Linear,
    q_b: Ref,
    k_w: Linear,
    k_b: Ref,
    v_w: Linear,
    v_b: Ref,
    proj_w: Linear,
    proj_b: Ref,
    norm2_w: Ref,
    norm2_b: Ref,
    fc1_w: Linear,
    fc1_b: Ref,
    fc2_w: Linear,
    fc2_b: Ref,
    shared_qkv_suh: bool = false,
};

pub const VisionWeights = struct {
    patch_w: Ref,
    pos_emb: Ref,
    ln_pre_w: Ref,
    ln_pre_b: Ref,
    ln_post_w: Ref,
    ln_post_b: Ref,
    layers: []VisionLayerWeights,
    adapter_fc1_w: Linear,
    adapter_fc2_w: Linear,
    proj_w: Linear,
    has_exl3: bool = false,
    owned: std.ArrayList(mtl.Buffer) = .empty,

    pub fn load(a: std.mem.Allocator, dev: mtl.Device, src: store.Source, cfg: VisionConfig) !VisionWeights {
        const D = cfg.hidden_size;
        const F = cfg.intermediate_size;
        const K_patch = cfg.patchInputDim();
        const n_pos = cfg.pos_emb_height * cfg.pos_emb_width;

        var owned: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (owned.items) |b| b.deinit();
            owned.deinit(a);
        }

        const layers = try a.alloc(VisionLayerWeights, cfg.num_hidden_layers);
        errdefer a.free(layers);

        var has_exl3 = false;
        var buf: [160]u8 = undefined;
        for (layers, 0..) |*l, i| {
            const p = std.fmt.bufPrint(&buf, "model.vision_tower.layers.{d}", .{i}) catch unreachable;
            var nb: [192]u8 = undefined;
            const q_w = try exl3_w.loadLinear(src, std.fmt.bufPrint(&nb, "{s}.attn.q_proj", .{p}) catch unreachable, D, D, true, false, false);
            const k_w = try exl3_w.loadLinear(src, std.fmt.bufPrint(&nb, "{s}.attn.k_proj", .{p}) catch unreachable, D, D, true, false, false);
            const v_w = try exl3_w.loadLinear(src, std.fmt.bufPrint(&nb, "{s}.attn.v_proj", .{p}) catch unreachable, D, D, true, false, false);
            const proj_w = try exl3_w.loadLinear(src, std.fmt.bufPrint(&nb, "{s}.attn.proj", .{p}) catch unreachable, D, D, true, false, false);
            const fc1_w = try exl3_w.loadLinear(src, std.fmt.bufPrint(&nb, "{s}.mlp.fc1", .{p}) catch unreachable, F, D, true, false, false);
            const fc2_w = try exl3_w.loadLinear(src, std.fmt.bufPrint(&nb, "{s}.mlp.fc2", .{p}) catch unreachable, D, F, true, false, false);
            if (q_w.isExl3() or k_w.isExl3() or v_w.isExl3() or proj_w.isExl3() or fc1_w.isExl3() or fc2_w.isExl3()) {
                has_exl3 = true;
            }
            l.* = .{
                .norm1_w = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.norm1.weight", .{p}) catch unreachable, &.{D}),
                .norm1_b = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.norm1.bias", .{p}) catch unreachable, &.{D}),
                .q_w = q_w,
                .q_b = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.attn.q_proj.bias", .{p}) catch unreachable, &.{D}),
                .k_w = k_w,
                .k_b = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.attn.k_proj.bias", .{p}) catch unreachable, &.{D}),
                .v_w = v_w,
                .v_b = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.attn.v_proj.bias", .{p}) catch unreachable, &.{D}),
                .proj_w = proj_w,
                .proj_b = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.attn.proj.bias", .{p}) catch unreachable, &.{D}),
                .norm2_w = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.norm2.weight", .{p}) catch unreachable, &.{D}),
                .norm2_b = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.norm2.bias", .{p}) catch unreachable, &.{D}),
                .fc1_w = fc1_w,
                .fc1_b = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.mlp.fc1.bias", .{p}) catch unreachable, &.{F}),
                .fc2_w = fc2_w,
                .fc2_b = try exl3_w.loadBf16(a, dev, &owned, src, std.fmt.bufPrint(&nb, "{s}.mlp.fc2.bias", .{p}) catch unreachable, &.{D}),
                .shared_qkv_suh = exl3_w.sameSuh(q_w, k_w) and exl3_w.sameSuh(q_w, v_w),
            };
        }

        const adapter_fc1_w = try exl3_w.loadLinear(src, "model.vision_adapter.fc1", cfg.projector_hidden_size, cfg.out_hidden_size, true, false, false);
        const adapter_fc2_w = try exl3_w.loadLinear(src, "model.vision_adapter.fc2", cfg.projector_hidden_size, cfg.projector_hidden_size, true, false, false);
        const proj_w = try exl3_w.loadLinear(src, "model.vision_projection", cfg.text_hidden_size, cfg.projector_hidden_size, true, false, false);
        if (adapter_fc1_w.isExl3() or adapter_fc2_w.isExl3() or proj_w.isExl3()) has_exl3 = true;

        return .{
            .patch_w = try exl3_w.loadBf16(a, dev, &owned, src, "model.vision_tower.patch_embedder.patch_embedding.weight", &.{ D, K_patch }),
            .pos_emb = try exl3_w.loadBf16(a, dev, &owned, src, "model.vision_tower.patch_embedder.position_embedding_table.weight", &.{ n_pos, D }),
            .ln_pre_w = try exl3_w.loadBf16(a, dev, &owned, src, "model.vision_tower.ln_pre.weight", &.{D}),
            .ln_pre_b = try exl3_w.loadBf16(a, dev, &owned, src, "model.vision_tower.ln_pre.bias", &.{D}),
            .ln_post_w = try exl3_w.loadBf16(a, dev, &owned, src, "model.vision_tower.ln_post.weight", &.{D}),
            .ln_post_b = try exl3_w.loadBf16(a, dev, &owned, src, "model.vision_tower.ln_post.bias", &.{D}),
            .layers = layers,
            .adapter_fc1_w = adapter_fc1_w,
            .adapter_fc2_w = adapter_fc2_w,
            .proj_w = proj_w,
            .has_exl3 = has_exl3,
            .owned = owned,
        };
    }

    pub fn collectExl3(self: *VisionWeights, a: std.mem.Allocator) ![]*Exl3Mat {
        var list: std.ArrayList(*Exl3Mat) = .empty;
        errdefer list.deinit(a);
        for (self.layers) |*l| {
            const ptrs = [_]*Linear{ &l.q_w, &l.k_w, &l.v_w, &l.proj_w, &l.fc1_w, &l.fc2_w };
            for (ptrs) |lp| if (lp.* == .exl3) try list.append(a, &lp.exl3);
        }
        const tail = [_]*Linear{ &self.adapter_fc1_w, &self.adapter_fc2_w, &self.proj_w };
        for (tail) |lp| if (lp.* == .exl3) try list.append(a, &lp.exl3);
        return list.toOwnedSlice(a);
    }

    pub fn deinit(self: *VisionWeights, a: std.mem.Allocator) void {
        for (self.owned.items) |b| b.deinit();
        self.owned.deinit(a);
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
