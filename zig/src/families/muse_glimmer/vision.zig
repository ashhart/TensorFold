//! Native Metal 4 Vision Tower & Projector for Muse Glimmer 1.5 (50-layer ViT + 2D RoPE + 2x2 pixel shuffle + MLP adapter + weightless RMSNorm).
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const kernels_mod = @import("kernels.zig");
const Kernels = kernels_mod.Kernels;
const VisionConfig = @import("vision_config.zig").VisionConfig;

pub const Ref = store.Ref;

const VisPatchArgs = extern struct {
    N: u32,
    K: u32,
    D: u32,
    gh: u32,
    gw: u32,
    pos_h: u32,
    pos_w: u32,
    use_ij: u32,
};

const VisNormArgs = extern struct {
    rows: u32,
    D: u32,
    eps: f32,
};

const VisElemArgs = extern struct {
    rows: u32,
    D: u32,
};

const VisRopeArgs = extern struct {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    half_dim: u32,
};

const VisAttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    full_attn: u32,
    sm_scale: f32,
};

const VisGridArgs = extern struct {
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

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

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

pub const VisionTower = struct {
    gpa: std.mem.Allocator,
    dev: mtl.Device,
    cfg: VisionConfig,
    weights: VisionWeights,
    pipes: VisionPipelines,

    // Reusable scratch buffers (lazily grown to max_patches seen).
    cap_patches: u32 = 0,
    pixels_buf: ?mtl.Buffer = null,
    x_a: ?mtl.Buffer = null,
    x_b: ?mtl.Buffer = null,
    q_buf: ?mtl.Buffer = null,
    k_buf: ?mtl.Buffer = null,
    v_buf: ?mtl.Buffer = null,
    mlp_buf: ?mtl.Buffer = null,
    ad1_buf: ?mtl.Buffer = null,
    ad2_buf: ?mtl.Buffer = null,
    perm_buf: ?mtl.Buffer = null,
    inv_perm_buf: ?mtl.Buffer = null,
    seg_bounds_buf: ?mtl.Buffer = null,
    cos_buf: ?mtl.Buffer = null,
    sin_buf: ?mtl.Buffer = null,

    pub fn init(gpa: std.mem.Allocator, dev: mtl.Device, lib: mtl.Library, src: store.Source, cfg: VisionConfig) !VisionTower {
        var weights = try VisionWeights.load(gpa, src, cfg);
        errdefer weights.deinit(gpa);
        const pipes = try VisionPipelines.init(dev, lib);
        return .{
            .gpa = gpa,
            .dev = dev,
            .cfg = cfg,
            .weights = weights,
            .pipes = pipes,
        };
    }

    fn freeScratch(self: *VisionTower) void {
        if (self.pixels_buf) |b| b.deinit();
        if (self.x_a) |b| b.deinit();
        if (self.x_b) |b| b.deinit();
        if (self.q_buf) |b| b.deinit();
        if (self.k_buf) |b| b.deinit();
        if (self.v_buf) |b| b.deinit();
        if (self.mlp_buf) |b| b.deinit();
        if (self.ad1_buf) |b| b.deinit();
        if (self.ad2_buf) |b| b.deinit();
        if (self.perm_buf) |b| b.deinit();
        if (self.inv_perm_buf) |b| b.deinit();
        if (self.seg_bounds_buf) |b| b.deinit();
        if (self.cos_buf) |b| b.deinit();
        if (self.sin_buf) |b| b.deinit();
        self.pixels_buf = null;
        self.x_a = null;
        self.x_b = null;
        self.q_buf = null;
        self.k_buf = null;
        self.v_buf = null;
        self.mlp_buf = null;
        self.ad1_buf = null;
        self.ad2_buf = null;
        self.perm_buf = null;
        self.inv_perm_buf = null;
        self.seg_bounds_buf = null;
        self.cos_buf = null;
        self.sin_buf = null;
        self.cap_patches = 0;
    }

    pub fn deinit(self: *VisionTower) void {
        self.freeScratch();
        self.pipes.deinit();
        self.weights.deinit(self.gpa);
    }

    fn ensureScratch(self: *VisionTower, n_patches: u32) !void {
        if (n_patches <= self.cap_patches) return;
        self.freeScratch();
        const cap: u32 = @max(n_patches, 1024);
        const cap_tok: usize = @max(@as(usize, 1), @as(usize, cap) / 4);
        const D: usize = self.cfg.hidden_size;
        const F: usize = self.cfg.intermediate_size;
        const K_p: usize = self.cfg.patchInputDim();
        const half_d: usize = self.cfg.headDim() / 2;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

        errdefer self.freeScratch();
        self.pixels_buf = try self.dev.buffer(@as(usize, cap) * K_p * @sizeOf(f32), opts);
        self.x_a = try self.dev.buffer(@as(usize, cap) * D * 2, opts);
        self.x_b = try self.dev.buffer(@as(usize, cap) * D * 2, opts);
        self.q_buf = try self.dev.buffer(@as(usize, cap) * D * 2, opts);
        self.k_buf = try self.dev.buffer(@as(usize, cap) * D * 2, opts);
        self.v_buf = try self.dev.buffer(@as(usize, cap) * D * 2, opts);
        self.mlp_buf = try self.dev.buffer(@as(usize, cap) * F * 2, opts);
        self.ad1_buf = try self.dev.buffer(cap_tok * @as(usize, self.cfg.projector_hidden_size) * 2, opts);
        self.ad2_buf = try self.dev.buffer(cap_tok * @as(usize, self.cfg.projector_hidden_size) * 2, opts);
        self.perm_buf = try self.dev.buffer(@as(usize, cap) * @sizeOf(u32), opts);
        self.inv_perm_buf = try self.dev.buffer(@as(usize, cap) * @sizeOf(u32), opts);
        self.seg_bounds_buf = try self.dev.buffer(@as(usize, cap) * 2 * @sizeOf(u32), opts);
        self.cos_buf = try self.dev.buffer(@as(usize, cap) * half_d * @sizeOf(f32), opts);
        self.sin_buf = try self.dev.buffer(@as(usize, cap) * half_d * @sizeOf(f32), opts);
        self.cap_patches = cap;
    }

    fn dispatch2d(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, x: u32, y: u32) void {
        e.setPipeline(pipe);
        e.dispatchThreads(mtl.Size.of(x, y, 1), mtl.Size.of(32, 8, 1));
    }

    /// Encodes one image (`pool_factor = 1`) or one video temporal group (`pool_factor = 2`) into
    /// `dst` (`bf16[out_tokens, text_hidden_size]`), returning `out_tokens`.
    pub fn encode(
        self: *VisionTower,
        queue: mtl.Queue,
        kernels: *const Kernels,
        pixels: []const f32,
        gh: u32,
        gw: u32,
        pool_factor: u32,
        dst: Ref,
    ) !u32 {
        if (gh == 0 or gw == 0 or (pool_factor != 1 and pool_factor != 2)) return error.InvalidVisionGrid;
        const denom = self.cfg.merge_size * pool_factor;
        if (gh % denom != 0 or gw % denom != 0) return error.InvalidVisionGrid;

        const n_patches: u32 = gh * gw;
        const K_p = self.cfg.patchInputDim();
        if (pixels.len != @as(usize, n_patches) * @as(usize, K_p)) return error.InvalidVisionPixels;

        try self.ensureScratch(n_patches);

        // 1. Upload patch pixels.
        @memcpy(self.pixels_buf.?.slice(f32, pixels.len), pixels);

        // 2. Build 32x32 sparse window permutation, inverse permutation, and per-row window bounds.
        const perm = self.perm_buf.?.slice(u32, n_patches);
        const inv_perm = self.inv_perm_buf.?.slice(u32, n_patches);
        const bounds = self.seg_bounds_buf.?.slice([2]u32, n_patches);
        const win_h = self.cfg.pos_emb_height; // 32
        const win_w = self.cfg.pos_emb_width; // 32

        var idx: u32 = 0;
        var wr: u32 = 0;
        while (wr < gh) : (wr += win_h) {
            const r_end = @min(wr + win_h, gh);
            var wc: u32 = 0;
            while (wc < gw) : (wc += win_w) {
                const c_end = @min(wc + win_w, gw);
                const seg_start = idx;
                for (wr..r_end) |r| {
                    for (wc..c_end) |c| {
                        const orig: u32 = @intCast(r * gw + c);
                        perm[idx] = orig;
                        inv_perm[orig] = idx;
                        idx += 1;
                    }
                }
                const seg_end = idx;
                for (seg_start..seg_end) |k| {
                    bounds[k] = .{ seg_start, seg_end };
                }
            }
        }

        // 3. Build 2D RoPE cos/sin tables in window-permuted order:
        //    1-indexed (w+1, h+1) -> concat(outer(w+1, inv_freq), outer(h+1, inv_freq)) -> 48 freqs.
        const half_d: usize = self.cfg.headDim() / 2; // 48
        const quarter_d: usize = half_d / 2; // 24
        var inv_freq: [24]f64 = undefined;
        const theta: f64 = @floatCast(self.cfg.rope_theta);
        for (0..quarter_d) |j| {
            const exp = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half_d));
            inv_freq[j] = 1.0 / std.math.pow(f64, theta, exp);
        }
        const cos_dst = self.cos_buf.?.slice(f32, @as(usize, n_patches) * half_d);
        const sin_dst = self.sin_buf.?.slice(f32, @as(usize, n_patches) * half_d);
        for (0..n_patches) |p| {
            const orig = perm[p];
            const h_id: f64 = @floatFromInt((orig / gw) + 1);
            const w_id: f64 = @floatFromInt((orig % gw) + 1);
            const base = p * half_d;
            for (0..quarter_d) |j| {
                const aw = w_id * inv_freq[j];
                cos_dst[base + j] = @floatCast(@cos(aw));
                sin_dst[base + j] = @floatCast(@sin(aw));
                const ah = h_id * inv_freq[j];
                cos_dst[base + quarter_d + j] = @floatCast(@cos(ah));
                sin_dst[base + quarter_d + j] = @floatCast(@sin(ah));
            }
        }

        // 4. Encode entire 50-layer ViT + pooling + pixel shuffle + adapter + projection + RMSNorm in one command buffer.
        const D = self.cfg.hidden_size;
        const F = self.cfg.intermediate_size;
        const P = self.cfg.projector_hidden_size;
        const H_txt = self.cfg.text_hidden_size;

        const r_xa = Ref{ .buf = self.x_a.? };
        const r_xb = Ref{ .buf = self.x_b.? };
        const r_q = Ref{ .buf = self.q_buf.? };
        const r_k = Ref{ .buf = self.k_buf.? };
        const r_v = Ref{ .buf = self.v_buf.? };
        const r_mlp = Ref{ .buf = self.mlp_buf.? };
        const r_ad1 = Ref{ .buf = self.ad1_buf.? };
        const r_ad2 = Ref{ .buf = self.ad2_buf.? };

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const e = cb.compute(.serial);

        // Patch embedding + bilinear interpolated 2D pos embedding -> x_a.
        e.setPipeline(self.pipes.patch_embed);
        e.setBuffer(self.pixels_buf.?, 0, 0);
        e.setBuffer(self.weights.patch_w.buf, self.weights.patch_w.off, 1);
        e.setBuffer(self.weights.pos_emb.buf, self.weights.pos_emb.off, 2);
        e.setBuffer(r_xa.buf, r_xa.off, 3);
        e.setValue(VisPatchArgs{
            .N = n_patches,
            .K = K_p,
            .D = D,
            .gh = gh,
            .gw = gw,
            .pos_h = self.cfg.pos_emb_height,
            .pos_w = self.cfg.pos_emb_width,
            .use_ij = if (self.cfg.use_ij_pos_encoding) 1 else 0,
        }, 4);
        e.dispatchGroups(mtl.Size.of(ceilDiv(D, 4), n_patches, 1), mtl.Size.of(128, 1, 1));

        // ln_pre: x_a -> x_b.
        self.layerNorm(e, r_xa, self.weights.ln_pre_w, self.weights.ln_pre_b, r_xb, n_patches, D);

        // Permute into window order: x_b -> x_a.
        e.setPipeline(self.pipes.permute);
        e.setBuffer(r_xb.buf, r_xb.off, 0);
        e.setBuffer(r_xa.buf, r_xa.off, 1);
        e.setBuffer(self.perm_buf.?, 0, 2);
        e.setValue(VisElemArgs{ .rows = n_patches, .D = D }, 3);
        e.dispatchThreads(mtl.Size.of(D / 4, n_patches, 1), mtl.Size.of(32, 8, 1));

        // 50 ViT blocks.
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.headDim())));
        for (self.weights.layers, 0..) |lw, li| {
            // norm1: x_a -> x_b.
            self.layerNorm(e, r_xa, lw.norm1_w, lw.norm1_b, r_xb, n_patches, D);

            // Q, K, V projections + bias.
            const d_qkv: kernels_mod.DenseArgs = .{ .K = D, .N = D, .rows = n_patches, .x_stride = D, .y_stride = D };
            kernels.dense(e, r_xb, lw.q_w, r_q, false, d_qkv);
            self.addBias(e, r_q, lw.q_b, n_patches, D);
            kernels.dense(e, r_xb, lw.k_w, r_k, false, d_qkv);
            self.addBias(e, r_k, lw.k_b, n_patches, D);
            kernels.dense(e, r_xb, lw.v_w, r_v, false, d_qkv);
            self.addBias(e, r_v, lw.v_b, n_patches, D);

            // 2D RoPE on Q and K.
            e.setPipeline(self.pipes.rope2d);
            e.setBuffer(r_q.buf, r_q.off, 0);
            e.setBuffer(r_k.buf, r_k.off, 1);
            e.setBuffer(self.cos_buf.?, 0, 2);
            e.setBuffer(self.sin_buf.?, 0, 3);
            e.setValue(VisRopeArgs{
                .rows = n_patches,
                .n_heads = self.cfg.num_attention_heads,
                .head_dim = self.cfg.headDim(),
                .half_dim = @intCast(half_d),
            }, 4);
            e.dispatchThreads(mtl.Size.of(self.cfg.num_attention_heads * @as(u32, @intCast(half_d)), n_patches, 1), mtl.Size.of(32, 8, 1));

            // Bidirectional window/full attention: Q, K, V -> x_b.
            e.setPipeline(self.pipes.attn);
            e.setBuffer(r_q.buf, r_q.off, 0);
            e.setBuffer(r_k.buf, r_k.off, 1);
            e.setBuffer(r_v.buf, r_v.off, 2);
            e.setBuffer(r_xb.buf, r_xb.off, 3);
            e.setBuffer(self.seg_bounds_buf.?, 0, 4);
            e.setValue(VisAttnArgs{
                .rows = n_patches,
                .n_heads = self.cfg.num_attention_heads,
                .head_dim = self.cfg.headDim(),
                .full_attn = if (self.cfg.is_full_layer[li]) 1 else 0,
                .sm_scale = sm_scale,
            }, 5);
            e.dispatchGroups(mtl.Size.of(self.cfg.num_attention_heads, ceilDiv(n_patches, 4), 1), mtl.Size.of(128, 1, 1));

            // Output projection + bias + residual add into x_a.
            kernels.dense(e, r_xb, lw.proj_w, r_q, false, d_qkv);
            self.biasResAdd(e, r_xa, r_q, lw.proj_b, n_patches, D);

            // norm2: x_a -> x_b.
            self.layerNorm(e, r_xa, lw.norm2_w, lw.norm2_b, r_xb, n_patches, D);

            // MLP: fc1 + bias + erf GELU -> mlp_buf, fc2 + bias + residual add into x_a.
            kernels.dense(e, r_xb, lw.fc1_w, r_mlp, false, .{ .K = D, .N = F, .rows = n_patches, .x_stride = D, .y_stride = F });
            self.biasGelu(e, r_mlp, lw.fc1_b, n_patches, F);
            kernels.dense(e, r_mlp, lw.fc2_w, r_q, false, .{ .K = F, .N = D, .rows = n_patches, .x_stride = F, .y_stride = D });
            self.biasResAdd(e, r_xa, r_q, lw.fc2_b, n_patches, D);
        }

        // Unpermute back to raster (gh, gw): x_a -> x_b.
        e.setPipeline(self.pipes.permute);
        e.setBuffer(r_xa.buf, r_xa.off, 0);
        e.setBuffer(r_xb.buf, r_xb.off, 1);
        e.setBuffer(self.inv_perm_buf.?, 0, 2);
        e.setValue(VisElemArgs{ .rows = n_patches, .D = D }, 3);
        e.dispatchThreads(mtl.Size.of(D / 4, n_patches, 1), mtl.Size.of(32, 8, 1));

        // ln_post: x_b -> x_a.
        self.layerNorm(e, r_xb, self.weights.ln_post_w, self.weights.ln_post_b, r_xa, n_patches, D);

        // Optional video 2x2 spatial average pooling: x_a -> x_b.
        var cur_ref = r_xa;
        var cur_gh = gh;
        var cur_gw = gw;
        if (pool_factor == 2) {
            const oh = gh / 2;
            const ow = gw / 2;
            e.setBuffer(r_xa.buf, r_xa.off, 0);
            e.setBuffer(r_xb.buf, r_xb.off, 1);
            e.setValue(VisGridArgs{ .gh = gh, .gw = gw, .D = D }, 2);
            dispatch2d(e, self.pipes.video_pool, D, oh * ow);
            cur_ref = r_xb;
            cur_gh = oh;
            cur_gw = ow;
        }

        // 2x2 channel-major pixel shuffle -> mlp_buf [out_tokens, 6144].
        const out_tokens: u32 = (cur_gh / 2) * (cur_gw / 2);
        e.setBuffer(cur_ref.buf, cur_ref.off, 0);
        e.setBuffer(r_mlp.buf, r_mlp.off, 1);
        e.setValue(VisGridArgs{ .gh = cur_gh, .gw = cur_gw, .D = D }, 2);
        dispatch2d(e, self.pipes.pixel_shuffle, D, out_tokens);

        // vision_adapter.fc1 [6144 -> 4096] + exact GELU.
        kernels.dense(e, r_mlp, self.weights.adapter_fc1_w, r_ad1, false, .{
            .K = self.cfg.out_hidden_size,
            .N = P,
            .rows = out_tokens,
            .x_stride = self.cfg.out_hidden_size,
            .y_stride = P,
        });
        e.setBuffer(r_ad1.buf, r_ad1.off, 0);
        e.setValue(VisElemArgs{ .rows = out_tokens, .D = P }, 1);
        dispatch2d(e, self.pipes.gelu, P, out_tokens);

        // vision_adapter.fc2 [4096 -> 4096] + exact GELU.
        kernels.dense(e, r_ad1, self.weights.adapter_fc2_w, r_ad2, false, .{
            .K = P,
            .N = P,
            .rows = out_tokens,
            .x_stride = P,
            .y_stride = P,
        });
        e.setBuffer(r_ad2.buf, r_ad2.off, 0);
        e.setValue(VisElemArgs{ .rows = out_tokens, .D = P }, 1);
        dispatch2d(e, self.pipes.gelu, P, out_tokens);

        // vision_projection [4096 -> 6656] -> mlp_buf.
        kernels.dense(e, r_ad2, self.weights.proj_w, r_mlp, false, .{
            .K = P,
            .N = H_txt,
            .rows = out_tokens,
            .x_stride = P,
            .y_stride = H_txt,
        });

        // perception_emb_norm (weightless RMSNorm eps=1e-5) -> dst [out_tokens, 6656].
        e.setPipeline(self.pipes.rms_norm_weightless);
        e.setBuffer(r_mlp.buf, r_mlp.off, 0);
        e.setBuffer(dst.buf, dst.off, 1);
        e.setValue(VisNormArgs{ .rows = out_tokens, .D = H_txt, .eps = self.cfg.perception_norm_eps }, 2);
        e.dispatchGroups(mtl.Size.of(out_tokens, 1, 1), mtl.Size.of(256, 1, 1));

        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.MuseGlimmerVisionGpuFailed;
        return out_tokens;
    }

    fn layerNorm(self: *const VisionTower, e: mtl.ComputeEncoder, x: Ref, w: Ref, b: Ref, y: Ref, rows: u32, D: u32) void {
        e.setPipeline(self.pipes.layer_norm);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(b.buf, b.off, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(VisNormArgs{ .rows = rows, .D = D, .eps = self.cfg.layer_norm_eps }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    fn addBias(self: *const VisionTower, e: mtl.ComputeEncoder, y: Ref, b: Ref, rows: u32, D: u32) void {
        e.setBuffer(y.buf, y.off, 0);
        e.setBuffer(b.buf, b.off, 1);
        e.setValue(VisElemArgs{ .rows = rows, .D = D }, 2);
        dispatch2d(e, self.pipes.add_bias, D, rows);
    }

    fn biasGelu(self: *const VisionTower, e: mtl.ComputeEncoder, y: Ref, b: Ref, rows: u32, D: u32) void {
        e.setBuffer(y.buf, y.off, 0);
        e.setBuffer(b.buf, b.off, 1);
        e.setValue(VisElemArgs{ .rows = rows, .D = D }, 2);
        dispatch2d(e, self.pipes.bias_gelu, D, rows);
    }

    fn biasResAdd(self: *const VisionTower, e: mtl.ComputeEncoder, res: Ref, upd: Ref, b: Ref, rows: u32, D: u32) void {
        e.setBuffer(res.buf, res.off, 0);
        e.setBuffer(upd.buf, upd.off, 1);
        e.setBuffer(b.buf, b.off, 2);
        e.setValue(VisElemArgs{ .rows = rows, .D = D }, 3);
        dispatch2d(e, self.pipes.bias_res_add, D, rows);
    }
};
