//! Host-resident, layer-streamed 50-layer CUDA ViT vision tower and projector (0 permanent VRAM).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const vcfg = @import("vision_config.zig");
const media = @import("media.zig");
const linear = @import("cuda_linear.zig");
const vk = @import("cuda_vision_kernels.zig");

pub const VisionConfig = vcfg.VisionConfig;
pub const PreparedImage = media.PreparedImage;
pub const Limits = struct { image_tokens: u32 = 4096, max_images: u32 = 16 };
pub const VisSpan = struct { pos: u32, count: u32, src_row: u32 };
pub const VisOverride = struct { rows_ptr: u64, spans: []const VisSpan };

/// Per-lane encoded vision tokens held on device during multimodal prefill and freed on completion/drop.
pub const SlotVision = struct {
    buf: ?cuda.DeviceBuffer = null,
    spans: []VisSpan = &.{},
    encoded: bool = false,

    pub fn deinit(sv: *SlotVision, gpa: std.mem.Allocator) void {
        if (sv.buf) |*b| b.free();
        if (sv.spans.len > 0) gpa.free(sv.spans);
        sv.* = .{};
    }

    pub fn override(sv: *const SlotVision) ?VisOverride {
        const b = sv.buf orelse return null;
        if (sv.spans.len == 0) return null;
        return .{ .rows_ptr = b.ptr, .spans = sv.spans };
    }

    pub fn encodeForStream(
        sv: *SlotVision,
        gpa: std.mem.Allocator,
        vt: *Vision,
        s: cuda.Stream,
        lin: *linear.LinearRunner,
        images: []const lanes.stream.Image,
        prompt_len: usize,
        from_pos: u32,
    ) !void {
        if (sv.encoded or images.len == 0) return;
        var total_tokens: u32 = 0;
        var uncached: usize = 0;
        for (images) |img| {
            if (@as(usize, img.at) + img.tokens > prompt_len) return error.InvalidVisionGrid;
            if (img.at + img.tokens <= from_pos) continue;
            total_tokens = std.math.add(u32, total_tokens, img.tokens) catch return error.InvalidVisionGrid;
            uncached += 1;
        }
        if (total_tokens == 0) {
            sv.encoded = true;
            return;
        }
        const H: usize = vt.cfg.text_hidden_size;
        var buf = try cuda.DeviceBuffer.alloc(vt.d, @as(usize, total_tokens) * H * 2);
        errdefer buf.free();
        const spans = try gpa.alloc(VisSpan, uncached);
        errdefer gpa.free(spans);

        var row_cursor: u32 = 0;
        var sp_i: usize = 0;
        for (images) |img| {
            if (img.at + img.tokens <= from_pos) continue;
            const n_patches = img.gh * img.gw;
            const pool_factor: u32 = if (img.tokens * 4 == n_patches)
                1
            else if (img.tokens * 16 == n_patches)
                2
            else
                return error.InvalidVisionGrid;
            const dst_ptr = buf.ptr + @as(u64, row_cursor) * @as(u64, H) * 2;
            const got = try vt.encode(s, lin, img.pixels, img.gh, img.gw, pool_factor, dst_ptr);
            if (got != img.tokens) return error.InvalidVisionGrid;
            spans[sp_i] = .{ .pos = img.at, .count = img.tokens, .src_row = row_cursor };
            sp_i += 1;
            row_cursor += img.tokens;
        }
        sv.buf = buf;
        sv.spans = spans;
        sv.encoded = true;
    }
};

/// Overwrite FP32 residual rows corresponding to any vision spans overlapping `chains`.
pub fn applyOverrides(
    ops: *const vk.VisionOps,
    s: cuda.Stream,
    vis: VisOverride,
    chains: anytype,
    residual: u64,
    hidden: u32,
) !void {
    var row_off: u64 = 0;
    for (chains) |c| {
        const c_start: u64 = c.p0;
        const c_end: u64 = c.p0 + @as(u64, c.tokens.len);
        for (vis.spans) |sp| {
            const sp_start: u64 = sp.pos;
            const sp_end: u64 = sp_start + @as(u64, sp.count);
            const lo = @max(c_start, sp_start);
            const hi = @min(c_end, sp_end);
            if (lo < hi) {
                try ops.launchEmbedOverrideF32(
                    s,
                    vis.rows_ptr,
                    residual,
                    @intCast(hi - lo),
                    hidden,
                    @intCast(sp.src_row + (lo - sp_start)),
                    @intCast(row_off + (lo - c_start)),
                );
            }
        }
        row_off += c.tokens.len;
    }
}

const HostLayer = struct {
    norm1_w: []const u8,
    norm1_b: []const u8,
    q_w: []const u8,
    q_b: []const u8,
    k_w: []const u8,
    k_b: []const u8,
    v_w: []const u8,
    v_b: []const u8,
    proj_w: []const u8,
    proj_b: []const u8,
    norm2_w: []const u8,
    norm2_b: []const u8,
    fc1_w: []const u8,
    fc1_b: []const u8,
    fc2_w: []const u8,
    fc2_b: []const u8,
};

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn expectBf16(ck: *core.Checkpoint, name: []const u8, shape: []const usize) ![]const u8 {
    const t = try ck.expect(name, .bf16, shape);
    return t.bytes;
}

const SlabWriter = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    base: u64,
    cap: usize,
    off: usize = 0,

    fn reset(w: *SlabWriter) void {
        w.off = 0;
    }

    fn put(w: *SlabWriter, bytes: []const u8) !u64 {
        const at = alignUp(w.off, 256);
        if (at + bytes.len > w.cap) return error.OutOfMemory;
        const ptr = w.base + @as(u64, at);
        try w.d.check(w.d.api.cuMemcpyHtoDAsync_v2(ptr, bytes.ptr, bytes.len, w.s.handle), "cuMemcpyHtoDAsync");
        w.off = at + bytes.len;
        return ptr;
    }
};

pub const Vision = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    cfg: VisionConfig,
    ops: vk.VisionOps,
    ck: core.Checkpoint,
    marks: struct { open: u32, image: u32, close: u32 },
    mark_ids: [3]u32,
    limits: Limits,
    patch_w: []const u8,
    pos_emb: []const u8,
    ln_pre_w: []const u8,
    ln_pre_b: []const u8,
    ln_post_w: []const u8,
    ln_post_b: []const u8,
    adapter_fc1_w: []const u8,
    adapter_fc2_w: []const u8,
    proj_w: []const u8,
    layers: []HostLayer,
    slab_bytes: usize,

    pub fn validateConfig(cfg: *const VisionConfig) !void {
        if (cfg.pos_emb_height == 0 or cfg.pos_emb_width == 0) return error.InvalidVisionGrid;
        if (cfg.hidden_size == 0 or cfg.intermediate_size == 0 or cfg.num_attention_heads == 0 or
            cfg.num_hidden_layers == 0 or cfg.num_hidden_layers > vcfg.max_vision_layers or
            cfg.patch_size == 0 or cfg.patch_temporal == 0 or
            cfg.projector_hidden_size == 0 or cfg.text_hidden_size == 0) return error.InvalidVisionGrid;
        if (cfg.merge_size != 2) return error.InvalidVisionGrid;
        const expected_out = std.math.mul(u32, cfg.hidden_size, 4) catch return error.InvalidVisionGrid;
        if (cfg.out_hidden_size != expected_out) return error.InvalidVisionGrid;
        if (cfg.hidden_size % cfg.num_attention_heads != 0 or cfg.headDim() != 96) return error.UnsupportedVisionHeadDim;
    }

    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, limits: Limits) !*Vision {
        const cfg = (try VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.NoVisionTower;
        try validateConfig(&cfg);
        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        errdefer ck.close();
        var ops = try vk.VisionOps.load(d);
        errdefer ops.unload();

        const D: usize = cfg.hidden_size;
        const F: usize = cfg.intermediate_size;
        const P: usize = cfg.projector_hidden_size;
        const O: usize = cfg.out_hidden_size;
        const H_txt: usize = cfg.text_hidden_size;
        const K_patch: usize = cfg.patchInputDim();
        const n_pos: usize = @as(usize, cfg.pos_emb_height) * cfg.pos_emb_width;

        const patch_w = try expectBf16(&ck, "model.vision_tower.patch_embedder.patch_embedding.weight", &.{ D, K_patch });
        const pos_emb = try expectBf16(&ck, "model.vision_tower.patch_embedder.position_embedding_table.weight", &.{ n_pos, D });
        const ln_pre_w = try expectBf16(&ck, "model.vision_tower.ln_pre.weight", &.{D});
        const ln_pre_b = try expectBf16(&ck, "model.vision_tower.ln_pre.bias", &.{D});
        const ln_post_w = try expectBf16(&ck, "model.vision_tower.ln_post.weight", &.{D});
        const ln_post_b = try expectBf16(&ck, "model.vision_tower.ln_post.bias", &.{D});
        const adapter_fc1_w = try expectBf16(&ck, "model.vision_adapter.fc1.weight", &.{ P, O });
        const adapter_fc2_w = try expectBf16(&ck, "model.vision_adapter.fc2.weight", &.{ P, P });
        const proj_w = try expectBf16(&ck, "model.vision_projection.weight", &.{ H_txt, P });

        const layers = try gpa.alloc(HostLayer, cfg.num_hidden_layers);
        errdefer gpa.free(layers);
        var nb: [192]u8 = undefined;
        var max_layer_bytes: usize = 0;
        for (layers, 0..) |*l, i| {
            const p = try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}", .{i});
            var tb: [224]u8 = undefined;
            l.* = .{
                .norm1_w = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.norm1.weight", .{p}), &.{D}),
                .norm1_b = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.norm1.bias", .{p}), &.{D}),
                .q_w = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.attn.q_proj.weight", .{p}), &.{ D, D }),
                .q_b = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.attn.q_proj.bias", .{p}), &.{D}),
                .k_w = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.attn.k_proj.weight", .{p}), &.{ D, D }),
                .k_b = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.attn.k_proj.bias", .{p}), &.{D}),
                .v_w = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.attn.v_proj.weight", .{p}), &.{ D, D }),
                .v_b = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.attn.v_proj.bias", .{p}), &.{D}),
                .proj_w = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.attn.proj.weight", .{p}), &.{ D, D }),
                .proj_b = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.attn.proj.bias", .{p}), &.{D}),
                .norm2_w = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.norm2.weight", .{p}), &.{D}),
                .norm2_b = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.norm2.bias", .{p}), &.{D}),
                .fc1_w = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.mlp.fc1.weight", .{p}), &.{ F, D }),
                .fc1_b = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.mlp.fc1.bias", .{p}), &.{F}),
                .fc2_w = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.mlp.fc2.weight", .{p}), &.{ D, F }),
                .fc2_b = try expectBf16(&ck, try std.fmt.bufPrint(&tb, "{s}.mlp.fc2.bias", .{p}), &.{D}),
            };
            var lb: usize = 0;
            for ([_][]const u8{
                l.norm1_w, l.norm1_b, l.q_w,     l.q_b,     l.k_w,   l.k_b,   l.v_w,   l.v_b,
                l.proj_w,  l.proj_b,  l.norm2_w, l.norm2_b, l.fc1_w, l.fc1_b, l.fc2_w, l.fc2_b,
            }) |sl| lb = alignUp(lb, 256) + sl.len;
            max_layer_bytes = @max(max_layer_bytes, lb);
        }

        const stem_bytes = alignUp(patch_w.len, 256) + alignUp(pos_emb.len, 256) + alignUp(ln_pre_w.len, 256) + alignUp(ln_pre_b.len, 256) + 1024;
        const tail_bytes = @max(@max(adapter_fc1_w.len, adapter_fc2_w.len), proj_w.len) + 1024;
        const slab_bytes = alignUp(@max(@max(max_layer_bytes, stem_bytes), tail_bytes), 4096);

        const v = try gpa.create(Vision);
        v.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .cfg = cfg,
            .ops = ops,
            .ck = ck,
            .marks = .{ .open = 200080, .image = cfg.image_token_id, .close = 200081 },
            .mark_ids = .{ 200080, cfg.image_token_id, 200081 },
            .limits = .{
                .image_tokens = @min(limits.image_tokens, cfg.max_image_tokens),
                .max_images = limits.max_images,
            },
            .patch_w = patch_w,
            .pos_emb = pos_emb,
            .ln_pre_w = ln_pre_w,
            .ln_pre_b = ln_pre_b,
            .ln_post_w = ln_post_w,
            .ln_post_b = ln_post_b,
            .adapter_fc1_w = adapter_fc1_w,
            .adapter_fc2_w = adapter_fc2_w,
            .proj_w = proj_w,
            .layers = layers,
            .slab_bytes = slab_bytes,
        };
        return v;
    }

    pub fn deinit(v: *Vision) void {
        const gpa = v.gpa;
        gpa.free(v.layers);
        v.ops.unload();
        v.ck.close();
        gpa.destroy(v);
    }

    pub fn prepare(v: *const Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !PreparedImage {
        return media.prepareImage(v.io, a, &v.cfg, bytes, @min(max_tokens, v.limits.image_tokens));
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.NoVisionTower => "Muse-Glimmer-1.5-30B: checkpoint has no vision_config; serve without --vision",
            error.UnsupportedVisionHeadDim => "Muse-Glimmer-1.5-30B: unsupported vision head dimension (expected 96)",
            error.InvalidVisionGrid, error.InvalidVisionPixels => "Muse-Glimmer-1.5-30B: image grid or pixel buffer does not match vision geometry",
            error.ImageTooSmall => "image is too small for Muse-Glimmer-1.5 vision preprocessing",
            else => null,
        };
    }

    /// Encode one image (pool_factor=1) or video group (pool_factor=2) into dst_ptr ([out_tokens, 6656] BF16).
    pub fn encode(
        v: *Vision,
        s: cuda.Stream,
        lin: *linear.LinearRunner,
        pixels: []const f32,
        gh: u32,
        gw: u32,
        pool_factor: u32,
        dst_ptr: u64,
    ) !u32 {
        if (gh == 0 or gw == 0 or (pool_factor != 1 and pool_factor != 2)) return error.InvalidVisionGrid;
        try validateConfig(&v.cfg);
        const denom = v.cfg.merge_size * pool_factor;
        if (gh % denom != 0 or gw % denom != 0) return error.InvalidVisionGrid;
        if (lin.dtype != .bf16) return error.UnsupportedDtype;

        const n_patches: u32 = gh * gw;
        const K_p = v.cfg.patchInputDim();
        if (pixels.len != @as(usize, n_patches) * @as(usize, K_p)) return error.InvalidVisionPixels;

        const D: usize = v.cfg.hidden_size;
        const F: usize = v.cfg.intermediate_size;
        const P: usize = v.cfg.projector_hidden_size;
        const H_txt: usize = v.cfg.text_hidden_size;
        const half_d: usize = v.cfg.headDim() / 2;
        const quarter_d: usize = half_d / 2;
        const n_us: usize = n_patches;
        const cap_tok: usize = @max(@as(usize, 1), n_us / 4);

        // Host metadata: 32x32 sparse window permutation + 2D RoPE cos/sin tables.
        const perm = try v.gpa.alloc(u32, n_us);
        defer v.gpa.free(perm);
        const inv_perm = try v.gpa.alloc(u32, n_us);
        defer v.gpa.free(inv_perm);
        const bounds = try v.gpa.alloc([2]u32, n_us);
        defer v.gpa.free(bounds);
        const cos_tbl = try v.gpa.alloc(f32, n_us * half_d);
        defer v.gpa.free(cos_tbl);
        const sin_tbl = try v.gpa.alloc(f32, n_us * half_d);
        defer v.gpa.free(sin_tbl);

        buildWindowAndRope(&v.cfg, gh, gw, perm, inv_perm, bounds, cos_tbl, sin_tbl, half_d, quarter_d);

        // Transient GPU buffers; synchronize before freeing on any exit path.
        var pixels_dev = try cuda.DeviceBuffer.alloc(v.d, pixels.len * @sizeOf(f32));
        defer pixels_dev.free();
        var x_a = try cuda.DeviceBuffer.alloc(v.d, n_us * D * 2);
        defer x_a.free();
        var x_b = try cuda.DeviceBuffer.alloc(v.d, n_us * D * 2);
        defer x_b.free();
        var q_dev = try cuda.DeviceBuffer.alloc(v.d, n_us * D * 2);
        defer q_dev.free();
        var k_dev = try cuda.DeviceBuffer.alloc(v.d, n_us * D * 2);
        defer k_dev.free();
        var v_dev = try cuda.DeviceBuffer.alloc(v.d, n_us * D * 2);
        defer v_dev.free();
        var mlp_dev = try cuda.DeviceBuffer.alloc(v.d, @max(n_us * F * 2, cap_tok * @max(v.cfg.out_hidden_size, H_txt) * 2));
        defer mlp_dev.free();
        var ad1_dev = try cuda.DeviceBuffer.alloc(v.d, cap_tok * P * 2);
        defer ad1_dev.free();
        var ad2_dev = try cuda.DeviceBuffer.alloc(v.d, cap_tok * P * 2);
        defer ad2_dev.free();
        var perm_dev = try cuda.DeviceBuffer.alloc(v.d, n_us * @sizeOf(u32));
        defer perm_dev.free();
        var inv_perm_dev = try cuda.DeviceBuffer.alloc(v.d, n_us * @sizeOf(u32));
        defer inv_perm_dev.free();
        var seg_dev = try cuda.DeviceBuffer.alloc(v.d, n_us * 2 * @sizeOf(u32));
        defer seg_dev.free();
        var cos_dev = try cuda.DeviceBuffer.alloc(v.d, cos_tbl.len * @sizeOf(f32));
        defer cos_dev.free();
        var sin_dev = try cuda.DeviceBuffer.alloc(v.d, sin_tbl.len * @sizeOf(f32));
        defer sin_dev.free();
        var slab_dev = try cuda.DeviceBuffer.alloc(v.d, v.slab_bytes);
        defer slab_dev.free();
        // LIFO: synchronize stream BEFORE freeing any transient buffer above.
        defer s.synchronize() catch {};

        try uploadAsync(v.d, s, pixels_dev.ptr, std.mem.sliceAsBytes(pixels));
        try uploadAsync(v.d, s, perm_dev.ptr, std.mem.sliceAsBytes(perm));
        try uploadAsync(v.d, s, inv_perm_dev.ptr, std.mem.sliceAsBytes(inv_perm));
        try uploadAsync(v.d, s, seg_dev.ptr, std.mem.sliceAsBytes(bounds));
        try uploadAsync(v.d, s, cos_dev.ptr, std.mem.sliceAsBytes(cos_tbl));
        try uploadAsync(v.d, s, sin_dev.ptr, std.mem.sliceAsBytes(sin_tbl));

        var slab: SlabWriter = .{ .d = v.d, .s = s, .base = slab_dev.ptr, .cap = v.slab_bytes };
        const D_u32: u32 = @intCast(D);
        const F_u32: u32 = @intCast(F);
        const P_u32: u32 = @intCast(P);
        const H_u32: u32 = @intCast(H_txt);

        // Stem: patch_embed + pos_emb -> ln_pre -> window permute.
        slab.reset();
        const pw_p = try slab.put(v.patch_w);
        const pe_p = try slab.put(v.pos_emb);
        const ln_pre_w = try slab.put(v.ln_pre_w);
        const ln_pre_b = try slab.put(v.ln_pre_b);
        try v.ops.launchPatchEmbed(s, pixels_dev.ptr, pw_p, pe_p, x_a.ptr, n_patches, K_p, D_u32, gh, gw, v.cfg.pos_emb_height, v.cfg.pos_emb_width, v.cfg.use_ij_pos_encoding);
        try v.ops.launchLayerNorm(s, x_a.ptr, ln_pre_w, ln_pre_b, x_b.ptr, n_patches, D_u32, v.cfg.layer_norm_eps);
        try v.ops.launchPermute(s, x_b.ptr, x_a.ptr, perm_dev.ptr, n_patches, D_u32);

        // 50 ViT layers streamed 1 layer at a time through `slab_dev`.
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(v.cfg.headDim())));
        for (v.layers, 0..) |lw, li| {
            slab.reset();
            const n1_w = try slab.put(lw.norm1_w);
            const n1_b = try slab.put(lw.norm1_b);
            const q_w = try slab.put(lw.q_w);
            const q_b = try slab.put(lw.q_b);
            const k_w = try slab.put(lw.k_w);
            const k_b = try slab.put(lw.k_b);
            const v_w = try slab.put(lw.v_w);
            const v_b = try slab.put(lw.v_b);
            const pr_w = try slab.put(lw.proj_w);
            const pr_b = try slab.put(lw.proj_b);
            const n2_w = try slab.put(lw.norm2_w);
            const n2_b = try slab.put(lw.norm2_b);
            const f1_w = try slab.put(lw.fc1_w);
            const f1_b = try slab.put(lw.fc1_b);
            const f2_w = try slab.put(lw.fc2_w);
            const f2_b = try slab.put(lw.fc2_b);

            try v.ops.launchLayerNorm(s, x_a.ptr, n1_w, n1_b, x_b.ptr, n_patches, D_u32, v.cfg.layer_norm_eps);
            try lin.project(s, n_patches, x_b.ptr, q_w, q_dev.ptr, D_u32, D_u32, false);
            try v.ops.launchAddBias(s, q_dev.ptr, q_b, n_patches, D_u32);
            try lin.project(s, n_patches, x_b.ptr, k_w, k_dev.ptr, D_u32, D_u32, false);
            try v.ops.launchAddBias(s, k_dev.ptr, k_b, n_patches, D_u32);
            try lin.project(s, n_patches, x_b.ptr, v_w, v_dev.ptr, D_u32, D_u32, false);
            try v.ops.launchAddBias(s, v_dev.ptr, v_b, n_patches, D_u32);

            try v.ops.launchRope2d(s, q_dev.ptr, k_dev.ptr, cos_dev.ptr, sin_dev.ptr, n_patches, v.cfg.num_attention_heads, v.cfg.headDim(), @intCast(half_d));
            try v.ops.launchAttn(s, q_dev.ptr, k_dev.ptr, v_dev.ptr, x_b.ptr, seg_dev.ptr, n_patches, v.cfg.num_attention_heads, v.cfg.headDim(), v.cfg.is_full_layer[li], sm_scale);

            try lin.project(s, n_patches, x_b.ptr, pr_w, q_dev.ptr, D_u32, D_u32, false);
            try v.ops.launchBiasResAdd(s, x_a.ptr, q_dev.ptr, pr_b, n_patches, D_u32);

            try v.ops.launchLayerNorm(s, x_a.ptr, n2_w, n2_b, x_b.ptr, n_patches, D_u32, v.cfg.layer_norm_eps);
            try lin.project(s, n_patches, x_b.ptr, f1_w, mlp_dev.ptr, F_u32, D_u32, false);
            try v.ops.launchBiasGelu(s, mlp_dev.ptr, f1_b, n_patches, F_u32);
            try lin.project(s, n_patches, mlp_dev.ptr, f2_w, q_dev.ptr, D_u32, F_u32, false);
            try v.ops.launchBiasResAdd(s, x_a.ptr, q_dev.ptr, f2_b, n_patches, D_u32);
        }

        // Unpermute -> ln_post -> optional video pool -> 2x2 pixel shuffle.
        try v.ops.launchPermute(s, x_a.ptr, x_b.ptr, inv_perm_dev.ptr, n_patches, D_u32);
        slab.reset();
        const ln_post_w = try slab.put(v.ln_post_w);
        const ln_post_b = try slab.put(v.ln_post_b);
        try v.ops.launchLayerNorm(s, x_b.ptr, ln_post_w, ln_post_b, x_a.ptr, n_patches, D_u32, v.cfg.layer_norm_eps);

        var cur_ptr = x_a.ptr;
        var cur_gh = gh;
        var cur_gw = gw;
        if (pool_factor == 2) {
            try v.ops.launchVideoPool(s, x_a.ptr, x_b.ptr, gh, gw, D_u32);
            cur_ptr = x_b.ptr;
            cur_gh = gh / 2;
            cur_gw = gw / 2;
        }

        if (cur_gh < 2 or cur_gw < 2 or (cur_gh & 1) != 0 or (cur_gw & 1) != 0) return error.InvalidVisionGrid;
        const out_tokens: u32 = (cur_gh / 2) * (cur_gw / 2);
        try v.ops.launchPixelShuffle(s, cur_ptr, mlp_dev.ptr, cur_gh, cur_gw, D_u32);

        // Adapter fc1 -> GELU -> fc2 -> GELU -> vision_projection -> weightless RMSNorm -> dst_ptr.
        slab.reset();
        const af1_w = try slab.put(v.adapter_fc1_w);
        try lin.project(s, out_tokens, mlp_dev.ptr, af1_w, ad1_dev.ptr, P_u32, v.cfg.out_hidden_size, false);
        try v.ops.launchGelu(s, ad1_dev.ptr, out_tokens, P_u32);

        slab.reset();
        const af2_w = try slab.put(v.adapter_fc2_w);
        try lin.project(s, out_tokens, ad1_dev.ptr, af2_w, ad2_dev.ptr, P_u32, P_u32, false);
        try v.ops.launchGelu(s, ad2_dev.ptr, out_tokens, P_u32);

        slab.reset();
        const pj_w = try slab.put(v.proj_w);
        try lin.project(s, out_tokens, ad2_dev.ptr, pj_w, mlp_dev.ptr, H_u32, P_u32, false);
        try v.ops.launchRmsNormWeightless(s, mlp_dev.ptr, dst_ptr, out_tokens, H_u32, v.cfg.perception_norm_eps);

        try s.synchronize();
        return out_tokens;
    }
};

fn uploadAsync(d: *const cuda.Driver, s: cuda.Stream, dst: u64, bytes: []const u8) !void {
    if (bytes.len == 0) return;
    try d.check(d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, s.handle), "cuMemcpyHtoDAsync");
}

fn buildWindowAndRope(
    cfg: *const VisionConfig,
    gh: u32,
    gw: u32,
    perm: []u32,
    inv_perm: []u32,
    bounds: [][2]u32,
    cos_tbl: []f32,
    sin_tbl: []f32,
    half_d: usize,
    quarter_d: usize,
) void {
    const win_h = cfg.pos_emb_height;
    const win_w = cfg.pos_emb_width;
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
            for (seg_start..seg_end) |k| bounds[k] = .{ seg_start, seg_end };
        }
    }

    var inv_freq: [24]f64 = undefined;
    const theta: f64 = @floatCast(cfg.rope_theta);
    for (0..quarter_d) |j| {
        const exp = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half_d));
        inv_freq[j] = 1.0 / std.math.pow(f64, theta, exp);
    }
    for (0..perm.len) |p| {
        const orig = perm[p];
        const h_id: f64 = @floatFromInt((orig / gw) + 1);
        const w_id: f64 = @floatFromInt((orig % gw) + 1);
        const base = p * half_d;
        for (0..quarter_d) |j| {
            const aw = w_id * inv_freq[j];
            cos_tbl[base + j] = @floatCast(@cos(aw));
            sin_tbl[base + j] = @floatCast(@sin(aw));
            const ah = h_id * inv_freq[j];
            cos_tbl[base + quarter_d + j] = @floatCast(@cos(ah));
            sin_tbl[base + quarter_d + j] = @floatCast(@sin(ah));
        }
    }
}

test "Vision.validateConfig refuses zero dimensions, non-2 merge_size, and mismatched out_hidden_size" {
    var cfg: VisionConfig = .{};
    try Vision.validateConfig(&cfg);
    cfg.pos_emb_height = 0;
    try std.testing.expectError(error.InvalidVisionGrid, Vision.validateConfig(&cfg));
    cfg = .{ .pos_emb_width = 0 };
    try std.testing.expectError(error.InvalidVisionGrid, Vision.validateConfig(&cfg));
    cfg = .{ .merge_size = 3 };
    try std.testing.expectError(error.InvalidVisionGrid, Vision.validateConfig(&cfg));
    cfg = .{ .out_hidden_size = 1 };
    try std.testing.expectError(error.InvalidVisionGrid, Vision.validateConfig(&cfg));
    cfg = .{ .projector_hidden_size = 0 };
    try std.testing.expectError(error.InvalidVisionGrid, Vision.validateConfig(&cfg));
    cfg = .{ .text_hidden_size = 0 };
    try std.testing.expectError(error.InvalidVisionGrid, Vision.validateConfig(&cfg));
}
