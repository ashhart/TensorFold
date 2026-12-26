//! Muse-Glimmer-1.5-30B CUDA Vision kernel module loader and launchers (`muse_glimmer_vision` fatbin).
const cuda = @import("cuda");
const kern = @import("cuda_kernels.zig");

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub const VisionOps = struct {
    mod: cuda.Module,
    patch_embed: cuda.Function,
    layer_norm: cuda.Function,
    rms_norm_weightless: cuda.Function,
    add_bias: cuda.Function,
    bias_gelu: cuda.Function,
    gelu: cuda.Function,
    bias_res_add: cuda.Function,
    permute: cuda.Function,
    rope2d: cuda.Function,
    attn: cuda.Function,
    video_pool: cuda.Function,
    pixel_shuffle: cuda.Function,
    embed_override_f32: cuda.Function,

    pub fn load(d: *const cuda.Driver) !VisionOps {
        if (!kern.available) return error.BuiltWithoutKernels;
        return loadImage(d, kern.images.vision);
    }

    pub fn loadImage(d: *const cuda.Driver, img: []const u8) !VisionOps {
        var mod = try cuda.Module.load(d, img);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .patch_embed = try mod.function("tf_mg_vis_patch_embed"),
            .layer_norm = try mod.function("tf_mg_vis_layer_norm"),
            .rms_norm_weightless = try mod.function("tf_mg_vis_rms_norm_weightless"),
            .add_bias = try mod.function("tf_mg_vis_add_bias"),
            .bias_gelu = try mod.function("tf_mg_vis_bias_gelu"),
            .gelu = try mod.function("tf_mg_vis_gelu"),
            .bias_res_add = try mod.function("tf_mg_vis_bias_res_add"),
            .permute = try mod.function("tf_mg_vis_permute"),
            .rope2d = try mod.function("tf_mg_vis_rope2d"),
            .attn = try mod.function("tf_mg_vis_attn"),
            .video_pool = try mod.function("tf_mg_vis_video_pool"),
            .pixel_shuffle = try mod.function("tf_mg_vis_pixel_shuffle"),
            .embed_override_f32 = try mod.function("tf_mg_embed_override_f32"),
        };
    }

    pub fn unload(o: *VisionOps) void {
        o.mod.unload();
    }

    pub fn launchPatchEmbed(
        o: *const VisionOps,
        s: cuda.Stream,
        pixels: u64,
        w: u64,
        pos_emb: u64,
        out: u64,
        n: u32,
        k: u32,
        d: u32,
        gh: u32,
        gw: u32,
        pos_h: u32,
        pos_w: u32,
        use_ij: bool,
    ) !void {
        if (n == 0 or d == 0) return;
        var a: cuda.Args = .{};
        a.add(pixels);
        a.add(w);
        a.add(pos_emb);
        a.add(out);
        a.add(n);
        a.add(k);
        a.add(d);
        a.add(gh);
        a.add(gw);
        a.add(pos_h);
        a.add(pos_w);
        a.add(@as(u32, if (use_ij) 1 else 0));
        try cuda.launch.launch(o.patch_embed, .{
            .grid = .{ .x = ceilDiv(d, 4), .y = n },
            .block = .{ .x = 128 },
        }, s, &a);
    }

    pub fn launchLayerNorm(o: *const VisionOps, s: cuda.Stream, x: u64, w: u64, b: u64, y: u64, rows: u32, d: u32, eps: f32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w);
        a.add(b);
        a.add(y);
        a.add(rows);
        a.add(d);
        a.add(eps);
        try cuda.launch.launch(o.layer_norm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn launchRmsNormWeightless(o: *const VisionOps, s: cuda.Stream, x: u64, y: u64, rows: u32, d: u32, eps: f32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(y);
        a.add(rows);
        a.add(d);
        a.add(eps);
        try cuda.launch.launch(o.rms_norm_weightless, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
    }

    fn launch2d(f: cuda.Function, s: cuda.Stream, x: u32, y: u32, a: *cuda.Args) !void {
        if (x == 0 or y == 0) return;
        try cuda.launch.launch(f, .{
            .grid = .{ .x = ceilDiv(x, 32), .y = ceilDiv(y, 8) },
            .block = .{ .x = 32, .y = 8 },
        }, s, a);
    }

    pub fn launchAddBias(o: *const VisionOps, s: cuda.Stream, y: u64, b: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(rows);
        a.add(d);
        try launch2d(o.add_bias, s, d, rows, &a);
    }

    pub fn launchBiasGelu(o: *const VisionOps, s: cuda.Stream, y: u64, b: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(rows);
        a.add(d);
        try launch2d(o.bias_gelu, s, d, rows, &a);
    }

    pub fn launchGelu(o: *const VisionOps, s: cuda.Stream, y: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(rows);
        a.add(d);
        try launch2d(o.gelu, s, d, rows, &a);
    }

    pub fn launchBiasResAdd(o: *const VisionOps, s: cuda.Stream, res: u64, upd: u64, b: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(res);
        a.add(upd);
        a.add(b);
        a.add(rows);
        a.add(d);
        try launch2d(o.bias_res_add, s, d, rows, &a);
    }

    pub fn launchPermute(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, perm: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(perm);
        a.add(rows);
        a.add(d);
        try launch2d(o.permute, s, d / 4, rows, &a);
    }

    pub fn launchRope2d(
        o: *const VisionOps,
        s: cuda.Stream,
        q: u64,
        k: u64,
        cos_tbl: u64,
        sin_tbl: u64,
        rows: u32,
        n_heads: u32,
        head_dim: u32,
        half_dim: u32,
    ) !void {
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k);
        a.add(cos_tbl);
        a.add(sin_tbl);
        a.add(rows);
        a.add(n_heads);
        a.add(head_dim);
        a.add(half_dim);
        try launch2d(o.rope2d, s, n_heads * half_dim, rows, &a);
    }

    pub fn launchAttn(
        o: *const VisionOps,
        s: cuda.Stream,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        seg_bounds: u64,
        rows: u32,
        n_heads: u32,
        head_dim: u32,
        full_attn: bool,
        sm_scale: f32,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k);
        a.add(v);
        a.add(out);
        a.add(seg_bounds);
        a.add(rows);
        a.add(n_heads);
        a.add(head_dim);
        a.add(@as(u32, if (full_attn) 1 else 0));
        a.add(sm_scale);
        try cuda.launch.launch(o.attn, .{
            .grid = .{ .x = n_heads, .y = ceilDiv(rows, 4) },
            .block = .{ .x = 128 },
        }, s, &a);
    }

    pub fn launchVideoPool(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, gh: u32, gw: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(gh);
        a.add(gw);
        a.add(d);
        try launch2d(o.video_pool, s, d, (gh / 2) * (gw / 2), &a);
    }

    pub fn launchPixelShuffle(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, gh: u32, gw: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(gh);
        a.add(gw);
        a.add(d);
        try launch2d(o.pixel_shuffle, s, d, (gh / 2) * (gw / 2), &a);
    }

    pub fn launchEmbedOverrideF32(
        o: *const VisionOps,
        s: cuda.Stream,
        src: u64,
        dst: u64,
        count: u32,
        d: u32,
        src_row: u32,
        dst_row: u32,
    ) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(count);
        a.add(d);
        a.add(src_row);
        a.add(dst_row);
        try launch2d(o.embed_override_f32, s, d, count, &a);
    }
};
