//! Muse-Glimmer-1.5-30B CUDA vision tower kernel loader, launch shapes, and contract metadata.
const std = @import("std");
const cuda = @import("cuda");
const options = @import("mg_kernel_options");
const cfg_mod = @import("cuda_config.zig");
const kern_mod = @import("cuda_kernels.zig");

const Dtype = cfg_mod.Dtype;
const KernelSpec = kern_mod.KernelSpec;

fn Blob(comptime import_name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(import_name).*;
    };
}

pub const available = options.with_kernels;

pub const images = struct {
    pub const vision: []const u8 = if (available) &Blob("mg_fatbin_muse_glimmer_vision").bytes else &.{};
};

pub const elem_threads: u32 = 256;
pub const norm_threads: u32 = 256;
pub const patch_threads: u32 = 128;
pub const attn_threads: u32 = 128;
pub const attn_head_dim: u32 = 96;

pub const contracts = [_]KernelSpec{
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_patch_embed", .threads = patch_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_layer_norm", .threads = norm_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_rms_norm_weightless", .threads = norm_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_add_bias", .threads = elem_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_bias_gelu", .threads = elem_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_gelu", .threads = elem_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_bias_res_add", .threads = elem_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_permute", .threads = elem_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_rope2d", .threads = elem_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_attn", .threads = attn_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_video_pool", .threads = elem_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_pixel_shuffle", .threads = elem_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_embed_override_f32", .threads = elem_threads },
};

fn blocks1d(total: u64, threads: u32) u32 {
    return @intCast((total + threads - 1) / threads);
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
        if (!available) return error.BuiltWithoutKernels;
        return loadImage(d, images.vision);
    }

    pub fn loadImage(d: *const cuda.Driver, vision_image: []const u8) !VisionOps {
        var mod = try cuda.Module.load(d, vision_image);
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
            .embed_override_f32 = try mod.function("tf_mg_vis_embed_override_f32"),
        };
    }

    pub fn unload(o: *VisionOps) void {
        o.mod.unload();
    }

    pub fn launchPatchEmbed(
        o: *const VisionOps,
        s: cuda.Stream,
        pixels: u64,
        weight: u64,
        pos_emb: u64,
        out: u64,
        n_patches: u32,
        k_dim: u32,
        d_dim: u32,
        gh: u32,
        gw: u32,
        pos_h: u32,
        pos_w: u32,
        use_ij: bool,
        dtype: Dtype,
    ) !void {
        if (n_patches == 0 or d_dim == 0) return;
        var a: cuda.Args = .{};
        a.add(pixels);
        a.add(weight);
        a.add(pos_emb);
        a.add(out);
        a.add(@as(i32, @intCast(n_patches)));
        a.add(@as(i32, @intCast(k_dim)));
        a.add(@as(i32, @intCast(d_dim)));
        a.add(@as(i32, @intCast(gh)));
        a.add(@as(i32, @intCast(gw)));
        a.add(@as(i32, @intCast(pos_h)));
        a.add(@as(i32, @intCast(pos_w)));
        a.add(@as(i32, if (use_ij) 1 else 0));
        a.add(dtype.isFp16());
        const gx: u32 = (d_dim + 3) / 4;
        try cuda.launch.launch(
            o.patch_embed,
            .{ .grid = .{ .x = gx, .y = n_patches }, .block = .{ .x = patch_threads } },
            s,
            &a,
        );
    }

    pub fn launchLayerNorm(
        o: *const VisionOps,
        s: cuda.Stream,
        x: u64,
        w: u64,
        b: u64,
        y: u64,
        rows: u32,
        d_dim: u32,
        eps: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0 or d_dim == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w);
        a.add(b);
        a.add(y);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(d_dim)));
        a.add(eps);
        a.add(dtype.isFp16());
        try cuda.launch.launch(
            o.layer_norm,
            .{ .grid = .{ .x = rows }, .block = .{ .x = norm_threads } },
            s,
            &a,
        );
    }

    pub fn launchRmsNormWeightless(
        o: *const VisionOps,
        s: cuda.Stream,
        x: u64,
        y: u64,
        rows: u32,
        d_dim: u32,
        eps: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0 or d_dim == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(y);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(d_dim)));
        a.add(eps);
        a.add(dtype.isFp16());
        try cuda.launch.launch(
            o.rms_norm_weightless,
            .{ .grid = .{ .x = rows }, .block = .{ .x = norm_threads } },
            s,
            &a,
        );
    }

    pub fn launchAddBias(o: *const VisionOps, s: cuda.Stream, y: u64, b: u64, rows: u32, d_dim: u32, dtype: Dtype) !void {
        const total = @as(u64, rows) * @as(u64, d_dim);
        if (total == 0) return;
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(d_dim)));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.add_bias, .{ .grid = .{ .x = blocks1d(total, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
    }

    pub fn launchBiasGelu(o: *const VisionOps, s: cuda.Stream, y: u64, b: u64, rows: u32, d_dim: u32, dtype: Dtype) !void {
        const total = @as(u64, rows) * @as(u64, d_dim);
        if (total == 0) return;
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(d_dim)));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.bias_gelu, .{ .grid = .{ .x = blocks1d(total, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
    }

    pub fn launchGelu(o: *const VisionOps, s: cuda.Stream, y: u64, count: u64, dtype: Dtype) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(y);
        a.add(@as(i64, @intCast(count)));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.gelu, .{ .grid = .{ .x = blocks1d(count, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
    }

    pub fn launchBiasResAdd(
        o: *const VisionOps,
        s: cuda.Stream,
        res: u64,
        upd: u64,
        b: u64,
        rows: u32,
        d_dim: u32,
        dtype: Dtype,
    ) !void {
        const total = @as(u64, rows) * @as(u64, d_dim);
        if (total == 0) return;
        var a: cuda.Args = .{};
        a.add(res);
        a.add(upd);
        a.add(b);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(d_dim)));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.bias_res_add, .{ .grid = .{ .x = blocks1d(total, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
    }

    pub fn launchPermute(
        o: *const VisionOps,
        s: cuda.Stream,
        src: u64,
        dst: u64,
        perm: u64,
        rows: u32,
        d_dim: u32,
    ) !void {
        const total = @as(u64, rows) * @as(u64, d_dim);
        if (total == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(perm);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(d_dim)));
        try cuda.launch.launch(o.permute, .{ .grid = .{ .x = blocks1d(total, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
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
        dtype: Dtype,
    ) !void {
        const total = @as(u64, rows) * @as(u64, n_heads) * @as(u64, head_dim / 2);
        if (total == 0) return;
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k);
        a.add(cos_tbl);
        a.add(sin_tbl);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(n_heads)));
        a.add(@as(i32, @intCast(head_dim)));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.rope2d, .{ .grid = .{ .x = blocks1d(total, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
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
        full_attn: bool,
        sm_scale: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0 or n_heads == 0) return;
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k);
        a.add(v);
        a.add(out);
        a.add(seg_bounds);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(n_heads)));
        a.add(@as(i32, if (full_attn) 1 else 0));
        a.add(sm_scale);
        a.add(dtype.isFp16());
        const gy: u32 = (rows + 3) / 4;
        try cuda.launch.launch(
            o.attn,
            .{ .grid = .{ .x = n_heads, .y = gy }, .block = .{ .x = attn_threads } },
            s,
            &a,
        );
    }

    pub fn launchVideoPool(
        o: *const VisionOps,
        s: cuda.Stream,
        src: u64,
        dst: u64,
        gh: u32,
        gw: u32,
        d_dim: u32,
        dtype: Dtype,
    ) !void {
        const total = @as(u64, gh / 2) * @as(u64, gw / 2) * @as(u64, d_dim);
        if (total == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(@as(i32, @intCast(gh)));
        a.add(@as(i32, @intCast(gw)));
        a.add(@as(i32, @intCast(d_dim)));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.video_pool, .{ .grid = .{ .x = blocks1d(total, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
    }

    pub fn launchPixelShuffle(
        o: *const VisionOps,
        s: cuda.Stream,
        src: u64,
        dst: u64,
        gh: u32,
        gw: u32,
        d_dim: u32,
    ) !void {
        const total = @as(u64, gh / 2) * @as(u64, gw / 2) * @as(u64, d_dim);
        if (total == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(@as(i32, @intCast(gh)));
        a.add(@as(i32, @intCast(gw)));
        a.add(@as(i32, @intCast(d_dim)));
        try cuda.launch.launch(o.pixel_shuffle, .{ .grid = .{ .x = blocks1d(total, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
    }

    pub fn launchEmbedOverrideF32(
        o: *const VisionOps,
        s: cuda.Stream,
        src: u64,
        dst_residual: u64,
        count: u32,
        d_dim: u32,
        src_row: u32,
        dst_row: u32,
        dtype: Dtype,
    ) !void {
        const total = @as(u64, count) * @as(u64, d_dim);
        if (total == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst_residual);
        a.add(@as(i32, @intCast(count)));
        a.add(@as(i32, @intCast(d_dim)));
        a.add(@as(i32, @intCast(src_row)));
        a.add(@as(i32, @intCast(dst_row)));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.embed_override_f32, .{ .grid = .{ .x = blocks1d(total, elem_threads) }, .block = .{ .x = elem_threads } }, s, &a);
    }
};
