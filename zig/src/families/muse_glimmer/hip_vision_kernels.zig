//! muse_glimmer/vision.hip's launchers and projection descriptors for the HIP image tower.
const std = @import("std");
const hip = @import("hip");

/// One projection [rows, cols] on the device: bf16, MXFP8 g32 (e8m0 scales) or W4A16 NVFP4 g16 (e4m3 scales, scale_2).
pub const Linear = struct {
    kind: Kind,
    data: u64,
    scales: u64 = 0,
    scale2: f32 = 1,
    rows: usize,
    cols: usize,

    pub const Kind = enum { bf16, mxfp8, nvfp4 };

    pub fn bytes(kind: Kind, rows: usize, cols: usize) usize {
        return switch (kind) {
            .bf16 => rows * cols * 2,
            .mxfp8 => rows * cols + rows * cols / 32,
            .nvfp4 => rows * cols / 2 + rows * cols / 16,
        };
    }
};

/// muse_glimmer/vision.hip's launches.
pub const Kernels = struct {
    mod: hip.Module,
    patch_proj_fn: hip.Function,
    pos_add_fn: hip.Function,
    norm_fn: hip.Function,
    qkv_rope_fn: hip.Function,
    residual_fn: hip.Function,
    bias_gelu_fn: hip.Function,
    gelu_fn: hip.Function,
    merge_fn: hip.Function,
    rms_fn: hip.Function,
    mxfp8_fn: hip.Function,
    nvfp4_fn: hip.Function,
    attention_fn: hip.Function,

    const threads = 256;
    /// The LayerNorm rows' widest: 256 threads of 8.
    pub const norm_most = 8 * threads;
    /// The attention's head width and query rows a block.
    pub const head_dim = 96;
    pub const attention_rows = 16;
    const stride_blocks = 4096;

    pub fn load(r: *const hip.Runtime) !Kernels {
        const image = hip.kernels.images[@backingInt(hip.kernels.Group.muse_glimmer_vision)];
        if (image.len == 0) return error.BuiltWithoutKernels;
        var mod = try hip.Module.load(r, image);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .patch_proj_fn = try mod.function("tf_mgv_patch_proj"),
            .pos_add_fn = try mod.function("tf_mgv_pos_add"),
            .norm_fn = try mod.function("tf_mgv_layer_norm"),
            .qkv_rope_fn = try mod.function("tf_mgv_qkv_rope"),
            .residual_fn = try mod.function("tf_mgv_residual"),
            .bias_gelu_fn = try mod.function("tf_mgv_bias_gelu"),
            .gelu_fn = try mod.function("tf_mgv_gelu"),
            .merge_fn = try mod.function("tf_mgv_merge"),
            .rms_fn = try mod.function("tf_mgv_rms"),
            .mxfp8_fn = try mod.function("tf_mgv_mxfp8"),
            .nvfp4_fn = try mod.function("tf_mgv_nvfp4"),
            .attention_fn = try mod.function("tf_mgv_attention96"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }

    fn strided(n: usize) usize {
        return @max(1, @min(stride_blocks, (n + threads - 1) / threads));
    }

    /// out [rows, d] f32 = pixels [rows, k_dim] f32 @ w [d, k_dim]^T bf16 in CUDA's 32-lane warp reduction tree.
    pub fn patchProj(k: *const Kernels, s: hip.Stream, pixels: u64, w: u64, out: u64, rows: usize, k_dim: usize, d: usize) !void {
        if (rows == 0) return;
        const warps = threads / 32;
        if (k_dim == 0 or d == 0 or cdiv(d, warps) > 65535) return error.VisionShape;
        try go(k.patch_proj_fn, s, .{ .x = @intCast(rows), .y = @intCast(cdiv(d, warps)) }, .{ pixels, w, out, int(rows), int(k_dim), int(d) });
    }

    /// o [rows, d] bf16 = bf16(x [rows, d] f32 + sum of the four taps idx/w [rows, 4] into table [*, d]).
    pub fn posAdd(k: *const Kernels, s: hip.Stream, x: u64, table: u64, idx: u64, w: u64, o: u64, rows: usize, d: usize) !void {
        if (rows == 0) return;
        try go(k.pos_add_fn, s, .{ .x = @intCast(rows), .y = @intCast(cdiv(d, threads)) }, .{ x, table, idx, w, o, int(d) });
    }

    /// y [rows, d] bf16 = bf16(LayerNorm(x [rows, d] bf16) * w + b), matching CUDA tf_mg_vis_layer_norm.
    pub fn layerNorm(k: *const Kernels, s: hip.Stream, x: u64, w: u64, b: u64, y: u64, rows: usize, d: usize, eps: f32) !void {
        if (rows == 0) return;
        if (d == 0 or d > norm_most) return error.VisionShape;
        try go(k.norm_fn, s, .{ .x = @intCast(rows) }, .{ x, w, b, y, int(d), eps });
    }

    /// In place: qkv [rows, 3 heads dim] bf16 = bf16(qkv + b), q and k rotated by fp32 cos and sin [rows, dim / 2].
    pub fn qkvRope(k: *const Kernels, s: hip.Stream, qkv: u64, b: u64, cs: u64, sn: u64, rows: usize, heads: usize, dim: usize) !void {
        if (rows == 0) return;
        if (dim % 2 != 0) return error.VisionShape;
        try go(k.qkv_rope_fn, s, .{ .x = @intCast(rows) }, .{ qkv, b, cs, sn, int(heads), int(dim) });
    }

    /// h [rows, n] bf16 = bf16((h + upd) + b), matching CUDA tf_mg_vis_bias_res_add.
    pub fn residual(k: *const Kernels, s: hip.Stream, h: u64, upd: u64, b: u64, rows: usize, n: usize) !void {
        if (rows == 0) return;
        try go(k.residual_fn, s, .{ .x = @intCast(rows), .y = @intCast(cdiv(n, threads)) }, .{ h, upd, b, int(n) });
    }

    /// y [rows, n] = bf16(gelu(f32(y) + f32(b))) in place (CUDA's BF16-before-bias rounding boundary).
    pub fn biasGelu(k: *const Kernels, s: hip.Stream, y: u64, b: u64, rows: usize, n: usize) !void {
        if (rows == 0) return;
        try go(k.bias_gelu_fn, s, .{ .x = @intCast(rows), .y = @intCast(cdiv(n, threads)) }, .{ y, b, int(n) });
    }

    /// y [n] = bf16(gelu(y)) in place.
    pub fn gelu(k: *const Kernels, s: hip.Stream, y: u64, n: usize) !void {
        if (n == 0) return;
        try go(k.gelu_fn, s, .{ .x = @intCast(strided(n)) }, .{ y, @as(i64, @intCast(n)) });
    }

    /// y [rows, 4 c] = the 2 x 2 merge's channel-major fold of x's rows src [4 rows].
    pub fn merge(k: *const Kernels, s: hip.Stream, x: u64, src: u64, y: u64, rows: usize, c: usize) !void {
        if (rows == 0) return;
        try go(k.merge_fn, s, .{ .x = @intCast(rows) }, .{ x, src, y, int(c) });
    }

    /// y [rows, d] = weightless RMSNorm of x.
    pub fn rms(k: *const Kernels, s: hip.Stream, x: u64, y: u64, rows: usize, d: usize, eps: f32) !void {
        if (rows == 0) return;
        try go(k.rms_fn, s, .{ .x = @intCast(rows) }, .{ x, y, int(d), eps });
    }

    /// `l` decoded to bf16 [rows, cols] at `out`; a bf16 projection is refused (it needs no decode).
    pub fn decode(k: *const Kernels, s: hip.Stream, l: Linear, out: u64) !void {
        const n = l.rows * l.cols;
        switch (l.kind) {
            .bf16 => return error.VisionShape,
            .mxfp8 => {
                if (l.cols % 32 != 0) return error.VisionShape;
                try go(k.mxfp8_fn, s, .{ .x = @intCast(strided(n)) }, .{ l.data, l.scales, out, @as(i64, @intCast(l.rows)), int(l.cols) });
            },
            .nvfp4 => {
                if (l.cols % 16 != 0) return error.VisionShape;
                try go(k.nvfp4_fn, s, .{ .x = @intCast(strided(n / 2)) }, .{ l.data, l.scales, l.scale2, out, @as(i64, @intCast(l.rows)), int(l.cols) });
            },
        }
    }

    /// out [rows, heads 96] = softmax(q k^T scale) v within each (start, len) span of qkv [rows, 3 heads 96].
    pub fn attention(k: *const Kernels, s: hip.Stream, qkv: u64, spans: u64, count: usize, longest: usize, out: u64, heads: usize, scale: f32) !void {
        if (count == 0 or longest == 0) return;
        if (heads == 0 or heads > 65535 or count > 65535) return error.VisionShape;
        try go(k.attention_fn, s, .{ .x = @intCast(cdiv(longest, attention_rows)), .y = @intCast(heads), .z = @intCast(count) }, .{ qkv, spans, out, int(heads), scale });
    }
};

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

fn int(v: usize) c_int {
    return @intCast(v);
}

fn go(f: hip.Function, s: hip.Stream, grid: hip.launch.Dim3, values: anytype) !void {
    var args: hip.launch.Args = .{};
    inline for (values) |v| try args.add(v);
    try hip.launch.launch(f, .{ .grid = grid, .block = .{ .x = Kernels.threads } }, s, &args);
}

test "Kernels: shapes refused before device use" {
    const k: Kernels = undefined;
    const s: hip.Stream = undefined;
    try std.testing.expectError(error.VisionShape, k.patchProj(s, 1, 2, 3, 1, 0, 16));
    try std.testing.expectError(error.VisionShape, k.patchProj(s, 1, 2, 3, 1, 16, 0));
    try std.testing.expectError(error.VisionShape, k.patchProj(s, 1, 2, 3, 1, 16, 8 * 65536));
    try std.testing.expectError(error.VisionShape, k.layerNorm(s, 1, 2, 3, 4, 1, 2049, 1e-5));
    try std.testing.expectError(error.VisionShape, k.qkvRope(s, 1, 2, 3, 4, 1, 16, 95));
    try std.testing.expectError(error.VisionShape, k.decode(s, .{ .kind = .bf16, .data = 1, .rows = 1, .cols = 32 }, 2));
    try std.testing.expectError(error.VisionShape, k.decode(s, .{ .kind = .mxfp8, .data = 1, .rows = 1, .cols = 48 }, 2));
    try std.testing.expectError(error.VisionShape, k.attention(s, 1, 2, 70000, 16, 3, 16, 0.1));
}

test "Linear.bytes: MXFP8 one byte and a scale per 32, NVFP4 half a byte and a scale per 16" {
    try std.testing.expectEqual(@as(usize, 1536 * 1536 + 1536 * 48), Linear.bytes(.mxfp8, 1536, 1536));
    try std.testing.expectEqual(@as(usize, 8960 * 768 + 8960 * 96), Linear.bytes(.nvfp4, 8960, 1536));
}
