//! Native CUDA Vision Tower & Projector for Muse-Glimmer-1.5-30B (image + video).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg_mod = @import("cuda_config.zig");
const vis_cfg_mod = @import("vision_config.zig");
const vk_mod = @import("cuda_vision_kernels.zig");
const vw_mod = @import("cuda_vision_weights.zig");
const linear = @import("cuda_linear.zig");

pub const VisionConfig = vis_cfg_mod.VisionConfig;
pub const VisionOps = vk_mod.VisionOps;
pub const VisionWeights = vw_mod.VisionWeights;
pub const VisionLayerWeights = vw_mod.VisionLayerWeights;

/// Build 32x32 sparse window permutation, inverse permutation, and per-row [start, end) window bounds.
pub fn buildWindowPermutation(
    gh: u32,
    gw: u32,
    win_h: u32,
    win_w: u32,
    perm: []u32,
    inv_perm: []u32,
    bounds: [][2]u32,
) void {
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
}

/// Build 2D RoPE cos/sin tables in window-permuted order (1-indexed (w, h) -> half_d = head_dim/2 freqs).
pub fn buildRope2dTables(
    gw: u32,
    perm: []const u32,
    head_dim: u32,
    rope_theta: f32,
    cos_out: []f32,
    sin_out: []f32,
) !void {
    if (head_dim == 0 or head_dim % 4 != 0) return error.InvalidVisionGrid;
    const half_d: usize = head_dim / 2;
    const quarter_d: usize = half_d / 2;
    if (quarter_d > 64) return error.InvalidVisionGrid;
    var inv_freq: [64]f64 = undefined;
    const theta: f64 = @floatCast(rope_theta);
    for (0..quarter_d) |j| {
        const exp = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half_d));
        inv_freq[j] = 1.0 / std.math.pow(f64, theta, exp);
    }
    for (perm, 0..) |orig, p| {
        const h_id: f64 = @floatFromInt((orig / gw) + 1);
        const w_id: f64 = @floatFromInt((orig % gw) + 1);
        const base = p * half_d;
        for (0..quarter_d) |j| {
            const aw = w_id * inv_freq[j];
            cos_out[base + j] = @floatCast(@cos(aw));
            sin_out[base + j] = @floatCast(@sin(aw));
            const ah = h_id * inv_freq[j];
            cos_out[base + quarter_d + j] = @floatCast(@cos(ah));
            sin_out[base + quarter_d + j] = @floatCast(@sin(ah));
        }
    }
}

/// Reusable CUDA vision tower executing 50-layer ViT-G/14 + pooling + pixel shuffle + adapter + projection.
pub const VisionTower = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    ops: *const VisionOps,
    weights: *const VisionWeights,
    lin: *linear.LinearRunner,

    cap_patches: u32 = 0,
    pixels_buf: ?cuda.DeviceBuffer = null,
    x_a: ?cuda.DeviceBuffer = null,
    x_b: ?cuda.DeviceBuffer = null,
    q_buf: ?cuda.DeviceBuffer = null,
    k_buf: ?cuda.DeviceBuffer = null,
    v_buf: ?cuda.DeviceBuffer = null,
    mlp_buf: ?cuda.DeviceBuffer = null,
    ad1_buf: ?cuda.DeviceBuffer = null,
    ad2_buf: ?cuda.DeviceBuffer = null,
    perm_buf: ?cuda.DeviceBuffer = null,
    inv_perm_buf: ?cuda.DeviceBuffer = null,
    seg_bounds_buf: ?cuda.DeviceBuffer = null,
    cos_buf: ?cuda.DeviceBuffer = null,
    sin_buf: ?cuda.DeviceBuffer = null,

    host_perm: []u32 = &.{},
    host_inv_perm: []u32 = &.{},
    host_bounds: [][2]u32 = &.{},
    host_cos: []f32 = &.{},
    host_sin: []f32 = &.{},

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        s: cuda.Stream,
        ops: *const VisionOps,
        weights: *const VisionWeights,
        lin: *linear.LinearRunner,
    ) !VisionTower {
        if (weights.config.headDim() != vk_mod.attn_head_dim) return error.HeadDim;
        return .{
            .gpa = gpa,
            .d = d,
            .s = s,
            .ops = ops,
            .weights = weights,
            .lin = lin,
        };
    }

    pub fn deinit(self: *VisionTower) void {
        self.freeScratch();
        self.* = undefined;
    }

    fn freeBuf(b: *?cuda.DeviceBuffer) void {
        if (b.*) |*buf| buf.free();
        b.* = null;
    }

    fn freeScratch(self: *VisionTower) void {
        freeBuf(&self.pixels_buf);
        freeBuf(&self.x_a);
        freeBuf(&self.x_b);
        freeBuf(&self.q_buf);
        freeBuf(&self.k_buf);
        freeBuf(&self.v_buf);
        freeBuf(&self.mlp_buf);
        freeBuf(&self.ad1_buf);
        freeBuf(&self.ad2_buf);
        freeBuf(&self.perm_buf);
        freeBuf(&self.inv_perm_buf);
        freeBuf(&self.seg_bounds_buf);
        freeBuf(&self.cos_buf);
        freeBuf(&self.sin_buf);
        if (self.host_perm.len > 0) self.gpa.free(self.host_perm);
        if (self.host_inv_perm.len > 0) self.gpa.free(self.host_inv_perm);
        if (self.host_bounds.len > 0) self.gpa.free(self.host_bounds);
        if (self.host_cos.len > 0) self.gpa.free(self.host_cos);
        if (self.host_sin.len > 0) self.gpa.free(self.host_sin);
        self.host_perm = &.{};
        self.host_inv_perm = &.{};
        self.host_bounds = &.{};
        self.host_cos = &.{};
        self.host_sin = &.{};
        self.cap_patches = 0;
    }

    fn ensureScratch(self: *VisionTower, n_patches: u32) !void {
        if (n_patches <= self.cap_patches) return;
        self.freeScratch();
        const cfg = &self.weights.config;
        const elem: usize = self.weights.dtype.byteSize();
        const cap: usize = @max(@as(usize, n_patches), 256);
        const cap_tok: usize = @max(@as(usize, 1), cap / 4);
        const D: usize = cfg.hidden_size;
        const F: usize = cfg.intermediate_size;
        const K_p: usize = cfg.patchInputDim();
        const half_d: usize = cfg.headDim() / 2;
        const mlp_elems: usize = @max(
            @max(cap * F, cap_tok * @as(usize, cfg.out_hidden_size)),
            cap_tok * @as(usize, cfg.text_hidden_size),
        );

        errdefer self.freeScratch();
        self.pixels_buf = try cuda.DeviceBuffer.alloc(self.d, cap * K_p * @sizeOf(f32));
        self.x_a = try cuda.DeviceBuffer.alloc(self.d, cap * D * elem);
        self.x_b = try cuda.DeviceBuffer.alloc(self.d, cap * D * elem);
        self.q_buf = try cuda.DeviceBuffer.alloc(self.d, cap * D * elem);
        self.k_buf = try cuda.DeviceBuffer.alloc(self.d, cap * D * elem);
        self.v_buf = try cuda.DeviceBuffer.alloc(self.d, cap * D * elem);
        self.mlp_buf = try cuda.DeviceBuffer.alloc(self.d, mlp_elems * elem);
        self.ad1_buf = try cuda.DeviceBuffer.alloc(self.d, cap_tok * @as(usize, cfg.projector_hidden_size) * elem);
        self.ad2_buf = try cuda.DeviceBuffer.alloc(self.d, cap_tok * @as(usize, cfg.projector_hidden_size) * elem);
        self.perm_buf = try cuda.DeviceBuffer.alloc(self.d, cap * @sizeOf(u32));
        self.inv_perm_buf = try cuda.DeviceBuffer.alloc(self.d, cap * @sizeOf(u32));
        self.seg_bounds_buf = try cuda.DeviceBuffer.alloc(self.d, cap * 2 * @sizeOf(u32));
        self.cos_buf = try cuda.DeviceBuffer.alloc(self.d, cap * half_d * @sizeOf(f32));
        self.sin_buf = try cuda.DeviceBuffer.alloc(self.d, cap * half_d * @sizeOf(f32));

        self.host_perm = try self.gpa.alloc(u32, cap);
        self.host_inv_perm = try self.gpa.alloc(u32, cap);
        self.host_bounds = try self.gpa.alloc([2]u32, cap);
        self.host_cos = try self.gpa.alloc(f32, cap * half_d);
        self.host_sin = try self.gpa.alloc(f32, cap * half_d);
        self.cap_patches = @intCast(cap);
    }

    pub fn estimateScratchBytes(cfg: *const VisionConfig, max_tokens: u32, dtype: @import("cuda_config.zig").Dtype) !u64 {
        const elem: u64 = dtype.byteSize();
        const cap_tok: u64 = @max(@as(u64, 1), @as(u64, max_tokens));
        const cap: u64 = @max(@as(u64, 256), cap_tok * 4);
        const d: u64 = cfg.hidden_size;
        const f: u64 = cfg.intermediate_size;
        const k_p: u64 = cfg.patchInputDim();
        const half_d: u64 = cfg.headDim() / 2;
        const mlp_elems: u64 = @max(@max(cap * f, cap_tok * cfg.out_hidden_size), cap_tok * cfg.text_hidden_size);
        var total: u64 = 0;
        total = try std.math.add(u64, total, cap * k_p * @sizeOf(f32));
        total = try std.math.add(u64, total, cap * d * elem * 5);
        total = try std.math.add(u64, total, mlp_elems * elem);
        total = try std.math.add(u64, total, cap_tok * cfg.projector_hidden_size * elem * 2);
        total = try std.math.add(u64, total, cap * @sizeOf(u32) * 4);
        total = try std.math.add(u64, total, cap * half_d * @sizeOf(f32) * 2);
        return total;
    }

    /// Encode one image (`pool_factor = 1`) or video group (`pool_factor = 2`) into `dst_dev`, returning `out_tokens`.
    pub fn encode(
        self: *VisionTower,
        pixels: []const f32,
        gh: u32,
        gw: u32,
        pool_factor: u32,
        dst_dev: u64,
    ) !u32 {
        const cfg = &self.weights.config;
        const dt = self.weights.dtype;
        if (gh == 0 or gw == 0 or (pool_factor != 1 and pool_factor != 2)) return error.InvalidVisionGrid;
        const denom = cfg.merge_size * pool_factor;
        if (gh % denom != 0 or gw % denom != 0) return error.InvalidVisionGrid;

        const n_patches: u32 = try std.math.mul(u32, gh, gw);
        const k_p = cfg.patchInputDim();
        if (pixels.len != @as(usize, n_patches) * @as(usize, k_p)) return error.InvalidVisionPixels;

        try self.ensureScratch(n_patches);

        const perm = self.host_perm[0..n_patches];
        const inv_perm = self.host_inv_perm[0..n_patches];
        const bounds = self.host_bounds[0..n_patches];
        buildWindowPermutation(gh, gw, cfg.pos_emb_height, cfg.pos_emb_width, perm, inv_perm, bounds);

        const half_d: usize = cfg.headDim() / 2;
        const cos_slice = self.host_cos[0 .. @as(usize, n_patches) * half_d];
        const sin_slice = self.host_sin[0 .. @as(usize, n_patches) * half_d];
        try buildRope2dTables(gw, perm, cfg.headDim(), cfg.rope_theta, cos_slice, sin_slice);

        try self.pixels_buf.?.upload(0, std.mem.sliceAsBytes(pixels));
        try self.perm_buf.?.upload(0, std.mem.sliceAsBytes(perm));
        try self.inv_perm_buf.?.upload(0, std.mem.sliceAsBytes(inv_perm));
        try self.seg_bounds_buf.?.upload(0, std.mem.sliceAsBytes(bounds));
        try self.cos_buf.?.upload(0, std.mem.sliceAsBytes(cos_slice));
        try self.sin_buf.?.upload(0, std.mem.sliceAsBytes(sin_slice));

        const D = cfg.hidden_size;
        const F = cfg.intermediate_size;
        const P = cfg.projector_hidden_size;
        const H_txt = cfg.text_hidden_size;
        const sm_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(cfg.headDim()))));

        const p_pix = self.pixels_buf.?.ptr;
        const p_xa = self.x_a.?.ptr;
        const p_xb = self.x_b.?.ptr;
        const p_q = self.q_buf.?.ptr;
        const p_k = self.k_buf.?.ptr;
        const p_v = self.v_buf.?.ptr;
        const p_mlp = self.mlp_buf.?.ptr;
        const p_ad1 = self.ad1_buf.?.ptr;
        const p_ad2 = self.ad2_buf.?.ptr;
        const p_perm = self.perm_buf.?.ptr;
        const p_inv = self.inv_perm_buf.?.ptr;
        const p_bounds = self.seg_bounds_buf.?.ptr;
        const p_cos = self.cos_buf.?.ptr;
        const p_sin = self.sin_buf.?.ptr;

        try self.ops.launchPatchEmbed(
            self.s,
            p_pix,
            self.weights.patch_w,
            self.weights.pos_emb,
            p_xa,
            n_patches,
            k_p,
            D,
            gh,
            gw,
            cfg.pos_emb_height,
            cfg.pos_emb_width,
            cfg.use_ij_pos_encoding,
            dt,
        );
        try self.ops.launchLayerNorm(self.s, p_xa, self.weights.ln_pre_w, self.weights.ln_pre_b, p_xb, n_patches, D, cfg.layer_norm_eps, dt);
        try self.ops.launchPermute(self.s, p_xb, p_xa, p_perm, n_patches, D);

        for (self.weights.layers, 0..) |lw, li| {
            try self.ops.launchLayerNorm(self.s, p_xa, lw.norm1_w, lw.norm1_b, p_xb, n_patches, D, cfg.layer_norm_eps, dt);
            try self.lin.project(self.s, n_patches, p_xb, lw.q_w, p_q, D, D, false);
            try self.ops.launchAddBias(self.s, p_q, lw.q_b, n_patches, D, dt);
            try self.lin.project(self.s, n_patches, p_xb, lw.k_w, p_k, D, D, false);
            try self.ops.launchAddBias(self.s, p_k, lw.k_b, n_patches, D, dt);
            try self.lin.project(self.s, n_patches, p_xb, lw.v_w, p_v, D, D, false);
            try self.ops.launchAddBias(self.s, p_v, lw.v_b, n_patches, D, dt);

            try self.ops.launchRope2d(self.s, p_q, p_k, p_cos, p_sin, n_patches, cfg.num_attention_heads, cfg.headDim(), dt);
            try self.ops.launchAttn(self.s, p_q, p_k, p_v, p_xb, p_bounds, n_patches, cfg.num_attention_heads, cfg.is_full_layer[li], sm_scale, dt);
            try self.lin.project(self.s, n_patches, p_xb, lw.proj_w, p_q, D, D, false);
            try self.ops.launchBiasResAdd(self.s, p_xa, p_q, lw.proj_b, n_patches, D, dt);

            try self.ops.launchLayerNorm(self.s, p_xa, lw.norm2_w, lw.norm2_b, p_xb, n_patches, D, cfg.layer_norm_eps, dt);
            try self.lin.project(self.s, n_patches, p_xb, lw.fc1_w, p_mlp, F, D, false);
            try self.ops.launchBiasGelu(self.s, p_mlp, lw.fc1_b, n_patches, F, dt);
            try self.lin.project(self.s, n_patches, p_mlp, lw.fc2_w, p_q, D, F, false);
            try self.ops.launchBiasResAdd(self.s, p_xa, p_q, lw.fc2_b, n_patches, D, dt);
        }

        try self.ops.launchPermute(self.s, p_xa, p_xb, p_inv, n_patches, D);
        try self.ops.launchLayerNorm(self.s, p_xb, self.weights.ln_post_w, self.weights.ln_post_b, p_xa, n_patches, D, cfg.layer_norm_eps, dt);

        var cur_ptr = p_xa;
        var cur_gh = gh;
        var cur_gw = gw;
        if (pool_factor == 2) {
            try self.ops.launchVideoPool(self.s, p_xa, p_xb, gh, gw, D, dt);
            cur_ptr = p_xb;
            cur_gh = gh / 2;
            cur_gw = gw / 2;
        }

        const out_tokens: u32 = (cur_gh / 2) * (cur_gw / 2);
        try self.ops.launchPixelShuffle(self.s, cur_ptr, p_mlp, cur_gh, cur_gw, D);

        try self.lin.project(self.s, out_tokens, p_mlp, self.weights.adapter_fc1_w, p_ad1, P, cfg.out_hidden_size, false);
        try self.ops.launchGelu(self.s, p_ad1, @as(u64, out_tokens) * @as(u64, P), dt);
        try self.lin.project(self.s, out_tokens, p_ad1, self.weights.adapter_fc2_w, p_ad2, P, P, false);
        try self.ops.launchGelu(self.s, p_ad2, @as(u64, out_tokens) * @as(u64, P), dt);
        try self.lin.project(self.s, out_tokens, p_ad2, self.weights.proj_w, p_mlp, H_txt, P, false);
        try self.ops.launchRmsNormWeightless(self.s, p_mlp, dst_dev, out_tokens, H_txt, cfg.perception_norm_eps, dt);

        try self.s.synchronize();
        return out_tokens;
    }

    /// Inject `count` encoded vision embeddings into the text engine's FP32 residual rows.
    pub fn embedOverrideF32(
        self: *const VisionTower,
        src_vis: u64,
        dst_residual: u64,
        count: u32,
        src_row: u32,
        dst_row: u32,
    ) !void {
        try self.ops.launchEmbedOverrideF32(
            self.s,
            src_vis,
            dst_residual,
            count,
            self.weights.config.text_hidden_size,
            src_row,
            dst_row,
            self.weights.dtype,
        );
    }
};

pub const VisSpan = struct {
    first: usize,
    rows: usize,
    src_dev: u64,
    src_row: u32,
};

pub const VisOverride = struct {
    ops: *const VisionOps,
    slot: usize,
    spans: []const VisSpan,
};

pub const SlotVision = struct {
    rows: ?cuda.DeviceBuffer = null,
    spans: []VisSpan = &.{},
    encoded: bool = false,

    pub fn clear(sv: *SlotVision, gpa: std.mem.Allocator) void {
        if (sv.rows) |*b| b.free();
        sv.rows = null;
        if (sv.spans.len > 0) gpa.free(sv.spans);
        sv.spans = &.{};
        sv.encoded = false;
    }

    pub fn encode(
        sv: *SlotVision,
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        vt: *VisionTower,
        s: *const lanes.Stream,
        from_pos: usize,
        hidden: usize,
        dt: cfg_mod.Dtype,
    ) !void {
        if (sv.encoded or s.images.len == 0) return;
        const p = s.prompt();
        var total_tokens: u32 = 0;
        var uncached_count: usize = 0;
        for (s.images) |img| {
            if (@as(usize, img.at) + img.tokens > p.len) return error.InvalidVisionGrid;
            if (img.at + img.tokens <= from_pos) continue;
            total_tokens += img.tokens;
            uncached_count += 1;
        }
        if (total_tokens == 0) {
            sv.encoded = true;
            return;
        }
        const elem: usize = dt.byteSize();
        var rows_buf = try cuda.DeviceBuffer.alloc(d, @as(usize, total_tokens) * hidden * elem);
        errdefer rows_buf.free();
        const spans = try gpa.alloc(VisSpan, uncached_count);
        errdefer gpa.free(spans);
        var row_cursor: u32 = 0;
        var sp_i: usize = 0;
        for (s.images) |img| {
            if (img.at + img.tokens <= from_pos) continue;
            const n_patches = img.gh * img.gw;
            const pool_factor: u32 = if (img.tokens * 4 == n_patches)
                1
            else if (img.tokens * 16 == n_patches)
                2
            else
                return error.InvalidVisionGrid;
            const dst_dev = rows_buf.ptr + @as(u64, row_cursor) * @as(u64, hidden) * @as(u64, elem);
            const got = try vt.encode(img.pixels, img.gh, img.gw, pool_factor, dst_dev);
            if (got != img.tokens) return error.InvalidVisionGrid;
            spans[sp_i] = .{ .first = img.at, .rows = img.tokens, .src_dev = rows_buf.ptr, .src_row = row_cursor };
            sp_i += 1;
            row_cursor += img.tokens;
        }
        sv.rows = rows_buf;
        sv.spans = spans;
        sv.encoded = true;
    }

    pub fn asOverride(sv: *const SlotVision, vt: ?*VisionTower, slot: usize) ?VisOverride {
        if (sv.spans.len == 0) return null;
        return .{ .ops = vt.?.ops, .slot = slot, .spans = sv.spans };
    }
};

pub fn applyOverride(
    stream: cuda.Stream,
    chains: anytype,
    residual: u64,
    h: u32,
    dt: cfg_mod.Dtype,
    vis: ?VisOverride,
) !void {
    const vo = vis orelse return;
    var chain_off: usize = 0;
    for (chains) |c| {
        if (c.slot == vo.slot) {
            const chunk_start: usize = @intCast(c.p0);
            const chunk_end: usize = chunk_start + c.tokens.len;
            for (vo.spans) |sp| {
                const ov_start = @max(chunk_start, sp.first);
                const ov_end = @min(chunk_end, sp.first + sp.rows);
                if (ov_start < ov_end) {
                    const count: u32 = @intCast(ov_end - ov_start);
                    const src_row: u32 = sp.src_row + @as(u32, @intCast(ov_start - sp.first));
                    const dst_row: u32 = @intCast(chain_off + (ov_start - chunk_start));
                    try vo.ops.launchEmbedOverrideF32(stream, sp.src_dev, residual, count, h, src_row, dst_row, dt);
                }
            }
        }
        chain_off += c.tokens.len;
    }
}
