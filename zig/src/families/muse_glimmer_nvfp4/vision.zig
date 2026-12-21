//! Native CUDA Vision Tower, Projector, and Image/Video Processor for Muse Glimmer 1.5.
//! Supports both:
//! - Default meta-models/Muse-Glimmer-1.5-30B-NVFP4 (MXFP8 attn/fc2 + NVFP4 fc1 + BF16 patch/norms/adapter/proj)
//! - DERISKED Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4 (pure BF16 vision tower + adapter/proj)
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const dense = @import("cuda_dense");
const weights_mod = @import("weights.zig");

const Allocator = std.mem.Allocator;
const Buffer = cuda.DeviceBuffer;
const Weight = cuda.qmmf.Weight;
const picture = core.picture;

pub const max_vision_layers: usize = 64;

pub const VisionConfig = struct {
    hidden_size: u32 = 1536,
    intermediate_size: u32 = 8960,
    num_attention_heads: u32 = 16,
    num_hidden_layers: u32 = 50,
    patch_size: u32 = 14,
    patch_temporal: u32 = 2,
    merge_size: u32 = 2,
    pos_emb_height: u32 = 32,
    pos_emb_width: u32 = 32,
    layer_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 10000.0,
    use_ij_pos_encoding: bool = true,
    video_compression_ratio: u32 = 4,

    out_hidden_size: u32 = 6144,
    projector_hidden_size: u32 = 4096,
    text_hidden_size: u32 = 6656,
    perception_norm_eps: f32 = 1e-5,

    image_token_id: u32 = 200092,
    video_token_id: u32 = 200091,

    image_mean: [3]f32 = .{ 0.5, 0.5, 0.5 },
    image_std: [3]f32 = .{ 0.5, 0.5, 0.5 },
    max_image_tokens: u32 = 4096,
    max_video_frame_tokens: u32 = 256,
    video_fps: f64 = 2.0,
    video_num_frames: u32 = 600,

    is_full_layer: [max_vision_layers]bool = defaultFullMask(),

    fn defaultFullMask() [max_vision_layers]bool {
        var m: [max_vision_layers]bool = @splat(false);
        for (0..50) |i| m[i] = ((i % 4 == 3) or (i == 49));
        return m;
    }

    pub fn headDim(self: VisionConfig) u32 {
        return self.hidden_size / self.num_attention_heads;
    }

    pub fn patchInputDim(self: VisionConfig) u32 {
        return self.patch_temporal * 3 * self.patch_size * self.patch_size;
    }

    pub fn videoPoolFactor(self: VisionConfig) u32 {
        return std.math.sqrt(self.video_compression_ratio);
    }

    fn getU32(obj: std.json.ObjectMap, key: []const u8, default: u32) u32 {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .integer => |i| if (i >= 0) @intCast(i) else default,
            .float => |f| if (f >= 0) @intFromFloat(f) else default,
            else => default,
        };
    }

    fn getF32(obj: std.json.ObjectMap, key: []const u8, default: f32) f32 {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => default,
        };
    }

    fn getF64(obj: std.json.ObjectMap, key: []const u8, default: f64) f64 {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => default,
        };
    }

    fn getBool(obj: std.json.ObjectMap, key: []const u8, default: bool) bool {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .bool => |b| b,
            else => default,
        };
    }

    fn getTriple(obj: std.json.ObjectMap, key: []const u8, default: [3]f32) [3]f32 {
        const v = obj.get(key) orelse return default;
        if (v != .array or v.array.items.len != 3) return default;
        var out = default;
        for (v.array.items, 0..) |item, i| {
            out[i] = switch (item) {
                .float => |f| @floatCast(f),
                .integer => |iv| @floatFromInt(iv),
                else => return default,
            };
        }
        return out;
    }

    pub fn loadFromDir(a: Allocator, io: std.Io, dir: []const u8) !?VisionConfig {
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(2 * 1024 * 1024));
        defer a.free(cfg_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, a, cfg_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadVisionConfig;
        const root = parsed.value.object;
        const vc_val = root.get("vision_config") orelse return null;
        if (vc_val != .object) return null;
        const vc = vc_val.object;

        var c: VisionConfig = .{};
        c.image_token_id = getU32(root, "image_token_id", c.image_token_id);
        c.video_token_id = getU32(root, "video_token_id", c.video_token_id);
        c.out_hidden_size = getU32(root, "out_hidden_size", c.out_hidden_size);
        c.projector_hidden_size = getU32(root, "projector_hidden_size", c.projector_hidden_size);

        if (root.get("text_config")) |tc_val| if (tc_val == .object) {
            c.text_hidden_size = getU32(tc_val.object, "hidden_size", c.text_hidden_size);
            c.perception_norm_eps = getF32(tc_val.object, "rms_norm_eps", c.perception_norm_eps);
        };

        c.hidden_size = getU32(vc, "hidden_size", c.hidden_size);
        c.intermediate_size = getU32(vc, "intermediate_size", c.intermediate_size);
        c.num_attention_heads = getU32(vc, "num_attention_heads", c.num_attention_heads);
        c.num_hidden_layers = getU32(vc, "num_hidden_layers", c.num_hidden_layers);
        c.patch_size = getU32(vc, "patch_size", c.patch_size);
        c.patch_temporal = getU32(vc, "patch_temporal", c.patch_temporal);
        c.merge_size = getU32(vc, "merge_size", c.merge_size);
        c.pos_emb_height = getU32(vc, "pos_emb_height", c.pos_emb_height);
        c.pos_emb_width = getU32(vc, "pos_emb_width", c.pos_emb_width);
        c.layer_norm_eps = getF32(vc, "layer_norm_eps", c.layer_norm_eps);
        c.use_ij_pos_encoding = getBool(vc, "use_ij_pos_encoding", c.use_ij_pos_encoding);
        c.video_compression_ratio = getU32(vc, "video_compression_ratio", c.video_compression_ratio);

        if (vc.get("rope_parameters")) |rp| if (rp == .object) {
            c.rope_theta = getF32(rp.object, "rope_theta", c.rope_theta);
        };

        if (c.num_hidden_layers == 0 or c.num_hidden_layers > max_vision_layers) return error.BadVisionConfig;
        if (c.hidden_size != c.num_attention_heads * 96) return error.UnsupportedVisionHeadDim;
        const pf = c.videoPoolFactor();
        if (pf == 0 or pf * pf != c.video_compression_ratio) return error.BadVisionConfig;

        if (vc.get("layer_types")) |lt| if (lt == .array) {
            if (lt.array.items.len != c.num_hidden_layers) return error.BadVisionConfig;
            for (lt.array.items, 0..) |item, i| {
                if (item != .string) return error.BadVisionConfig;
                c.is_full_layer[i] = std.mem.eql(u8, item.string, "full_attention");
            }
        };

        const proc_path = try std.fs.path.join(a, &.{ dir, "processor_config.json" });
        defer a.free(proc_path);
        const proc_bytes: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, proc_path, a, .limited(512 * 1024)) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        if (proc_bytes) |pb| {
            defer a.free(pb);
            if (std.json.parseFromSlice(std.json.Value, a, pb, .{})) |pp| {
                defer pp.deinit();
                if (pp.value == .object) {
                    if (pp.value.object.get("image_processor")) |ip| if (ip == .object) {
                        c.image_mean = getTriple(ip.object, "image_mean", c.image_mean);
                        c.image_std = getTriple(ip.object, "image_std", c.image_std);
                        c.max_image_tokens = getU32(ip.object, "max_image_tokens", c.max_image_tokens);
                    };
                    if (pp.value.object.get("video_processor")) |vp| if (vp == .object) {
                        c.max_video_frame_tokens = getU32(vp.object, "max_video_frame_tokens", c.max_video_frame_tokens);
                        c.video_fps = getF64(vp.object, "fps", c.video_fps);
                        c.video_num_frames = getU32(vp.object, "num_frames", c.video_num_frames);
                        c.video_compression_ratio = getU32(vp.object, "video_compression_ratio", c.video_compression_ratio);
                    };
                }
            } else |_| {}
        }

        return c;
    }
};

pub const PreparedImage = struct {
    pixels: []f32,
    gh: u32,
    gw: u32,
    tokens: u32,
    hash: u64,
};

pub const PreparedVideo = struct {
    groups: []PreparedImage,
    times: []f64,
    labels: []const []const u8,
};

pub const VideoIO = struct {
    pub const Sink = struct {
        ctx: *anyopaque,
        take_fn: *const fn (ctx: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void,

        pub fn take(self: *Sink, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
            return self.take_fn(self.ctx, k, rgb, w, h, stride);
        }
    };

    pub const Source = struct {
        frames: u64,
        rate_num: u64,
        rate_den: u64,
        width: u32,
        height: u32,
        ctx: *anyopaque,
        decode: *const fn (ctx: *anyopaque, indices: []const u32, sink: *Sink) anyerror!void,
    };
};

fn aspectRatioPreservingSize(height: u32, width: u32, factor: u32, max_tokens: u32) !struct { h: u32, w: u32 } {
    if (height == 0 or width == 0 or factor == 0 or max_tokens == 0) return error.ImageTooSmall;
    const hf: f64 = @floatFromInt(height);
    const wf: f64 = @floatFromInt(width);
    const ff: f64 = @floatFromInt(factor);
    const mt: f64 = @floatFromInt(max_tokens);

    var ideal_h = hf / ff;
    var ideal_w = wf / ff;
    const ratio = if (ideal_h > 0.0) ideal_w / ideal_h else 1.0;
    if (ideal_h * ideal_w > mt) {
        ideal_h = @sqrt(mt / ratio);
        ideal_w = ideal_h * ratio;
    }

    const h_opts = [2]i64{ @intFromFloat(@floor(ideal_h)), @intFromFloat(@ceil(ideal_h)) };
    const w_opts = [2]i64{ @intFromFloat(@floor(ideal_w)), @intFromFloat(@ceil(ideal_w)) };
    const target_ar = hf / wf;

    var best_h: u32 = 0;
    var best_w: u32 = 0;
    var best_err: f64 = std.math.inf(f64);
    var found = false;

    for (h_opts) |ch| {
        for (w_opts) |cw| {
            if (ch < 1 or cw < 1) continue;
            const uh: u64 = @intCast(ch);
            const uw: u64 = @intCast(cw);
            if (uh * uw > max_tokens) continue;
            const ar = @as(f64, @floatFromInt(uh)) / @as(f64, @floatFromInt(uw));
            const err = @abs(ar - target_ar);
            if (!found or err < best_err) {
                found = true;
                best_err = err;
                best_h = @intCast(uh);
                best_w = @intCast(uw);
            }
        }
    }

    if (!found) {
        best_h = @max(@as(u32, 1), @as(u32, @intFromFloat(@round(ideal_h))));
        best_w = @max(@as(u32, 1), @as(u32, @intFromFloat(@round(ideal_w))));
        while (@as(u64, best_h) * @as(u64, best_w) > max_tokens) {
            if (best_h >= best_w and best_h > 1) {
                best_h -= 1;
            } else if (best_w > 1) {
                best_w -= 1;
            } else break;
        }
    }

    return .{ .h = best_h * factor, .w = best_w * factor };
}

fn cutFrameNormalized(c: *const VisionConfig, planes: []const f32, gh: u32, gw: u32, out: []f32) void {
    const P: usize = c.patch_size;
    const th: usize = @as(usize, gh) * P;
    const tw: usize = @as(usize, gw) * P;
    var at: usize = 0;
    for (0..gh) |gy| {
        for (0..gw) |gx| {
            for (0..3) |ch| {
                const mean = c.image_mean[ch];
                const inv_std = 1.0 / c.image_std[ch];
                for (0..P) |py| {
                    const row = planes[(ch * th + gy * P + py) * tw + gx * P ..][0..P];
                    for (row, out[at..][0..P]) |v, *o| {
                        o.* = (v * (1.0 / 255.0) - mean) * inv_std;
                    }
                    at += P;
                }
            }
        }
    }
}

const VideoCollect = struct {
    a: Allocator,
    c: *const VisionConfig,
    gh: u32,
    gw: u32,
    width: u32,
    height: u32,
    patches: [][]f32,
    hashes: []u64,
    got: usize = 0,

    fn take(ctx: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
        const s: *VideoCollect = @ptrCast(@alignCast(ctx));
        if (k != s.got or k >= s.patches.len or w == 0 or h == 0 or stride < @as(usize, w) * 3) return error.BadVideo;
        if (w != s.width or h != s.height) return error.BadVideo;
        const end = std.math.add(usize, std.math.mul(usize, h - 1, stride) catch return error.BadVideo, @as(usize, w) * 3) catch return error.BadVideo;
        if (rgb.len < end) return error.BadVideo;

        const th = s.gh * s.c.patch_size;
        const tw = s.gw * s.c.patch_size;
        const planes = try s.a.alloc(f32, 3 * @as(usize, th) * @as(usize, tw));
        defer s.a.free(planes);
        try picture.resample.bicubicPlanes(s.a, .{ .pixels = rgb, .width = w, .height = h, .stride = stride }, tw, th, planes);

        const frame_pw: usize = 3 * @as(usize, s.c.patch_size) * @as(usize, s.c.patch_size);
        const out = try s.a.alloc(f32, @as(usize, s.gh) * @as(usize, s.gw) * frame_pw);
        cutFrameNormalized(s.c, planes, s.gh, s.gw, out);

        var id: u64 = 0x6d675f76;
        for (0..h) |y| id = std.hash.Wyhash.hash(id, rgb[y * stride ..][0 .. @as(usize, w) * 3]);
        s.patches[k] = out;
        s.hashes[k] = id;
        s.got += 1;
    }
};

fn sampleVideoIndices(a: Allocator, src: VideoIO.Source, fps: f64, cap: usize) ![]u32 {
    const rate = @as(f64, @floatFromInt(src.rate_num)) / @as(f64, @floatFromInt(src.rate_den));
    const duration = @as(f64, @floatFromInt(src.frames)) / rate;
    const whole: usize = @max(@as(usize, 1), @as(usize, @intFromFloat(@floor(duration * fps))));
    const want = @min(whole, cap);
    if (want == 0) return error.VideoTooLarge;
    const step = if (want == whole) 1.0 / fps else duration / @as(f64, @floatFromInt(want));

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    for (0..want) |k| {
        var idx: u64 = @intFromFloat(@floor(@as(f64, @floatFromInt(k)) * step * rate + 0.5));
        if (out.items.len > 0 and idx <= out.items[out.items.len - 1]) idx = out.items[out.items.len - 1] + 1;
        if (idx >= src.frames) break;
        try out.append(a, @intCast(idx));
    }
    if (out.items.len == 0) return error.VideoTooShort;
    return out.toOwnedSlice(a);
}

const LayerWeights = struct {
    norm1_w: u64,
    norm1_b: u64,
    q_w: Weight,
    q_b: u64,
    k_w: Weight,
    k_b: u64,
    v_w: Weight,
    v_b: u64,
    proj_w: Weight,
    proj_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    fc1_w: Weight,
    fc1_b: u64,
    fc2_w: Weight,
    fc2_b: u64,
};

pub const TowerLimits = struct {
    image_tokens: u32 = 65536,
    max_images: u32 = 50,
    video_tokens: u32 = 32768,
    max_videos: u32 = 4,
    max_frames: u32 = 600,
};

pub const Marks = struct {
    open: u32 = 200080,
    image: u32 = 200092,
    close: u32 = 200081,
};

pub const Tower = struct {
    pub const Limits = TowerLimits;
    pub const video = VideoIO;
    pub const default_image_tokens: u32 = 65536;
    pub const lazy_features = true;
    pub const part_type = "image_url";
    pub const video_time_first = true;
    pub const video_open: u32 = 200082;
    pub const video_close: u32 = 200083;
    pub const video_group_separator: u32 = 200087;

    gpa: Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    cfg: VisionConfig,
    marks: Marks,
    mark_ids: [3]u32,
    video_ids: ?[4]u32,
    limits: Limits,
    width: usize,

    mod: cuda.Module,
    lane: cuda.qmmf.Lane,
    patch_embed_fn: cuda.Function,
    layer_norm_fn: cuda.Function,
    rms_norm_weightless_fn: cuda.Function,
    add_bias_fn: cuda.Function,
    bias_gelu_fn: cuda.Function,
    gelu_fn: cuda.Function,
    bias_res_add_fn: cuda.Function,
    permute_fn: cuda.Function,
    rope2d_fn: cuda.Function,
    attn_fn: cuda.Function,
    video_pool_fn: cuda.Function,
    pixel_shuffle_fn: cuda.Function,

    weight_bufs: std.ArrayList(Buffer) = .empty,
    patch_w: u64 = 0, // bf16 [D, 1176]
    pos_emb: u64 = 0, // bf16 [1024, D]
    ln_pre_w: u64 = 0,
    ln_pre_b: u64 = 0,
    ln_post_w: u64 = 0,
    ln_post_b: u64 = 0,
    layers: []LayerWeights = &.{},
    adapter_fc1_w: Weight = undefined,
    adapter_fc2_w: Weight = undefined,
    proj_w: Weight = undefined,

    // Lazily grown GPU scratch buffers for one image/video group (up to cap_patches <= 16384).
    cap_patches: u32 = 0,
    scratch_bufs: std.ArrayList(Buffer) = .empty,
    pixels_buf: u64 = 0,
    x_a: u64 = 0,
    x_b: u64 = 0,
    q_buf: u64 = 0,
    k_buf: u64 = 0,
    v_buf: u64 = 0,
    mlp_buf: u64 = 0,
    ad1_buf: u64 = 0,
    ad2_buf: u64 = 0,
    perm_buf: u64 = 0,
    inv_perm_buf: u64 = 0,
    seg_bounds_buf: u64 = 0,
    cos_buf: u64 = 0,
    sin_buf: u64 = 0,
    part_buf: u64 = 0,
    part_bytes: usize = 0,

    fn allocWeight(self: *Tower, bytes: usize) !Buffer {
        const b = try Buffer.alloc(self.d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try self.weight_bufs.append(self.gpa, b);
        return b;
    }

    fn uploadRawBf16(self: *Tower, ck: *core.Checkpoint, name: []const u8, want_shape: []const usize) !u64 {
        const t = try ck.get(name);
        if (t.dtype != .bf16 or t.rank != want_shape.len) return error.UnexpectedVisionTensor;
        for (want_shape, 0..) |dim, i| if (t.shape[i] != dim) return error.UnexpectedVisionTensor;
        const b = try self.allocWeight(t.bytes.len);
        try b.upload(0, t.bytes);
        return b.ptr;
    }

    /// Upload a vision linear weight in BF16, MXFP8 (F8_E4M3 + UE8M0 weight_scale_inv), static FP8, or NVFP4.
    fn uploadLinear(
        self: *Tower,
        s: cuda.Stream,
        packer: *const cuda.modelopt.Packer,
        stage_c: Buffer,
        stage_s: Buffer,
        ck: *core.Checkpoint,
        module: []const u8,
        want_n: usize,
        want_k: usize,
    ) !Weight {
        var b0: [256]u8 = undefined;
        var b1: [256]u8 = undefined;
        const wt = try ck.get(try std.fmt.bufPrint(&b0, "{s}.weight", .{module}));
        if (wt.dtype == .bf16) {
            if (wt.rank != 2 or wt.shape[0] != want_n or wt.shape[1] != want_k) return error.UnexpectedVisionTensor;
            const np = cuda.nvfp4.padded(want_n);
            const dst = try self.allocWeight(np * want_k * 2);
            if (wt.bytes.len <= stage_c.len) {
                try stage_c.upload(0, wt.bytes);
                try packer.bf16Lane(s, stage_c.ptr, dst.ptr, want_n, want_k);
            } else {
                var tmp = try Buffer.alloc(self.d, wt.bytes.len);
                defer tmp.free();
                try tmp.upload(0, wt.bytes);
                try packer.bf16Lane(s, tmp.ptr, dst.ptr, want_n, want_k);
            }
            try s.synchronize();
            return cuda.modelopt.bf16Weight(dst.ptr, want_n, want_k);
        } else if (wt.dtype == .f8_e4m3) {
            if (wt.rank != 2 or wt.shape[0] != want_n or wt.shape[1] != want_k) return error.UnexpectedVisionTensor;
            const np = cuda.mxfp8.padded(want_n);
            const dst_codes = try self.allocWeight(np * want_k);
            try stage_c.upload(0, wt.bytes);
            try packer.fp8Lane(s, stage_c.ptr, dst_codes.ptr, want_n, want_k);
            try s.synchronize();
            if (ck.get(try std.fmt.bufPrint(&b1, "{s}.weight_scale_inv", .{module}))) |sc_t| {
                if (sc_t.dtype != .u8 or sc_t.rank != 2 or sc_t.shape[0] != want_n or sc_t.shape[1] * cuda.mxfp8.group != want_k) {
                    return error.UnexpectedVisionTensor;
                }
                const packed_sc = try self.gpa.alloc(u8, np * (want_k / cuda.mxfp8.group));
                defer self.gpa.free(packed_sc);
                cuda.mxfp8.packScales(packed_sc, sc_t.bytes, want_n, want_k);
                const dst_scales = try self.allocWeight(packed_sc.len);
                try dst_scales.upload(0, packed_sc);
                return cuda.mxfp8.weight(dst_codes.ptr, dst_scales.ptr, want_n, want_k);
            } else |_| {
                const sc_t = try ck.get(try std.fmt.bufPrint(&b1, "{s}.weight_scale", .{module}));
                if (sc_t.dtype != .f32 or sc_t.bytes.len < 4) return error.UnexpectedVisionTensor;
                const scale = std.mem.bytesToValue(f32, sc_t.bytes[0..4]);
                return cuda.modelopt.fp8Weight(dst_codes.ptr, scale, want_n, want_k);
            }
        } else if (wt.dtype == .u8) {
            const raw = try weights_mod.readNvfp4(ck, module);
            if (raw.n != want_n or raw.k != want_k) return error.UnexpectedVisionTensor;
            const np = cuda.nvfp4.padded(raw.n);
            const words_bytes = np / 64 * (raw.k / 64) * 512 * 4;
            const scales_bytes = np * (raw.k / 16);
            const dst_words = try self.allocWeight(words_bytes);
            const dst_scales = try self.allocWeight(scales_bytes);
            try stage_c.upload(0, raw.codes);
            try stage_s.upload(0, raw.scales);
            try packer.fp4Lane(s, stage_c.ptr, stage_s.ptr, dst_words.ptr, dst_scales.ptr, raw.n, raw.k);
            try s.synchronize();
            return cuda.nvfp4.weight(dst_words.ptr, dst_scales.ptr, raw.global, raw.n, raw.k);
        }
        return error.UnexpectedVisionTensor;
    }

    pub fn weightBytes(a: Allocator, io: std.Io, dir: []const u8) !u64 {
        const c = (try VisionConfig.loadFromDir(a, io, dir)) orelse return error.NoVisionTower;
        var ck = try core.Checkpoint.openModel(a, io, dir);
        defer ck.close();
        const pad = cuda.nvfp4.padded;
        const D: usize = c.hidden_size;
        const F: usize = c.intermediate_size;
        const P: usize = c.projector_hidden_size;
        const O: usize = c.out_hidden_size;
        const H_txt: usize = c.text_hidden_size;

        var total: u64 = @as(u64, D) * c.patchInputDim() * 2 +
            @as(u64, c.pos_emb_height) * c.pos_emb_width * D * 2 +
            4 * @as(u64, D) * 2 +
            @as(u64, pad(P)) * O * 2 +
            @as(u64, pad(P)) * P * 2 +
            @as(u64, pad(H_txt)) * P * 2;

        var is_bf16 = false;
        if (ck.get("model.vision_tower.layers.0.attn.q_proj.weight")) |t| {
            is_bf16 = (t.dtype == .bf16);
        } else |_| {}

        const per_layer: u64 = if (is_bf16)
            (4 * @as(u64, pad(D)) * D * 2 + @as(u64, pad(F)) * D * 2 + @as(u64, pad(D)) * F * 2 + (8 * @as(u64, D) + 2 * @as(u64, F)) * 2)
        else
            (4 * (@as(u64, pad(D)) * D + @as(u64, pad(D)) * (D / 32)) +
                (@as(u64, pad(F)) * (D / 2) + @as(u64, pad(F)) * (D / 16)) +
                (@as(u64, pad(D)) * F + @as(u64, pad(D)) * (F / 32)) +
                (8 * @as(u64, D) + 2 * @as(u64, F)) * 2);
        total += @as(u64, c.num_hidden_layers) * per_layer;
        return total;
    }

    pub fn openBytes(_: Allocator, _: std.Io, _: []const u8) !u64 {
        // Reserve modest scratch for typical images (~160 MiB); large 4K images grow lazily.
        return 160 << 20;
    }

    pub fn open(gpa: Allocator, io: std.Io, ctx: *const cuda.Context, s: cuda.Stream, dir: []const u8, limits: Limits) !*Tower {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const c = (try VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.NoVisionTower;
        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();

        var mod = try cuda.Module.load(ctx.d, cuda.kernels.muse_glimmer);
        errdefer mod.unload();
        const cap = ctx.d.currentCapability() catch 90;
        var lane = try cuda.qmmf.Lane.load(ctx.d, cap / 10);
        errdefer lane.unload();
        lane.loadPrompt(ctx.d) catch {};

        const t = try gpa.create(Tower);
        errdefer gpa.destroy(t);
        t.* = .{
            .gpa = gpa,
            .io = io,
            .d = ctx.d,
            .cfg = c,
            .marks = .{ .open = 200080, .image = c.image_token_id, .close = 200081 },
            .mark_ids = .{ 200080, c.image_token_id, 200081 },
            .video_ids = .{ video_open, c.video_token_id, video_group_separator, video_close },
            .limits = limits,
            .width = c.text_hidden_size,
            .mod = mod,
            .lane = lane,
            .patch_embed_fn = try mod.function("tf_mg_vis_patch_embed"),
            .layer_norm_fn = try mod.function("tf_mg_vis_layer_norm"),
            .rms_norm_weightless_fn = try mod.function("tf_mg_vis_rms_norm_weightless"),
            .add_bias_fn = try mod.function("tf_mg_vis_add_bias"),
            .bias_gelu_fn = try mod.function("tf_mg_vis_bias_gelu"),
            .gelu_fn = try mod.function("tf_mg_vis_gelu"),
            .bias_res_add_fn = try mod.function("tf_mg_vis_bias_res_add"),
            .permute_fn = try mod.function("tf_mg_vis_permute"),
            .rope2d_fn = try mod.function("tf_mg_vis_rope2d"),
            .attn_fn = try mod.function("tf_mg_vis_attn"),
            .video_pool_fn = try mod.function("tf_mg_vis_video_pool"),
            .pixel_shuffle_fn = try mod.function("tf_mg_vis_pixel_shuffle"),
        };
        errdefer t.deinit();

        var packer = try cuda.modelopt.Packer.load(ctx.d);
        defer packer.unload();

        const D: usize = c.hidden_size;
        const F: usize = c.intermediate_size;
        const P: usize = c.projector_hidden_size;
        const O: usize = c.out_hidden_size;
        const H_txt: usize = c.text_hidden_size;
        const max_stage = @max(@max(F * D * 2, H_txt * P * 2), P * O * 2);
        var stage_c = try Buffer.alloc(ctx.d, max_stage);
        defer stage_c.free();
        var stage_s = try Buffer.alloc(ctx.d, F * (D / 16));
        defer stage_s.free();

        t.patch_w = try t.uploadRawBf16(&ck, "model.vision_tower.patch_embedder.patch_embedding.weight", &.{ D, c.patchInputDim() });
        t.pos_emb = try t.uploadRawBf16(&ck, "model.vision_tower.patch_embedder.position_embedding_table.weight", &.{ @as(usize, c.pos_emb_height) * c.pos_emb_width, D });
        t.ln_pre_w = try t.uploadRawBf16(&ck, "model.vision_tower.ln_pre.weight", &.{D});
        t.ln_pre_b = try t.uploadRawBf16(&ck, "model.vision_tower.ln_pre.bias", &.{D});
        t.ln_post_w = try t.uploadRawBf16(&ck, "model.vision_tower.ln_post.weight", &.{D});
        t.ln_post_b = try t.uploadRawBf16(&ck, "model.vision_tower.ln_post.bias", &.{D});

        t.layers = try gpa.alloc(LayerWeights, c.num_hidden_layers);
        var pbuf: [160]u8 = undefined;
        var nbuf: [192]u8 = undefined;
        for (t.layers, 0..) |*l, i| {
            const pfx = try std.fmt.bufPrint(&pbuf, "model.vision_tower.layers.{d}", .{i});
            l.* = .{
                .norm1_w = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.norm1.weight", .{pfx}), &.{D}),
                .norm1_b = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.norm1.bias", .{pfx}), &.{D}),
                .q_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.q_proj", .{pfx}), D, D),
                .q_b = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.q_proj.bias", .{pfx}), &.{D}),
                .k_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.k_proj", .{pfx}), D, D),
                .k_b = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.k_proj.bias", .{pfx}), &.{D}),
                .v_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.v_proj", .{pfx}), D, D),
                .v_b = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.v_proj.bias", .{pfx}), &.{D}),
                .proj_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.proj", .{pfx}), D, D),
                .proj_b = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.proj.bias", .{pfx}), &.{D}),
                .norm2_w = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.norm2.weight", .{pfx}), &.{D}),
                .norm2_b = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.norm2.bias", .{pfx}), &.{D}),
                .fc1_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nbuf, "{s}.mlp.fc1", .{pfx}), F, D),
                .fc1_b = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.mlp.fc1.bias", .{pfx}), &.{F}),
                .fc2_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nbuf, "{s}.mlp.fc2", .{pfx}), D, F),
                .fc2_b = try t.uploadRawBf16(&ck, try std.fmt.bufPrint(&nbuf, "{s}.mlp.fc2.bias", .{pfx}), &.{D}),
            };
        }

        t.adapter_fc1_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, "model.vision_adapter.fc1", P, O);
        t.adapter_fc2_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, "model.vision_adapter.fc2", P, P);
        t.proj_w = try t.uploadLinear(s, &packer, stage_c, stage_s, &ck, "model.vision_projection", H_txt, P);

        std.log.info("muse_glimmer: loaded vision tower ({d} layers, D={d}, F={d}, attn={s}, fc1={s}, fc2={s}, max_images={d}, image_tokens={d})", .{
            c.num_hidden_layers,
            D,
            F,
            @tagName(t.layers[0].q_w.mode),
            @tagName(t.layers[0].fc1_w.mode),
            @tagName(t.layers[0].fc2_w.mode),
            limits.max_images,
            limits.image_tokens,
        });
        return t;
    }

    fn freeScratch(self: *Tower) void {
        for (self.scratch_bufs.items) |*b| b.free();
        self.scratch_bufs.clearRetainingCapacity();
        self.cap_patches = 0;
        self.part_bytes = 0;
    }

    pub fn deinit(self: *Tower) void {
        self.freeScratch();
        self.scratch_bufs.deinit(self.gpa);
        for (self.weight_bufs.items) |*b| b.free();
        self.weight_bufs.deinit(self.gpa);
        if (self.layers.len > 0) self.gpa.free(self.layers);
        self.lane.unload();
        self.mod.unload();
        self.gpa.destroy(self);
    }

    fn allocScratch(self: *Tower, bytes: usize) !u64 {
        const b = try Buffer.alloc(self.d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try self.scratch_bufs.append(self.gpa, b);
        return b.ptr;
    }

    fn ensureScratch(self: *Tower, n_patches: u32) !void {
        if (n_patches <= self.cap_patches) return;
        self.freeScratch();
        const cap: u32 = @max(n_patches, 1024);
        const cap_tok: usize = @max(@as(usize, 1), @as(usize, cap) / 4);
        const D: usize = self.cfg.hidden_size;
        const F: usize = self.cfg.intermediate_size;
        const K_p: usize = self.cfg.patchInputDim();
        const P: usize = self.cfg.projector_hidden_size;
        const H_txt: usize = self.cfg.text_hidden_size;
        const half_d: usize = self.cfg.headDim() / 2;

        // Compute max lane partBytes across all vision GEMM shapes for up to `cap` rows.
        var max_part: usize = 256;
        const check_weights = [_]Weight{
            self.layers[0].q_w,
            self.layers[0].fc1_w,
            self.layers[0].fc2_w,
            self.adapter_fc1_w,
            self.adapter_fc2_w,
            self.proj_w,
        };
        for (check_weights) |w| {
            max_part = @max(max_part, self.lane.partBytes(cap, w));
        }

        errdefer self.freeScratch();
        self.pixels_buf = try self.allocScratch(@as(usize, cap) * K_p * 4);
        self.x_a = try self.allocScratch(@as(usize, cap) * D * 2);
        self.x_b = try self.allocScratch(@as(usize, cap) * D * 2);
        self.q_buf = try self.allocScratch(@as(usize, cap) * D * 2);
        self.k_buf = try self.allocScratch(@as(usize, cap) * D * 2);
        self.v_buf = try self.allocScratch(@as(usize, cap) * D * 2);
        self.mlp_buf = try self.allocScratch(@max(@as(usize, cap) * F * 2, cap_tok * @max(self.cfg.out_hidden_size, H_txt) * 2));
        self.ad1_buf = try self.allocScratch(cap_tok * P * 2);
        self.ad2_buf = try self.allocScratch(cap_tok * P * 2);
        self.perm_buf = try self.allocScratch(@as(usize, cap) * 4);
        self.inv_perm_buf = try self.allocScratch(@as(usize, cap) * 4);
        self.seg_bounds_buf = try self.allocScratch(@as(usize, cap) * 8);
        self.cos_buf = try self.allocScratch(@as(usize, cap) * half_d * 4);
        self.sin_buf = try self.allocScratch(@as(usize, cap) * half_d * 4);
        self.part_buf = try self.allocScratch(max_part);
        self.part_bytes = max_part;
        self.cap_patches = cap;
    }

    pub fn prepare(self: *Tower, a: Allocator, bytes: []const u8, max_tokens: u32) !PreparedImage {
        // Use a dedicated temporary arena for decode/resize/normalize scratch so 50-image batches
        // do not pin ~1-2.5 GiB of dead intermediate buffers on the HTTP request arena (0056).
        var scratch = std.heap.ArenaAllocator.init(self.gpa);
        defer scratch.deinit();
        const tmp = scratch.allocator();

        var rgb = try picture.decode(self.io, tmp, bytes);
        defer rgb.deinit(tmp);
        const cap_tokens = @min(max_tokens, self.cfg.max_image_tokens);
        const factor = self.cfg.patch_size * self.cfg.merge_size;
        const sz = try aspectRatioPreservingSize(@intCast(rgb.height), @intCast(rgb.width), factor, cap_tokens);
        const gh = sz.h / self.cfg.patch_size;
        const gw = sz.w / self.cfg.patch_size;
        const tokens = (gh / self.cfg.merge_size) * (gw / self.cfg.merge_size);

        const planes = try tmp.alloc(f32, 3 * @as(usize, sz.h) * @as(usize, sz.w));
        try picture.resample.bicubicPlanes(tmp, .of(rgb.pixels, rgb.width, rgb.height), sz.w, sz.h, planes);

        const patch_count: usize = @as(usize, gh) * @as(usize, gw);
        const frame_pw: usize = 3 * @as(usize, self.cfg.patch_size) * @as(usize, self.cfg.patch_size);
        const single = try tmp.alloc(f32, patch_count * frame_pw);
        cutFrameNormalized(&self.cfg, planes, gh, gw, single);

        const pt: usize = self.cfg.patch_temporal;
        const pixels = try a.alloc(f32, patch_count * pt * frame_pw);
        for (0..patch_count) |p| {
            const src = single[p * frame_pw ..][0..frame_pw];
            for (0..pt) |ti| {
                @memcpy(pixels[(p * pt + ti) * frame_pw ..][0..frame_pw], src);
            }
        }

        return .{
            .pixels = pixels,
            .gh = gh,
            .gw = gw,
            .tokens = tokens,
            .hash = picture.identity.withGrid(picture.identity.ofBytes(0x6d675f69, bytes), .{ gh, gw }),
        };
    }

    pub fn prepareVideo(self: *const Tower, a: Allocator, src: video.Source, max_tokens: u32, max_frames: u32) !PreparedVideo {
        const c = &self.cfg;
        if (c.patch_temporal != 2 or src.width == 0 or src.height == 0 or src.frames == 0 or src.rate_num == 0 or src.rate_den == 0 or max_frames == 0) {
            return error.BadVideo;
        }
        if (src.frames > std.math.maxInt(i32) or src.rate_num > std.math.maxInt(i32) or src.rate_den > std.math.maxInt(i32)) {
            return error.BadVideo;
        }
        picture.fits(src.width, src.height) catch return error.VideoTooLarge;
        const duration = @as(f64, @floatFromInt(src.frames)) * @as(f64, @floatFromInt(src.rate_den)) / @as(f64, @floatFromInt(src.rate_num));
        if (duration > 3600.0) return error.VideoTooLarge;

        const pool_factor = c.videoPoolFactor();
        const factor = c.patch_size * c.merge_size * pool_factor;
        const frame_budget = @min(c.max_video_frame_tokens, max_tokens);
        const sz = aspectRatioPreservingSize(src.height, src.width, factor, frame_budget) catch return error.VideoTooLarge;
        const gh = sz.h / c.patch_size;
        const gw = sz.w / c.patch_size;
        const denom = c.merge_size * pool_factor;
        const per_group: u32 = (gh / denom) * (gw / denom);
        if (per_group == 0 or max_tokens < per_group) return error.VideoTooLarge;

        const max_groups_by_tokens: usize = @intCast(max_tokens / per_group);
        const cap_frames = @min(@min(@as(usize, max_frames), @as(usize, c.video_num_frames)), max_groups_by_tokens * 2);
        if (cap_frames == 0) return error.VideoTooLarge;

        var scratch = std.heap.ArenaAllocator.init(a);
        defer scratch.deinit();
        const tmp = scratch.allocator();

        const indices = try sampleVideoIndices(tmp, src, c.video_fps, cap_frames);
        const n = indices.len;

        var col: VideoCollect = .{
            .a = tmp,
            .c = c,
            .gh = gh,
            .gw = gw,
            .width = src.width,
            .height = src.height,
            .patches = try tmp.alloc([]f32, n),
            .hashes = try tmp.alloc(u64, n),
        };
        var sink: video.Sink = .{ .ctx = &col, .take_fn = VideoCollect.take };
        try src.decode(src.ctx, indices, &sink);
        if (col.got != n) return error.BadVideo;

        const num_groups = (n + 1) / 2;
        const patch_count: usize = @as(usize, gh) * @as(usize, gw);
        const frame_pw: usize = 3 * @as(usize, c.patch_size) * @as(usize, c.patch_size);

        const groups = try a.alloc(PreparedImage, num_groups);
        errdefer a.free(groups);
        const times = try a.alloc(f64, num_groups);
        errdefer a.free(times);
        const labels = try a.alloc([]const u8, num_groups);
        errdefer a.free(labels);

        var made: usize = 0;
        errdefer for (groups[0..made], labels[0..made]) |g, l| {
            a.free(g.pixels);
            a.free(l);
        };

        const rate = @as(f64, @floatFromInt(src.rate_num)) / @as(f64, @floatFromInt(src.rate_den));
        for (groups, times, labels, 0..) |*g, *ts, *lbl, gi| {
            const first = gi * 2;
            const second = if (first + 1 < n) first + 1 else first;
            const px = try a.alloc(f32, patch_count * 2 * frame_pw);
            errdefer a.free(px);
            for (0..patch_count) |p| {
                @memcpy(px[p * 2 * frame_pw ..][0..frame_pw], col.patches[first][p * frame_pw ..][0..frame_pw]);
                @memcpy(px[p * 2 * frame_pw + frame_pw ..][0..frame_pw], col.patches[second][p * frame_pw ..][0..frame_pw]);
            }
            const ids = [2]u64{ col.hashes[first], col.hashes[second] };
            const hash = picture.identity.withGrid(picture.identity.ofBytes(0x6d675f76, std.mem.asBytes(&ids)), .{ gh, gw });
            g.* = .{
                .pixels = px,
                .gh = gh,
                .gw = gw,
                .tokens = per_group,
                .hash = hash,
            };
            const t_sec = @as(f64, @floatFromInt(indices[first])) / rate;
            ts.* = t_sec;
            lbl.* = try std.fmt.allocPrint(a, "Time: {d:.1}s", .{t_sec});
            made += 1;
        }

        return .{ .groups = groups, .times = times, .labels = labels };
    }

    fn launch(f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: usize, args: *cuda.Args) !void {
        try cuda.launch.launch(f, .{
            .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) },
            .block = .{ .x = @intCast(block) },
        }, s, args);
    }

    fn layerNorm(self: *const Tower, s: cuda.Stream, x: u64, w: u64, b: u64, y: u64, rows: u32, D: u32) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w);
        a.add(b);
        a.add(y);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(D)));
        a.add(self.cfg.layer_norm_eps);
        try launch(self.layer_norm_fn, s, .{ rows, 1, 1 }, 256, &a);
    }

    fn addBias(self: *const Tower, s: cuda.Stream, y: u64, b: u64, rows: u32, D: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(D)));
        try launch(self.add_bias_fn, s, .{ (D + 255) / 256, rows, 1 }, 256, &a);
    }

    fn biasGelu(self: *const Tower, s: cuda.Stream, y: u64, b: u64, rows: u32, D: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(D)));
        try launch(self.bias_gelu_fn, s, .{ (D + 255) / 256, rows, 1 }, 256, &a);
    }

    fn gelu(self: *const Tower, s: cuda.Stream, y: u64, rows: u32, D: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(D)));
        try launch(self.gelu_fn, s, .{ (D + 255) / 256, rows, 1 }, 256, &a);
    }

    fn biasResAdd(self: *const Tower, s: cuda.Stream, res: u64, upd: u64, b: u64, rows: u32, D: u32) !void {
        var a: cuda.Args = .{};
        a.add(res);
        a.add(upd);
        a.add(b);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(D)));
        try launch(self.bias_res_add_fn, s, .{ (D + 255) / 256, rows, 1 }, 256, &a);
    }

    fn matmul(self: *const Tower, s: cuda.Stream, x: u64, rows: usize, w: Weight, y: u64) !void {
        const need = self.lane.partBytes(rows, w);
        if (need > self.part_bytes) return error.LanePartTooSmall;
        try self.lane.matmul(s, x, w.k, rows, w, y, self.part_buf);
    }

    /// Encode one image (pool_factor=1) or video group (pool_factor=2) into `out` [im.tokens, 6656] bf16.
    pub fn encode(self: *Tower, s: cuda.Stream, im: *const dense.recipe.Image, out: u64, tap: ?dense.recipe.Tap) !void {
        _ = tap;
        const gh = im.gh;
        const gw = im.gw;
        if (gh == 0 or gw == 0) return error.InvalidVisionGrid;
        const n_patches: u32 = gh * gw;
        const pool_factor: u32 = if (im.tokens * 4 == n_patches)
            1
        else if (im.tokens * 16 == n_patches)
            2
        else
            return error.InvalidVisionGrid;

        const denom = self.cfg.merge_size * pool_factor;
        if (gh % denom != 0 or gw % denom != 0) return error.InvalidVisionGrid;
        const K_p = self.cfg.patchInputDim();
        if (im.pixels.len != @as(usize, n_patches) * @as(usize, K_p)) return error.InvalidVisionPixels;

        try self.ensureScratch(n_patches);

        // Build 32x32 sparse window permutation, inverse permutation, bounds, and 1-indexed 2D RoPE on host.
        const perm = try self.gpa.alloc(u32, n_patches);
        defer self.gpa.free(perm);
        const inv_perm = try self.gpa.alloc(u32, n_patches);
        defer self.gpa.free(inv_perm);
        const bounds = try self.gpa.alloc([2]u32, n_patches);
        defer self.gpa.free(bounds);

        const win_h = self.cfg.pos_emb_height;
        const win_w = self.cfg.pos_emb_width;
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

        const half_d: usize = self.cfg.headDim() / 2;
        const quarter_d: usize = half_d / 2;
        var inv_freq: [24]f64 = undefined;
        const theta: f64 = @floatCast(self.cfg.rope_theta);
        for (0..quarter_d) |j| {
            const exp = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half_d));
            inv_freq[j] = 1.0 / std.math.pow(f64, theta, exp);
        }
        const cos_host = try self.gpa.alloc(f32, @as(usize, n_patches) * half_d);
        defer self.gpa.free(cos_host);
        const sin_host = try self.gpa.alloc(f32, @as(usize, n_patches) * half_d);
        defer self.gpa.free(sin_host);
        for (0..n_patches) |p| {
            const orig = perm[p];
            const h_id: f64 = @floatFromInt((orig / gw) + 1);
            const w_id: f64 = @floatFromInt((orig % gw) + 1);
            const base = p * half_d;
            for (0..quarter_d) |j| {
                const aw = w_id * inv_freq[j];
                cos_host[base + j] = @floatCast(@cos(aw));
                sin_host[base + j] = @floatCast(@sin(aw));
                const ah = h_id * inv_freq[j];
                cos_host[base + quarter_d + j] = @floatCast(@cos(ah));
                sin_host[base + quarter_d + j] = @floatCast(@sin(ah));
            }
        }

        // Upload host arrays before launching (wait for any prior image on stream `s` first).
        try s.synchronize();
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(self.pixels_buf, std.mem.sliceAsBytes(im.pixels).ptr, im.pixels.len * 4), "cuMemcpyHtoD");
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(self.perm_buf, std.mem.sliceAsBytes(perm).ptr, perm.len * 4), "cuMemcpyHtoD");
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(self.inv_perm_buf, std.mem.sliceAsBytes(inv_perm).ptr, inv_perm.len * 4), "cuMemcpyHtoD");
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(self.seg_bounds_buf, std.mem.sliceAsBytes(bounds).ptr, bounds.len * 8), "cuMemcpyHtoD");
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(self.cos_buf, std.mem.sliceAsBytes(cos_host).ptr, cos_host.len * 4), "cuMemcpyHtoD");
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(self.sin_buf, std.mem.sliceAsBytes(sin_host).ptr, sin_host.len * 4), "cuMemcpyHtoD");

        const D = self.cfg.hidden_size;
        const F = self.cfg.intermediate_size;
        const P = self.cfg.projector_hidden_size;
        const H_txt = self.cfg.text_hidden_size;

        // 1. Patch embedding + bilinear interpolated 2D pos embedding -> x_a.
        {
            var a: cuda.Args = .{};
            a.add(self.pixels_buf);
            a.add(self.patch_w);
            a.add(self.pos_emb);
            a.add(self.x_a);
            a.add(@as(c_int, @intCast(n_patches)));
            a.add(@as(c_int, @intCast(K_p)));
            a.add(@as(c_int, @intCast(D)));
            a.add(@as(c_int, @intCast(gh)));
            a.add(@as(c_int, @intCast(gw)));
            a.add(@as(c_int, @intCast(self.cfg.pos_emb_height)));
            a.add(@as(c_int, @intCast(self.cfg.pos_emb_width)));
            a.add(@as(c_int, @intFromBool(self.cfg.use_ij_pos_encoding)));
            try launch(self.patch_embed_fn, s, .{ (D + 3) / 4, n_patches, 1 }, 128, &a);
        }

        // 2. ln_pre: x_a -> x_b.
        try self.layerNorm(s, self.x_a, self.ln_pre_w, self.ln_pre_b, self.x_b, n_patches, D);

        // 3. Permute into 32x32 window order: x_b -> x_a.
        {
            var a: cuda.Args = .{};
            a.add(self.x_b);
            a.add(self.x_a);
            a.add(self.perm_buf);
            a.add(@as(c_int, @intCast(n_patches)));
            a.add(@as(c_int, @intCast(D)));
            try launch(self.permute_fn, s, .{ ((D >> 2) + 255) / 256, n_patches, 1 }, 256, &a);
        }

        // 4. 50 ViT blocks.
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.headDim())));
        for (self.layers, 0..) |lw, li| {
            try self.layerNorm(s, self.x_a, lw.norm1_w, lw.norm1_b, self.x_b, n_patches, D);

            try self.matmul(s, self.x_b, n_patches, lw.q_w, self.q_buf);
            try self.addBias(s, self.q_buf, lw.q_b, n_patches, D);
            try self.matmul(s, self.x_b, n_patches, lw.k_w, self.k_buf);
            try self.addBias(s, self.k_buf, lw.k_b, n_patches, D);
            try self.matmul(s, self.x_b, n_patches, lw.v_w, self.v_buf);
            try self.addBias(s, self.v_buf, lw.v_b, n_patches, D);

            {
                var a: cuda.Args = .{};
                a.add(self.q_buf);
                a.add(self.k_buf);
                a.add(self.cos_buf);
                a.add(self.sin_buf);
                a.add(@as(c_int, @intCast(n_patches)));
                a.add(@as(c_int, @intCast(self.cfg.num_attention_heads)));
                a.add(@as(c_int, @intCast(self.cfg.headDim())));
                a.add(@as(c_int, @intCast(half_d)));
                try launch(self.rope2d_fn, s, .{ (self.cfg.num_attention_heads * half_d + 255) / 256, n_patches, 1 }, 256, &a);
            }

            {
                var a: cuda.Args = .{};
                a.add(self.q_buf);
                a.add(self.k_buf);
                a.add(self.v_buf);
                a.add(self.x_b);
                a.add(self.seg_bounds_buf);
                a.add(@as(c_int, @intCast(n_patches)));
                a.add(@as(c_int, @intCast(self.cfg.num_attention_heads)));
                a.add(@as(c_int, @intFromBool(self.cfg.is_full_layer[li])));
                a.add(sm_scale);
                try launch(self.attn_fn, s, .{ self.cfg.num_attention_heads, (n_patches + 3) / 4, 1 }, 128, &a);
            }

            try self.matmul(s, self.x_b, n_patches, lw.proj_w, self.q_buf);
            try self.biasResAdd(s, self.x_a, self.q_buf, lw.proj_b, n_patches, D);

            try self.layerNorm(s, self.x_a, lw.norm2_w, lw.norm2_b, self.x_b, n_patches, D);

            try self.matmul(s, self.x_b, n_patches, lw.fc1_w, self.mlp_buf);
            try self.biasGelu(s, self.mlp_buf, lw.fc1_b, n_patches, F);
            try self.matmul(s, self.mlp_buf, n_patches, lw.fc2_w, self.q_buf);
            try self.biasResAdd(s, self.x_a, self.q_buf, lw.fc2_b, n_patches, D);
        }

        // 5. Unpermute back to raster (gh, gw): x_a -> x_b.
        {
            var a: cuda.Args = .{};
            a.add(self.x_a);
            a.add(self.x_b);
            a.add(self.inv_perm_buf);
            a.add(@as(c_int, @intCast(n_patches)));
            a.add(@as(c_int, @intCast(D)));
            try launch(self.permute_fn, s, .{ ((D >> 2) + 255) / 256, n_patches, 1 }, 256, &a);
        }

        // 6. ln_post: x_b -> x_a.
        try self.layerNorm(s, self.x_b, self.ln_post_w, self.ln_post_b, self.x_a, n_patches, D);

        // 7. Optional video 2x2 spatial average pooling: x_a -> x_b.
        var cur_ptr = self.x_a;
        var cur_gh = gh;
        var cur_gw = gw;
        if (pool_factor == 2) {
            const oh = gh / 2;
            const ow = gw / 2;
            var a: cuda.Args = .{};
            a.add(self.x_a);
            a.add(self.x_b);
            a.add(@as(c_int, @intCast(gh)));
            a.add(@as(c_int, @intCast(gw)));
            a.add(@as(c_int, @intCast(D)));
            try launch(self.video_pool_fn, s, .{ (D + 255) / 256, oh * ow, 1 }, 256, &a);
            cur_ptr = self.x_b;
            cur_gh = oh;
            cur_gw = ow;
        }

        // 8. 2x2 channel-major pixel shuffle -> mlp_buf [out_tokens, 6144].
        const out_tokens: u32 = (cur_gh / 2) * (cur_gw / 2);
        if (out_tokens != im.tokens) return error.InvalidVisionGrid;
        {
            var a: cuda.Args = .{};
            a.add(cur_ptr);
            a.add(self.mlp_buf);
            a.add(@as(c_int, @intCast(cur_gh)));
            a.add(@as(c_int, @intCast(cur_gw)));
            a.add(@as(c_int, @intCast(D)));
            try launch(self.pixel_shuffle_fn, s, .{ (D + 255) / 256, out_tokens, 1 }, 256, &a);
        }

        // 9. vision_adapter.fc1 [6144 -> 4096] + GELU -> ad1_buf.
        try self.matmul(s, self.mlp_buf, out_tokens, self.adapter_fc1_w, self.ad1_buf);
        try self.gelu(s, self.ad1_buf, out_tokens, P);

        // 10. vision_adapter.fc2 [4096 -> 4096] + GELU -> ad2_buf.
        try self.matmul(s, self.ad1_buf, out_tokens, self.adapter_fc2_w, self.ad2_buf);
        try self.gelu(s, self.ad2_buf, out_tokens, P);

        // 11. vision_projection [4096 -> 6656] -> mlp_buf.
        try self.matmul(s, self.ad2_buf, out_tokens, self.proj_w, self.mlp_buf);

        // 12. perception_emb_norm (weightless RMSNorm eps=1e-5) -> out [out_tokens, 6656].
        {
            var a: cuda.Args = .{};
            a.add(self.mlp_buf);
            a.add(out);
            a.add(@as(c_int, @intCast(out_tokens)));
            a.add(@as(c_int, @intCast(H_txt)));
            a.add(self.cfg.perception_norm_eps);
            try launch(self.rms_norm_weightless_fn, s, .{ out_tokens, 1, 1 }, 256, &a);
        }

        try s.synchronize();
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.NoVisionTower => "this Muse Glimmer checkpoint has no vision_config; serve without --vision",
            error.BadVisionConfig, error.UnsupportedVisionHeadDim => "Muse Glimmer vision_config is invalid or unsupported",
            error.UnexpectedVisionTensor => "Muse Glimmer vision checkpoint tensors did not match expected layout",
            error.InvalidVisionGrid, error.InvalidVisionPixels => "image or video grid did not match Muse Glimmer vision dimensions",
            error.ImageTooSmall => "the visual-token budget is too small for this image",
            error.VideoTooShort => "video is too short to sample a frame",
            error.VideoTooLarge => "video exceeds the visual-token or frame budget",
            error.BadVideo => "video stream could not be decoded",
            else => null,
        };
    }
};
