//! Official Lightricks LTX-2.5 checkpoint discovery and typed safetensors access.
const std = @import("std");
const st = @import("core").safetensors;

pub const distilled_transformer_rel = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors";
pub const dev_transformer_rel = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors";
pub const text_encoder_rel = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors";
pub const video_vae_conv_rel = "vae/ltx-2.5-video-vae-conv-bf16.safetensors";
pub const video_vae_diff_rel = "vae/ltx-2.5-video-vae-bf16.safetensors";
pub const audio_vae_rel = "vae/ltx-2.5-audio-vae-bf16.safetensors";
pub const spatial_upscaler_rel = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";

pub const Variant = enum {
    auto,
    distilled,
    dev,
};

pub const DiscoveryError = error{
    MissingTransformer,
    UnsupportedDevVariant,
    MissingTextEncoder,
    MissingVideoVae,
    MissingAudioVae,
    MissingSpatialUpscaler,
    OutOfMemory,
};

pub const TensorError = error{
    MissingTensor,
    UnexpectedDType,
    UnexpectedShape,
};

/// Discovered file paths for an official LTX-2.5 checkpoint directory.
pub const Layout = struct {
    allocator: std.mem.Allocator,
    variant: Variant,
    transformer: []const u8,
    text_encoder: []const u8,
    video_vae_conv: ?[]const u8,
    video_vae_diff: ?[]const u8,
    audio_vae: []const u8,
    spatial_upscaler: ?[]const u8,

    /// Discovers official LTX-2.5 files under `dir`, preferring the distilled transformer.
    pub fn discover(a: std.mem.Allocator, io: std.Io, dir: []const u8) DiscoveryError!Layout {
        return discoverVariant(a, io, dir, .auto);
    }

    /// Discovers official LTX-2.5 files under `dir` for a specific transformer variant.
    pub fn discoverVariant(a: std.mem.Allocator, io: std.Io, dir: []const u8, variant: Variant) DiscoveryError!Layout {
        const tx = try resolveTransformer(a, io, dir, variant);
        errdefer a.free(tx.path);

        const text_enc = (try probeFile(a, io, dir, text_encoder_rel)) orelse return error.MissingTextEncoder;
        errdefer a.free(text_enc);

        const v_conv = try probeFile(a, io, dir, video_vae_conv_rel);
        errdefer if (v_conv) |p| a.free(p);

        const v_diff = try probeFile(a, io, dir, video_vae_diff_rel);
        errdefer if (v_diff) |p| a.free(p);

        if (v_conv == null and v_diff == null) return error.MissingVideoVae;

        const audio = (try probeFile(a, io, dir, audio_vae_rel)) orelse return error.MissingAudioVae;
        errdefer a.free(audio);

        const upscaler = try probeFile(a, io, dir, spatial_upscaler_rel);
        errdefer if (upscaler) |p| a.free(p);

        return .{
            .allocator = a,
            .variant = tx.variant,
            .transformer = tx.path,
            .text_encoder = text_enc,
            .video_vae_conv = v_conv,
            .video_vae_diff = v_diff,
            .audio_vae = audio,
            .spatial_upscaler = upscaler,
        };
    }

    /// Refuses non-distilled checkpoints until a validated dev sigma schedule exists.
    pub fn requireDistilled(self: *const Layout) DiscoveryError!void {
        if (self.variant != .distilled) return error.UnsupportedDevVariant;
    }

    /// Returns the spatial upscaler path or fails if absent (required for two-stage runs).
    pub fn requireSpatialUpscaler(self: *const Layout) DiscoveryError![]const u8 {
        return self.spatial_upscaler orelse error.MissingSpatialUpscaler;
    }

    pub fn deinit(self: *Layout) void {
        self.allocator.free(self.transformer);
        self.allocator.free(self.text_encoder);
        if (self.video_vae_conv) |p| self.allocator.free(p);
        if (self.video_vae_diff) |p| self.allocator.free(p);
        self.allocator.free(self.audio_vae);
        if (self.spatial_upscaler) |p| self.allocator.free(p);
        self.* = undefined;
    }
};

fn probeFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, rel: []const u8) error{OutOfMemory}!?[]const u8 {
    const joined = try std.fs.path.join(a, &.{ dir, rel });
    std.Io.Dir.cwd().access(io, joined, .{}) catch {
        a.free(joined);
        return null;
    };
    return joined;
}

const ResolvedTransformer = struct {
    variant: Variant,
    path: []const u8,
};

fn resolveTransformer(a: std.mem.Allocator, io: std.Io, dir: []const u8, variant: Variant) DiscoveryError!ResolvedTransformer {
    switch (variant) {
        .distilled => {
            const p = (try probeFile(a, io, dir, distilled_transformer_rel)) orelse return error.MissingTransformer;
            return .{ .variant = .distilled, .path = p };
        },
        .dev => {
            const p = (try probeFile(a, io, dir, dev_transformer_rel)) orelse return error.MissingTransformer;
            return .{ .variant = .dev, .path = p };
        },
        .auto => {
            if (try probeFile(a, io, dir, distilled_transformer_rel)) |p| {
                return .{ .variant = .distilled, .path = p };
            }
            if (try probeFile(a, io, dir, dev_transformer_rel)) |p| {
                return .{ .variant = .dev, .path = p };
            }
            return error.MissingTransformer;
        },
    }
}

/// Validated byte slice and file offsets for one tensor inside a mapped safetensors file.
pub const TensorView = struct {
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize,
    bytes: []const u8,
    file_offset: usize,
    data_offset: usize,
};

/// Typed read-only wrapper around a mapped `core.safetensors.File`.
pub const TensorFile = struct {
    file: st.File,

    pub fn open(a: std.mem.Allocator, io: std.Io, path: []const u8) !TensorFile {
        return .{ .file = try st.File.open(a, io, path) };
    }

    pub fn openPrefixes(a: std.mem.Allocator, io: std.Io, path: []const u8, prefixes: []const []const u8) !TensorFile {
        return .{ .file = try st.File.openPrefixes(a, io, path, prefixes) };
    }

    pub fn close(self: *TensorFile, io: std.Io) void {
        self.file.close(io);
        self.* = undefined;
    }

    pub fn hasTensor(self: *const TensorFile, name: []const u8) bool {
        return self.file.names.contains(name);
    }

    /// Looks up `name` and enforces its exact dtype and shape, returning bytes and file offset.
    pub fn requireTensor(
        self: *const TensorFile,
        name: []const u8,
        expected_dtype: st.DType,
        expected_shape: []const usize,
    ) TensorError!TensorView {
        const entry = self.file.names.get(name) orelse return error.MissingTensor;
        if (entry.dtype != expected_dtype) return error.UnexpectedDType;
        if (entry.rank != expected_shape.len or !std.mem.eql(usize, entry.shape[0..entry.rank], expected_shape)) {
            return error.UnexpectedShape;
        }
        const tensor = self.file.get(name) orelse return error.MissingTensor;
        return .{
            .dtype = entry.dtype,
            .rank = entry.rank,
            .shape = entry.shape,
            .bytes = tensor.bytes,
            .file_offset = self.file.data + entry.begin,
            .data_offset = entry.begin,
        };
    }

    /// Reads a 1-D U8 byte blob tensor (such as embedded `tokenizer_json`).
    pub fn requireU8Bytes(self: *const TensorFile, name: []const u8) TensorError![]const u8 {
        const entry = self.file.names.get(name) orelse return error.MissingTensor;
        if (entry.dtype != .u8) return error.UnexpectedDType;
        if (entry.rank != 1) return error.UnexpectedShape;
        const tensor = self.file.get(name) orelse return error.MissingTensor;
        return tensor.bytes;
    }
};

fn writeTestFile(io: std.Io, dir: std.Io.Dir, rel: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(rel)) |parent| {
        try dir.createDirPath(io, parent);
    }
    const f = try dir.createFile(io, rel, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, data);
}

fn buildMinimalSafetensors(a: std.mem.Allocator) ![]u8 {
    const header =
        \\{"weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},
        \\"tokenizer_json":{"dtype":"U8","shape":[5],"data_offsets":[12,17]}}
    ;
    var out = try a.alloc(u8, 8 + header.len + 17);
    std.mem.writeInt(u64, out[0..8], header.len, .little);
    @memcpy(out[8..][0..header.len], header);
    for (0..12) |i| out[8 + header.len + i] = @intCast(i + 1);
    @memcpy(out[8 + header.len + 12 ..][0..5], "{}abc");
    return out;
}

test "checkpoint: Layout.discover resolves distilled, dev fallback, and required files" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);

    try writeTestFile(io, tmp.dir, dev_transformer_rel, "x");
    try writeTestFile(io, tmp.dir, text_encoder_rel, "x");
    try writeTestFile(io, tmp.dir, video_vae_diff_rel, "x");
    try writeTestFile(io, tmp.dir, audio_vae_rel, "x");

    var layout_dev = try Layout.discover(a, io, root);
    defer layout_dev.deinit();
    try std.testing.expectEqual(Variant.dev, layout_dev.variant);
    try std.testing.expectError(error.UnsupportedDevVariant, layout_dev.requireDistilled());
    try std.testing.expect(layout_dev.video_vae_conv == null);
    try std.testing.expect(layout_dev.video_vae_diff != null);
    try std.testing.expect(layout_dev.spatial_upscaler == null);
    try std.testing.expectError(error.MissingSpatialUpscaler, layout_dev.requireSpatialUpscaler());
    try std.testing.expectError(error.MissingTransformer, Layout.discoverVariant(a, io, root, .distilled));

    try writeTestFile(io, tmp.dir, distilled_transformer_rel, "x");
    try writeTestFile(io, tmp.dir, video_vae_conv_rel, "x");
    try writeTestFile(io, tmp.dir, spatial_upscaler_rel, "x");

    var layout_dist = try Layout.discover(a, io, root);
    defer layout_dist.deinit();
    try std.testing.expectEqual(Variant.distilled, layout_dist.variant);
    try layout_dist.requireDistilled();
    try std.testing.expect(layout_dist.video_vae_conv != null);
    try std.testing.expect(layout_dist.video_vae_diff != null);
    _ = try layout_dist.requireSpatialUpscaler();
}

test "checkpoint: TensorFile validates dtype, shape, offsets, and U8 blobs" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const raw = try buildMinimalSafetensors(a);
    defer a.free(raw);
    try writeTestFile(io, tmp.dir, "sample.safetensors", raw);

    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/sample.safetensors", .{tmp.sub_path});
    defer a.free(path);

    var tf = try TensorFile.open(a, io, path);
    defer tf.close(io);

    try std.testing.expect(tf.hasTensor("weight"));
    try std.testing.expect(tf.hasTensor("tokenizer_json"));
    try std.testing.expect(!tf.hasTensor("missing"));

    const view = try tf.requireTensor("weight", .bf16, &.{ 2, 3 });
    try std.testing.expectEqual(@as(usize, 12), view.bytes.len);
    try std.testing.expectEqual(@as(usize, 0), view.data_offset);
    try std.testing.expectEqual(tf.file.data, view.file_offset);
    try std.testing.expectEqual(@as(u8, 1), view.bytes[0]);
    try std.testing.expectEqual(@as(u8, 12), view.bytes[11]);

    try std.testing.expectError(error.MissingTensor, tf.requireTensor("nope", .bf16, &.{1}));
    try std.testing.expectError(error.UnexpectedDType, tf.requireTensor("weight", .f32, &.{ 2, 3 }));
    try std.testing.expectError(error.UnexpectedShape, tf.requireTensor("weight", .bf16, &.{ 3, 2 }));

    const tok = try tf.requireU8Bytes("tokenizer_json");
    try std.testing.expectEqualStrings("{}abc", tok);
    try std.testing.expectError(error.UnexpectedDType, tf.requireU8Bytes("weight"));
}
