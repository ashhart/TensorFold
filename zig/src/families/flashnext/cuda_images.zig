//! Flash Next's images through the shared Qwen-VL tower: rank zero holds its weights, a follower receives its rows.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const shared = @import("qwen_vision");
const wt = @import("cuda_prompt_wt.zig");
const media = @import("cuda_media.zig");
pub const Limits = shared.media.Limits;
pub const Vision = struct {
    pub const template_wraps = true;
    /// the core Qwen-VL video prep (frame sampling and pairing), shared with the Metal host
    pub const video = core.qwen_vl.video;
    /// Qwen's video groups put the timestamp before the group's rows
    pub const video_time_first = true;
    a: std.mem.Allocator,
    io: std.Io,
    tower: ?*shared.Tower,
    processor: core.qwen_vl.Config,
    module: ?cuda.Module,
    encoder: shared.media.Encoder,
    limits: Limits,
    marks: struct { open: u32, image: u32, close: u32 },
    mark_ids: [3]u32,
    video_ids: ?[3]u32, // vision_start, video_pad, vision_end: null when the checkpoint reads no video
    prep: cuda.Function,
    pool: cuda.Function,
    /// prep and pool through a stream's page table (TF_FLASHNEXT_KV_PAGES).
    prep_paged: cuda.Function,
    pool_paged: cuda.Function,
    pub fn load(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8, limits: Limits, rank: usize, prep: cuda.Function, pool: cuda.Function, prep_paged: cuda.Function, pool_paged: cuda.Function) !*Vision {
        try shared.media.checkLimits(limits);
        const settings = (try shared.Settings.read(a, io, dir)) orelse return error.NoVisionTower;
        const c = settings.tower;
        if (c.out_hidden != wt.dims) return error.BadVisionWidth;
        // the markers are distinct ids inside the language model's vocabulary
        var marks: [4]u32 = undefined;
        var count: usize = 0;
        for ([_]?u32{ c.image_token, c.video_token, c.vision_start, c.vision_end }) |mark| if (mark) |id| {
            marks[count] = id;
            count += 1;
        };
        for (marks[0..count], 0..) |id, i| {
            if (id >= wt.vocab) return error.UnsupportedQwenVision;
            for (marks[0..i]) |prior| if (prior == id) return error.UnsupportedQwenVision;
        }
        const self = try a.create(Vision);
        errdefer a.destroy(self);
        const t = if (rank == 0) try shared.Tower.load(a, io, d, s, dir, c) else null;
        errdefer if (t) |x| x.deinit();
        var module: ?cuda.Module = if (t == null) try cuda.Module.load(d, cuda.kernels.qwen_vision) else null;
        errdefer if (module) |*m| m.unload();
        const splice = try (if (t) |x| &x.mod else &module.?).function("tf_qv_splice");
        self.* = .{ .a = a, .io = io, .tower = t, .processor = settings.processor, .module = module, .limits = limits, .marks = .{ .open = c.vision_start, .image = c.image_token, .close = c.vision_end }, .mark_ids = .{ c.vision_start, c.image_token, c.vision_end }, .video_ids = if (c.video_token) |vt| [3]u32{ c.vision_start, vt, c.vision_end } else null, .prep = prep, .pool = pool, .prep_paged = prep_paged, .pool_paged = pool_paged, .encoder = .{ .ctx = self, .config = c, .driver = d, .stream = s, .splice = splice, .encode = encode, .encode_batch = encodeBatch, .encode_batch_images = encodeBatchImages } };
        return self;
    }
    fn encode(ptr: *anyopaque, pixels: []const f32, grids: []const shared.Grid, out: u64) anyerror!void {
        const self: *Vision = @ptrCast(@alignCast(ptr));
        try (self.tower orelse return error.FollowerCannotEncode).encode(pixels, grids, out);
    }
    fn encodeBatch(ptr: *anyopaque, chunks: []const []const f32, grids: []const shared.Grid, out: u64) anyerror!void {
        const self: *Vision = @ptrCast(@alignCast(ptr));
        try (self.tower orelse return error.FollowerCannotEncode).encodeBatch(chunks, grids, out);
    }
    fn encodeBatchImages(ptr: *anyopaque, images: []const @import("lanes").stream.Image, out: u64) anyerror!void {
        const self: *Vision = @ptrCast(@alignCast(ptr));
        try (self.tower orelse return error.FollowerCannotEncode).encodeBatchImages(images, out);
    }
    pub fn deinit(v: *Vision) void {
        if (v.tower) |t| t.deinit();
        if (v.module) |*m| m.unload();
        v.a.destroy(v);
    }
    pub fn prepare(v: *Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !struct {
        pixels: []f32,
        gh: u32,
        gw: u32,
        tokens: u32,
        hash: u64,
        raw: ?@import("lanes").stream.RawImage = null,
    } {
        if (max_tokens == 0 or max_tokens > v.limits.image_tokens) return error.BadImageLimits;
        if (v.tower) |tw| if (tw.gpuPrepOn()) {
            const cap = @min(max_tokens, shared.max_patches / (shared.merge * shared.merge));
            const patch_cfg = v.processor.patches();
            const pic = core.picture;
            const lims = pic.patches.bounds(patch_cfg, cap);
            const bytes_hash = pic.identity.ofBytes(0x51e7, bytes);
            // Fast header-only path for baseline 3-channel orientation-1 JPEGs when hardware nvJPEG is active.
            if (tw.nvjpegOn() and pic.sniff(bytes) == .jpeg) {
                const hdr = try pic.jpeg.probeWithLimits(a, bytes, .{});
                if (hdr.baseline and hdr.components == 3 and (hdr.orientation < 2 or hdr.orientation > 8)) {
                    const sz = try pic.patches.smartResize(@intCast(hdr.height), @intCast(hdr.width), patch_cfg.factor(), lims[0], lims[1]);
                    const grid = [2]u32{ sz.h / patch_cfg.patch, sz.w / patch_cfg.patch };
                    return .{
                        .pixels = &.{},
                        .gh = grid[0],
                        .gw = grid[1],
                        .tokens = grid[0] * grid[1] / (patch_cfg.merge * patch_cfg.merge),
                        .hash = pic.identity.withGrid(bytes_hash, grid),
                        .raw = .{ .jpeg = .{ .bytes = try a.dupe(u8, bytes), .width = @intCast(hdr.width), .height = @intCast(hdr.height) } },
                    };
                }
            }
            // Bit-exact CPU decode -> GPU bicubic resize + fused normalize + merge-order patchify (PNG, WebP, --exact JPEG).
            const rgb = try pic.decode(v.io, a, bytes);
            errdefer a.free(rgb.pixels);
            const sz = try pic.patches.smartResize(@intCast(rgb.height), @intCast(rgb.width), patch_cfg.factor(), lims[0], lims[1]);
            const grid = [2]u32{ sz.h / patch_cfg.patch, sz.w / patch_cfg.patch };
            return .{
                .pixels = &.{},
                .gh = grid[0],
                .gw = grid[1],
                .tokens = grid[0] * grid[1] / (patch_cfg.merge * patch_cfg.merge),
                .hash = pic.identity.withGrid(bytes_hash, grid),
                .raw = .{ .rgb = .{ .frame0 = rgb.pixels, .frame1 = null, .width = @intCast(rgb.width), .height = @intCast(rgb.height), .stride = rgb.width * 3 } },
            };
        };
        const settings: shared.Settings = .{ .tower = v.encoder.config, .processor = v.processor };
        const p = try settings.prepare(v.io, a, bytes, max_tokens);
        return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
    }
    /// Info.vision's video prepare: the decoded frames to the tower's pairs, on the HTTP thread.
    pub fn prepareVideo(v: *Vision, a: std.mem.Allocator, s: video.Source, max_tokens: u32, max_frames: u32) anyerror!video.Prepared {
        if (v.tower) |tw| if (tw.gpuPrepOn()) {
            return video.prepareRaw(a, s, v.processor, max_tokens, max_frames);
        };
        return video.prepare(a, s, v.processor, max_tokens, max_frames);
    }
    pub fn state(v: *Vision, ids: []const u32, images: []const @import("lanes").stream.Image, from: usize) !media.State {
        return .{ .image = try shared.media.Media.init(v.a, v.encoder, ids, images, v.limits, from), .prep = v.prep, .pool = v.pool, .prep_paged = v.prep_paged, .pool_paged = v.pool_paged };
    }
    pub fn receive(v: *Vision, n: usize, runs: []const shared.media.Run) !media.State {
        const p = try shared.media.Plan.init(v.a, n, runs, v.limits);
        return .{ .image = try shared.media.Media.allocate(p, v.encoder), .prep = v.prep, .pool = v.pool, .prep_paged = v.prep_paged, .pool_paged = v.pool_paged };
    }
    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.BadImageLimits, error.BadImageCount => "image count or row budget exceeds the configured limits",
            error.BadImageGrid, error.BadImagePatches, error.BadImagePlaceholders => "image rows do not match the prompt placeholders",
            error.NoVisionTower => @import("engine_api").visionWords("this Flash Next checkpoint", error.VisionWithoutTower),
            error.BadVisionWidth, error.UnsupportedQwenVision => "unsupported Flash Next Qwen-VL tower configuration",
            error.VideoTooShort, error.VideoTooLarge, error.BadVideo => "the video could not be sampled into the tower's grid: too short, too large or unreadable",
            error.VideoLibraryUnavailable => "video input needs libtfvideo.so (FFmpeg 9.0.2) reachable on the loader path",
            else => core.qwen_vl.geometry.problem(err),
        };
    }
};
