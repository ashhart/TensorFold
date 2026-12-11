//! Unified Metal inference engine for Mistral-Multimodal-Embed-1B (text, image, and video).
const std = @import("std");
const api = @import("engine_api");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kl = @import("kernels.zig");
const scr = @import("scratch.zig");
const txt = @import("text_forward.zig");
const vis = @import("vision_forward.zig");
const tmp = @import("temporal_forward.zig");
const img_mod = @import("image.zig");
const vid_mod = @import("video.zig");

pub const max_inputs: u32 = 128;
pub const least_window: usize = 512;
pub const default_window: usize = 8192;

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    spec: cfg.Spec,
    weights: wts.Weights,
    kernels: kl.Kernels,
    scratch: scr.Scratch = undefined,
    window: usize = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Engine {
        const spec = try cfg.read(gpa, io, dir);
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        var weights = try wts.Weights.load(gpa, io, device, dir, &spec);
        errdefer weights.deinit(gpa);
        var kernels = try kl.Kernels.load(gpa, device, queue, spec.text_heads, spec.vision_heads);
        errdefer kernels.deinit();
        const e = try gpa.create(Engine);
        e.* = .{
            .gpa = gpa,
            .io = io,
            .device = device,
            .queue = queue,
            .spec = spec,
            .weights = weights,
            .kernels = kernels,
        };
        return e;
    }

    pub fn scratchBytes(e: *Engine, window: usize) !usize {
        return scr.Scratch.bytesFor(&e.spec, @min(window, 2048), 1024, 1024);
    }

    pub fn size(e: *Engine, window: usize) !void {
        if (e.window != 0 or window == 0) return error.BadWindow;
        e.scratch = try scr.Scratch.init(e.device, &e.spec, @min(window, 1024), 1024);
        e.window = window;
    }

    pub fn runText(e: *Engine, tokens: []const u32, out: []f32) !void {
        if (tokens.len > e.window) return error.InvalidBatch;
        return txt.run(e.queue, &e.kernels, &e.weights, &e.spec, &e.scratch, tokens, out);
    }

    pub fn runImage(e: *Engine, pixels: []const f32, gh: u32, gw: u32, out: []f32) !void {
        return vis.runImage(e.queue, &e.kernels, &e.weights, &e.spec, &e.scratch, pixels, gh, gw, out);
    }

    pub fn runVideo(e: *Engine, pixels: []const f32, frames: u32, gh: u32, gw: u32, out: []f32) !void {
        if (e.weights.temporal_blocks.len == 0) return error.UnsupportedVideo;
        return tmp.runVideo(e.queue, &e.kernels, &e.weights, &e.spec, &e.scratch, pixels, frames, gh, gw, out);
    }

    pub fn runBatch(e: *Engine, tokens: []const u32, batch: api.EmbeddingBatch, out: []f32) !void {
        const d = e.spec.projection_dim;
        if (out.len != batch.count() * d) return error.InvalidBatch;
        if (batch.tokens_out) |usage| if (usage.len != batch.count()) return error.InvalidBatch;
        if (batch.items.len == 0) {
            var start: u32 = 0;
            for (batch.ends, 0..) |end, i| {
                if (end < start or end > tokens.len) return error.InvalidBatch;
                try e.runText(tokens[start..end], out[i * d ..][0..d]);
                if (batch.tokens_out) |usage| usage[i] = end - start;
                start = end;
            }
            return;
        }
        const merge = e.spec.spatial_merge_size;
        for (batch.items, 0..) |item, i| {
            const dst = out[i * d ..][0..d];
            switch (item) {
                .text => |span| {
                    if (span.end < span.start or span.end > tokens.len) return error.InvalidBatch;
                    try e.runText(tokens[span.start..span.end], dst);
                    if (batch.tokens_out) |usage| usage[i] = span.end - span.start;
                },
                .image => |im| {
                    try e.runImage(im.pixels, im.gh, im.gw, dst);
                    if (batch.tokens_out) |usage| usage[i] = (im.gh / merge) * (im.gw / merge);
                },
                .video => |vd| {
                    try e.runVideo(vd.pixels, vd.frames, vd.gh, vd.gw, dst);
                    if (batch.tokens_out) |usage| usage[i] = vd.frames * (vd.gh / merge) * (vd.gw / merge);
                },
            }
        }
    }

    pub fn prepareImage(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8) anyerror!api.PreparedImage {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return img_mod.prepareWith(e.io, a, bytes, e.spec.processor.image_size, e.spec.processor.image_transform);
    }

    pub fn prepareVideo(ctx: *anyopaque, a: std.mem.Allocator, src: api.VideoSource) anyerror!api.PreparedEmbeddingVideo {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        if (e.weights.temporal_blocks.len == 0) return error.UnsupportedVideo;
        return vid_mod.prepareWith(a, src, e.spec.processor.video_num_frames, e.spec.processor.video_size, e.spec.processor.video_transform);
    }

    pub fn deinit(e: *Engine) void {
        if (e.window > 0) e.scratch.deinit();
        e.kernels.deinit();
        e.weights.deinit(e.gpa);
        e.queue.deinit();
        e.device.deinit();
        e.gpa.destroy(e);
    }
};
