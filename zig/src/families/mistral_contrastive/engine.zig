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
        var kernels = try kl.Kernels.load(gpa, device, queue);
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
        return scr.Scratch.bytesFor(&e.spec, @min(window, 3072), 3072);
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
        if (batch.items.len == 0) {
            return txt.runBatch(e.queue, &e.kernels, &e.weights, &e.spec, &e.scratch, tokens, batch.ends, out);
        }
        var i: usize = 0;
        while (i < batch.items.len) {
            switch (batch.items[i]) {
                .text => |first| {
                    var ends_buf: [scr.max_proj_rows]u32 = undefined;
                    var j = i;
                    var prev_end = first.end;
                    ends_buf[0] = first.end - first.start;
                    while (j + 1 < batch.items.len) {
                        const next_span = switch (batch.items[j + 1]) {
                            .text => |sp| sp,
                            else => break,
                        };
                        if (next_span.start != prev_end) break;
                        j += 1;
                        ends_buf[j - i] = next_span.end - first.start;
                        prev_end = next_span.end;
                    }
                    const count = j - i + 1;
                    try txt.runBatch(e.queue, &e.kernels, &e.weights, &e.spec, &e.scratch, tokens[first.start..prev_end], ends_buf[0..count], out[i * d ..][0 .. count * d]);
                    i = j + 1;
                },
                .image => |im| {
                    try e.runImage(im.pixels, im.gh, im.gw, out[i * d ..][0..d]);
                    i += 1;
                },
                .video => |vd| {
                    try e.runVideo(vd.pixels, vd.frames, vd.gh, vd.gw, out[i * d ..][0..d]);
                    i += 1;
                },
            }
        }
    }

    pub fn prepareImage(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8) anyerror!api.PreparedImage {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return img_mod.prepare(e.io, a, bytes);
    }

    pub fn prepareVideo(ctx: *anyopaque, a: std.mem.Allocator, src: api.VideoSource) anyerror!api.PreparedEmbeddingVideo {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        if (e.weights.temporal_blocks.len == 0) return error.UnsupportedVideo;
        return vid_mod.prepare(a, src);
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
