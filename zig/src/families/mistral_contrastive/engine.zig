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
pub const initial_scratch_rows: usize = 3072;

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
        return scr.Scratch.bytesFor(&e.spec, @min(window, initial_scratch_rows), initial_scratch_rows);
    }

    pub fn size(e: *Engine, window: usize) !void {
        if (e.window != 0 or window == 0) return error.BadWindow;
        e.scratch = try scr.Scratch.init(e.device, &e.spec, @min(window, initial_scratch_rows), initial_scratch_rows);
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

    pub const TextRun = struct {
        tok_start: u32,
        tok_end: u32,
        count: usize,
    };

    /// Collect up to `scr.max_proj_rows` contiguous text spans starting at `start_idx`.
    pub fn nextTextRun(
        items: []const api.EmbeddingItem,
        tokens_len: usize,
        start_idx: usize,
        ends_buf: *[scr.max_proj_rows]u32,
    ) error{InvalidBatch}!TextRun {
        const first = switch (items[start_idx]) {
            .text => |sp| sp,
            else => return error.InvalidBatch,
        };
        if (first.start >= first.end or first.end > tokens_len) return error.InvalidBatch;
        var count: usize = 1;
        var prev_end = first.end;
        ends_buf[0] = first.end - first.start;
        while (start_idx + count < items.len and count < scr.max_proj_rows) {
            const next_span = switch (items[start_idx + count]) {
                .text => |sp| sp,
                else => break,
            };
            if (next_span.start != prev_end) break;
            if (next_span.start >= next_span.end or next_span.end > tokens_len) return error.InvalidBatch;
            ends_buf[count] = next_span.end - first.start;
            prev_end = next_span.end;
            count += 1;
        }
        return .{ .tok_start = first.start, .tok_end = prev_end, .count = count };
    }

    pub fn runBatch(e: *Engine, tokens: []const u32, batch: api.EmbeddingBatch, out: []f32) !void {
        const d = e.spec.projection_dim;
        if (batch.tokens_out) |tok_out| if (tok_out.len != batch.count()) return error.InvalidBatch;
        const merge = e.spec.spatial_merge_size;
        if (batch.items.len == 0) {
            if (batch.ends.len == 0 or out.len != batch.ends.len * d) return error.InvalidBatch;
            var i: usize = 0;
            var tok_base: u32 = 0;
            while (i < batch.ends.len) {
                const count = @min(batch.ends.len - i, scr.max_proj_rows);
                var ends_buf: [scr.max_proj_rows]u32 = undefined;
                var prev_end = tok_base;
                for (0..count) |k| {
                    const end = batch.ends[i + k];
                    if (end <= prev_end or end > tokens.len) return error.InvalidBatch;
                    ends_buf[k] = end - tok_base;
                    prev_end = end;
                }
                const run_toks = tokens[tok_base..prev_end];
                const run_out = out[i * d ..][0 .. count * d];
                try txt.runBatch(e.queue, &e.kernels, &e.weights, &e.spec, &e.scratch, run_toks, ends_buf[0..count], run_out);
                if (batch.tokens_out) |tok_out| {
                    var prev_rel: u32 = 0;
                    for (0..count) |k| {
                        tok_out[i + k] = ends_buf[k] - prev_rel;
                        prev_rel = ends_buf[k];
                    }
                }
                tok_base = prev_end;
                i += count;
            }
            if (tok_base != tokens.len) return error.InvalidBatch;
            return;
        }
        if (out.len != batch.items.len * d) return error.InvalidBatch;
        var i: usize = 0;
        while (i < batch.items.len) {
            switch (batch.items[i]) {
                .text => {
                    var ends_buf: [scr.max_proj_rows]u32 = undefined;
                    const run = try nextTextRun(batch.items, tokens.len, i, &ends_buf);
                    const run_toks = tokens[run.tok_start..run.tok_end];
                    const run_out = out[i * d ..][0 .. run.count * d];
                    try txt.runBatch(e.queue, &e.kernels, &e.weights, &e.spec, &e.scratch, run_toks, ends_buf[0..run.count], run_out);
                    if (batch.tokens_out) |tok_out| {
                        var prev_rel: u32 = 0;
                        for (0..run.count) |k| {
                            tok_out[i + k] = ends_buf[k] - prev_rel;
                            prev_rel = ends_buf[k];
                        }
                    }
                    i += run.count;
                },
                .image => |im| {
                    try e.runImage(im.pixels, im.gh, im.gw, out[i * d ..][0..d]);
                    if (batch.tokens_out) |tok_out| tok_out[i] = (im.gh / merge) * (im.gw / merge);
                    i += 1;
                },
                .video => |vd| {
                    try e.runVideo(vd.pixels, vd.frames, vd.gh, vd.gw, out[i * d ..][0..d]);
                    if (batch.tokens_out) |tok_out| tok_out[i] = vd.frames * (vd.gh / merge) * (vd.gw / merge);
                    i += 1;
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

test "engine nextTextRun bounds consecutive runs to max_proj_rows and tracks mixed offsets" {
    const t = std.testing;
    var items: [scr.max_proj_rows + 10]api.EmbeddingItem = undefined;
    for (&items, 0..) |*it, idx| {
        const s: u32 = @intCast(idx * 2);
        it.* = .{ .text = .{ .start = s, .end = s + 2 } };
    }
    var ends: [scr.max_proj_rows]u32 = undefined;
    const tok_total = items.len * 2;
    const r0 = try Engine.nextTextRun(&items, tok_total, 0, &ends);
    try t.expectEqual(@as(usize, scr.max_proj_rows), r0.count);
    try t.expectEqual(@as(u32, 0), r0.tok_start);
    try t.expectEqual(@as(u32, scr.max_proj_rows * 2), r0.tok_end);
    try t.expectEqual(@as(u32, scr.max_proj_rows * 2), ends[r0.count - 1]);

    const r1 = try Engine.nextTextRun(&items, tok_total, r0.count, &ends);
    try t.expectEqual(@as(usize, 10), r1.count);
    try t.expectEqual(@as(u32, scr.max_proj_rows * 2), r1.tok_start);
    try t.expectEqual(@as(u32, tok_total), r1.tok_end);
    try t.expectEqual(@as(u32, 20), ends[r1.count - 1]);

    const mixed = [_]api.EmbeddingItem{
        .{ .image = .{ .pixels = &.{}, .gh = 2, .gw = 2 } },
        .{ .text = .{ .start = 0, .end = 3 } },
        .{ .text = .{ .start = 3, .end = 5 } },
        .{ .video = .{ .pixels = &.{}, .frames = 16, .gh = 2, .gw = 2 } },
        .{ .text = .{ .start = 5, .end = 9 } },
    };
    const m0 = try Engine.nextTextRun(&mixed, 9, 1, &ends);
    try t.expectEqual(@as(usize, 2), m0.count);
    try t.expectEqualSlices(u32, &.{ 3, 5 }, ends[0..m0.count]);
    const m1 = try Engine.nextTextRun(&mixed, 9, 4, &ends);
    try t.expectEqual(@as(usize, 1), m1.count);
    try t.expectEqual(@as(u32, 5), m1.tok_start);
    try t.expectEqual(@as(u32, 9), m1.tok_end);
    try t.expectEqualSlices(u32, &.{4}, ends[0..m1.count]);

    const bad = [_]api.EmbeddingItem{.{ .text = .{ .start = 4, .end = 10 } }};
    try t.expectError(error.InvalidBatch, Engine.nextTextRun(&bad, 9, 0, &ends));
}
