//! DeepSeek-V4.1's image-only Metal tower sees an inline video as timestamped stills, not tubelets or video tokens.
const std = @import("std");
const api = @import("dsv41").api;
const vision = @import("vision.zig");
const image = @import("vision_prepare.zig");
const Allocator = std.mem.Allocator;

pub const max_samples = 16;
pub const max_request_tokens = 4096;
const max_frame_tokens = 256;
const max_source_frames = 600;
const max_seconds = 12;
const max_source_pixels = 256 << 20; // pixel-frames, not just the sampled frames' pixels

/// Bounded uniform samples, including the endpoints when two or more samples fit.
pub fn prepare(a: Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32, cfg: vision.Config) !api.PreparedVideo {
    if (src.width == 0 or src.height == 0) return error.BadVideo;
    const limits = api.tfvideo.sequence_limits;
    const area = @as(u64, src.width) * src.height;
    if (src.frames > max_source_frames or src.width > limits.side or src.height > limits.side or area > limits.pixels or
        src.frames * area > max_source_pixels) return error.VideoWorkLimit;
    if (src.times.len == 0 or src.times.len != src.frames or src.times[0] != 0) return error.VideoTiming;
    for (src.times[1..], src.times[0 .. src.times.len - 1]) |time, prev| {
        if (!std.math.isFinite(time) or time <= prev) return error.VideoTiming;
    }
    if (src.times[src.times.len - 1] > max_seconds) return error.VideoWorkLimit;

    const cap = @min(max_frames, max_samples, max_tokens / 5);
    if (cap == 0 or cfg.max_tokens < 5) return error.VideoTooLarge;
    var storage: [max_samples]u32 = undefined;
    const indices = sample(src.times, storage[0..cap]);
    const count = indices.len;

    const groups = try a.alloc(api.PreparedImage, count);
    errdefer a.free(groups);
    var sink: Collect = .{ .a = a, .cfg = cfg, .groups = groups, .cap = @min(max_frame_tokens, max_tokens / @as(u32, @intCast(count))), .w = src.width, .h = src.height };
    errdefer for (groups[0..sink.got]) |g| a.free(g.pixels);
    try src.decode(src.ctx, indices, .{ .ctx = &sink, .take = Collect.take });
    if (sink.got != count) return error.BadVideo;

    const times = try a.alloc(f64, count);
    errdefer a.free(times);
    const labels = try a.alloc([]const u8, count);
    errdefer a.free(labels);
    var made: usize = 0;
    errdefer for (labels[0..made]) |label| a.free(label);
    for (indices, times, labels) |idx, *time, *label| {
        time.* = src.times[idx];
        label.* = try std.fmt.allocPrint(a, "\nFrame at {d:.3} seconds: ", .{time.*});
        made += 1;
    }
    return .{ .groups = groups, .times = times, .labels = labels };
}

/// Choose near uniform time targets from a sequence at least 250 ms apart, reserving the last frame if it fits.
fn sample(times: []const f64, out: []u32) []const u32 {
    const last = times.len - 1;
    var spaced: [max_source_frames]u32 = undefined;
    spaced[0] = 0;
    var n: usize = 1;
    if (times[last] >= 0.25) {
        for (1..last) |i| {
            if (times[i] - times[spaced[n - 1]] < 0.25 or times[last] - times[i] < 0.25) continue;
            spaced[n] = @intCast(i);
            n += 1;
        }
        spaced[n] = @intCast(last);
        n += 1;
    }
    const count = @min(n, out.len);
    out[0] = 0;
    if (count == 1) return out[0..1];
    out[count - 1] = @intCast(last);
    if (count == n) {
        @memcpy(out[0..n], spaced[0..n]);
        return out[0..n];
    }
    var cursor: usize = 1;
    for (1..count - 1) |i| {
        const target = times[last] * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(count - 1));
        while (cursor < n - count + i and @abs(times[spaced[cursor + 1]] - target) < @abs(times[spaced[cursor]] - target)) cursor += 1;
        out[i] = spaced[cursor];
        cursor += 1;
    }
    return out[0..count];
}

const Collect = struct {
    a: Allocator,
    cfg: vision.Config,
    groups: []api.PreparedImage,
    cap: u32,
    w: u32,
    h: u32,
    got: usize = 0,

    fn take(ctx: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) !void {
        const c: *Collect = @ptrCast(@alignCast(ctx));
        if (k != c.got or k >= c.groups.len or w != c.w or h != c.h) return error.BadVideo;
        const p = image.prepareFrame(c.a, rgb, w, h, stride, c.cap, c.cfg) catch |e| return switch (e) {
            error.TooFewTokens => error.VideoTooLarge,
            else => e,
        };
        errdefer c.a.free(p.pixels);
        if (p.tokens == 0 or p.tokens > c.cap) return error.VideoTooLarge;
        c.groups[k] = p;
        c.got += 1;
    }
};
