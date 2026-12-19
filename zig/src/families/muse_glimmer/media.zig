//! Image and video preprocessing for Muse Glimmer 1.5 (aspect-ratio-preserving resize, bicubic resample, 2x temporal patch packing).
const std = @import("std");
const picture = @import("core_bridge").picture;
const VisionConfig = @import("vision_config.zig").VisionConfig;

const Allocator = std.mem.Allocator;

pub const Grid = struct {
    gh: u32,
    gw: u32,
};

pub const PreparedImage = struct {
    pixels: []f32,
    gh: u32,
    gw: u32,
    tokens: u32,
    hash: u64,
};

pub const FrameSink = struct {
    ctx: *anyopaque,
    take: *const fn (ctx: *anyopaque, k: usize, rgb: []const u8, width: u32, height: u32, stride: usize) anyerror!void,
};

pub const VideoSource = struct {
    frames: u64,
    rate_num: u64,
    rate_den: u64,
    width: u32,
    height: u32,
    ctx: *anyopaque,
    decode: *const fn (ctx: *anyopaque, indices: []const u32, sink: FrameSink) anyerror!void,
};

pub const PreparedVideo = struct {
    groups: []PreparedImage,
    times: []f64,
    labels: []const []const u8,
};

pub const Error = picture.Error || error{ ImageTooSmall, VideoTooShort, VideoTooLarge, BadVideo };

/// Exact port of Muse Glimmer's `get_aspect_ratio_preserving_size(height, width, factor, max_tokens)`.
/// Returns pixel (resized_h, resized_w) as exact multiples of `factor` such that `(h/factor)*(w/factor) <= max_tokens`.
pub fn aspectRatioPreservingSize(height: u32, width: u32, factor: u32, max_tokens: u32) !struct { h: u32, w: u32 } {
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
        // Guarantee product <= max_tokens even in extreme aspect ratios.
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

/// Packs one normalized planar RGB frame [3, gh*P, gw*P] into per-patch spatial slices [gh*gw, 3*P*P].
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
                        // Rescale 0..255 -> 0..1 -> normalize -> round through f16/bf16 parity via f32.
                        o.* = (v * (1.0 / 255.0) - mean) * inv_std;
                    }
                    at += P;
                }
            }
        }
    }
}

/// Decodes image bytes, resizes preserving aspect ratio, normalizes, and duplicates temporally (t=2) into [gh*gw, 1176].
pub fn prepareImage(io: std.Io, a: Allocator, c: *const VisionConfig, bytes: []const u8, max_tokens: u32) Error!PreparedImage {
    var rgb = try picture.decode(io, a, bytes);
    defer rgb.deinit(a);
    return prepareRgbImage(a, c, rgb, picture.identity.ofBytes(0x6d675f69, bytes), max_tokens);
}

pub fn prepareRgbImage(a: Allocator, c: *const VisionConfig, rgb: picture.Rgb, bytes_hash: u64, max_tokens: u32) Error!PreparedImage {
    const cap_tokens = @min(max_tokens, c.max_image_tokens);
    const factor = c.patch_size * c.merge_size;
    const sz = try aspectRatioPreservingSize(@intCast(rgb.height), @intCast(rgb.width), factor, cap_tokens);
    const gh = sz.h / c.patch_size;
    const gw = sz.w / c.patch_size;
    const tokens = (gh / c.merge_size) * (gw / c.merge_size);

    const planes = try a.alloc(f32, 3 * @as(usize, sz.h) * @as(usize, sz.w));
    defer a.free(planes);
    try picture.resample.bicubicPlanes(a, .of(rgb.pixels, rgb.width, rgb.height), sz.w, sz.h, planes);

    const patch_count: usize = @as(usize, gh) * @as(usize, gw);
    const frame_pw: usize = 3 * @as(usize, c.patch_size) * @as(usize, c.patch_size); // 588
    const single = try a.alloc(f32, patch_count * frame_pw);
    defer a.free(single);
    cutFrameNormalized(c, planes, gh, gw, single);

    const pt: usize = c.patch_temporal; // 2
    const pixels = try a.alloc(f32, patch_count * pt * frame_pw);
    for (0..patch_count) |p| {
        const src = single[p * frame_pw ..][0..frame_pw];
        for (0..pt) |t| {
            @memcpy(pixels[(p * pt + t) * frame_pw ..][0..frame_pw], src);
        }
    }

    return .{
        .pixels = pixels,
        .gh = gh,
        .gw = gw,
        .tokens = tokens,
        .hash = picture.identity.withGrid(bytes_hash, .{ gh, gw }),
    };
}

/// Frame collector invoked by libtfvideo during video decode.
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

fn sampleVideoIndices(a: Allocator, src: VideoSource, fps: f64, cap: usize) ![]u32 {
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

/// Samples a video at Muse Glimmer's fps (2.0), pairs frames into temporal-2 groups with `video_compression_ratio`
/// spatial sizing, and emits `"Time: X.Ys"` labels matching Muse Glimmer's video processor.
pub fn prepareVideo(a: Allocator, c: *const VisionConfig, src: VideoSource, max_tokens: u32, max_frames: u32) !PreparedVideo {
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
    const factor = c.patch_size * c.merge_size * pool_factor; // 56 for Muse Glimmer 1.5
    const frame_budget = @min(c.max_video_frame_tokens, max_tokens);
    const sz = aspectRatioPreservingSize(src.height, src.width, factor, frame_budget) catch return error.VideoTooLarge;
    const gh = sz.h / c.patch_size;
    const gw = sz.w / c.patch_size;
    const denom = c.merge_size * pool_factor; // 4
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
    try src.decode(src.ctx, indices, .{ .ctx = &col, .take = VideoCollect.take });
    if (col.got != n) return error.BadVideo;

    const num_groups = (n + 1) / 2;
    const patch_count: usize = @as(usize, gh) * @as(usize, gw);
    const frame_pw: usize = 3 * @as(usize, c.patch_size) * @as(usize, c.patch_size); // 588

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
