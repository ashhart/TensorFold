//! Ling-3.2's pictures and video in the text model: the Qwen tower's settings for its checkpoint and 3D rope positions.
const std = @import("std");

/// One picture, or one pair of video frames, as the tower saw it: its height and width in 16-pixel patches.
pub const Grid = struct { h: u32, w: u32 };

pub const Axis = enum(u2) { t, h, w };

/// At most this many frames a clip: the checkpoint's FPS_MAX_FRAMES.
pub const video_frames: u32 = 32;
/// The rope pairs that read height and width (mrope_section [8, 12, 12]): the MRoPE kernel's `hw`.
pub const hw_pairs: c_int = 24;

/// The checkpoint's own video reader (v1_fetch_video) samples two frames a second and sizes each frame on its own.
pub const video_fps = 2.0;
pub const video_min_pixels: u64 = 43008;
pub const video_total_pixels: u64 = 4718592;
const factor = 32; // a token is 32 x 32 pixels of a pair of frames: 16-pixel patches, merged 2 x 2

/// numpy's and Python's round: a half goes to the even neighbour.
fn roundEven(x: f64) f64 {
    const r = @round(x);
    return if (@abs(x - @trunc(x)) == 0.5 and @mod(r, 2) != 0) r - std.math.sign(x) else r;
}

/// v1_smart_nframes and v1_sample_frames: the frames read from a clip of `frames` at `rate` a second, at most `most`.
pub fn clipFrames(a: std.mem.Allocator, frames: u64, rate: f64, most: u32) error{ VideoTooShort, OutOfMemory }![]u32 {
    if (frames == 0 or !(rate > 0)) return error.VideoTooShort;
    const top: f64 = @floatFromInt(@max(1, @min(most, frames) / 2 * 2));
    const want = @max(1.0, @as(f64, @floatFromInt(frames)) / rate * video_fps);
    const n: usize = @intFromFloat(@min(@min(want, top), @as(f64, @floatFromInt(frames))));
    const out = try a.alloc(u32, n);
    // np.linspace(0, frames - 1, n, dtype=int): truncated, the last frame last
    const last: f64 = @floatFromInt(frames - 1);
    const step = if (n > 1) last / @as(f64, @floatFromInt(n - 1)) else 0;
    for (out, 0..) |*o, i| o.* = @intFromFloat(if (n > 1 and i == n - 1) last else @trunc(@as(f64, @floatFromInt(i)) * step));
    return out;
}

/// smart_resize at v1_fetch_video's bounds for `n` frames, within `pair_tokens` tokens a pair of frames.
pub fn clipSize(n: usize, height: u32, width: u32, pair_tokens: u64) error{VideoTooLarge}![2]u32 {
    const h: f64 = @floatFromInt(height);
    const w: f64 = @floatFromInt(width);
    if (n == 0 or pair_tokens == 0 or height == 0 or width == 0 or @max(h, w) / @min(h, w) > 200) return error.VideoTooLarge;
    const share = @as(f64, @floatFromInt(video_total_pixels)) / @as(f64, @floatFromInt(n)) * 2;
    const hi = @min(@max(share, @floor(@as(f64, @floatFromInt(video_min_pixels)) * 1.05)), @as(f64, @floatFromInt(pair_tokens * factor * factor)));
    const lo = @min(@as(f64, @floatFromInt(video_min_pixels)), hi);
    var hb = @max(factor, roundEven(h / factor) * factor);
    var wb = @max(factor, roundEven(w / factor) * factor);
    if (hb * wb > hi) {
        const beta = @sqrt(h * w / hi);
        hb = @floor(h / beta / factor) * factor;
        wb = @floor(w / beta / factor) * factor;
    } else if (hb * wb < lo) {
        const beta = @sqrt(lo / (h * w));
        hb = @ceil(h * beta / factor) * factor;
        wb = @ceil(w * beta / factor) * factor;
    }
    if (hb < factor or wb < factor) return error.VideoTooLarge;
    return .{ @intFromFloat(hb), @intFromFloat(wb) };
}

/// What v1_fetch_video and the processor make of clip `s` as `Plan`: its frames, their size and each pair's time.
pub fn clipPlan(comptime Plan: type, a: std.mem.Allocator, s: anytype, max_tokens: u32, most: u32, pair_most: u32) !Plan {
    const rate = @as(f64, @floatFromInt(s.rate_num)) / @as(f64, @floatFromInt(s.rate_den));
    const indices = try clipFrames(a, s.frames, rate, most);
    const pairs = (indices.len + 1) / 2;
    const size = try clipSize(indices.len, s.height, s.width, @min(max_tokens / pairs, pair_most));
    var distinct: std.ArrayList(u32) = .empty;
    for (indices) |i| if (distinct.items.len == 0 or distinct.items[distinct.items.len - 1] != i) try distinct.append(a, i);
    const sampled = @as(f64, @floatFromInt(indices.len)) / @as(f64, @floatFromInt(s.frames)) * rate;
    const times = try a.alloc(f64, pairs);
    for (times, 0..) |*t, g| {
        const second = @min(2 * g + 1, indices.len - 1);
        t.* = (@as(f64, @floatFromInt(2 * g)) / sampled + @as(f64, @floatFromInt(second)) / sampled) / 2.0;
    }
    return .{ .indices = indices, .distinct = distinct.items, .times = times, .width = s.width, .height = s.height, .h = size[0], .w = size[1] };
}

/// The position a rope frequency pair reads: the first height + width pairs alternate height and width, the rest time.
pub fn axis(pair: usize, section: [3]u32) Axis {
    if (pair < section[1] + section[2]) return if (pair % 2 == 0) .h else .w;
    return .t;
}

/// The shared Qwen tower's settings for Ling. Its merger has no projection of its own; the checkpoint's `linear_proj`
pub fn tower(comptime Config: type, vc: anytype, text_hidden: usize) Config {
    return .{
        .hidden = vc.hidden,
        .heads = vc.heads,
        .depth = vc.depth,
        .intermediate = vc.intermediate,
        .out_hidden = text_hidden,
        .merger_mid = text_hidden,
        .image_token = vc.image_token,
        .vision_start = vc.vision_start,
        .vision_end = vc.vision_end,
        .video_token = vc.video_token,
    };
}

/// get_rope_index for one prompt: each token's time, height and width positions into `pos`; returns the rope delta.
pub fn positions(ids: []const u32, image: u32, video: u32, grids: []const Grid, merge: u32, pos: [3][]i32) !i64 {
    for (pos) |p| if (p.len != ids.len) return error.BadVisionSpans;
    var cur: i64 = 0;
    var i: usize = 0;
    var g: usize = 0;
    while (i < ids.len) {
        if (ids[i] != image and ids[i] != video) {
            for (pos) |p| p[i] = @intCast(cur);
            cur += 1;
            i += 1;
            continue;
        }
        if (g == grids.len) return error.BadVisionSpans;
        const gh: usize = grids[g].h / merge;
        const gw: usize = grids[g].w / merge;
        if (gh == 0 or gw == 0 or i + gh * gw > ids.len) return error.BadVisionSpans;
        for (0..gh * gw) |k| {
            if (ids[i + k] != ids[i]) return error.BadVisionSpans;
            pos[0][i + k] = @intCast(cur);
            pos[1][i + k] = @intCast(cur + @as(i64, @intCast(k / gw)));
            pos[2][i + k] = @intCast(cur + @as(i64, @intCast(k % gw)));
        }
        i += gh * gw;
        if (i < ids.len and ids[i] == ids[i - 1]) return error.BadVisionSpans; // a run longer than its grid
        cur += @intCast(@max(gh, gw));
        g += 1;
    }
    if (g != grids.len) return error.BadVisionSpans;
    return cur - @as(i64, @intCast(ids.len));
}

test "Ling vision: rope pairs split 8 time, 12 height and 12 width, height first" {
    var n = [_]usize{ 0, 0, 0 };
    for (0..32) |p| n[@backingInt(axis(p, .{ 8, 12, 12 }))] += 1;
    try std.testing.expectEqual([_]usize{ 8, 12, 12 }, n);
    try std.testing.expectEqual(Axis.h, axis(0, .{ 8, 12, 12 }));
    try std.testing.expectEqual(Axis.w, axis(23, .{ 8, 12, 12 }));
    try std.testing.expectEqual(Axis.t, axis(24, .{ 8, 12, 12 }));
}

test "Ling vision: a 256-pixel picture's positions and delta match get_rope_index" {
    const img: u32 = 157157;
    var ids: [5 + 64 + 3]u32 = @splat(7);
    for (ids[5..69]) |*x| x.* = img;
    var p: [3][ids.len]i32 = undefined;
    const delta = try positions(&ids, img, 156909, &.{.{ .h = 16, .w = 16 }}, 2, .{ &p[0], &p[1], &p[2] });
    try std.testing.expectEqual(@as(i64, -56), delta); // the reference's rope delta for red.png
    try std.testing.expectEqual([3]i32{ 4, 4, 4 }, .{ p[0][4], p[1][4], p[2][4] });
    try std.testing.expectEqual([3]i32{ 5, 5, 6 }, .{ p[0][6], p[1][6], p[2][6] });
    try std.testing.expectEqual([3]i32{ 5, 12, 12 }, .{ p[0][68], p[1][68], p[2][68] });
    try std.testing.expectEqual([3]i32{ 13, 13, 13 }, .{ p[0][69], p[1][69], p[2][69] });
}

test "Ling vision: video frame pairs split by timestamps each start at the running position" {
    const vid: u32 = 156909;
    var ids: [4 * 65]u32 = @splat(vid);
    for (0..4) |f| ids[f * 65] = 9; // "<0.2 seconds>" and the like
    var p: [3][ids.len]i32 = undefined;
    const g: Grid = .{ .h = 16, .w = 16 };
    const delta = try positions(&ids, 157157, vid, &.{ g, g, g, g }, 2, .{ &p[0], &p[1], &p[2] });
    try std.testing.expectEqual(@as(i64, -224), delta); // the reference's rope delta for the clip
    try std.testing.expectEqual(@as(i32, 10), p[0][65 + 1]); // second pair: 1 + 8 + 1
    const short = positions(&ids, 157157, vid, &.{ g, g, g }, 2, .{ &p[0], &p[1], &p[2] });
    try std.testing.expectError(error.BadVisionSpans, short);
}

test "video: the checkpoint's v1_fetch_video frames, sizes and pair times" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // The served test clip (tools/vision_clip.py): eight 256 x 256 frames at 2 fps, read as four pairs, 318 tokens.
    const Plan = struct { indices: []u32, distinct: []u32, times: []f64, width: u32, height: u32, h: u32, w: u32 };
    const clip = .{ .frames = @as(u64, 8), .rate_num = @as(u64, 2), .rate_den = @as(u64, 1), .width = @as(u32, 256), .height = @as(u32, 256) };
    const p = try clipPlan(Plan, a, clip, 16384, video_frames, 4096);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, p.indices);
    try std.testing.expectEqual([2]u32{ 256, 256 }, [2]u32{ p.h, p.w });
    try std.testing.expectEqualSlices(f64, &.{ 0.25, 1.25, 2.25, 3.25 }, p.times);
    try std.testing.expectEqual(@as(u32, 4 * 64), @as(u32, @intCast(p.times.len)) * (p.h / factor) * (p.w / factor));
    // Other clip shapes, pinned to the checkpoint's own functions (tools/vision_clip_ref.py): frames read, sizes.
    const Case = struct { frames: u64, num: u64, den: u64, h: u32, w: u32, n: usize, first: [3]u32, last: u32, size: [2]u32, tenths: []const u32 };
    const cases = [_]Case{
        .{ .frames = 300, .num = 30, .den = 1, .h = 360, .w = 640, .n = 20, .first = .{ 0, 15, 31 }, .last = 299, .size = .{ 352, 640 }, .tenths = &.{ 2, 12, 22, 32, 42, 52, 62, 72, 82, 92 } },
        .{ .frames = 1816, .num = 30000, .den = 1001, .h = 480, .w = 854, .n = 32, .first = .{ 0, 58, 117 }, .last = 1815, .size = .{ 384, 704 }, .tenths = &.{ 9, 47, 85, 123, 161, 199, 237, 275, 312, 350, 388, 426, 464, 502, 540, 578 } },
        .{ .frames = 30, .num = 30, .den = 1, .h = 64, .w = 64, .n = 2, .first = .{ 0, 29, 29 }, .last = 29, .size = .{ 224, 224 }, .tenths = &.{2} },
        .{ .frames = 90, .num = 30, .den = 1, .h = 1080, .w = 1920, .n = 6, .first = .{ 0, 17, 35 }, .last = 89, .size = .{ 928, 1664 }, .tenths = &.{ 2, 12, 22 } },
        .{ .frames = 7, .num = 2, .den = 1, .h = 100, .w = 300, .n = 6, .first = .{ 0, 1, 2 }, .last = 6, .size = .{ 128, 384 }, .tenths = &.{ 3, 15, 26 } },
    };
    for (cases) |c| {
        const src = .{ .frames = c.frames, .rate_num = c.num, .rate_den = c.den, .width = c.w, .height = c.h };
        const q = try clipPlan(Plan, a, src, 16384, video_frames, 4096);
        try std.testing.expectEqual(c.n, q.indices.len);
        try std.testing.expectEqualSlices(u32, c.first[0..@min(3, c.n)], q.indices[0..@min(3, c.n)]);
        try std.testing.expectEqual(c.last, q.indices[c.n - 1]);
        try std.testing.expectEqual(c.size, [2]u32{ q.h, q.w });
        try std.testing.expectEqual(c.tenths.len, q.times.len);
        for (c.tenths, q.times) |want, t| try std.testing.expectEqual(@as(f64, @floatFromInt(want)), roundEven(t * 10));
    }
    // a short token budget shrinks the frames; one with no room for a pair is refused
    const small = try clipPlan(Plan, a, clip, 64, video_frames, 4096);
    try std.testing.expectEqual([2]u32{ 128, 128 }, [2]u32{ small.h, small.w });
    try std.testing.expectError(error.VideoTooLarge, clipPlan(Plan, a, clip, 3, video_frames, 4096));
}
