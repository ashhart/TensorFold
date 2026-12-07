//! Video frame sampling and preprocessing for mistral_contrastive (default 16 frames, linspace.round, keep_ratio 224).
const std = @import("std");
const api = @import("engine_api");
const image = @import("image.zig");

pub const num_frames: u32 = 16;

/// Sample `count` indices matching np.linspace(0, total - 1, count).round().
pub fn sampleIndices(a: std.mem.Allocator, total_frames: u64, count: u32) ![]u32 {
    if (total_frames == 0 or count == 0) return error.VideoTooShort;
    if (total_frames - 1 > std.math.maxInt(u32)) return error.InvalidVideoFrame;
    const out = try a.alloc(u32, count);
    if (count == 1 or total_frames == 1) {
        @memset(out, 0);
        return out;
    }
    const last: f64 = @floatFromInt(total_frames - 1);
    const denom: f64 = @floatFromInt(count - 1);
    for (out, 0..) |*slot, i| {
        const raw = @round(@as(f64, @floatFromInt(i)) * last / denom);
        const clamped = if (!std.math.isFinite(raw)) last else std.math.clamp(raw, 0.0, last);
        const capped = @min(@as(u64, @intFromFloat(clamped)), total_frames - 1);
        slot.* = @intCast(capped);
    }
    return out;
}

pub fn prepareWith(
    a: std.mem.Allocator,
    src: api.VideoSource,
    frame_count: u32,
    target_size: u32,
    transform: image.Transform,
) !api.PreparedEmbeddingVideo {
    const slots = try sampleIndices(a, src.frames, frame_count);
    defer a.free(slots);

    // Deduplicate sorted frame indices for a single FFmpeg pass over unique frames.
    var unique: std.ArrayList(u32) = .empty;
    defer unique.deinit(a);
    var slot_to_unique = try a.alloc(usize, slots.len);
    defer a.free(slot_to_unique);
    for (slots, 0..) |idx, si| {
        if (unique.items.len == 0 or unique.items[unique.items.len - 1] != idx) {
            try unique.append(a, idx);
        }
        slot_to_unique[si] = unique.items.len - 1;
    }

    const decoded = try a.alloc([]f32, unique.items.len);
    @memset(decoded, &.{});
    defer {
        for (decoded) |buf| if (buf.len > 0) a.free(buf);
        a.free(decoded);
    }

    const State = struct {
        a: std.mem.Allocator,
        decoded: [][]f32,
        target_size: u32,
        transform: image.Transform,
        gh: u32 = 0,
        gw: u32 = 0,
        tokens: u32 = 0,
        err: ?anyerror = null,

        fn take(ctx: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            if (k >= st.decoded.len or st.decoded[k].len != 0 or w == 0 or h == 0 or stride < @as(usize, w) * 3 or rgb.len < @as(usize, h) * stride) return error.InvalidVideoFrame;
            const prep = image.prepareRgbSliceWith(st.a, rgb, w, h, stride, st.target_size, st.transform) catch |e| {
                st.err = e;
                return e;
            };
            st.decoded[k] = prep.patches;
            if (k == 0) {
                st.gh = prep.gh;
                st.gw = prep.gw;
                st.tokens = prep.tokens;
            } else if (prep.gh != st.gh or prep.gw != st.gw) {
                return error.InvalidVideoFrameSize;
            }
        }
    };

    var st = State{ .a = a, .decoded = decoded, .target_size = target_size, .transform = transform };
    try src.decode(src.ctx, unique.items, .{ .ctx = &st, .take = State.take });
    if (st.err) |e| return e;
    if (st.gh == 0 or st.gw == 0) return error.InvalidVideoFrameSize;

    for (decoded) |buf| if (buf.len == 0 or buf.len != decoded[0].len) return error.InvalidVideoFrameSize;
    const frame_floats = decoded[0].len;
    const all = try a.alloc(f32, frame_count * frame_floats);
    for (slot_to_unique, 0..) |ui, si| {
        @memcpy(all[si * frame_floats ..][0..frame_floats], decoded[ui]);
    }
    return .{
        .pixels = all,
        .frames = frame_count,
        .gh = st.gh,
        .gw = st.gw,
        .tokens = frame_count * st.tokens,
    };
}

pub fn prepare(a: std.mem.Allocator, src: api.VideoSource) !api.PreparedEmbeddingVideo {
    return prepareWith(a, src, num_frames, image.video_target, .keep_ratio);
}

test "video frame sampling matches numpy linspace.round" {
    const a = std.testing.allocator;
    const s24 = try sampleIndices(a, 24, 16);
    defer a.free(s24);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 23 }, s24);

    const s1 = try sampleIndices(a, 1, 16);
    defer a.free(s1);
    for (s1) |v| try std.testing.expectEqual(@as(u32, 0), v);
}

test "mistral_contrastive custom video preprocessing and incomplete frames" {
    const t = std.testing;
    const Mock = struct {
        skip: bool = false,
        fn take(ptr: *anyopaque, picks: []const u32, sink: api.FrameSink) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const rgb: [28 * 28 * 3]u8 = @splat(32);
            for (picks, 0..) |_, i| {
                if (self.skip and i == picks.len - 1) continue;
                try sink.take(sink.ctx, i, &rgb, 28, 28, 28 * 3);
            }
        }
        fn source(self: *@This()) api.VideoSource {
            return .{ .frames = 4, .rate_num = 24, .rate_den = 1, .width = 28, .height = 28, .ctx = self, .decode = take };
        }
    };
    var mock: Mock = .{};
    const prep = try prepareWith(t.allocator, mock.source(), 8, 28, .squash);
    defer t.allocator.free(prep.pixels);
    try t.expectEqual(@as(u32, 8), prep.frames);
    try t.expectEqual(@as(u32, 8), prep.tokens);
    try t.expectEqual(@as(usize, 8 * 4 * 3 * 14 * 14), prep.pixels.len);
    mock.skip = true;
    try t.expectError(error.InvalidVideoFrameSize, prepareWith(t.allocator, mock.source(), 8, 28, .squash));
    const indices = try sampleIndices(t.allocator, @as(u64, std.math.maxInt(u32)) + 1, 4);
    defer t.allocator.free(indices);
    try t.expectEqual(std.math.maxInt(u32), indices[3]);
    try t.expectError(error.InvalidVideoFrame, sampleIndices(t.allocator, @as(u64, std.math.maxInt(u32)) + 2, 4));
}
