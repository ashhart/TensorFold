//! Video frame sampling and preprocessing for mistral_contrastive (16 frames, linspace.round, keep_ratio 224).
const std = @import("std");
const api = @import("engine_api");
const image = @import("image.zig");

pub const num_frames: u32 = 16;

/// Sample `count` indices matching np.linspace(0, total - 1, count).round().
pub fn sampleIndices(a: std.mem.Allocator, total_frames: u64, count: u32) ![]u32 {
    if (total_frames == 0 or count == 0) return error.VideoTooShort;
    const out = try a.alloc(u32, count);
    if (count == 1 or total_frames == 1) {
        @memset(out, 0);
        return out;
    }
    const last: f64 = @floatFromInt(total_frames - 1);
    const denom: f64 = @floatFromInt(count - 1);
    for (out, 0..) |*slot, i| {
        const raw = @round(@as(f64, @floatFromInt(i)) * last / denom);
        const capped = @min(@as(u64, @intFromFloat(raw)), total_frames - 1);
        slot.* = @intCast(capped);
    }
    return out;
}

pub fn prepare(a: std.mem.Allocator, src: api.VideoSource) !api.PreparedEmbeddingVideo {
    const slots = try sampleIndices(a, src.frames, num_frames);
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
    if (slots.len == 0 or unique.items.len == 0) return error.VideoTooShort;

    const decoded = try a.alloc([]f32, unique.items.len);
    @memset(decoded, &.{});
    defer {
        for (decoded) |buf| if (buf.len > 0) a.free(buf);
        a.free(decoded);
    }

    const State = struct {
        a: std.mem.Allocator,
        decoded: [][]f32,
        gh: u32 = 0,
        gw: u32 = 0,
        tokens: u32 = 0,
        has_dims: bool = false,
        err: ?anyerror = null,

        fn take(ctx: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            if (k >= st.decoded.len or st.decoded[k].len != 0) {
                st.err = error.InvalidVideoFrame;
                return error.InvalidVideoFrame;
            }
            const prep = image.prepareRgbSlice(st.a, rgb, w, h, stride, image.video_target) catch |e| {
                st.err = e;
                return e;
            };
            if (!st.has_dims) {
                st.gh = prep.gh;
                st.gw = prep.gw;
                st.tokens = prep.tokens;
                st.has_dims = true;
            } else if (prep.gh != st.gh or prep.gw != st.gw) {
                st.a.free(prep.patches);
                st.err = error.InvalidVideoFrameSize;
                return error.InvalidVideoFrameSize;
            }
            st.decoded[k] = prep.patches;
        }
    };

    var st = State{ .a = a, .decoded = decoded };
    try src.decode(src.ctx, unique.items, .{ .ctx = &st, .take = State.take });
    if (st.err) |e| return e;
    if (!st.has_dims or st.gh == 0 or st.gw == 0) return error.InvalidVideoFrameSize;

    const frame_floats = decoded[0].len;
    if (frame_floats == 0) return error.InvalidVideoFrameSize;
    for (decoded) |buf| if (buf.len != frame_floats) return error.InvalidVideoFrameSize;

    const all = try a.alloc(f32, slots.len * frame_floats);
    for (slot_to_unique, 0..) |ui, si| {
        @memcpy(all[si * frame_floats ..][0..frame_floats], decoded[ui]);
    }
    const frames: u32 = @intCast(slots.len);
    return .{
        .pixels = all,
        .frames = frames,
        .gh = st.gh,
        .gw = st.gw,
        .tokens = frames * st.tokens,
    };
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

test "video prepare validates unique frame completeness and uniform dimensions" {
    const t = std.testing;
    const a = t.allocator;
    const Mock = struct {
        mode: enum { ok, skip_second, mismatch, oob_idx },
        fn source(self: *@This()) api.VideoSource {
            return .{ .ctx = self, .frames = 2, .rate_num = 24, .rate_den = 1, .width = 28, .height = 28, .decode = decode };
        }
        fn decode(ctx: *anyopaque, indices: []const u32, sink: api.FrameSink) anyerror!void {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            var small: [28 * 28 * 3]u8 = @splat(128);
            var wide: [56 * 28 * 3]u8 = @splat(128);
            for (indices, 0..) |_, k| {
                switch (self.mode) {
                    .ok => try sink.take(sink.ctx, k, &small, 28, 28, 28 * 3),
                    .skip_second => if (k == 0) try sink.take(sink.ctx, 0, &small, 28, 28, 28 * 3),
                    .mismatch => {
                        if (k == 0) try sink.take(sink.ctx, 0, &small, 28, 28, 28 * 3) else try sink.take(sink.ctx, k, &wide, 56, 28, 56 * 3);
                    },
                    .oob_idx => try sink.take(sink.ctx, indices.len, &small, 28, 28, 28 * 3),
                }
            }
        }
    };
    var ok_m = Mock{ .mode = .ok };
    const prep = try prepare(a, ok_m.source());
    defer a.free(prep.pixels);
    try t.expectEqual(num_frames, prep.frames);
    try t.expectEqual(@as(u32, 16), prep.gh);
    try t.expectEqual(@as(u32, 16), prep.gw);
    try t.expectEqual(num_frames * 64, prep.tokens);
    try t.expectEqual(@as(usize, num_frames * 16 * 16 * 3 * 14 * 14), prep.pixels.len);

    var skip_m = Mock{ .mode = .skip_second };
    try t.expectError(error.InvalidVideoFrameSize, prepare(a, skip_m.source()));

    var mis_m = Mock{ .mode = .mismatch };
    try t.expectError(error.InvalidVideoFrameSize, prepare(a, mis_m.source()));

    var oob_m = Mock{ .mode = .oob_idx };
    try t.expectError(error.InvalidVideoFrame, prepare(a, oob_m.source()));
}
