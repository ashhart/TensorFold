//! Shared image and video preparation adapters bridging family processors to `engine_api`.
const std = @import("std");
const api = @import("engine_api.zig");
const Allocator = std.mem.Allocator;

/// Copy the common image patch fields from a family-prepared image struct into `api.PreparedImage`.
pub fn preparedImage(p: anytype) api.PreparedImage {
    return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
}

/// Convert a slice of family-prepared video groups into `api.PreparedImage` entries allocated from `a`.
pub fn preparedGroups(a: Allocator, src_groups: anytype) ![]api.PreparedImage {
    const groups = try a.alloc(api.PreparedImage, src_groups.len);
    for (groups, src_groups) |*dst, g| dst.* = preparedImage(g);
    return groups;
}

/// Bridge `api.VideoSource` onto a family video `Source` whose `decode` receives `*Sink` with `.take(...)`.
pub fn VideoAdapter(comptime Sink: type, comptime Source: type) type {
    return struct {
        src: api.VideoSource,

        pub fn source(self: *@This()) Source {
            return .{
                .frames = self.src.frames,
                .rate_num = self.src.rate_num,
                .rate_den = self.src.rate_den,
                .width = self.src.width,
                .height = self.src.height,
                .ctx = self,
                .decode = decode,
            };
        }

        fn decode(c: *anyopaque, indices: []const u32, sink: *Sink) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(c));
            const into = struct {
                fn take(s: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
                    const g: *Sink = @ptrCast(@alignCast(s));
                    try g.take(k, rgb, w, h, stride);
                }
            }.take;
            try self.src.decode(self.src.ctx, indices, .{ .ctx = sink, .take = into });
        }
    };
}

test "vision_bridge: preparedImage and preparedGroups preserve patch metadata" {
    const Local = struct { pixels: []const f32, gh: u32, gw: u32, tokens: u32, hash: [32]u8 };
    const pix = [_]f32{ 1.0, 2.0 };
    const items = [_]Local{
        .{ .pixels = &pix, .gh = 4, .gw = 6, .tokens = 12, .hash = @splat(0x5a) },
    };
    const groups = try preparedGroups(std.testing.allocator, &items);
    defer std.testing.allocator.free(groups);
    try std.testing.expectEqual(@as(usize, 1), groups.len);
    try std.testing.expectEqual(@as(u32, 4), groups[0].gh);
    try std.testing.expectEqual(@as(u32, 6), groups[0].gw);
    try std.testing.expectEqual(@as(u32, 12), groups[0].tokens);
    try std.testing.expectEqualSlices(f32, &pix, groups[0].pixels);
}
