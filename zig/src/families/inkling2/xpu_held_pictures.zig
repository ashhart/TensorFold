//! The lane backend's picture rows: freed once the stream has drained, held while it cannot.
const std = @import("std");

pub fn Held(comptime Picture: type) type {
    return struct {
        list: std.ArrayList(Picture) = .empty, // a failed drain left these owned: queued work may still read them

        /// Frees `pics` and what was held once `stream` drains; else holds them (unlisted ones are never freed).
        pub fn drop(h: *@This(), gpa: std.mem.Allocator, stream: anytype, encoder: anytype, pics: []const ?Picture) void {
            const e = encoder orelse return;
            var any = h.list.items.len > 0;
            for (pics) |pic| any = any or pic != null;
            if (!any) return;
            if (!stream.drained()) {
                for (pics) |pic| if (pic) |x| h.list.append(gpa, x) catch {};
                return;
            }
            for (pics) |pic| if (pic) |x| e.free(e.ctx, x);
            for (h.list.items) |x| e.free(e.ctx, x);
            h.list.clearRetainingCapacity();
        }

        pub fn deinit(h: *@This(), gpa: std.mem.Allocator, stream: anytype, encoder: anytype) void {
            h.drop(gpa, stream, encoder, &.{});
            h.list.deinit(gpa);
        }
    };
}
