const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The PLE n-gram table's scale scalar, read from the main index's shard or from the split directory.
        const std = @import("std");
        const ple = @import("cuda_ple.zig").NS(S);
        const ple_split = @import("cuda_ple_split.zig").NS(S);

        pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, wm: std.json.ObjectMap, name: []const u8, required: bool) !f32 {
            const file = wm.get(name) orelse return if (required) error.MissingTensor else 1;
            const path = try std.fs.path.join(gpa, &.{ dir, file.string });
            defer gpa.free(path);
            return readAt(gpa, io, path, name);
        }

        fn readAt(gpa: std.mem.Allocator, io: std.Io, path: []const u8, name: []const u8) !f32 {
            var opened = try ple.Open.load(gpa, io, path);
            defer opened.close(gpa);
            const t = opened.file.get(name) orelse return error.MissingTensor;
            if (t.numel() != 1) return error.UnexpectedTensor;
            return switch (t.dtype) {
                .f32 => @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little)),
                .f64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, t.bytes[0..8], .little)))),
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[0..2], .little)) << 16),
                else => error.UnexpectedTensor,
            };
        }

        /// The table's scale from wherever it lives; a split-resident scale must be finite, and its absence is named.
        pub fn from(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, wm: std.json.ObjectMap, loc: *const ple_split.Located, name: []const u8, required: bool) !f32 {
            if (loc.source == .index) return read(gpa, io, dir, wm, name, required);
            const path = (try ple_split.scalePath(loc, name, required)) orelse return 1;
            const v = readAt(gpa, io, path, name) catch |err| return ple_split.scaleFailed(path, name, err);
            try ple_split.checkScale(path, name, v);
            return v;
        }
    };
}
