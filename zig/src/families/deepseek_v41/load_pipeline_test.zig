//! Ownership and byte equivalence of the double-buffered host pipeline, including errors on either side.
const std = @import("std");
const t = std.testing;
const pipeline = @import("load_pipeline.zig");
const Value = std.atomic.Value(usize);
const Image = struct {
    owner: *Context,
    bytes: []u8,
    pub fn deinit(i: *Image) void {
        i.owner.a.free(i.bytes);
        _ = i.owner.live.fetchSub(1, .seq_cst);
    }
};
const Context = struct {
    a: std.mem.Allocator,
    live: Value = .init(0),
    built: usize = 0,
    uploaded: usize = 0,
    fail_build: ?usize = null,
    fail_upload: ?usize = null,
    out: [9][64]u8 = undefined,

    pub fn build(c: *Context, i: usize) !Image {
        const bytes = try c.a.alloc(u8, 64);
        errdefer c.a.free(bytes);
        if (c.fail_build == i) return error.BuildFailed;
        for (bytes, 0..) |*b, j| b.* = @truncate(i *% 19 +% j);
        const live = c.live.fetchAdd(1, .seq_cst) + 1;
        if (live > 2) @panic("more than two host layers");
        c.built += 1;
        return .{ .owner = c, .bytes = bytes };
    }
    pub fn upload(c: *Context, i: usize, image: *const Image) !void {
        if (c.fail_upload == i) return error.UploadFailed;
        @memcpy(&c.out[i], image.bytes);
        c.uploaded += 1;
    }
};

test "load pipeline: serial and overlapping uploads have identical bytes and at most two live layers" {
    var serial: Context = .{ .a = t.allocator };
    var parallel: Context = .{ .a = t.allocator };
    try pipeline.run(Image, &serial, 9, false);
    try pipeline.run(Image, &parallel, 9, true);
    try t.expectEqualSlices(u8, std.mem.asBytes(&serial.out), std.mem.asBytes(&parallel.out));
    try t.expectEqual(@as(usize, 9), parallel.uploaded);
    try t.expectEqual(@as(usize, 0), parallel.live.load(.seq_cst));
}

test "load pipeline: producer and consumer failures join and release both host owners" {
    for (0..9) |index| {
        var producer: Context = .{ .a = t.allocator, .fail_build = index };
        try t.expectError(error.BuildFailed, pipeline.run(Image, &producer, 9, true));
        try t.expectEqual(index, producer.uploaded);
        try t.expectEqual(@as(usize, 0), producer.live.load(.seq_cst));
        var consumer: Context = .{ .a = t.allocator, .fail_upload = index };
        try t.expectError(error.UploadFailed, pipeline.run(Image, &consumer, 9, true));
        try t.expectEqual(index, consumer.uploaded);
        try t.expectEqual(@as(usize, 0), consumer.live.load(.seq_cst));
    }
    var empty: Context = .{ .a = t.allocator };
    try pipeline.run(Image, &empty, 0, true);
    try t.expectEqual(@as(usize, 0), empty.built);
}
