//! GLM-5.4's image positions from a request's pictures and video frames to every rank's scratch, on a faked driver.
const std = @import("std");
const cuda = @import("cuda");
const fw = @import("cuda_forward.zig");
const images = @import("cuda_images.zig");
const axes = @import("cuda_axes.zig");
const vision = @import("cuda_vision.zig");
const Image = @import("lanes").stream.Image;
const Fake = @import("cuda_images_interleave_test.zig").Fake;
const Row = [3]i32;
const expectEqualSlices = std.testing.expectEqualSlices;

/// Three words, a frame pair of 2 x 2 tokens, its neighbour's two timestamp words, that pair, a word.
const video = [_]Image{ .{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 3, .tokens = 4 }, .{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 9, .tokens = 4 } };
/// Their time, height and width by the release's get_rope_index: each pair a grid of its own, at one time.
const places = [_]Row{
    .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 2, 2, 2 }, .{ 3, 3, 3 }, .{ 3, 3, 4 }, .{ 3, 4, 3 }, .{ 3, 4, 4 },
    .{ 5, 5, 5 }, .{ 6, 6, 6 }, .{ 7, 7, 7 }, .{ 7, 7, 8 }, .{ 7, 8, 7 }, .{ 7, 8, 8 }, .{ 9, 9, 9 },
};

fn encode(_: *vision.Tower, _: *vision.Run, _: []const f32, _: [3]u32, _: u64) !void {}

/// Shifts from row `lo` on, as the places they stand for.
fn placed(out: []Row, lo: usize) []Row {
    for (out, lo..) |*r, row| for (r) |*x| {
        x.* += @intCast(row);
    };
    return out;
}

/// Image rows on fake device memory, with room for `host.len` rows a pass.
fn setUp(v: *images.Images, d: *cuda.Driver, host: []Row, map: []i32) void {
    Fake.install(d);
    const mem: cuda.DeviceBuffer = .{ .d = d, .ptr = 0x1000, .len = 1 << 20, .borrowed = true };
    v.* = .{ .gpa = std.testing.allocator, .io = std.testing.io, .d = d, .module = undefined, .run = .{ .stream = .{ .d = d, .handle = @ptrFromInt(0x55) }, .f = undefined }, .tower = @as(vision.Tower, undefined), .rows = mem, .width = 6144, .axes = .{ .buf = mem, .host = host }, .map = mem, .host_map = map, .limits = .{ .image_tokens = 16, .max_images = 4 } };
}

fn tearDown(v: *images.Images) void {
    v.run.stream.synchronize() catch unreachable; // the owner's pinned sources are released by a completed wait
    var it = v.saved.valueIterator();
    while (it.next()) |s| {
        s.rows.free();
        s.spans.deinit(v.gpa);
    }
    v.saved.deinit(v.gpa);
    v.spans.deinit(v.gpa);
}

test "GLM-5.4 images: a video's frame pairs are placed as the release places them, whole or resumed past a pair" {
    var d: cuda.Driver = undefined;
    var host: [16]Row = undefined;
    var map: [16]i32 = undefined;
    var v: images.Images = undefined;
    setUp(&v, &d, &host, &map);
    defer tearDown(&v);
    var got: [places.len]Row = undefined;
    try v.beginUsing(0, &video, 0, encode);
    try std.testing.expectEqual(@as(usize, 8), v.rowCount());
    try std.testing.expect(v.shifted(0, &got, 0));
    try expectEqualSlices(Row, &places, placed(&got, 0));
    // a kept state holds the first pair: no row of it is read again, and the rows after it stay where they were
    try v.beginUsing(0, &video, 8, encode);
    try std.testing.expectEqual(images.Span.held, v.spans.items[0].row);
    try std.testing.expectEqual(@as(usize, 4), v.rowCount());
    try std.testing.expect(v.shifted(0, got[8..], 8));
    try expectEqualSlices(Row, places[8..], placed(got[8..], 8));
    // GLM-5.3-Flash has one position a row, so a pair it holds leaves no span
    const x = v.axes;
    v.axes = null;
    defer v.axes = x;
    try v.beginUsing(0, &video, 8, encode);
    try std.testing.expectEqual(@as(usize, 1), v.spans.items.len);
}

test "GLM-5.4 images: a stream put aside keeps its places, and one without images has none" {
    var d: cuda.Driver = undefined;
    var host: [16]Row = undefined;
    var map: [16]i32 = undefined;
    var v: images.Images = undefined;
    setUp(&v, &d, &host, &map);
    defer tearDown(&v);
    try v.beginUsing(1, &video, 0, encode);
    try v.activate(2);
    var got: [places.len]Row = undefined;
    try std.testing.expect(v.shifted(1, &got, 0));
    try expectEqualSlices(Row, &places, placed(&got, 0));
    for ([_]u32{ 2, 3 }) |slot| { // bound without images, and never seen
        try std.testing.expect(!v.shifted(slot, &got, 0));
        for (got) |r| try std.testing.expectEqual(Row{ 0, 0, 0 }, r);
    }
}

test "GLM-5.4 images: a pass's shifts reach every rank, each stream's at its own rows; text alone leaves none" {
    var d: cuda.Driver = undefined;
    var host: [16]Row = undefined;
    var map: [16]i32 = undefined;
    var v: images.Images = undefined;
    setUp(&v, &d, &host, &map);
    defer tearDown(&v);
    try v.beginUsing(1, &video, 0, encode);
    var st: [2]fw.State = undefined;
    st[0].pos = 2;
    st[0].mtp_len = 9;
    st[1].pos = 5;
    st[1].mtp_len = 5;
    var b: [2]fw.Buffers = undefined;
    for (&b) |*x| x.dsa.axes = null;
    const segs = [_]fw.Seg{ .{ .st = &st[1], .row0 = 0, .rows = 2, .image_slot = 2 }, .{ .st = &st[0], .row0 = 2, .rows = 4, .image_slot = 1 } };
    var ranks: [2]fw.Rank = undefined;
    for (&ranks, &b) |*r, *x| r.* = .{ .w = undefined, .st = &st[0], .b = x, .segs = &segs };
    var m: fw.Modules = undefined;
    m.mods[1] = .{ .d = &d, .handle = null };
    var f: fw.Forward = .{ .d = &d, .m = &m, .stream = v.run.stream, .ranks = &ranks, .exchange = .local, .images = .{ .v = &v, .slot = 1 } };
    for ([_]struct { bool, usize }{ .{ false, 2 }, .{ true, 9 } }) |c| { // the pass's rows, then the MTP layer's
        try axes.place(&f, 6, c[0]);
        for (host[0..2]) |r| try std.testing.expectEqual(Row{ 0, 0, 0 }, r);
        try expectEqualSlices(Row, places[c[1]..][0..4], placed(host[2..6], c[1]));
        for (b) |x| try std.testing.expectEqual(v.axes.?.buf.ptr, x.dsa.axes.?.at);
    }
    for (&ranks) |*r| r.segs = &.{}; // one stream's pass, on the sequence the forward runs on
    try axes.place(&f, 4, false);
    try expectEqualSlices(Row, places[2..6], placed(host[0..4], 2));
    try std.testing.expectError(error.BadWindow, axes.place(&f, host.len + 1, false));
    const sent = Fake.ordered_uploads;
    f.images.?.slot = 2;
    try axes.place(&f, 4, false);
    for (b) |x| try std.testing.expect(x.dsa.axes == null);
    try std.testing.expectEqual(sent, Fake.ordered_uploads);
}
