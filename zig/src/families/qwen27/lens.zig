//! The lens's own tap planes: the operator's layers, reduced on the host once the pass has run.
const std = @import("std");
const mtl = @import("metal");

/// The recording device the host tests use: the planes live in host memory, no GPU runs.
fn recordingDevice(allocations: *mtl.Allocations) mtl.Device {
    return .{ .allocations = allocations };
}

/// The most lens layers a start-up flag may name.
pub const max_layers = 8;
/// The most rows one pass records: the frame's (gpu_frame.zig's max_rows).
pub const max_rows = 2048;

/// One watched row's reduced values: the norm, the change from the layer before it, the direction's projection.
pub const Row = struct {
    norm: f32,
    delta: f32,
    project: f32,
};

pub const Lens = struct {
    buffer: mtl.Buffer, // [capacity][count * width] bf16: a row's planes side by side
    capacity: u32,
    width: u32,
    ids: [max_layers]usize = @splat(0),
    count: usize = 0,
    /// One direction per watched layer, the operator's file's (null: the projection stays 0).
    directions: ?[]const []const f32 = null,
    /// The finished pass's published rows (null: none to read).
    read: ?Read = null,
    /// The rows the pass now recording has written so far (0: none).
    rows: u32 = 0,
    /// Which watched layers this pass has recorded (bit k: layer k's plane).
    seen: u16 = 0,
    /// The pass now recording; each `beginPass` bumps it, and a read from an older one is stale.
    generation: u64 = 0,

    /// `layers`: the operator's rising, distinct, in-range layer ids; `capacity` the frame's rows.
    pub fn init(device: mtl.Device, capacity: u32, width: u32, layers: []const usize) !Lens {
        if (capacity == 0 or capacity > max_rows or width == 0) return error.BadLensShape;
        try checkLayers(layers);
        const buffer = try planesBuffer(device, capacity, width, layers.len);
        @memset(buffer.slice(u8, buffer.length()), 0);
        return .{
            .buffer = buffer,
            .capacity = capacity,
            .width = width,
            .ids = blk: {
                var ids: [max_layers]usize = @splat(0);
                for (layers, 0..) |l, i| ids[i] = l;
                break :blk ids;
            },
            .count = layers.len,
        };
    }

    pub fn deinit(l: Lens) void {
        l.buffer.deinit();
    }

    fn planesBuffer(device: mtl.Device, capacity: u32, width: u32, layers: usize) !mtl.Buffer {
        const bytes = try std.math.mul(usize, try std.math.mul(usize, capacity, width), 2 * layers);
        return device.buffer(bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    }

    /// The operator's direction file: one slice per watched layer, each `width` long, or none.
    pub fn setDirections(l: *Lens, directions: ?[]const []const f32) !void {
        if (directions) |d| {
            if (d.len != l.count) return error.BadLensDirection;
            for (d) |slice| if (slice.len != l.width) return error.BadLensDirection;
        }
        l.directions = directions;
    }

    /// A pass starts recording: the old read is stale, and the row count resets for this pass.
    pub fn beginPass(l: *Lens) void {
        l.generation +%= 1;
        l.rows = 0;
        l.seen = 0;
        l.read = null;
    }

    /// The plane a layer's rows land in; a layer the lens does not watch records nothing.
    fn plane(l: *const Lens, layer: usize) ?struct { index: usize, offset: usize } {
        const index = std.mem.indexOfScalar(usize, l.ids[0..l.count], layer) orelse return null;
        return .{ .index = index, .offset = index * @as(usize, l.capacity) * l.width * 2 };
    }

    /// A pass's rows for `layer` into the lens's own plane, from plane row 0; the drafter's taps are untouched.
    pub fn record(l: *Lens, glue: anytype, e: anytype, layer: usize, hidden: mtl.Buffer, rows: u32) !void {
        if (rows == 0 or rows > l.capacity) return error.BadLensShape;
        if (l.rows != 0 and rows != l.rows) return error.BadLensShape;
        const p = l.plane(layer) orelse return;
        const bit = @as(u16, 1) << @intCast(p.index);
        if (l.seen & bit != 0) return error.DuplicateLensLayer;
        try glue.unstack(e, .{ .buffer = hidden, .offset = 0 }, .{ .buffer = l.buffer, .offset = p.offset }, .{ .rows = rows, .width = l.width, .stride = l.width, .offset = 0 });
        e.barrier();
        l.rows = rows;
        l.seen |= bit;
    }

    /// The pass finished: publish its rows only when every watched layer recorded them.
    pub fn passFinished(l: *Lens, first: u64, count: u32) void {
        if (count == 0 or count > l.rows or count > l.capacity or l.seen != fullMask(l.count)) {
            l.read = null;
            return;
        }
        l.read = .{ .first = first, .count = count, .generation = l.generation };
    }

    /// The watched rows' reduced values, or none for a range the pass did not write.
    pub fn take(l: *Lens, a: std.mem.Allocator, first: u64, count: u32) !?[]Row {
        const r = l.read orelse return null;
        if (count == 0 or first < r.first or count > r.count) return null;
        const into: u64 = first - r.first;
        if (into > r.count or count > r.count - @as(u32, @intCast(into))) return null;
        if (r.generation != l.generation) return null;
        const rel: usize = @intCast(into);
        const rows = try a.alloc(Row, count);
        errdefer a.free(rows);
        const words: [*]const u16 = @ptrCast(@alignCast(l.buffer.contents()));
        for (0..count) |i| {
            var out: Row = .{ .norm = 0, .delta = 0, .project = 0 };
            var previous: f32 = 0;
            for (l.ids[0..l.count], 0..) |_, k| {
                const base = (k * @as(usize, l.capacity) + rel + i) * l.width;
                var sum: f32 = 0;
                for (0..l.width) |w| {
                    const v: f32 = @bitCast(@as(u32, words[base + w]) << 16);
                    sum += v * v;
                }
                const norm: f32 = @sqrt(sum);
                if (k == 0) {
                    out.norm = norm;
                    previous = norm;
                } else {
                    out.delta += norm - previous;
                    previous = norm;
                }
                if (l.directions) |d| {
                    var dot: f32 = 0;
                    for (0..l.width) |w| {
                        const v: f32 = @bitCast(@as(u32, words[base + w]) << 16);
                        dot += v * d[k][w];
                    }
                    out.project += dot;
                }
            }
            rows[i] = out;
        }
        return rows;
    }
};

fn fullMask(count: usize) u16 {
    return @intCast((@as(u16, 1) << @intCast(count)) - 1);
}

/// A completed pass the tests fake without a device: every watched layer's rows are in.
fn fakePass(l: *Lens, rows: u32) void {
    l.rows = rows;
    l.seen = fullMask(l.count);
}

/// One finished pass's lens rows: their cache start, count, and the pass that wrote them.
pub const Read = struct {
    first: u64,
    count: u32,
    generation: u64,
};

/// The layer ids a lens may watch: 1 to `max_layers`, rising, distinct.
fn checkLayers(layers: []const usize) error{BadLensLayers}!void {
    if (layers.len == 0 or layers.len > max_layers) return error.BadLensLayers;
    for (layers, 0..) |l, i| {
        if (i > 0 and l <= layers[i - 1]) return error.BadLensLayers;
    }
}

test "lens planes hold every watched layer once, rising and distinct" {
    var allocations: mtl.Allocations = .{};
    defer std.testing.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 8, 16, &.{ 5, 19, 33 });
    defer l.deinit();
    for ([_]usize{ 5, 19, 33 }, 0..) |layer, k| {
        const p = l.plane(layer).?;
        try std.testing.expectEqual(k, p.index);
    }
    try std.testing.expect(l.plane(7) == null);
}

test "lens refuses layers out of order, repeated, or none at all" {
    const t = std.testing;
    for ([_][]const usize{ &.{ 19, 5 }, &.{ 5, 5 }, &.{} }) |layers| {
        try t.expectError(error.BadLensLayers, checkLayers(layers));
    }
}

test "lens directions must name one slice per watched layer, each the width wide" {
    const t = std.testing;
    var allocations: mtl.Allocations = .{};
    defer t.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 8, 16, &.{ 5, 19 });
    defer l.deinit();
    try l.setDirections(null);
    const one = [_][]const f32{&.{ 1, 2 }};
    try t.expectError(error.BadLensDirection, l.setDirections(&one));
    const wide = [_][]const f32{ &.{ 1, 2 }, &.{ 3, 4 } };
    try t.expectError(error.BadLensDirection, l.setDirections(&wide));
    var fit: [2][]const f32 = undefined;
    var made: usize = 0;
    defer for (fit[0..made]) |d| t.allocator.free(d);
    for (&fit, 0..) |*d, i| {
        const buf = try t.allocator.alloc(f32, 16);
        @memset(buf, 0);
        buf[0] = @floatFromInt(i + 1);
        d.* = buf;
        made += 1;
    }
    try l.setDirections(&fit);
    try t.expect(l.directions != null);
}

test "beginPass invalidates the published read and resets the pass's rows" {
    const t = std.testing;
    var allocations: mtl.Allocations = .{};
    defer t.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 8, 16, &.{5});
    defer l.deinit();
    l.beginPass();
    fakePass(&l, 4);
    l.passFinished(0, 4);
    try t.expect(l.read != null);
    const before = l.generation;
    l.beginPass();
    try t.expect(l.read == null);
    try t.expectEqual(@as(u32, 0), l.rows);
    try t.expectEqual(before + 1, l.generation);
    // A read from the new pass takes the planes as they now stand.
    fakePass(&l, 4);
    l.passFinished(0, 4);
    const rows = (try l.take(t.allocator, 0, 1)).?;
    defer t.allocator.free(rows);
    try t.expectEqual(@as(f32, 0), rows[0].norm);
}

test "a pass past the planes or an empty one publishes nothing" {
    const t = std.testing;
    var allocations: mtl.Allocations = .{};
    defer t.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 8, 16, &.{5});
    defer l.deinit();
    l.beginPass();
    fakePass(&l, 4);
    l.passFinished(0, 8);
    try t.expect(l.read == null);
    l.passFinished(0, 0);
    try t.expect(l.read == null);
    fakePass(&l, 4);
    l.passFinished(0, 4);
    try t.expect(l.read != null);
}

test "take refuses rows the pass did not write and slices inside the read" {
    const t = std.testing;
    var allocations: mtl.Allocations = .{};
    defer t.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 8, 16, &.{5});
    defer l.deinit();
    l.beginPass();
    fakePass(&l, 4);
    l.passFinished(2, 4);
    try t.expect((try l.take(t.allocator, 0, 2)) == null);
    try t.expect((try l.take(t.allocator, 6, 2)) == null);
    const rows = (try l.take(t.allocator, 2, 2)).?;
    defer t.allocator.free(rows);
    try t.expectEqual(@as(usize, 2), rows.len);
    for (rows) |row| try t.expectEqual(@as(f32, 0), row.norm);
    l.beginPass();
    try t.expect((try l.take(t.allocator, 2, 1)) == null);
}

test "changing the pass's row count takes a beginPass between the passes" {
    const t = std.testing;
    var allocations: mtl.Allocations = .{};
    defer t.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 8, 16, &.{5});
    defer l.deinit();
    l.beginPass();
    fakePass(&l, 4);
    l.passFinished(0, 4);
    try t.expect(l.read != null);
    // A second pass of another size records after its own beginPass, which reset the count.
    l.beginPass();
    const glue = Glue{};
    var e = glue.encoder();
    defer e.deinit();
    try std.testing.expectError(error.BadLensShape, l.record(glue, e, 5, undefined, 0));
    try l.record(glue, e, 5, undefined, 1);
    try t.expectEqual(@as(u32, 1), l.rows);
    try t.expectEqual(fullMask(1), l.seen);
    //  A second record of the same layer in one pass is refused before its plane is touched.
    try std.testing.expectError(error.DuplicateLensLayer, l.record(glue, e, 5, undefined, 1));
    l.passFinished(0, 1);
    try t.expect(l.read != null);
}

test "an incomplete pass publishes nothing: a layer the lens watches but the pass missed" {
    const t = std.testing;
    var allocations: mtl.Allocations = .{};
    defer t.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 4, 8, &.{ 5, 19 });
    defer l.deinit();
    const glue = Glue{};
    var e = glue.encoder();
    defer e.deinit();
    l.beginPass();
    try l.record(glue, e, 5, undefined, 2);
    try t.expectEqual(@as(u32, 2), l.rows);
    //  Layer 19's plane was never written: publishing would report zeros as current.
    l.passFinished(0, 2);
    try t.expect(l.read == null);
    try t.expect((try l.take(t.allocator, 0, 1)) == null);
    //  Recording the missing layer completes the pass.
    try l.record(glue, e, 19, undefined, 2);
    l.passFinished(0, 2);
    try t.expect(l.read != null);
    const rows = (try l.take(t.allocator, 0, 1)).?;
    defer t.allocator.free(rows);
    try t.expectEqual(@as(f32, 0), rows[0].norm);
}

test "the host reduces the recorded BF16 rows to norms, deltas and the direction's projection" {
    const t = std.testing;
    var allocations: mtl.Allocations = .{};
    defer t.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 4, 8, &.{ 5, 19 });
    defer l.deinit();
    const dir = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    const dirs = [_][]const f32{ &dir, &dir };
    try l.setDirections(&dirs);
    // Plane 0 row 0 is 1.0, plane 1 row 0 is 0.5, as BF16 words the host widens to F32.
    const words = l.buffer.slice(u16, 2 * 4 * 8);
    for (0..8) |w| {
        words[w] = 0x3f80;
        words[4 * 8 + w] = 0x3f00;
    }
    l.beginPass();
    l.rows = 2;
    l.seen = fullMask(2);
    l.passFinished(0, 2);
    const rows = (try l.take(t.allocator, 0, 2)).?;
    defer t.allocator.free(rows);
    try t.expectEqual(@as(usize, 2), rows.len);
    try std.testing.expectEqual(@as(f32, @sqrt(@as(f32, 8))), rows[0].norm); // plane 0: eight lanes of 1.0
    try std.testing.expectEqual(@as(f32, @sqrt(@as(f32, 2)) - @sqrt(@as(f32, 8))), rows[0].delta); // plane 1 eight 0.5s
    try std.testing.expectEqual(@as(f32, 1.5), rows[0].project); // 1 + 0.5, one per watched layer
    try std.testing.expectEqual(@as(f32, 0), rows[1].norm);
    try std.testing.expectEqual(@as(f32, 0), rows[1].delta);
    try std.testing.expectEqual(@as(f32, 0), rows[1].project);
    //  A read from an older pass is stale even when the range still looks published.
    const stale = l.read.?;
    l.beginPass();
    l.read = stale;
    try t.expect((try l.take(t.allocator, 0, 1)) == null);
}

test "an absolute cache position past the plane capacity still reads the pass's rows" {
    const t = std.testing;
    var allocations: mtl.Allocations = .{};
    defer t.expectEqual(@as(usize, 0), allocations.live) catch unreachable;
    var l = try Lens.init(recordingDevice(&allocations), 8, 16, &.{5});
    defer l.deinit();
    l.beginPass();
    l.rows = 1;
    l.seen = fullMask(1);
    // One row recorded from plane row 0, at cache position 8: the local count fits, and the
    l.passFinished(8, 1);
    try t.expect(l.read != null);
    const rows = (try l.take(t.allocator, 8, 1)).?;
    defer t.allocator.free(rows);
    try t.expectEqual(@as(usize, 1), rows.len);
    //  The endpoint arithmetic cannot wrap: a start past the read's end reads none.
    try t.expect((try l.take(t.allocator, std.math.maxInt(u64), 1)) == null);
    try t.expect((try l.take(t.allocator, 8, std.math.maxInt(u32))) == null);
}

const Glue = struct {
    fn encoder(_: Glue) Encoder {
        return .{};
    }
    fn unstack(_: Glue, _: Encoder, _: anytype, _: anytype, _: anytype) !void {}
};

const Encoder = struct {
    fn barrier(_: Encoder) void {}
    fn deinit(_: Encoder) void {}
};
