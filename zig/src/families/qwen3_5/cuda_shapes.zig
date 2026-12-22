//! Captured launch geometry, separate from the live counts read through the staged device tables.
const std = @import("std");
const cuda = @import("cuda");
const Round = @import("cuda_round.zig");
const explain = @import("cuda_explain.zig");

pub const Shape = struct {
    total: u16, // a prompt chunk's rows (up to Round.max_rows, never captured), or a window bucket
    nseg: u8,
    record: bool,
    prompt: bool,
    taps: bool,
    slots: u8,
    hidden: bool = false,
    rows: bool = false, // a readout piece: every row through the last layer and the final norm, no head
    paged: bool = false,
    mt2: bool = false,
    w2: bool = false, // TF_QWEN_DECODE_W2: tf_q35_attn_rows8_w2_whole in place of tf_q35_attn_rows8_whole
    join: bool = false, // a paged forward whose streams share pages (Seg.share): the rows kernels' join variants
    unread: bool = false, // a prompt chunk nothing reads: its last layer stops at the state writes
    /// In a MTP prompt cut, rows before this local index are not consumed by the drafter.
    tap_from: ?usize = null,
    /// A pipeline stage's piece of the forward (cuda_stage_forward.zig); one engine runs the whole.
    part: @import("cuda_stage_forward.zig").Part = .whole,
    table: bool = false, // a pool lane among the segments: the scans read state tables (_table kernels)

    pub fn init(rows: usize, segments: usize, record: bool, taps: bool, slots: u8) Shape {
        std.debug.assert(rows > 0 and rows <= @as(usize, if (record) Round.most_verify else Round.max_rows) and segments > 0 and segments <= rows);
        const bucket: usize = if (rows == 1) 1 else if (rows <= 4) 4 else if (rows <= 8) 8 else std.mem.alignForward(usize, rows, 16);
        const windows = std.math.ceilPowerOfTwo(usize, segments) catch unreachable;
        return .{ .total = @intCast(if (record) bucket else rows), .nseg = @intCast(if (record) windows else segments), .record = record, .prompt = !record, .taps = taps, .slots = slots };
    }

    pub fn key(s: Shape) u64 {
        // Captured shapes only: prompt tap_from is live; a window bucket's rows fit the low byte.
        return @as(u32, @as(u8, @intCast(s.total))) | @as(u32, s.nseg) << 8 | @as(u32, @intFromBool(s.record)) << 16 | @as(u32, @intFromBool(s.prompt)) << 17 | @as(u32, @intFromBool(s.taps)) << 18 | @as(u32, s.slots) << 19 | @as(u32, @intFromBool(s.hidden)) << 27 | @as(u32, @intFromBool(s.paged)) << 28 | @as(u32, @intFromBool(s.mt2)) << 29 | @as(u32, @intFromBool(s.rows)) << 30 | @as(u32, @intFromBool(s.part == .head)) << 31 | @as(u64, @intFromBool(s.join)) << 32 | @as(u64, @intFromBool(s.w2)) << 33 | @as(u64, @intFromBool(s.table)) << 34;
    }
};

/// MT2's bound for 2-16 rows; cuda_mt2.zig's `rowsThrough` moves it for a whole cache.
pub const mt2_rows_through: usize = 131071;

/// The measured FP8 row-tile envelope: 8,192+ cached tokens; 2-16 rows through `many` cached; prompt tiles unchanged.
pub fn useMt2(qualified: bool, fp8: bool, prompt: bool, rows: usize, segments: usize, cached: usize, many: usize) bool {
    return qualified and fp8 and !prompt and segments == 1 and rows > 0 and
        cached >= 8192 and (rows == 1 or (rows <= 16 and cached <= many));
}

/// A window's tile flags as cuda_engine.zig's forward sets them: MT2 (`mt2.enabled`), then w2 outside it (`mt2.w2`).
pub fn useTiles(s: *Shape, mt2: anytype, fp8: bool, prompt: bool, rows: usize, segments: usize, cached: usize) void {
    s.mt2 = useMt2(mt2.enabled, fp8, prompt, rows, segments, cached, if (s.paged) mt2_rows_through else mt2.many);
    s.w2 = useW2(mt2.w2, fp8, prompt, rows, segments, s.paged, s.mt2, cached);
}

/// TF_QWEN_DECODE_W2 outside MT2: 6-10 rows, one stream, a whole fp8 cache of 139,264+ tokens (no slower on 170 SMs).
pub fn useW2(on: bool, fp8: bool, prompt: bool, rows: usize, segments: usize, paged: bool, mt2: bool, cached: usize) bool {
    return on and fp8 and !prompt and !paged and !mt2 and segments == 1 and rows >= 6 and rows <= 10 and cached >= 139264;
}

test "MT2 dispatch sets the tile first and w2 only outside it, a paged cache within 131,071" {
    const narrow = .{ .enabled = true, .w2 = true, .many = mt2_rows_through };
    const wide = .{ .enabled = true, .w2 = false, .many = 262144 };
    var s = Shape.init(8, 1, true, false, 1);
    useTiles(&s, narrow, true, false, 8, 1, 100000);
    try std.testing.expect(s.mt2 and !s.w2);
    useTiles(&s, narrow, true, false, 8, 1, 200000);
    try std.testing.expect(!s.mt2 and s.w2);
    for ([_]usize{ 2, 8, 16 }) |rows| for ([_]usize{ 131072, 200000, 262144 }) |n| {
        useTiles(&s, wide, true, false, rows, 1, n);
        try std.testing.expect(s.mt2 and !s.w2);
    };
    s.paged = true;
    inline for (.{ narrow, wide }) |m| for ([_]usize{ 8, 16 }) |rows| {
        useTiles(&s, m, true, false, rows, 1, 200000);
        try std.testing.expect(!s.mt2 and !s.w2);
        useTiles(&s, m, true, false, rows, 1, 131071);
        try std.testing.expect(s.mt2 and !s.w2);
    };
    useTiles(&s, .{ .enabled = false, .w2 = false, .many = mt2_rows_through }, true, false, 1, 1, 9000);
    try std.testing.expect(!s.mt2 and !s.w2);
}

test "w2 dispatch keeps its envelope and its own graph identity" {
    const before = Shape.init(8, 1, true, false, 1);
    var after = before;
    after.w2 = true;
    try std.testing.expectEqual(@as(u64, 1) << 33, before.key() ^ after.key());
    for ([_]usize{ 6, 7, 8, 9, 10 }) |rows| for ([_]usize{ 139264, 140000, 262144 }) |n| try std.testing.expect(useW2(true, true, false, rows, 1, false, false, n));
    for ([_]usize{ 0, 1, 5, 11, 16 }) |rows| try std.testing.expect(!useW2(true, true, false, rows, 1, false, false, 200000));
    try std.testing.expect(!useW2(true, true, false, 8, 1, false, false, 139263));
    try std.testing.expect(!useW2(false, true, false, 8, 1, false, false, 200000));
    try std.testing.expect(!useW2(true, false, false, 8, 1, false, false, 200000));
    try std.testing.expect(!useW2(true, true, true, 8, 1, false, false, 200000));
    try std.testing.expect(!useW2(true, true, false, 8, 2, false, false, 200000));
    try std.testing.expect(!useW2(true, true, false, 8, 1, true, false, 200000));
    try std.testing.expect(!useW2(true, true, false, 8, 1, false, true, 200000));
}

test "MT2 dispatch keeps context boundaries and graph identities separate" {
    const before = Shape.init(16, 1, true, false, 1);
    var after = before;
    after.mt2 = true;
    try std.testing.expectEqual(@as(u64, 1) << 29, before.key() ^ after.key());
    for ([_]usize{ 8192, 32768, 65535, 65536, 131071 }) |n| try std.testing.expect(useMt2(true, true, false, 16, 1, n, mt2_rows_through));
    for ([_]usize{ 0, 8191, 131072 }) |n| try std.testing.expect(!useMt2(true, true, false, 16, 1, n, mt2_rows_through));
    for ([_]usize{ 0, 1, 512, 8191 }) |n| try std.testing.expect(!useMt2(true, true, false, 1, 1, n, mt2_rows_through));
    for ([_]usize{ 8192, 32768, 131071, 131072, 262144 }) |n| try std.testing.expect(useMt2(true, true, false, 1, 1, n, mt2_rows_through));
    try std.testing.expect(!useMt2(false, true, false, 16, 1, 8192, mt2_rows_through));
    try std.testing.expect(!useMt2(true, false, false, 16, 1, 8192, mt2_rows_through));
    try std.testing.expect(!useMt2(true, true, true, 16, 1, 8192, mt2_rows_through));
    try std.testing.expect(!useMt2(true, true, false, 16, 2, 8192, mt2_rows_through));
    try std.testing.expect(!useMt2(true, true, false, 17, 1, 8192, mt2_rows_through));
    try std.testing.expect(!useMt2(true, true, false, 17, 1, 65536, mt2_rows_through));
    for ([_]usize{ 131072, 147456, 262144 }) |n| for ([_]usize{ 2, 8, 16 }) |rows| try std.testing.expect(useMt2(true, true, false, rows, 1, n, 262144));
    try std.testing.expect(!useMt2(true, true, false, 17, 1, 200000, 262144));
    try std.testing.expect(!useMt2(true, true, false, 16, 1, 8191, 262144));
}

test "Qwen stage: the head piece keys its own graph, apart from the layers' and the whole model's" {
    for ([_]usize{ 1, 5, 16, 64 }) |rows| for ([_]u8{ 1, 16 }) |slots| for (0..4) |bits| {
        var whole = Shape.init(rows, 1, true, false, slots);
        whole.paged = bits & 1 != 0;
        whole.mt2 = bits & 2 != 0;
        var layers = whole;
        layers.part = .layers;
        var head = whole;
        head.part = .head;
        try std.testing.expectEqual(@as(u64, 1) << 31, head.key() ^ whole.key());
        try std.testing.expectEqual(@as(u64, 1) << 31, head.key() ^ layers.key());
    };
}

test "one-row and 2-8-row windows take the smaller buckets" {
    try std.testing.expectEqual(@as(u16, 1), Shape.init(1, 1, true, false, 1).total);
    for ([_]usize{ 2, 3, 4 }) |rows| try std.testing.expectEqual(@as(u16, 4), Shape.init(rows, 1, true, false, 1).total);
    for ([_]usize{ 5, 6, 7, 8 }) |rows| try std.testing.expectEqual(@as(u16, 8), Shape.init(rows, 1, true, false, 1).total);
    for ([_]usize{ 9, 16 }) |rows| try std.testing.expectEqual(@as(u16, 16), Shape.init(rows, 1, true, false, 1).total);
    for ([_]usize{ 17, 32 }) |rows| try std.testing.expectEqual(@as(u16, 32), Shape.init(rows, 1, true, false, 1).total);
    const four = Shape.init(4, 4, true, false, 1);
    try std.testing.expectEqual(@as(u16, 4), four.total);
    try std.testing.expectEqual(@as(u8, 4), four.nseg);
}

test "every captured verify shape keys its own graph: a shape after another never replays the other's (#2138)" {
    const gpa = std.testing.allocator;
    var keys: std.AutoHashMapUnmanaged(u64, Shape) = .empty;
    defer keys.deinit(gpa);
    var distinct: std.AutoHashMapUnmanaged(Shape, void) = .empty;
    defer distinct.deinit(gpa);
    const variants = [_]u8{ 1, 2, 4, 8, 16 }; // every slot count a window's register peak gives
    for (1..Round.most_window + 1) |peak| try std.testing.expect(std.mem.indexOfScalar(u8, &variants, @intCast(Round.variant(peak))) != null);
    for (1..Round.most_verify + 1) |rows| for (1..@min(rows, Round.max_segs) + 1) |segments| for ([_]bool{ false, true }) |taps| {
        for (variants) |slots| for (0..128) |bits| {
            var s = Shape.init(rows, segments, true, taps, slots);
            s.hidden = bits & 1 != 0;
            s.paged = bits & 2 != 0;
            s.mt2 = bits & 4 != 0;
            s.join = bits & 8 != 0;
            s.w2 = bits & 16 != 0;
            s.table = bits & 32 != 0;
            s.part = if (bits & 64 != 0) .head else .whole; // a shared bit with table fails here
            try distinct.put(gpa, s, {});
            const got = try keys.getOrPut(gpa, s.key());
            if (got.found_existing) try std.testing.expectEqual(got.value_ptr.*, s) else got.value_ptr.* = s;
        };
    };
    try std.testing.expectEqual(distinct.count(), keys.count());
    try std.testing.expect(keys.count() > 1000);
}

/// One shape's launches (the engine's `launchShape`): uncaptured for a prompt chunk or the exact path, else replayed.
pub fn launch(e: anytype, shape: Shape) !void {
    if (comptime @import("profile").round_attribution.enabled) @import("lanes").policy_clock.frame(shape.key());
    if (comptime @import("profile").round_attribution.enabled) if (cuda.round_attribution.owner) |t| if (t.active) {
        t.frames.append(t.a, .{ .correlation = t.scope_id, .live_rows = 0, .windows = 0, .shape_bucket = shape.total, .shape_key = shape.key(), .mt2 = shape.mt2 }) catch t.fail("frame metadata allocation");
        if (e.learning != null or e.pockets.any()) t.fail("learning or pockets unsupported by attribution");
    };
    const flags = @as(u32, @intFromBool(shape.record)) | (@as(u32, @intFromBool(shape.prompt)) << 1) |
        (@as(u32, @intFromBool(shape.paged)) << 2) | (@as(u32, @intFromBool(shape.mt2)) << 3) | (@as(u32, @intFromBool(shape.join)) << 4);
    // a prompt chunk's GEMMs (a window's rows keep one-row steps' bits) dwarf its launches: never captured
    if (e.learning != null) {
        explain.reportLaunch(.direct_learning, shape.total, shape.nseg, shape.slots, flags);
        return e.body(shape);
    }
    if (e.pockets.any()) {
        explain.reportLaunch(.direct_pockets, shape.total, shape.nseg, shape.slots, flags);
        return e.body(shape);
    }
    if (e.lp != null and e.lp.?.serial != null) {
        explain.reportLaunch(.direct_serial, shape.total, shape.nseg, shape.slots, flags);
        return e.body(shape);
    }
    if (shape.prompt) {
        explain.reportLaunch(.direct_prompt, shape.total, shape.nseg, shape.slots, flags);
        return e.body(shape);
    }
    const gop = try e.graphs.getOrPut(e.gpa, shape.key());
    if (!gop.found_existing) {
        errdefer _ = e.graphs.remove(shape.key());
        // captured, nothing runs: the replay below is this shape's first run
        try cuda.graph.beginCapture(e.stream, .thread_local);
        e.body(shape) catch |err| {
            var broken = cuda.graph.endCapture(e.stream) catch return err;
            broken.deinit();
            return err;
        };
        var captured = try cuda.graph.endCapture(e.stream);
        defer captured.deinit();
        gop.value_ptr.* = try captured.instantiate();
        explain.reportLaunch(.graph_capture_replay, shape.total, shape.nseg, shape.slots, flags);
    }
    try gop.value_ptr.launchOn(e.stream);
    if (gop.found_existing) explain.reportLaunch(.graph_replay, shape.total, shape.nseg, shape.slots, flags);
}

/// Drop captured verify graphs so a new tap layout re-captures with the updated tap launches.
pub fn clear(e: anytype) void {
    var it = e.graphs.valueIterator();
    while (it.next()) |x| x.deinit();
    e.graphs.clearRetainingCapacity();
}
