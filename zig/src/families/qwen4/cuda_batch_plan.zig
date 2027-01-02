//! Row and position tables shared by the Qwen4 CUDA lane launchers.
const std = @import("std");
pub const lanes = 64;
pub const max_rows = 128;
pub const PleLane = extern struct { tail: u64, kept: u64, row0: i32, rows: i32 };
pub const sums_offset = lanes * @sizeOf(PleLane);

pub fn stageBytes(streams: usize) !usize {
    return @max(@sizeOf(Table), try std.math.add(usize, sums_offset, try std.math.mul(usize, max_rows * 4, streams)));
}

pub const Table = extern struct {
    ptrs: [lanes][4]u64 = @splat(@splat(0)),
    shift: [lanes]i32 = @splat(0),
    pos: [lanes]i32 = @splat(0),
    rows: [lanes]i32 = @splat(0),
    first: [lanes]i32 = @splat(0),
    lane: [max_rows]i32 = @splat(0),

    pub fn bytes(t: *const Table, n: usize) []const u8 {
        return std.mem.asBytes(t)[0 .. @offsetOf(Table, "lane") + n * 4];
    }
};

pub const Plan = struct {
    stride: usize,
    widest: usize = 0,
    live: usize = 0,

    pub fn init(g: anytype, segments: anytype, layer: usize, total: usize, table: ?*Table) ?Plan {
        if (segments.len < 2 or segments.len > lanes or g.trace != null or g.prompt_active or
            total > max_rows or g.last_state_only) return null;
        if (@TypeOf(g.*).has_decode_graph) if (g.decode_graph) |*dg| if (dg.active) return null;
        var p = Plan{ .stride = segments[0].state.layout.state_bytes };
        if (p.stride % 16 != 0) return null;
        var off: usize = 0;
        for (segments, 0..) |seg, i| {
            const s = seg.state;
            const n = seg.tokens.len;
            if (n == 0 or n > total - off or s.rows != n or s.last_only_run or s.phase != .working or
                s.vision != null or s.layout.state_bytes != p.stride or layer >= s.layout.count or
                s.backend != g.backend or s.buffer.d != g.backend.driver or s.buffer.ptr == 0 or
                s.buffer.len < s.bytes or s.layout.capacity > std.math.maxInt(i32) or
                s.base_pos > s.layout.capacity or n > s.layout.capacity - s.base_pos) return null;
            for (segments[0..i]) |prev| if (prev.state.buffer.ptr == s.buffer.ptr) return null;
            if (table) |t| {
                t.pos[i] = @intCast(s.base_pos);
                t.shift[i] = t.pos[i] - @as(i32, @intCast(off));
                t.first[i] = @intCast(off);
                t.rows[i] = @intCast(n);
                @memset(t.lane[off..][0..n], @as(i32, @intCast(i)));
            }
            p.live = @max(p.live, s.base_pos + n);
            p.widest = @max(p.widest, n);
            off += n;
        }
        return if (off == total) p else null;
    }
};

test "CUDA batch table preserves mixed row starts, signed shifts and 2..64 lane bounds" {
    const Backend = struct { driver: u32 = 1 };
    const G = struct {
        pub const has_decode_graph = false;
        backend: *Backend,
        trace: ?u8 = null,
        prompt_active: bool = false,
        last_state_only: bool = false,
    };
    const State = struct {
        backend: *Backend,
        layout: struct { state_bytes: usize = 64, capacity: usize = 32, count: usize = 2 } = .{},
        buffer: struct { ptr: usize, len: usize = 256, d: u32 = 1 },
        rows: usize = 1,
        bytes: usize = 256,
        last_only_run: bool = false,
        base_pos: usize = 0,
        vision: ?u8 = null,
        phase: enum { working, ready } = .working,
    };
    var backend: Backend = .{};
    var g: G = .{ .backend = &backend };
    var states: [65]State = undefined;
    var segs: [65]struct { state: *State, tokens: []const u32 } = undefined;
    for (&segs, &states, 0..) |*seg, *s, i| {
        s.* = .{ .backend = &backend, .buffer = .{ .ptr = (i + 1) * 256 } };
        seg.* = .{ .state = s, .tokens = &.{1} };
    }
    const expect = std.testing.expect;
    for ([_]usize{ 0, 1, 2, 4, 8, 16, 32, 64, 65 }) |n|
        try expect((Plan.init(&g, segs[0..n], 0, n, null) != null) == (n >= 2 and n <= 64));
    var t: Table = .{};
    states[0].rows = 3;
    states[0].base_pos = 8;
    segs[0].tokens = &.{ 1, 2, 3 };
    const pair = segs[0..2];
    const plan = Plan.init(&g, pair, 1, 4, &t).?;
    try expect(plan.live == 11 and plan.widest == 3 and t.shift[1] == -3 and t.first[1] == 3);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 1 }, t.lane[0..4]);
    try expect(t.bytes(4).len == 64 * 48 + 16);
    try expect(Plan.init(&g, pair, 1, 5, null) == null);
    g.trace = 1;
    try expect(Plan.init(&g, pair, 1, 4, null) == null);
    g.trace = null;
    states[1].vision = 1;
    try expect(Plan.init(&g, pair, 1, 4, null) == null);
    states[1].vision = null;
    states[1].layout.state_bytes = 80;
    try expect(Plan.init(&g, pair, 1, 4, null) == null);
    states[1].layout.state_bytes = 64;
    states[1].buffer.ptr = states[0].buffer.ptr;
    try expect(Plan.init(&g, pair, 1, 4, null) == null);
}
