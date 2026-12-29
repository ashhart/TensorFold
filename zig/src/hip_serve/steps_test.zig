//! Prompt steps under the host's row cap: a family whose rows are the same at any cut takes it, no other sees it.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const backend = @import("backend.zig");
const draw = @import("draw.zig");
const protocol = @import("protocol.zig");

/// A family of 100-row chunks that records where each ends.
fn Family(comptime invariant: bool) type {
    return struct {
        const Self = @This();
        pub const Lane = struct {
            id: u32 = 0,
            fill: ?backend.Fill = null,
            first_row: ?[]u16 = null,
            first_handle: ?u64 = null,
            pending: ?backend.Pending = null,
            held: [0]u32 = .{},
            held_n: usize = 0,
        };
        pub const chunk_invariant = invariant;
        pub const many_rows: usize = 512;
        pub const many_streams: usize = 8;
        pub const many_resumed: bool = invariant;

        e: struct { ctx: hip.Context },
        streams: backend.Streams(Lane),
        tp: protocol.Sender,
        gpa: std.mem.Allocator,
        lane: Lane = .{},
        ends: std.ArrayList(usize) = .empty,

        pub fn begin(h: *Self, s: *lanes.Stream) !*Lane {
            h.lane = .{ .fill = backend.Fill.init(0, s.reuse.marks) };
            try h.streams.map.put(h.gpa, s, &h.lane);
            return &h.lane;
        }
        pub fn reach(_: *Self, _: *Lane, at: usize, limit: usize) !usize {
            return @min(limit, at + 100);
        }
        pub fn cancelOf(_: *Self, s: *lanes.Stream) *lanes.Stream {
            return s;
        }
        pub fn drawer(_: *Self) *draw.Drawer {
            unreachable;
        }
        pub fn advance(h: *Self, _: *Lane, _: []const u32, _: usize, to: usize, _: *lanes.Stream) !void {
            try h.ends.append(h.gpa, to);
        }
        pub fn finish(h: *Self, _: *Lane, prompt: []const u32, _: usize, _: draw.Request, _: *lanes.Stream) !u32 {
            try h.ends.append(h.gpa, prompt.len);
            return 7;
        }
        pub fn prefillMany(_: *Self, _: []const *lanes.Stream) !bool {
            return true;
        }
        pub fn keepCut(_: *Self, _: *Lane, _: []const u32, _: usize) !void {}
        pub fn keepRows(_: *Self, _: *Lane, _: usize) !void {}
        pub fn flush(_: *Self) !void {}
        pub fn verify(_: *Self, _: []const lanes.backend.Window, _: []lanes.backend.Verified) !void {}
        pub fn draft(_: *Self, _: []const lanes.backend.DraftRequest) !void {}
        pub fn release(_: *Self, _: *Lane) void {}
    };
}

fn setDevice(_: hip.abi.Device) callconv(.c) hip.abi.Result {
    return 0;
}

fn check(comptime invariant: bool, cap: u32, ends: []const usize) !void {
    const a = std.testing.allocator;
    var r: hip.Runtime = undefined;
    r.api.hipSetDevice = setDevice;
    const F = Family(invariant);
    var h: F = .{
        .e = .{ .ctx = .{ .r = &r, .device = 0, .handle = null } },
        .streams = .init(a),
        .tp = .{ .gpa = a },
        .gpa = a,
    };
    defer h.streams.deinit();
    defer h.ends.deinit(a);
    const prompt: [250]u32 = @splat(3);
    var s = try lanes.Stream.init(a, .{ .id = "s", .prompt = &prompt, .max_new = 4, .reuse = .{ .marks = &.{130} } });
    defer s.deinit(a);
    const b = backend.Backend(F).backend(&h);
    try std.testing.expectEqual(invariant, b.chunk_invariant);
    try std.testing.expectEqual(invariant, b.vtable.reports_fill); // lanes/drafted.zig steps only over such a target
    try std.testing.expect(b.vtable.prefill_many != null);
    try std.testing.expectEqual(@as(usize, 512), b.vtable.many_rows);
    try std.testing.expectEqual(@as(usize, 8), b.vtable.many_streams);
    try std.testing.expectEqual(invariant, b.vtable.many_resumed);
    while (true) {
        const done = try b.vtable.prefill_step.?(b.ptr, &s, cap);
        if (invariant) try std.testing.expectEqual(h.ends.getLast(), s.fill_at.load(.monotonic));
        if (done) break;
    }
    try std.testing.expectEqualSlices(usize, ends, h.ends.items);
    const handle = try b.vtable.first(b.ptr, &s, prompt.len);
    try std.testing.expectEqual(@as(u32, 7), try b.vtable.read(b.ptr, handle));
}

test "a prompt step ends at the host's row cap, the family's chunk or the cache's cut, whichever comes first" {
    try check(true, 0, &.{ 100, 130, 230, 250 });
    try check(true, 60, &.{ 60, 120, 130, 190, 250 });
    try check(true, 512, &.{ 100, 130, 230, 250 });
}

test "a family that does not declare chunk_invariant keeps its own cuts under a cap and reports no fill" {
    try check(false, 60, &.{ 100, 130, 230, 250 });
}
