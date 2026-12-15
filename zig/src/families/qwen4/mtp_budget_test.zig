//! The MTP head's budget on the actual engine: its weights and every lane's state count, once each.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const support = @import("engine_test.zig");
const E = @import("engine.zig").Engine(support.G);
const D = struct {
    out: [256]u32 = @splat(0),
    pub const bytes = @import("drafted_lanes_test.zig").D.bytes;
    pub fn deinitDrained(_: *D) void {}
    pub fn draw(_: *D, _: E.Tensor, _: usize, _: []const u64, _: ?L.Sampling, _: []const u32) !void {}
    pub fn read(d: *D, off: usize, out: []u32) !void {
        @memcpy(out, d.out[off / 4 ..][0..out.len]);
    }
};
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const M = @import("mtp_drafter.zig").Drafter(E, A, L);

/// The least budget the head loads under, found by bisection; each probe loads and drops the head.
fn least(e: *E, adapter: *A) !u64 {
    var low: u64 = 0;
    var high: u64 = 1 << 40;
    while (low < high) {
        const mid = low + (high - low) / 2;
        var why: cfg.Problem = .{};
        if (M.load(a, e, adapter, 3, e.o.window, mid, &why)) |head| {
            head.deinitDrained();
            high = mid;
        } else |err| {
            if (err != error.Qwen4PathDoesNotFit and err != error.Qwen4StateBudget) return err;
            low = mid + 1;
        }
    }
    return low;
}

fn atStreams(dir: []const u8, streams: usize, lane: *u64) !u64 {
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, dir, &b, .{ .capacity = 64, .window = 8, .streams = streams, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 3, e.o.window, std.math.maxInt(u64), &p);
    lane.* = try support.B.allocationBytes(head.lanes[0].state.bytes) + try support.B.allocationBytes(e.c.wide() * 2);
    head.deinitDrained();
    return least(e, &adapter);
}

test "Qwen4 MTP budget: every lane's state counts, so two lanes need one lane's bytes more than one" {
    var mem: std.heap.ArenaAllocator = .init(a);
    defer mem.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const text = try @import("mtp_fixture.zig").native(mem.allocator(), "\"mtp_num_hidden_layers\": 1");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, mem.allocator(), &c, true);
    const dir = try std.fmt.allocPrint(mem.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var lane: u64 = 0;
    const one = try atStreams(dir, 1, &lane);
    try t.expect(lane > 0);
    var lane_two: u64 = 0;
    const two = try atStreams(dir, 2, &lane_two);
    try t.expectEqual(lane, lane_two);
    try t.expectEqual(one + lane, two);
    var lane_four: u64 = 0;
    try t.expectEqual(one + 3 * lane, try atStreams(dir, 4, &lane_four));
}
