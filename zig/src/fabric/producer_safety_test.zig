//! Safety tests for producer KV transfer byte-exactness, active-transfer TTL pinning, and cap overflow.
const std = @import("std");
const producer = @import("producer.zig");
const manifest = @import("manifest.zig");
const frames = @import("frames.zig");
const wire = @import("wire.zig");

const t = std.testing;
const gpa = t.allocator;

const Capture = struct {
    published: usize = 0,
    last_len: usize = 0,

    fn publish(ptr: *anyopaque, _: u32, len: usize) anyerror!void {
        const c: *Capture = @ptrCast(@alignCast(ptr));
        c.published += 1;
        c.last_len = len;
    }
};

fn buildMsg(buf: []u8, kind: wire.Kind, handoff: [16]u8, frame: u32, body: []const u8) []const u8 {
    const h = wire.pack(.{ .kind = kind, .handoff = handoff, .frame = frame, .nbytes = body.len });
    @memcpy(buf[0..wire.header_bytes], &h);
    @memcpy(buf[wire.header_bytes..][0..body.len], body);
    return buf[0 .. wire.header_bytes + body.len];
}

test "producer safety: pull refuses short or oversized frame gather before checksumming and publishing" {
    const id: [16]u8 = @splat(9);
    const tokens = [_]u32{ 1, 2, 3, 4 };
    var kv_data: [64]u8 = undefined;
    for (&kv_data, 0..) |*b, i| b.* = @intCast(i + 1);
    const rows = [_]u64{ 0, 1 };

    // Manifest expects 32 bytes (2x8 bf16); short source supplies only 16 bytes (2x4).
    const layers = [_]manifest.Layer{
        .{ .index = 0, .kind = .attention, .shape = &.{ 2, 8 }, .dims = &.{ .block, .head_dim }, .dtype = .bfloat16 },
    };
    const short_sources = [_]frames.Source{
        .{ .bytes = &kv_data, .shape = &.{ 2, 4 }, .block_dim = 0, .elem = 2, .rows = &rows },
    };
    const exact_sources = [_]frames.Source{
        .{ .bytes = &kv_data, .shape = &.{ 2, 8 }, .block_dim = 0, .elem = 2, .rows = &rows },
    };
    var frame_plan = [_]frames.Frame{.{ .position = 0, .row_start = 0, .rows = 2 }};

    const clock = struct {
        fn now() u64 {
            return 100;
        }
    }.now;

    var tab: producer.Table = .{ .gpa = gpa, .ttl_ns = 1000, .clock = clock };
    defer tab.deinit();

    var bad_exp: producer.Export = .{
        .handoff = id,
        .tokens = &tokens,
        .first_token = 0,
        .tokens_per_row = 2,
        .layers = &layers,
        .sources = &short_sources,
        .frames = &frame_plan,
    };
    try tab.add(id, "req-short", .{ .ready = &bad_exp });

    var area: [wire.header_bytes + 128]u8 = undefined;
    var cap: Capture = .{};
    var resp: producer.Responder = .{
        .gpa = gpa,
        .table = &tab,
        .out = .{ .area = &area, .ptr = &cap, .publish_fn = Capture.publish },
        .model = "test-model",
    };
    defer resp.deinit();

    var req_buf: [wire.header_bytes + 32]u8 = undefined;
    const pull_msg = buildMsg(&req_buf, .pull, id, 0, "");
    try t.expectError(error.FrameSizeMismatch, resp.handle(1, pull_msg));
    try t.expectEqual(@as(usize, 0), cap.published);

    // Undersized outbox buffer must fail with ReplyTooLarge instead of panicking or truncating.
    var small_area: [wire.header_bytes + 16]u8 = undefined;
    var exact_exp = bad_exp;
    exact_exp.sources = &exact_sources;
    const id2: [16]u8 = @splat(10);
    try tab.add(id2, "req-small", .{ .ready = &exact_exp });
    resp.out.area = &small_area;
    try t.expectError(error.ReplyTooLarge, resp.handle(2, buildMsg(&req_buf, .pull, id2, 0, "")));
    try t.expectEqual(@as(usize, 0), cap.published);

    // Control: exact-size gather into a full outbox publishes with exact CRC32.
    resp.out.area = &area;
    try resp.handle(3, buildMsg(&req_buf, .pull, id2, 0, ""));
    try t.expectEqual(@as(usize, 1), cap.published);
    try t.expectEqual(wire.header_bytes + 32, cap.last_len);
    const hdr = switch (wire.unpack(area[0..cap.last_len])) {
        .ok => |h| h,
        .bad => unreachable,
    };
    try t.expectEqual(@as(u64, 32), hdr.nbytes);
    try t.expectEqual(wire.crc32(kv_data[0..32]), hdr.crc);
}

test "producer safety: active open and pull pin exports past initial ttl and backwards clock never panics" {
    const Clock = struct {
        var now_ns: u64 = 1000;
        fn read() u64 {
            return now_ns;
        }
    };
    Clock.now_ns = 1000;

    var tab: producer.Table = .{ .gpa = gpa, .ttl_ns = 100, .clock = Clock.read };
    defer tab.deinit();

    const id: [16]u8 = @splat(11);
    const tokens = [_]u32{ 4, 5, 6 };
    var kv_data: [32]u8 = @splat(0x5a);
    const rows = [_]u64{ 0, 1 };
    const layers = [_]manifest.Layer{
        .{ .index = 0, .kind = .attention, .shape = &.{ 2, 8 }, .dims = &.{ .block, .head_dim }, .dtype = .bfloat16 },
    };
    const sources = [_]frames.Source{
        .{ .bytes = &kv_data, .shape = &.{ 2, 8 }, .block_dim = 0, .elem = 2, .rows = &rows },
    };
    var frame_plan = [_]frames.Frame{
        .{ .position = 0, .row_start = 0, .rows = 1 },
        .{ .position = 0, .row_start = 1, .rows = 1 },
    };
    var exp: producer.Export = .{
        .handoff = id,
        .tokens = &tokens,
        .first_token = 0,
        .tokens_per_row = 1,
        .layers = &layers,
        .sources = &sources,
        .frames = &frame_plan,
    };
    try tab.add(id, "req-long", .{ .ready = &exp });

    // Clock step backwards must not underflow-panic during expire.
    Clock.now_ns = 950;
    try tab.expire();
    try t.expect(tab.get(id) != null);

    var area: [wire.header_bytes + 4096]u8 = undefined;
    var cap: Capture = .{};
    var resp: producer.Responder = .{
        .gpa = gpa,
        .table = &tab,
        .out = .{ .area = &area, .ptr = &cap, .publish_fn = Capture.publish },
        .model = "test-model",
    };
    defer resp.deinit();

    var req_buf: [wire.header_bytes + 64]u8 = undefined;
    // OPEN at t=1060 refreshes activity; t=1120 exceeds added+ttl (1100) but stays pinned while transfer runs.
    Clock.now_ns = 1060;
    try resp.handle(1, buildMsg(&req_buf, .open, id, 0, "{\"checksum\": true}"));
    Clock.now_ns = 1120;
    try tab.expire();
    try t.expect(tab.get(id) != null);

    // PULL frame 0 at t=1120 refreshes activity again; export stays pinned at t=1200 for frame 1.
    try resp.handle(2, buildMsg(&req_buf, .pull, id, 0, ""));
    Clock.now_ns = 1200;
    try tab.expire();
    try t.expect(tab.get(id) != null);
    try resp.handle(3, buildMsg(&req_buf, .pull, id, 1, ""));

    // Only once idle past ttl (t=1301) or closed does the export finish so pages can be reclaimed.
    Clock.now_ns = 1301;
    try tab.expire();
    try t.expect(tab.get(id) == null);
    var done: std.ArrayList([]const u8) = .empty;
    defer done.deinit(gpa);
    try tab.takeFinished(&done);
    try t.expectEqual(@as(usize, 1), done.items.len);
    try t.expectEqualStrings("req-long", done.items[0]);
}

test "producer safety: addSized refuses u64 cap overflow cleanly without corrupting held_bytes" {
    const clock = struct {
        fn now() u64 {
            return 0;
        }
    }.now;
    var tab: producer.Table = .{ .gpa = gpa, .ttl_ns = 1000, .clock = clock, .cap_bytes = 100 };
    defer tab.deinit();
    try tab.addSized(@splat(1), "one", .{ .failed = "one" }, 60);
    try t.expectError(error.HeldExportsFull, tab.addSized(@splat(2), "huge", .{ .failed = "huge" }, std.math.maxInt(u64)));
    try t.expectEqual(@as(u64, 60), tab.held_bytes);
    try tab.addSized(@splat(3), "fit", .{ .failed = "fit" }, 40);
    try t.expectEqual(@as(u64, 100), tab.held_bytes);
}
