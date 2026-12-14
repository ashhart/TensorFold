//! Host unit tests for host-fenced first-touch weight residency using mock Ops and real temp mmap.
const std = @import("std");
const ft = @import("first_touch.zig");
const device = @import("device.zig");
const resident = @import("resident.zig");
const T = std.testing;

const MockOps = struct {
    const Event = enum { advise, touch, fence, warn };
    const State = struct {
        page_size: usize = 4096,
        clock_ns: u64 = 1_000_000,
        clock_step_ns: u64 = 1_000,
        events: [128]Event = undefined,
        event_len: usize = 0,
        touched_addrs: [64]usize = undefined,
        touched_len: usize = 0,
        advise_bytes: usize = 0,
        fence_count: usize = 0,
        warn_count: usize = 0,
    };
    var s: State = .{};
    fn reset(pg: usize, step_ns: u64) void {
        s = .{ .page_size = pg, .clock_step_ns = step_ns };
    }
    fn record(e: Event) void {
        if (s.event_len < s.events.len) {
            s.events[s.event_len] = e;
            s.event_len += 1;
        }
    }
    pub fn pageSize() usize {
        return s.page_size;
    }
    pub fn adviseWillNeed(_: [*]const u8, len: usize) void {
        s.advise_bytes += len;
        record(.advise);
    }
    pub fn touchByte(ptr: *const volatile u8) u8 {
        if (s.touched_len < s.touched_addrs.len) {
            s.touched_addrs[s.touched_len] = @intFromPtr(ptr);
            s.touched_len += 1;
        }
        record(.touch);
        return ptr.*;
    }
    pub fn fence() void {
        s.fence_count += 1;
        record(.fence);
    }
    pub fn monotonicNs() u64 {
        const now = s.clock_ns;
        s.clock_ns += s.clock_step_ns;
        return now;
    }
    pub fn warnSlowDisk(_: []const u8, _: usize, _: f64, _: f64) void {
        s.warn_count += 1;
        record(.warn);
    }
};

const MockTouch = ft.FirstTouch(MockOps);

const FakeResidency = struct {
    var scratch_tag: u8 = 0;
    var steps: [4]u8 = .{ 0, 0, 0, 0 };
    var step_len: usize = 0;
    fn push(v: u8) void {
        steps[step_len] = v;
        step_len += 1;
    }
    pub const ResourceOptions = struct {
        pub const shared: usize = 0;
    };
    pub const Buffer = struct {
        id: *const u8,
        len: u64,
        pub fn length(b: @This()) u64 {
            return b.len;
        }
        pub fn deinit(_: @This()) void {}
    };
    pub const ResidencySet = struct {
        pub fn totalRam() ?u64 {
            return 64 * (@as(u64, 1) << 30);
        }
        pub fn gibs(b: u64) f64 {
            return @as(f64, @floatFromInt(b)) / @as(f64, 1 << 30);
        }
        pub fn add(_: @This(), _: Buffer) void {}
        pub fn remove(_: @This(), _: Buffer) void {}
        pub fn commit(_: @This()) void {}
        pub fn requestResidency(_: @This()) void {
            push(2);
        }
        pub fn deinit(_: @This()) void {}
    };
    pub const Queue = struct {
        pub fn addResidencySet(_: @This(), _: ResidencySet) void {
            push(3);
        }
        pub fn removeResidencySet(_: @This(), _: ResidencySet) void {}
    };
    pub const Device = struct {
        pub fn residencySet(_: @This(), _: usize) !ResidencySet {
            return .{};
        }
        pub fn buffer(_: @This(), n: usize, _: usize) !Buffer {
            return .{ .id = &scratch_tag, .len = n };
        }
    };
};

test "first touch: full page-stride coverage and strict advise -> touch -> fence sequencing" {
    var buf: [64 * 1024]u8 align(16384) = undefined;
    for (&buf, 0..) |*b, i| b.* = @intCast((i * 31 + 7) & 0xff);
    for ([_]usize{ 4096, 16384 }) |pg| {
        MockOps.reset(pg, 10_000);
        const rep = MockTouch.touch(&buf, .{ .chunk_bytes = pg * 2, .min_measure_bytes = 1, .slow_mb_per_sec = 0 });
        const want = buf.len / pg;
        try T.expect(rep.bytes_touched == buf.len and rep.pages_touched == want and rep.chunks_advised == want / 2);
        try T.expect(MockOps.s.advise_bytes == buf.len and rep.fenced and !rep.cancelled and !rep.slow_disk and MockOps.s.fence_count == 1);
        try T.expect(MockOps.s.events[0] == .advise and MockOps.s.events[MockOps.s.event_len - 1] == .fence);
        var xsum: u8 = 0;
        for (0..want) |p| {
            try T.expectEqual(@intFromPtr(&buf[p * pg]), MockOps.s.touched_addrs[p]);
            xsum ^= buf[p * pg];
        }
        try T.expectEqual(xsum, rep.checksum);
    }
}

test "first touch: unaligned start/tail bytes and zero-length slices" {
    var backing: [16384]u8 align(4096) = @splat(0x5a);
    const slice = backing[4090 .. 4096 * 2 + 13];
    MockOps.reset(4096, 1000);
    const rep = MockTouch.touch(slice, .{ .chunk_bytes = 8192, .slow_mb_per_sec = 0 });
    try T.expect(rep.bytes_touched == slice.len and rep.pages_touched == 3 and rep.chunks_advised == 2 and rep.fenced);
    try T.expectEqualSlices(usize, &.{ @intFromPtr(&backing[4090]), @intFromPtr(&backing[4096]), @intFromPtr(&backing[8192]) }, MockOps.s.touched_addrs[0..3]);
    MockOps.reset(4096, 1000);
    const empty = MockTouch.touch(&.{}, .{});
    try T.expect(empty.bytes_touched == 0 and empty.pages_touched == 0 and !empty.fenced and MockOps.s.event_len == 0);
}

test "first touch: mid-touch cancellation and slow-disk warning threshold" {
    const Stop = struct {
        limit: usize,
        fn check(ctx: *anyopaque) bool {
            return MockOps.s.touched_len >= @as(*@This(), @ptrCast(@alignCast(ctx))).limit;
        }
    };
    var buf: [32 * 1024]u8 align(4096) = @splat(0x3c);
    MockOps.reset(4096, 10_000_000_000);
    var stop: Stop = .{ .limit = 3 };
    const c_rep = MockTouch.touch(&buf, .{ .chunk_bytes = 8192, .min_measure_bytes = 1, .slow_mb_per_sec = 500.0, .cancel = .{ .ctx = &stop, .cancelled = Stop.check } });
    try T.expect(c_rep.cancelled and c_rep.fenced and !c_rep.slow_disk and MockOps.s.warn_count == 0);
    try T.expect(c_rep.pages_touched == 3 and c_rep.bytes_touched == 3 * 4096);
    MockOps.reset(4096, 1_000_000);
    const slow = MockTouch.touch(buf[0..16384], .{ .min_measure_bytes = 1, .slow_mb_per_sec = 100.0, .label = "shard0" });
    try T.expect(slow.slow_disk and slow.mb_per_sec < 100.0 and MockOps.s.warn_count == 1);
    MockOps.reset(4096, 10_000);
    const fast = MockTouch.touch(buf[0..16384], .{ .min_measure_bytes = 1, .slow_mb_per_sec = 100.0, .label = "shard0" });
    try T.expect(!fast.slow_disk and fast.mb_per_sec > 100.0 and MockOps.s.warn_count == 0);
}

test "first touch: real temp mmap preserves bytes and Resident pre-touch precedes requestResidency" {
    const a = T.allocator;
    const io = T.io;
    const page = std.heap.pageSize();
    const data = try a.alloc(u8, page * 2 + 137);
    defer a.free(data);
    for (data, 0..) |*b, i| b.* = @intCast((i * 17 + 3) & 0xff);
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "weights.bin", .data = data });
    const path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/weights.bin", .{tmp.sub_path}, 0);
    defer a.free(path);
    const mapped = try device.MappedFile.open(path);
    defer mapped.deinit();
    const rep = mapped.touchResident(.{ .chunk_bytes = page, .slow_mb_per_sec = 0 });
    try T.expect(rep.bytes_touched == data.len and rep.pages_touched == 3 and rep.fenced and !rep.cancelled);
    try T.expectEqualSlices(u8, data, mapped.bytes[0..mapped.size]);
    FakeResidency.step_len = 0;
    const Hook = struct {
        fn run(_: *anyopaque) void {
            FakeResidency.push(1);
        }
    };
    var dummy: u8 = 0;
    const buf_tag: u8 = 7;
    const bufs = [_]FakeResidency.Buffer{.{ .id = &buf_tag, .len = 4096 }};
    var owner = (try resident.Owner(FakeResidency).holdUnderWithPreTouch(a, io, .{}, .{}, &bufs, "ft", null, .{ .ctx = &dummy, .run = Hook.run })).?;
    defer owner.deinit();
    try T.expectEqualSlices(u8, &.{ 1, 2, 3 }, FakeResidency.steps[0..FakeResidency.step_len]);
}
