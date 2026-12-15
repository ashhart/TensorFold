//! Optional load-time prefault of mapped FP8 PLE; pages stay reclaimable, so demand advice stays on.
const std = @import("std");
const cfg = @import("config.zig");
const prompt = @import("cuda_prompt_rows.zig");
const env = @import("sys").environment;
const mapped = @import("core").safetensors.mapped_rows;
const name = "TF_QWEN4_PLE_POPULATE";
const linux = std.os.linux;
const populate_read: u32 = 22; // Linux MADV_POPULATE_READ, since 5.14

pub fn requested(p: *cfg.Problem) !bool {
    return parse((env.Process{}).get(name), p);
}

fn parse(raw: ?[]const u8, p: *cfg.Problem) !bool {
    return env.value(bool, name, raw, false) catch return p.reject(name ++ " expected 0 or 1");
}

const Report = struct {
    payload: u64 = 0,
    pages: u64 = 0,
    attempted: u64 = 0,
    completed: u64 = 0,
    calls: usize = 0,
    errno: u32 = 0,
};

pub fn warm(a: std.mem.Allocator, io: std.Io, model: anytype, wide: bool, ahead: bool, room: u64) void {
    const start = std.Io.Clock.awake.now(io).toNanoseconds();
    var r: Report = .{};
    const status = if (load(a, model, wide, ahead, room, &r)) |_| "ok" else |err| @errorName(err);
    const elapsed = std.Io.Clock.awake.now(io).toNanoseconds() - start;
    std.debug.print("qwen4 ple_populate status={s} payload_bytes={d} page_bytes={d} attempted_bytes={d} completed_bytes={d} calls={d} errno={d} elapsed_ns={d} plan_room_bytes={d}\n", .{
        status, r.payload, r.pages, r.attempted, r.completed, r.calls, r.errno, elapsed, room,
    });
}

fn load(a: std.mem.Allocator, model: anytype, wide: bool, ahead: bool, room: u64, r: *Report) !void {
    if (comptime @import("builtin").os.tag != .linux) return error.UnsupportedOS;
    if (!wide) return error.WideDisabled;
    if (!ahead) return error.ReadAheadDisabled;
    const i = prompt.tableIndex(model) orelse return error.UnsupportedLayout;
    const ple = model.layers[i].ple.?;
    const table = (try model.weights.promptPle(ple.table, prompt.width)) orelse return error.NoMappedFp8;
    try populate(a, table.shards, room, r, System{});
}

const System = struct {
    fn advise(_: System, at: usize, len: usize, flag: u32) u32 {
        return @intCast(@backingInt(linux.errno(linux.madvise(@ptrFromInt(at), len, flag))));
    }
};

fn lower(_: void, x: mapped.Range, y: mapped.Range) bool {
    return x.lo < y.lo;
}

fn populate(a: std.mem.Allocator, shards: []const []const u8, room: u64, r: *Report, system: anytype) !void {
    if (shards.len == 0) return error.EmptyTable;
    var spans: mapped.Ahead = .{};
    defer spans.deinit(a);
    for (shards) |shard| {
        if (shard.len == 0) return error.EmptyShard;
        r.payload += shard.len;
        try spans.add(a, shard);
    }
    // Trim shared edge pages once; keep mappings separate so a failed call has a bounded unknown extent.
    const ranges = spans.ranges.items;
    std.mem.sort(mapped.Range, ranges, {}, lower);
    var end: usize = 0;
    for (ranges) |*range| {
        range.lo = @max(range.lo, end);
        end = @max(end, range.hi);
        r.pages += range.hi -| range.lo;
    }
    if (r.pages > room) return error.InsufficientPlanRoom;
    for (ranges) |range| {
        if (range.lo >= range.hi) continue;
        const len = range.hi - range.lo;
        r.calls += 1;
        r.attempted += len;
        r.errno = system.advise(range.lo, len, populate_read);
        // Linux may have populated some pages even on error.
        if (r.errno != 0) return error.PopulateFailed;
        r.completed += len;
    }
}

test "Qwen4 PLE read-ahead: populate refuses invalid switches by name" {
    const t = std.testing;
    var p: cfg.Problem = .{};
    for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| try t.expect(!try parse(raw, &p));
    try t.expect(try parse("1", &p));
    for ([_][]const u8{ "off", "false", "no", "on", "2", " 0" }) |raw| {
        p = .{};
        try t.expectError(error.InvalidEnvironment, env.value(bool, name, raw, false));
        try t.expectError(error.UnsupportedQwen4, parse(raw, &p));
        try t.expect(std.mem.startsWith(u8, p.name(), name));
    }
}

test "Qwen4 PLE read-ahead: populate bounds, headroom and partial failures" {
    const t = std.testing;
    const Recorder = struct {
        calls: usize = 0,
        seen: [3]mapped.Range = undefined,
        fail: usize = 0,

        fn advise(self: *@This(), at: usize, len: usize, flag: u32) u32 {
            std.debug.assert(flag == 22);
            self.seen[self.calls] = .{ .lo = at, .hi = at + len };
            self.calls += 1;
            return if (self.calls == self.fail) 22 else 0;
        }
    };
    const page = std.heap.pageSize();
    const buf = try t.allocator.alloc(u8, 7 * page);
    defer t.allocator.free(buf);
    const base = std.mem.alignForward(usize, @intFromPtr(buf.ptr), page);
    const b = buf[base - @intFromPtr(buf.ptr) ..];
    const shards = [_][]const u8{
        b[5 * page ..][0..1],
        b[page + 2 ..][0..page],
        b[page - 1 ..][0..2],
        b[2 * page + 6 ..][0..1],
    };
    var rec: Recorder = .{};
    var r: Report = .{};
    try t.expectError(error.InsufficientPlanRoom, populate(t.allocator, &shards, 4 * page - 1, &r, &rec));
    try t.expectEqual(0, rec.calls);
    try t.expectEqual(4 * page, r.pages);
    r = .{};
    try populate(t.allocator, &shards, 4 * page, &r, &rec);
    try t.expectEqual(page + 4, r.payload);
    try t.expectEqual(4 * page, r.completed);
    try t.expectEqual(r.completed, r.attempted);
    try t.expectEqual(3, rec.calls);
    try t.expectEqualSlices(mapped.Range, &.{
        .{ .lo = base, .hi = base + 2 * page },
        .{ .lo = base + 2 * page, .hi = base + 3 * page },
        .{ .lo = base + 5 * page, .hi = base + 6 * page },
    }, &rec.seen);
    rec = .{ .fail = 2 };
    r = .{};
    try t.expectError(error.PopulateFailed, populate(t.allocator, &shards, 4 * page, &r, &rec));
    try t.expectEqual(2, rec.calls);
    try t.expectEqual(22, r.errno);
    try t.expectEqual(3 * page, r.attempted);
    try t.expectEqual(2 * page, r.completed);
}
